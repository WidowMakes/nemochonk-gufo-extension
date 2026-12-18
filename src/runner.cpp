#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/cache.hpp>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/ledger.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/sha256.hpp>
#include <gufo/ext/text.hpp>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "chat.h"
#include "common.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"
#include "probe.hpp"
#include "snapshot_pool.hpp"
#include "speculative.h"
#include "tool_dialect.hpp"

namespace gufo::models::nemochonk {
namespace {

static_assert(std::is_same_v<llama_token, std::int32_t>);

constexpr std::string_view kModelId = "NemoChonk-Nano-95B";
constexpr std::string_view kStateAbi = "nemochonk-llama-v2";
constexpr std::uint32_t kDefaultContext = 32768;
constexpr std::uint32_t kDefaultUbatch = 2048;
constexpr std::uint32_t kDefaultMtpMax = 3;
constexpr std::size_t kMaxCachedImages = 16;
constexpr cache::ComponentId kStateComponentId{1};
constexpr std::string_view kMediaSentinel = "<__nemochonk_media__>";

void Log(std::string_view msg) {
  std::fprintf(stderr, "nemochonk: %.*s\n", static_cast<int>(msg.size()),
               msg.data());
}

class NullStream final : public cache::Stream {
 public:
  cache::TransferResult Synchronize() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};

class DoneSignal final : public cache::CompletionSignal {
 public:
  explicit DoneSignal(cache::TransferResult result) : result_(result) {}
  [[nodiscard]] bool Ready() const noexcept override { return true; }
  [[nodiscard]] cache::TransferResult Wait() noexcept override {
    return result_;
  }

 private:
  cache::TransferResult result_;
};

cache::Completion Done(bool ok) {
  return cache::Completion(std::make_unique<DoneSignal>(
      ok ? cache::TransferResult::kSucceeded : cache::TransferResult::kFailed));
}

struct ImageSpan {
  std::size_t offset{0};
  std::size_t n_tokens{0};
  std::string sha256_hex;
  std::shared_ptr<const mtmd_input_chunk> chunk;
};

struct NemochonkImageContext final : ext::TextPromptContext {
  explicit NemochonkImageContext(
      std::vector<ImageSpan> image_spans, std::string mmproj_id)
      : spans(std::move(image_spans)), mmproj_identity(std::move(mmproj_id)) {
    RebuildCacheIdentity();
  }

  [[nodiscard]] std::size_t PrefillStop(std::size_t position,
                                        bool up) const override {
    for (const auto& span : spans) {
      const std::size_t begin = span.offset;
      const std::size_t end = span.offset + span.n_tokens;
      if (position > begin && position < end) {
        return up ? end : begin;
      }
    }
    return position;
  }

  void RebuildCacheIdentity() {
    cache_prefixes.clear();
    crypto::Sha256Hasher hasher;
    const auto update_str = [&](std::string_view s) {
      const std::uint64_t len = s.size();
      hasher.Update({reinterpret_cast<const std::uint8_t*>(&len), sizeof(len)});
      if (!s.empty()) {
        hasher.Update(
            {reinterpret_cast<const std::uint8_t*>(s.data()), s.size()});
      }
    };
    update_str("nemochonk-vision-v1");
    update_str(mmproj_identity);
    for (const auto& span : spans) {
      const auto digest_before = hasher.Digest();
      cache_prefixes.push_back(
          {span.offset, {digest_before.begin(), digest_before.end()}});
      const std::uint64_t off = span.offset;
      const std::uint64_t ntok = span.n_tokens;
      hasher.Update({reinterpret_cast<const std::uint8_t*>(&off), sizeof(off)});
      hasher.Update(
          {reinterpret_cast<const std::uint8_t*>(&ntok), sizeof(ntok)});
      update_str(span.sha256_hex);
    }
    const auto full = hasher.Finish();
    cache_identity.assign(full.begin(), full.end());
  }

  std::vector<ImageSpan> spans;
  std::string mmproj_identity;
};

struct CachedImage {
  std::string key;
  std::shared_ptr<const std::vector<float>> embd;
};

class NemochonkSlot;

struct Engine {
  llama_model* model{nullptr};
  llama_context* ctx{nullptr};
  llama_context* ctx_dft{nullptr};
  common_speculative* spec{nullptr};
  mtmd_context* mtmd{nullptr};
  const llama_vocab* vocab{nullptr};
  common_chat_templates_ptr chat_templates;
  std::uint32_t context{kDefaultContext};
  std::uint32_t ubatch{kDefaultUbatch};
  std::uint32_t mtp_n_max{0};
  std::size_t vocab_size{0};
  std::size_t n_embd_inp{0};
  std::uint64_t model_bytes{0};
  std::size_t per_request_state_bytes{0};
  std::size_t temporary_scratch_bytes{0};
  std::string reasoning_effort{"high"};
  std::string kv_type_name{"f16"};
  std::string mmproj_fingerprint;
  llama_token tool_calls_token{LLAMA_TOKEN_NULL};
  mutable std::mutex mutex;
  mutable std::mutex mtmd_mutex;
  NemochonkSlot* active_slot{nullptr};

  std::list<CachedImage> image_lru;

  ~Engine() {
    if (mtmd) {
      mtmd_free(mtmd);
      mtmd = nullptr;
    }
    if (spec) {
      common_speculative_free(spec);
      spec = nullptr;
    }
    chat_templates.reset();
    if (ctx_dft) {
      llama_free(ctx_dft);
      ctx_dft = nullptr;
    }
    if (ctx) {
      llama_free(ctx);
      ctx = nullptr;
    }
    if (model) {
      llama_model_free(model);
      model = nullptr;
    }
  }

  std::shared_ptr<const std::vector<float>> LookupImageEmbd(
      const std::string& key) {
    const std::lock_guard lock(mtmd_mutex);
    for (auto it = image_lru.begin(); it != image_lru.end(); ++it) {
      if (it->key == key) {
        image_lru.splice(image_lru.begin(), image_lru, it);
        return it->embd;
      }
    }
    return nullptr;
  }

  std::shared_ptr<const std::vector<float>> EncodeImageAndCache(
      const std::string& key, const mtmd_input_chunk* chunk) {
    const std::lock_guard lock(mtmd_mutex);
    for (auto it = image_lru.begin(); it != image_lru.end(); ++it) {
      if (it->key == key) {
        image_lru.splice(image_lru.begin(), image_lru, it);
        return it->embd;
      }
    }
    if (!mtmd) {
      throw std::invalid_argument("vision input requires --mmproj");
    }
    if (mtmd_encode_chunk(mtmd, chunk) != 0) {
      throw std::runtime_error("mtmd_encode_chunk failed");
    }
    const float* out = mtmd_get_output_embd(mtmd);
    if (!out) {
      throw std::runtime_error("mtmd_get_output_embd returned null");
    }
    const std::size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    auto vec = std::make_shared<std::vector<float>>(
        out, out + n_tokens * n_embd_inp);
    if (image_lru.size() >= kMaxCachedImages) {
      image_lru.pop_back();
    }
    image_lru.push_front({key, vec});
    return vec;
  }
};

class NemochonkSlot final : public cache::Slot {
 public:
  NemochonkSlot(cache::MutationGuard& guard, std::shared_ptr<Engine> engine)
      : guard(guard), engine(std::move(engine)) {}
  ~NemochonkSlot() override {
    {
      const std::lock_guard lock(engine->mutex);
      if (engine->active_slot == this) {
        engine->active_slot = nullptr;
      }
    }
    guard.BeforeRelease(kStateComponentId, 0, engine->context);
  }
  bool IsValid() const noexcept override { return !failed; }

  cache::MutationGuard& guard;
  std::shared_ptr<Engine> engine;
  std::size_t position{0};
  std::vector<float> logits;
  std::optional<llama_token> mtp_pending;
  llama_tokens prompt_tokens;
  std::shared_ptr<const NemochonkImageContext> image_ctx;

  std::shared_ptr<const Snapshot> stashed_snapshot;
  std::shared_ptr<const Snapshot> pending_restore;
  bool needs_restore_apply{false};
  bool restore_active{false};
  bool restore_loaded{false};
  std::size_t restore_expected_pos{0};
  bool failed{false};
};

std::shared_ptr<Snapshot> CaptureLiveSnapshotLocked(
    Engine& engine, const NemochonkSlot& slot) {
  auto snap = std::make_shared<Snapshot>();
  snap->position = slot.position;
  snap->logits = slot.logits;
  snap->prompt_tokens = slot.prompt_tokens;
  if (snap->prompt_tokens.size() > slot.position) {
    snap->prompt_tokens.resize(slot.position);
  }
  if (slot.position > 0) {
    const std::size_t ctx_sz = llama_state_seq_get_size(engine.ctx, 0);
    snap->ctx_state.resize(ctx_sz);
    const std::size_t got =
        llama_state_seq_get_data(engine.ctx, snap->ctx_state.data(), ctx_sz, 0);
    if (got == 0) {
      throw std::runtime_error("llama_state_seq_get_data failed");
    }
    snap->ctx_state.resize(got);

    if (engine.ctx_dft) {
      const std::size_t dft_sz = llama_state_seq_get_size(engine.ctx_dft, 0);
      snap->dft_state.resize(dft_sz);
      const std::size_t dft_got = llama_state_seq_get_data(
          engine.ctx_dft, snap->dft_state.data(), dft_sz, 0);
      if (dft_got == 0) {
        throw std::runtime_error("llama_state_seq_get_data (ctx_dft) failed");
      }
      snap->dft_state.resize(dft_got);
    }
    if (engine.spec) {
      common_speculative_get_state(engine.spec, 0, snap->spec_state);
    }
  }
  return snap;
}

void ApplySnapshotLocked(Engine& engine, const Snapshot& snap) {
  llama_memory_clear(llama_get_memory(engine.ctx), true);
  if (engine.ctx_dft) {
    llama_memory_clear(llama_get_memory(engine.ctx_dft), true);
  }
  if (snap.position > 0) {
    if (llama_state_seq_set_data(engine.ctx, snap.ctx_state.data(),
                                 snap.ctx_state.size(), 0) == 0) {
      throw std::runtime_error("llama_state_seq_set_data failed");
    }
    if (engine.ctx_dft && !snap.dft_state.empty()) {
      if (llama_state_seq_set_data(engine.ctx_dft, snap.dft_state.data(),
                                   snap.dft_state.size(), 0) == 0) {
        throw std::runtime_error("llama_state_seq_set_data (ctx_dft) failed");
      }
    }
    if (engine.spec) {
      common_speculative_begin(engine.spec, 0, snap.prompt_tokens);
      if (!snap.spec_state.empty()) {
        common_speculative_set_state(engine.spec, 0, snap.spec_state);
      }
    }
  }
}

void StashActiveSlotLocked(Engine& engine) {
  if (engine.active_slot == nullptr) {
    return;
  }
  if (engine.active_slot->position > 0 && !engine.active_slot->failed) {
    engine.active_slot->stashed_snapshot =
        CaptureLiveSnapshotLocked(engine, *engine.active_slot);
  }
  engine.active_slot = nullptr;
}

void EnsureSlotActiveLocked(Engine& engine, NemochonkSlot& slot) {
  if (engine.active_slot != nullptr && engine.active_slot != &slot) {
    StashActiveSlotLocked(engine);
  }
  if (slot.needs_restore_apply) {
    if (!slot.pending_restore) {
      throw std::logic_error("nemochonk missing pending restore snapshot");
    }
    ApplySnapshotLocked(engine, *slot.pending_restore);
    slot.needs_restore_apply = false;
    slot.stashed_snapshot = slot.pending_restore;
    engine.active_slot = &slot;
  } else if (engine.active_slot != &slot) {
    if (slot.position > 0) {
      if (!slot.stashed_snapshot ||
          slot.stashed_snapshot->position != slot.position) {
        throw std::logic_error("nemochonk slot missing stashed snapshot");
      }
      ApplySnapshotLocked(engine, *slot.stashed_snapshot);
    }
    engine.active_slot = &slot;
  }
}

class NemochonkAdapter final : public cache::Adapter {
 public:
  NemochonkAdapter(std::shared_ptr<Engine> engine, cache::Identity identity,
                   std::shared_ptr<SnapshotPool> pool)
      : engine_(std::move(engine)),
        identity_(std::move(identity)),
        pool_(std::move(pool)),
        descriptors_{{
            .id = kStateComponentId,
            .layout_version = 1,
            .kind = cache::ComponentKind::kPrivateState,
            .state_bytes = kStateHandleBytes,
        }} {}

  cache::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = false};
  }
  std::span<const cache::ComponentDescriptor> Components() const override {
    return descriptors_;
  }
  cache::Identity CompatibilityIdentity() const override { return identity_; }
  std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard& guard) override {
    return std::make_unique<NemochonkSlot>(guard, engine_);
  }
  std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override {
    const auto& s = As(slot);
    return {{kStateComponentId, s.position}};
  }
  std::vector<cache::Rows> PlanPrefill(const cache::Slot& slot,
                                       cache::Rows first,
                                       cache::Rows end) const override {
    const auto& s = As(slot);
    if (!s.IsValid() || first > end || end > engine_->context) {
      throw std::invalid_argument("invalid nemochonk prefill plan");
    }
    std::vector<cache::Rows> out;
    while (first < end) {
      first += std::min<cache::Rows>(end - first, engine_->ubatch);
      out.push_back(first);
    }
    return out;
  }
  void BeginRestore(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override {
    auto& s = As(slot);
    if (s.failed) {
      throw std::logic_error("nemochonk restore on failed slot");
    }
    s.guard.BeforeOverwrite(kStateComponentId, 0, engine_->context);
    s.restore_active = true;
    s.restore_loaded = false;
    s.pending_restore.reset();
    s.restore_expected_pos = 0;
    for (const auto& pos : positions) {
      if (pos.id == kStateComponentId) {
        s.restore_expected_pos = pos.valid_rows;
      }
    }
  }
  cache::Completion CapturePrivate(const cache::Slot& slot,
                                   cache::ComponentId id,
                                   std::span<std::byte> bytes,
                                   cache::Stream&) override {
    if (id != kStateComponentId || bytes.size() != kStateHandleBytes) {
      throw std::invalid_argument("invalid nemochonk CapturePrivate arguments");
    }
    const auto& s = As(slot);
    if (!s.IsValid()) {
      throw std::logic_error("nemochonk CapturePrivate on invalid slot");
    }
    std::shared_ptr<const Snapshot> snap;
    {
      const std::lock_guard lock(engine_->mutex);
      if (engine_->active_slot == &s) {
        snap = CaptureLiveSnapshotLocked(*engine_, s);
      } else if (s.stashed_snapshot &&
                 s.stashed_snapshot->position == s.position) {
        snap = s.stashed_snapshot;
      } else if (s.position == 0) {
        snap = std::make_shared<Snapshot>();
      } else {
        throw std::logic_error("nemochonk slot has no capturable state");
      }
    }
    const std::uint64_t handle_id = pool_->Insert(snap);
    SnapshotHandle handle{
        .magic = kSnapshotHandleMagic,
        .reserved = 0,
        .id = handle_id,
        .position = s.position,
    };
    std::memset(bytes.data(), 0, bytes.size());
    std::memcpy(bytes.data(), &handle, sizeof(handle));
    return Done(true);
  }
  cache::Completion CopyRowsOut(const cache::Slot&, cache::ComponentId,
                                cache::Rows, cache::Rows, std::span<std::byte>,
                                cache::Stream&) override {
    throw std::logic_error("nemochonk does not use row components");
  }
  cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId, cache::Rows,
                               cache::Rows, std::span<const std::byte>,
                               cache::Stream&) override {
    throw std::logic_error("nemochonk does not use row components");
  }
  cache::Completion LoadPrivate(cache::Slot& slot, cache::ComponentId id,
                                std::span<const std::byte> bytes,
                                cache::Stream&) override {
    auto& s = As(slot);
    if (!s.restore_active || id != kStateComponentId ||
        bytes.size() != kStateHandleBytes) {
      s.failed = true;
      return Done(false);
    }
    SnapshotHandle handle{};
    std::memcpy(&handle, bytes.data(), sizeof(handle));
    if (handle.magic != kSnapshotHandleMagic ||
        handle.position != s.restore_expected_pos) {
      s.failed = true;
      return Done(false);
    }
    auto snap = pool_->Lookup(handle.id);
    if (!snap || snap->position != s.restore_expected_pos) {
      s.failed = true;
      return Done(false);
    }
    s.pending_restore = std::move(snap);
    s.restore_loaded = true;
    return Done(true);
  }
  bool Validate(cache::Slot& slot,
                std::span<const cache::ComponentPosition> positions) override {
    auto& s = As(slot);
    if (!s.restore_active) {
      throw std::logic_error("nemochonk Validate outside restore");
    }
    s.restore_active = false;
    if (s.failed || !s.restore_loaded || !s.pending_restore ||
        positions.size() != 1 || positions[0].id != kStateComponentId ||
        positions[0].valid_rows != s.restore_expected_pos ||
        s.pending_restore->position != s.restore_expected_pos) {
      s.failed = true;
      return false;
    }
    s.position = s.pending_restore->position;
    s.logits = s.pending_restore->logits;
    s.mtp_pending.reset();
    s.prompt_tokens = s.pending_restore->prompt_tokens;
    s.image_ctx.reset();
    s.needs_restore_apply = true;
    s.restore_loaded = false;
    return true;
  }
  bool Invalidate(cache::Slot& slot) noexcept override {
    auto& s = As(slot);
    s.guard.BeforeRelease(kStateComponentId, 0, engine_->context);
    {
      const std::lock_guard lock(engine_->mutex);
      if (engine_->active_slot == &s) {
        engine_->active_slot = nullptr;
      }
    }
    s.position = 0;
    s.logits.clear();
    s.mtp_pending.reset();
    s.prompt_tokens.clear();
    s.image_ctx.reset();
    s.stashed_snapshot.reset();
    s.pending_restore.reset();
    s.needs_restore_apply = false;
    s.restore_active = false;
    s.restore_loaded = false;
    s.restore_expected_pos = 0;
    s.failed = false;
    s.guard.AfterReset();
    return true;
  }

  NemochonkSlot& As(cache::Slot& slot) const {
    return dynamic_cast<NemochonkSlot&>(slot);
  }
  const NemochonkSlot& As(const cache::Slot& slot) const {
    return dynamic_cast<const NemochonkSlot&>(slot);
  }

 private:
  std::shared_ptr<Engine> engine_;
  cache::Identity identity_;
  std::shared_ptr<SnapshotPool> pool_;
  std::vector<cache::ComponentDescriptor> descriptors_;
};

class NemochonkState final : public ext::TextRunnerState {
 public:
  explicit NemochonkState(NemochonkSlot& slot, NemochonkAdapter& adapter)
      : slot_(&slot), adapter_(&adapter) {}
  void Invalidate() noexcept override { (void)adapter_->Invalidate(*slot_); }
  NemochonkSlot& slot() const { return *slot_; }

 private:
  NemochonkSlot* slot_;
  NemochonkAdapter* adapter_;
};

NemochonkSlot& RequireSlot(ext::TextRunnerState& state) {
  auto* s = dynamic_cast<NemochonkState*>(&state);
  if (!s) {
    throw std::invalid_argument("not a nemochonk runner state");
  }
  return s->slot();
}
const NemochonkSlot& RequireSlot(const ext::TextRunnerState& state) {
  auto* s = dynamic_cast<const NemochonkState*>(&state);
  if (!s) {
    throw std::invalid_argument("not a nemochonk runner state");
  }
  return s->slot();
}

std::string TokenPiece(const llama_vocab* vocab, llama_token token,
                       bool special) {
  char buf[256];
  int n = llama_token_to_piece(vocab, token, buf, sizeof(buf), 0, special);
  if (n < 0) {
    std::string out(static_cast<std::size_t>(-n), '\0');
    n = llama_token_to_piece(vocab, token, out.data(),
                             static_cast<int>(out.size()), 0, special);
    if (n < 0) {
      return {};
    }
    out.resize(static_cast<std::size_t>(n));
    return out;
  }
  return std::string(buf, static_cast<std::size_t>(n));
}

std::vector<llama_token> TokenizeText(const llama_vocab* vocab,
                                      std::string_view text, bool add_special,
                                      bool parse_special) {
  if (text.empty()) {
    return {};
  }
  int cap = static_cast<int>(text.size()) + 16;
  std::vector<llama_token> out(static_cast<std::size_t>(cap));
  int n = llama_tokenize(vocab, text.data(), static_cast<int>(text.size()),
                         out.data(), cap, add_special, parse_special);
  if (n < 0) {
    out.resize(static_cast<std::size_t>(-n));
    n = llama_tokenize(vocab, text.data(), static_cast<int>(text.size()),
                       out.data(), static_cast<int>(out.size()), add_special,
                       parse_special);
    if (n < 0) {
      throw std::runtime_error("llama_tokenize failed");
    }
  }
  out.resize(static_cast<std::size_t>(n));
  return out;
}

class NemochonkRunner final : public ext::HipTextModelRunner {
 public:
  NemochonkRunner(std::shared_ptr<Engine> engine, std::string fingerprint)
      : engine_(std::move(engine)) {
    std::ostringstream id;
    id << "schema=gufo-text-continuation-v2\n"
       << "model_kind=nemochonk\n"
       << "artifact_id=" << ext::kGgufIdentityScheme << ':' << fingerprint
       << '\n'
       << "state_abi=" << kStateAbi << '\n'
       << "context_tokens=" << engine_->context << '\n'
       << "ubatch=" << engine_->ubatch << '\n'
       << "kv_type=" << engine_->kv_type_name << '\n'
       << "mtp_n_max=" << engine_->mtp_n_max << '\n';
    if (!engine_->mmproj_fingerprint.empty()) {
      id << "mmproj_id=" << engine_->mmproj_fingerprint << '\n';
    }
    const auto canonical = id.str();
    identity_.assign(canonical.begin(), canonical.end());
  }

  ext::TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = std::string(kModelId),
        .state_abi = std::string(kStateAbi),
        .max_context = engine_->context,
        .capabilities =
            ext::TextRunnerCapabilities{
                .supports_vision = (engine_->mtmd != nullptr),
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = (engine_->spec != nullptr),
                .prefix_reuse = true,
            },
        .sampling_defaults = SamplingDefaults(),
        .scheduling = {.pass_tokens = engine_->ubatch,
                       .max_layer_groups = 1u,
                       .max_yield_decode_width = 1u},
    };
  }

  ext::TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    return {
        .resident_weights_bytes = engine_->model_bytes,
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = engine_->per_request_state_bytes,
        .temporary_scratch_bytes = engine_->temporary_scratch_bytes,
        .retained_snapshot_capacity_bytes =
            std::min(ext::HostSnapshotBudgetBytes(), std::size_t{2} << 30),
        .retained_snapshot_ceiling_bytes = ext::HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
        .prompt_state_bytes_per_token = std::nullopt,
        .prompt_admission_budget_bytes = std::nullopt,
        .prompt_admission_available_bytes = {},
        .demand_mapped_state_bytes = std::nullopt,
        .expert_cache = {},
    };
  }

  std::vector<ext::TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = ext::TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  std::string ToolDialectId() const override {
    return std::string(kMistralToolDialectId);
  }

  std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        engine_->vocab_size, [this](std::uint32_t id) {
          const auto tok = static_cast<llama_token>(id);
          std::string text = (tok == engine_->tool_calls_token)
                                 ? std::string(kMistralToolMarker)
                                 : TokenPiece(engine_->vocab, tok, true);
          return sampling::ConstraintVocabulary::Piece{
              std::move(text), llama_vocab_is_eog(engine_->vocab, tok)};
        });
  }

  std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(engine_->vocab_size);
  }

  ReasoningTags ReasoningBudgetTags() const override {
    return {"[THINK]", "[/THINK]", {"[/THINK]", "[TOOL_CALLS]"}};
  }

  ReasoningMarkup ReasoningDelimiters() const override {
    return {"[THINK]", "[/THINK]"};
  }

  std::vector<ext::TextRunnerToken> Tokenize(
      std::string_view text) const override {
    const auto toks = TokenizeText(engine_->vocab, text, false, true);
    return {toks.begin(), toks.end()};
  }

  std::optional<std::string> RenderPrompt(
      const ext::ChatRequest& request) const override {
    std::vector<std::shared_ptr<const std::vector<std::uint8_t>>> images;
    return Render(request, &images).prompt.str();
  }

  std::optional<std::vector<ext::TextRunnerToken>> RenderAndTokenize(
      const ext::ChatRequest& request) const override {
    std::vector<std::shared_ptr<const std::vector<std::uint8_t>>> images;
    const auto params = Render(request, &images);
    if (!images.empty()) {
      throw std::invalid_argument(
          "RenderAndTokenize does not handle image inputs; use PreparePrompt");
    }
    std::vector<ext::TextRunnerToken> tokens;
    for (const auto& part : params.prompt.parts) {
      const auto piece_tokens = TokenizeText(engine_->vocab, part.text, false,
                                             !part.is_input());
      tokens.insert(tokens.end(), piece_tokens.begin(), piece_tokens.end());
    }
    if (tokens.empty()) {
      return std::nullopt;
    }
    return tokens;
  }

  std::optional<ext::TextPreparedPrompt> PreparePrompt(
      const ext::ChatRequest& request) const override {
    return PreparePromptImpl(request, /*placeholder_only=*/false);
  }

  std::optional<std::size_t> CountPromptTokens(
      const ext::ChatRequest& request) const override {
    const auto prepared =
        PreparePromptImpl(request, /*placeholder_only=*/true);
    if (!prepared) {
      return std::nullopt;
    }
    return prepared->tokens.size();
  }

  void SetPromptContext(
      ext::TextRunnerState& state,
      std::shared_ptr<const ext::TextPromptContext> context) const override {
    auto& slot = RequireSlot(state);
    if (!context) {
      slot.image_ctx.reset();
      return;
    }
    auto img = std::dynamic_pointer_cast<const NemochonkImageContext>(context);
    if (!img) {
      throw std::invalid_argument("invalid nemochonk prompt context");
    }
    slot.image_ctx = std::move(img);
  }

  std::string Decode(
      std::span<const ext::TextRunnerToken> tokens) const override {
    std::string out;
    for (const auto t : tokens) {
      out += TokenPiece(engine_->vocab, static_cast<llama_token>(t), false);
    }
    return out;
  }

  std::unique_ptr<ext::ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t ram_bytes) const override {
    auto pool = std::make_shared<SnapshotPool>();
    pool->budget_bytes = ram_bytes;

    auto resources = std::make_unique<ext::ComponentCacheResources>();
    resources->owner = pool;
    resources->adapter =
        std::make_unique<NemochonkAdapter>(engine_, identity_, pool);
    resources->stream = [] { return std::make_unique<NullStream>(); };
    resources->can_capture = [&ledger, pool](
                                 std::span<const cache::PayloadRequest>) {
      return pool->CanCapture(ledger);
    };
    resources->allocate = [&ledger, pool](const cache::PayloadRequest& request)
        -> cache::ComponentCaptureBuffer {
      return MakePrivateCaptureBuffer(ledger, pool, request);
    };
    resources->staging = [](std::size_t size) {
      auto data = std::make_shared<std::vector<std::uint8_t>>(size);
      return cache::StagingAllocation{data, *data};
    };
    return resources;
  }

  std::unique_ptr<ext::TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& nc_adapter = dynamic_cast<NemochonkAdapter&>(adapter);
    return std::make_unique<NemochonkState>(nc_adapter.As(slot), nc_adapter);
  }

  void ReconcileComponentState(ext::TextRunnerState& state,
                               std::size_t position) const override {
    if (RequireSlot(state).position != position) {
      throw std::logic_error("nemochonk state position mismatch");
    }
  }

  void PreparePrefixReuse(
      ext::TextRunnerState& state,
      std::span<const ext::TextRunnerToken> prefix) const override {
    auto& slot = RequireSlot(state);
    if (slot.position != prefix.size()) {
      throw std::logic_error("nemochonk reused prefix position mismatch");
    }
    slot.mtp_pending.reset();
  }

  ext::TextPrefillStep Prefill(ext::TextRunnerState& state,
                               std::span<const ext::TextRunnerToken> prompt,
                               std::size_t offset,
                               std::size_t max_input_tokens) const override {
    auto& slot = RequireSlot(state);
    slot.mtp_pending.reset();
    if (offset != slot.position) {
      throw std::logic_error("nemochonk prefill offset mismatch");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("nemochonk prefill has no input");
    }
    std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, engine_->ubatch});
    const ImageSpan* active_span = nullptr;
    if (slot.image_ctx) {
      for (const auto& span : slot.image_ctx->spans) {
        if (offset >= span.offset && offset < span.offset + span.n_tokens) {
          active_span = &span;
          consumed =
              std::min(consumed, span.offset + span.n_tokens - offset);
          break;
        }
        if (span.offset > offset) {
          consumed = std::min(consumed, span.offset - offset);
        }
      }
    }
    if (offset + consumed > engine_->context) {
      throw std::invalid_argument("nemochonk prompt exceeds context");
    }
    const bool need_logits = (offset + consumed == prompt.size());

    // Split text tokens and image embeddings into homogeneous batches because
    // the MTP draft context rejects batches mixing token ids and embeddings.
    std::shared_ptr<const std::vector<float>> span_embd;
    if (active_span != nullptr) {
      span_embd = engine_->LookupImageEmbd(active_span->sha256_hex);
      if (!span_embd) {
        if (!active_span->chunk) {
          throw std::logic_error(
              "nemochonk image span has no embeddings or chunk");
        }
        span_embd = engine_->EncodeImageAndCache(
            active_span->sha256_hex, active_span->chunk.get());
      }
    }

    const std::lock_guard lock(engine_->mutex);
    if (offset == 0) {
      if (engine_->active_slot != nullptr && engine_->active_slot != &slot) {
        StashActiveSlotLocked(*engine_);
      }
      llama_memory_clear(llama_get_memory(engine_->ctx), true);
      if (engine_->ctx_dft) {
        llama_memory_clear(llama_get_memory(engine_->ctx_dft), true);
      }
      slot.logits.clear();
      slot.mtp_pending.reset();
      slot.prompt_tokens.clear();
      slot.stashed_snapshot.reset();
      slot.pending_restore.reset();
      slot.needs_restore_apply = false;
      engine_->active_slot = &slot;
    } else {
      EnsureSlotActiveLocked(*engine_, slot);
      if (slot.prompt_tokens.size() > offset) {
        slot.prompt_tokens.resize(offset);
      }
    }

    slot.prompt_tokens.reserve(offset + consumed);
    for (std::size_t i = 0; i < consumed; ++i) {
      slot.prompt_tokens.push_back(static_cast<llama_token>(prompt[offset + i]));
    }

    common_batch batch(engine_->ctx);
    for (std::size_t i = 0; i < consumed; ++i) {
      const std::size_t global_pos = offset + i;
      const llama_pos pos = static_cast<llama_pos>(global_pos);
      const bool is_out = need_logits && (i + 1 == consumed);
      if (active_span != nullptr) {
        const std::size_t row = global_pos - active_span->offset;
        const float* row_ptr =
            span_embd->data() + row * engine_->n_embd_inp;
        batch.add_embd({row_ptr, 1, engine_->n_embd_inp}, &pos, 0, is_out);
      } else {
        const auto tok = static_cast<llama_token>(prompt[global_pos]);
        batch.add(tok, pos, 0, is_out);
      }
    }

    const int32_t rc =
        llama_process(engine_->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (rc != 0) {
      slot.failed = true;
      slot.logits.clear();
      throw std::runtime_error("llama_process prefill failed with code " +
                               std::to_string(rc));
    }

    if (engine_->spec) {
      if (!common_speculative_process(engine_->spec, batch)) {
        slot.failed = true;
        slot.logits.clear();
        throw std::runtime_error("common_speculative_process prefill failed");
      }
      if (need_logits) {
        common_speculative_begin(engine_->spec, 0, slot.prompt_tokens);
        common_speculative_accept(engine_->spec, 0, 0);
      }
    }

    if (need_logits) {
      const float* logits = llama_get_logits_ith(engine_->ctx, -1);
      if (!logits) {
        slot.failed = true;
        throw std::runtime_error("llama_get_logits_ith returned null");
      }
      slot.logits.assign(logits, logits + engine_->vocab_size);
    } else {
      slot.logits.clear();
    }
    slot.position = offset + consumed;
    return {.consumed_tokens = consumed,
            .decode_ready = (slot.position == prompt.size())};
  }

  ext::TextDecodeSelection SelectNext(
      ext::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    auto& slot = RequireSlot(state);
    if (slot.position >= engine_->context) {
      return {.stop = true, .token = 0, .piece = {}, .logprobs = std::nullopt};
    }
    if (slot.logits.empty() && slot.mtp_pending.has_value()) {
      const std::lock_guard lock(engine_->mutex);
      EnsureSlotActiveLocked(*engine_, slot);
      EvalSingleTokenLocked(slot, *slot.mtp_pending);
      slot.mtp_pending.reset();
    }
    if (slot.logits.empty()) {
      throw std::logic_error("nemochonk SelectNext without logits");
    }
    const auto token = sampler.Sample(slot.logits);
    const auto ltok = static_cast<llama_token>(token);
    const bool stop =
        state.stop_at_eos() && llama_vocab_is_eog(engine_->vocab, ltok);
    return {
        .stop = stop,
        .token = token,
        .piece = stop ? std::string{} : EmitPiece(ltok),
        .logprobs = sampling::CollectLogprobs(slot.logits, token,
                                              sampler.config().logprobs),
    };
  }

  void Advance(ext::TextRunnerState& state,
               ext::TextRunnerToken token) const override {
    auto& slot = RequireSlot(state);
    if (slot.position >= engine_->context) {
      throw std::invalid_argument("nemochonk decode exceeds context");
    }
    const auto ltok = static_cast<llama_token>(token);
    const std::lock_guard lock(engine_->mutex);
    EnsureSlotActiveLocked(*engine_, slot);
    if (slot.mtp_pending.has_value()) {
      if (*slot.mtp_pending != ltok) {
        throw std::logic_error("nemochonk Advance differs from pending token");
      }
      slot.mtp_pending.reset();
    }
    EvalSingleTokenLocked(slot, ltok);
  }

  ext::TextDecodeStep DecodeStep(
      ext::TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (!engine_->spec) {
      return ext::TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    ext::TextDecodeStep step;
    if (max_tokens == 0) {
      return step;
    }
    auto& slot = RequireSlot(state);
    const std::size_t vocab = engine_->vocab_size;

    sampling::SamplerState local = sampler;
    struct RngBack {
      sampling::SamplerState& to;
      sampling::SamplerState& from;
      ~RngBack() { to.SetRngState(from.rng_state()); }
    } rng_back{sampler, local};

    const auto emit = [&](llama_token token, const float* logits) {
      auto lp = sampling::CollectLogprobs(
          {logits, vocab}, static_cast<ext::TextRunnerToken>(token),
          sampler.config().logprobs);
      if (state.stop_at_eos() && llama_vocab_is_eog(engine_->vocab, token)) {
        step.stop = true;
        step.terminal_logprobs = std::move(lp);
        return true;
      }
      step.selections.push_back({
          .stop = false,
          .token = static_cast<ext::TextRunnerToken>(token),
          .piece = EmitPiece(token),
          .logprobs = std::move(lp),
      });
      local.Accept(static_cast<sampling::TokenId>(token));
      return step.selections.size() >= max_tokens;
    };

    const auto sample = [&](const float* logits) {
      return static_cast<llama_token>(
          local.Sample(std::span<const float>(logits, vocab)));
    };

    const std::lock_guard lock(engine_->mutex);
    EnsureSlotActiveLocked(*engine_, slot);

    if (!slot.mtp_pending.has_value()) {
      if (slot.position >= engine_->context) {
        step.stop = true;
        return step;
      }
      if (slot.logits.empty()) {
        throw std::logic_error("nemochonk DecodeStep without logits");
      }
      const llama_token t = sample(slot.logits.data());
      const bool done = emit(t, slot.logits.data());
      slot.logits.clear();
      if (step.stop) {
        slot.mtp_pending.reset();
        return step;
      }
      slot.mtp_pending = t;
      if (done) {
        return step;
      }
    }

    const llama_token q = *slot.mtp_pending;
    const std::size_t P = slot.position;
    if (P >= engine_->context) {
      slot.mtp_pending.reset();
      step.stop = true;
      return step;
    }
    const std::size_t avail = engine_->context - P;
    const std::size_t remaining_budget = max_tokens - step.selections.size();
    const int n_draft = static_cast<int>(std::min<std::size_t>(
        {engine_->mtp_n_max, avail > 1 ? avail - 1 : 0, remaining_budget}));

    const auto rollback_seq = [&](llama_pos rm_from, std::uint16_t accept_n,
                                  const char* where) {
      if (!llama_memory_seq_rm(llama_get_memory(engine_->ctx), 0, rm_from,
                               -1)) {
        slot.failed = true;
        slot.logits.clear();
        throw std::runtime_error(std::string("ctx seq_rm failed in ") + where);
      }
      if (engine_->ctx_dft &&
          !llama_memory_seq_rm(llama_get_memory(engine_->ctx_dft), 0, rm_from,
                               -1)) {
        slot.failed = true;
        slot.logits.clear();
        throw std::runtime_error(std::string("ctx_dft seq_rm failed in ") +
                                 where);
      }
      common_speculative_accept(engine_->spec, 0, accept_n);
    };

    const auto advance_and_maybe_emit = [&]() -> ext::TextDecodeStep {
      EvalSingleTokenLocked(slot, q);
      slot.mtp_pending.reset();
      if (step.selections.empty()) {
        if (slot.position >= engine_->context) {
          slot.logits.clear();
          step.stop = true;
          return step;
        }
        if (slot.logits.empty()) {
          throw std::logic_error("nemochonk DecodeStep missing fallback logits");
        }
        const llama_token next = sample(slot.logits.data());
        emit(next, slot.logits.data());
        slot.logits.clear();
        if (!step.stop) {
          slot.mtp_pending = next;
        }
      }
      return step;
    };

    if (n_draft <= 0) {
      return advance_and_maybe_emit();
    }

    llama_tokens draft;
    common_speculative_get_draft_params(engine_->spec, 0) = {
        /*.drafting =*/true,
        /*.n_max    =*/n_draft,
        /*.pos0     =*/static_cast<llama_pos>(P),
        /*.id_last  =*/q,
        /*.prompt   =*/&slot.prompt_tokens,
        /*.result   =*/&draft,
    };
    common_speculative_draft(engine_->spec);

    // Clear any speculative draft entries from ctx_dft before verification.
    if (!llama_memory_seq_rm(llama_get_memory(engine_->ctx_dft), 0,
                             static_cast<llama_pos>(P), -1)) {
      slot.failed = true;
      slot.logits.clear();
      throw std::runtime_error("ctx_dft seq_rm before verify failed");
    }

    if (draft.empty()) {
      return advance_and_maybe_emit();
    }

    common_batch vbatch(engine_->ctx);
    vbatch.add(q, static_cast<llama_pos>(P), 0, true);
    for (std::size_t k = 0; k < draft.size(); ++k) {
      vbatch.add(draft[k], static_cast<llama_pos>(P + 1 + k), 0, true);
    }

    const int32_t rc =
        llama_process(engine_->ctx, LLAMA_PROCESS_TYPE_DECODE, vbatch.get());
    if (rc != 0) {
      slot.failed = true;
      slot.logits.clear();
      throw std::runtime_error("llama_process verify failed with code " +
                               std::to_string(rc));
    }
    if (!common_speculative_process(engine_->spec, vbatch)) {
      slot.failed = true;
      slot.logits.clear();
      throw std::runtime_error("common_speculative_process verify failed");
    }

    step.draft_rounds += 1;
    step.draft_tokens += draft.size();

    slot.prompt_tokens.push_back(q);
    for (std::size_t k = 0; k < draft.size(); ++k) {
      const float* logits_k =
          llama_get_logits_ith(engine_->ctx, static_cast<int32_t>(k));
      if (!logits_k) {
        slot.failed = true;
        throw std::runtime_error("llama_get_logits_ith verify null");
      }
      const llama_token t = sample(logits_k);
      if (t == draft[k]) {
        step.draft_accepted_tokens += 1;
        slot.prompt_tokens.push_back(t);
        const bool done = emit(t, logits_k);
        if (step.stop) {
          rollback_seq(static_cast<llama_pos>(P + 1 + k),
                       static_cast<std::uint16_t>(k), "stop");
          slot.position = P + 1 + k;
          slot.prompt_tokens.resize(slot.position);
          slot.logits.clear();
          slot.mtp_pending.reset();
          return step;
        }
        if (done) {
          if (k + 1 < draft.size()) {
            rollback_seq(static_cast<llama_pos>(P + 2 + k),
                         static_cast<std::uint16_t>(k + 1), "max_tokens");
          } else {
            common_speculative_accept(engine_->spec, 0,
                                      static_cast<std::uint16_t>(k + 1));
          }
          const float* next_logits =
              llama_get_logits_ith(engine_->ctx, static_cast<int32_t>(k + 1));
          if (!next_logits) {
            slot.failed = true;
            slot.logits.clear();
            throw std::runtime_error("llama_get_logits_ith next null");
          }
          slot.logits.assign(next_logits, next_logits + vocab);
          slot.position = P + 2 + k;
          slot.mtp_pending.reset();
          return step;
        }
      } else {
        rollback_seq(static_cast<llama_pos>(P + 1 + k),
                     static_cast<std::uint16_t>(k), "reject");
        slot.position = P + 1 + k;
        slot.logits.clear();
        emit(t, logits_k);
        if (step.stop) {
          slot.mtp_pending.reset();
        } else {
          slot.mtp_pending = t;
        }
        return step;
      }
    }

    // All draft tokens accepted; sample bonus token from last verified position.
    slot.position = P + 1 + draft.size();
    common_speculative_accept(engine_->spec, 0,
                              static_cast<uint16_t>(draft.size()));
    const float* bonus_logits =
        llama_get_logits_ith(engine_->ctx, static_cast<int32_t>(draft.size()));
    if (!bonus_logits) {
      slot.failed = true;
      throw std::runtime_error("llama_get_logits_ith bonus null");
    }
    const llama_token b = sample(bonus_logits);
    slot.logits.clear();
    emit(b, bonus_logits);
    if (step.stop) {
      slot.mtp_pending.reset();
    } else {
      slot.mtp_pending = b;
    }
    return step;
  }

  std::size_t CheckpointPosition(
      const ext::TextRunnerState& state) const override {
    return RequireSlot(state).position;
  }

 private:
  std::string EmitPiece(llama_token ltok) const {
    if (ltok == engine_->tool_calls_token) {
      return std::string(kMistralToolMarker);
    }
    return TokenPiece(engine_->vocab, ltok, true);
  }

  void EvalSingleTokenLocked(NemochonkSlot& slot, llama_token ltok) const {
    common_batch batch(engine_->ctx);
    batch.add(ltok, static_cast<llama_pos>(slot.position), 0, true);
    const int32_t rc =
        llama_process(engine_->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (rc != 0) {
      slot.failed = true;
      slot.logits.clear();
      throw std::runtime_error("llama_process decode failed with code " +
                               std::to_string(rc));
    }
    if (engine_->spec) {
      if (!common_speculative_process(engine_->spec, batch)) {
        slot.failed = true;
        slot.logits.clear();
        throw std::runtime_error("common_speculative_process decode failed");
      }
      common_speculative_accept(engine_->spec, 0, 0);
    }
    const float* logits = llama_get_logits_ith(engine_->ctx, -1);
    if (!logits) {
      slot.failed = true;
      throw std::runtime_error("llama_get_logits_ith returned null in Advance");
    }
    slot.logits.assign(logits, logits + engine_->vocab_size);
    slot.prompt_tokens.push_back(ltok);
    slot.position += 1;
  }

  std::optional<ext::TextPreparedPrompt> PreparePromptImpl(
      const ext::ChatRequest& request, bool placeholder_only) const {
    std::vector<std::shared_ptr<const std::vector<std::uint8_t>>> images;
    const auto params = Render(request, &images);
    if (images.empty()) {
      std::vector<ext::TextRunnerToken> tokens;
      for (const auto& part : params.prompt.parts) {
        const auto piece_tokens = TokenizeText(engine_->vocab, part.text,
                                               false, !part.is_input());
        tokens.insert(tokens.end(), piece_tokens.begin(), piece_tokens.end());
      }
      if (tokens.empty()) {
        return std::nullopt;
      }
      return ext::TextPreparedPrompt{std::move(tokens), {}};
    }

    if (!engine_->mtmd) {
      throw std::invalid_argument(
          "image input requires --mmproj (vision projector GGUF)");
    }

    std::vector<mtmd::bitmap> bitmaps;
    bitmaps.reserve(images.size());
    std::vector<std::string> image_hashes;
    image_hashes.reserve(images.size());
    const mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    for (const auto& img_bytes : images) {
      if (!img_bytes || img_bytes->empty()) {
        throw std::invalid_argument("empty image input");
      }
      image_hashes.push_back(crypto::Sha256Hex(*img_bytes));
      auto wrapper = mtmd_helper_bitmap_init_from_buf(
          engine_->mtmd, img_bytes->data(), img_bytes->size(), placeholder_only,
          init_opt);
      if (!wrapper.bitmap) {
        throw std::invalid_argument("failed to decode image input");
      }
      mtmd_bitmap_set_id(wrapper.bitmap, image_hashes.back().c_str());
      bitmaps.emplace_back(wrapper.bitmap);
    }

    std::vector<mtmd_input_text> text_storage;
    std::vector<mtmd_input_part> part_storage;
    text_storage.reserve(params.prompt.parts.size());
    part_storage.reserve(params.prompt.parts.size() + images.size());

    std::size_t img_idx = 0;
    for (const auto& part : params.prompt.parts) {
      if (part.is_media()) {
        std::size_t pos = 0;
        while ((pos = part.text.find(kMediaSentinel, pos)) !=
               std::string::npos) {
          if (img_idx >= bitmaps.size()) {
            throw std::logic_error("nemochonk image count mismatch in prompt");
          }
          mtmd_input_part ip{};
          ip.bitmap = bitmaps[img_idx++].ptr.get();
          part_storage.push_back(ip);
          pos += kMediaSentinel.size();
        }
      } else if (!part.text.empty()) {
        text_storage.push_back(mtmd_input_text{
            .text = part.text.data(),
            .text_len = part.text.size(),
            .add_special = false,
            .parse_special = !part.is_input(),
        });
        mtmd_input_part ip{};
        ip.text = &text_storage.back();
        part_storage.push_back(ip);
      }
    }
    if (img_idx != bitmaps.size()) {
      throw std::logic_error("nemochonk unused image in rendered prompt");
    }

    std::vector<const mtmd_input_part*> part_ptrs;
    part_ptrs.reserve(part_storage.size());
    for (const auto& p : part_storage) {
      part_ptrs.push_back(&p);
    }

    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    const int32_t tok_rc = mtmd_tokenize_from_parts(
        engine_->mtmd, chunks.ptr.get(), part_ptrs.data(), part_ptrs.size(),
        false);
    if (tok_rc != 0) {
      throw std::runtime_error("mtmd_tokenize_from_parts failed with code " +
                               std::to_string(tok_rc));
    }

    std::vector<ext::TextRunnerToken> tokens;
    std::vector<ImageSpan> spans;
    const llama_token placeholder_tok = [this]() -> llama_token {
      const auto toks = TokenizeText(engine_->vocab, "[IMG]", false, true);
      return toks.empty() ? 10 : toks.front();
    }();

    std::size_t chunk_img_idx = 0;
    for (std::size_t i = 0; i < chunks.size(); ++i) {
      const mtmd_input_chunk* chunk = chunks[i];
      const auto type = mtmd_input_chunk_get_type(chunk);
      if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        std::size_t n_tok = 0;
        const llama_token* t = mtmd_input_chunk_get_tokens_text(chunk, &n_tok);
        for (std::size_t j = 0; j < n_tok; ++j) {
          tokens.push_back(static_cast<ext::TextRunnerToken>(t[j]));
        }
      } else if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
        const std::size_t n_tok = mtmd_input_chunk_get_n_tokens(chunk);
        const std::size_t offset = tokens.size();
        tokens.insert(tokens.end(), n_tok,
                      static_cast<ext::TextRunnerToken>(placeholder_tok));
        if (!placeholder_only) {
          mtmd_input_chunk* copied = mtmd_input_chunk_copy(chunk);
          if (!copied) {
            throw std::runtime_error("mtmd_input_chunk_copy failed");
          }
          spans.push_back({
              .offset = offset,
              .n_tokens = n_tok,
              .sha256_hex = image_hashes.at(chunk_img_idx),
              .chunk = std::shared_ptr<const mtmd_input_chunk>(
                  copied, &mtmd_input_chunk_free),
          });
        }
        ++chunk_img_idx;
      } else {
        throw std::invalid_argument("nemochonk supports image media only");
      }
    }

    if (tokens.empty()) {
      return std::nullopt;
    }
    if (placeholder_only) {
      return ext::TextPreparedPrompt{std::move(tokens), {}};
    }
    auto ctx = std::make_shared<NemochonkImageContext>(
        std::move(spans), engine_->mmproj_fingerprint);
    return ext::TextPreparedPrompt{std::move(tokens), std::move(ctx)};
  }

  common_chat_params Render(
      const ext::ChatRequest& request,
      std::vector<std::shared_ptr<const std::vector<std::uint8_t>>>* images_out)
      const {
    common_chat_templates_inputs inputs;
    inputs.use_jinja = true;
    inputs.add_generation_prompt = true;
    inputs.parallel_tool_calls = request.parallel_tool_calls;

    std::string effort = engine_->reasoning_effort;
    if (request.reasoning.enabled.has_value()) {
      effort = *request.reasoning.enabled ? "high" : "low";
    }
    if (request.reasoning.effort.has_value()) {
      switch (*request.reasoning.effort) {
        case ReasoningEffort::kMinimal:
        case ReasoningEffort::kLow:
          effort = "low";
          break;
        case ReasoningEffort::kMedium:
        case ReasoningEffort::kHigh:
          effort = "high";
          break;
        case ReasoningEffort::kXHigh:
        case ReasoningEffort::kMax:
          effort = "max";
          break;
      }
    }
    inputs.chat_template_kwargs["reasoning_effort"] = "\"" + effort + "\"";

    switch (request.tool_choice) {
      case ext::ChatRequest::ToolChoice::kNone:
        inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_NONE;
        break;
      case ext::ChatRequest::ToolChoice::kRequired:
        inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        break;
      case ext::ChatRequest::ToolChoice::kAuto:
      default:
        inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
        break;
    }
    if (!request.forced_tool_name.empty() &&
        request.tool_choice != ext::ChatRequest::ToolChoice::kNone) {
      inputs.tool_choice.mode = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
      inputs.tool_choice.allowed = {request.forced_tool_name};
    }

    for (const auto& t : request.tools) {
      common_chat_tool ct;
      ct.name = t.name;
      ct.description = t.description;
      ct.parameters = t.parameters_json.empty() ? "{}" : t.parameters_json;
      inputs.tools.push_back(std::move(ct));
    }

    for (const auto& m : request.messages) {
      common_chat_msg cm;
      switch (m.role) {
        case ext::ChatRole::kSystem:
        case ext::ChatRole::kDeveloper:
          cm.role = "system";
          break;
        case ext::ChatRole::kUser:
          cm.role = "user";
          break;
        case ext::ChatRole::kAssistant:
          cm.role = "assistant";
          break;
        case ext::ChatRole::kTool:
          cm.role = "tool";
          break;
      }
      if (m.images.empty()) {
        cm.content = m.content;
      } else {
        std::vector<std::size_t> order(m.images.size());
        for (std::size_t i = 0; i < order.size(); ++i) {
          order[i] = i;
        }
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a,
                                                         std::size_t b) {
          return m.images[a].offset < m.images[b].offset;
        });
        std::size_t cursor = 0;
        for (const std::size_t idx : order) {
          const auto& img = m.images[idx];
          const std::size_t off = std::min(img.offset, m.content.size());
          if (off > cursor) {
            cm.content_parts.push_back({
                .type = "text",
                .text = m.content.substr(cursor, off - cursor),
                .name = {},
            });
          }
          cm.content_parts.push_back({
              .type = "media_marker",
              .text = std::string(kMediaSentinel),
              .name = {},
          });
          if (images_out) {
            images_out->push_back(img.bytes);
          }
          cursor = off;
        }
        if (cursor < m.content.size()) {
          cm.content_parts.push_back({
              .type = "text",
              .text = m.content.substr(cursor),
              .name = {},
          });
        }
      }
      cm.reasoning_content = m.thought;
      cm.tool_name = m.name;
      cm.tool_call_id = m.tool_call_id;
      for (const auto& tc : m.tool_calls) {
        common_chat_tool_call ctc;
        ctc.id = tc.id;
        ctc.name = tc.name;
        if (tc.partial_arguments.has_value()) {
          ctc.arguments = *tc.partial_arguments;
        } else {
          std::string args = "{";
          for (std::size_t i = 0; i < tc.arguments.size(); ++i) {
            if (i > 0) args += ',';
            args += json::Value(tc.arguments[i].name).dump();
            args += ':';
            if (tc.arguments[i].is_string) {
              args += json::Value(tc.arguments[i].value).dump();
            } else {
              args += tc.arguments[i].value;
            }
          }
          args += '}';
          ctc.arguments = std::move(args);
        }
        cm.tool_calls.push_back(std::move(ctc));
      }
      inputs.messages.push_back(std::move(cm));
    }
    return common_chat_templates_apply(engine_->chat_templates.get(), inputs);
  }

  std::shared_ptr<Engine> engine_;
  cache::Identity identity_;
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const auto fail =
      [&](std::string msg) -> std::shared_ptr<ext::TextModelRunner> {
    if (error) {
      *error = std::move(msg);
    }
    return nullptr;
  };
  try {
    bool use_mtp = false;
    std::uint32_t mtp_n_max = kDefaultMtpMax;
    if (options.speculative.backend == ext::TextSpeculativeBackend::kMtp) {
      use_mtp = true;
      if (options.speculative.max_draft_tokens > 0) {
        mtp_n_max =
            std::min<std::uint32_t>(options.speculative.max_draft_tokens, 8);
      }
    } else if (options.speculative.backend !=
               ext::TextSpeculativeBackend::kDisabled) {
      return fail(
          "nemochonk extension supports --speculative mtp or off only");
    }

    std::uint32_t ubatch = kDefaultUbatch;
    if (const auto* v = ext::FindOption<std::int64_t>(options.provider_options,
                                                      "--prefill-ubatch")) {
      if (*v <= 0) {
        return fail("--prefill-ubatch must be positive");
      }
      ubatch = static_cast<std::uint32_t>(*v);
    }
    std::string effort = "high";
    if (const auto* v = ext::FindOption<std::string>(options.provider_options,
                                                     "--reasoning-effort")) {
      if (*v != "low" && *v != "high" && *v != "max") {
        return fail("--reasoning-effort must be low, high, or max");
      }
      effort = *v;
    }
    ggml_type kv_type = GGML_TYPE_F16;
    std::string kv_type_name = "f16";
    if (const auto* v = ext::FindOption<std::string>(options.provider_options,
                                                     "--kv-type")) {
      if (*v == "f16") {
        kv_type = GGML_TYPE_F16;
        kv_type_name = "f16";
      } else if (*v == "q8_0") {
        kv_type = GGML_TYPE_Q8_0;
        kv_type_name = "q8_0";
      } else {
        return fail("--kv-type must be f16 or q8_0");
      }
    }

    std::shared_ptr<const core::GgufReader> reader = options.reader;
    if (!reader) {
      std::string open_err;
      reader = core::GgufReader::OpenFile(options.model_path, &open_err,
                                          {.allow_unsized_tensors = true});
      if (!reader) {
        return fail("Failed to open GGUF: " + open_err);
      }
    }
    std::string fingerprint = options.disk_cache.model_artifact_fingerprint;
    if (fingerprint.empty()) {
      fingerprint = core::GgufIdentityHex(*reader);
    }

    std::string mmproj_fingerprint;
    if (!options.vision_model_path.empty()) {
      std::string mm_err;
      auto mm_reader = core::GgufReader::OpenFile(
          options.vision_model_path, &mm_err, {.allow_unsized_tensors = true});
      if (!mm_reader) {
        return fail("Failed to open mmproj GGUF: " + mm_err);
      }
      mmproj_fingerprint = core::GgufIdentityHex(*mm_reader);
    }

    static std::once_flag backend_once;
    std::call_once(backend_once, [] { llama_backend_init(); });
    auto engine = std::make_shared<Engine>();
    engine->ubatch = ubatch;
    engine->context =
        options.max_context ? options.max_context : kDefaultContext;
    engine->reasoning_effort = std::move(effort);
    engine->kv_type_name = std::move(kv_type_name);
    engine->mmproj_fingerprint = std::move(mmproj_fingerprint);
    engine->mtp_n_max = use_mtp ? mtp_n_max : 0;

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    mparams.load_mtp = use_mtp;

    engine->model =
        llama_model_load_from_file(options.model_path.c_str(), mparams);
    if (!engine->model) {
      return fail("llama_model_load_from_file failed for " +
                  options.model_path);
    }
    engine->vocab = llama_model_get_vocab(engine->model);
    engine->vocab_size =
        static_cast<std::size_t>(llama_vocab_n_tokens(engine->vocab));
    engine->n_embd_inp =
        static_cast<std::size_t>(llama_model_n_embd_inp(engine->model));
    engine->model_bytes = llama_model_size(engine->model);
    engine->chat_templates = common_chat_templates_init(engine->model, "");
    if (!engine->chat_templates) {
      return fail("common_chat_templates_init failed");
    }

    const auto tc_toks =
        TokenizeText(engine->vocab, "[TOOL_CALLS]", false, true);
    if (tc_toks.size() == 1) {
      engine->tool_calls_token = tc_toks.front();
    }

    auto cparams = llama_context_default_params();
    cparams.n_ctx = engine->context;
    cparams.n_ubatch = engine->ubatch;
    cparams.n_batch = engine->ubatch;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq = use_mtp ? mtp_n_max : 0;
    cparams.n_outputs_max = use_mtp ? (mtp_n_max + 1) : 1;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k = kv_type;
    cparams.type_v = kv_type;
    cparams.offload_kqv = true;
    cparams.op_offload = true;
    cparams.no_perf = true;

    engine->ctx = llama_init_from_model(engine->model, cparams);
    if (!engine->ctx) {
      return fail("llama_init_from_model failed");
    }

    if (use_mtp) {
      auto cparams_dft = llama_context_default_params();
      cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
      cparams_dft.n_ctx = engine->context;
      cparams_dft.n_ubatch = engine->ubatch;
      cparams_dft.n_batch = engine->ubatch;
      cparams_dft.n_seq_max = 1;
      cparams_dft.n_rs_seq = 0;
      cparams_dft.ctx_other = engine->ctx;
      cparams_dft.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
      cparams_dft.type_k = kv_type;
      cparams_dft.type_v = kv_type;
      cparams_dft.offload_kqv = true;
      cparams_dft.op_offload = true;
      cparams_dft.no_perf = true;

      engine->ctx_dft = llama_init_from_model(engine->model, cparams_dft);
      if (!engine->ctx_dft) {
        return fail("llama_init_from_model (MTP draft) failed");
      }

      common_params_speculative sparams;
      sparams.types = {COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
      sparams.draft.n_max = static_cast<int32_t>(mtp_n_max);
      sparams.draft.n_min = 0;
      sparams.draft.p_min = 0.0f;
      sparams.draft.backend_sampling = true;
      sparams.draft.probabilistic = false;
      sparams.draft.ctx_tgt = engine->ctx;
      sparams.draft.ctx_dft = engine->ctx_dft;

      engine->spec = common_speculative_init(sparams, 1);
      if (!engine->spec) {
        return fail("common_speculative_init (draft-mtp) failed");
      }
    }

    if (!options.vision_model_path.empty()) {
      auto mctx_params = mtmd_context_params_default();
      mctx_params.use_gpu = true;
      mctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
      mctx_params.warmup = false;
      mctx_params.n_threads = 4;
      engine->mtmd = mtmd_init_from_file(options.vision_model_path.c_str(),
                                         engine->model, mctx_params);
      if (!engine->mtmd || !mtmd_support_vision(engine->mtmd)) {
        return fail("mtmd_init_from_file failed for " +
                    options.vision_model_path);
      }
    }

    engine->per_request_state_bytes =
        llama_state_seq_get_size(engine->ctx, 0) +
        (engine->ctx_dft ? llama_state_seq_get_size(engine->ctx_dft, 0) : 0) +
        engine->vocab_size * sizeof(float) +
        static_cast<std::size_t>(engine->context) * sizeof(llama_token);
    engine->temporary_scratch_bytes =
        static_cast<std::size_t>(engine->ubatch) * engine->n_embd_inp *
            sizeof(float) +
        engine->vocab_size * sizeof(float);

    Log("loaded model context=" + std::to_string(engine->context) +
        " ubatch=" + std::to_string(engine->ubatch) +
        " vocab=" + std::to_string(engine->vocab_size) +
        " mtp=" + std::to_string(engine->mtp_n_max) +
        " vision=" + std::string(engine->mtmd ? "on" : "off"));
    return std::make_shared<NemochonkRunner>(std::move(engine),
                                             std::move(fingerprint));
  } catch (const std::exception& e) {
    return fail(std::string("NemoChonk load failed: ") + e.what());
  }
}

}  // namespace gufo::models::nemochonk
