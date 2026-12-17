#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat.h"
#include "common.h"
#include "llama.h"
#include "speculative.h"

namespace gufo::models::nemochonk {
namespace {

constexpr std::string_view kModelId = "NemoChonk-Nano-95B";
constexpr std::string_view kStateAbi = "nemochonk-llama-v1";
constexpr std::uint32_t kDefaultContext = 16384;
constexpr std::uint32_t kDefaultUbatch = 2048;
constexpr std::uint32_t kDefaultMtpMax = 3;
constexpr cache::ComponentId kLogitsId{1};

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

struct Engine {
  llama_model* model{nullptr};
  llama_context* ctx{nullptr};
  llama_context* ctx_dft{nullptr};
  common_speculative* spec{nullptr};
  const llama_vocab* vocab{nullptr};
  common_chat_templates_ptr chat_templates;
  std::uint32_t context{kDefaultContext};
  std::uint32_t ubatch{kDefaultUbatch};
  std::uint32_t mtp_n_max{0};
  std::size_t vocab_size{0};
  std::uint64_t model_bytes{0};
  std::string reasoning_effort{"high"};
  mutable std::mutex mutex;

  ~Engine() {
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
    llama_backend_free();
  }
};

class NemochonkSlot final : public cache::Slot {
 public:
  NemochonkSlot(cache::MutationGuard& guard, std::uint32_t context)
      : guard(guard), context(context) {}
  ~NemochonkSlot() override {
    guard.BeforeRelease(kLogitsId, 0, context);
  }
  bool IsValid() const noexcept override { return !failed; }

  cache::MutationGuard& guard;
  std::uint32_t context;
  std::size_t position{0};
  std::vector<float> logits;
  std::optional<llama_token> mtp_pending;
  llama_tokens prompt_tokens;
  bool failed{false};
};

class NemochonkAdapter final : public cache::Adapter {
 public:
  NemochonkAdapter(std::uint32_t context, std::size_t vocab_size,
                   cache::Identity identity)
      : context_(context),
        identity_(std::move(identity)),
        descriptors_{{
            .id = kLogitsId,
            .layout_version = 1,
            .kind = cache::ComponentKind::kPrivateState,
            .state_bytes = vocab_size * sizeof(float),
        }} {}

  cache::Capabilities GetCapabilities() const override {
    return {.continuation = false, .persistent_encoding = false};
  }
  std::span<const cache::ComponentDescriptor> Components() const override {
    return descriptors_;
  }
  cache::Identity CompatibilityIdentity() const override { return identity_; }
  std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard& guard) override {
    return std::make_unique<NemochonkSlot>(guard, context_);
  }
  std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override {
    const auto& s = As(slot);
    return {{kLogitsId, s.position}};
  }
  std::vector<cache::Rows> PlanPrefill(const cache::Slot& slot,
                                       cache::Rows first,
                                       cache::Rows end) const override {
    const auto& s = As(slot);
    if (!s.IsValid() || first > end || end > context_) {
      throw std::invalid_argument("invalid nemochonk prefill plan");
    }
    std::vector<cache::Rows> out;
    while (first < end) {
      first += std::min<cache::Rows>(end - first, kDefaultUbatch);
      out.push_back(first);
    }
    return out;
  }
  void BeginRestore(cache::Slot&,
                    std::span<const cache::ComponentPosition>) override {
    throw std::logic_error("nemochonk does not support cache restore");
  }
  cache::Completion CapturePrivate(const cache::Slot&, cache::ComponentId,
                                   std::span<std::byte>,
                                   cache::Stream&) override {
    throw std::logic_error("nemochonk does not support cache capture");
  }
  cache::Completion CopyRowsOut(const cache::Slot&, cache::ComponentId,
                                cache::Rows, cache::Rows, std::span<std::byte>,
                                cache::Stream&) override {
    throw std::logic_error("nemochonk does not support row capture");
  }
  cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId, cache::Rows,
                               cache::Rows, std::span<const std::byte>,
                               cache::Stream&) override {
    throw std::logic_error("nemochonk does not support row restore");
  }
  cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                std::span<const std::byte>,
                                cache::Stream&) override {
    throw std::logic_error("nemochonk does not support private restore");
  }
  bool Validate(cache::Slot&,
                std::span<const cache::ComponentPosition>) override {
    throw std::logic_error("nemochonk does not support cache validate");
  }
  bool Invalidate(cache::Slot& slot) noexcept override {
    auto& s = As(slot);
    s.guard.BeforeRelease(kLogitsId, 0, context_);
    s.position = 0;
    s.logits.clear();
    s.mtp_pending.reset();
    s.prompt_tokens.clear();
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
  std::uint32_t context_;
  cache::Identity identity_;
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
       << "context_tokens=" << engine_->context << '\n';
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
                .supports_vision = false,
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = (engine_->spec != nullptr),
                .prefix_reuse = false,
            },
        .sampling_defaults = std::nullopt,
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
        .per_request_state_bytes = 0,
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes =
            std::min(ext::HostSnapshotBudgetBytes(), std::size_t{64} << 20),
        .retained_snapshot_ceiling_bytes = ext::HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  std::vector<ext::TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = ext::TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        engine_->vocab_size, [this](std::uint32_t id) {
          const auto tok = static_cast<llama_token>(id);
          return sampling::ConstraintVocabulary::Piece{
              TokenPiece(engine_->vocab, tok, true),
              llama_vocab_is_eog(engine_->vocab, tok)};
        });
  }

  std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(engine_->vocab_size);
  }

  ReasoningTags ReasoningBudgetTags() const override {
    return {"[THINK]", "[/THINK]", {"[/THINK]"}};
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
    return Render(request).prompt.str();
  }

  std::optional<std::vector<ext::TextRunnerToken>> RenderAndTokenize(
      const ext::ChatRequest& request) const override {
    const auto params = Render(request);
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

  std::string Decode(
      std::span<const ext::TextRunnerToken> tokens) const override {
    std::string out;
    for (const auto t : tokens) {
      out += TokenPiece(engine_->vocab, static_cast<llama_token>(t), false);
    }
    return out;
  }

  std::unique_ptr<ext::ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger&, std::size_t) const override {
    auto resources = std::make_unique<ext::ComponentCacheResources>();
    resources->adapter = std::make_unique<NemochonkAdapter>(
        engine_->context, engine_->vocab_size, identity_);
    resources->stream = [] { return std::make_unique<NullStream>(); };
    resources->allocate = [](const cache::PayloadRequest&)
        -> cache::ComponentCaptureBuffer {
      throw cache::ResourceExhausted();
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

  ext::TextPrefillStep Prefill(ext::TextRunnerState& state,
                               std::span<const ext::TextRunnerToken> prompt,
                               std::size_t offset,
                               std::size_t max_input_tokens) const override {
    auto& slot = RequireSlot(state);
    if (offset != slot.position) {
      throw std::logic_error("nemochonk prefill offset mismatch");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("nemochonk prefill has no input");
    }
    const std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, engine_->ubatch});
    if (offset + consumed > engine_->context) {
      throw std::invalid_argument("nemochonk prompt exceeds context");
    }
    const bool need_logits = (offset + consumed == prompt.size());

    const std::lock_guard lock(engine_->mutex);
    if (offset == 0) {
      llama_memory_clear(llama_get_memory(engine_->ctx), true);
      if (engine_->ctx_dft) {
        llama_memory_clear(llama_get_memory(engine_->ctx_dft), true);
      }
      slot.mtp_pending.reset();
      slot.prompt_tokens.clear();
      slot.prompt_tokens.reserve(prompt.size());
      for (const auto t : prompt) {
        slot.prompt_tokens.push_back(static_cast<llama_token>(t));
      }
    }

    common_batch batch(engine_->ctx);
    for (std::size_t i = 0; i < consumed; ++i) {
      const auto tok = static_cast<llama_token>(prompt[offset + i]);
      const llama_pos pos = static_cast<llama_pos>(offset + i);
      batch.add(tok, pos, 0, need_logits && (i + 1 == consumed));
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
        .piece = stop ? std::string{} : TokenPiece(engine_->vocab, ltok, true),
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
          .piece = TokenPiece(engine_->vocab, token, true),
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
      if (step.stop) {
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
      step.stop = true;
      return step;
    }
    const std::size_t avail = engine_->context - P;
    const std::size_t remaining_budget = max_tokens - step.selections.size();
    const int n_draft = static_cast<int>(std::min<std::size_t>(
        {engine_->mtp_n_max, avail > 1 ? avail - 1 : 0, remaining_budget}));

    if (n_draft <= 0) {
      EvalSingleTokenLocked(slot, q);
      slot.mtp_pending.reset();
      return step;
    }

    llama_tokens draft;
    common_speculative_get_draft_params(engine_->spec, 0) = {
        /*.drafting =*/ true,
        /*.n_max    =*/ n_draft,
        /*.pos0     =*/ static_cast<llama_pos>(P),
        /*.id_last  =*/ q,
        /*.prompt   =*/ &slot.prompt_tokens,
        /*.result   =*/ &draft,
    };
    common_speculative_draft(engine_->spec);

    // Clear any speculative draft entries from ctx_dft before verification catch-up.
    if (!llama_memory_seq_rm(llama_get_memory(engine_->ctx_dft), 0,
                             static_cast<llama_pos>(P), -1)) {
      slot.failed = true;
      throw std::runtime_error("ctx_dft seq_rm before verify failed");
    }

    if (draft.empty()) {
      EvalSingleTokenLocked(slot, q);
      slot.mtp_pending.reset();
      return step;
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
      const float* logits_k = llama_get_logits_ith(engine_->ctx, static_cast<int32_t>(k));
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
          const llama_pos rm_from = static_cast<llama_pos>(P + 1 + k);
          llama_memory_seq_rm(llama_get_memory(engine_->ctx), 0, rm_from, -1);
          llama_memory_seq_rm(llama_get_memory(engine_->ctx_dft), 0, rm_from, -1);
          common_speculative_accept(engine_->spec, 0, static_cast<uint16_t>(k));
          slot.position = P + 1 + k;
          slot.logits.clear();
          slot.mtp_pending.reset();
          return step;
        }
        if (done) {
          // t == draft[k] is already evaluated at index k + 1.
          const llama_pos rm_from = static_cast<llama_pos>(P + 2 + k);
          if (k + 1 < draft.size()) {
            llama_memory_seq_rm(llama_get_memory(engine_->ctx), 0, rm_from, -1);
            llama_memory_seq_rm(llama_get_memory(engine_->ctx_dft), 0, rm_from, -1);
          }
          const float* next_logits =
              llama_get_logits_ith(engine_->ctx, static_cast<int32_t>(k + 1));
          slot.logits.assign(next_logits, next_logits + vocab);
          common_speculative_accept(engine_->spec, 0,
                                    static_cast<uint16_t>(k + 1));
          slot.position = P + 2 + k;
          slot.mtp_pending.reset();
          return step;
        }
      } else {
        const llama_pos rm_from = static_cast<llama_pos>(P + 1 + k);
        llama_memory_seq_rm(llama_get_memory(engine_->ctx), 0, rm_from, -1);
        llama_memory_seq_rm(llama_get_memory(engine_->ctx_dft), 0, rm_from, -1);
        common_speculative_accept(engine_->spec, 0, static_cast<uint16_t>(k));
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

  common_chat_params Render(const ext::ChatRequest& request) const {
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
      cm.content = m.content;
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
            args += '"';
            args += tc.arguments[i].name;
            args += "\":";
            if (tc.arguments[i].is_string) {
              args += '"';
              args += tc.arguments[i].value;
              args += '"';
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
  const auto fail = [&](std::string msg) -> std::shared_ptr<ext::TextModelRunner> {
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
        mtp_n_max = std::min<std::uint32_t>(
            options.speculative.max_draft_tokens, 8);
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
    if (const auto* v = ext::FindOption<std::string>(options.provider_options,
                                                     "--kv-type")) {
      if (*v == "f16") {
        kv_type = GGML_TYPE_F16;
      } else if (*v == "q8_0") {
        kv_type = GGML_TYPE_Q8_0;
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

    llama_backend_init();
    auto engine = std::make_shared<Engine>();
    engine->ubatch = ubatch;
    engine->context = options.max_context ? options.max_context : kDefaultContext;
    engine->reasoning_effort = std::move(effort);
    engine->mtp_n_max = use_mtp ? mtp_n_max : 0;

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    mparams.load_mtp = use_mtp;

    engine->model = llama_model_load_from_file(options.model_path.c_str(), mparams);
    if (!engine->model) {
      return fail("llama_model_load_from_file failed for " + options.model_path);
    }
    engine->vocab = llama_model_get_vocab(engine->model);
    engine->vocab_size = static_cast<std::size_t>(llama_vocab_n_tokens(engine->vocab));
    engine->model_bytes = llama_model_size(engine->model);
    engine->chat_templates = common_chat_templates_init(engine->model, "");
    if (!engine->chat_templates) {
      return fail("common_chat_templates_init failed");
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

    Log("loaded model context=" + std::to_string(engine->context) +
        " ubatch=" + std::to_string(engine->ubatch) +
        " vocab=" + std::to_string(engine->vocab_size) +
        " mtp=" + std::to_string(engine->mtp_n_max));
    return std::make_shared<NemochonkRunner>(std::move(engine),
                                             std::move(fingerprint));
  } catch (const std::exception& e) {
    return fail(std::string("NemoChonk load failed: ") + e.what());
  }
}

}  // namespace gufo::models::nemochonk
