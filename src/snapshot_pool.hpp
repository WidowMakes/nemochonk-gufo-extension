#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gufo/ext/cache.hpp>
#include <gufo/ext/ledger.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

namespace gufo::models::nemochonk {

inline constexpr std::size_t kStateHandleBytes = 64;
inline constexpr std::uint32_t kSnapshotHandleMagic = 0x4E43484B;  // "NCHK"

struct Snapshot {
  std::size_t position{0};
  std::vector<std::uint8_t> ctx_state;
  std::vector<std::uint8_t> dft_state;
  std::vector<std::uint8_t> spec_state;
  std::vector<float> logits;
  std::vector<std::int32_t> prompt_tokens;

  [[nodiscard]] std::size_t bytes() const noexcept {
    return ctx_state.size() + dft_state.size() + spec_state.size() +
           logits.size() * sizeof(float) +
           prompt_tokens.size() * sizeof(std::int32_t);
  }
};

struct SnapshotHandle {
  std::uint32_t magic{kSnapshotHandleMagic};
  std::uint32_t reserved{0};
  std::uint64_t id{0};
  std::uint64_t position{0};
};
static_assert(sizeof(SnapshotHandle) <= kStateHandleBytes);

struct SnapshotPool {
  std::mutex mutex;
  std::uint64_t next_id{1};
  std::size_t total_bytes{0};
  std::size_t budget_bytes{0};
  std::size_t last_snapshot_bytes{0};
  std::unordered_map<std::uint64_t, std::shared_ptr<const Snapshot>> entries;

  std::uint64_t Insert(std::shared_ptr<const Snapshot> snap) {
    const std::lock_guard lock(mutex);
    const std::size_t snap_bytes = snap->bytes();
    if (budget_bytes > 0 && !entries.empty() &&
        total_bytes + snap_bytes > budget_bytes) {
      throw cache::ResourceExhausted();
    }
    const std::uint64_t id = next_id++;
    entries.emplace(id, std::move(snap));
    total_bytes += snap_bytes;
    last_snapshot_bytes = snap_bytes;
    return id;
  }

  std::shared_ptr<const Snapshot> Lookup(std::uint64_t id) {
    const std::lock_guard lock(mutex);
    const auto it = entries.find(id);
    return it == entries.end() ? nullptr : it->second;
  }

  void Erase(std::uint64_t id) noexcept {
    const std::lock_guard lock(mutex);
    const auto it = entries.find(id);
    if (it != entries.end()) {
      const std::size_t snap_bytes = it->second->bytes();
      total_bytes = total_bytes >= snap_bytes ? total_bytes - snap_bytes : 0;
      entries.erase(it);
    }
  }

  [[nodiscard]] bool CanCapture(const cache::ResourceLedger& ledger) {
    const std::lock_guard lock(mutex);
    if (budget_bytes == 0) {
      return false;
    }
    if (entries.empty()) {
      return true;
    }
    const std::size_t expected =
        std::max<std::size_t>(last_snapshot_bytes, kStateHandleBytes);
    if (total_bytes + expected > budget_bytes) {
      return false;
    }
    const auto lim = ledger.Limits();
    const auto snap = ledger.Snapshot();
    const std::size_t ram_avail =
        lim.ram_bytes > snap.ram_bytes ? lim.ram_bytes - snap.ram_bytes : 0;
    const std::size_t total_avail = lim.total_bytes > snap.total_bytes
                                        ? lim.total_bytes - snap.total_bytes
                                        : 0;
    return ram_avail >= expected && total_avail >= expected;
  }
};

struct CaptureOwner {
  std::shared_ptr<SnapshotPool> pool;
  std::vector<std::byte> handle_copy;

  ~CaptureOwner() {
    if (pool && handle_copy.size() >= sizeof(SnapshotHandle)) {
      SnapshotHandle h{};
      std::memcpy(&h, handle_copy.data(), sizeof(h));
      if (h.magic == kSnapshotHandleMagic && h.id != 0) {
        pool->Erase(h.id);
      }
    }
  }
};

[[nodiscard]] inline cache::ComponentCaptureBuffer MakePrivateCaptureBuffer(
    cache::ResourceLedger& ledger, const std::shared_ptr<SnapshotPool>& pool,
    const cache::PayloadRequest& request) {
  if (!pool || pool->budget_bytes == 0 || request.bytes == 0 ||
      request.bytes > kStateHandleBytes) {
    throw cache::ResourceExhausted();
  }
  auto reservation = std::make_shared<cache::ResourceReservation>(
      ledger.Reserve(request.category, request.bytes));
  auto owner = std::make_shared<CaptureOwner>();
  owner->pool = pool;
  owner->handle_copy.assign(request.bytes, std::byte{0});
  const std::span<std::byte> bytes(owner->handle_copy);
  return {
      bytes,
      [reservation, owner]() {
        auto charge = reservation->Convert();
        if (owner->handle_copy.size() >= sizeof(SnapshotHandle)) {
          SnapshotHandle h{};
          std::memcpy(&h, owner->handle_copy.data(), sizeof(h));
          if (h.magic == kSnapshotHandleMagic && h.id != 0) {
            if (auto snap = owner->pool->Lookup(h.id)) {
              const std::size_t actual_bytes = std::max<std::size_t>(
                  snap->bytes(), owner->handle_copy.size());
              if (actual_bytes != owner->handle_copy.size()) {
                charge.Resize(actual_bytes);
              }
            }
          }
        }
        std::shared_ptr<const void> alias(owner, owner->handle_copy.data());
        return cache::Payload::Committed(std::move(charge), std::move(alias));
      },
      owner.get(),
      {}};
}

}  // namespace gufo::models::nemochonk
