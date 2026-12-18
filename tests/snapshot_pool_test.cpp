#include "src/snapshot_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gufo/ext/cache.hpp>
#include <gufo/ext/ledger.hpp>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

using namespace gufo::models::nemochonk;
namespace cache = gufo::cache;

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::shared_ptr<Snapshot> MakeSnapshot(std::size_t position,
                                       std::size_t payload_bytes) {
  auto snap = std::make_shared<Snapshot>();
  snap->position = position;
  snap->ctx_state.resize(payload_bytes, std::uint8_t{0x5A});
  return snap;
}

void WriteHandle(std::span<std::byte> bytes, std::uint64_t id,
                 std::size_t position) {
  SnapshotHandle h{
      .magic = kSnapshotHandleMagic,
      .reserved = 0,
      .id = id,
      .position = position,
  };
  std::memset(bytes.data(), 0, bytes.size());
  std::memcpy(bytes.data(), &h, sizeof(h));
}

void TestCommitEvictionAndLedgerAccounting() {
  constexpr std::size_t kBudget = 16ULL << 20;
  cache::ResourceLedger ledger({
      .total_bytes = kBudget,
      .ram_bytes = kBudget,
      .staging_bytes = 0,
      .persistence_pinned_bytes = kBudget,
  });
  auto pool = std::make_shared<SnapshotPool>();
  pool->budget_bytes = kBudget;

  {
    auto buf = MakePrivateCaptureBuffer(ledger, pool,
                                        {
                                            .component = {1},
                                            .category = cache::ResourceCategory::kPrivateState,
                                            .first = 0,
                                            .end = 128,
                                            .bytes = kStateHandleBytes,
                                        });
    auto snap = MakeSnapshot(128, 4ULL << 20);
    const std::uint64_t id = pool->Insert(snap);
    WriteHandle(buf.bytes, id, 128);

    auto payload = buf.finish();
    Require(payload.Bytes() == (4ULL << 20),
            "committed payload must report real snapshot size");
    const auto during = ledger.Snapshot();
    Require(during.ram_bytes == (4ULL << 20),
            "ledger RAM charge must reflect actual snapshot size");
    Require(pool->entries.size() == 1 && pool->total_bytes == (4ULL << 20),
            "pool must retain committed snapshot until payload destruction");
  }

  const auto after = ledger.Snapshot();
  Require(after.ram_bytes == 0 && after.total_bytes == 0,
          "ledger must return all private state bytes on eviction");
  Require(pool->entries.empty() && pool->total_bytes == 0,
          "committed snapshot must be erased from SnapshotPool on eviction");
}

void TestAbortedCaptureAfterInsertErasesHandle() {
  constexpr std::size_t kBudget = 16ULL << 20;
  cache::ResourceLedger ledger({
      .total_bytes = kBudget,
      .ram_bytes = kBudget,
      .staging_bytes = 0,
      .persistence_pinned_bytes = kBudget,
  });
  auto pool = std::make_shared<SnapshotPool>();
  pool->budget_bytes = kBudget;

  {
    auto buf = MakePrivateCaptureBuffer(ledger, pool,
                                        {
                                            .component = {1},
                                            .category = cache::ResourceCategory::kPrivateState,
                                            .first = 0,
                                            .end = 64,
                                            .bytes = kStateHandleBytes,
                                        });
    auto snap = MakeSnapshot(64, 2ULL << 20);
    const std::uint64_t id = pool->Insert(snap);
    WriteHandle(buf.bytes, id, 64);
    // Drop buf without calling finish() to simulate an aborted capture.
  }

  Require(pool->entries.empty() && pool->total_bytes == 0,
          "aborted capture after Insert must erase pool entry on destroy");
  Require(ledger.Snapshot().reserved_bytes[static_cast<std::size_t>(
              cache::ResourceCategory::kPrivateState)] == 0,
          "aborted capture must roll back ledger reservation");
}

void TestResizeFailureOnFinishCleansPoolAndLedger() {
  constexpr std::size_t kBudget = 1ULL << 20;
  cache::ResourceLedger ledger({
      .total_bytes = kBudget,
      .ram_bytes = kBudget,
      .staging_bytes = 0,
      .persistence_pinned_bytes = kBudget,
  });
  auto pool = std::make_shared<SnapshotPool>();
  pool->budget_bytes = 8ULL << 20;

  bool threw = false;
  try {
    auto buf = MakePrivateCaptureBuffer(ledger, pool,
                                        {
                                            .component = {1},
                                            .category = cache::ResourceCategory::kPrivateState,
                                            .first = 0,
                                            .end = 256,
                                            .bytes = kStateHandleBytes,
                                        });
    auto snap = MakeSnapshot(256, 2ULL << 20);  // Exceeds ledger's 1 MiB limit.
    const std::uint64_t id = pool->Insert(snap);
    WriteHandle(buf.bytes, id, 256);
    (void)buf.finish();
  } catch (const cache::ResourceExhausted&) {
    threw = true;
  }

  Require(threw, "oversized Resize in finish() must throw ResourceExhausted");
  Require(pool->entries.empty() && pool->total_bytes == 0,
          "failed finish() must erase inserted snapshot from pool");
  Require(ledger.Snapshot().ram_bytes == 0,
          "failed finish() must release ledger charge");
}

}  // namespace

int main() {
  try {
    TestCommitEvictionAndLedgerAccounting();
    TestAbortedCaptureAfterInsertErasesHandle();
    TestResizeFailureOnFinishCleansPoolAndLedger();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
