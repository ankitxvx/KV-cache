#include "test_common.h"
#include "kvcache/transfer_engine.h"

using namespace kvcache;

void test_bounded_queue_and_shutdown() {
    ProductionConfig cfg;
    cfg.num_layers = cfg.num_kv_heads = cfg.head_dim = 1;
    cfg.cpu_memory_bytes = 3 * cfg.block_total_bytes();
    cfg.num_transfer_threads = 1;
    cfg.max_pending_transfers = 3;
    TierManager tiers(cfg);
    TransferEngine engine(tiers, cfg);
    auto src = tiers.allocate_block();
    auto dst = tiers.allocate_block();
    auto extra = tiers.allocate_block();
    std::vector<unsigned char> data(cfg.block_total_bytes(), 42);
    TEST_ASSERT(tiers.write_block(src, data.data(), data.size()));

    // Hold the worker in its first callback while filling the queue.
    std::promise<void> entered, release;
    auto gate = release.get_future();
    std::vector<int> order;
    auto first = engine.submit({src, dst, TransferPriority::NORMAL, [&](bool) {
        entered.set_value();
        gate.wait();
    }});
    TEST_ASSERT(first.valid());
    entered.get_future().wait();
    auto batch = engine.batch_submit({
        {src, extra, TransferPriority::LOW, [&](bool ok) { if (ok) order.push_back(1); }},
        {src, dst, TransferPriority::HIGH, [&](bool ok) { if (ok) order.push_back(2); }},
        {src, dst, TransferPriority::NORMAL, {}}
    });
    tiers.free_block(src);
    bool pinned = tiers.resolve(src).valid();
    release.set_value();
    engine.shutdown();
    TEST_ASSERT(pinned);
    TEST_ASSERT(!tiers.resolve(src).valid());
    TEST_ASSERT(batch[0].valid() && batch[1].valid() && !batch[2].valid());
    TEST_ASSERT(order == std::vector<int>({2, 1}));
    TEST_ASSERT_EQ(engine.pending_count(), 0);
    TEST_ASSERT(engine.poll(batch[0]));
    TEST_ASSERT(!engine.submit({dst, extra, TransferPriority::NORMAL, {}}).valid());
    std::vector<unsigned char> result(data.size());
    TEST_ASSERT(tiers.read_block(extra, result.data(), result.size()));
    TEST_ASSERT(data == result);
}

TEST_MAIN_BEGIN("Transfer tests")
    RUN_TEST(test_bounded_queue_and_shutdown);
TEST_MAIN_END()
