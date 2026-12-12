#include "test_common.h"
#include "kvcache/cache_manager.h"
#include "kvcache/quantization.h"
#include "kvcache/tier_manager.h"
#include <chrono>
#include <cstdio>
#include <future>

using namespace kvcache;

static ProductionConfig tiny() {
    ProductionConfig c;
    c.num_layers = 2;
    c.num_kv_heads = 1;
    c.head_dim = 2;
    c.block_size = 2;
    c.cpu_memory_bytes = 2 * c.block_total_bytes();
    return c;
}

static Status append(KVCacheManager& cache, SequenceId id, float x) {
    uint16_t key[] = {Quantizer::fp32_to_fp16(x), 0};
    uint16_t val[] = {0, Quantizer::fp32_to_fp16(x)};
    return cache.append_kv_all_layers(id, {val, key}, {key, val});
}

void test_direct_attention() {
    auto c = tiny().to_kvcache_config();
    c.eviction_policy = EvictionType::LRU;
    KVCacheManager cache(c);
    cache.create_sequence({1});
    for (int i = 0; i < 3; ++i) TEST_ASSERT_EQ(append(cache, {1}, i), Status::OK);
    auto read = [&]() {
        std::vector<float> out;
        return cache.attention({1}, 1, {1,0,-1,0}, 1, out) == Status::OK &&
               out.size() == 4 && std::abs(out[1] - 1.57521f) < 1e-5f &&
               std::abs(out[3] - 0.42479f) < 1e-5f;
    };
    auto task = std::async(std::launch::async, read);
    TEST_ASSERT(read());
    TEST_ASSERT(task.get());
    std::vector<float> out;
    TEST_ASSERT_EQ(cache.attention({1}, 0, {1}, 1, out), Status::ERROR_INVALID_ARGUMENT);
    TEST_ASSERT_EQ(cache.evict({1}, 1), 1);
    TEST_ASSERT_EQ(cache.attention({1}, 0, {0,0}, 1, out), Status::OK);
    TEST_ASSERT_NEAR(out[0], 1.5f, 1e-6f);

    c.dtype = DataType::FP32;
    KVCacheManager fp(c);
    fp.create_sequence({2});
    float k[] = {1,2}, v[] = {3,4};
    TEST_ASSERT_EQ(fp.append_kv({2}, 0, k, v), Status::OK);
    TEST_ASSERT_EQ(fp.attention({2}, 0, {1,0}, 1, out), Status::OK);
    TEST_ASSERT(out == std::vector<float>({3,4}));
}

void test_offload_and_retry() {
    auto c = tiny();
    KVCacheManager cache(c.to_kvcache_config());
    cache.create_sequence({1});
    for (int i = 0; i < 3; ++i) TEST_ASSERT_EQ(append(cache, {1}, i), Status::OK);
    auto tiers = std::make_shared<TierManager>(c);
    const auto cpu = TierType::CPU_DRAM;
    auto reserved = tiers->allocate_block();
    TEST_ASSERT_EQ(cache.offload({1}, tiers, cpu), Status::ERROR_OUT_OF_MEMORY);
    TEST_ASSERT_EQ(tiers->get_total_stats().used_blocks, 1);
    TEST_ASSERT(cache.get_kv({1}, 1, 2).valid());
    tiers->free_block(reserved);
    TEST_ASSERT_EQ(cache.offload({1}, tiers, cpu), Status::OK);
    TEST_ASSERT_EQ(cache.get_stats().used_blocks, 0);
    TEST_ASSERT(cache.is_offloaded({1}));
    TEST_ASSERT_EQ(cache.get_num_tokens({1}), 3);
    TEST_ASSERT(append(cache, {1}, 4) != Status::OK);
    cache.create_sequence({2});
    TEST_ASSERT_EQ(append(cache, {2}, 9), Status::OK);
    TEST_ASSERT_EQ(cache.resume({1}), Status::ERROR_OUT_OF_MEMORY);
    TEST_ASSERT_EQ(cache.get_stats().used_blocks, 1);
    cache.free_sequence({2});
    TEST_ASSERT_EQ(cache.resume({1}), Status::OK);
    TEST_ASSERT_EQ(tiers->get_total_stats().used_blocks, 0);
    TEST_ASSERT_EQ(append(cache, {1}, 3), Status::OK);
    std::vector<float> k, v;
    std::vector<int> pos;
    TEST_ASSERT_EQ(cache.export_layer({1}, 1, k, v, pos), Status::OK);
    TEST_ASSERT(v == std::vector<float>({0,0,0,1,0,2,0,3}));
}

void test_ssd_and_context() {
    auto c = tiny();
    c.enable_ssd = true;
    c.ssd_capacity_bytes = c.cpu_memory_bytes;
    c.ssd_cache_path = "test-pages-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()) + ".dat";
    struct Cleanup { std::string path; ~Cleanup() { std::remove(path.c_str()); } } file{c.ssd_cache_path};
    auto tiers = std::make_shared<TierManager>(c);
    KVCacheManager cache(c.to_kvcache_config());
    cache.create_sequence({1}, 100);
    TEST_ASSERT_EQ(append(cache, {1}, 5), Status::OK);
    TEST_ASSERT_EQ(append(cache, {1}, 6), Status::OK);
    TEST_ASSERT_EQ(cache.offload({1}, tiers, TierType::NVME_SSD), Status::OK);
    TEST_ASSERT_EQ(cache.resume({1}), Status::OK);
    std::vector<float> out;
    TEST_ASSERT_EQ(cache.attention({1}, 1, {0,0}, 1, out), Status::OK);
    TEST_ASSERT_NEAR(out[1], 5.5f, 1e-6f);
    int tokens[] = {4,5};
    cache.fork_sequence({1}, {2});
    cache.register_prefix({2}, tokens, 2);
    cache.create_sequence({3}, 101);
    cache.create_sequence({4}, 100);
    TEST_ASSERT_EQ(cache.try_prefix_match({3}, tokens, 2), 0);
    TEST_ASSERT_EQ(cache.try_prefix_match({4}, tokens, 2), 2);
    TEST_ASSERT_EQ(cache.offload({4}, tiers, TierType::NVME_SSD), Status::OK);
    cache.free_sequence({4});
    TEST_ASSERT_EQ(tiers->get_total_stats().used_blocks, 0);
}

void test_gpu_layer_mapping() {
    auto c = tiny();
    c.enable_gpu = true;
    c.allow_gpu_emulation = true;
    c.gpu_memory_bytes = c.cpu_memory_bytes;
    auto tiers = std::make_shared<TierManager>(c);
    KVCacheManager cache(c.to_kvcache_config());
    cache.create_sequence({1});
    for (int i = 0; i < 3; ++i) TEST_ASSERT_EQ(append(cache, {1}, i + 1), Status::OK);
    TEST_ASSERT_EQ(cache.offload({1}, tiers, TierType::GPU_VRAM), Status::OK);
    auto status = cache.with_gpu_layer({1}, 1, [&](const KVCacheManager::GpuLayer& view) {
        if (!view.pool || view.tokens != 3 || view.block_table.size() != 2 ||
            view.dtype != DataType::FP16) return Status::ERROR_INTERNAL;
        if (!view.device_memory) {
            auto* pool = static_cast<const uint16_t*>(view.pool);
            for (int t = 0; t < 3; ++t) {
                size_t base = view.block_table[t / 2] * 8 + (t % 2) * 2;
                if (Quantizer::fp16_to_fp32(pool[base]) != t + 1 ||
                    Quantizer::fp16_to_fp32(pool[base + 5]) != t + 1)
                    return Status::ERROR_INTERNAL;
            }
        }
        return Status::OK;
    });
    TEST_ASSERT_EQ(status, Status::OK);
    TEST_ASSERT_EQ(cache.resume({1}), Status::OK);
    TEST_ASSERT_EQ(tiers->get_total_stats().used_blocks, 0);
}

TEST_MAIN_BEGIN("Cache runtime")
    RUN_TEST(test_gpu_layer_mapping);
    prev_failed = g_tests_failed;
    RUN_TEST(test_direct_attention);
    prev_failed = g_tests_failed;
    RUN_TEST(test_offload_and_retry);
    prev_failed = g_tests_failed;
    RUN_TEST(test_ssd_and_context);
TEST_MAIN_END()
