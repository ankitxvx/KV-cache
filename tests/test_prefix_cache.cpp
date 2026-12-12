#include "test_common.h"
#include "kvcache/prefix_cache.h"

using namespace kvcache;

void test_register_and_match() {
    PrefixCache cache(4);  // block_size = 4

    // Register a prefix of 8 tokens (2 blocks)
    int tokens[] = {10, 20, 30, 40, 50, 60, 70, 80};
    std::vector<BlockId> blocks = {BlockId{0}, BlockId{1}};

    cache.register_prefix(tokens, 8, blocks);
    TEST_ASSERT_EQ(cache.size(), 1);

    // Match the same prefix
    std::vector<BlockId> matched;
    int matched_tokens = cache.try_match(tokens, 8, matched);
    TEST_ASSERT_EQ(matched_tokens, 8);
    TEST_ASSERT_EQ(static_cast<int>(matched.size()), 2);
    TEST_ASSERT(matched[0] == BlockId{0});
    TEST_ASSERT(matched[1] == BlockId{1});
    TEST_ASSERT_EQ(cache.hits(), 1);
}

void test_partial_match() {
    PrefixCache cache(4);

    int tokens[] = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<BlockId> blocks = {BlockId{0}, BlockId{1}};
    cache.register_prefix(tokens, 8, blocks);

    // Query with only the first 4 tokens
    std::vector<BlockId> matched;
    int matched_tokens = cache.try_match(tokens, 4, matched);
    TEST_ASSERT_EQ(matched_tokens, 4);
    TEST_ASSERT_EQ(static_cast<int>(matched.size()), 1);
}

void test_no_match() {
    PrefixCache cache(4);

    int tokens[] = {1, 2, 3, 4};
    std::vector<BlockId> blocks = {BlockId{0}};
    cache.register_prefix(tokens, 4, blocks);

    // Different tokens — should not match
    int diff_tokens[] = {5, 6, 7, 8};
    std::vector<BlockId> matched;
    int matched_tokens = cache.try_match(diff_tokens, 4, matched);
    TEST_ASSERT_EQ(matched_tokens, 0);
    TEST_ASSERT_EQ(cache.misses(), 1);
}

void test_longest_complete_shared_prefix() {
    PrefixCache cache(4);
    int tokens[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    cache.register_prefix(tokens, 12, {BlockId{3}, BlockId{4}, BlockId{5}});

    std::vector<BlockId> matched;
    // Ten matching tokens include only two complete blocks.
    TEST_ASSERT_EQ(cache.try_match(tokens, 10, matched), 8);
    TEST_ASSERT_EQ(matched.size(), size_t{2});
    TEST_ASSERT(matched[1] == BlockId{4});

    int divergent[] = {1, 2, 3, 4, 99, 6, 7, 8};
    TEST_ASSERT_EQ(cache.try_match(divergent, 8, matched), 4);
    TEST_ASSERT_EQ(matched.size(), size_t{1});
    TEST_ASSERT(matched[0] == BlockId{3});

    int early_mismatch[] = {1, 2, 99, 4};
    TEST_ASSERT_EQ(cache.try_match(early_mismatch, 4, matched), 0);
    TEST_ASSERT(matched.empty());
    TEST_ASSERT_EQ(cache.hits(), 2);
    TEST_ASSERT_EQ(cache.misses(), 1);
}

void test_shared_prefix_registration_lifecycle() {
    PrefixCache cache(4);
    int first[] = {1, 2, 3, 4, 5, 6, 7, 8};
    int second[] = {1, 2, 3, 4, 9, 10, 11, 12};
    cache.register_prefix(first, 8, {BlockId{0}, BlockId{1}});
    cache.register_prefix(second, 8, {BlockId{2}, BlockId{3}});

    // Replacing an entry must replace the blocks used by shorter matches too.
    cache.register_prefix(first, 8, {BlockId{4}, BlockId{5}});
    TEST_ASSERT_EQ(cache.size(), 2);

    size_t second_hash = 14695981039346656037ULL;
    for (int token : second) {
        second_hash ^= static_cast<size_t>(token);
        second_hash *= 1099511628211ULL;
    }
    cache.evict(second_hash);
    TEST_ASSERT_EQ(cache.size(), 1);

    std::vector<BlockId> matched;
    TEST_ASSERT_EQ(cache.try_match(first, 4, matched), 4);
    TEST_ASSERT(matched[0] == BlockId{4});
    // The evicted entry's suffix is unavailable, but the shared prefix survives.
    TEST_ASSERT_EQ(cache.try_match(second, 8, matched), 4);
    TEST_ASSERT(matched[0] == BlockId{4});

    cache.clear();
    TEST_ASSERT_EQ(cache.try_match(first, 4, matched), 0);
    TEST_ASSERT(matched.empty());
}

void test_capacity_eviction_preserves_reused_block() {
    KVCacheConfig config;
    config.num_layers = 1;
    config.num_kv_heads = 1;
    config.head_dim = 1;
    config.block_size = 4;
    config.max_blocks = 1;
    BlockAllocator allocator(config);
    PrefixCache cache(config.block_size, &allocator, 1);
    const auto block = allocator.allocate();
    TEST_ASSERT(block.valid());

    int first[] = {1, 2, 3, 4};
    int second[] = {5, 6, 7, 8};
    cache.register_prefix(first, 4, {block});
    allocator.unref(block);
    TEST_ASSERT_EQ(allocator.get_ref_count(block), 1);

    cache.register_prefix(second, 4, {block});
    TEST_ASSERT_EQ(allocator.get_ref_count(block), 1);
    std::vector<BlockId> matched;
    TEST_ASSERT_EQ(cache.try_match(first, 4, matched), 0);
    TEST_ASSERT_EQ(cache.try_match(second, 4, matched), 4);
    TEST_ASSERT(matched[0] == block);

    TEST_ASSERT(cache.evict_one());
    TEST_ASSERT_EQ(allocator.num_free(), 1);
    TEST_ASSERT_EQ(cache.try_match(second, 4, matched), 0);
}

void test_partial_block_not_registered() {
    PrefixCache cache(4);

    // 6 tokens — only 4 (1 full block) should be registered
    int tokens[] = {1, 2, 3, 4, 5, 6};
    std::vector<BlockId> blocks = {BlockId{0}};
    cache.register_prefix(tokens, 6, blocks);

    // Query all 6 — should only match 4
    std::vector<BlockId> matched;
    int matched_tokens = cache.try_match(tokens, 6, matched);
    TEST_ASSERT_EQ(matched_tokens, 4);
}

void test_evict_prefix() {
    PrefixCache cache(4);

    int tokens[] = {1, 2, 3, 4};
    std::vector<BlockId> blocks = {BlockId{0}};
    cache.register_prefix(tokens, 4, blocks);
    TEST_ASSERT_EQ(cache.size(), 1);

    // Clear all
    cache.clear();
    TEST_ASSERT_EQ(cache.size(), 0);

    std::vector<BlockId> matched;
    int matched_tokens = cache.try_match(tokens, 4, matched);
    TEST_ASSERT_EQ(matched_tokens, 0);
}

void test_empty_input() {
    PrefixCache cache(4);

    std::vector<BlockId> matched;
    int n = cache.try_match(nullptr, 0, matched);
    TEST_ASSERT_EQ(n, 0);

    cache.register_prefix(nullptr, 0, {});
    TEST_ASSERT_EQ(cache.size(), 0);
}

void test_long_prefix_boundaries() {
    PrefixCache cache(16, nullptr, 1);
    std::vector<int> tokens(32768, 1);
    std::vector<BlockId> blocks(2048, BlockId{7});
    std::vector<BlockId> matched;
    cache.register_prefix(tokens.data(), 32768, blocks);
    tokens[16385] = 2;
    TEST_ASSERT_EQ(cache.try_match(tokens.data(), 32768, matched), 16384);
    TEST_ASSERT_EQ(matched.size(), 1024u);
    tokens[0] = 3;
    TEST_ASSERT_EQ(cache.try_match(tokens.data(), 32768, matched), 0);
    cache.register_prefix(tokens.data(), 32768, blocks);
    TEST_ASSERT_EQ(cache.try_match(tokens.data(), 32768, matched), 32768);
    tokens[0] = 1;
    TEST_ASSERT_EQ(cache.try_match(tokens.data(), 32768, matched), 0);
}

TEST_MAIN_BEGIN("PrefixCache Tests")
    RUN_TEST(test_long_prefix_boundaries);
    prev_failed = g_tests_failed;
    RUN_TEST(test_register_and_match);
    prev_failed = g_tests_failed;
    RUN_TEST(test_partial_match);
    prev_failed = g_tests_failed;
    RUN_TEST(test_longest_complete_shared_prefix);
    prev_failed = g_tests_failed;
    RUN_TEST(test_shared_prefix_registration_lifecycle);
    prev_failed = g_tests_failed;
    RUN_TEST(test_capacity_eviction_preserves_reused_block);
    prev_failed = g_tests_failed;
    RUN_TEST(test_no_match);
    prev_failed = g_tests_failed;
    RUN_TEST(test_partial_block_not_registered);
    prev_failed = g_tests_failed;
    RUN_TEST(test_evict_prefix);
    prev_failed = g_tests_failed;
    RUN_TEST(test_empty_input);
    prev_failed = g_tests_failed;
TEST_MAIN_END()
