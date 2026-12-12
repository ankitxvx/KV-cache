#include "kvcache/prefix_cache.h"
#include <algorithm>
#include <stdexcept>

namespace kvcache {

PrefixCache::PrefixCache(int block_size, BlockAllocator* allocator, size_t max_entries)
    : block_size_(block_size), allocator_(allocator), max_entries_(max_entries)
{
    if (block_size <= 0) throw std::invalid_argument("block_size must be positive");
}

PrefixCache::~PrefixCache() { clear(); }

void PrefixCache::release(const PrefixEntry& entry) {
    if (allocator_) {
        for (auto block : entry.block_ids) allocator_->unref(block);
    }
}

bool PrefixCache::evict_one() {
    if (cache_.empty()) return false;
    evict(cache_.begin()->first);
    return true;
}

static constexpr size_t fnv_basis = 14695981039346656037ULL;

size_t PrefixCache::extend_hash(size_t hash, const int* block) const {
    for (int i = 0; i < block_size_; ++i) {
        hash ^= static_cast<size_t>(block[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::vector<size_t> PrefixCache::prefix_hashes(const int* tokens, size_t blocks, uint64_t context) const {
    std::vector<size_t> hashes(blocks);
    size_t hash = fnv_basis ^ context;
    for (size_t i = 0; i < blocks; ++i) {
        hash = extend_hash(hash, tokens + i * block_size_);
        hashes[i] = hash;
    }
    return hashes;
}

int PrefixCache::try_match(const int* token_ids, int length,
                           std::vector<BlockId>& out_blocks, uint64_t context) const {
    out_blocks.clear();
    if (!token_ids || length <= 0 || cache_.empty()) {
        ++misses_;
        return 0;
    }

    const auto hashes = prefix_hashes(token_ids, length / block_size_, context);
    for (int num_blocks = length / block_size_; num_blocks > 0; --num_blocks) {
        const int prefix_len = num_blocks * block_size_;
        const auto candidates = prefix_index_.equal_range(hashes[num_blocks - 1]);
        for (auto candidate = candidates.first; candidate != candidates.second; ++candidate) {
            const auto found = cache_.find(candidate->second);
            if (found == cache_.end()) continue;
            const auto& entry = found->second;
            if (entry.context != context || entry.block_ids.size() < static_cast<size_t>(num_blocks) ||
                !std::equal(token_ids, token_ids + prefix_len, entry.token_ids.begin())) {
                continue;
            }
            out_blocks.assign(entry.block_ids.begin(), entry.block_ids.begin() + num_blocks);
            ++hits_;
            return prefix_len;
        }
    }

    ++misses_;
    return 0;
}

void PrefixCache::register_prefix(const int* token_ids, int length,
                                  const std::vector<BlockId>& block_ids, uint64_t context) {
    if (!token_ids || length <= 0 || max_entries_ == 0) return;

    const auto num_blocks = std::min(static_cast<size_t>(length / block_size_), block_ids.size());
    if (num_blocks == 0) return;
    const int token_count = static_cast<int>(num_blocks) * block_size_;
    const auto hashes = prefix_hashes(token_ids, num_blocks, context);
    const size_t hash = hashes.back();

    PrefixEntry entry;
    entry.context = context;
    entry.token_ids.assign(token_ids, token_ids + token_count);
    entry.block_ids.assign(block_ids.begin(), block_ids.begin() + num_blocks);
    if (allocator_) {
        for (auto block : entry.block_ids) {
            if (allocator_->get_ref_count(block) == 0) return;
        }
    }

    // Prepare index nodes before changing ownership of any cached blocks.
    decltype(prefix_index_) new_index;
    for (auto prefix : hashes) new_index.emplace(prefix, hash);
    prefix_index_.reserve(prefix_index_.size() + new_index.size());

    // Pin new blocks before capacity eviction or replacement can release them.
    if (allocator_) {
        for (auto block : entry.block_ids) allocator_->ref(block);
    }
    auto existing = cache_.find(hash);
    if (existing == cache_.end()) {
        try {
            while (cache_.size() >= max_entries_) evict_one();
            existing = cache_.try_emplace(hash).first;
        } catch (...) {
            release(entry);
            throw;
        }
    } else {
        remove_index_entries(hash, existing->second);
        release(existing->second);
    }
    existing->second = std::move(entry);
    prefix_index_.merge(new_index);
}

void PrefixCache::remove_index_entries(size_t hash, const PrefixEntry& entry) {
    size_t prefix = fnv_basis ^ entry.context;
    for (size_t block = 0; block < entry.block_ids.size(); ++block) {
        prefix = extend_hash(prefix, entry.token_ids.data() + block * block_size_);
        const auto candidates = prefix_index_.equal_range(prefix);
        for (auto it = candidates.first; it != candidates.second;) {
            if (it->second == hash) {
                it = prefix_index_.erase(it);
            } else {
                ++it;
            }
        }
    }
}

void PrefixCache::evict(size_t hash) {
    const auto entry = cache_.find(hash);
    if (entry == cache_.end()) return;
    remove_index_entries(hash, entry->second);
    release(entry->second);
    cache_.erase(entry);
}

void PrefixCache::clear() {
    prefix_index_.clear();
    for (const auto& pair : cache_) release(pair.second);
    cache_.clear();
    hits_ = 0;
    misses_ = 0;
}

} // namespace kvcache
