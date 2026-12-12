#include "kvcache/cache_manager.h"
#include "kvcache/quantization.h"
#include "kvcache/tier_manager.h"

namespace kvcache {

KVCacheManager::Offload::~Offload() {
    for (auto page : pages) if (page.valid()) tiers->free_block(page);
}

bool KVCacheManager::is_offloaded(SequenceId id) const {
    std::shared_lock lock(mutex_);
    return offloaded_.count(id.value) != 0;
}

Status KVCacheManager::offload(SequenceId id, std::shared_ptr<TierManager> tiers, TierType target) {
    std::unique_lock lock(mutex_);
    auto* seq = find_sequence(id);
    if (!seq) return Status::ERROR_SEQUENCE_NOT_FOUND;
    if (!tiers || !seq->complete() || !seq->num_tokens()) return Status::ERROR_INVALID_ARGUMENT;
    const auto& c = tiers->config();
    if (c.num_layers != config_.num_layers || c.num_kv_heads != config_.num_kv_heads ||
        c.head_dim != config_.head_dim || c.dtype != config_.dtype || c.block_size != config_.block_size)
        return Status::ERROR_INVALID_ARGUMENT;

    // Commit only after every page has a durable owner in the destination tier.
    auto saved = std::make_unique<Offload>();
    saved->tiers = tiers;
    auto& table = seq->table_;
    saved->pages.resize(table.num_blocks());
    const size_t bytes = allocator_->block_bytes();
    const size_t slot = c.kv_pair_bytes_per_token() / 2;
    std::vector<uint8_t> tail;
    for (int i = 0; i < table.num_blocks(); ++i) {
        auto block = table.blocks()[i];
        if (!block.valid()) continue;
        auto& page = saved->pages[i];
        page = tiers->allocate_in_tier(target);
        if (!page.valid()) return Status::ERROR_OUT_OF_MEMORY;
        auto* data = static_cast<const uint8_t*>(allocator_->get_block_ptr(block));
        const int count = std::min(c.block_size, seq->num_tokens() - i * c.block_size);
        if (count < c.block_size) {
            // Never send unused bytes from a previous owner to disk.
            tail.resize(bytes);
            for (size_t pos = 0; pos < bytes; pos += slot * c.block_size)
                std::memcpy(tail.data() + pos, data + pos, slot * count);
            data = tail.data();
        }
        if (!tiers->write_block(page, data, bytes)) return Status::ERROR_INTERNAL;
    }
    offloaded_.emplace(id.value, std::move(saved));
    for (int i = 0; i < table.num_blocks(); ++i) {
        allocator_->unref(table.blocks()[i]);
        table.set_block(i, {});
    }
    return Status::OK;
}

Status KVCacheManager::resume(SequenceId id) {
    std::unique_lock lock(mutex_);
    auto it = offloaded_.find(id.value);
    if (it == offloaded_.end()) return Status::ERROR_INVALID_ARGUMENT;
    auto& saved = *it->second;
    auto& seq = *sequences_.at(id.value);
    auto& table = seq.table_;
    // Keep the backing pages intact on capacity failure or a transfer exception.
    const auto needed = std::count_if(saved.pages.begin(), saved.pages.end(),
                                      [](TieredBlockId page) { return page.valid(); });
    while (allocator_->num_free() < needed && prefix_cache_->evict_one()) {}
    if (allocator_->num_free() < needed) return Status::ERROR_OUT_OF_MEMORY;
    std::vector<BlockId> blocks(saved.pages.size());
    auto rollback = [&] { for (auto b : blocks) allocator_->unref(b); };
    try {
        for (int i = 0; i < table.num_blocks(); ++i) {
            if (!saved.pages[i].valid()) continue;
            blocks[i] = allocator_->allocate();
            if (!blocks[i].valid()) {
                rollback();
                return Status::ERROR_OUT_OF_MEMORY;
            }
            if (!saved.tiers->read_block(saved.pages[i], allocator_->get_block_ptr(blocks[i]),
                                          allocator_->block_bytes())) {
                rollback();
                return Status::ERROR_INTERNAL;
            }
            allocator_->set_used_slots(blocks[i], std::min(config_.block_size,
                seq.num_tokens() - i * config_.block_size));
        }
    } catch (...) {
        rollback();
        throw;
    }
    for (int i = 0; i < table.num_blocks(); ++i) table.set_block(i, blocks[i]);
    offloaded_.erase(it);
    return Status::OK;
}

Status KVCacheManager::with_gpu_layer(SequenceId id, int layer,
                                      const std::function<Status(const GpuLayer&)>& consume) const {
    std::shared_lock lock(mutex_);
    auto it = offloaded_.find(id.value);
    if (it == offloaded_.end() || !consume || layer < 0 || layer >= config_.num_layers ||
        config_.dtype == DataType::INT8) return Status::ERROR_INVALID_ARGUMENT;
    const auto& seq = *sequences_.at(id.value);
    auto& saved = *it->second;
    auto* gpu = saved.tiers->gpu_allocator();
    if (!gpu || seq.has_evictions()) return Status::ERROR_INVALID_ARGUMENT;

    struct Pins {
        TierManager& tiers;
        const std::vector<TieredBlockId>& pages;
        size_t count = 0;
        ~Pins() {
            for (size_t i = 0; i < count; ++i) tiers.unpin_pair(pages[i], pages[i]);
        }
    } pins{*saved.tiers, saved.pages};
    GpuLayer view{gpu->get_block_ptr({0}), config_.dtype, gpu->is_cuda_backed(), seq.num_tokens(), {}};
    view.block_table.reserve(saved.pages.size());
    for (auto page : saved.pages) {
        if (!pins.tiers.pin_pair(page, page)) return Status::ERROR_BLOCK_NOT_FOUND;
        ++pins.count;
        auto current = pins.tiers.resolve(page);
        if (current.tier != TierType::GPU_VRAM) return Status::ERROR_BLOCK_NOT_FOUND;
        // Each all-layer block is a consecutive run of single-layer kernel pages.
        const int64_t index = int64_t(current.block_id.value) * config_.num_layers + layer;
        if (index > std::numeric_limits<int>::max()) return Status::ERROR_INVALID_ARGUMENT;
        view.block_table.push_back(static_cast<int>(index));
    }
    return consume(view);
}

Status KVCacheManager::attention(SequenceId id, int layer, const std::vector<float>& query,
                                 float scale, std::vector<float>& output) const {
    std::shared_lock lock(mutex_);
    auto* seq = find_sequence(id);
    if (!seq) return Status::ERROR_SEQUENCE_NOT_FOUND;
    const size_t dim = config_.head_dim;
    const size_t width = config_.num_kv_heads * dim;
    if (layer < 0 || layer >= config_.num_layers || query.empty() || query.size() % width ||
        !std::isfinite(scale) || config_.dtype == DataType::INT8)
        return Status::ERROR_INVALID_ARGUMENT;

    // Online softmax over live slots. Convert each KV element once per token,
    // regardless of how many query heads share it.
    const size_t heads = query.size() / dim;
    const size_t group = heads / config_.num_kv_heads;
    std::vector<float> result(query.size()), sums(heads), maxima(heads, -INFINITY);
    std::vector<float> k, v;
    if (config_.dtype == DataType::FP16) { k.resize(width); v.resize(width); }
    for (int t = 0; t < seq->num_tokens_at_layer(layer); ++t) {
        auto pair = seq->get_kv(layer, t, *allocator_);
        if (!pair.valid()) continue;
        auto key = static_cast<const float*>(pair.key);
        auto value = static_cast<const float*>(pair.value);
        if (config_.dtype == DataType::FP16) {
            Quantizer::fp16_to_fp32_bulk(static_cast<const uint16_t*>(pair.key), k.data(), width);
            Quantizer::fp16_to_fp32_bulk(static_cast<const uint16_t*>(pair.value), v.data(), width);
            key = k.data();
            value = v.data();
        }
        for (size_t h = 0; h < heads; ++h) {
            const size_t base = h / group * dim;
            float dot = 0;
            for (size_t d = 0; d < dim; ++d) dot += query[h * dim + d] * key[base + d];
            const float score = dot * scale;
            const float peak = std::max(maxima[h], score);
            const float correction = std::exp(maxima[h] - peak);
            const float weight = std::exp(score - peak);
            sums[h] = sums[h] * correction + weight;
            maxima[h] = peak;
            for (size_t d = 0; d < dim; ++d) {
                float& x = result[h * dim + d];
                x = x * correction + weight * value[base + d];
            }
        }
    }
    if (!sums.front()) return Status::ERROR_TOKEN_OUT_OF_RANGE;
    for (size_t h = 0; h < heads; ++h)
        for (size_t d = 0; d < dim; ++d) result[h * dim + d] /= sums[h];
    output.swap(result);
    return Status::OK;
}

} // namespace kvcache
