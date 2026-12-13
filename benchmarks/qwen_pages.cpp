// PyTorch owns GPU storage. Use the core allocator and table to plan a single
// request's physical slots before timing. No Python or CUDA dependency in core.
#include "kvcache/block_allocator.h"
#include "kvcache/block_table.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace {
std::vector<int> plan(int capacity, int page_size) {
    using namespace kvcache;
    if (capacity <= 0 || page_size <= 0 || capacity % page_size)
        throw std::invalid_argument("Expected positive, page-aligned capacity");
    KVCacheConfig config;
    config.block_size = page_size;
    config.max_blocks = capacity / page_size;
    // Minimal placeholder storage. No model data passes through this CPU pool.
    config.num_layers = config.num_kv_heads = config.head_dim = 1;
    config.dtype = DataType::INT8;
    BlockAllocator allocator(config);
    BlockTable table(page_size);
    std::vector<int> slots;
    slots.reserve(capacity);
    for (int i = 0; i < capacity; ++i) {
        BlockId block;
        int offset;
        if (table.append_slot(allocator, block, offset) != Status::OK)
            throw std::runtime_error("PageForge allocation failed");
        slots.push_back(table.get_physical_block(i).value * page_size + offset);
    }
    table.free_all(allocator);
    return slots;
}
}

PYBIND11_MODULE(_qwen_pages, m) {
    m.def("plan", &plan);
}
