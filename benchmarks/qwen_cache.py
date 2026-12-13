"""Sequential, batch-one Qwen cache adapter for Transformers 4.53.3."""
from pathlib import Path
import sys

import torch
from transformers.cache_utils import Cache, DynamicCache, StaticCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "out/qwen"))
from _qwen_pages import plan

PAGE = 16
MODES = ("dynamic", "static", "pageforge")


class LiveStaticCache(StaticCache):
    """Keep native static writes but expose the same live attention extent as DynamicCache."""
    is_compileable = False
    get_mask_sizes = Cache.get_mask_sizes

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lengths = [0] * len(self.key_cache)

    def get_seq_length(self, layer_idx=0):
        return self.lengths[layer_idx]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        k, v = super().update(key_states, value_states, layer_idx, cache_kwargs)
        self.lengths[layer_idx] += key_states.shape[-2]
        end = self.lengths[layer_idx]
        return k[:, :, :end], v[:, :, :end]


class PagedCache(Cache):
    """Map successive token positions into pages. Gather only for the SDPA API."""

    def __init__(self, config, capacity, device, dtype, *, gather=True):
        super().__init__()
        slots = plan(capacity, PAGE)
        self.slots = torch.tensor(slots, device=device, dtype=torch.long)
        self.lengths = [0] * config.num_hidden_layers
        self.gather = gather
        self.capacity = capacity
        dim = config.hidden_size // config.num_attention_heads
        # Flatten [page, slot] into one dimension. Pages cross neither head nor layer.
        self.pool = torch.empty((config.num_hidden_layers, 2, config.num_key_value_heads,
                                 capacity, dim), device=device, dtype=dtype)

    def get_seq_length(self, layer_idx=0):
        return self.lengths[layer_idx]

    def get_max_cache_shape(self):
        return self.capacity

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        start = self.lengths[layer_idx]
        end = start + key_states.shape[-2]
        if key_states.shape[0] != 1 or key_states.shape != value_states.shape:
            raise ValueError("Expected one sequence and matching K/V shapes")
        if end > self.capacity:
            raise ValueError("Paged cache capacity exceeded")
        # Logical positions are consecutive in this runner. No device-to-host scalar reads.
        ids = self.slots[start:end]
        keys, values = self.pool[layer_idx].unbind(0)
        keys.index_copy_(1, ids, key_states[0])
        values.index_copy_(1, ids, value_states[0])
        self.lengths[layer_idx] = end
        if not self.gather:
            return None  # Append-only microbenchmark, never used by the model.
        if start == 0:
            return key_states, value_states
        return self.read(layer_idx)

    def read(self, layer):
        ids = self.slots[:self.lengths[layer]]
        keys, values = self.pool[layer].index_select(2, ids).unbind(0)
        return keys.unsqueeze(0), values.unsqueeze(0)


def make_cache(mode, config, capacity, device="cuda", *, gather=True):
    if mode == "dynamic":
        return DynamicCache()
    if mode == "static":
        cls = LiveStaticCache if gather else StaticCache
        return cls(config, max_batch_size=1, max_cache_len=capacity,
                   device=device, dtype=torch.float16)
    if mode == "pageforge":
        return PagedCache(config, capacity, device, torch.float16, gather=gather)
    raise ValueError(mode)
