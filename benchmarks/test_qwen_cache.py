"""CPU tests for mapping and KV equivalence. Build the extension first."""
import unittest

import torch
from transformers import Qwen2Config

from qwen_cache import PAGE, MODES, make_cache, plan


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.config = Qwen2Config(num_attention_heads=4, num_key_value_heads=2,
                                  hidden_size=32, num_hidden_layers=2)

    def test_reverse_page_order(self):
        slots = plan(2 * PAGE, PAGE)
        self.assertEqual(slots, list(range(PAGE, 2 * PAGE)) + list(range(PAGE)))
        for size in (0, -1, 17):
            with self.assertRaises(ValueError):
                plan(size, PAGE)

    def test_live_views(self):
        for mode in MODES:
            cache = make_cache(mode, self.config, 2 * PAGE, device="cpu")
            data = torch.arange(2 * 32 * 8, dtype=torch.float16).reshape(1, 2, 32, 8)
            start = 0
            for end in (15, 16, 17, 32):
                pos = torch.arange(start, end)
                self.assertEqual(cache.get_mask_sizes(pos, 0), (end, 0))
                for layer in range(2):
                    key = data + layer
                    part = key[:, :, start:end]
                    k, v = cache.update(part, -part, layer, {"cache_position": pos})
                    self.assertTrue(torch.equal(k, key[:, :, :end]))
                    self.assertTrue(torch.equal(v, -key[:, :, :end]))
                    self.assertEqual(cache.get_seq_length(layer), end)
                start = end

    def test_overflow_leaves_values_intact(self):
        cache = make_cache("pageforge", self.config, PAGE, device="cpu")
        key = torch.randn(1, 2, PAGE, 8, dtype=torch.float16)
        cache.update(key, -key, 0)
        with self.assertRaises(ValueError):
            cache.update(key, -key, 0)
        self.assertEqual(cache.get_seq_length(), PAGE)
        k, v = cache.read(0)
        self.assertTrue(torch.equal(k, key) and torch.equal(v, -key))


if __name__ == "__main__":
    unittest.main()
