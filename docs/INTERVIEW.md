# PageForge | Project walkthrough and interview preparation

**30-second introduction**

> PageForge is a C++17 KV cache prototype for transformer inference. I explored how fixed-size pages, shared prefixes and copy-on-write change memory use and latency. I tested the CPU cache with a small trained model and compared three cache layouts on a 4 GB laptop GPU using Qwen. The important distinction is between the cost of writing KV tensors and the cost of using them in attention. I measured both.

Use the parts of this introduction that match your contribution. Be ready to identify the parts you implemented, reviewed or benchmarked with assistance. In a live interview, drawing a correct data path is more useful than reciting a peak number.

**Reading plan.** With five minutes, read the evidence table, résumé section and limitations. With twenty minutes, work through the address translation, memory calculation, benchmark design and failure cases. With an hour, reproduce the CPU tests and walk through one GPU cache update in the debugger.

## 1. Evidence and scope

| Experiment | Code that actually ran | Evidence |
| --- | --- | --- |
| CPU cache correctness | Allocator, table, sequences, eviction, prefix matching, offload, transfers, direct attention | [C++ tests](../tests) |
| Real CPU inference | TinyStories 15M, FP32, single-threaded dense attention versus KVCacheManager, with and without a seeded prefix | [Raw trials](../benchmarks/results/llm/raw.csv) · [validation](../benchmarks/results/llm/validation.txt) |
| Native GPU baseline | Qwen2.5-0.5B-Instruct, Hugging Face DynamicCache, PyTorch SDPA | [Native results](../benchmarks/results/qwen-native/summary.json) |
| Isolated GPU updates | DynamicCache, StaticCache and preplanned PageForge slots with synthetic Qwen-shaped FP16 tensors | [Append trials](../benchmarks/results/qwen-append/raw.csv) |
| Real GPU inference | Qwen, three cache layouts, original model projections and PyTorch SDPA | [Inference trials](../benchmarks/results/qwen-inference/raw.csv) · [reference token IDs](../benchmarks/results/qwen-native/greedy_ids.json) |

The CPU benchmark and GPU comparison answer different questions. The CPU experiment measures avoiding a repeated prompt. The GPU experiment starts every request with an empty logical history and tests how K/V is stored and exposed to attention. Keep these claims separate.

## 2. Why cache K and V?

In a causal transformer, position t attends only to positions at or before t. With fixed weights, positions, mask and input prefix, appending a token leaves the earlier hidden states unchanged. The next attention row uses the new query with every visible key and value. Old queries have already produced their own outputs.

```text
Prompt   A B C D  →  compute all four positions  → predict E
Decode   E        →  append K_E and V_E          → predict F
Decode   F        →  append K_F and V_F          → predict G
```

For one query head, calculate the dot product of the query with each key, multiply by the inverse square root of the head dimension, apply softmax across positions and take a weighted sum of the values. Caching eliminates recomputing projections for previous positions. A full-context decode step still reads historical KV and does attention work proportional to the number of visible positions.

**Prefill** processes the prompt and gives the first prediction. **Decode** feeds each prediction back one at a time. Generating 64 tokens after a 4,096-token prompt leaves 4,159 cached positions. The 64th prediction has not been fed back. This off-by-one changes both throughput and memory calculations.

## 3. Whiteboard the memory budget

For one sequence with uniform layers and precision,

```text
bytes per position = 2 × layers × KV heads × head dimension × bytes per element
logical KV bytes   = bytes per position × live positions
page bytes         = bytes per position × positions per page
pages needed       = ceil(positions / page size)
```

The factor two represents one key and one value. For multiple independent requests, sum per-request allocations after rounding. With shared pages, count distinct physical pages once. Separately budget weights, scratch tensors, page tables, allocator reserves and CUDA runtime overhead.

[Qwen's model configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json) has 24 layers, 14 query heads, two KV heads and a hidden width of 896. Each head spans 64 elements. Grouped-query attention lets seven query heads share one KV head. Using the query-head count for storage would overestimate KV memory sevenfold.

| Quantity | Calculation | Payload |
| --- | --- | ---: |
| One position | 2 × 24 × 2 × 64 × 2 bytes | 12 KiB |
| One 16-position page | 16 × 12 KiB | 192 KiB |
| 4,096-position prompt | 256 pages | 48 MiB |
| After 63 additional positions | 4,159 × 12 KiB | 48.73828125 MiB |
| Page-rounded final capacity | 260 pages | 48.75 MiB |
| 32,768 positions | 2,048 pages | 384 MiB |

**Sanity check.** The native probe measured 468 KiB at 39 positions and 660 KiB at 55. The difference is exactly one page of data. The peak PyTorch allocation also contains model weights and intermediate tensors. A 48 MiB prompt cache does not imply the whole request fits in 48 MiB.

## 4. Draw the C++ data path

```text
KVCacheManager
  ├── sequence ID → Sequence → BlockTable → physical block IDs
  ├── BlockAllocator → free IDs, physical bytes, reference counts
  ├── PrefixCache → context + full token prefixes → held block references
  └── eviction policy → candidate logical positions
```

### Address translation and lifetime

[BlockTable](../src/block_table.cpp) splits an index into a page and an offset. With 16 positions per page and the mapping [4, 8, 1, 6], position 35 uses logical page 2, physical page 1 and slot 3. The CPU block stores all layers. Each layer holds its keys followed by its values. The slot selects one token's KV heads inside each half.

[BlockAllocator](../src/block_allocator.cpp) initializes a free list of IDs and preallocates storage. A page request pops the last free ID. The final release puts it back. An empty list reports allocation failure. Remember that vector reserve changes capacity, while push_back adds an element. Reserving space alone leaves the free list empty.

[Sequence](../src/sequence.cpp) tracks how many tokens each layer has written. A token can be partly written during a forward pass. Forks and reusable prefixes require a complete sequence. A page's allocated capacity is different from the number of readable tokens.

| Operation | Cost and qualification |
| --- | --- |
| Physical lookup | O(1) division, remainder and table indexing |
| Physical allocation and final release | O(1) free-list operations after pool construction, excluding lock contention |
| Table extension | Amortized O(1) metadata growth, plus KV writes and potential copy-on-write |
| Fork | Copies table and per-token metadata and increments page references. Policy bookkeeping can scan tokens. |
| Shared partial tail write | Allocates and copies one full physical page before mutation |
| Prefix hashing | One pass over complete blocks. Candidate lookup and exact equality checks add work. |
| Full-history attention | Linear in visible history for one query at fixed model geometry |

### Fork, ownership and prefix reuse

Suppose A has 18 positions across P0 and P1. Fork B and both page reference counts become two. B appends at logical index 18, within P1. The write path obtains a private copy P2 and updates B's table. A keeps P1, B owns P2 and both share P0. At an exact boundary, B can append a fresh page without copying the previous one. If a prefix entry holds P0, freeing A and B still leaves that cache reference alive.

[PrefixCache](../src/prefix_cache.cpp) indexes complete page boundaries using incremental hashes, starting from a caller-supplied context. It checks token equality and context before reuse. Give distinct contexts to different weights, adapters, positional settings and any other change that alters the computed K/V. A hash is a search aid. A collision can reduce hit rate, and a missing context distinction can invalidate reuse. The current capacity eviction chooses a map entry, with no strict prefix LRU guarantee.

### Pressure, synchronization and tiers

- **Reclaimability.** Choosing 16 cold tokens scattered over 16 pages may reclaim zero pages. The [automatic eviction path](../src/cache_manager.cpp) first releases prefix references under pressure and checks whether all remaining live positions in an exclusively owned full page are eligible. A failed append can still remove prefix entries. The default policy preserves sequence history. Manual eviction can change model output.
- **Locking.** A shared mutex allows concurrent attention and export readers. Operations that mutate state, including reads that update recency, can take the exclusive lock. Writers can wait behind a long attention call. There are no RCU grace periods. A borrowed KV pointer can outlive the lock, so use copy_kv when another thread might release or move data.
- **Offload and recovery.** [cache_runtime.cpp](../src/cache_runtime.cpp) prepares destination pages before dropping active ownership. Failed restores keep their backing pages and roll back new blocks. An SSD pool uses a memory-mapped scratch file. Recovery across process restarts is outside this design.
- **Asynchronous work.** The [transfer engine](../src/transfer_engine.cpp) limits pending jobs and pins source and destination during queued work. Freeing a pinned page defers physical reuse. Lock stripes serialize overlapping copies but unrelated pages can proceed in parallel. Queue acceptance, completion and copy success are different events. Check the handle and callback. Workers issue synchronous CUDA calls. This does not establish transfer and compute overlap.

## 5. How the two model integrations differ

### CPU experiment

[bench_llm.cpp](../benchmarks/bench_llm.cpp) loads the legacy TinyStories checkpoint and runs the same transformer math on both paths. It applies rotary positions, appends K/V for the current layer, then computes attention using the new query. The CPU online softmax maintains a running maximum, normalizer and weighted sum, rescaling accumulated contributions whenever a larger score appears. It avoids storing a history-length score vector.

The 38-token prompt contains two full pages plus six positions. The warm path registers 32 positions outside timing and computes the remaining six at their original positions. The [recorded medians](../benchmarks/results/llm/summary.json) across six trials were 188.62 ms dense, 190.16 ms PageForge cold and 37.09 ms PageForge warm. The dense-to-warm ratio is 5.08×. Cold paging alone showed no TTFT advantage in that run. The harness checked 32 greedy IDs and every corresponding logit. Maximum absolute logit error was about 0.0000324. Both paths share model math, so this isolates cache correctness within the runner.

### GPU experiment

```text
Qwen projection and rotary embedding
         ↓
Transformers Cache.update for each layer
         ├── Dynamic       → concatenate old and new K/V
         ├── Static        → indexed writes → live views
         └── PageForge     → indexed writes → gather logical order during decode
         ↓
PyTorch scaled dot-product attention → model logits → greedy token
```

[The C++ planner](../benchmarks/qwen_pages.cpp) uses the real BlockAllocator and BlockTable to plan a page-aligned slot map. A temporary minimal CPU pool supplies IDs. Planning and the GPU pool allocation happen before timing. [The Python adapter](../benchmarks/qwen_cache.py) holds FP16 tensors on CUDA, with separate layer, K/V, KV head, flattened physical slot and head-dimension axes. A reverse page order exercises translation. A per-layer length is advanced after each write.

During prefill the input K/V already have logical order. During decode the adapter gathers the live physical slots into logical order for SDPA. That gather is a history-sized operation. The standalone CUDA paged-attention kernel and the CPU manager do not run inside Qwen. This is why a faster append cannot establish a generation speedup.

**What went wrong initially?** The original stock StaticCache case produced a different greedy prediction at zero-based index 42 on a 2,048-token prompt. The run stopped. The revised adapter retains native static writes and slices the returned tensors to the live length. This makes the attention extent comparable across modes. The precise numerical cause remains open. A deeper diagnosis would compare the first different layer, masks, logits and top-two score margin using identical teacher-forced inputs.

## 6. Results and résumé wording

**Key finding.** At 32,768 positions, indexed writes avoided most of the cost of growing contiguous tensors. At 4,096 prompt tokens, the real model showed no reliable generation speedup. These experiments differ in both length and scope.

### Real Qwen inference

One RTX 3050 A Laptop GPU, batch one, FP16, PyTorch 2.7.1+cu126, Transformers 4.53.3, 64 greedy selections. The following are [within-run medians](../benchmarks/results/qwen-inference/summary.json) over five timed requests per cell, after one warmup per cell. Each output sequence matched all 64 reference IDs for that length across all three modes. The check covers 75 timed requests, with five distinct prompts. It does not establish general accuracy or identical logits.

| Prompt tokens | Dynamic TTFT ms | Static live TTFT ms | Paged TTFT ms | Dynamic tok/s | Static live tok/s | Paged tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 60.01 | 56.42 | 44.53 | 19.61 | 19.58 | 19.86 |
| 512 | 57.64 | 50.37 | 61.56 | 19.64 | 18.54 | 19.54 |
| 1,024 | 92.41 | 83.01 | 106.57 | 19.32 | 19.67 | 17.96 |
| 2,048 | 169.37 | 167.77 | 166.63 | 18.59 | 18.28 | 18.91 |
| 4,096 | 371.89 | 366.02 | 381.92 | 20.31 | 19.65 | 19.87 |

At 4,096 positions, paged decode was about 2.2% below the dynamic median. The dynamic measurements ranged from 18.25 to 22.42 tok/s and paged from 17.89 to 21.11. Peak PyTorch allocation was 1,148.07 MiB dynamic, 1,150.01 MiB static and 1,148.85 MiB paged. A five-sample laptop test with overlapping ranges cannot resolve small performance differences confidently. The preplanned single-request pool offers no measurable memory advantage here.

### Cache update only

These are [median milliseconds per appended position](../benchmarks/results/qwen-append/summary.json) across all 24 layers with synthetic FP16 inputs. Each sample averages eight sequential writes ending at the listed capacity. The final eight positions fit within one already planned page. The experiment excludes model compute, attention, page creation and gather. All 120 timed cases passed exact post-write tensor comparisons across all layers.

| Final positions | Dynamic | Stock static | PageForge |
| ---: | ---: | ---: | ---: |
| 128 | 1.090 | 1.223 | 1.451 |
| 512 | 1.195 | 1.071 | 2.079 |
| 1,024 | 1.260 | 1.414 | 1.124 |
| 2,048 | 1.679 | 0.944 | 1.048 |
| 4,096 | 1.689 | 0.896 | 1.699 |
| 8,192 | 2.992 | 0.935 | 1.234 |
| 16,384 | 5.748 | 1.123 | 2.590 |
| 32,768 | 11.218 | 1.037 | 1.189 |

At 32,768 positions, the dynamic-to-paged median time ratio was 11.2176 / 1.1894 = **9.43×**. Static indexed writes had the lowest median. The dynamic run needed 8.09 MiB of additional peak allocated memory above its seeded state. Both preallocated methods measured zero additional peak during the write window. They already held the pool. A static trial took 5.56 ms and the paged trials ranged from 0.93 to 2.95 ms. Report the sample count and avoid extrapolating this ratio to other devices or generation.

**How to interpret the two tables.** At the same length of 4,096, append times were nearly equal for dynamic and paged. Even 1.7 ms is small compared with roughly 50 ms per generated token. The adapter's gather also scales with history. These facts motivate profiling but do not isolate the dominant bottleneck. At 32,768, only the synthetic storage test ran. No full 32K generation result is claimed.

### Résumé options

Use one or two bullets you can defend. Attribute personal ownership accurately and distinguish experiments from production deployment.

- Evaluated three FP16 KV cache layouts for Qwen2.5-0.5B on a 4 GB RTX 3050 A, matching native greedy token IDs across 75 timed requests at five prompt lengths.
- Integrated a C++17 block-table planner with PyTorch through pybind11 and measured 1.19 ms versus 11.22 ms per 24-layer KV append at 32K positions in a synthetic GPU test. Static preallocation measured 1.04 ms.
- Validated copy-on-write and prefix reuse in a CPU transformer prototype. Reusing 32 of 38 prompt tokens reduced median time to first token from 188.62 ms for the dense baseline to 37.09 ms on TinyStories 15M.

**Avoid these claims.** The data do not establish 9.43× faster generation, a blanket VRAM reduction, evaluation of the custom CUDA kernel, production serving capacity, Qwen prefix acceleration, automatic tier migration, RCU, p99 latency or a comparison against vLLM. Present the work as an experimental systems project.

## 7. Questions to practice aloud

**Why choose 16 tokens per block?** It gives a simple mapping and a bounded tail. A one-token page needs more table entries and allocations. A large page wastes more space near the tail and makes copying a shared tail more expensive. Sixteen was a design choice. Establishing an optimum would require a sweep across sizes and request distributions.

**Can you show the fragmentation calculation?** For 100 tokens, seven pages have room for 112. Twelve positions are unused. At 12 KiB per Qwen position that costs 144 KiB. The largest tail waste is 15 positions, or 180 KiB. A 4,096-token fixed reservation for that same request would leave 3,996 positions unused. The Qwen comparison uses known, rounded capacity and does not experimentally measure a multi-request fragmentation reduction.

**If old keys are fixed, why copy them at all?** The installed dynamic implementation grows contiguous tensors using concatenation. A preallocated tensor or page pool can write new positions in place. A contiguous attention interface may still require a separate gather. Draw the write and the read as two separate arrows.

**How much historical copying could concatenation entail?** At prompt length 4,096 and 63 decode writes the logical old payload sums to 12 KiB × (4,096 + … + 4,158), about 2.98 GiB. The newly written payload is 756 KiB. These are analytical payload counts. They exclude attention reads, allocator behavior, cache effects and actual bus transactions. Measuring DRAM traffic needs hardware profiling.

**Why include a static cache?** It is a control for preallocation. If static indexed writes already remove concatenation overhead, the comparison cannot attribute every gain to paging. A paged design becomes particularly interesting for heterogeneous requests, shared prefixes and uncertain sequence lengths.

**Why is an empty cache different from a warm prefix?** A cached prompt skips model computation only when it represents the same causal history. Prefix sharing saves the work of processing those positions. The model still attends to their stored values. On a miss, the lookup and accounting have a cost.

**Why synchronize CUDA?** A host call can return before a GPU operation completes. Synchronizing at phase boundaries measures completed work, including dispatch. Synchronizing every operation would alter the workload. For GPU-only timing, compare CUDA events on the relevant stream and separately profile host overhead.

**What does peak memory mean?** Peak allocated bytes track live allocations managed by PyTorch. Reserved memory includes reusable space. Device-wide usage also includes the driver, display and other processes. The KV payload is just one part of the peak. The preplanned adapter also stores a device index for every position. Its per-token index map is an implementation convenience with higher metadata cost than one entry per page.

**What should happen when memory runs out?** Decide the semantic contract first. With exact history, reject the append, explicitly suspend another sequence, or retry after releasing optional cache references. Evicting arbitrary tokens changes attention. A reference count greater than one may keep a physical page alive even if a logical sequence releases it.

**What is the difference between a pin, a reference and a lock?** A reference keeps the page owned. A pin prevents a transfer's underlying location from changing or being reclaimed mid-copy. A lock regulates simultaneous access. A pin alone does not make concurrent writes safe.

**What would you profile next?** Measure index_select, SDPA, projection kernels and dispatch separately with a profiler. Compare gather plus SDPA to attention that reads the page table directly at the same precision. Validate masks, rotary positions, head mapping and partial pages before timing. Then test independently arriving requests, multiple simultaneous sequences, varying prefix hit rates and capacity failures.

## 8. Failure cases worth demonstrating

| Symptom | First check | Regression evidence |
| --- | --- | --- |
| Token 64 reaches the fifth page of a four-page table | Reject negative indices and indices beyond the logical length | [Table tests](../tests/test_block_table.cpp) |
| A fork changes its parent | Check refcounts and shared-tail copy before mutation | [Sequence tests](../tests/test_sequence.cpp) |
| An append fails after dropping valid data | Ensure automatic eviction can release a whole page, and distinguish a sequence-length cap from pool pressure | [Manager tests](../tests/test_cache_manager.cpp) |
| Identical token IDs reuse a different model's state | Check the context passed at sequence creation | [Runtime tests](../tests/test_runtime.cpp) |
| A queued copy loses its source during shutdown | Check pins, queue capacity and worker drain order | [Transfer tests](../tests/test_transfer.cpp) |
| Decoding breaks at a page boundary | Compare logical order at positions 15, 16, 17 and 32 across layers | [Adapter tests](../benchmarks/test_qwen_cache.py) |

## 9. Interview rehearsal

1. **Draw the path in 60 seconds.** Start with token 35, derive page 2 and slot 3, then explain where K and V live in each integration.
2. **Defend a number.** Open one raw CSV, filter by length and mode, and recover the median. State the units, sample count, hardware and what was excluded.
3. **Explain a negative result.** Show why an efficient update may be followed by an expensive gather. Give a profiling experiment that could disprove your explanation.
4. **Name a boundary.** Distinguish C++ CPU inference, the PyTorch Qwen adapter and the standalone CUDA kernel. Describe how you would test a fused implementation.
5. **Explain your contribution.** Separate the design choices you can defend, code you wrote, assisted implementation work and experiments you personally reproduced. Practice changing one test and predicting its outcome before running it.

For exact commands and measurement definitions, read [the Qwen reproduction guide](../benchmarks/QWEN.md). For the CPU inference and build commands, read the [project README](../README.md).
