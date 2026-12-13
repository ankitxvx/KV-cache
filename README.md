# PageForge: C++ KV cache for LLM inference

PageForge is a C++17 prototype for experimenting with how an LLM runtime stores and reuses attention key/value tensors. Its tiered-storage experiments are inspired by Mooncake. The main runnable path is a CPU-backed, paged cache that can append and read KV data, fork sequences with copy-on-write, and reuse cached token prefixes. The standalone bench_llm target runs real TinyStories weights on CPU. The CLI and cache microbenchmarks use synthetic data.

## Qwen GPU experiments

[Interview guide and results](docs/INTERVIEW.md) · [Reproduction instructions](benchmarks/QWEN.md) · [Inference samples](benchmarks/results/qwen-inference/raw.csv) · [Append samples](benchmarks/results/qwen-append/raw.csv)

The Qwen2.5-0.5B-Instruct experiment compares Hugging Face DynamicCache, a live-length StaticCache adapter and a PageForge slot map on a 4 GB RTX 3050 A Laptop GPU. The C++ block table plans the physical slots, PyTorch stores the FP16 data on CUDA, and the adapter gathers K/V for SDPA during decode. A separate update-only experiment uses Qwen-shaped tensors up to 32,768 positions. Full model runs cover prompts up to 4,096 tokens.

The 32K-position append microbenchmark measured 11.22 ms per position for dynamic concatenation, 1.04 ms for static writes and 1.19 ms for PageForge. At a 4,096-token prompt, full Qwen decode reached 20.31, 19.65 and 19.87 tokens/s respectively. The results demonstrate faster isolated writes at long histories without a consistent generation speedup.

## What is implemented

| Area | Current implementation |
| --- | --- |
| Core cache | [KVCacheManager](include/kvcache/cache_manager.h) manages sequences over a preallocated CPU block pool. Each sequence maps logical token positions to physical blocks. Forks initially share those blocks; writing to a shared block copies it as needed. |
| Prefix reuse and eviction | [PrefixCache](src/prefix_cache.cpp) shares blocks for matching token prefixes. The core also provides [LRU, attention-score-based H2O, and sliding-window eviction](src/eviction_policy.cpp). |
| Attention and data types | A [CPU paged-attention reference](src/attention.cpp), an [optional CUDA attention kernel](src/cuda/paged_attention.cu), and [FP32, FP16, and INT8 conversion utilities](src/quantization.cpp). These are library components, not an integrated model loop. |
| Experimental runtime components | A [tier manager](src/tier_manager.cpp) for GPU, CPU, and memory-mapped SSD blocks, an [asynchronous transfer worker pool](src/transfer_engine.cpp), and a [batch scheduler](src/scheduler.cpp). The cache can explicitly offload and resume sequences through the tier manager. The server does not schedule inference requests. |

The runnable paths are separate:

- **CLI and cache microbenchmarks** exercise the CPU-backed cache directly.
- **bench_llm** runs a single-stream transformer with either a dense KV cache or PageForge.
- **Demo HTTP server:** initializes the tier manager, scheduler, and transfer engine, then reports their state. It does not serve models. Its demo settings are defined in [server/main.cpp](server/main.cpp), including disabled SSD storage; it does not read [config.json](config.json), which is an example.

## Laptop memory budgets and integration limits

The CPU pools allocate their full capacity at startup. The budgets below are independent. Running multiple components adds their allocations.

| Entry point | CPU pool | Shape and capacity |
| --- | ---: | --- |
| CLI | 32 MiB | 4 layers, 4 KV heads, dimension 64, FP32, 4,096 tokens |
| Monitoring server | 64 MiB | 4 layers, 4 KV heads, dimension 64, FP16, 16,384 tokens |
| Default `KVCacheConfig` | 512 MiB | 32 layers, 32 KV heads, dimension 128, FP32, 512 tokens |
| Default `ProductionConfig` | 512 MiB | 32 layers, 8 KV heads, dimension 128, FP16, 4,096 tokens |

Capacity is shared across sequences. Each token takes `2 × layers × KV heads × head dimension × bytes per element` bytes. Round each sequence up to whole blocks. Shared pages count once until copied. Model weights, activations, workspaces and runtime overhead need separate budgets.

For a 4 GiB GPU and 24 GiB of RAM, start with one sequence and measure free VRAM after loading the model. The optional 512 MiB GPU pool holds 4,096 tokens with the production example shape. Actual capacity depends on model geometry and precision. SSD storage is opt-in through `ProductionConfig.enable_ssd` and `ssd_capacity_bytes` in C++. Increasing disk space helps store weights and cold pages. Restoring those pages adds I/O to the request.

### Using the cache with a runtime

- Assign a unique numeric context per model, adapter and positional configuration with `create_sequence(id, context)`. Forks inherit the context. Omitting it shares context zero.
- Call `attention(id, layer, query, scale, output)` for single-token CPU decode. Queries and outputs are FP32 vectors in head-major order. The method reads FP16 or FP32 pages directly, skips evicted slots and uses scratch space independent of history length. Apply any positional transforms before storing keys and supplying the query. This method does not update eviction scores.
- Call `offload(id, tiers, target)` with a shared tier manager of matching geometry and dtype. Check the returned status. On success, active pages are released unless shared by a fork or prefix. Call `resume(id)` before reading, appending or forking. A capacity failure leaves the sequence in its original pool. The tier manager reserves its own pools, so set its CPU budget to zero if only using GPU or SSD storage. Use a dedicated SSD scratch path, as the mapped file is resized at startup.
- The default eviction policy is `NONE` to preserve full history. Opting into token eviction changes the visible context. If policy candidates span shared or incomplete pages, automatic eviction may return out of memory.

### Remaining integration limits

Attention, exports and metadata reads share a reader lock. Writes and sequence migrations are exclusive. Independent tier copies can overlap, while transfers involving the same lock stripe serialize. Check each returned transfer handle for queue rejection. Device copies still use synchronous CUDA APIs.

For a complete GPU-resident sequence without eviction gaps, `with_gpu_layer` pins the pages and supplies a flat pool pointer and a host block table for the selected layer. Check `device_memory` before using CUDA. Upload the table and length, launch the matching FP32 or FP16 kernel and synchronize before returning from the callback. Avoid reentering the manager during the callback. CPU decode and appends require resuming the sequence. The TinyStories runner uses CPU attention. Automatic tier placement is still experimental and is outside that runner.

## Build and test

Requirements: CMake 3.16+, a C++17 compiler, and platform threads. The build detects the CUDA compiler automatically. For a CPU-only build on a machine with CUDA installed, add `-DCMAKE_CUDA_COMPILER=NOTFOUND` when configuring a fresh build directory.

```sh
cmake -S . -B out -DCMAKE_BUILD_TYPE=Release
cmake --build out --config Release -j
(cd out && ctest -C Release --output-on-failure)
```

The CPU test targets cover block allocation and mapping, sequence management, the cache manager, eviction, quantization, prefix caching, memory pressure and queued CPU transfers. A CUDA build also registers [a test comparing GPU attention outputs with the CPU reference](tests/test_paged_attention_cuda.cu). That test skips its GPU assertions when it cannot find a usable device or driver.

### Try the cache CLI

For a single-configuration build, run `./out/pageforge_cli` and enter:

```text
create 1
append_n 1 32
get 1 0 0
fork 1 2
append_n 2 1
tokens 1
tokens 2
stats
quit
```

`append_n` supplies synthetic KV data across every layer. The token counts show that extending the fork does not change the original sequence. Run `help` for more commands, including a small throughput demonstration.

### Try the monitoring server

```sh
./out/pageforge_server 8080
```

From another terminal, query `http://127.0.0.1:8080/health`, `/metrics`, `/v1/stats`, or `/v1/config`. The demo binds to loopback. In a CUDA build, run `./out/pageforge_server 8080 --gpu` to reserve 512 MiB on a working GPU. The CPU cache remains separate. Multi-configuration generators may put executables under an additional `Release/` directory.

## Real model benchmark

[bench_llm.cpp](benchmarks/bench_llm.cpp) runs the [TinyStories 15M model](https://huggingface.co/karpathy/tinyllamas) in the legacy [llama2.c checkpoint format](https://github.com/karpathy/llama2.c). This is a single-threaded FP32 CPU experiment with a fixed prompt, a 256-token context limit and greedy sampling. No Python ML packages are required.

From the repository root on Linux or WSL, use a fresh build directory.

```sh
cmake -S . -B out -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=NOTFOUND
cmake --build out --target bench_llm -j4
python3 benchmarks/run_llm.py
```

The Python runner downloads about 61 MB to `~/.cache/pageforge` and verifies SHA-256 hashes. For offline runs, point `--models` to a directory containing `stories15M.bin` and `tokenizer.bin`. Use `--binary` if your executable lives elsewhere. The runner saves raw CSV, output validation and medians under `out/llm-results`. See the [recorded run](benchmarks/results/llm/summary.json) and [generated continuation](benchmarks/results/llm/validation.txt).

The same model computes queries, keys and values for each layer, rotates queries and keys, then calls either contiguous causal attention or PageForge's `append_kv` and `attention`. Both paths include the current token. The prefix case registers the first two complete 16-token pages, frees the seed sequence, attaches those pages to a new request and processes the remaining six prompt tokens at their original positions.

Before timing, both PageForge paths must match all 32 greedy token IDs from the dense implementation, with a maximum absolute logit difference of 0.001 or less. The two paths share model math, so this checks cache equivalence. The reference is internal and does not independently validate the model implementation.

Six trials rotate mode order. Time to first token covers cache attachment, prompt processing and the first greedy selection. It excludes weights, pool construction, tokenization and prefix seeding. Decode throughput covers the remaining 31 tokens. The final token IDs are checked again in every timed run. A prefix hit only benefits workloads with matching prior prompts. The comparison uses a dense baseline without prefix reuse.

## CPU cache benchmarks

The checked-in [benchmark summary](benchmarks/results/resume/summary.json) records a Release CPU-only run on an Intel Core i5-1135G7 under WSL2, pinned to one logical CPU. The table shows results for eight sequences of 256 tokens, with one warmup and seven measured repetitions.

| Cache operation | Median throughput | Median p99 latency |
| --- | ---: | ---: |
| Append one token across all four layers | 1.30M ops/s | 2.00 µs |
| Copy one layer’s KV pair | 5.50M ops/s | 0.61 µs |
| Fork a sequence | 2.11M ops/s | 1.24 µs |
| Attach a cached prefix | 225K ops/s | 5.50 µs |

The same run checked that keeping 32 forks alive allocated no additional physical KV blocks; that excludes metadata allocations. These are synthetic **cache** measurements. They exclude model computation, token generation, GPU transfers, and initial pool allocation. See the [raw samples](benchmarks/results/resume/raw.csv) for other workloads.

To reproduce on Linux or WSL from the repository root, configure a CPU-only Release build as above, then run:

```sh
python3 benchmarks/run_resume.py --binary out/benchmarks/bench_resume --output out/bench-results
```

The harness records raw samples, hardware and build metadata, and median/min/max results. For a simpler throughput demo, run `./out/benchmarks/bench_throughput`.

## Source map

- [include/kvcache/](include/kvcache/) and [src/](src/): public interfaces and implementation
- [cli/](cli/) and [server/](server/): interactive cache and monitoring demo
- [tests/](tests/) and [benchmarks/](benchmarks/): correctness tests and measurement tools

## License

MIT, as stated in the existing project documentation. This repository does not currently include a standalone license file.
