# PageForge: C++ KV cache for LLM inference

PageForge is a C++17 prototype for experimenting with how an LLM runtime stores and reuses attention key/value tensors. Its tiered-storage experiments are inspired by Mooncake. The main runnable path is a CPU-backed, paged cache that can append and read KV data, fork sequences with copy-on-write, and reuse cached token prefixes. The CLI and benchmarks use synthetic data; PageForge does not load models or generate text.

## What is implemented

| Area | Current implementation |
| --- | --- |
| Core cache | [KVCacheManager](include/kvcache/cache_manager.h) manages sequences over a preallocated CPU block pool. Each sequence maps logical token positions to physical blocks. Forks initially share those blocks; writing to a shared block copies it as needed. |
| Prefix reuse and eviction | [PrefixCache](src/prefix_cache.cpp) shares blocks for matching token prefixes. The core also provides [LRU, attention-score-based H2O, and sliding-window eviction](src/eviction_policy.cpp). |
| Attention and data types | A [CPU paged-attention reference](src/attention.cpp), an [optional CUDA attention kernel](src/cuda/paged_attention.cu), and [FP32, FP16, and INT8 conversion utilities](src/quantization.cpp). These are library components, not an integrated model loop. |
| Experimental runtime components | A [tier manager](src/tier_manager.cpp) for GPU, CPU, and memory-mapped SSD blocks, an [asynchronous transfer worker pool](src/transfer_engine.cpp), and a [batch scheduler](src/scheduler.cpp). The core cache does not use the tier manager, and the server does not schedule inference requests. |

The runnable paths are separate:

- **CLI and benchmarks:** exercise the CPU-backed cache directly.
- **Demo HTTP server:** initializes the tier manager, scheduler, and transfer engine, then reports their state. It does not serve models. Its demo settings are defined in [server/main.cpp](server/main.cpp), including disabled SSD storage; it does not read [config.json](config.json), which is an example.

## Build and test

Requirements: CMake 3.16+, a C++17 compiler, and platform threads. The build detects the CUDA compiler automatically. For a CPU-only build on a machine with CUDA installed, add `-DCMAKE_CUDA_COMPILER=NOTFOUND` when configuring a fresh build directory.

```sh
cmake -S . -B out -DCMAKE_BUILD_TYPE=Release
cmake --build out --config Release -j
(cd out && ctest -C Release --output-on-failure)
```

The CPU test targets cover block allocation and mapping, sequence management, the cache manager, eviction, quantization, and prefix caching. A CUDA build also registers [a test comparing GPU attention outputs with the CPU reference](tests/test_paged_attention_cuda.cu). That test skips its GPU assertions when it cannot find a usable device or driver.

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

From another terminal, query `http://127.0.0.1:8080/health`, `/metrics`, `/v1/stats`, or `/v1/config`. Run the demo only on a trusted machine or network: it listens on all interfaces. Multi-configuration generators may put executables under an additional `Release/` directory.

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
