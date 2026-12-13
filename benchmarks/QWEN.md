# Qwen cache experiments

The two questions are different. **How expensive is storing the next KV pair?** The append experiment isolates that operation. **Does changing the cache make generation faster?** The inference experiment includes attention and the rest of the model. See the [project walkthrough](../docs/INTERVIEW.md) for results and interpretation.

## Reproduce on Linux or WSL

Use a CUDA-capable GPU, a compatible driver, Python 3.12 with development headers, a C++17 compiler and a virtual environment. The recorded run used an RTX 3050 A Laptop GPU under WSL2. Run the commands below from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r benchmarks/requirements-qwen.txt
python benchmarks/test_qwen.py
```

The first two commands create and select a local Python environment. The two installs select the GPU build of PyTorch and the Transformers stack used in the experiments. The last command loads the [model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775), runs a short FP16 request and reports memory. Allow about 1 GB for the model download, plus the Python environment. The comparison reads the pinned snapshot from the local Hugging Face cache.

```bash
bash benchmarks/build_qwen.sh
python benchmarks/test_qwen_cache.py
python benchmarks/bench_qwen_native.py
python benchmarks/compare_qwen.py append
python benchmarks/compare_qwen.py inference
```

| Step | What it does |
| --- | --- |
| Build | Compiles a pybind11 extension from the C++ planner, core block allocator and block table. The shared library lives under `out/qwen/`. PyTorch supplies GPU operations, so this build does not need nvcc. |
| Test | Exercises page order, partial and full page boundaries, independent layers and overflow on CPU. |
| Native | Runs a separate dynamic-cache baseline. Writes to `out/qwen-native/`. The stored [reference IDs](results/qwen-native/greedy_ids.json) came from this runner. |
| Append | Uses synthetic FP16 K/V tensors with Qwen's exact geometry and checks every stored element. Writes to `out/qwen-append/`. No model forward pass is timed. |
| Inference | Runs the three caches with the same weights, prompt IDs and greedy policy. Writes to `out/qwen-inference/`. Checks each token against the committed reference before publishing a complete run. |

Use `--trials 1 --warmups 0 --output out/smoke` on either comparison for a functional check only. Use a fresh output directory per run. Run the two GPU jobs sequentially to avoid contending for memory bandwidth. Keep other applications, power mode and cooling conditions comparable.

## Measurement contract

- One request at a time, FP16, 16 positions per page. All medians come from repeated requests. The three-way runner shuffles length and cache order with seed 42. One warmup and five measured rounds are the defaults. Each length and mode gets one request per round.
- The standalone native run uses three warmups and ten trials per length. It measures actual KV tensor sizes, including 12 KiB per position. It lets Transformers create the cache and position inputs. The comparison constructs all caches and position tensors before timing. Compare modes **within** the comparison run.
- Inference uses the same repeated passage and fixed question at 128, 512, 1,024, 2,048 and 4,096 input tokens. It runs 64 greedy selections even across EOS. Time to first token (TTFT) includes prefill and the first on-device greedy selection. Decode measures the remaining 63 steps. The final cache holds prompt length plus 63. Loading, tokenization, host transfers of the prompt, cache planning and text display are outside these timers.
- A synchronized host clock includes Python dispatch and completed CUDA work. Peak MiB measures PyTorch allocated memory, including live weights and pools. It excludes unused allocator reserves. The append experiment also reports extra peak above the live allocation just before timing. Neither metric is a hardware bandwidth counter.
- Append lengths are **final** cache lengths. Each test seeds length minus eight positions, then appends eight single positions to all 24 layers. The reported time divides elapsed time by eight. Input preparation, allocation of fixed pools, seed writes and validation are outside the timer. Dynamic cache growth allocations are inside. Each mode receives equal data from a reset seed. The test reads back all K/V tensors and checks exact equality.
- Full inference validates output IDs. If they differ, the runner stops with the first differing zero-based index. Exact equality can depend on the device and numerical kernels. Investigate mismatches before publishing a new reference. The output ID file is a correctness fixture, not a measure of task quality.

## What each implementation measures

**Dynamic** uses the installed [DynamicCache implementation](https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/cache_utils.py) and grows K and V through concatenation.

**Static** uses stock StaticCache for append measurements. For inference, LiveStaticCache delegates writes to StaticCache and returns views limited to the live length. This gives SDPA the same logical attention extent as the other cases. In an initial stock-static run, the 2,048-token case diverged at output index 42. That run was rejected. The cause of the original divergence has not been isolated. These inference numbers cover the adapted class.

**PageForge** calls the C++ block table and free list through [qwen_pages.cpp](qwen_pages.cpp) before timing. The CPU planner produces an immutable logical-to-physical slot map and releases its temporary allocator. [qwen_cache.py](qwen_cache.py) keeps the map and K/V pool on CUDA. Writes use index_copy_. Prefill returns the just-computed K/V directly. Decode gathers live slots into logical order with index_select before PyTorch SDPA. Append-only tests skip the gather.

This adapter supports only sequential, single-request appends. The comparison measures a preplanned page layout. It does not time on-demand allocation, the project's standalone CUDA kernel, KVCacheManager, prefix sharing, tier movement or a serving scheduler. For a change to the cache API, rebuild the binding, rerun the CPU boundary tests, then run both experiments.

## Audit the published measurements

Run `python benchmarks/check_qwen_results.py` to check trial coverage, recalculate medians, check memory arithmetic and compare the saved token fixtures. Pass `out` as its positional argument to check all three local result folders after rerunning the default commands. The per-request comparison against the reference happens live during inference. The saved tokens alone cannot establish that a run took place.
