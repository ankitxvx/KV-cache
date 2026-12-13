"""Compare native DynamicCache, StaticCache and PageForge with the same Qwen weights."""
import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from bench_qwen_native import LENGTHS, MIB, MODEL, make_prompt
from qwen_cache import MODES, PAGE, make_cache

REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
LOCAL = dict(local_files_only=True, revision=REVISION)


def now():
    torch.cuda.synchronize()
    return perf_counter()


def metadata(args):
    return dict(utc=datetime.now(timezone.utc).isoformat(), model=MODEL, revision=REVISION,
                gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                transformers=transformers.__version__, cuda=torch.version.cuda,
                precision="fp16", batch=1, page_size=PAGE, warmups=args.warmups,
                trials=args.trials, experiment=args.experiment)


def store(path, info, rows, ids):
    path.mkdir(parents=True, exist_ok=True)
    with (path / "raw.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    info["medians"] = {}
    for length in sorted({r["length"] for r in rows}):
        group = info["medians"][length] = {}
        for mode in MODES:
            samples = [r for r in rows if r["length"] == length and r["mode"] == mode]
            group[mode] = {k: median(s[k] for s in samples) for k in samples[0]
                           if k not in ("trial", "mode", "length")}
    (path / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    if ids:
        (path / "greedy_ids.json").write_text(json.dumps(ids, indent=2) + "\n")


def inference(model, ids, mode, count):
    n = ids.shape[1]
    capacity = (n + count - 1 + PAGE - 1) // PAGE * PAGE
    cache = make_cache(mode, model.config, capacity)
    positions = torch.arange(n + count - 1, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = now()
    out = model(input_ids=ids, past_key_values=cache, cache_position=positions[:n],
                logits_to_keep=1, use_cache=True)
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    first = now()
    tokens = [token]
    for i in range(n, n + count - 1):
        out = model(input_ids=token, past_key_values=cache, cache_position=positions[i:i+1],
                    logits_to_keep=1, use_cache=True)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(token)
    seconds = now() - first
    peak = torch.cuda.max_memory_allocated()
    if int(cache.get_seq_length()) != n + count - 1:
        raise RuntimeError("Unexpected final cache length")
    return dict(ttft_ms=1000*(first-start), decode_tokens_s=(count-1)/seconds,
                tpot_ms=1000*seconds/(count-1), peak_mib=peak/MIB), torch.cat(tokens, 1)[0].tolist()


def append(config, length, mode, steps):
    # Test all layers. The final length includes the timed writes.
    cache = make_cache(mode, config, length, gather=False)
    dim = config.hidden_size // config.num_attention_heads
    shape = (1, config.num_key_value_heads, length, dim)
    key, value = (torch.randn(shape, device="cuda", dtype=torch.float16) for _ in range(2))
    positions = torch.arange(length, device="cuda")
    layers = range(config.num_hidden_layers)
    start = length - steps
    writes = [(key[:, :, i:i+1], value[:, :, i:i+1], {"cache_position": positions[i:i+1]})
              for i in range(start, length)]
    # Give each dynamic layer its own storage, as in the model.
    for layer in layers:
        cache.update(key[:, :, :start].clone(), value[:, :, :start].clone(), layer,
                     {"cache_position": positions[:start]})
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    begin = now()
    for k, v, kw in writes:
        for layer in layers:
            cache.update(k, v, layer, kw)
    elapsed = now() - begin
    peak = torch.cuda.max_memory_allocated()
    for layer in layers:
        if mode == "pageforge":
            k, v = cache.read(layer)
        else:
            k, v = cache.key_cache[layer], cache.value_cache[layer]
        if not torch.equal(k, key) or not torch.equal(v, value):
            raise RuntimeError(f"KV mismatch in {mode} layer {layer}")
    return dict(append_ms_per_token=1000*elapsed/steps, peak_mib=peak/MIB,
                extra_peak_mib=(peak-before)/MIB), None


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=["inference", "append"])
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.trials < 1 or args.warmups < 0:
        p.error("Need positive trials and nonnegative warmups")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    info = metadata(args)
    config = AutoConfig.from_pretrained(MODEL, **LOCAL)
    reference, observed, rows = {}, {}, []
    if args.experiment == "inference":
        tokenizer = AutoTokenizer.from_pretrained(MODEL, **LOCAL)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=torch.float16, device_map={"": 0}, use_safetensors=True,
            attn_implementation="sdpa", **LOCAL).eval()
        lengths = LENGTHS
        prompts = {n: make_prompt(tokenizer, n) for n in lengths}
        info.update(output_tokens=64, attention="sdpa", static="StaticCache with live-length views")
        reference = json.loads((Path(__file__).parent / "results/qwen-native/greedy_ids.json").read_text())
    else:
        lengths = (*LENGTHS, 8192, 16384, 32768)
        info.update(timed_appends=8, layers=config.num_hidden_layers)
    rng = random.Random(42)
    for trial in range(1-args.warmups, args.trials+1):
        for n in rng.sample(lengths, len(lengths)):
            for mode in rng.sample(MODES, len(MODES)):
                if args.experiment == "inference":
                    metrics, tokens = inference(model, prompts[n], mode, 64)
                    observed[str(n)] = tokens
                    if tokens != reference[str(n)]:
                        first = next(i for i, (a, b) in enumerate(zip(tokens, reference[str(n)])) if a != b)
                        raise RuntimeError(f"{mode} length {n} diverged from native at token {first}")
                else:
                    torch.manual_seed(n + trial)
                    metrics, _ = append(config, n, mode, 8)
                if trial > 0:
                    rows.append(dict(trial=trial, length=n, mode=mode, **metrics))
            print(f"trial={trial} length={n} validated all modes", flush=True)
    store(args.output or Path("out") / ("qwen-" + args.experiment), info, rows, observed)


if __name__ == "__main__":
    main()
