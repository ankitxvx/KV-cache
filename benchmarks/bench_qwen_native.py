"""Single-request, native Hugging Face Qwen baseline using the local model cache."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
LENGTHS = (128, 512, 1024, 2048, 4096)
MIB = 1024**2


def make_prompt(tokenizer, length):
    # Fixed token counts and shared content make future cache comparisons reproducible.
    text = ("A transformer caches keys and values for previous positions. "
            "Each new query attends to those positions and the current token. ")
    unit = tokenizer.encode(text, add_special_tokens=False)
    suffix = tokenizer.encode("\nExplain the memory cost of this cache.", add_special_tokens=False)
    prefix = (unit * (length // len(unit) + 1))[:length - len(suffix)]
    return torch.tensor([prefix + suffix], device="cuda")


def kv_bytes(cache):
    return sum(t.numel() * t.element_size() for pair in cache for t in pair)


@torch.inference_mode()
def measure(model, ids, count, bytes_per_position):
    # Synchronize only at phase boundaries so the CPU timer includes completed GPU work.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    result = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    token = result.logits[:, -1].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    first = perf_counter()

    # DynamicCache grows in place. Measure it before passing it into decode.
    prefill_bytes = kv_bytes(result.past_key_values)
    tokens = [token]
    decode_start = perf_counter()
    for _ in range(count - 1):
        result = model(input_ids=token, past_key_values=result.past_key_values,
                       use_cache=True, logits_to_keep=1)
        token = result.logits[:, -1].argmax(dim=-1, keepdim=True)
        tokens.append(token)
    torch.cuda.synchronize()
    elapsed = perf_counter() - decode_start
    peak = torch.cuda.max_memory_allocated()
    final_bytes = kv_bytes(result.past_key_values)
    length = ids.shape[1]
    positions = length + count - 1
    if (result.past_key_values.get_seq_length() != positions or
            prefill_bytes != length * bytes_per_position or
            final_bytes != positions * bytes_per_position):
        raise RuntimeError("Unexpected KV cache growth")
    return {
        "prompt_tokens": length, "output_tokens": count,
        "ttft_ms": (first - start) * 1000,
        "decode_ms_per_token": elapsed * 1000 / (count - 1),
        "decode_tokens_s": (count - 1) / elapsed,
        "prefill_kv_mib": prefill_bytes / MIB, "final_kv_mib": final_bytes / MIB,
        "peak_allocated_mib": peak / MIB,
    }, torch.cat(tokens, dim=1)[0].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("out/qwen-native"))
    args = parser.parse_args()
    if args.tokens < 2 or args.trials < 1 or args.warmups < 0:
        parser.error("Need at least 2 tokens, 1 trial and nonnegative warmups")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Use the GPU-enabled WSL environment.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.float16, device_map={"": 0},
        use_safetensors=True, local_files_only=True,
    ).eval()
    c = model.config
    if max(LENGTHS) + args.tokens > c.max_position_embeddings:
        parser.error("Requested sequence exceeds model context")
    per_token = 2 * c.num_hidden_layers * c.num_key_value_heads * (
        c.hidden_size // c.num_attention_heads) * model.get_input_embeddings().weight.element_size()
    prompts = {n: make_prompt(tokenizer, n) for n in LENGTHS}
    metadata = {
        "utc": datetime.now(timezone.utc).isoformat(), "model": MODEL,
        "revision": c._commit_hash, "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda": torch.version.cuda, "dtype": str(model.dtype),
        "attention": c._attn_implementation, "batch_size": 1,
        "warmups_per_length": args.warmups, "trials_per_length": args.trials,
        "generated_tokens": args.tokens, "kv_bytes_per_position": per_token,
    }
    print(metadata, flush=True)
    rows, reference = [], {}
    rng = random.Random(42)
    for trial in range(1 - args.warmups, args.trials + 1):
        # Vary length order to spread out thermal and background load effects.
        for n in rng.sample(LENGTHS, len(LENGTHS)):
            row, tokens = measure(model, prompts[n], args.tokens, per_token)
            if tokens != reference.setdefault(n, tokens):
                raise RuntimeError(f"Greedy output changed at length {n}, trial {trial}")
            if trial > 0:
                rows.append({"trial": trial, **row})
        print(f"Completed {'warmup' if trial <= 0 else 'trial'} "
              f"{trial + args.warmups if trial <= 0 else trial}", flush=True)

    summary = {}
    for n in LENGTHS:
        samples = [r for r in rows if r["prompt_tokens"] == n]
        summary[n] = {k: median(r[k] for r in samples) for k in samples[0]
                      if k not in ("trial", "prompt_tokens", "output_tokens")}
        print(n, summary[n])
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "raw.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name, data in [("summary", dict(metadata, medians=summary)), ("greedy_ids", reference)]:
        (args.output / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
