"""Audit saved benchmark tables without a GPU or Python ML packages."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

LENGTHS = [128, 512, 1024, 2048, 4096]
MODES = ["dynamic", "static", "pageforge"]


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def audit(root, experiment):
    folder = root / ("qwen-" + experiment)
    info = json.loads((folder / "summary.json").read_text())
    with (folder / "raw.csv").open() as f:
        rows = list(csv.DictReader(f))
    native = experiment == "native"
    lengths = LENGTHS + ([8192, 16384, 32768] if experiment == "append" else [])
    modes = ["native"] if native else MODES
    trials = info["trials_per_length" if native else "trials"]
    field = "prompt_tokens" if native else "length"
    require(len(rows) == len(lengths) * len(modes) * trials, f"Missing rows in {folder}")
    for length in lengths:
        for mode in modes:
            subset = [r for r in rows if int(r[field]) == length and r.get("mode", "native") == mode]
            label = f"{experiment} {length} {mode}"
            require(sorted(int(r["trial"]) for r in subset) == list(range(1, trials+1)), label)
            metrics = info["medians"][str(length)]
            if not native:
                metrics = metrics[mode]
            for key, stored in metrics.items():
                values = [float(r[key]) for r in subset]
                require(all(math.isfinite(x) and x >= 0 for x in values), label + " " + key)
                require(math.isclose(median(values), stored), label + " " + key)
            for r in subset:
                if experiment != "append":
                    latency = float(r["decode_ms_per_token" if native else "tpot_ms"])
                    require(math.isclose(latency * float(r["decode_tokens_s"]), 1000), label)
                if native:
                    require(float(r["prefill_kv_mib"]) == length * 12 / 1024, label)
                    require(float(r["final_kv_mib"]) == (length + 63) * 12 / 1024, label)
    print(f"{experiment}: checked {len(rows)} timed requests and all medians")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).parent / "results")
    root = parser.parse_args().root
    native, inference, append = [audit(root, name) for name in ("native", "inference", "append")]
    for field in ("revision", "model", "gpu", "torch", "transformers", "cuda"):
        require(native[field] == inference[field] == append[field], field)
    ids = [json.loads((root / f"qwen-{name}" / "greedy_ids.json").read_text())
           for name in ("native", "inference")]
    require(ids[0] == ids[1], "Reference IDs differ")
    require(set(ids[0]) == set(map(str, LENGTHS)), "Missing prompt length")
    require(all(len(tokens) == 64 for tokens in ids[0].values()), "Missing token")
    print("Matched reference fixtures for all 320 output positions")


if __name__ == "__main__":
    main()
