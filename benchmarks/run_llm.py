"""Fetch verified TinyStories data, run bench_llm and save validated samples."""
import argparse
import csv
import hashlib
import io
import json
import platform
import shutil
import statistics
import subprocess
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

FILES = {
    "stories15M.bin": (
        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin",
        "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a"),
    "tokenizer.bin": (
        "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin",
        "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361"),
}


def verified_file(directory, name):
    path = directory / name
    url, expected = FILES[name]
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        source = path
        if not path.exists():
            source = Path(tmp) / name
            print("Downloading", url, flush=True)
            with urllib.request.urlopen(url, timeout=120) as response, source.open("wb") as dst:
                shutil.copyfileobj(response, dst)
        digest = hashlib.sha256()
        with source.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
        if source != path:
            source.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=Path("out/benchmarks/bench_llm"))
    parser.add_argument("--models", type=Path, default=Path.home() / ".cache/pageforge")
    parser.add_argument("--output", type=Path, default=Path("out/llm-results"))
    args = parser.parse_args()
    if not args.binary.is_file():
        parser.error(f"Build bench_llm first or supply --binary (missing {args.binary})")
    args.models.mkdir(parents=True, exist_ok=True)
    data = [verified_file(args.models, name) for name in FILES]
    proc = subprocess.run([args.binary.resolve(), *data], capture_output=True, text=True)
    print(proc.stderr, end="")
    proc.check_returncode()
    rows = list(csv.DictReader(io.StringIO(proc.stdout)))
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    summary = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "cpu": cpu,
        "model": "karpathy/tinyllamas stories15M", "dtype": "FP32", "threads": 1,
        "sha256": {name: info[1] for name, info in FILES.items()}, "medians": {}
    }
    for mode in ("dense", "pageforge", "pageforge_prefix"):
        samples = [row for row in rows if row["mode"] == mode]
        if len(samples) != 6:
            raise ValueError(f"Incomplete results for {mode}")
        metrics = {field: statistics.median(float(row[field]) for row in samples)
                   for field in ("ttft_ms", "decode_tokens_s")}
        summary["medians"][mode] = metrics
        print(f"{mode:18} {metrics['ttft_ms']:7.2f} ms to first token, "
              f"{metrics['decode_tokens_s']:6.2f} decode tokens/s")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "raw.csv").write_text(proc.stdout)
    (args.output / "validation.txt").write_text(proc.stderr)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
