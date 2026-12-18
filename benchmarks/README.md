# Benchmarks

Reproduce (Windows, from the repository root, with the submodule checked out and `pip install -e .[dev]`):

```bat
.venv\Scripts\ariadne-cpu benchmark --checkpoint upstream\ariadne\weights\ariadne_final.pt ^
    --output benchmarks\results\baseline_fp32.json --threads 4
.venv\Scripts\python scripts\optim_experiments.py --checkpoint upstream\ariadne\weights\ariadne_final.pt ^
    --threads 4 --out benchmarks\results\optim_experiments.json
.venv\Scripts\python scripts\profile_cpu.py --checkpoint upstream\ariadne\weights\ariadne_final.pt ^
    --threads 4 --out benchmarks\results\profile_t4.txt
```

The benchmark takes about 25 minutes on a Core Ultra 7 155U (most of it the thread sweep and BF16). Options:
`--threads-list`, `--warmup`, `--runs`, `--seeds`, `--no-upstream` (skip the upstream reference), `--no-bf16`.
Close other applications, use AC power, and keep the power mode fixed; laptop power limits add variance.

| file | contents |
|---|---|
| `results/baseline_fp32.json` | everything: environment, protocol, per-stage latency, thread sweep, sizes, accuracy, parity, BF16, memory |
| `results/baseline_fp32.csv` | latency rows (stage, threads, precision, n, median, p95, min, mean) |
| `results/baseline_fp32.md` | generated summary of the JSON |
| `results/optim_experiments.json` | candidate optimisations vs baseline, with parity |
| `results/profile_t4.txt` | `torch.profiler` op breakdown of encode and decode |

The curated write-up is `docs/results.md`.
