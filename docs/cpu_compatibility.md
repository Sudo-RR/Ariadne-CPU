# Upstream Ariadne on CPU

Status of every upstream workflow on a CPU without CUDA, tested on Windows 11 (Core Ultra 7 155U, Python 3.11.9,
torch 2.16.0+cpu) and in Linux CI. The upstream submodule is **unmodified**: workflows run through
`python -m ariadne_cpu.upstream_cpu.launch`, which only sets paths and installs the platform shims listed below.

## Findings of the audit

The upstream model and library code (`ariadne/joint`, `ariadne/model`, `ariadne/dataloader`) is device-agnostic: every
CUDA call is behind a device check (`pin_memory` only for CUDA; peak-memory logging only for CUDA). Scripts take
`--device` (default `cuda`, falling back to CPU when CUDA is absent) and, where applicable, `--precision`. What stood
between upstream and a working CPU setup was not CUDA but **data and platform**:

| issue | where | resolution |
|---|---|---|
| workflows read preprocessed shards built from TB-scale raw datasets on a cluster | all train / eval scripts | `registry_cpu.yaml`: small synthetic datasets of all five data types, written by upstream's own converter contract and shard writer (`ariadne_cpu/upstream_cpu/converters.py`) |
| `multiprocessing.get_context("fork")` | `ariadne/joint/pou_cache.py`, `scripts/joint/full_volume.py` | shim on platforms without fork: `spawn` context |
| `os.pread` (POSIX) on a descriptor opened in **text mode** on Windows | `pou_cache._pread` (content hashes) | shim: binary-mode positioned read, offset restored (tested with CRLF and 0x1A bytes) |
| `os.uname` (POSIX) | `build_pou_cache.py`, `h5_schema` converter, `full_volume.py`, benchmark scripts | shim: same fields from `platform.uname()` |
| `import resource` (POSIX) | `full_volume.py`, `vtu` converter | stub: `getrusage(RUSAGE_SELF).ru_maxrss` = peak working set in KiB |
| precision taken from a bf16 checkpoint with no flag (bf16 is ~10x slower than fp32 on CPUs without BF16 instructions) | `finetune_dataset.py` | opt-in launcher flag `--fp32` forces upstream's own fp32 path (saved configs may still say bf16) |
| DataLoader workers (spawn on Windows) | `train_joint.py`, `finetune_dataset.py` | run with `--workers` 0 (`grid2d=0,...`); worker counts > 0 not needed at this scale |
| staging with `stage_to_local.sh` (bash, rsync) | cluster runs | not needed: `--joint-root` / `$JOINT_LOCAL` point at the local shards |

Shims are installed only if the platform lacks the function (on Linux none is active) and each logs once when used.

## Verified workflows (executed end to end on CPU)

| workflow | command (through the launcher) | verified |
|---|---|---|
| dataset conversion / finalize / status | `-m ariadne.joint.run convert --dataset D --task 0 --n-tasks 1`, `finalize`, `status` | grid2d, grid3d, mesh2d, surface3d, volume3d |
| PoU sidecar caches (points) | `scripts/joint/build_pou_cache.py build --dataset D --procs 2`, `finalize --deep` | mesh2d, surface3d, volume3d; multi-process |
| training from scratch, phase A -> B switch, checkpoints | `scripts/joint/train_joint.py --datasets ... --device cpu --precision fp32 --workers grid2d=0,...` | all five types in one run (10 steps) |
| resume | same with `--resume auto` | continued at step 9, phase B |
| evaluation | `scripts/joint/eval_joint.py --ckpt C --datasets ... --device cpu --precision fp32` | all five types; official and CPU-trained checkpoints |
| fine-tuning the official checkpoint | `--fp32 scripts/joint/finetune_dataset.py --model ariadne --dataset cpu_grid2d_heldout --init ariadne_final.pt --device cpu --workers 0` | 6 steps, best / final checkpoints |
| checkpoint compatibility | `Tokenizer.from_checkpoint(..., allow_unknown_checkpoint=True)` | official (cosine-VQ, phase B), CPU-trained (FSQ, phase A and B), fine-tuned; tokens and reconstruction identical to upstream `reconstruct` |

`tests/test_upstream_cpu.py` repeats the pipeline (convert, finalize, PoU cache with 2 processes, train through the
phase switch, resume, evaluate) on every test run (`-m slow`, ~3.5 min), plus the shims and checkpoint parity.

Measured on this laptop (whole model at width 1.0 for training from scratch, the official model at width 4.0 for
fine-tuning): one training step over all five types ~25 s (phase A) / ~40 s (phase B); one fine-tuning step on a 2D
grid ~23 s; evaluating 2 items of each type ~1 min. Training to the paper's 300,000 steps is not feasible on a laptop
CPU and is out of scope.

Evaluation of the official checkpoint on the synthetic test splits (rel-L1, 2 items each): grid2d 0.40 %, grid3d
1.95 %, mesh2d 1.10 %, surface3d 31.7 %, volume3d 25.4 %. The high surface / volume errors are a property of those
synthetic point clouds (sparse random points under relatively high-frequency plane waves), not of the CPU path: the
same upstream code computes them on any device.

## Checkpoints

`ariadne_cpu.runtime.load_checkpoint` loads with `torch.load(weights_only=True)`; checkpoints written by
`train_joint.py` also contain NumPy arrays (RNG states), for which only NumPy's array / dtype / scalar reconstructors
are allow-listed. Arbitrary pickled objects are never loaded (tested). Morphology quantizers: the learned cosine-VQ
codebook (official model) and FSQ (upstream's default for a fresh model). The `.acpu` v1 file stores morphology ids in
13 bits (<= 8,192 codes, the official model); FSQ models have 8,640 codes, so their tokens work in memory but cannot be
saved as `.acpu` v1 (refused with an explicit error).

## Exceptions

| workflow | status | reason |
|---|---|---|
| `bench_tokenizer_speed.py`, `bench_speed_v2.py` | GPU only | GPU throughput benchmarks with hard-coded CUDA; `ariadne-cpu benchmark` is the CPU counterpart |
| `torch.compile` paths (`code_opt_eval.py --compile`, opt-in) | not available here | the inductor CPU backend needs a C++ compiler, not installed on this Windows machine; the eager default works |
| peak-memory logging in train / eval / fine-tune | reports 0 on CPU | upstream reads `torch.cuda.max_memory_allocated` only (logging, not computation) |
| dataset-specific experiment scripts (paper tables, ablations, CFD whole-volume runs, level-set geometry route, baselines) | not run | they need the corresponding raw public datasets (TB scale) and their registry entries; they use the same device-agnostic library code and `--device` handling; the POSIX shims cover their platform calls |
| `*.sh`, `*.sbatch` (126 files) | not applicable | SLURM / bash cluster drivers; the Python entry points they call are listed above |
| legacy Phaedra convolutional baselines (`train/`) | not run | baseline models (not Ariadne), trained through HuggingFace `accelerate` (CPU-capable) on raw Riemann / 3D datasets |
| full-scale training (300k steps, 22 datasets) | out of scope | days of GPU time; small CPU runs validate the code path |
