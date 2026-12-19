# Ariadne-CPU

A small CPU-first codec around the published **Ariadne** scientific field tokenizer
(L. Lingsch, S. Mousavi, L. De Lorenzis, S. Mishra, *Ariadne: Discrete Tokenization for the Physical Sciences on
Arbitrary Domains*, [arXiv:2612.19893](https://arxiv.org/abs/2612.19893);
code and weights: [LeviLingsch/Ariadne](https://github.com/LeviLingsch/Ariadne)).
Independent project, not affiliated with or endorsed by the Ariadne authors.

Goals (revised specification): (1) run every upstream Ariadne workflow on CPU without CUDA — inference, training,
fine-tuning, dataset processing, evaluation, checkpoints — see [`docs/cpu_compatibility.md`](docs/cpu_compatibility.md);
(2) find out whether Ariadne's tokenisation of classical field theories naturally encodes **integrable
structure** — solitons as words, elastic scattering, conserved charges and spectral data — against physics-agnostic
control tokenizers and non-integrable control theories (KdV vs KdV–BBM; sine-Gordon vs φ⁴). Summary, interactive
explorer and the mathematical report: [`docs/integrability.md`](docs/integrability.md),
[`docs/report/integrability_report.pdf`](docs/report/integrability_report.pdf). (An earlier learned-evolution
model for KdV is parked: [`docs/kdv.md`](docs/kdv.md).)

It encodes a 128×128 scalar field into 1,024 Ariadne tokens, stores them as a true 23-bit-per-patch `.acpu` file
(2,944 B of payload, 22.26× smaller than float32), and decodes that file in a separate process from the tokens,
the fixed grid geometry and the official checkpoint alone, on an ordinary laptop CPU.

![Demo: KdV soliton encoded to tokens and decoded on a CPU](docs/img/demo_kdv.png)

## What is new here, and what is not

Upstream Ariadne **already runs on CPU** (`build_from_checkpoint(ck, "cpu")`, `eval_joint.py --device cpu`), and the
network, quantizers and geometry are entirely the authors' work (vendored unmodified apart from import paths, see
`NOTICE` and `PROVENANCE.json`). Ariadne-CPU adds:

- a standalone, pip-installable package with four runtime dependencies (torch CPU, numpy, scipy, einops);
- the `.acpu` token file (23 bits per patch, versioned, validated, no pickle) and an independent decoder that sees
  only the token ids and the geometry;
- explicit, stored normalisation; a small API and CLI (`encode`, `decode`, `inspect`, `benchmark`, `demo`);
- parity tests against the unmodified upstream model, and measured CPU benchmarks;
- a self-contained HTML demo on synthetic KdV solitons and a sinusoid.

It is not a new model, not trained or fine-tuned, not faster than upstream, and not a reproduction of the paper.

## Results (Core Ultra 7 155U laptop, Windows 11, FP32)

| | |
|---|---|
| tokens vs unmodified upstream model | identical on 12/12 test fields; reconstruction within 4.8e-7 |
| tokens across 1, 2, 4, 8, 12 threads | identical on 12/12 fields |
| error vs true field (12 synthetic fields) | pooled rel-L1 0.73 % (0.30–2.00 % per field) |
| 1,232-field evaluation (14 synthetic families + 5 public datasets) | median rel-L1 0.71 % (p95 8.4 %); failure cases documented |
| vs conventional compressors (same fields, matched rel-L1) | SZ3 and wavelet coding need ~0.35× Ariadne's bytes; ZFP / DCT 1.4–1.7×: Ariadne is a tokenizer, not a competitive compressor |
| file size, 128×128 field | 3,662 B incl. header (17.9×); payload 2,944 B (22.26×) |
| encode + decode per field | 2.54 s at 4 threads, 2.15 s at 12 (upstream eval path: 2.48 / 2.12 s) |
| model load / peak memory | 0.28 s / 658 MiB |
| BF16 on this CPU | ~10× slower than FP32, 97.4–100 % token agreement: not recommended |

Full tables, protocol and the optimisations tried (none adopted: gains were within noise): [`docs/results.md`](docs/results.md).
Datasets: [`docs/datasets.md`](docs/datasets.md). Limitations: [`docs/limitations.md`](docs/limitations.md). Design: [`docs/architecture.md`](docs/architecture.md).

## Upstream workflows on CPU

The unmodified upstream scripts run through a launcher that sets paths and installs small platform shims (fork,
pread, uname, resource on Windows); a small synthetic registry covers all five upstream data types:

```bat
python -m ariadne_cpu.upstream_cpu.launch -m ariadne.joint.run convert --dataset cpu_grid2d --task 0 --n-tasks 1
python -m ariadne_cpu.upstream_cpu.launch -m ariadne.joint.run finalize --dataset cpu_grid2d
python -m ariadne_cpu.upstream_cpu.launch scripts/joint/train_joint.py --datasets cpu_grid2d --out runs/r ^
    --steps 10 --phase-a-steps 4 --device cpu --precision fp32 --workers grid2d=0,grid3d=0,mesh2d=0,surface3d=0,volume3d=0
python -m ariadne_cpu.upstream_cpu.launch scripts/joint/eval_joint.py --ckpt runs/r/ckpt_last.pt ^
    --datasets cpu_grid2d --out eval/r --device cpu --precision fp32
python -m ariadne_cpu.upstream_cpu.launch --fp32 scripts/joint/finetune_dataset.py --model ariadne ^
    --dataset cpu_grid2d_heldout --init upstream\ariadne\weights\ariadne_final.pt --out runs/ft --device cpu --workers 0
```

## Install (Windows, CPU only)

```bat
git clone --recurse-submodules https://github.com/Sudo-RR/Ariadne-CPU.git
cd Ariadne-CPU
py -3.11 -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install .[demo]
```

Linux/macOS: the same with `python3.11 -m venv .venv` and `.venv/bin/...` (expected to work; not benchmarked).

### Weights

Not included. They are `weights/ariadne_final.pt` in the upstream repository at commit
`a982ee125cff0cd341e9638f27ab65c837f6e191`, which the `--recurse-submodules` clone above fetches into
`upstream/ariadne/weights/`. Licence: **CC BY-NC 4.0** (non-commercial, attribution). Ariadne-CPU checks the hash and
refuses any other file unless told otherwise, and loads it with `torch.load(..., weights_only=True)`.

| file | bytes | SHA256 |
|---|---|---|
| `ariadne_final.pt` | 62,049,699 | `6d3738e7af2680d270db579d7ece4c09bf9b7351f23c75abdbd13820fa2348bd` |

## Use

```bat
set ARIADNE_CPU_CHECKPOINT=upstream\ariadne\weights\ariadne_final.pt
ariadne-cpu encode wave.npy wave.acpu --normalisation affine:300,25 --units K --axes x,t
ariadne-cpu inspect wave.acpu
ariadne-cpu decode wave.acpu reconstruction.npy
ariadne-cpu demo --output demo\demo.html
ariadne-cpu benchmark --output benchmarks\results\my_run.json
```

```python
from ariadne_cpu import Tokenizer, Affine

codec = Tokenizer.from_checkpoint("upstream/ariadne/weights/ariadne_final.pt", threads=4)
enc = codec.encode(field, normalisation=Affine(center=300.0, scale=25.0), units="K")   # field: (128, 128) float
codec.save(enc, "wave.acpu")
rec = codec.decode(codec.load("wave.acpu"))          # (128, 128) float32, physical units
```

- **Input:** a finite, real `(128, 128)` array (`.npy`, loaded without pickle). Nothing is resized or transposed;
  every 2D grid the checkpoint was trained on is 128×128, so other shapes are refused.
- **Normalisation** is explicit: `identity` (already normalised) or affine `(x − center) / scale`, given or fitted
  with `--fit calibration.npy ...` / `Affine.fit(arrays)`. It is stored in the file and inverted on decode.
- **Threads:** `--threads N`; on the 155U the torch default (12) was fastest. **Precision:** FP32 (BF16 experimental).

## Token file (`.acpu`)

`"ACPU"` · u16 version · u32 header length · UTF-8 JSON header · payload. One 23-bit word per patch,
`word = morph_id | amp_id << 13` (morphology 0–8191, amplitude 0–1023), packed LSB-first into a little-endian
bitstream, zero padding checked. The header records grid shape, patch size, leaf order, overlap, neighbourhood,
coordinate frame, normalisation, units, axes, token count, payload size, checkpoint SHA256, upstream commit and
encoder precision/threads, enough to rebuild the geometry and invert the normalisation without the original field.
Specification: `src/ariadne_cpu/tokenfile.py`. The 62 MB checkpoint is shared and excluded from per-field ratios.

## Reproduce

```bat
.venv\Scripts\pip install -e .[dev,demo]
.venv\Scripts\python -m pytest                                  & rem parity / upstream tests need the submodule; -m "not slow" skips the 3.5-min pipeline test
.venv\Scripts\python scripts\reference_upstream.py --out reference   & rem upstream-only CPU reference run
.venv\Scripts\python scripts\vendor_upstream.py --check              & rem vendored code == pinned upstream
```

Benchmarks: [`benchmarks/README.md`](benchmarks/README.md) (about 25 minutes).

## Citation and licence

Please cite the Ariadne paper if you use the model:

```bibtex
@article{lingsch2026ariadne,
  title   = {Ariadne: Discrete Tokenization for the Physical Sciences on Arbitrary Domains},
  author  = {Lingsch, Levi and Mousavi, Sepehr and De Lorenzis, Laura and Mishra, Siddhartha},
  journal = {arXiv preprint arXiv:2612.19893},
  year    = {2026}
}
```

Code: MIT (`LICENSE`), including the vendored upstream Ariadne code (MIT, see `NOTICE`). The Ariadne weights, and
outputs produced with them (token files, reconstructions, the demo page and its screenshots), are subject to
CC BY-NC 4.0: non-commercial use, with attribution.
