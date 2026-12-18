# Ariadne-CPU

A small CPU-first codec around the published **Ariadne** scientific field tokenizer
(L. Lingsch, S. Mousavi, L. De Lorenzis, S. Mishra, *Ariadne: Discrete Tokenization for the Physical Sciences on
Arbitrary Domains*, [arXiv:2612.19893](https://arxiv.org/abs/2612.19893);
code: [LeviLingsch/Ariadne](https://github.com/LeviLingsch/Ariadne)). Not affiliated with or endorsed by the authors.

It encodes a 128×128 scalar field into 1,024 Ariadne tokens, stores them as a true 23-bit-per-patch `.acpu` file, and
decodes that file in a separate process using only the tokens, the fixed grid geometry and the official checkpoint.

Upstream already runs on CPU (`build_from_checkpoint(ck, "cpu")`, `eval_joint.py --device cpu`). This project adds a
standalone package with a small dependency set, the packed token file format, an independent decoder, tests against
the unmodified upstream model, and (in progress) CPU benchmarks and a demo.

> Status: work in progress. Gates A–C are done (upstream CPU reference; package, file format and independent decode;
> parity tests and CPU benchmarks: see [`docs/results.md`](docs/results.md)). The demo follows.

## Install (Windows, CPU only)

```bat
py -3.11 -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install .
```

Runtime dependencies: torch (CPU wheel), numpy, scipy, einops. No CUDA.

### Weights

The weights are **not** included. They are the file `weights/ariadne_final.pt` of the upstream repository at commit
`a982ee125cff0cd341e9638f27ab65c837f6e191` (the `upstream/ariadne` submodule of this repository), licensed CC BY-NC
4.0 (non-commercial, attribution). Ariadne-CPU refuses any other file unless asked explicitly:

| file | bytes | SHA256 |
|---|---|---|
| `ariadne_final.pt` | 62,049,699 | `6d3738e7af2680d270db579d7ece4c09bf9b7351f23c75abdbd13820fa2348bd` |

It is loaded with `torch.load(..., weights_only=True)`.

## Use

```python
import numpy as np
from ariadne_cpu import Tokenizer, Affine

codec = Tokenizer.from_checkpoint("ariadne_final.pt", threads=4)
enc = codec.encode(field, normalisation=Affine(center=300.0, scale=25.0), units="K")   # field: (128, 128) float
codec.save(enc, "wave.acpu")
rec = codec.decode(codec.load("wave.acpu"))          # (128, 128) float32, physical units
```

```bat
set ARIADNE_CPU_CHECKPOINT=upstream\ariadne\weights\ariadne_final.pt
ariadne-cpu encode wave.npy wave.acpu --normalisation affine:300,25 --units K --axes x,t
ariadne-cpu inspect wave.acpu
ariadne-cpu decode wave.acpu reconstruction.npy
```

`normalisation` is explicit: `identity` (values already normalised) or an affine `(x - center) / scale`, either given
or fitted with `--fit calibration.npy ...` / `Affine.fit(arrays)`. It is stored in the file and inverted on decode.
Only 128×128 fields are accepted: every 2D grid the checkpoint was trained on is 128×128.

## Token file (`.acpu`)

`"ACPU"` · u16 version · u32 header length · UTF-8 JSON header · payload. One 23-bit word per patch,
`word = morph_id | amp_id << 13`, packed LSB-first into a little-endian bitstream (see `src/ariadne_cpu/tokenfile.py`).
A 128×128 field is 2,944 payload bytes (22.26× smaller than 65,536 B of float32); with the ~0.7 KB header the whole
file is about 3.65 KB (~17.9×). The checkpoint (62 MB) is shared and not counted per field.

## Tests

```bat
.venv\Scripts\pip install -e .[dev]
.venv\Scripts\python -m pytest
```

Tests that compare against the unmodified upstream code need the submodule (`git submodule update --init`) and the
`dev` extra. `scripts/reference_upstream.py` reproduces the Gate A reference run, and `scripts/vendor_upstream.py
--check` verifies the vendored upstream code (`src/ariadne_cpu/_upstream/`, listed in `PROVENANCE.json`).

## License

Code: MIT (`LICENSE`), including the vendored upstream Ariadne code (MIT, see `NOTICE`). The Ariadne weights and
anything produced with them are subject to CC BY-NC 4.0.
