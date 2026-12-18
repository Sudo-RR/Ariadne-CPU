# Architecture

## What is upstream and what is ours

| part | origin |
|---|---|
| Network, quantizers, encoder context, context decoder, mixed-precision islands (`src/ariadne_cpu/_upstream/`) | **Upstream Ariadne**, commit `a982ee1`, vendored byte for byte except the `ariadne.` → `ariadne_cpu._upstream.` import rewrite (`PROVENANCE.json`, `tests/test_vendor.py`) |
| Grid geometry: `Grid2DBuilder`, kNN leaf graph, PoU pairs, collate (`_upstream/dataloader/region_patches.py`, `_upstream/joint/windows.py`) | **Upstream**, verbatim definition extracts (the rest of those modules reads datasets and imports h5py / omegaconf) |
| Checkpoint `ariadne_final.pt` | **Upstream authors**, CC BY-NC 4.0, not redistributed |
| CPU loading of the checkpoint (`build_from_checkpoint(ck, "cpu")`), CPU eval flags | **Upstream** (already existed) |
| `runtime.py`: hash-checked load, encode = `tokens(use_ctx=True)`, decode = `decode_ctx` on latents rebuilt from ids | ours (thin wrapper) |
| `tokenfile.py`: the `.acpu` 23-bit packed format and its validation | ours |
| `normalise.py`, `cli.py`, `metrics.py`, `fields.py`, `benchmark.py`, tests, demo | ours |

## Data flow

```
encode:  field (128x128, physical) --normalise--> y float32
         y --Grid2DBuilder.window + collate_windows--> batch (positions, values, kNN graph, PoU pairs)
         batch --JointTokenizer.tokens(use_ctx=True), FP32--> morph_id (1024,) in 0..8191, amp_id (1024,) in 0..1023
         ids --pack 23-bit words--> .acpu (header JSON + 2,944-byte payload)

decode:  .acpu --validate + unpack--> ids
         ids --CosineVQ.embed / FSQ.indices_to_codes--> z (1024, 9)
         z + geometry-only batch (no values) --JointTokenizer.decode_ctx, FP32--> 16,384 values (leaf order)
         --carve scatter--> (128x128) y --inverse normalisation--> field (physical)
```

The geometry is a deterministic function of the grid shape (128×128, 4×4 patches, overlap 0.5, kNN 12, cell-centre
frame with `dx = 1/128`); it is rebuilt at decode time, never stored. The decoder sees only `z` and that geometry: the
decode batch has no `leaf_val`, `leaf_pos`, `leaf_mask` or `q_val` entries, so a value-dependent decode is impossible
by construction (and `tests/test_decode.py` checks that the result equals decoding with the full batch).

## Latent reconstruction from ids

`z = [ (embed[morph_id] / vq.scale) * fsq_scale , indices_to_codes(amp_id) * amp_scale ]`, the same arithmetic as
upstream `quantize()` except the straight-through term: upstream computes the morph part as
`(zn + (q - zn)) / scale * scale`, which equals `q` only up to float32 rounding. Measured: |Δz| ≤ 7.5e-9, reconstruction
difference ≤ 5e-7 (normalised units), token ids identical.

## Precision and threads

FP32 is the reference (`precision_mode("fp32")`). The paper's evaluation ran BF16 autocast with FP32 islands; that mode
is available as `--precision bf16` but is experimental on CPU (see results). `--threads` calls
`torch.set_num_threads`, which is process-global.
