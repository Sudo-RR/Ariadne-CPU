# Limitations

- **128×128 scalar 2D grids only.** Every 2D grid in the checkpoint's training mixture is 128×128, and the model
  sees leaf size relative to the grid's longest side, so other resolutions would be out of distribution. Other
  shapes, 3D grids, meshes, point clouds and irregular geometry (all supported by upstream Ariadne) are refused here.
- **One field per call.** No batching across fields; each field's tokens are independent of other fields.
- **Normalisation is the caller's job.** Identity or an affine `(x − center) / scale`, given or fitted on a
  calibration set. The checkpoint was trained on per-dataset z-scored values (|y| up to ~50 in its grid statistics);
  far outside that range the 1,024-level amplitude code saturates. Encode warns above |y| = 50; it never clips. The
  upstream asinh transform is not offered (no 2D grid field used it in training).
- **Lossy, with a resolution floor.** Median relative L1 is 0.4–1 % across 1,232 evaluation fields, but structure
  below about 1e-2 of the field's normalised scale is lost (near-constant fields), content finer than a 4×4 patch
  is lost (multiscale fields: up to ~29 % error), discontinuities are smeared, and fields spanning many orders of
  magnitude are poorly served by one affine normalisation (log-normal fields). See `docs/results.md`.
- **FP32 is the reference.** The paper's numbers were produced with BF16 autocast (with FP32 islands) on GPUs; our
  FP32 CPU numbers are not the paper's protocol and are not compared to it. BF16 on CPUs without native BF16
  instructions (such as the Core Ultra 7 155U used here) is about 10× slower than FP32 and changes up to a few
  percent of tokens; it is experimental.
- **Thread count.** Token ids were identical for 1–12 threads on every test field, but this is measured, not
  guaranteed: different BLAS reduction orders can in principle flip a near-tie code. The encode thread count is
  recorded in each file's header. `--threads` sets a process-wide torch setting.
- **Latents are rebuilt to float32 rounding, not bitwise.** Upstream's quantized latent carries straight-through
  arithmetic; rebuilding it from the ids differs by ≤ 1e-8, giving reconstruction differences ≤ 1e-6.
- **No payload checksum (format v1).** The parser rejects malformed headers, wrong lengths, nonzero padding and
  out-of-range values, but a bit flip inside the payload yields different, valid-looking token ids and decodes without
  error. An integrity check needs a new format version (planned with the archive format; v1 files stay readable).
- **Same checkpoint required.** A token file names the checkpoint by SHA256 and is only decoded with that exact file.
  Weights are not bundled (CC BY-NC 4.0); fetch them from the upstream repository.
- **Measured on one machine.** Benchmarks come from one Windows laptop (Core Ultra 7 155U, 15 W, hybrid P/E cores);
  other CPUs will differ, and laptop power limits add run-to-run variance. Linux and macOS are expected to work (pure
  PyTorch/NumPy/SciPy) but were not benchmarked.
- **CPU training is for small runs.** Upstream training and fine-tuning run on CPU (see `cpu_compatibility.md`), at
  ~25–40 s per step on a laptop; reproducing the paper's 300,000-step training is out of scope.
- **Not a storage compressor.** At matched error SZ3 and wavelet coding need about a third of Ariadne's bytes and are
  ~2,000× faster (see `results.md`).
- **Our own encode/decode API covers 128×128 2D grids.** Every other upstream geometry (3D grids, meshes, surfaces,
  volumes) runs on CPU through the upstream pipeline and launcher; `.acpu` v1 stores up to 8,192 morphology codes
  (the official model), so FSQ-morphology models cannot be saved in it.
