"""Reproducible CPU benchmark: latency per stage, thread sweep, upstream reference, accuracy, file sizes, BF16.

    ariadne-cpu benchmark --checkpoint ariadne_final.pt --output benchmarks/results/fp32.json

Timing protocol: `warmup` discarded rounds, then `runs` measured rounds. Stages that are compared across thread
counts are INTERLEAVED (each round visits every thread count) so slow drifts (thermal throttling, background load)
spread over all settings instead of biasing one. Reported per stage: median, p95, min, mean, n. Inference timings
exclude file I/O, plotting and warm-up; end-to-end timings (encode -> write -> read -> decode) are reported separately.

Accuracy is reported twice and never mixed:
  vs_true      reconstruction vs the analytical field (the codec's lossy error),
  vs_upstream  our pipeline vs the unmodified upstream pipeline (implementation error; should be ~0).
"""
from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from ariadne_cpu import __version__, geometry, metrics, tokenfile
from ariadne_cpu.fields import FIXTURES, corpus
from ariadne_cpu.runtime import UPSTREAM_COMMIT, Tokenizer, sha256_file

DEFAULT_UPSTREAM = Path(__file__).resolve().parents[2] / "upstream" / "ariadne"


# ──────────────────────────────────────────────────────────────────────────────
# environment
# ──────────────────────────────────────────────────────────────────────────────
def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def environment() -> dict:
    env = dict(cpu=cpu_name(), logical_cpus=os.cpu_count(), os=platform.platform(), python=sys.version.split()[0],
               torch=torch.__version__, numpy=np.__version__, ariadne_cpu=__version__,
               torch_default_threads=torch.get_num_threads(), mkldnn=torch.backends.mkldnn.is_available(),
               cuda_available=torch.cuda.is_available())
    import scipy
    env["scipy"] = scipy.__version__
    env["torch_cpu_capability"] = torch.backends.cpu.get_cpu_capability()     # ATen kernel dispatch level
    env["torch_quantized_engines"] = list(torch.backends.quantized.supported_engines)
    try:
        from numpy._core._multiarray_umath import __cpu_features__
        env["numpy_cpu_features"] = sorted(k for k, v in __cpu_features__.items() if v)
    except ImportError:
        pass
    try:                                     # optional; note: py-cpuinfo does not report AVX-VNNI (CPUID leaf 7.1)
        import cpuinfo
        env["cpuid_flags"] = sorted(cpuinfo.get_cpu_info().get("flags", []))
    except Exception:                                                # noqa: BLE001 -- optional diagnostics
        pass
    try:
        import psutil
        env["physical_cores"] = psutil.cpu_count(logical=False)
        env["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
        bat = psutil.sensors_battery()
        env["on_ac_power"] = None if bat is None else bool(bat.power_plugged)
    except ImportError:
        pass
    if sys.platform == "win32":
        try:
            env["power_scheme"] = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True,
                                                 timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return env


def stats(xs) -> dict:
    a = np.asarray(xs, np.float64)
    return dict(n=int(a.size), median=float(np.median(a)), p95=float(np.percentile(a, 95)), min=float(a.min()),
                mean=float(a.mean()), samples=[float(x) for x in a])


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


# ──────────────────────────────────────────────────────────────────────────────
# upstream reference (the unmodified submodule)
# ──────────────────────────────────────────────────────────────────────────────
class Upstream:
    """Upstream's own eval path for one 2D grid field: Grid2DBuilder -> collate_windows -> to_device ->
    precision_mode -> reconstruct -> carve scatter (scripts/joint/eval_joint.py)."""

    def __init__(self, path, checkpoint):
        path = Path(path).resolve()
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
        from ariadne.dataloader.region_patches import to_device
        from ariadne.joint.model import build_from_checkpoint
        from ariadne.joint.windows import GRID_BLOCK, KNN, OVERLAP, Grid2DBuilder, collate_windows
        from ariadne.model.mixed_precision import precision_mode
        self.to_device, self.collate, self.precision_mode = to_device, collate_windows, precision_mode
        self.model = build_from_checkpoint(torch.load(checkpoint, map_location="cpu", weights_only=True), "cpu")
        self.bld = Grid2DBuilder((128, 128), GRID_BLOCK[2], OVERLAP, KNN)

    def reconstruct(self, y, precision="fp32"):
        w = self.bld.window(y, dict(ds="bench", field="u"))
        b = self.to_device(self.collate([w]), torch.device("cpu"))
        with self.precision_mode(precision, torch.device("cpu")):
            pred, tk = self.model.reconstruct(b, chunk=1 << 18)
        grid = np.empty(y.size, np.float64)
        grid[self.bld.gl.carve[w["q_leaf"], w["q_slot"]]] = pred.double().numpy()
        return grid.reshape(y.shape), tk


# ──────────────────────────────────────────────────────────────────────────────
# the benchmark
# ──────────────────────────────────────────────────────────────────────────────
def peak_rss_subprocess(checkpoint, threads) -> dict | None:
    """Peak working set / max RSS of a fresh process that loads the codec, encodes and decodes one field."""
    code = (
        "import sys, json, numpy as np\n"
        "from ariadne_cpu import Tokenizer\nfrom ariadne_cpu.fields import sinusoid\n"
        f"c = Tokenizer.from_checkpoint(r'{checkpoint}', threads={threads})\n"
        "c.decode(c.encode(sinusoid()))\n"
        "import psutil; m = psutil.Process().memory_info()\n"
        "print(json.dumps(dict(peak_bytes=getattr(m, 'peak_wset', None) or getattr(m, 'rss'), "
        "rss_now_bytes=m.rss, measure='peak_wset' if hasattr(m, 'peak_wset') else 'rss_at_end')))\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if r.returncode != 0:
        return dict(error=r.stderr.strip()[-500:])
    d = json.loads(r.stdout.strip().splitlines()[-1])
    d["peak_mib"] = round(d["peak_bytes"] / 2 ** 20, 1)
    return d


def run(checkpoint, output, threads_list=(1, 2, 4, 8, 12), threads=4, warmup=5, runs=20, upstream=None,
        bf16=True, seeds=(0, 1), field="sinusoid", bf16_warmup=1, bf16_runs=5, log=print) -> dict:
    checkpoint = str(Path(checkpoint).resolve())
    rep = dict(schema="ariadne-cpu-benchmark-v2", created=time.strftime("%Y-%m-%dT%H:%M:%S"),
               environment=environment(), protocol=dict(warmup=warmup, runs=runs, threads=threads,
                                                       threads_list=list(threads_list), field=field,
                                                       corpus_seeds=list(seeds), precision="fp32", units="seconds"),
               checkpoint=dict(path=checkpoint, bytes=Path(checkpoint).stat().st_size), upstream_commit=UPSTREAM_COMMIT)
    t_hash, digest = timed(lambda: sha256_file(checkpoint))
    rep["checkpoint"].update(sha256=digest)
    lat = {}

    # model load (hash check + weights_only torch.load + build)
    load = []
    for i in range(warmup + runs):
        dt, codec = timed(lambda: Tokenizer.from_checkpoint(checkpoint, threads=threads))
        if i >= warmup:
            load.append(dt)
    lat["model_load"] = stats(load)
    lat["checkpoint_sha256"] = stats([t_hash])
    log(f"[bench] model load median {lat['model_load']['median']:.3f} s")

    # geometry: cold (builder from scratch) and cached (per-field window + collate / geometry-only batch)
    y = FIXTURES[field]()
    cold, enc_b, dec_b = [], [], []
    for i in range(warmup + runs):
        geometry.builder.cache_clear()
        geometry._decode_batch.cache_clear()
        dt, _ = timed(geometry.builder)
        d1, _ = timed(lambda: geometry.encode_batch(y))
        if i >= warmup:
            cold.append(dt)
            enc_b.append(d1)
    for i in range(warmup + runs):
        d2, _ = timed(geometry.decode_batch)
        if i >= warmup:
            dec_b.append(d2)
    lat["geometry_cold"] = stats(cold)
    lat["encode_batch_per_field"] = stats(enc_b)
    lat["decode_batch_cached"] = stats(dec_b)

    # pack / unpack (no model): bytes in memory, and file write + read
    enc = codec.encode(y)
    pk, up, wr, rd = [], [], [], []
    tmp = Path(tempfile.mkdtemp(prefix="acpu_bench_"))
    for i in range(warmup + runs):
        d1, data = timed(lambda: tokenfile.dumps(enc))
        d2, _ = timed(lambda data=data: tokenfile.loads(data))
        d3, _ = timed(lambda: tokenfile.write(enc, tmp / "f.acpu"))
        d4, _ = timed(lambda: tokenfile.read(tmp / "f.acpu"))
        if i >= warmup:
            pk.append(d1)
            up.append(d2)
            wr.append(d3)
            rd.append(d4)
    lat.update(pack=stats(pk), unpack=stats(up), file_write=stats(wr), file_read=stats(rd))
    rep["file"] = dict(payload_bytes=enc.header["tokens"]["payload_bytes"], file_bytes=len(tokenfile.dumps(enc)),
                       float32_bytes=128 * 128 * 4)
    rep["file"].update(ratio_payload=rep["file"]["float32_bytes"] / rep["file"]["payload_bytes"],
                       ratio_file=rep["file"]["float32_bytes"] / rep["file"]["file_bytes"],
                       header_bytes=rep["file"]["file_bytes"] - rep["file"]["payload_bytes"])

    # thread sweep, interleaved: our encode, our decode, upstream eval pipeline
    up_ref = None
    if upstream:
        try:
            up_ref = Upstream(upstream, checkpoint)
        except Exception as ex:                                       # noqa: BLE001 -- reported, sweep continues
            rep["upstream_error"] = f"{type(ex).__name__}: {ex}"
            log(f"[bench] upstream reference unavailable: {ex}")
    sweep = {t: dict(encode=[], decode=[], upstream_reconstruct=[]) for t in threads_list}
    log(f"[bench] thread sweep {list(threads_list)}: {warmup} + {runs} interleaved rounds")
    for i in range(warmup + runs):
        for t in threads_list:
            torch.set_num_threads(t)
            d1, e = timed(lambda: codec.encode(y))
            d2, _ = timed(lambda e=e: codec.decode_normalised(e.morph, e.amp))
            d3 = timed(lambda: up_ref.reconstruct(y))[0] if up_ref else None
            if i >= warmup:
                sweep[t]["encode"].append(d1)
                sweep[t]["decode"].append(d2)
                if d3 is not None:
                    sweep[t]["upstream_reconstruct"].append(d3)
        if i == warmup - 1 or (i >= warmup and (i - warmup + 1) % 5 == 0):
            log(f"[bench]   round {i + 1}/{warmup + runs}")
    torch.set_num_threads(threads)
    rep["thread_sweep"] = {str(t): {k: stats(v) for k, v in d.items() if v} for t, d in sweep.items()}
    for d in rep["thread_sweep"].values():
        d["ours_encode_plus_decode_median"] = d["encode"]["median"] + d["decode"]["median"]
        d["fields_per_second"] = 1.0 / d["ours_encode_plus_decode_median"]

    # end-to-end with file I/O at the default thread count
    e2e = []
    for i in range(warmup + runs):
        def full():
            e = codec.encode(y)
            codec.save(e, tmp / "e2e.acpu")
            return codec.decode(codec.load(tmp / "e2e.acpu"))
        dt, _ = timed(full)
        if i >= warmup:
            e2e.append(dt)
    lat["end_to_end_with_file_io"] = stats(e2e)
    rep["latency"] = lat
    log(f"[bench] end-to-end median {lat['end_to_end_with_file_io']['median']:.3f} s at {threads} threads")

    # accuracy over the corpus, parity with upstream, thread-count token agreement
    acc, pairs = {}, []
    for name, x in corpus(seeds):
        e = codec.encode(x)
        rec = codec.decode(e, dtype=np.float64)
        row = dict(vs_true=metrics.errors(rec, x), unique_morph=int(np.unique(e.morph).size),
                   amp_range=[int(e.amp.min()), int(e.amp.max())])
        pairs.append((rec, x))
        if up_ref:
            ref, tk = up_ref.reconstruct(x)
            row["vs_upstream"] = dict(
                morph_agree=float(np.mean(e.morph == tk["morph_idx"].numpy())),
                amp_agree=float(np.mean(e.amp == tk["amp_idx"].numpy())),
                z_max_abs=float((codec.latents(e.morph, e.amp) - tk["z"]).abs().max()),
                rec_max_abs=float(np.abs(rec - ref).max()),
                upstream_vs_true=metrics.errors(ref, x))
        agree = {}
        for t in threads_list:
            torch.set_num_threads(t)
            e2 = codec.encode(x)
            agree[str(t)] = float(np.mean((e2.morph == e.morph) & (e2.amp == e.amp)))
        torch.set_num_threads(threads)
        row["token_agreement_vs_threads"] = agree
        acc[name] = row
    rep["accuracy"] = dict(fields=acc, pooled_rel_l1=metrics.pooled_rel_l1(pairs),
                           note="identity normalisation; analytical fields in their own (normalised) units")
    log(f"[bench] corpus pooled rel-L1 {rep['accuracy']['pooled_rel_l1']:.5f}")

    # BF16 (experimental): agreement, accuracy delta, timing -- identical inputs and hardware
    if bf16:
        c16 = Tokenizer(codec.model, codec.checkpoint_sha256, threads, "bf16")
        b = {}
        for name, x in corpus(seeds):
            e32 = codec.encode(x)
            e16 = c16.encode(x)
            r32 = codec.decode(e32, dtype=np.float64)
            r16 = c16.decode(e16, dtype=np.float64)
            b[name] = dict(morph_agree=float(np.mean(e16.morph == e32.morph)),
                           amp_agree=float(np.mean(e16.amp == e32.amp)),
                           amp_abs_dlevel_mean=float(np.abs(e16.amp - e32.amp).mean()),
                           rel_l1_fp32=metrics.errors(r32, x)["rel_l1"], rel_l1_bf16=metrics.errors(r16, x)["rel_l1"],
                           max_abs_bf16_vs_fp32=float(np.abs(r16 - r32).max()))
        bt = dict(encode=[], decode=[])
        for i in range(bf16_warmup + bf16_runs):         # bf16 is ~10x slower here: fewer runs, disclosed
            d1, e = timed(lambda: c16.encode(y))
            d2, _ = timed(lambda e=e: c16.decode_normalised(e.morph, e.amp))
            if i >= bf16_warmup:
                bt["encode"].append(d1)
                bt["decode"].append(d2)
        rep["bf16"] = dict(fields=b, timing={k: stats(v) for k, v in bt.items()}, threads=threads,
                           warmup=bf16_warmup, runs=bf16_runs,
                           note="torch CPU autocast bfloat16 with upstream's fp32 islands; experimental")
        log(f"[bench] bf16 encode {rep['bf16']['timing']['encode']['median']:.3f} s, decode "
            f"{rep['bf16']['timing']['decode']['median']:.3f} s")

    rep["memory"] = peak_rss_subprocess(checkpoint, threads)
    write(rep, output)
    return rep


# ──────────────────────────────────────────────────────────────────────────────
# outputs
# ──────────────────────────────────────────────────────────────────────────────
def write(rep: dict, output):
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    rows = [("stage", "threads", "precision", "n", "median_s", "p95_s", "min_s", "mean_s")]
    for k, s in rep["latency"].items():
        rows.append((k, rep["protocol"]["threads"], "fp32", s["n"], s["median"], s["p95"], s["min"], s["mean"]))
    for t, d in rep["thread_sweep"].items():
        for k, s in d.items():
            if isinstance(s, dict):
                rows.append((k, t, "fp32", s["n"], s["median"], s["p95"], s["min"], s["mean"]))
    for k, s in (rep.get("bf16") or {}).get("timing", {}).items():
        rows.append((k, rep["protocol"]["threads"], "bf16", s["n"], s["median"], s["p95"], s["min"], s["mean"]))
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    out.with_suffix(".md").write_text(report_md(rep), encoding="utf-8")


def _f(x, nd=3):
    return "NA" if x is None else f"{x:.{nd}f}"


def report_md(r: dict) -> str:
    env, p, L = r["environment"], r["protocol"], r["latency"]
    s = [f"# Ariadne-CPU benchmark ({r['created']})", "",
         f"CPU {env.get('cpu')} ({env.get('physical_cores', '?')} cores / {env['logical_cpus']} threads), "
         f"{env.get('ram_gb', '?')} GB, {env['os']}; Python {env['python']}, torch {env['torch']}; AC power: "
         f"{env.get('on_ac_power', 'unknown')}.",
         f"Checkpoint SHA256 `{r['checkpoint']['sha256']}`; upstream `{r['upstream_commit'][:12]}`. Precision FP32 "
         f"unless stated. {p['warmup']} warm-up + {p['runs']} measured runs per entry; field `{p['field']}` 128x128.",
         "", "## Latency (seconds, default threads = %d)" % p["threads"], "",
         "| stage | median | p95 | n |", "|---|---|---|---|"]
    for k, v in L.items():
        s.append(f"| {k} | {_f(v['median'], 4)} | {_f(v['p95'], 4)} | {v['n']} |")
    s += ["", "## Thread sweep (interleaved; seconds, median / p95)", "",
          "| threads | encode | decode | encode+decode | fields/s | upstream reconstruct |", "|---|---|---|---|---|---|"]
    for t, d in r["thread_sweep"].items():
        u = d.get("upstream_reconstruct")
        s.append(f"| {t} | {_f(d['encode']['median'])} / {_f(d['encode']['p95'])} | {_f(d['decode']['median'])} / "
                 f"{_f(d['decode']['p95'])} | {_f(d['ours_encode_plus_decode_median'])} | {_f(d['fields_per_second'], 2)} | "
                 + (f"{_f(u['median'])} / {_f(u['p95'])}" if u else "n/a") + " |")
    f = r["file"]
    s += ["", "## Size", "",
          f"Payload {f['payload_bytes']} B, file {f['file_bytes']} B (header {f['header_bytes']} B), float32 field "
          f"{f['float32_bytes']} B: ratio {f['ratio_payload']:.2f}x (payload), {f['ratio_file']:.2f}x (whole file). "
          "Checkpoint weights (shared) excluded.", "",
          "## Accuracy (identity normalisation)", "",
          f"Pooled rel-L1 over the corpus: {_f(r['accuracy']['pooled_rel_l1'], 5)}", "",
          "| field | rel-L1 | rel-L2 | MAE | max abs | tokens = upstream | max abs vs upstream | tokens same for all thread counts |",
          "|---|---|---|---|---|---|---|---|"]
    for n, a in r["accuracy"]["fields"].items():
        v, u = a["vs_true"], a.get("vs_upstream")
        same = all(x == 1.0 for x in a["token_agreement_vs_threads"].values())
        s.append(f"| {n} | {_f(v['rel_l1'], 5)} | {_f(v['rel_l2'], 5)} | {v['mae']:.2e} | {v['max_abs']:.2e} | "
                 + (f"{u['morph_agree'] * 100:.2f}% / {u['amp_agree'] * 100:.2f}% | {u['rec_max_abs']:.1e}"
                    if u else "n/a | n/a") + f" | {'yes' if same else 'NO'} |")
    if r.get("bf16"):
        b = r["bf16"]
        s += ["", "## BF16 (experimental) vs FP32, same inputs", "",
              f"Timing at {b['threads']} threads ({b['warmup']} warm-up + {b['runs']} runs): encode {_f(b['timing']['encode']['median'])} s, decode "
              f"{_f(b['timing']['decode']['median'])} s (medians).", "",
              "| field | morph agree | amp agree | rel-L1 fp32 | rel-L1 bf16 | max abs bf16 vs fp32 |", "|---|---|---|---|---|---|"]
        for n, a in b["fields"].items():
            s.append(f"| {n} | {a['morph_agree'] * 100:.2f}% | {a['amp_agree'] * 100:.2f}% | {_f(a['rel_l1_fp32'], 5)} | "
                     f"{_f(a['rel_l1_bf16'], 5)} | {a['max_abs_bf16_vs_fp32']:.2e} |")
    m = r.get("memory") or {}
    s += ["", f"Peak memory (fresh process: load + encode + decode): {m.get('peak_mib', 'n/a')} MiB ({m.get('measure', '')})."]
    return "\n".join(s) + "\n"
