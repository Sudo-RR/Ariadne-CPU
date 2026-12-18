"""CPU support for the unmodified upstream workflows: platform shims, checkpoint compatibility, and a small end-to-end
run of upstream's own convert -> finalize -> PoU cache -> train (phase A -> B) -> resume -> evaluate pipeline."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import ROOT, UPSTREAM

pytestmark = pytest.mark.upstream


@pytest.fixture(scope="module")
def shims(upstream):
    from ariadne_cpu.upstream_cpu import launch
    launch.install_shims()
    return launch


def test_pread_shim_is_binary_and_positional(shims, tmp_path):
    data = bytes(range(256)) * 4 + b"\r\n\x1a\r\n tail"            # CRLF and Ctrl-Z: text mode would corrupt these
    p = tmp_path / "f.bin"
    p.write_bytes(data)
    fd = os.open(p, os.O_RDONLY)                                   # exactly as upstream pou_cache opens it
    try:
        os.lseek(fd, 7, os.SEEK_SET)
        for off, n in [(0, 10), (1020, 20), (len(data) - 8, 8), (500, 600)]:
            assert os.pread(fd, n, off) == data[off:off + n]
        assert os.lseek(fd, 0, os.SEEK_CUR) == 7                    # file offset untouched, as POSIX pread
    finally:
        os.close(fd)


def test_uname_and_resource_available(shims):
    u = os.uname()
    assert u.nodename and u.sysname
    import resource
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 1024        # KiB, a Python process is > 1 MiB


def test_fork_context_available(shims):
    import multiprocessing
    ctx = multiprocessing.get_context("fork")
    assert ctx.get_start_method() in ("fork", "spawn")


def _fresh_checkpoint(tmp_path, phase, upstream):
    """A randomly initialised upstream JointTokenizer with upstream's default (FSQ) morphology, saved like
    train_joint.py does (config + model + phase + step, plus NumPy content)."""
    from ariadne.joint.model import JointTokenizer
    torch.manual_seed(0)
    m = JointTokenizer()
    if phase == "B":
        m.switch_to_phase_b()
    ck = dict(config=dict(model=m.config()), model=m.state_dict(), phase=phase, step=1,
              rng=dict(numpy=np.random.default_rng(0).bit_generator.state, arr=np.arange(3.0)))
    p = tmp_path / f"fresh_{phase}.pt"
    torch.save(ck, p)
    return p


@pytest.mark.parametrize("phase", ["A", "B"])
def test_fresh_fsq_checkpoint_matches_upstream_reconstruct(upstream, tmp_path, phase):
    from ariadne_cpu import Tokenizer, geometry
    from ariadne_cpu.fields import asymmetric_gaussian
    from ariadne_cpu._upstream.model.mixed_precision import precision_mode
    p = _fresh_checkpoint(tmp_path, phase, upstream)
    with pytest.raises(ValueError, match="SHA256"):
        Tokenizer.from_checkpoint(p)                               # unknown checkpoints still need opt-in
    c = Tokenizer.from_checkpoint(p, allow_unknown_checkpoint=True)  # NumPy content: allow-listed reconstructors
    assert type(c.model.tok.morph_q).__name__ == "FSQ" and c.model.phase == phase
    x = asymmetric_gaussian()
    e = c.encode(x)
    r = c.decode_normalised(e.morph, e.amp)
    b = geometry.encode_batch(x)
    with torch.no_grad(), precision_mode("fp32", torch.device("cpu")):
        pred, tk = c.model.reconstruct(b)
    ref = np.empty(x.size)
    ref[geometry.scatter_index()] = pred.double().numpy()
    assert np.array_equal(e.morph, tk["morph_idx"].numpy()) and np.array_equal(e.amp, tk["amp_idx"].numpy())
    assert (c.latents(e.morph, e.amp) - tk["z"]).abs().max().item() <= 1e-6
    assert np.abs(r.ravel() - ref).max() <= 1e-5


def test_arbitrary_pickles_still_refused(tmp_path):
    from ariadne_cpu.runtime import load_checkpoint

    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))
    p = tmp_path / "evil.pt"
    torch.save({"x": Evil()}, p)
    import pickle
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(p)


def run_upstream(args, root, timeout=1800):
    env = dict(os.environ, JOINT_ROOT=str(root), JOINT_LOCAL=str(root))
    env.pop("JOINT_REGISTRY", None)
    r = subprocess.run([sys.executable, "-m", "ariadne_cpu.upstream_cpu.launch", *args], capture_output=True,
                       text=True, env=env, cwd=ROOT, timeout=timeout)
    assert r.returncode == 0, (args, r.stdout[-3000:], r.stderr[-3000:])
    return r.stdout + r.stderr


@pytest.mark.slow
def test_end_to_end_upstream_pipeline_on_cpu(upstream, tmp_path):
    """convert + finalize (grid2d, mesh2d), PoU cache (2 processes), train 3 steps through the phase A -> B switch,
    resume one more step, evaluate: all with the unmodified upstream scripts."""
    if not (UPSTREAM / "scripts" / "joint" / "train_joint.py").is_file():
        pytest.skip("upstream scripts not checked out")
    root = tmp_path / "joint"
    for d in ("cpu_grid2d", "cpu_mesh2d"):
        run_upstream(["-m", "ariadne.joint.run", "convert", "--dataset", d, "--task", "0", "--n-tasks", "1"], root)
        run_upstream(["-m", "ariadne.joint.run", "finalize", "--dataset", d], root)
    out = run_upstream(["scripts/joint/build_pou_cache.py", "build", "--dataset", "cpu_mesh2d", "--procs", "2"], root)
    assert "built" in out
    run_upstream(["scripts/joint/build_pou_cache.py", "finalize", "--dataset", "cpu_mesh2d"], root)
    run = tmp_path / "run"
    common = ["scripts/joint/train_joint.py", "--datasets", "cpu_grid2d,cpu_mesh2d", "--out", str(run),
              "--phase-a-steps", "2", "--warmup", "1", "--val-every", "100", "--ckpt-every", "1", "--keep-every", "100",
              "--log-every", "1", "--msg-every", "100", "--collapse-every", "100", "--workers",
              "grid2d=0,grid3d=0,mesh2d=0,surface3d=0,volume3d=0", "--val-windows", "1", "--val-batch", "1",
              "--device", "cpu", "--precision", "fp32"]
    out = run_upstream(common + ["--steps", "3", "--resume", "none"], root)
    assert "[step      3 B]" in out
    out = run_upstream(common + ["--steps", "4", "--resume", "auto"], root)
    assert "resuming from" in out and "[step      4 B]" in out
    ck = torch.load(run / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert ck["phase"] == "B" and ck["step"] == 4
    ev = tmp_path / "eval"
    run_upstream(["scripts/joint/eval_joint.py", "--ckpt", str(run / "ckpt_last.pt"), "--datasets",
                  "cpu_grid2d,cpu_mesh2d", "--out", str(ev), "--device", "cpu", "--precision", "fp32",
                  "--max-items", "1"], root)
    for d in ("cpu_grid2d", "cpu_mesh2d"):
        rec = json.loads((ev / f"{d}.json").read_text())
        assert np.isfinite(rec["mean_relL1"])
