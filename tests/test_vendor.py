"""The vendored upstream code differs from the pinned upstream files only by the import-path rewrite."""
from __future__ import annotations

import ast
import hashlib
import json

import pytest

from conftest import ROOT, UPSTREAM

PROV = json.loads((ROOT / "PROVENANCE.json").read_text(encoding="utf-8"))
OLD, NEW = "ariadne.", "ariadne_cpu._upstream."


def upstream_text(path: str) -> str:
    p = UPSTREAM / path
    if not p.is_file():
        pytest.skip("upstream submodule not checked out")
    return p.read_bytes().decode("utf-8").replace("\r\n", "\n")       # worktree may be CRLF (core.autocrlf)


def vendored_text(path: str) -> str:
    return (ROOT / path).read_bytes().decode("utf-8")


def test_provenance_commit_matches_submodule():
    import shutil
    import subprocess
    if shutil.which("git") is None or not (UPSTREAM / ".git").exists():
        pytest.skip("git or submodule unavailable")
    head = subprocess.run(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    pinned = subprocess.run(["git", "-C", str(ROOT), "ls-tree", "HEAD", "upstream/ariadne"], capture_output=True,
                            text=True).stdout.split()
    assert head.strip() == PROV["commit"]
    assert pinned[2] == PROV["commit"]                   # the superproject's gitlink


@pytest.mark.parametrize("rec", [r for r in PROV["files"] if r["kind"] == "whole"], ids=lambda r: r["upstream"])
def test_whole_files_imports_only(rec):
    up = upstream_text(rec["upstream"])
    ve = vendored_text(rec["vendored"])
    assert hashlib.sha256(up.encode()).hexdigest() == rec["upstream_sha256"]
    assert hashlib.sha256(ve.encode()).hexdigest() == rec["vendored_sha256"]
    ul, vl = up.split("\n"), ve.split("\n")
    assert len(ul) == len(vl)
    for a, b in zip(ul, vl, strict=True):
        if a != b:
            s = b.strip()
            assert s.startswith(("from " + NEW, "import " + NEW)), b
            assert b.replace(NEW, OLD) == a


@pytest.mark.parametrize("rec", [r for r in PROV["files"] if r["kind"] == "extract"], ids=lambda r: r["upstream"])
def test_extracts_are_verbatim(rec):
    up = upstream_text(rec["upstream"])
    ve = vendored_text(rec["vendored"])
    assert hashlib.sha256(ve.encode()).hexdigest() == rec["vendored_sha256"]
    lines = up.splitlines(keepends=True)
    segs = {}
    for node in ast.parse(up).body:
        name = (node.name if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else
                node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
        if name:
            start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
            segs[name] = "".join(lines[start - 1:node.end_lineno])
    for name, digest in rec["definitions"].items():
        assert hashlib.sha256(segs[name].encode()).hexdigest() == digest, name
        assert segs[name] in ve, name


def test_runtime_imports_no_upstream_or_dataset_deps():
    import subprocess
    import sys
    code = ("import sys; import ariadne_cpu.runtime, ariadne_cpu.cli; "
            "bad=[m for m in sys.modules if m.split('.')[0] in ('ariadne','h5py','omegaconf')]; print(bad); "
            "sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
