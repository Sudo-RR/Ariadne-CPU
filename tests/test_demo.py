import re

import pytest

pytest.importorskip("plotly")
pytestmark = pytest.mark.model


def test_demo_page_from_real_run(codec, checkpoint, tmp_path):
    from ariadne_cpu import demo
    out = demo.build(checkpoint, tmp_path / "demo.html", threads=4, runs=1, log=lambda *_: None)
    page = out.read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>")
    assert not re.search(r"<script[^>]*\bsrc=", page) and "Plotly.newPlot" in page   # plotly.js inlined
    assert codec.checkpoint_sha256[:16] in page and "a982ee1" in page
    assert page.count("data:application/octet-stream;base64,") == len(demo.DEMO_FIELDS)
    assert re.search(r"3,6\d\d B incl\.", page)                                # real file size
    assert "CC BY-NC 4.0" in page and "not affiliated" in page
