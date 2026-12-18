"""Common interface over Ariadne and conventional compressors for the Phase II-C benchmark.

Every compressor turns a (128, 128) float32 field in PHYSICAL units into a self-contained byte string and back. Sizes
are the complete byte strings: each baseline carries a minimal binary header (codec tag, shape, parameters) with
exactly what its decoder needs; Ariadne's is its real .acpu file (JSON header included). Established algorithms come
from maintained libraries (zfpy, pysz = official SZ3 bindings, zstandard, PyWavelets, scipy.fft); only the simple
transform-truncation baselines are written here.

Knob: the single adjustable parameter used for rate-distortion sweeps and matching. `increasing_rate=True` means a
larger knob value gives more bytes / less error (e.g. kept coefficients); False the opposite (e.g. error bounds).
Monotonicity is NOT assumed by the matcher; it is checked on every bracket before bisecting.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

SHAPE = (128, 128)
HDR = struct.Struct("<4sHHd")           # tag, rows, cols, knob value  (16 bytes)


@dataclass(frozen=True)
class Knob:
    name: str
    lo: float
    hi: float
    log: bool
    increasing_rate: bool
    integer: bool = False


class Compressor:
    name = "base"
    library = ""
    knob: Knob | None = None
    lossless = False

    def compress(self, x: np.ndarray, k: float | None = None) -> bytes:
        raise NotImplementedError

    def decompress(self, b: bytes) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> dict:
        return dict(name=self.name, library=self.library, lossless=self.lossless,
                    knob=None if self.knob is None else self.knob.__dict__)


def _hdr(tag, k):
    return HDR.pack(tag, SHAPE[0], SHAPE[1], float(k if k is not None else 0.0))


def _unhdr(b, tag):
    t, r, c, k = HDR.unpack_from(b)
    if t != tag or (r, c) != SHAPE:
        raise ValueError(f"not a {tag!r} stream")
    return k, b[HDR.size:]


class ZFPAccuracy(Compressor):
    name, library = "zfp_accuracy", "zfpy (LLNL zfp), fixed-accuracy mode"
    knob = Knob("tolerance (absolute)", 1e-7, 10.0, True, False)

    def compress(self, x, k=None):
        import zfpy
        return zfpy.compress_numpy(np.ascontiguousarray(x, np.float32), tolerance=float(k))

    def decompress(self, b):
        import zfpy
        return zfpy.decompress_numpy(b).astype(np.float32)


class ZFPRate(Compressor):
    name, library = "zfp_rate", "zfpy (LLNL zfp), fixed-rate mode"
    knob = Knob("rate (bits/value)", 1.0, 32.0, True, True)       # < 1: zfpy streams grow again (non-monotone)

    def compress(self, x, k=None):
        import zfpy
        return zfpy.compress_numpy(np.ascontiguousarray(x, np.float32), rate=float(k))

    def decompress(self, b):
        import zfpy
        return zfpy.decompress_numpy(b).astype(np.float32)


class SZ3Abs(Compressor):
    name, library = "sz3_abs", "pysz (official SZ3 bindings), absolute error bound"
    knob = Knob("absolute error bound", 1e-7, 10.0, True, False)

    def compress(self, x, k=None):
        from pysz import sz, szConfig, szErrorBoundMode
        cfg = szConfig()
        cfg.errorBoundMode = szErrorBoundMode.ABS
        cfg.absErrorBound = float(k)
        data, _ = sz.compress(np.ascontiguousarray(x, np.float32), cfg)
        return _hdr(b"SZ3a", k) + np.asarray(data, np.uint8).tobytes()

    def decompress(self, b):
        from pysz import sz
        _, payload = _unhdr(b, b"SZ3a")
        out, _ = sz.decompress(np.frombuffer(payload, np.uint8), np.float32, SHAPE)
        return np.asarray(out, np.float32).reshape(SHAPE)


class Zstd(Compressor):
    name, library, lossless = "zstd", "zstandard (Zstandard), lossless reference on raw float32", True
    knob = None

    def __init__(self, level=19):
        self.level = int(level)

    def compress(self, x, k=None):
        import zstandard
        return _hdr(b"ZSTD", self.level) + zstandard.ZstdCompressor(level=self.level).compress(
            np.ascontiguousarray(x, np.float32).tobytes())

    def decompress(self, b):
        import zstandard
        _, payload = _unhdr(b, b"ZSTD")
        return np.frombuffer(zstandard.ZstdDecompressor().decompress(payload), np.float32).reshape(SHAPE).copy()


class DCTTruncate(Compressor):
    """Truncated cosine-Fourier series: keep the K x K lowest DCT-II coefficients (orthonormal), float32 + zstd.
    (DCT rather than FFT so non-periodic fields are not penalised by wrap-around discontinuities.)"""
    name, library = "dct_truncate", "scipy.fft.dctn + zstandard (written here)"
    knob = Knob("kept coefficients per axis K", 1, 128, False, True, integer=True)

    def compress(self, x, k=None):
        import zstandard
        from scipy.fft import dctn
        K = int(round(k))
        c = dctn(np.asarray(x, np.float64), norm="ortho")[:K, :K].astype(np.float32)
        return _hdr(b"DCTt", K) + zstandard.ZstdCompressor(level=19).compress(c.tobytes())

    def decompress(self, b):
        import zstandard
        from scipy.fft import idctn
        K, payload = _unhdr(b, b"DCTt")
        K = int(K)
        c = np.zeros(SHAPE)
        c[:K, :K] = np.frombuffer(zstandard.ZstdDecompressor().decompress(payload), np.float32).reshape(K, K)
        return idctn(c, norm="ortho").astype(np.float32)


class WaveletQuant(Compressor):
    """Biorthogonal 4.4 wavelet (3 levels, periodization) with uniform scalar quantisation of all coefficients
    (step = knob), integers entropy-coded with zstd: a minimal transform codec, written here."""
    name, library = "wavelet_bior4.4", "PyWavelets + zstandard (written here)"
    knob = Knob("quantisation step", 1e-7, 10.0, True, False)
    WAVELET, LEVEL = "bior4.4", 3                 # pywt.dwt_max_level(128, bior4.4) = 3

    def compress(self, x, k=None):
        import pywt
        import zstandard
        coeffs = pywt.wavedec2(np.asarray(x, np.float64), self.WAVELET, mode="periodization", level=self.LEVEL)
        arr, _ = pywt.coeffs_to_array(coeffs)
        q = np.round(arr / float(k))
        if np.abs(q).max() >= 2 ** 31:
            raise ValueError("quantisation step too small for int32")
        return _hdr(b"WAVq", k) + zstandard.ZstdCompressor(level=19).compress(q.astype(np.int32).tobytes())

    def decompress(self, b):
        import pywt
        import zstandard
        step, payload = _unhdr(b, b"WAVq")
        q = np.frombuffer(zstandard.ZstdDecompressor().decompress(payload), np.int32).reshape(SHAPE)
        template = pywt.wavedec2(np.zeros(SHAPE), self.WAVELET, mode="periodization", level=self.LEVEL)
        _, slices = pywt.coeffs_to_array(template)
        coeffs = pywt.array_to_coeffs(q.astype(np.float64) * step, slices, output_format="wavedec2")
        return pywt.waverec2(coeffs, self.WAVELET, mode="periodization").astype(np.float32)


UNSUPPORTED = {
    "mgard": "MGARD: no binary wheels for Windows/Python 3.11 (pip finds no distribution); building from source "
             "is outside the project's dependency policy. Reported as unsupported, not dropped.",
}


def baselines() -> list[Compressor]:
    return [ZFPAccuracy(), ZFPRate(), SZ3Abs(), DCTTruncate(), WaveletQuant(), Zstd()]
