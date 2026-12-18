"""Read slices of large remote HDF5 files with HTTP range requests (no full download).

RangeFile is a seekable, read-only file object over an https URL (standard library only). It resolves redirects once
(e.g. DaRUS -> S3 pre-signed URL, Hugging Face -> CDN), re-resolves on 401/403 (expired signatures), and keeps an LRU
cache of fixed-size blocks in memory. h5py.File(RangeFile(url), "r") then reads only the metadata and chunks it needs.
Bytes fetched are counted (`bytes_fetched`) so the download volume can be reported.
"""
from __future__ import annotations

import io
import time
import urllib.error
import urllib.request
from collections import OrderedDict

USER_AGENT = "ariadne-cpu-dataset-reader"


class RangeFile(io.RawIOBase):
    def __init__(self, url: str, block_size: int = 1 << 20, max_blocks: int = 64, retries: int = 4):
        super().__init__()
        self.url, self.block, self.max_blocks, self.retries = url, int(block_size), int(max_blocks), int(retries)
        self._resolved = None
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self.pos = 0
        self.bytes_fetched = 0
        self.requests = 0
        self.size = self._probe_size()

    # ── HTTP ────────────────────────────────────────────────────────────────
    def _resolve(self) -> str:
        req = urllib.request.Request(self.url, method="GET", headers={"Range": "bytes=0-0", "User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:              # follows redirects
            self._resolved = r.geturl()
            cr = r.headers.get("Content-Range", "")
            if r.status != 206 or "/" not in cr:
                raise OSError(f"{self.url}: server does not support range requests (status {r.status})")
            return cr.rsplit("/", 1)[1]

    def _probe_size(self) -> int:
        return int(self._resolve())

    def _get(self, start: int, end: int) -> bytes:
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self._resolved, headers={"Range": f"bytes={start}-{end}",
                                                                      "User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) != end - start + 1:
                    raise OSError(f"short read {len(data)} of {end - start + 1}")
                self.bytes_fetched += len(data)
                self.requests += 1
                return data
            except urllib.error.HTTPError as ex:
                if ex.code in (401, 403):
                    self._resolve()                                     # expired pre-signed URL
                elif attempt == self.retries - 1:
                    raise
            except (urllib.error.URLError, OSError, TimeoutError):
                if attempt == self.retries - 1:
                    raise
            time.sleep(2 ** attempt)
        raise OSError(f"range request failed: {self.url}")

    def _block(self, i: int) -> bytes:
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        s = i * self.block
        data = self._get(s, min(s + self.block, self.size) - 1)
        self._cache[i] = data
        if len(self._cache) > self.max_blocks:
            self._cache.popitem(last=False)
        return data

    # ── file protocol ───────────────────────────────────────────────────────
    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: off, io.SEEK_CUR: self.pos + off, io.SEEK_END: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), max(0, self.size - self.pos))
        out, done = memoryview(b), 0
        while done < n:
            i, o = divmod(self.pos, self.block)
            blk = self._block(i)
            k = min(n - done, len(blk) - o)
            out[done:done + k] = blk[o:o + k]
            done += k
            self.pos += k
        return done
