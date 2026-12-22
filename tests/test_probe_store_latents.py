import numpy as np

from ariadne_cpu.integrable import probe_store


class FakeCodec:
    """Deterministic stand-in: tokens from the window mean, states of the right shapes."""

    def _ids(self, w):
        return np.full(1024, int(abs(w.mean()) * 100) % 8192, np.int64), np.arange(1024, dtype=np.int64) % 1024

    def encode(self, w, normalisation=None, axes=None):
        m, a = self._ids(w)
        return type("E", (), dict(morph=m, amp=a))

    def encode_states(self, w, normalisation=None):
        m, a = self._ids(w)
        fc = np.tile(np.arange(130, dtype=np.float32), (1024, 1)) * float(w.mean())
        return dict(morph=m, amp=a, zpre=np.full((1024, 9), w.mean(), np.float32), fc=fc)


def test_latents_stored_with_identical_tokens(tmp_path, monkeypatch):
    u = np.concatenate([np.full((128, 128), v, np.float32) for v in (0.5, 1.5)], axis=1)
    field = dict(u=u, cf_valid=np.zeros(2, bool), cf=np.zeros((2, 128, 128), np.float32))
    monkeypatch.setattr(probe_store, "load_field", lambda *a, **k: field)
    tok_a, tok_b = tmp_path / "a", tmp_path / "b"
    probe_store.build_tokens(tmp_path, tok_a, FakeCodec(), None, "s", "single", 0, 0.0)
    probe_store.build_tokens(tmp_path, tok_b, FakeCodec(), None, "s", "single", 0, 0.0, latents="full")
    ta, tb = (probe_store.load_tokens(d, "s", "single", 0, 0.0) for d in (tok_a, tok_b))
    assert all((ta[k] == tb[k]).all() for k in ta)
    L = probe_store.load_latents(tok_b, "s", "single", 0, 0.0)
    assert L["zpre"].shape == (2, 1024, 9) and L["fc"].shape == (2, 1024, 130) and L["fc_mean"].shape == (2, 130)
    assert np.allclose(L["zpre"][:, 0, 0], [0.5, 1.5]) and np.allclose(L["fc_mean"][1, 2], 3.0)
    # 'mean' omits the full fc; an existing token file without latents is rebuilt when latents are requested
    probe_store.build_tokens(tmp_path, tok_a, FakeCodec(), None, "s", "single", 0, 0.0, latents="mean")
    assert set(probe_store.load_latents(tok_a, "s", "single", 0, 0.0)) == {"zpre", "fc_mean"}


def test_transpose_encodes_the_transposed_window(tmp_path, monkeypatch):
    u = np.zeros((128, 128), np.float32)
    u[0, :] = 1.0                                       # axis 0 = x: one hot spatial row
    seen = []

    class Spy(FakeCodec):
        def encode(self, w, normalisation=None, axes=None):
            seen.append(w.copy())
            return super().encode(w)

    field = dict(u=u, cf_valid=np.zeros(1, bool), cf=np.zeros((1, 128, 128), np.float32))
    monkeypatch.setattr(probe_store, "load_field", lambda *a, **k: field)
    probe_store.build_tokens(tmp_path, tmp_path / "t", Spy(), None, "s", "single", 0, 0.0, transpose=True)
    assert (seen[0] == u.T).all() and seen[0].flags["C_CONTIGUOUS"]
