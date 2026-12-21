"""The token cache directory must not depend on last-bit differences of the recomputed normalisation."""
from ariadne_cpu.integrable import probe_store
from ariadne_cpu.normalise import Affine


def test_token_dir_stable_under_ulp_noise():
    a = Affine(-0.31717001722770644, 0.8770338028589512)
    b = Affine(-0.31717001722770627, 0.8770338028589513)        # values seen on two CI runners
    assert probe_store.token_dir("r", "sha", a, "kg") == probe_store.token_dir("r", "sha", b, "kg")
    c = Affine(-0.3171700172, 0.877)
    assert probe_store.token_dir("r", "sha", a, "kg") != probe_store.token_dir("r", "sha", c, "kg")
