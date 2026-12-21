import torch

from ariadne_cpu.integrable import c2


def test_ratio_conserved_vs_unstructured():
    torch.manual_seed(0)
    traj = torch.arange(20).repeat_interleave(8)
    conserved = torch.randn(20, 3)[traj]                       # constant within each trajectory
    r0, _ = c2.conservation_loss(conserved, traj)
    r1, _ = c2.conservation_loss(torch.randn(160, 3), traj)
    assert r0 < 1e-6 and 0.7 < r1 < 1.0


def test_decorrelation_penalises_copies():
    torch.manual_seed(0)
    traj = torch.arange(40).repeat_interleave(4)
    x = torch.randn(160, 1)
    _, copies = c2.conservation_loss(torch.cat([x, x, 2 * x], 1), traj)
    _, indep = c2.conservation_loss(torch.randn(160, 3), traj)
    assert copies > 0.99 and indep < 0.05


def test_two_pass_gradient_is_exact():
    """The training script's pass-1/pass-2 split gives the gradient of the batch loss."""
    torch.manual_seed(0)
    heads = c2.Heads(9, 4)
    zs = [torch.randn(16, 9) for _ in range(6)]
    traj = torch.tensor([0, 0, 1, 1, 2, 2])
    F = torch.stack([heads(z) for z in zs])
    ratio, dec = c2.conservation_loss(F, traj)
    direct = torch.autograd.grad(ratio + 0.5 * dec, list(heads.parameters()))
    with torch.no_grad():
        F0 = torch.stack([heads(z) for z in zs])
    Fl = F0.clone().requires_grad_(True)
    r, d = c2.conservation_loss(Fl, traj)
    (r + 0.5 * d).backward()
    heads.zero_grad()
    for w, z in enumerate(zs):
        (heads(z) * Fl.grad[w]).sum().backward()
    for g, p in zip(direct, heads.parameters(), strict=True):
        assert torch.allclose(g, p.grad, atol=1e-6)
