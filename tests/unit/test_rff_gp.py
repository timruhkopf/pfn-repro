import math

import pytest
import torch

from pfn_repro.priors.rff_gp import RFFGPPrior, sample_optimum_pairs


def test_rff_covariance_is_the_se_kernel() -> None:
    """Across functions, Cov(f(x), f(x')) = γ² exp(-½ ‖x - x'‖² / l²) (fixed l, γ²)."""
    prior = RFFGPPrior(
        4000,
        2,
        seed=0,
        variable_dim_min=None,
        lengthscale_range=(0.3, 0.3),
        outputscale_range=(1.5, 1.5),
        y_scale="raw",
    )
    x = torch.tensor([[0.2, 0.3], [0.4, 0.5], [0.9, 0.1]]).expand(4000, -1, -1)
    f = prior.raw(x)
    emp = (f.T @ f) / f.shape[0]
    r2 = torch.cdist(x[0], x[0]).square()
    torch.testing.assert_close(emp, 1.5 * torch.exp(-0.5 * r2 / 0.09), atol=0.1, rtol=0)


def test_cdf_scale_is_uniform_marginally() -> None:
    prior = RFFGPPrior(2000, 3, seed=1, variable_dim_min=None)
    _, y, _, _ = prior.sample_episode(1, 0)
    q = torch.quantile(y.flatten(), torch.tensor([0.1, 0.5, 0.9]))
    torch.testing.assert_close(q, torch.tensor([0.1, 0.5, 0.9]), atol=0.03, rtol=0)


def test_inactive_dims_are_ignored() -> None:
    prior = RFFGPPrior(8, 4, seed=0, variable_dim_min=1)
    while int(prior.active_dim[0]) == 4:
        prior.reset()
    k = int(prior.active_dim[0])
    x = torch.rand(8, 5, 4)
    x2 = x.clone()
    x2[..., k:] = torch.rand(8, 5, 4 - k)
    torch.testing.assert_close(prior.raw(x), prior.raw(x2))
    x_star, _ = prior.optimum(n_candidates=256, n_restarts=2)
    assert bool((x_star[:, k:] == 0).all())


@pytest.mark.parametrize("d", [1, 3])
def test_optimum_beats_dense_random_search(d: int) -> None:
    prior = RFFGPPrior(6, d, seed=3, variable_dim_min=None, lengthscale_range=(0.1, 1.0), y_scale="raw")
    x_star, f_star = prior.optimum(n_candidates=2048, n_restarts=8)
    assert bool(((x_star >= 0) & (x_star <= 1)).all())
    torch.testing.assert_close(prior.raw(x_star[:, None])[:, 0], f_star, atol=1e-4, rtol=0)
    dense = prior.raw(torch.rand(6, 20_000, d, generator=torch.Generator().manual_seed(9)))
    assert bool((f_star <= dense.min(1).values + 1e-5).all())


def test_optimum_gradient_matches_autograd() -> None:
    prior = RFFGPPrior(1, 3, seed=4, variable_dim_min=None, y_scale="raw")
    x = torch.rand(1, 1, 3, dtype=torch.float32, requires_grad=True)
    prior.raw(x).sum().backward()
    W, b, c = prior.W[0].double(), prior.b[0].double(), prior.coef[0].double()
    xd = x.detach()[0, 0].double()
    g = -(W.T @ (c * torch.sin(W @ xd + b)))
    torch.testing.assert_close(x.grad[0, 0].double(), g, atol=1e-4, rtol=1e-4)


def test_pairs_have_a_uniform_xstar_marginal() -> None:
    """bins=3 in 1D: the interior third gets its quota although most x* lie on the boundary."""
    out = sample_optimum_pairs(
        n_pairs=9, x_dim=1, n_points=50, seed=5, batch_size=32, bins=3, n_candidates=512, n_restarts=2
    )
    assert out["x_star"].shape == (9, 1) and out["x"].shape == (9, 50, 1) and out["y"].shape == (9, 50)
    cells = (out["x_star"][:, 0] * 3).long().clamp(max=2)
    assert torch.bincount(cells, minlength=3).tolist() == [3, 3, 3]
    assert bool((out["y_star"] <= out["y"].min(1).values + 1e-6).all())  # x* beats its own pool
    assert int(out["n_functions"]) >= 9
    assert math.isfinite(float(out["y"].sum()))


def test_pairs_are_reproducible() -> None:
    kw = dict(n_pairs=4, x_dim=2, n_points=10, seed=6, batch_size=4, bins=None, n_candidates=256, n_restarts=2)
    a, b = sample_optimum_pairs(**kw), sample_optimum_pairs(**kw)
    for k in a:
        torch.testing.assert_close(a[k], b[k])
