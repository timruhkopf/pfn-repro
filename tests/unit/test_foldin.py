"""Fold-in models (#9, experimental/foldin.py): the E0 twin is exact, the fixed-point encoder trains."""

import torch

from pfn_repro.experimental.foldin import EncDecPFN, FixedPointPFN, FoldinTrainer, bar_kl
from pfn_repro.priors import build_prior
from pfn_repro.surrogates import PFN

KW = dict(max_x_dim=3, d_model=16, n_heads=2, n_layers=3, d_ff=32, n_bins=16)


def _data(n=7, B=4):
    g = torch.Generator().manual_seed(0)
    x, xt = torch.rand(B, n, 3, generator=g), torch.rand(B, 5, 3, generator=g)
    return x, torch.rand(B, n, generator=g), xt, torch.full((B,), 2)


def test_per_layer_twin_is_the_standard_pfn() -> None:
    torch.manual_seed(0)
    pfn = PFN(**KW)
    twin = EncDecPFN(**KW, tie_decoder=True, read="per_layer")
    twin.load_state_dict(pfn.state_dict())
    final = EncDecPFN(**KW, tie_decoder=True, read="final")
    final.load_state_dict(pfn.state_dict())  # same parameters: the equal-parameter twin
    x, y, xt, nf = _data()
    torch.testing.assert_close(twin(x, y, xt, nf), pfn(x, y, xt, n_features=nf))
    assert not torch.allclose(final(x, y, xt, nf), pfn(x, y, xt, n_features=nf))


def test_encdec_is_permutation_invariant_in_the_context() -> None:
    torch.manual_seed(0)
    m = EncDecPFN(**KW, tie_decoder=False)
    x, y, xt, nf = _data()
    p = torch.randperm(x.shape[1])
    torch.testing.assert_close(m(x, y, xt, nf), m(x[:, p], y[:, p], xt, nf), atol=1e-5, rtol=1e-5)


def test_fixedpoint_fold_in_and_trace() -> None:
    torch.manual_seed(0)
    m = FixedPointPFN(max_x_dim=3, d_model=16, n_heads=2, d_ff=32, n_bins=16, n_dec_layers=2).eval()
    x, y, xt, nf = _data()
    e = m.inject(x, y, nf)
    h, res = m.solve(e, m.init_state(e), 6, trace=True)
    assert res.shape == (6, 4) and torch.isfinite(res).all()
    h_old, _ = m.solve(e[:, :-1], m.init_state(e[:, :-1]), 6)
    h_w, _ = m.solve(e, torch.cat([h_old, torch.zeros_like(e[:, -1:])], 1), 3)
    logits = m.decode(m.memory(h_w), xt, nf)
    assert logits.shape == (4, 5, 16)
    assert (bar_kl(logits, logits).abs() < 1e-6).all()
    # permutation equivariance of a solve: the memory is a function of the set
    p = torch.randperm(7)
    h_p, _ = m.solve(e[:, p], m.init_state(e), 6)
    torch.testing.assert_close(h_p, h[:, p], atol=1e-5, rtol=1e-5)


def test_foldin_trainer_runs_and_logs() -> None:
    torch.manual_seed(0)
    prior = build_prior("rff_gp", batch_size=4, x_dim=2, seed=0, n_rff=64)
    m = FixedPointPFN(max_x_dim=2, d_model=16, n_heads=2, d_ff=32, n_bins=16, n_dec_layers=1, k_eval=4)
    logs = []
    FoldinTrainer(
        prior=prior,
        model=m,
        seed=0,
        n_steps=6,
        min_train=1,
        max_train=6,
        n_test=8,
        warmup_steps=2,
        log_every=1,
        on_log=lambda s, mt: logs.append(mt),
        k_cold=(1, 3),
        k_warm=(1, 2),
        bptt=2,
    ).run()
    assert all(torch.isfinite(torch.tensor(mt["nll/train"])) for mt in logs)
    assert any("foldin/kl" in mt for mt in logs)


def test_loop_layers_and_cold_only_training() -> None:
    torch.manual_seed(0)
    m1 = FixedPointPFN(max_x_dim=3, d_model=16, n_heads=2, d_ff=32, n_bins=16, n_dec_layers=1)
    m3 = FixedPointPFN(max_x_dim=3, d_model=16, n_heads=2, d_ff=32, n_bins=16, n_dec_layers=1, n_loop_layers=3)
    assert len(m3.phi_extra) == 2 and len(m1.phi_extra) == 0
    # a 1-layer checkpoint (pilot) still loads into the 1-layer model: same parameter names
    assert set(m1.state_dict()) <= set(m3.state_dict())
    x, y, xt, nf = _data()
    p = torch.randperm(x.shape[1])
    m3.eval()
    torch.testing.assert_close(m3(x, y, xt, nf, K=6), m3(x[:, p], y[:, p], xt, nf, K=6), atol=1e-5, rtol=1e-5)

    prior = build_prior("rff_gp", batch_size=4, x_dim=2, seed=0, n_rff=64)
    m = FixedPointPFN(max_x_dim=2, d_model=16, n_heads=2, d_ff=32, n_bins=16, n_dec_layers=1, n_loop_layers=2)
    logs = []
    FoldinTrainer(
        prior=prior,
        model=m,
        seed=0,
        n_steps=4,
        min_train=1,
        max_train=6,
        n_test=8,
        warmup_steps=2,
        log_every=1,
        on_log=lambda s, mt: logs.append(mt),
        k_cold=(3, 6),
        bptt=2,
        fold_in=False,
    ).run()
    assert all(torch.isfinite(torch.tensor(mt["nll/train"])) for mt in logs)
    assert all("foldin/kl" not in mt and "foldin/nll_warm" not in mt and "foldin/res_cold" in mt for mt in logs)
    # cold-only: the logged train loss is the cold NLL
    assert all(abs(mt["nll/train"] - mt["foldin/nll_cold"]) < 1e-4 for mt in logs)
