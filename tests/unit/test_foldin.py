"""Fold-in models (#9, experimental/foldin.py): the E0 twin is exact, the fixed-point encoder trains."""

import pytest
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


def test_fold_modes() -> None:
    torch.manual_seed(0)
    kw = dict(max_x_dim=3, d_model=16, n_heads=2, d_ff=32, n_bins=16, n_dec_layers=1)
    x, y, xt, nf = _data(n=7)
    for mode in ("append", "belief", "twoway"):
        m = FixedPointPFN(**kw, fold_mode=mode).eval()
        e = m.inject(x, y, nf)
        h_old, _ = m.solve(e[:, :5], m.init_state(e[:, :5]), 200)
        if mode == "belief":
            with pytest.raises(ValueError):
                m.fold_in(h_old, e, 5, 1)
            # zero-initialised map: identical to append before training
            h0 = m.fold_init(h_old, e[:, 5:], x[:, 5:], nf)
            torch.testing.assert_close(h0, torch.cat([h_old, torch.zeros_like(e[:, 5:])], 1))
            with torch.no_grad():
                m.belief_proj.weight.normal_(0, 0.3)
            h0 = m.fold_init(h_old, e[:, 5:], x[:, 5:], nf)
            assert h0[:, 5:].abs().sum() > 0
        h, _ = m.fold_in(h_old, e, 5, 200, x_new=x[:, 5:], n_features=nf)
        assert h.shape == e.shape and torch.isfinite(h).all()
        if mode == "append":  # the pilot's fold-in, exactly
            ref, _ = m.solve(e, torch.cat([h_old, torch.zeros_like(e[:, 5:])], 1), 200)
            torch.testing.assert_close(h, ref)
        if mode in ("append", "belief"):  # same map, unique fixed point: the cold solve of all 7
            cold, _ = m.solve(e, m.init_state(e), 400)
            torch.testing.assert_close(h, cold, atol=1e-4, rtol=1e-4)
        if mode == "twoway":  # invariant to the order of the old context
            p = torch.randperm(5)
            h2, _ = m.fold_in(h_old[:, p], torch.cat([e[:, :5][:, p], e[:, 5:]], 1), 5, 200)
            torch.testing.assert_close(
                m.decode(m.memory(h), xt, nf), m.decode(m.memory(h2), xt, nf), atol=1e-4, rtol=1e-4
            )
        prior = build_prior("rff_gp", batch_size=4, x_dim=2, seed=0, n_rff=64)
        mt = FixedPointPFN(max_x_dim=2, d_model=16, n_heads=2, d_ff=32, n_bins=16, n_dec_layers=1, fold_mode=mode)
        logs = []
        FoldinTrainer(
            prior=prior,
            model=mt,
            seed=0,
            n_steps=3,
            min_train=2,
            max_train=6,
            n_test=8,
            warmup_steps=1,
            log_every=1,
            on_log=lambda s, d, logs=logs: logs.append(d),
            k_cold=(2, 4),
            k_warm=(1, 2),
            bptt=2,
        ).run()
        assert all(torch.isfinite(torch.tensor(d["nll/train"])) for d in logs)


def test_cramer_split_is_unbiased() -> None:
    from pfn_repro.experimental.foldin import cramer_split

    torch.manual_seed(0)
    m = FixedPointPFN(max_x_dim=2, d_model=16, n_heads=2, d_ff=32, n_bins=16, n_dec_layers=1)
    bd = m.bar_dist
    lp = torch.randn(1, 1, 16)
    center = torch.randn(1, 1, 1, 16)
    w = bd.bucket_widths
    # updates: logits = center + noise; exact ||F_p - E F||^2 by a large Monte Carlo
    big = torch.softmax(center + 0.7 * torch.randn(1, 200_000, 1, 16), -1).cumsum(-1).mean(1)
    fp = torch.softmax(lp, -1).cumsum(-1)
    exact = ((fp - big) ** 2 * w).sum(-1).mean()
    est = torch.stack(
        [
            cramer_split(bd, lp, center + 0.7 * torch.randn(1, 2, 1, 16), center + 0.7 * torch.randn(1, 2, 1, 16))
            for _ in range(4000)
        ]
    ).mean()
    assert abs(float(est - exact)) < 0.05 * float(exact) + 1e-6


def test_update_logits_and_martingale_trainers() -> None:
    from pfn_repro.experimental.foldin import MartingaleTrainer, update_logits

    torch.manual_seed(0)
    x, y, xt, nf = _data(n=6)
    batch = dict(x_train=x, y_train=y, x_test=xt, n_features=nf)
    xq, yn = xt[:, :1], torch.rand(x.shape[0], 3)
    pfn = PFN(**KW).eval()
    up = update_logits(pfn, batch, xq, yn)
    assert up.shape == (x.shape[0], 3, xt.shape[1], KW["n_bins"])
    torch.testing.assert_close(
        up[:, 1], pfn(torch.cat([x, xq], 1), torch.cat([y, yn[:, 1:2]], 1), xt, n_features=nf), atol=1e-5, rtol=1e-5
    )
    fp = FixedPointPFN(max_x_dim=3, d_model=16, n_heads=2, d_ff=32, n_bins=16, n_dec_layers=1).eval()
    e = fp.inject(x, y, nf)
    h_old, _ = fp.solve(e, fp.init_state(e), 50)
    up = update_logits(fp, batch, xq, yn, h_old=h_old, K=5)
    e2 = fp.inject(torch.cat([x, xq], 1), torch.cat([y, yn[:, 2:3]], 1), nf)
    h, _ = fp.fold_in(h_old, e2, 6, 5)
    torch.testing.assert_close(up[:, 2], fp.decode(fp.memory(h), xt, nf), atol=1e-5, rtol=1e-5)

    prior = build_prior("rff_gp", batch_size=4, x_dim=2, seed=0, n_rff=64)
    for trainer, model in (
        (MartingaleTrainer, PFN(max_x_dim=2, d_model=16, n_heads=2, n_layers=2, d_ff=32, n_bins=16)),
        (FoldinTrainer, FixedPointPFN(max_x_dim=2, d_model=16, n_heads=2, d_ff=32, n_bins=16, n_dec_layers=1)),
    ):
        logs = []
        extra = dict(fold_in=False, k_cold=(2, 4), bptt=2, mart_k=2) if trainer is FoldinTrainer else {}
        trainer(
            prior=prior,
            model=model,
            seed=0,
            n_steps=3,
            min_train=2,
            max_train=6,
            n_test=8,
            warmup_steps=1,
            log_every=1,
            on_log=lambda s, d, logs=logs: logs.append(d),
            lam_mart=10.0,
            mart_batch=2,
            mart_half=2,
            **extra,
        ).run()
        assert all("mart/cramer" in d and torch.isfinite(torch.tensor(d["nll/train"])) for d in logs)
