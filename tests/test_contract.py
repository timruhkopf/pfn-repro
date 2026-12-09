"""LoopedPFN (experimental/contract.py): fixed-point properties the design relies on."""

import torch

from pfn_repro.experimental.contract import LoopedPFN


def _model(marker: str, seed: int = 0) -> LoopedPFN:
    torch.manual_seed(seed)
    return LoopedPFN(4, d_model=32, n_heads=4, d_ff=64, n_bins=50, marker=marker).double()


def _data():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(3, 12, 4, generator=g, dtype=torch.float64)
    return x, torch.rand(3, 12, generator=g, dtype=torch.float64), torch.rand(3, 5, 4, generator=g, dtype=torch.float64)


def test_warm_fold_in_reaches_the_cold_fixed_point():
    m = _model("resbias")
    with torch.no_grad():
        m.beta.fill_(2.0)
        x, y, xt = _data()
        e = m.inject(x, y)
        cold, _ = m.solve(e, m.init_state(e), 1000)
        old, _ = m.solve(e[:, :9], m.init_state(e[:, :9]), 1000)
        warm, _ = m.solve(e, m.append(old, 3), 1000)
        eq = m.inject_query(xt)
        assert torch.allclose(m.query_solve(cold, eq, 100)[0], m.query_solve(warm, eq, 100)[0], atol=1e-8)


def test_residual_bias_keeps_the_fixed_point_of_the_unmarked_map():
    a, b = _model("resbias"), _model("none")
    b.load_state_dict({k: v for k, v in a.state_dict().items() if k != "beta"})
    with torch.no_grad():
        a.beta.fill_(2.0)
        x, y, _ = _data()
        e = a.inject(x, y)
        sa, _ = a.solve(e, a.init_state(e), 1000)
        sb, _ = b.solve(e, b.init_state(e), 1000)
    assert torch.allclose(sa.h, sb.h, atol=1e-8)


def test_queries_are_read_only_and_context_permutation_invariant():
    m = _model("none")
    with torch.no_grad():
        x, y, xt = _data()
        e = m.inject(x, y)
        s, _ = m.solve(e, m.init_state(e), 1000)
        p = torch.randperm(12)
        sp, _ = m.solve(e[:, p], m.init_state(e), 1000)
        eq = m.inject_query(xt)
        one = m.query_solve(s, eq[:, :1], 100)[0]
        assert torch.allclose(m.query_solve(s, eq, 100)[0][:, :1], one, atol=1e-10)  # queries do not see each other
        assert torch.allclose(m.query_solve(sp, eq, 100)[0], m.query_solve(s, eq, 100)[0], atol=1e-6)
