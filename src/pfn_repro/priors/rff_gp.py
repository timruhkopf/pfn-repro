"""`RFFGPPrior`: GP functions via random Fourier features, the pretraining prior of FIBO.

Source: Sutter Pessurno de Carvalho et al. (2025), *Simplifying Bayesian Optimization Via In-Context Direct
Optimum Sampling*, arXiv:2505.23913, Sec. 5 ("Pretraining Prior") and App. A/C, following Hernández-Lobato et
al. (2014, PES) and Rahimi & Recht (2007). Per function:

    f(x) = sqrt(2 γ² / m) Σ_j β_j cos(w_j·x + b_j),  w_j ~ N(0, diag(l⁻²)), b_j ~ U(0, 2π), β ~ N(0, I_m),

an m-feature approximation of a GP with the SE-ARD kernel γ² exp(-½ Σ_i (x_i - x'_i)² / l_i²). Hyperpriors
from App. C: l_i ~ U(0.01, 5), γ² ~ U(1, 2), on the unit cube. (App. C writes the kernel's exponent without the
square on (x_i - x'_i); the stated feature distribution N(0, diag(l⁻²)) is the standard SE kernel, used here.)

Choices the paper leaves open, made here (all configurable):
- m (`n_rff`): not stated; default 1024.
- Rejection sampling to a uniform marginal of x* (`sample_optimum_pairs`): no procedure given; here a grid of
  `bins` cells per dimension with equal quotas (a cell stops accepting once full). It is expensive and it changes
  the prior. Measured (seed 0, 512 functions, 2048 candidates x 8 restarts): about 80% of x* coordinates lie
  on the boundary for d = 1..4 (most lengthscales are long on the unit cube, so f is near-monotone in that
  dimension), and only 0.4% (d=3) / 0.2% (d=4) of x* have all coordinates in [0.2, 0.8] (uniform: 21.6% /
  13.0%). An exact uniform marginal therefore accepts roughly 0.2**d of the functions, and the accepted ones
  favour short lengthscales: Theorem 1's Thompson sampling then holds for that tilted prior, not the stated GP.
  By symmetry (f(x) and f(1 - x) have the same law) bins = 2 is uniform already; uniformity needs bins >= 3.
- x* restarts: "L-BFGS-B with multiple restarts"; here the `n_restarts` best of `n_candidates` uniform points,
  each refined with analytic gradients. With l near 0.01 the function has ~16 oscillations per unit length
  per dimension, so x* is the best found, not certified (more candidates in higher d).

Conventions of this repo, which differ from the paper:
- minimization: x* = argmin f. The prior is symmetric under f -> -f, so argmin f has the law of FIBO's argmax;
- y on the prior's marginal-CDF scale [0, 1] (`y_scale="cdf"`, the analogue of the BNN prior's ECDF): the exact
  GP marginal f(x) ~ N(0, γ²) mixed over γ² ~ U(lo, hi), integrated by Gauss-Legendre. Monotone, so x* and
  every ranking are unchanged. `y_scale="raw"` returns FIBO's values;
- the episode interface of `priors/__init__.py` (variable active dims, real features packed first, inactive
  coordinates zero and ignored by f).
"""

import math
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize


class RFFGPPrior:
    def __init__(
        self,
        batch_size: int,
        x_dim: int,
        device: str = "cpu",
        seed: int | None = None,
        variable_dim_min: int | None = 1,
        n_rff: int = 1024,
        lengthscale_range: tuple[float, float] = (0.01, 5.0),
        outputscale_range: tuple[float, float] = (1.0, 2.0),
        y_scale: str = "cdf",
    ) -> None:
        if y_scale not in ("cdf", "raw"):
            raise ValueError(f"y_scale must be 'cdf' or 'raw', got {y_scale!r}")
        self.B = batch_size
        self.d = x_dim
        self.device = device
        self.variable_dim_min = variable_dim_min
        self.n_rff = n_rff
        self.lengthscale_range = tuple(lengthscale_range)
        self.outputscale_range = tuple(outputscale_range)
        self.y_scale = y_scale

        # Marginal CDF of f(x) = mixture over γ² ~ U(lo, hi) of N(0, γ²): Gauss-Legendre nodes in γ².
        nodes, weights = np.polynomial.legendre.leggauss(32)
        lo, hi = self.outputscale_range
        self._cdf_var = torch.tensor(lo + (hi - lo) * (nodes + 1) / 2, dtype=torch.float32, device=device)
        self._cdf_w = torch.tensor(weights / 2, dtype=torch.float32, device=device)

        self.generator = torch.Generator(device=device)
        if seed is not None:
            self.generator.manual_seed(seed)
        self.reset()

    def reset(self) -> None:
        """Draw B new functions (and, with variable_dim_min, one active dimension shared by the batch)."""
        B, d, m, dev, gen = self.B, self.d, self.n_rff, self.device, self.generator
        if self.variable_dim_min is not None:
            k = torch.randint(self.variable_dim_min, d + 1, (1,), device=dev, generator=gen)
            self.active_dim = k.expand(B).clone()
        else:
            self.active_dim = torch.full((B,), d, device=dev, dtype=torch.long)
        self.active_dim_mask = (torch.arange(d, device=dev)[None] < self.active_dim[:, None]).float()

        l_lo, l_hi = self.lengthscale_range
        s_lo, s_hi = self.outputscale_range
        self.lengthscale = torch.empty(B, d, device=dev).uniform_(l_lo, l_hi, generator=gen)
        self.outputscale = torch.empty(B, device=dev).uniform_(s_lo, s_hi, generator=gen)  # γ²
        W = torch.randn(B, m, d, device=dev, generator=gen) / self.lengthscale[:, None, :]
        self.W = W * self.active_dim_mask[:, None, :]  # inactive dims do not enter f
        self.b = torch.rand(B, m, device=dev, generator=gen) * (2 * math.pi)
        self.beta = torch.randn(B, m, device=dev, generator=gen)
        self.coef = (2 * self.outputscale / m).sqrt()[:, None] * self.beta  # [B, m]

    def raw(self, x: torch.Tensor) -> torch.Tensor:
        """f on its own scale. x: [B, N, d] -> [B, N]."""
        z = torch.einsum("bnd,bmd->bnm", x, self.W) + self.b[:, None, :]
        return torch.einsum("bnm,bm->bn", torch.cos(z), self.coef)

    def to_unit(self, f: torch.Tensor) -> torch.Tensor:
        """The prior's marginal CDF of f (monotone): raw values -> [0, 1]."""
        z = f[..., None] / self._cdf_var.sqrt()
        return (0.5 * (1 + torch.erf(z / math.sqrt(2))) * self._cdf_w).sum(-1).clamp(0, 1)

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, N, d] -> y: [B, N] on `y_scale`. Noise-free."""
        f = self.raw(x)
        return self.to_unit(f) if self.y_scale == "cdf" else f

    def sample_episode(
        self, n_train: int, n_test: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Uniform train/test points (x_train, y_train, x_test, y_test); inactive coordinates zero."""
        gen = generator if generator is not None else self.generator
        x = torch.rand(self.B, n_train + n_test, self.d, device=self.device, generator=gen)
        x = x * self.active_dim_mask[:, None, :]
        y = self.evaluate(x)
        return x[:, :n_train], y[:, :n_train], x[:, n_train:], y[:, n_train:]

    def optimum(self, n_candidates: int = 4096, n_restarts: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
        """argmin f per function: the n_restarts best of n_candidates uniform points, each refined by
        L-BFGS-B on the active dims (float64, analytic gradient). Returns x* [B, d] (inactive coordinates
        zero) and f* [B] on the raw scale; apply `to_unit` for the cdf scale. Uses the prior's generator."""
        B, d = self.B, self.d
        xc = torch.rand(B, n_candidates, d, device=self.device, generator=self.generator)
        xc = xc * self.active_dim_mask[:, None, :]
        fc = self.raw(xc)
        top = fc.topk(min(n_restarts, n_candidates), dim=1, largest=False).indices  # [B, r]
        starts = torch.gather(xc, 1, top[..., None].expand(-1, -1, d)).double().cpu().numpy()
        W = self.W.double().cpu().numpy()
        b = self.b.double().cpu().numpy()
        coef = self.coef.double().cpu().numpy()
        x_star = np.zeros((B, d))
        f_star = np.empty(B)
        for i in range(B):
            k = int(self.active_dim[i])
            Wi, bi, ci = W[i, :, :k], b[i], coef[i]

            def fun(x: np.ndarray, Wi=Wi, bi=bi, ci=ci) -> tuple[float, np.ndarray]:
                z = Wi @ x + bi
                return float(ci @ np.cos(z)), -(Wi.T @ (ci * np.sin(z)))

            best_x, best_f = None, np.inf
            for s in starts[i]:
                res = minimize(fun, s[:k], jac=True, method="L-BFGS-B", bounds=[(0.0, 1.0)] * k)
                x = np.clip(res.x, 0.0, 1.0)
                fx = fun(x)[0]
                if fx < best_f:
                    best_x, best_f = x, fx
            x_star[i, :k] = best_x
            f_star[i] = best_f
        return (
            torch.tensor(x_star, dtype=torch.float32, device=self.device),
            torch.tensor(f_star, dtype=torch.float32, device=self.device),
        )


def sample_optimum_pairs(
    n_pairs: int,
    x_dim: int,
    n_points: int,
    seed: int,
    batch_size: int = 256,
    bins: int | None = None,
    max_functions: int | None = None,
    n_candidates: int = 4096,
    n_restarts: int = 8,
    device: str = "cpu",
    **prior_params: Any,
) -> dict[str, torch.Tensor]:
    """FIBO's pretraining data (Alg. 1 + App. C): n_pairs functions at fixed dimension x_dim, each with its
    x* and a pool of n_points uniform observations D (subsample D per training step; x* does not depend on D).

    bins: rejection to a uniform marginal of x*: the cube is split into bins**x_dim cells, each accepting at
    most ceil(n_pairs / bins**x_dim) functions; None keeps every function (the raw x* marginal, which favours
    the boundary). Expect to draw roughly n_pairs / 0.2**x_dim functions with bins >= 3 (module docstring).
    Gives up after max_functions draws (default 50 * n_pairs).

    Returns x_star [P, d], y_star [P], x [P, n_points, d], y [P, n_points], lengthscale [P, d],
    outputscale [P], n_functions (drawn, including rejected); y and y_star on the prior's y_scale.
    """
    prior = RFFGPPrior(batch_size, x_dim, device=device, seed=seed, variable_dim_min=None, **prior_params)
    max_functions = max_functions if max_functions is not None else 50 * n_pairs
    n_cells = bins**x_dim if bins is not None else 1
    quota = math.ceil(n_pairs / n_cells)
    counts = torch.zeros(n_cells, dtype=torch.long)
    keep: dict[str, list[torch.Tensor]] = {k: [] for k in ("x_star", "y_star", "x", "y", "lengthscale", "outputscale")}
    n_kept, n_drawn = 0, 0
    while n_kept < n_pairs:
        if n_drawn >= max_functions:
            raise RuntimeError(
                f"{n_kept}/{n_pairs} pairs after {n_drawn} functions; least-filled cell {int(counts.min())}/{quota}"
            )
        prior.reset()
        x_star, f_star = prior.optimum(n_candidates=n_candidates, n_restarts=n_restarts)
        x = torch.rand(prior.B, n_points, x_dim, device=device, generator=prior.generator)
        y = prior.evaluate(x)
        y_star = prior.to_unit(f_star) if prior.y_scale == "cdf" else f_star
        n_drawn += prior.B
        accept = torch.zeros(prior.B, dtype=torch.bool)
        if bins is None:
            accept[: n_pairs - n_kept] = True
        else:
            idx = (x_star.cpu() * bins).long().clamp(max=bins - 1)
            cell = (idx * bins ** torch.arange(x_dim)).sum(-1)
            for i in range(prior.B):
                if n_kept + int(accept.sum()) < n_pairs and counts[cell[i]] < quota:
                    counts[cell[i]] += 1
                    accept[i] = True
        n_kept += int(accept.sum())
        a = accept.to(device)
        for k, v in (
            ("x_star", x_star),
            ("y_star", y_star),
            ("x", x),
            ("y", y),
            ("lengthscale", prior.lengthscale),
            ("outputscale", prior.outputscale),
        ):
            keep[k].append(v[a])
    out = {k: torch.cat(v) for k, v in keep.items()}
    out["n_functions"] = torch.tensor(n_drawn)
    return out
