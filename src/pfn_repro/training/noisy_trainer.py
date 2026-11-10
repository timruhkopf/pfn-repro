"""Training the two-headed PFN on the noisy prior (issue #3): latent NLL on f(x_test) + noisy NLL on y(x_test).

Both targets are drawn by the generator: the latent f is privileged (never a model input), which is
legitimate because the loss is a proper scoring rule whose minimizer is the posterior law of f given D
(the same argument that makes ordinary PFN training legitimate). Context y are noisy observations.
"""

from typing import Any

import torch

from ..priors.noisy_bnn import REGIMES, NoisyBNNPrior
from .callbacks import Callback
from .trainer import PFNTrainer


class NoisyPFNTrainer(PFNTrainer):
    def __init__(self, *args: Any, latent_weight: float = 1.0, noisy_weight: float = 1.0, noise_weight: float = 0.0,
                 **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.latent_weight, self.noisy_weight, self.noise_weight = latent_weight, noisy_weight, noise_weight
        assert noise_weight == 0 or getattr(self.model, "noise_head", None) is not None, \
            "noise_weight > 0 needs a model with a noise head (surrogate.noise_n_bins > 0)"

    def clip_groups(self) -> list[list[torch.nn.Parameter]]:
        """A detached noise head is clipped on its own, so the backbone's clipping (and so its training) is
        exactly that of a model without the head."""
        m = self.model
        if getattr(m, "noise_head", None) is None or not getattr(m, "noise_detach", False):
            return super().clip_groups()
        head = {id(q) for q in [*m.noise_ln.parameters(), *m.noise_head.parameters()]}
        return [[q for q in m.parameters() if id(q) not in head],
                [q for q in m.parameters() if id(q) in head]]

    def sample_batch(self, step: int, n_train: int, generator: torch.Generator) -> tuple[dict, torch.Tensor]:
        self.prior.reset()
        e = self.prior.sample_noisy_episode(n_train, self.n_test)
        batch = dict(x_train=e.x_train, y_train=e.y_train, x_test=e.x_test, n_features=self.prior.active_dim)
        return batch, torch.stack([e.f_test, e.y_test, e.s_test], -1)

    def forward(self, batch: dict):
        if self.noise_weight > 0:
            return self.model.forward_all(**batch)
        return self.model.forward_both(**batch)

    def _nlls(self, logits, target) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        lat, noi = logits[0], logits[1]
        nll_nse = None
        if len(logits) > 2 and logits[2] is not None:
            m = self.model
            nll_nse = m.noise_bar_dist(logits[2].float(), m.noise_target(target[..., 2])).mean()
        return (self.model.bar_dist(lat.float(), target[..., 0]).mean(),
                self.model.noisy_bar_dist(noi.float(), target[..., 1]).mean(), nll_nse)

    def loss(self, logits, target) -> torch.Tensor:
        nll_lat, nll_noi, nll_nse = self._nlls(logits, target)
        out = self.latent_weight * nll_lat + self.noisy_weight * nll_noi
        return out + self.noise_weight * nll_nse if nll_nse is not None else out

    def train_metrics(self, logits, target) -> dict:
        nll_lat, nll_noi, nll_nse = self._nlls(logits, target)
        mse = (self.model.bar_dist.mean(logits[0].float()) - target[..., 0]).square().mean()
        out = {"nll_latent/train": nll_lat.item(), "nll_noisy/train": nll_noi.item(), "mse_latent/train": mse.item()}
        if nll_nse is not None:
            out["nll_noise/train"] = nll_nse.item()
        return out


def build_regime_validation_callback(prior_kwargs: dict, x_dim: int, ecdf_sorted: torch.Tensor,
                                     context_sizes: tuple[int, ...] = (5, 20, 50), n_functions: int = 64,
                                     n_points: int = 200, seed: int = 20_000, every_n_steps: int | None = None,
                                     device: str = "cpu") -> Callback:
    """Fixed held-out episodes per noise regime (functions, contexts and points drawn once):
    `nll_latent/val_{regime}_n{n}`, `nll_noisy/val_{regime}_n{n}`. Context size n uses the first n
    context points (a prefix of the generating sequence, so BO-like contexts stay BO-like)."""
    n_max = max(context_sizes)
    sets = {}
    for i, regime in enumerate(REGIMES):
        prior = NoisyBNNPrior(batch_size=n_functions, x_dim=x_dim, seed=seed + i, device=device,
                              ecdf_sorted=ecdf_sorted, **prior_kwargs)
        prior.reset(regime=regime)
        sets[regime] = (prior.sample_noisy_episode(n_max, n_points), prior.active_dim)

    def probe(step: int, trainer: Any) -> dict:
        out = {}
        m = trainer.model
        with torch.no_grad():
            for regime, (e, nf) in sets.items():
                for n in context_sizes:
                    lat, noi = m.forward_both(e.x_train[:, :n], e.y_train[:, :n], e.x_test, n_features=nf)
                    out[f"nll_latent/val_{regime}_n{n}"] = m.bar_dist(lat.float(), e.f_test).mean().item()
                    out[f"nll_noisy/val_{regime}_n{n}"] = m.noisy_bar_dist(noi.float(), e.y_test).mean().item()
                    if getattr(m, "noise_head", None) is not None:
                        nse = m.forward_all(e.x_train[:, :n], e.y_train[:, :n], e.x_test, n_features=nf)[2]
                        out[f"nll_noise/val_{regime}_n{n}"] = m.noise_bar_dist(
                            nse.float(), m.noise_target(e.s_test)).mean().item()
        return out

    return Callback(name="", fn=probe, every_n_steps=every_n_steps)
