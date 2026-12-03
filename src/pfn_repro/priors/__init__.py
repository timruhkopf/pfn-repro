"""Priors: distributions over functions that the surrogates are trained on.

Both priors expose the same episode interface, which `training.trainer.PFNTrainer` consumes:
`reset()` (new functions), `sample_episode(n_train, n_test) -> x_tr, y_tr, x_te, y_te` (inputs in
[0, 1], real features packed first and zero-padded to width `d`), `active_dim` ([B] real feature
count, passed to the surrogate as `n_features`), `B`, `d` and `generator` (a `torch.Generator`
whose state the trainer checkpoints).

- `bnn.BNNPrior`: BO functions from random deep tanh networks, y on the training ECDF scale (PFNs4BO).
- `mf.MFPrior`: learning curves over (configuration, fidelity) (ifBO's FT-PFN prior).
- `rff_gp.RFFGPPrior`: GP functions (SE-ARD) via random Fourier features, FIBO's pretraining prior
  (arXiv:2505.23913), y on its marginal-CDF scale; `rff_gp.sample_optimum_pairs` gives FIBO's (x*, D) pairs.
"""

from typing import Any


def build_prior(
    name: str,
    batch_size: int,
    x_dim: int,
    seed: int,
    device: str = "cpu",
    variable_dim_min: int | None = 1,
    **params: Any,
):
    """A prior from its config (`configs/prior/<name>.yaml`). x_dim: the maximal number of inputs of the
    function family (BNN: x dims; MF: hyperparameters, the fidelity comes on top)."""
    if name == "bnn":
        from ..checkpoints import load_ecdf
        from .bnn import BNNPrior

        return BNNPrior(
            batch_size=batch_size,
            x_dim=x_dim,
            variable_dim_min=variable_dim_min,
            seed=seed,
            ecdf_sorted=load_ecdf(device),
            device=device,
            **params,
        )
    if name == "mf":
        from .mf import MFPrior

        return MFPrior(
            batch_size=batch_size, x_dim=x_dim, variable_dim_min=variable_dim_min, seed=seed, device=device, **params
        )
    if name == "rff_gp":
        from .rff_gp import RFFGPPrior

        return RFFGPPrior(
            batch_size=batch_size, x_dim=x_dim, variable_dim_min=variable_dim_min, seed=seed, device=device, **params
        )
    raise ValueError(f"unknown prior {name!r}")
