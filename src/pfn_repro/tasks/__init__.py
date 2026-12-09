"""Pipeline registry: `task.name` in the config selects the function."""

from collections.abc import Callable

from omegaconf import DictConfig

from ..tracking.sink import Run
from .eval_alpha import eval_alpha
from .eval_coherence import eval_coherence
from .eval_contract import eval_contract
from .eval_filter import eval_filter
from .eval_foldin import eval_foldin
from .eval_pfn import eval_pfn
from .eval_solver import eval_solver
from .toy_regression import toy_regression
from .train_alpha import train_alpha
from .train_pfn import train_pfn

Pipeline = Callable[[DictConfig, Run], float | None]

TASKS: dict[str, Pipeline] = {
    "toy_regression": toy_regression,  # the template's own tests exercise the machinery with it
    "train_pfn": train_pfn,
    "train_alpha": train_alpha,
    "eval_pfn": eval_pfn,
    "eval_alpha": eval_alpha,
    "eval_foldin": eval_foldin,  # fold-in E0/E1 (#9)
    "eval_coherence": eval_coherence,  # fold-in assessment A + B (#9)
    "eval_solver": eval_solver,
    "eval_contract": eval_contract,  # LoopedPFN compute–accuracy and fold-in probes (#9)
    "eval_filter": eval_filter,  # fold-in follow-up Phase 3 (#9)
}
