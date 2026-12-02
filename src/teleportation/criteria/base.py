from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass
class CriterionResult:
    """A scalar candidate score and auditable metadata."""

    score: float
    details: dict[str, Any]


class TeleportationCriterion(ABC):
    """Scoring strategy contract.

    Criteria may have different computational requirements and optimization
    directions. Nuclear scoring is first-order and maximized; NDS is
    second-order and minimized. Candidate generation and committing a winning
    symmetry do not belong in criterion implementations.
    """

    name: str
    direction: str  # "minimize" or "maximize"
    requires_second_order: bool = False

    @abstractmethod
    def evaluate(
        self,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        batch: Any,
        loss_closure,
        adapter,
        layer_policy: str,
    ) -> CriterionResult:
        raise NotImplementedError
