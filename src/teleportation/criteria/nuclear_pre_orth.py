from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from .base import CriterionResult, TeleportationCriterion


class NuclearPreOrthCriterion(TeleportationCriterion):
    """Nesterov-direction nuclear norm, evaluated before Newton--Schulz.

    S = sqrt(sum_W || beta^2 B_(t-1) + (1-beta^2) G_t ||_*^2).
    The strategy maximizes S. This is the selected/default criterion for the
    current project. It intentionally does not apply the Muon NS map.
    """

    name = "nuclear_pre_orth"
    direction = "maximize"

    def __init__(self, score_scope: str = "all_muon") -> None:
        if score_scope not in {"all_muon", "transformed"}:
            raise ValueError("score_scope must be 'all_muon' or 'transformed'")
        self.score_scope = score_scope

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
        del batch, adapter, layer_policy
        optimizer.zero_grad(set_to_none=True)
        loss = loss_closure(model)
        if loss.ndim != 0:
            raise ValueError("The candidate loss closure must return a scalar")
        loss.backward()

        groups = [g for g in optimizer.param_groups if bool(g.get("use_muon", False))]
        if not groups:
            raise ValueError("nuclear_pre_orth requires a Muon parameter group")
        betas = {float(g.get("momentum", 0.9)) for g in groups}
        if len(betas) != 1:
            raise ValueError("nuclear_pre_orth requires a common Muon momentum")
        beta = next(iter(betas))
        if not 0.0 <= beta < 1.0 or not math.isfinite(beta):
            raise ValueError(f"Invalid Muon momentum: {beta}")
        if any(not bool(g.get("nesterov", False)) for g in groups):
            raise ValueError(
                "nuclear_pre_orth requires Nesterov Muon updates; set optimizer.nesterov=true"
            )

        selected = None
        if self.score_scope == "transformed":
            selected = set(getattr(optimizer, "teleport_parameter_names", set()))
            if not selected:
                raise ValueError("No transformed matrix parameter names were registered")
        names = getattr(optimizer, "parameter_names", {})
        norms: list[float] = []
        matrix_names: list[str] = []
        for group in groups:
            for parameter in group["params"]:
                if parameter.ndim < 2 or parameter.grad is None:
                    continue
                name = names.get(id(parameter), f"parameter_{len(matrix_names)}")
                if selected is not None and name not in selected:
                    continue
                previous = optimizer.state.get(parameter, {}).get("momentum_buffer")
                gradient = parameter.grad.detach().float()
                if torch.is_tensor(previous):
                    direction = previous.detach().float().mul(beta * beta).add(
                        gradient, alpha=1.0 - beta * beta
                    )
                else:
                    direction = gradient.mul(1.0 - beta * beta)
                if direction.ndim >= 3:
                    direction = direction.flatten(1)
                norm = float(torch.linalg.matrix_norm(direction, ord="nuc").item())
                if not math.isfinite(norm):
                    raise ValueError(f"Non-finite nuclear norm for {name}")
                norms.append(norm)
                matrix_names.append(name)
        if not norms:
            raise RuntimeError("No Muon matrices received gradients for nuclear scoring")
        squared_sum = sum(value * value for value in norms)
        score = math.sqrt(squared_sum)
        return CriterionResult(
            score=score,
            details={
                "criterion": self.name,
                "direction": self.direction,
                "norm": "nuclear",
                "momentum_direction": "nesterov_pre_newton_schulz",
                "beta": beta,
                "matrix_count": len(norms),
                "matrix_names": matrix_names,
                "matrix_norms": norms,
                "squared_score": squared_sum,
                "loss": float(loss.detach().item()),
            },
        )
