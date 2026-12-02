from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from .base import CriterionResult, TeleportationCriterion


class NDSCriterion(TeleportationCriterion):
    """Joint Q/K directional-curvature criterion.

    NDS(z) = z^T H_QK z / ||z||_2^2, where z concatenates the Muon update
    directions for all selected Q/K weights and H_QK is the joint Hessian of
    the candidate minibatch loss with respect to those weights. The criterion
    minimizes the Rayleigh quotient.

    This implementation is architecture-adapter driven. It requires the
    adapter to expose the actual Q/K weight Parameters and currently requires
    a standard eager-autograd attention path. Models with Q/K normalization or
    other intervening operations must be rejected by their adapter unless an
    exact invariance has been established.
    """

    name = "nds"
    direction = "minimize"
    requires_second_order = True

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
        del batch
        adapter.validate_criterion(model, self.name)
        parameters = adapter.qk_weight_parameters(model, layer_policy)
        if not parameters:
            raise ValueError("NDS found no selected Q/K weight parameters")
        groups_by_id = {
            id(parameter): group
            for group in optimizer.param_groups
            for parameter in group["params"]
        }
        gradients = torch.autograd.grad(
            loss_closure(model), parameters, create_graph=True,
            retain_graph=True, allow_unused=False,
        )
        directions: list[torch.Tensor] = []
        matrix_names = []
        parameter_names = getattr(optimizer, "parameter_names", {})
        from src.optimizers.muon import muon_update_for_scoring

        for parameter, gradient in zip(parameters, gradients):
            group = groups_by_id.get(id(parameter))
            if group is None or not bool(group.get("use_muon", False)):
                raise ValueError("Every selected Q/K weight must belong to a Muon group")
            previous = optimizer.state.get(parameter, {}).get("momentum_buffer")
            if previous is None:
                previous = torch.zeros_like(parameter)
            direction = muon_update_for_scoring(
                gradient.detach(), previous.detach(),
                beta=float(group.get("momentum", 0.9)),
                nesterov=bool(group.get("nesterov", False)),
            )
            directions.append(direction.detach())
            matrix_names.append(parameter_names.get(id(parameter), "qk_weight"))

        denominator = sum(direction.double().square().sum() for direction in directions)
        if not torch.isfinite(denominator) or float(denominator.item()) <= 0.0:
            raise ValueError("NDS has a zero or non-finite joint Q/K direction")
        directional_gradient = sum(
            (gradient.float() * direction.float()).sum()
            for gradient, direction in zip(gradients, directions)
        )
        hvp = torch.autograd.grad(
            directional_gradient, parameters, create_graph=False,
            retain_graph=False, allow_unused=False,
        )
        numerator = sum(
            (direction.double() * hessian_direction.double()).sum()
            for direction, hessian_direction in zip(directions, hvp)
        )
        score = float((numerator / denominator).item())
        if not math.isfinite(score):
            raise ValueError(f"NDS produced a non-finite curvature score: {score}")
        return CriterionResult(
            score=score,
            details={
                "criterion": self.name,
                "direction": self.direction,
                "score_definition": "z^T H_QK z / ||z||_2^2",
                "matrix_count": len(parameters),
                "matrix_names": matrix_names,
                "numerator": float(numerator.item()),
                "denominator": float(denominator.item()),
            },
        )
