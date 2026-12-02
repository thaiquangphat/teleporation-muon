from __future__ import annotations

import torch


def muon_update_for_scoring(
    gradient: torch.Tensor,
    previous_momentum: torch.Tensor,
    *,
    beta: float,
    nesterov: bool,
) -> torch.Tensor:
    """Return the exact Muon update map without mutating optimizer state."""
    from src.vit.muon import _muon_update

    momentum_copy = previous_momentum.detach().clone()
    gradient_copy = gradient.detach().clone()
    return _muon_update(
        gradient_copy, momentum_copy, beta=float(beta), nesterov=bool(nesterov)
    )
