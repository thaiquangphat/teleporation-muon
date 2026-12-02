from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import nn


class TeleportAdapter(ABC):
    """Architecture adapter for exact Q/K coordinate symmetries.

    Adapters expose projection pairs and model geometry. The shared candidate
    generator, criteria, and search procedure do not depend on module naming.
    """

    architecture: str = "transformer"

    @abstractmethod
    def qk_pairs(self, model: nn.Module) -> list[tuple[nn.Module, nn.Module]]:
        """Return ordered (query_projection, key_projection) pairs."""

    @abstractmethod
    def geometry(self, model: nn.Module) -> tuple[int, int, int, bool, str]:
        """Return (query_heads, kv_heads, head_dim, uses_rope, rotary_layout)."""

    def select_pairs(
        self, model: nn.Module, layer_policy: str = "all"
    ) -> list[tuple[nn.Module, nn.Module]]:
        pairs = self.qk_pairs(model)
        if not pairs:
            raise ValueError(f"{self.architecture}: no separate Q/K projections were found")
        if layer_policy == "all":
            return pairs
        if layer_policy == "first":
            return pairs[:1]
        if layer_policy == "last":
            return pairs[-1:]
        raise ValueError("layer_policy must be all, first, or last")

    def qk_weight_parameters(
        self, model: nn.Module, layer_policy: str = "all"
    ) -> list[nn.Parameter]:
        parameters: list[nn.Parameter] = []
        for query, key in self.select_pairs(model, layer_policy):
            parameters.extend((query.weight, key.weight))
        return parameters

    def validate_criterion(self, model: nn.Module, criterion_name: str) -> None:
        self.select_pairs(model, "all")
        if criterion_name == "nds":
            # NDS relies on second derivatives through the actual Q/K path.
            # Q/K RMSNorm/LayerNorm generally breaks this symmetry unless its
            # affine parameters are explicitly included in a derived proof.
            for parent in model.modules():
                if (getattr(parent, "q_norm", None) is not None or
                        getattr(parent, "k_norm", None) is not None):
                    raise NotImplementedError(
                        f"{self.architecture}: NDS/QK teleportation is disabled for models "
                        "with q_norm/k_norm until an exact normalized-QK symmetry is implemented."
                    )

    def apply_candidate(
        self, model: nn.Module, candidate: dict[str, Any], layer_policy: str = "all"
    ) -> None:
        if candidate.get("identity", False):
            return
        mq = candidate["M_q"]
        mk_inv = candidate["M_k_inv"]
        for query, key in self.select_pairs(model, layer_policy):
            q_transform = mq.to(device=query.weight.device, dtype=query.weight.dtype)
            k_transform = mk_inv.mT.to(device=key.weight.device, dtype=key.weight.dtype)
            if q_transform.shape[0] != query.weight.shape[0]:
                raise ValueError(
                    f"Q transform {tuple(q_transform.shape)} does not match "
                    f"projection {tuple(query.weight.shape)}"
                )
            if k_transform.shape[0] != key.weight.shape[0]:
                raise ValueError(
                    f"K transform {tuple(k_transform.shape)} does not match "
                    f"projection {tuple(key.weight.shape)}"
                )
            with torch.no_grad():
                query.weight.copy_(q_transform @ query.weight)
                key.weight.copy_(k_transform @ key.weight)
                if query.bias is not None:
                    query.bias.copy_(q_transform @ query.bias)
                if key.bias is not None:
                    key.bias.copy_(k_transform @ key.bias)

    def transport_optimizer_state(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        candidate: dict[str, Any],
        layer_policy: str = "all",
    ) -> None:
        """Transport Muon covector buffers and clear transformed Adam state."""
        if candidate.get("identity", False):
            return
        mq_inv_t = candidate["M_q_inv"].mT
        mk = candidate["M_k"]
        for query, key in self.select_pairs(model, layer_policy):
            for parameter, transform in (
                (query.weight, mq_inv_t),
                (key.weight, mk),
            ):
                state = optimizer.state.get(parameter, {})
                momentum = state.get("momentum_buffer")
                if torch.is_tensor(momentum):
                    matrix = transform.to(device=momentum.device, dtype=momentum.dtype)
                    with torch.no_grad():
                        momentum.copy_(matrix @ momentum)
            # Q/K biases are normally assigned to auxiliary AdamW. Adam's
            # elementwise second moment cannot be transported under a general
            # coordinate transform, so reset only these bias states.
            if query.bias is not None:
                optimizer.state.pop(query.bias, None)
            if key.bias is not None:
                optimizer.state.pop(key.bias, None)

    def make_candidate(self, model: nn.Module, low: float, high: float, seed: int, index: int):
        return make_attention_candidate(self.geometry(model), low, high, seed, index)


def _block_diag(blocks: list[torch.Tensor]) -> torch.Tensor:
    if not blocks:
        return torch.empty((0, 0), dtype=torch.float32)
    rows = sum(block.shape[0] for block in blocks)
    cols = sum(block.shape[1] for block in blocks)
    result = torch.zeros((rows, cols), dtype=blocks[0].dtype)
    r = c = 0
    for block in blocks:
        rr, cc = block.shape
        result[r:r + rr, c:c + cc] = block
        r += rr
        c += cc
    return result


def _head_transform(head_dim: int, low: float, high: float, rope: bool, rotary_layout: str = "interleaved") -> tuple[torch.Tensor, torch.Tensor]:
    if rope:
        if head_dim % 2:
            raise ValueError(f"RoPE head dimension must be even; received {head_dim}")
        blocks, inverses = [], []
        for _ in range(head_dim // 2):
            theta = float(torch.rand(())) * (2.0 * math.pi)
            rho = float(torch.empty(()).uniform_(low, high))
            c, s = math.cos(theta), math.sin(theta)
            blocks.append(torch.tensor([[rho*c, -rho*s], [rho*s, rho*c]], dtype=torch.float32))
            inverses.append(torch.tensor([[c/rho, s/rho], [-s/rho, c/rho]], dtype=torch.float32))
        if rotary_layout == "interleaved":
            return _block_diag(blocks), _block_diag(inverses)
        if rotary_layout == "half":
            matrix = torch.zeros((head_dim, head_dim), dtype=torch.float32)
            inverse = torch.zeros_like(matrix)
            half = head_dim // 2
            # Assign each 2x2 block explicitly in the split-half RoPE basis.
            for index, (block, inverse_block) in enumerate(zip(blocks, inverses)):
                i, j = index, index + half
                matrix[i, i] = block[0, 0]; matrix[i, j] = block[0, 1]
                matrix[j, i] = block[1, 0]; matrix[j, j] = block[1, 1]
                inverse[i, i] = inverse_block[0, 0]; inverse[i, j] = inverse_block[0, 1]
                inverse[j, i] = inverse_block[1, 0]; inverse[j, j] = inverse_block[1, 1]
            return matrix, inverse
        raise ValueError(f"Unknown RoPE rotary_layout {rotary_layout!r}")

    # A monomial matrix (permutation times nonzero diagonal) is an exact
    # invertible change of Q/K coordinates when no RoPE is applied.
    permutation = torch.randperm(head_dim)
    scales = torch.empty(head_dim, dtype=torch.float32).uniform_(low, high)
    matrix = torch.zeros((head_dim, head_dim), dtype=torch.float32)
    matrix[torch.arange(head_dim), permutation] = scales
    inverse = torch.zeros_like(matrix)
    inverse[permutation, torch.arange(head_dim)] = scales.reciprocal()
    return matrix, inverse


def make_attention_candidate(
    geometry: tuple[int, int, int, bool] | tuple[int, int, int, bool, str],
    low: float, high: float, seed: int, index: int,
) -> dict[str, Any]:
    if not (math.isfinite(low) and math.isfinite(high) and 0.0 < low < high):
        raise ValueError("Teleport bounds must satisfy 0 < low < high")
    if len(geometry) == 4:
        n_query, n_kv, head_dim, rope = geometry
        rotary_layout = "interleaved"
    else:
        n_query, n_kv, head_dim, rope, rotary_layout = geometry
    if n_query <= 0 or n_kv <= 0 or n_query % n_kv:
        raise ValueError("Query-head count must be a positive multiple of KV-head count")
    if index == 0:
        mq = torch.eye(n_query * head_dim, dtype=torch.float32)
        mk = torch.eye(n_kv * head_dim, dtype=torch.float32)
        return {
            "identity": True, "M_q": mq, "M_q_inv": mq.clone(),
            "M_k": mk, "M_k_inv": mk.clone(), "seed": seed,
        }

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + int(index))
        q_per_kv = n_query // n_kv
        q_blocks, q_inv_blocks, k_blocks, k_inv_blocks = [], [], [], []
        for _ in range(n_kv):
            matrix, inverse = _head_transform(head_dim, low, high, rope, rotary_layout)
            k_blocks.append(matrix)
            k_inv_blocks.append(inverse)
            for _ in range(q_per_kv):
                q_blocks.append(matrix)
                q_inv_blocks.append(inverse)
        mq = _block_diag(q_blocks)
        mq_inv = _block_diag(q_inv_blocks)
        mk = _block_diag(k_blocks)
        mk_inv = _block_diag(k_inv_blocks)
    return {
        "identity": False, "M_q": mq, "M_q_inv": mq_inv,
        "M_k": mk, "M_k_inv": mk_inv, "seed": seed,
    }
