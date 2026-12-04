"""NDS-based, function-preserving Q/K teleportation for causal LMs.

This is the language-model adaptation of the uploaded ``vit_nds`` reference:
for each virtual candidate it forms the joint Q/K Muon direction z, computes
z^T H_QK z / ||z||^2 on the same token minibatch, chooses the minimum score,
and commits only the winning symmetry plus its Muon-state transport.

For Llama 3.2 and Qwen2.5, Q and K have different output dimensions because of
GQA. Their per-KV-head RoPE-commuting maps are repeated across the associated
query-head group, preserving the attention function exactly.
"""
from __future__ import annotations

import copy
import math
import random
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

try:
    from .muon import _muon_update, SingleDeviceMuonWithAuxAdam
except ImportError:  # direct script execution from src/lm_nds
    from muon import _muon_update, SingleDeviceMuonWithAuxAdam


def _is_hf(model: nn.Module) -> bool:
    return hasattr(model, "hf_model") and hasattr(model.hf_model, "model")


def attention_blocks(model: nn.Module, tele_layer: str) -> List[nn.Module]:
    layers = list(model.hf_model.model.layers) if _is_hf(model) else list(model.transformer.h)
    if not layers:
        raise ValueError("The LM model has no decoder layers")
    if tele_layer == "all":
        return layers
    if tele_layer == "first":
        return [layers[0]]
    if tele_layer == "last":
        return [layers[-1]]
    raise ValueError(f"Unsupported tele_layer={tele_layer!r}")


def qk_linear_modules(model: nn.Module, tele_layer: str):
    result = []
    for block in attention_blocks(model, tele_layer):
        if _is_hf(model):
            result.append((block.self_attn.q_proj, block.self_attn.k_proj))
        else:
            result.append((block.attn.query, block.attn.key))
    return result


def qk_weight_parameters(model: nn.Module, tele_layer: str) -> List[nn.Parameter]:
    result: List[nn.Parameter] = []
    for query, key in qk_linear_modules(model, tele_layer):
        result.extend((query.weight, key.weight))
    return result


def _block_diag(blocks: List[torch.Tensor]) -> torch.Tensor:
    return torch.block_diag(*blocks)


def validate_bounds(low: float, high: float) -> Tuple[float, float]:
    if not (math.isfinite(low) and math.isfinite(high) and 0.0 < low < high):
        raise ValueError(f"Teleport bounds must satisfy 0 < low < high; got {low}, {high}")
    return float(low), float(high)


def _matrix_scale_summary(matrix: Optional[torch.Tensor]) -> List[float]:
    if matrix is None:
        return []
    return torch.linalg.vector_norm(matrix.float(), ord=2, dim=1).detach().cpu().tolist()


def _capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {"python": random.getstate(), "torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _hf_gqa_rope_matrices(nq: int, nkv: int, d: int, low: float, high: float, sign: int):
    """Build compatible query/key maps for HF's split-half ``rotate_half``."""
    if d % 2:
        raise ValueError(f"RoPE head dimension must be even, got {d}")
    if nq % nkv:
        raise ValueError(f"num_attention_heads={nq} must be divisible by num_key_value_heads={nkv}")
    group_size, half = nq // nkv, d // 2
    kv_mats, kv_invs = [], []
    for _ in range(nkv):
        m = torch.zeros(d, d, dtype=torch.float32)
        mi = torch.zeros_like(m)
        theta = torch.rand(half) * (2.0 * torch.pi)
        rho = torch.rand(half) * (high - low) + low
        if sign == 1:
            rho *= (torch.randint(0, 2, (half,)).float() * 2.0 - 1.0)
        for i in range(half):
            j, c, s, r = i + half, torch.cos(theta[i]), torch.sin(theta[i]), rho[i]
            m[i, i], m[i, j], m[j, i], m[j, j] = r*c, -r*s, r*s, r*c
            ri = 1.0 / r
            mi[i, i], mi[i, j], mi[j, i], mi[j, j] = ri*c, ri*s, -ri*s, ri*c
        kv_mats.append(m)
        kv_invs.append(mi)
    mq = _block_diag([kv_mats[g] for g in range(nkv) for _ in range(group_size)])
    mqi = _block_diag([kv_invs[g] for g in range(nkv) for _ in range(group_size)])
    mk = _block_diag(kv_mats)
    mki = _block_diag(kv_invs)
    return mq, mqi, mk, mki


def _custom_rope_matrices(nhead: int, d: int, low: float, high: float, sign: int):
    """Adjacent-pair RoPE transforms for the repository's custom GPT-2 model."""
    if d % 2:
        raise ValueError(f"RoPE head dimension must be even, got {d}")
    blocks, inverses = [], []
    for _ in range(nhead):
        local, local_inv = [], []
        angles = torch.rand(d // 2) * (2.0 * torch.pi)
        scales = torch.rand(d // 2) * (high - low) + low
        if sign == 1:
            scales *= torch.randint(0, 2, (d // 2,)).float() * 2.0 - 1.0
        for theta, rho in zip(angles, scales):
            c, s = torch.cos(theta), torch.sin(theta)
            local.append(torch.stack((torch.stack((rho*c, -rho*s)), torch.stack((rho*s, rho*c)))))
            ri = 1.0 / rho
            local_inv.append(torch.stack((torch.stack((ri*c, ri*s)), torch.stack((-ri*s, ri*c)))))
        blocks.append(torch.block_diag(*local))
        inverses.append(torch.block_diag(*local_inv))
    matrix, inverse = _block_diag(blocks), _block_diag(inverses)
    return matrix, inverse, matrix.clone(), inverse.clone()


def _custom_ape_matrices(nhead: int, d: int, low: float, high: float, sign: int):
    matrices, inverses = [], []
    for _ in range(nhead):
        diag = torch.rand(d) * (high - low) + low
        if sign == 1:
            diag *= torch.randint(0, 2, (d,)).float() * 2.0 - 1.0
        base = torch.diag(diag)[torch.randperm(d), :]
        matrix = base[:, torch.randperm(d)].contiguous()
        inverse = torch.zeros_like(matrix)
        rows, cols = torch.nonzero(matrix, as_tuple=True)
        inverse[cols, rows] = 1.0 / matrix[rows, cols]
        matrices.append(matrix)
        inverses.append(inverse)
    matrix, inverse = _block_diag(matrices), _block_diag(inverses)
    return matrix, inverse, matrix.clone(), inverse.clone()


def generate_symmetry_candidates(model, args, low, high, count, seed):
    validate_bounds(low, high)
    if count < 2:
        raise ValueError("NDS requires at least identity plus one alternative candidate")
    if not bool(getattr(args, "tele_att", 1)):
        raise ValueError("NDS scores Q/K projections only; set --tele-att 1")
    if bool(getattr(args, "tele_mlp", 0)):
        raise ValueError("NDS LM currently supports Q/K attention teleportation only; set --tele-mlp 0")
    config = model.config
    nq = int(config.n_head)
    nkv = int(getattr(config, "n_kv_head", nq))
    d = int(getattr(config, "head_dim", config.n_embd // nq))
    original_rng = _capture_rng_state()
    candidates = []
    try:
        torch.manual_seed(int(seed))
        for index in range(int(count)):
            if index == 0:
                mq = torch.eye(nq * d)
                mqi = mq.clone()
                mk = torch.eye(nkv * d)
                mki = mk.clone()
            elif _is_hf(model):
                mq, mqi, mk, mki = _hf_gqa_rope_matrices(
                    nq, nkv, d, low, high, int(getattr(args, "tele_sign", 0))
                )
            elif model.position_embedding == "rope":
                mq, mqi, mk, mki = _custom_rope_matrices(
                    nq, d, low, high, int(getattr(args, "tele_sign", 0))
                )
            else:
                mq, mqi, mk, mki = _custom_ape_matrices(
                    nq, d, low, high, int(getattr(args, "tele_sign", 0))
                )
            scales = _matrix_scale_summary(mq)
            candidates.append({
                "identity": index == 0,
                "M_q": mq, "M_q_inv": mqi,
                "M_k": mk, "M_k_inv": mki,
                "scale_min": min(scales, default=1.0),
                "scale_max": max(scales, default=1.0),
                "attention_scale_summary": scales,
            })
    finally:
        _restore_rng_state(original_rng)
    return candidates


def apply_symmetry_candidate(model: nn.Module, candidate: Dict[str, Any], tele_layer: str) -> None:
    if candidate.get("identity", False):
        return
    mq, mki = candidate["M_q"], candidate["M_k_inv"]
    for query, key in qk_linear_modules(model, tele_layer):
        qmat = mq.to(device=query.weight.device, dtype=query.weight.dtype)
        kmat = mki.mT.to(device=key.weight.device, dtype=key.weight.dtype)
        with torch.no_grad():
            query.weight.copy_(qmat @ query.weight)
            key.weight.copy_(kmat @ key.weight)
            if query.bias is not None:
                query.bias.copy_(qmat @ query.bias)
            if key.bias is not None:
                key.bias.copy_(kmat @ key.bias)


def _optimizer_groups_by_parameter(optimizer):
    return {id(p): group for group in optimizer.param_groups for p in group["params"]}


def _candidate_momentum_map(model, candidate_model, optimizer, candidate, tele_layer):
    source_pairs = qk_linear_modules(model, tele_layer)
    candidate_pairs = qk_linear_modules(candidate_model, tele_layer)
    result: Dict[int, torch.Tensor] = {}
    q_transform, k_transform = candidate["M_q_inv"].mT, candidate["M_k"]
    for (sq, sk), (cq, ck) in zip(source_pairs, candidate_pairs):
        for sp, cp, transform in ((sq.weight, cq.weight, q_transform), (sk.weight, ck.weight, k_transform)):
            state = optimizer.state.get(sp, {})
            previous = state.get("momentum_buffer")
            if torch.is_tensor(previous):
                t = transform.to(device=previous.device, dtype=previous.dtype)
                transported = t @ previous.detach()
            else:
                transported = torch.zeros_like(cp)
            result[id(cp)] = transported.to(device=cp.device, dtype=cp.dtype).clone()
    return result


def _candidate_group_map(model, candidate_model, optimizer, tele_layer):
    source = qk_weight_parameters(model, tele_layer)
    target = qk_weight_parameters(candidate_model, tele_layer)
    groups = _optimizer_groups_by_parameter(optimizer)
    if len(source) != len(target):
        raise RuntimeError("Q/K parameter structure changed in a candidate copy")
    mapped = {}
    for src, dst in zip(source, target):
        group = groups.get(id(src))
        if group is None or not bool(group.get("use_muon", False)):
            raise ValueError("Every selected Q/K matrix must belong to the Muon optimizer group")
        mapped[id(dst)] = group
    return mapped


def _set_hvp_attention_mode(model: nn.Module) -> None:
    for module in model.modules():
        if hasattr(module, "query") and hasattr(module, "key") and hasattr(module, "position_embedding"):
            module.nds_eager_attention = True
        if hasattr(module, "config") and hasattr(module.config, "_attn_implementation"):
            module.config._attn_implementation = "eager"


def _compute_nds_score(candidate_model, candidate_groups, candidate_momentum, batch, criterion, tele_layer):
    parameters = qk_weight_parameters(candidate_model, tele_layer)
    if not parameters:
        raise ValueError("No Q/K weights selected for NDS")
    _set_hvp_attention_mode(candidate_model)
    logits = candidate_model(input_ids=batch[0]).logits
    loss = criterion(logits.reshape(-1, logits.size(-1)), batch[1].reshape(-1))
    gradients = torch.autograd.grad(loss, parameters, create_graph=True, retain_graph=True, allow_unused=False)
    directions = []
    for parameter, gradient in zip(parameters, gradients):
        group = candidate_groups[id(parameter)]
        previous = candidate_momentum.get(id(parameter), torch.zeros_like(parameter))
        direction = _muon_update(
            gradient.detach().clone(), previous.detach().clone(),
            beta=float(group.get("momentum", 0.9)),
            nesterov=bool(group.get("nesterov", False)),
        )
        directions.append(direction.detach().reshape(parameter.shape))
    denominator = sum(direction.double().square().sum() for direction in directions)
    if not torch.isfinite(denominator) or float(denominator.item()) <= 0.0:
        raise ValueError("Joint Q/K Muon direction has zero or non-finite norm")
    directional_gradient = sum((g.float() * z.float()).sum() for g, z in zip(gradients, directions))
    hvp = torch.autograd.grad(directional_gradient, parameters, create_graph=False, retain_graph=False, allow_unused=False)
    numerator = sum((z.double() * hz.double()).sum() for z, hz in zip(directions, hvp))
    score = float((numerator / denominator).item())
    if not math.isfinite(score):
        raise ValueError(f"NDS produced a non-finite score: {score}")
    return score


def _transport_live_optimizer_state(model, optimizer, candidate, tele_layer):
    if candidate.get("identity", False):
        return
    q_transform, k_transform = candidate["M_q_inv"].mT, candidate["M_k"]
    for query, key in qk_linear_modules(model, tele_layer):
        for parameter, transform in ((query.weight, q_transform), (key.weight, k_transform)):
            state = optimizer.state.get(parameter)
            if state:
                momentum = state.get("momentum_buffer")
                if torch.is_tensor(momentum):
                    t = transform.to(device=momentum.device, dtype=momentum.dtype)
                    with torch.no_grad():
                        momentum.copy_(t @ momentum)
        # Q/K biases are in the auxiliary AdamW group. Their Adam moments are
        # coordinate-dependent and are cleared after the function-preserving map.
        if query.bias is not None:
            optimizer.state.pop(query.bias, None)
        if key.bias is not None:
            optimizer.state.pop(key.bias, None)


def try_nds_teleportation(model, optimizer, batch, criterion, args, step_index):
    """Virtual candidate search; commit only the minimum-NDS candidate."""
    if not any(bool(group.get("use_muon", False)) for group in optimizer.param_groups):
        raise ValueError("NDS teleportation requires --opt muon")
    if not bool(getattr(args, "tele_att", 1)) or bool(getattr(args, "tele_mlp", 0)):
        raise ValueError("NDS LM supports --tele-att 1 and --tele-mlp 0 only")
    candidate_count = int(args.tele_candidates)
    if candidate_count < 2:
        raise ValueError("--tele-candidates must be >= 2 (identity plus an alternative)")
    low, high = validate_bounds(float(args.tele_low), float(args.tele_high))
    was_training = model.training
    rng_state = _capture_rng_state()
    committed = False
    try:
        model.train()
        candidates = generate_symmetry_candidates(
            model, args, low, high, candidate_count, int(args.seed) + int(step_index)
        )
        results = []
        for index, candidate in enumerate(candidates):
            _restore_rng_state(rng_state)
            candidate_model = copy.deepcopy(model)
            candidate_model.train(was_training)
            apply_symmetry_candidate(candidate_model, candidate, args.tele_layer)
            momentum_map = _candidate_momentum_map(
                model, candidate_model, optimizer, candidate, args.tele_layer
            )
            group_map = _candidate_group_map(model, candidate_model, optimizer, args.tele_layer)
            with torch.enable_grad():
                score = _compute_nds_score(
                    candidate_model, group_map, momentum_map, batch, criterion, args.tele_layer
                )
            results.append({
                "candidate_index": index,
                "identity": bool(candidate["identity"]),
                "nds_score": float(score),
                "scale_min": float(candidate["scale_min"]),
                "scale_max": float(candidate["scale_max"]),
            })
            del candidate_model, momentum_map, group_map

        selected = min(results, key=lambda x: (x["nds_score"], 0 if x["identity"] else 1, x["candidate_index"]))
        selected_index = int(selected["candidate_index"])
        winner = candidates[selected_index]
        identity_score = next(x["nds_score"] for x in results if x["identity"])
        selected_score = float(selected["nds_score"])
        accepted = not bool(selected["identity"])
        if accepted:
            apply_symmetry_candidate(model, winner, args.tele_layer)
            _transport_live_optimizer_state(model, optimizer, winner, args.tele_layer)
            committed = True
        return accepted, {
            "method": "nds",
            "accepted": accepted,
            "reason": "minimum_nds_score" if accepted else "identity_minimum_nds_score",
            "step": int(step_index),
            "score_definition": "z^T H_QK z / ||z||_2^2",
            "identity_score": float(identity_score),
            "selected_score": selected_score,
            "score_reduction": float(identity_score - selected_score),
            "selected_candidate_index": selected_index,
            "num_candidates_evaluated": len(results),
            "momentum_state_transported": accepted,
            "results": results,
        }
    finally:
        _restore_rng_state(rng_state)
        model.train(was_training)



def generate_tele_scheduler(tele_batch: int, number_of_batch: int, tele_opt: int, tele_cons: int):
    if number_of_batch <= 0:
        return []
    if tele_batch < 0 or tele_batch > number_of_batch:
        raise ValueError("tele_batch must lie between zero and number_of_batch")
    if tele_opt == 0:
        result = [True] * tele_batch + [False] * (number_of_batch - tele_batch)
        random.shuffle(result)
        return result
    if tele_opt != 1:
        raise ValueError("tele_opt must be 0 (random) or 1 (evenly spaced)")
    result = [False] * number_of_batch
    if tele_batch == 0:
        return result
    if tele_cons <= 0:
        raise ValueError("tele_cons must be positive")
    groups = (tele_batch + tele_cons - 1) // tele_cons
    count = 0
    for group in range(groups):
        for offset in range(tele_cons):
            index = (group * number_of_batch) // groups + offset
            if index < number_of_batch and count < tele_batch and not result[index]:
                result[index] = True
                count += 1
    for index in range(number_of_batch):
        if count >= tele_batch:
            break
        if not result[index]:
            result[index] = True
            count += 1
    return result


def create_lm_muon_optimizer(
    model: nn.Module, lr: float, weight_decay: float, momentum: float = 0.9,
    adam_lr: float = 5e-5, adam_weight_decay: Optional[float] = None,
    nesterov: bool = False,
) -> torch.optim.Optimizer:
    """Muon for decoder-block matrices, AdamW for embeddings/biases/norms."""
    muon_parameters, adam_parameters = [], []
    for name, parameter in model.named_parameters():
        is_block_matrix = parameter.ndim >= 2 and (
            name.startswith("transformer.h.") or name.startswith("hf_model.model.layers.")
        )
        (muon_parameters if is_block_matrix else adam_parameters).append(parameter)
    if not muon_parameters or not adam_parameters:
        raise ValueError("Muon/Adam parameter groups are empty; check model parameter names")
    optimizer = SingleDeviceMuonWithAuxAdam([
        {"params": muon_parameters, "use_muon": True, "lr": float(lr),
         "momentum": float(momentum), "nesterov": bool(nesterov), "weight_decay": float(weight_decay)},
        {"params": adam_parameters, "use_muon": False, "lr": float(adam_lr),
         "betas": (0.9, 0.95), "eps": 1e-10,
         "weight_decay": float(weight_decay if adam_weight_decay is None else adam_weight_decay)},
    ])
    optimizer.parameter_names = {id(parameter): name for name, parameter in model.named_parameters()}
    return optimizer

__all__ = ["create_lm_muon_optimizer", "generate_tele_scheduler", "generate_symmetry_candidates", "try_nds_teleportation"]
