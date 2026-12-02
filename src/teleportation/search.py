from __future__ import annotations

import copy
import math
import random
from typing import Any

import numpy as np
import torch


class _CandidateOptimizerView:
    """Lightweight optimizer-state view for a copied candidate model.

    Parameter groups are remapped to candidate Parameters. State for untouched
    parameters is shared read-only with the live optimizer; only transformed Q/K
    weight state is cloned, so candidate search does not duplicate every Muon
    momentum buffer and Adam moment.
    """

    def __init__(self, source_model, candidate_model, source_optimizer, adapter, layer_policy):
        source_named = dict(source_model.named_parameters())
        candidate_named = dict(candidate_model.named_parameters())
        if source_named.keys() != candidate_named.keys():
            raise RuntimeError("Candidate model parameter names differ from the live model")
        qk_weight_ids = {
            id(parameter)
            for parameter in adapter.qk_weight_parameters(source_model, layer_policy)
        }
        self.param_groups = []
        self.state = {}
        self.parameter_names = {id(parameter): name for name, parameter in candidate_named.items()}
        self.teleport_parameter_names = {
            self.parameter_names[id(candidate_named[name])]
            for name, parameter in source_named.items()
            if id(parameter) in qk_weight_ids
        }
        for source_group in source_optimizer.param_groups:
            candidate_group = {key: value for key, value in source_group.items() if key != "params"}
            candidate_parameters = []
            for source_parameter in source_group["params"]:
                name = source_optimizer.parameter_names.get(id(source_parameter))
                if name is None:
                    name = next((n for n, p in source_named.items() if p is source_parameter), None)
                if name is None or name not in candidate_named:
                    raise RuntimeError("Could not map an optimizer parameter into the candidate model")
                candidate_parameter = candidate_named[name]
                candidate_parameters.append(candidate_parameter)
                source_state = source_optimizer.state.get(source_parameter)
                if source_state:
                    if id(source_parameter) in qk_weight_ids:
                        self.state[candidate_parameter] = {
                            key: value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)
                            for key, value in source_state.items()
                        }
                    else:
                        # Criterion evaluation only reads these untouched states.
                        self.state[candidate_parameter] = source_state
            candidate_group["params"] = candidate_parameters
            self.param_groups.append(candidate_group)

    def zero_grad(self, set_to_none: bool = True):
        for group in self.param_groups:
            for parameter in group["params"]:
                if set_to_none:
                    parameter.grad = None
                elif parameter.grad is not None:
                    parameter.grad.zero_()


class TeleportationEngine:
    """Virtual candidate search shared by all supported training workflows."""

    def __init__(self, adapter, criterion, config: dict):
        self.adapter = adapter
        self.criterion = criterion
        self.config = config
        self.layer_policy = str(config.get("layer", "all"))
        self.candidate_count = int(config.get("candidates", 6))
        self.low = float(config.get("low", 0.45))
        self.high = float(config.get("high", 1.55))
        self.seed = int(config.get("seed", 1))
        if self.candidate_count < 2:
            raise ValueError("teleportation.candidates must include identity plus >=1 candidate")
        if not (0.0 < self.low < self.high):
            raise ValueError("Teleportation bounds must satisfy 0 < low < high")

    @staticmethod
    def _capture_rng():
        state = {
            "python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

    @staticmethod
    def _restore_rng(state):
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if torch.cuda.is_available() and "cuda" in state:
            torch.cuda.set_rng_state_all(state["cuda"])

    def _clone_model_optimizer(self, model, optimizer):
        # Copy model weights only. The optimizer view shares untouched state
        # read-only and clones the small set of transformed Q/K momentum buffers.
        model_copy = copy.deepcopy(model)
        optimizer_copy = _CandidateOptimizerView(
            model, model_copy, optimizer, self.adapter, self.layer_policy
        )
        return model_copy, optimizer_copy

    def search(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        batch: Any,
        loss_closure,
        step: int,
    ) -> tuple[bool, dict[str, Any]]:
        self.adapter.validate_criterion(model, self.criterion.name)
        self.adapter.select_pairs(model, self.layer_policy)
        was_training = model.training
        rng_state = self._capture_rng()
        results = []
        candidates = [
            self.adapter.make_candidate(
                model, self.low, self.high, self.seed + int(step), index
            )
            for index in range(self.candidate_count)
        ]
        try:
            for index, candidate in enumerate(candidates):
                self._restore_rng(rng_state)
                candidate_model, candidate_optimizer = self._clone_model_optimizer(model, optimizer)
                candidate_model.train(was_training)
                self.adapter.apply_candidate(
                    candidate_model, candidate, self.layer_policy
                )
                self.adapter.transport_optimizer_state(
                    candidate_model, candidate_optimizer, candidate, self.layer_policy
                )
                if self.criterion.requires_second_order:
                    for module in candidate_model.modules():
                        module_config = getattr(module, "config", None)
                        if module_config is not None and hasattr(module_config, "_attn_implementation"):
                            module_config._attn_implementation = "eager"
                with torch.enable_grad():
                    result = self.criterion.evaluate(
                        model=candidate_model,
                        optimizer=candidate_optimizer,
                        batch=batch,
                        loss_closure=loss_closure,
                        adapter=self.adapter,
                        layer_policy=self.layer_policy,
                    )
                if not math.isfinite(result.score):
                    raise ValueError(f"Criterion {self.criterion.name} returned a non-finite score")
                results.append({
                    "candidate_index": index,
                    "identity": bool(candidate.get("identity", False)),
                    "score": float(result.score),
                    "details": result.details,
                })
                del candidate_model, candidate_optimizer

            if self.criterion.direction == "maximize":
                selected = max(results, key=lambda item: (
                    item["score"], bool(item["identity"]), -item["candidate_index"]
                ))
            else:
                selected = min(results, key=lambda item: (
                    item["score"], not bool(item["identity"]), item["candidate_index"]
                ))
            chosen = candidates[int(selected["candidate_index"])]
            accepted = not bool(chosen.get("identity", False))
            if accepted:
                live_names = {id(p): n for n, p in model.named_parameters()}
                optimizer.teleport_parameter_names = {
                    live_names[id(p)]
                    for p in self.adapter.qk_weight_parameters(model, self.layer_policy)
                }
                self.adapter.apply_candidate(model, chosen, self.layer_policy)
                self.adapter.transport_optimizer_state(model, optimizer, chosen, self.layer_policy)
            identity_result = next(item for item in results if item["identity"])
            return accepted, {
                "criterion": self.criterion.name,
                "direction": self.criterion.direction,
                "accepted": accepted,
                "reason": "selected_non_identity" if accepted else "identity_selected",
                "step": int(step),
                "identity_score": identity_result["score"],
                "selected_score": selected["score"],
                "candidate_index": selected["candidate_index"],
                "candidate_count": len(results),
                "candidate_details": results,
            }
        finally:
            self._restore_rng(rng_state)
            model.train(was_training)
