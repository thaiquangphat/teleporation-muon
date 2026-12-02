from __future__ import annotations

from torch import nn

from .base import TeleportAdapter


def _discover_separate_qk_pairs(model: nn.Module, query_names: tuple[str, ...], key_names: tuple[str, ...]):
    pairs = []
    for _name, module in model.named_modules():
        query = next((getattr(module, name, None) for name in query_names
                      if isinstance(getattr(module, name, None), nn.Linear)), None)
        key = next((getattr(module, name, None) for name in key_names
                    if isinstance(getattr(module, name, None), nn.Linear)), None)
        if query is not None and key is not None:
            pairs.append((query, key))
    return pairs


class ViTAdapter(TeleportAdapter):
    architecture = "vit"

    def qk_pairs(self, model: nn.Module):
        return _discover_separate_qk_pairs(model, ("query",), ("key",))

    def geometry(self, model: nn.Module):
        config = model.config
        heads = int(getattr(config, "num_attention_heads", 0))
        hidden = int(getattr(config, "hidden_size", 0))
        if not heads or not hidden or hidden % heads:
            raise ValueError("Unable to infer ViT attention head geometry from model.config")
        rope = "rope" in type(model).__name__.lower() or bool(getattr(model, "uses_rope", False))
        return heads, heads, hidden // heads, rope, "interleaved"


class DINOv2Adapter(ViTAdapter):
    architecture = "dinov2"

    def geometry(self, model: nn.Module):
        config = model.config
        heads = int(getattr(config, "num_attention_heads", 0))
        hidden = int(getattr(config, "hidden_size", 0))
        if not heads or not hidden or hidden % heads:
            raise ValueError("Unable to infer DINOv2 attention head geometry")
        return heads, heads, hidden // heads, False, "interleaved"


class GPT2Adapter(TeleportAdapter):
    architecture = "gpt2"

    def qk_pairs(self, model: nn.Module):
        return _discover_separate_qk_pairs(model, ("query",), ("key",))

    def geometry(self, model: nn.Module):
        config = model.config
        heads = int(getattr(config, "n_head", 0))
        hidden = int(getattr(config, "n_embd", 0))
        if not heads or not hidden or hidden % heads:
            raise ValueError("Unable to infer GPT-2 attention head geometry")
        return heads, heads, hidden // heads, getattr(model, "position_embedding", "") == "rope", "interleaved"


class LlamaAdapter(TeleportAdapter):
    architecture = "llama"

    def qk_pairs(self, model: nn.Module):
        return _discover_separate_qk_pairs(model, ("q_proj",), ("k_proj",))

    def geometry(self, model: nn.Module):
        config = model.config
        q_heads = int(getattr(config, "num_attention_heads", 0))
        kv_heads = int(getattr(config, "num_key_value_heads", q_heads))
        head_dim = int(getattr(config, "head_dim", 0) or (int(config.hidden_size) // q_heads))
        return q_heads, kv_heads, head_dim, True, "half"


class QwenAdapter(LlamaAdapter):
    architecture = "qwen"

    def validate_criterion(self, model: nn.Module, criterion_name: str) -> None:
        super().validate_criterion(model, criterion_name)
        # Qwen3's per-head Q/K normalization is not covered by the current
        # unconstrained scale/rotation symmetry. Fail closed rather than
        # silently applying a non-function-preserving transformation.
        for parent in model.modules():
            if getattr(parent, "q_norm", None) is not None or getattr(parent, "k_norm", None) is not None:
                raise NotImplementedError(
                    "Qwen Q/K normalization requires a separately derived exact symmetry; "
                    "fine-tuning without teleportation remains supported."
                )
