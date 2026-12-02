from .base import TeleportAdapter
from .standard import DINOv2Adapter, GPT2Adapter, LlamaAdapter, QwenAdapter, ViTAdapter


def build_adapter(architecture: str) -> TeleportAdapter:
    name = architecture.lower().replace("-", "_")
    if name in {"vit", "deit"}:
        return ViTAdapter()
    if name in {"dinov2", "dino_v2"}:
        return DINOv2Adapter()
    if name in {"gpt2", "gpt_2", "gpt2_custom", "custom_gpt2"}:
        return GPT2Adapter()
    if name in {"llama", "llama3", "llama_3", "llama_3_1"}:
        return LlamaAdapter()
    if name in {"qwen", "qwen3", "qwen_3"}:
        return QwenAdapter()
    raise ValueError(f"No teleportation adapter is registered for architecture {architecture!r}")


__all__ = ["TeleportAdapter", "build_adapter", "ViTAdapter", "DINOv2Adapter", "GPT2Adapter", "LlamaAdapter", "QwenAdapter"]
