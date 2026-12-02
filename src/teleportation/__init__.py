"""Architecture-independent teleportation primitives."""

from .registry import build_criterion
from .search import TeleportationEngine

__all__ = ["build_criterion", "TeleportationEngine"]
