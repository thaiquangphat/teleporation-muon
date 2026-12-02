from __future__ import annotations

from .criteria import NDSCriterion, NuclearPreOrthCriterion


def build_criterion(config: dict):
    """Build a criterion from ``teleportation.criterion`` configuration."""
    name = str(config.get("criterion", "nuclear_pre_orth")).lower()
    if name in {"nuclear", "nuclear_pre_orth", "csd_nuclear"}:
        return NuclearPreOrthCriterion(score_scope=str(config.get("score_scope", "all_muon")))
    if name == "nds":
        return NDSCriterion()
    raise ValueError(
        f"Unknown teleportation criterion {name!r}; choose nuclear_pre_orth or nds"
    )
