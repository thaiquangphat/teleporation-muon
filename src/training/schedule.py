from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional


def generate_tele_scheduler(
    tele_batch: int,
    number_of_batch: int,
    tele_opt: int,
    tele_cons: int,
    *,
    seed: Optional[int] = None,
) -> list[bool]:
    """Reproduce the repository's original random/evenly-spaced scheduler.

    Args:
        tele_batch: Number of scheduled teleport attempts in one window.
        number_of_batch: Number of eligible positions in the window.
        tele_opt: 0 randomly places attempts; 1 places consecutive groups
            evenly across the window.
        tele_cons: Maximum number of consecutive attempts in each group.
        seed: Optional local RNG seed. Supplying it avoids perturbing the
            training process's global Python RNG state.
    """
    number_of_batch = int(number_of_batch)
    if number_of_batch < 0:
        raise ValueError("number_of_batch must be non-negative")
    if number_of_batch == 0:
        return []

    tele_batch = min(max(int(tele_batch), 0), number_of_batch)
    tele_cons = max(1, int(tele_cons))
    if tele_opt not in (0, 1):
        raise ValueError("tele_opt must be 0 (random) or 1 (evenly spaced)")

    if tele_opt == 0:
        result = [True] * tele_batch + [False] * (number_of_batch - tele_batch)
        rng = random.Random(seed) if seed is not None else random
        rng.shuffle(result)
        return result

    result = [False] * number_of_batch
    if tele_batch == 0:
        return result

    groups = math.ceil(tele_batch / tele_cons)
    count = 0
    for group_idx in range(groups):
        start = (group_idx * number_of_batch) // groups
        for offset in range(tele_cons):
            index = start + offset
            if index < number_of_batch and count < tele_batch and not result[index]:
                result[index] = True
                count += 1

    # Preserve the original LM scheduler's edge-case completion behavior.
    for index in range(number_of_batch):
        if count >= tele_batch:
            break
        if not result[index]:
            result[index] = True
            count += 1
    return result


@dataclass
class TeleportationSchedule:
    """Legacy-compatible teleportation schedule for vision and LM workflows.

    ``schedule_mode='epoch'`` reproduces the ViT behavior: create a schedule
    across eligible optimizer-update positions in each selected epoch.

    ``schedule_mode='steps'`` reproduces the LM behavior: repeat a schedule of
    length ``tele_interval`` over 1-based global optimizer steps, gated by
    inclusive ``tele_start_step`` / ``tele_limit_step`` bounds.

    ``schedule_mode='periodic'`` is provided as a simpler optional alternative.
    """

    config: dict
    task: str
    eligible_updates_per_epoch: int
    total_steps: int

    def __post_init__(self) -> None:
        cfg = self.config or {}
        self.mode = str(cfg.get("schedule_mode", "epoch" if self.task == "vision" else "steps")).lower()
        if self.mode not in {"epoch", "steps", "periodic"}:
            raise ValueError("teleportation.schedule_mode must be epoch, steps, or periodic")

        self.tele_batch = int(cfg.get("tele_batch", 0))
        self.tele_cons = int(cfg.get("tele_cons", 1))
        self.tele_opt = int(cfg.get("tele_opt", 1))
        self.tele_interval = int(cfg.get("tele_interval", 0))
        self.start_step = int(cfg.get("tele_start_step", cfg.get("start_step", 1)))
        self.limit_step = int(cfg.get("tele_limit_step", cfg.get("limit_step", 0)))
        self.every_n_steps = int(cfg.get("every_n_steps", 1))
        self.seed = int(cfg.get("seed", 1))
        self.enabled = bool(cfg.get("enabled", False))

        epochs_value = cfg.get("tele_epoch_array", cfg.get("epochs", None))
        self.epochs = None if epochs_value is None else {int(value) for value in epochs_value}

        if self.tele_batch < 0:
            raise ValueError("teleportation.tele_batch must be non-negative")
        if self.tele_cons <= 0:
            raise ValueError("teleportation.tele_cons must be positive")
        if self.tele_opt not in (0, 1):
            raise ValueError("teleportation.tele_opt must be 0 or 1")
        if self.start_step < 1 or self.limit_step < 0:
            raise ValueError("teleportation start step must be >=1 and limit step >=0")
        if self.tele_interval < 0:
            raise ValueError("teleportation.tele_interval must be non-negative")
        if self.every_n_steps <= 0:
            raise ValueError("teleportation.every_n_steps must be positive")

        self._step_schedule: list[bool] = []
        if self.mode == "steps":
            window = self.tele_interval or max(1, int(self.total_steps))
            self._step_schedule = generate_tele_scheduler(
                self.tele_batch, window, self.tele_opt, self.tele_cons,
                seed=self.seed,
            )
        elif self.mode == "epoch":
            # The legacy ViT trainer built this schedule once and reused the
            # same batch positions in each selected epoch.
            self._epoch_schedule = generate_tele_scheduler(
                self.tele_batch,
                self.eligible_updates_per_epoch,
                self.tele_opt,
                self.tele_cons,
                seed=self.seed,
            )
            self._current_epoch: Optional[int] = None
        else:
            self._step_schedule = []

    def begin_epoch(self, epoch: int) -> None:
        if self.mode == "epoch":
            # Reuse the same schedule on each configured epoch, matching the
            # original ViT loop's single schedule constructed before training.
            self._current_epoch = int(epoch)

    def should_teleport(self, *, epoch: int, step: int, update_index: int) -> bool:
        """Return whether to search before this 1-based optimizer update."""
        if not self.enabled:
            return False
        if self.mode != "periodic" and self.tele_batch <= 0:
            return False

        if self.mode == "epoch":
            if self._current_epoch != int(epoch):
                self.begin_epoch(epoch)
            if self.epochs is not None and int(epoch) not in self.epochs:
                return False
            index = int(update_index)
            return 0 <= index < len(self._epoch_schedule) and self._epoch_schedule[index]

        if self.mode == "steps":
            current_step = int(step)
            if current_step < self.start_step:
                return False
            if self.limit_step > 0 and current_step > self.limit_step:
                return False
            if not self._step_schedule:
                return False
            return self._step_schedule[(current_step - 1) % len(self._step_schedule)]

        return int(step) % self.every_n_steps == 0
