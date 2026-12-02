from src.training.schedule import TeleportationSchedule, generate_tele_scheduler


def _runs(values):
    runs = []
    current = 0
    for value in values:
        if value:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return runs


def test_lm_reference_schedule_has_128_attempts_in_eight_groups_of_16():
    schedule = generate_tele_scheduler(
        tele_batch=128, number_of_batch=500, tele_opt=1, tele_cons=16, seed=11
    )
    assert sum(schedule) == 128
    assert _runs(schedule) == [16] * 8


def test_random_mode_preserves_requested_attempt_count():
    schedule = generate_tele_scheduler(
        tele_batch=7, number_of_batch=31, tele_opt=0, tele_cons=3, seed=11
    )
    assert len(schedule) == 31
    assert sum(schedule) == 7


def test_step_schedule_respects_inclusive_start_and_limit_steps():
    schedule = TeleportationSchedule(
        {
            "enabled": True,
            "schedule_mode": "steps",
            "tele_batch": 3,
            "tele_cons": 3,
            "tele_opt": 1,
            "tele_interval": 8,
            "tele_start_step": 9,
            "tele_limit_step": 16,
        },
        task="language",
        eligible_updates_per_epoch=20,
        total_steps=32,
    )
    assert not schedule.should_teleport(epoch=1, step=8, update_index=7)
    assert [schedule.should_teleport(epoch=1, step=s, update_index=s - 1) for s in range(9, 17)] == [
        True, True, True, False, False, False, False, False
    ]
    assert not schedule.should_teleport(epoch=1, step=17, update_index=16)


def test_epoch_schedule_obeys_selected_epochs():
    schedule = TeleportationSchedule(
        {
            "enabled": True,
            "schedule_mode": "epoch",
            "tele_batch": 2,
            "tele_cons": 2,
            "tele_opt": 1,
            "tele_epoch_array": [1, 3],
        },
        task="vision",
        eligible_updates_per_epoch=5,
        total_steps=15,
    )
    schedule.begin_epoch(1)
    assert sum(schedule.should_teleport(epoch=1, step=i + 1, update_index=i) for i in range(5)) == 2
    schedule.begin_epoch(2)
    assert sum(schedule.should_teleport(epoch=2, step=i + 1, update_index=i) for i in range(5)) == 0
    schedule.begin_epoch(3)
    assert sum(schedule.should_teleport(epoch=3, step=i + 1, update_index=i) for i in range(5)) == 2


def test_periodic_mode_remains_available_without_tele_batch():
    schedule = TeleportationSchedule(
        {"enabled": True, "schedule_mode": "periodic", "every_n_steps": 4},
        task="language",
        eligible_updates_per_epoch=10,
        total_steps=10,
    )
    assert [schedule.should_teleport(epoch=1, step=s, update_index=s - 1) for s in range(1, 9)] == [
        False, False, False, True, False, False, False, True
    ]
