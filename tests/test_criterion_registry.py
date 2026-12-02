from src.teleportation.registry import build_criterion


def test_nuclear_pre_orth_is_default():
    criterion = build_criterion({})
    assert criterion.name == "nuclear_pre_orth"
    assert criterion.direction == "maximize"
    assert criterion.requires_second_order is False


def test_nds_is_optional_and_minimized():
    criterion = build_criterion({"criterion": "nds"})
    assert criterion.name == "nds"
    assert criterion.direction == "minimize"
    assert criterion.requires_second_order is True
