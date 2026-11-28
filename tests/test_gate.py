import pytest

from src.gate import gate_decision, select_champion

RULES = {"max_acc_drop_pts": 1.0, "min_size_ratio": 2.0, "min_speedup": 2.0}
REF = {"variant": "ref", "accuracy": 0.80, "gzip_bytes": 1000, "latency_ms_median": 2.0}


def row(name, acc, size, lat):
    return {"variant": name, "accuracy": acc, "gzip_bytes": size, "latency_ms_median": lat}


def test_passes_on_size_only():
    d = gate_decision(row("a", 0.795, 250, 2.2), REF, RULES)
    assert d["gate_passed"] and d["passed_on"] == "size"
    assert d["size_ratio"] == pytest.approx(4.0)
    assert d["acc_drop_pts"] == pytest.approx(0.5)


def test_passes_on_speed_only():
    d = gate_decision(row("a", 0.80, 900, 0.9), REF, RULES)
    assert d["gate_passed"] and d["passed_on"] == "speed"


def test_fails_on_accuracy_even_when_much_smaller():
    d = gate_decision(row("a", 0.785, 100, 1.0), REF, RULES)
    assert not d["gate_passed"]
    assert "accuracy drop" in d["gate_reasons"]


def test_accuracy_threshold_is_strict():
    d = gate_decision(row("a", 0.79, 100, 1.0), REF, RULES)
    assert d["acc_drop_pts"] == pytest.approx(1.0)
    assert not d["gate_passed"]


def test_fails_when_neither_size_nor_speed_improves_enough():
    d = gate_decision(row("a", 0.80, 600, 1.5), REF, RULES)
    assert not d["gate_passed"]
    assert "size ratio" in d["gate_reasons"]


def test_accuracy_gain_counts_as_no_drop():
    d = gate_decision(row("a", 0.81, 400, 2.0), REF, RULES)
    assert d["acc_drop_pts"] < 0 and d["gate_passed"]


def test_reference_never_passes():
    d = gate_decision(REF, REF, RULES)
    assert not d["gate_passed"]


def test_champion_is_smallest_passing_then_most_accurate():
    rows = [
        {**row("big", 0.80, 500, 2.0), "gate_passed": True},
        {**row("small_lo", 0.795, 200, 2.0), "gate_passed": True},
        {**row("small_hi", 0.799, 200, 2.0), "gate_passed": True},
        {**row("tiny_fail", 0.70, 50, 1.0), "gate_passed": False},
        {**row("ref", 0.80, 10, 1.0), "gate_passed": True, "is_reference": True},
    ]
    assert select_champion(rows)["variant"] == "small_hi"


def test_no_champion_when_nothing_passes():
    assert select_champion([{**row("a", 0.5, 10, 1.0), "gate_passed": False}]) is None
