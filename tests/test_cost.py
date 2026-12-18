import types

import pytest
import torch

from ir_restore import cost
from ir_restore.cost import cost_settings, measure_cost, median_seconds
from ir_restore.degrade import FAMILIES
from ir_restore.models import build_model, count_parameters


def test_the_median_skips_the_warm_up_calls(monkeypatch):
    # three timed calls last 0.3, 0.1 and 0.2 seconds
    readings = iter([0.0, 0.3, 1.0, 1.1, 2.0, 2.2])
    clock = types.SimpleNamespace(perf_counter=lambda: next(readings))
    monkeypatch.setattr(cost, "time", clock)
    calls = []
    seconds = median_seconds(lambda: calls.append(1), repeats=3, warmup=2)
    assert seconds == pytest.approx(0.2)
    assert len(calls) == 5


def test_the_settings_name_what_a_cost_file_depends_on():
    clean = torch.zeros(5, 1, 32, 32)
    settings = cost_settings("cpu", clean, 8, (1, 2))
    assert settings == {
        "device": "cpu",
        "frame_size": 32,
        "batch": 5,
        "base": 8,
        "ks": [1, 2],
        "repeats": 20,
        "warmup": 3,
    }


def test_every_method_gets_parameters_and_milliseconds_per_frame():
    models = {
        "regression": build_model("regression", 8),
        "flow": build_model("flow", 8),
    }
    choice = {family: {"pipeline": "identity"} for family in FAMILIES}
    clean = torch.rand(2, 1, 32, 32)
    settings = cost_settings("cpu", clean, 8, (1, 2)) | {"repeats": 2, "warmup": 1}
    result = measure_cost(models, choice, clean, settings)
    rows = result["rows"]
    assert [(r["method"], r["K"]) for r in rows[:3]] == [
        ("unet_l1", None),
        ("flow", 1),
        ("flow", 2),
    ]
    assert [r["family"] for r in rows[3:]] == list(FAMILIES)
    assert all(r["ms_per_frame"] > 0 for r in rows)
    assert result["settings"]["torch"] == torch.__version__
    unet, flow_one, flow_two = rows[:3]
    assert unet["parameters"] == count_parameters(models["regression"])
    assert flow_one["parameters"] == flow_two["parameters"]
    # the flow model has one more input channel: 8 filters of 3 x 3 weights more
    assert flow_one["parameters"] - unet["parameters"] == 8 * 3 * 3
    assert {r["device"] for r in rows[:3]} == {"cpu"}
    for row in rows[3:]:
        assert (row["device"], row["parameters"], row["pipeline"]) == (
            "cpu",
            None,
            "identity",
        )
