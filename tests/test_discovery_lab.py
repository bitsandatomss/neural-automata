import numpy as np
import pytest

from neural_automata.alife import HIGHLIFE, PARITY, REPLICATOR, bits, evaluate
from neural_automata.discovery_lab import (
    canonical,
    design,
    observe,
    run,
    signature,
    damage,
)
from neural_automata.models.life_dynamics import forecast
from neural_automata.analysis.discovery_report import report


@pytest.mark.parametrize(
    "rule,shape",
    [(HIGHLIFE, REPLICATOR), (PARITY, "##/#."), ("B1/S", "###"), ("B3/S23", "###")],
)
def test_model_can_replay_known_transitions(rule, shape):
    result, (_, labels, _), truth = observe((rule, shape), 12)
    predicted, _, movie = forecast(shape, bits(rule), np.zeros(18), 12)
    assert np.array_equal(truth, movie)
    assert predicted == result == evaluate(rule, shape, 12)
    assert np.all(labels[labels >= 0] == bits(rule)[labels >= 0])
    assert bool(signature(result)) == (rule == "B1/S")


def test_geometry_and_damage():
    assert canonical("###") == canonical("#/#/#")
    a = evaluate("B1/S", "###", 4)
    b = evaluate("B1/S8", "#/#/#", 4)
    assert signature(a) == signature(b)
    assert damage("B1/S", "###", 2)["total"] == 6
    warm, pool = design(11)
    assert not {r for r, _ in warm} & {r for r, _ in pool}


def test_accounting(workdir):
    data = run(workdir, seeds=[9], budget=3, batch=2, horizon=2)
    report(data, workdir)
    trial = data["trials"][0]
    assert not {r for r, _ in trial["holdout"]} & {
        r for r, _ in trial["warm"] + trial["pool"]
    }
    for name, a in trial["arms"].items():
        assert a["calls"] == 35 and a["steps"] == 140
        assert len(set(r["index"] for r in a["rows"])) == (
            35 if name == "uniform_all" else 3
        )
        for row in a["rows"]:
            assert row["signature"] == signature(trial["truth"][row["index"]])
    assert len(trial["arms"]["active"]["blind"]) == 16
    assert (workdir / "report.md").is_file()
