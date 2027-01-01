import numpy as np
import pytest

from neural_automata.recovery import allocate, experiment, hypotheses
from neural_automata.alife import HIGHLIFE, REPLICATOR


def test_query_budget():
    predictions = np.array([[0, 0, 1, 1], [0, 0, 0, 1], [1, 1, 1, 1]], dtype=bool)
    seen = []

    def oracle(i):
        seen.append(i)
        return predictions[i, 2]

    _, prior = allocate(predictions, oracle, 0)
    assert not seen and prior.tolist() == [0.5, 0.25, 1.0]
    log, p = allocate(predictions, oracle, 1)
    assert seen == [0] and log[-1]["unresolved"] == 1
    assert p.tolist() == [1.0, 0.5, 1.0]
    _, p = allocate(predictions, oracle, 2)
    assert p.tolist() == [1.0, 0.0, 1.0]


def test_reject_conflicting_evidence():
    with pytest.raises(ValueError, match="Inconsistent"):
        hypotheses([np.zeros((3, 3)), np.ones((3, 3))])


def test_highlife_recovery():
    record = experiment(HIGHLIFE, REPLICATOR, 12, 4)
    assert record["missing"] == [8, 17]
    assert sum(a["reunion"] >= 0 for a in record["rows"]) == 27
    assert len(record["log"]) <= 5
    assert record["log"][-1]["unresolved"] == 0
    assert all(r["posterior"] == int(r["reunion"] >= 0) for r in record["rows"])


def test_query_resolves_multiple_deletions():
    r = experiment("B267/S235678", "###/.#.", 4, 1)
    assert [entry["unresolved"] for entry in r["log"]] == [4, 0]
    assert r["query_steps"] > 0
