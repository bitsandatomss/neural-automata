import numpy as np
import pytest

from neural_automata.habitat import BASE, Habitat, simulate
from neural_automata.ecology import acquire, candidates, features


def test_instruction_copy():
    h = Habitat(size=4, regen=1, mutation=0)
    h.spawn(3, BASE)
    for _ in range(42):
        h.tick()
        assert len(h.live) == 1
    assert h.writes == 7
    h.tick()
    assert h.live[0].tape == BASE
    assert h.live[0].pc == 0
    assert h.records[0]["faithful"] == 1
    assert h.records[1]["parent"] == 0


def test_occupation_and_inheritance():
    h = Habitat(size=6, seed=12, mutation=0.1)
    h.spawn(3, BASE)
    for _ in range(500):
        h.tick()
        assert not (h.claims.keys() & h.live.keys())
        assert h.claims == {
            a.target: a.id for a in h.live.values() if a.target is not None
        }
        assert all(len(a.buffer) <= len(a.tape) for a in h.live.values())
    for r in h.records[1:]:
        p = h.records[r["parent"]]
        assert p["born"] < r["born"]
        assert r["depth"] == p["depth"] + 1
        assert r["changed"] == (r["tape"] != p["tape"])


def test_controls():
    run = simulate(steps=250, mutation=0)
    assert run == simulate(steps=250, mutation=0)
    assert run["history"][-1]["births"] > 0
    assert all(not a["changed"] for a in run["records"])
    blocked = simulate(steps=200, block_write=True)
    assert len(blocked["records"]) == 4
    assert blocked["history"][-1]["live"] == 0
    assert simulate(steps=99, drought=0) == simulate(steps=99)


@pytest.mark.parametrize("policy", ["fixed", "uniform", "adaptive", "active", "scalar"])
def test_no_repeated_queries(policy):
    tapes = candidates(1)
    assert len(set(tapes)) == 48
    x = np.array([features(t) for t in tapes[:40]])
    seen = []

    def reveal(i):
        assert i not in seen and 0 <= i < 40
        seen.append(i)
        return np.full((2, 8, 4), i)

    log, _ = acquire(x, reveal, policy, 42)
    assert seen == [r["index"] for r in log]
    assert len(seen) == 16
    assert seen[:8] == list(range(8))
    assert all(r["hit"] == (r["index"] >= 16) for r in log)
