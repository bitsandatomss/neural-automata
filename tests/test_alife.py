import json

import pytest
import torch

from neural_automata.alife import (
    HIGHLIFE,
    PARITY,
    REPLICATOR,
    evaluate,
    copies,
    simulate,
    interventions,
    bits,
    audit,
)
from neural_automata.ca import LifeLikeCA
from neural_automata.evolution import evolve, initial, generation
from neural_automata.analysis.evolution_report import write_report
from neural_automata.passage import passage


def test_serial_passage():
    descendants = passage(PARITY, "##/#.", 8, 4, 6, 1.0, 11)
    assert descendants["history"][-1]["depth"] == 4
    seen = set()
    for r in descendants["individuals"][1:]:
        key = (r["parent"], tuple(r["offset"]))
        assert key not in seen
        seen.add(key)
        assert r["pattern"] != descendants["individuals"][r["parent"]]["pattern"]
    stable = passage(HIGHLIFE, REPLICATOR, 12, 4, 8, 0, 11)
    assert [h["size"] for h in stable["history"]] == [1, 2, 4, 8, 8]
    assert stable["evaluations"] == 1
    extinct = passage("B3/S23", "###", 4, 10, 3, 0.5, 7)
    assert extinct["history"][-1]["births"] == 0


def test_reference_and_ablations():
    result = evaluate(HIGHLIFE, REPLICATOR, 12)
    assert result["period"] == 12
    assert result["first"] == [[-2, -2], [2, 2]]
    assert result["second"] == [[-4, -4], [4, 4]]
    assert not evaluate(HIGHLIFE, REPLICATOR, 11)["period"]
    effects = interventions(dict(rule=HIGHLIFE, pattern=REPLICATOR, **result))
    assert len(effects["later"]) == 2
    assert all(len(x["lost"]) == 1 for x in effects["ablations"])


@pytest.mark.parametrize(
    "rule,pattern", [(HIGHLIFE, REPLICATOR), (PARITY, "##/#."), ("B2/S", "###")]
)
def test_independent_engine(rule, pattern):
    ca = LifeLikeCA()
    frames = list(simulate(rule, pattern, 14))
    start = torch.tensor(frames[0][0]).float()[None, None]
    exact = ca.rollout(start, torch.tensor(bits(rule))[None], 14)
    for t, (a, _) in enumerate(frames):
        assert torch.equal(exact[0, t, 0], torch.from_numpy(a))


def test_reject_growth_and_still_life():
    seed = {(0, i) for i in range(3)}

    def shifted(by):
        return {(by, i) for i in range(3)}

    assert not copies(seed, seed | shifted(5))
    assert not copies(seed, shifted(4) | shifted(5))
    assert not copies(seed, shifted(4) | shifted(8) | {(14, 1)})
    assert copies(seed, shifted(4) | shifted(8)) == [[4, 0], [8, 0]]
    for pattern in ("##/##", "###", ".#./..#/###"):
        assert not evaluate("B3/S23", pattern, 12)["period"]
    with pytest.raises(ValueError):
        evaluate("B0/S2", "###", 4)
    with pytest.raises(ValueError):
        evaluate(PARITY, "##..#", 4)


def test_mutant_inheritance():
    report = audit(PARITY, "##/#.", 8)
    assert report["viable"] == len(report["edits"]) > 0
    assert all(r["pattern"] != report["pattern"] for r in report["edits"])


def test_archive_ids_and_replay(workdir):
    settings = dict(batch=4, horizon=4, seed=7)
    state = initial(settings)
    assert list(state["archive"].values()) == list(range(5))
    generation(state, True)
    generation(state, True)
    evolve(workdir, 1, **settings)
    with pytest.raises(FileExistsError):
        evolve(workdir, 1, **settings)
    data, audits = evolve(workdir, 1, resume=True)
    assert data["guided"] == state
    for run in data.values():
        assert len(run["rows"]) == 13
        for key, idx in run["archive"].items():
            assert run["rows"][idx]["niche"] == key
        for row in run["rows"][5:]:
            parent = run["rows"][row["parent"]]
            assert parent["generation"] < row["generation"]
            assert (parent["pattern"] == row["pattern"]) != (
                parent["rule"] == row["rule"]
            )
    write_report(data, audits, workdir)
    assert json.loads((workdir / "evolution.json").read_text()) == data
    assert "__DATA__" not in (workdir / "index.html").read_text(encoding="utf-8")
