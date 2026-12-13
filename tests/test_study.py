import json

import pytest
import torch

from neural_automata.analysis.coarse import project
from neural_automata.analysis.evidence import forecast, identify
from neural_automata.analysis.study import run_study
from neural_automata.analysis.study_report import write_report
from neural_automata.ca import ElementaryCA, LifeLikeCA
from neural_automata.config import DemoConfig


class Zero(torch.nn.Module):
    def forward(self, x):
        return torch.zeros_like(x[:, :1])


@pytest.mark.parametrize("ca", [ElementaryCA(length=17), LifeLikeCA(size=9)])
def test_certified_learning(ca):
    device = torch.device("cpu")
    torch.manual_seed(18)
    rules = ca.sample_rules(24, device)
    states = ca.sample_states(24, device, "random")
    truth = ca.rollout(states, rules, 10)
    table = identify(ca, truth[:, :2])
    calls = []

    def oracle(ids, x):
        calls.extend(ids.tolist())
        return ca.step(x, rules[ids])

    for budget in [0, 1, ca.rule_dim]:
        calls.clear()
        pred, queries, cert, _ = forecast(
            ca, Zero(), truth[:, :2], table.clone(), 9, "active", budget, oracle
        )
        assert len(calls) == queries.sum()
        assert queries.sum(1).max() <= budget
        assert torch.equal(pred[cert], truth[:, 2:][cert])
        if budget == ca.rule_dim:
            assert cert.all()
            assert torch.equal(pred, truth[:, 2:])


def test_conflicting_observations():
    frames = torch.zeros(1, 2, 1, 1, 8)
    frames[0, 1, 0, 0, 0] = 1
    with pytest.raises(ValueError, match="Conflicting"):
        identify(ElementaryCA(), frames)


def test_no_resurrection():
    ca = ElementaryCA(length=8)
    initial = torch.zeros(1, 1, 1, 1, 8)
    pred, _, cert, _ = forecast(
        ca,
        Zero(),
        initial,
        identify(ca, initial),
        2,
        "random",
        1,
        lambda ids, state: torch.ones_like(state),
        torch.tensor([[False, True]]),
    )
    assert pred[:, 1].all()
    assert not cert.any()


def test_projections_against_simulator():
    for width in (2, 3):
        n = 2 ** (3 * width)
        states = (
            (torch.arange(n)[:, None] >> torch.arange(3 * width).flip(0)) & 1
        ).float()
        ca = ElementaryCA(length=3 * width)
        for rule in (30, 90, 110, 204):
            micro = ca.rollout(states[:, None, None], torch.full((n,), rule), width)

            def blocks(x):
                return x.reshape(n, -1, width).long() @ (
                    2 ** torch.arange(width).flip(0)
                )

            for result in project(rule, width):
                mapping = torch.tensor(list(map(int, result["projection"])))
                before = mapping[blocks(states)].float()[:, None, None]
                after = mapping[blocks(micro[:, -1])][:, 1]
                coarse = ElementaryCA(length=3).step(
                    before, torch.full((n,), result["macro"])
                )
                assert (coarse[:, 0, 0, 1] != after).sum() == result["mismatches"]
                if rule == 204:
                    assert result["macro"] == 204 and not result["mismatches"]


@pytest.mark.parametrize("family", ["eca", "life"])
def test_outputs(tmp_path, family):
    ca = ElementaryCA(length=17) if family == "eca" else LifeLikeCA(size=9)
    rules = torch.arange(4) if family == "eca" else torch.eye(18)[:4]
    run = dict(
        ca=ca,
        model=Zero(),
        device=torch.device("cpu"),
        config=DemoConfig(ca=family, context=3, mode="context"),
        split=dict(train_rules=rules[:1], val_rules=rules[1:2], test_rules=rules[2:]),
    )
    data = run_study(run, tmp_path, steps=3, repeats=2, budgets=[1])
    write_report(data, tmp_path)
    assert len(data["rows"]) == 40
    assert len(data["traces"]) == (4 if family == "eca" else 0)
    assert data["context_calls"] == 8
    assert data["scoring_calls"] == 24
    assert "__DATA__" not in (tmp_path / "index.html").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "study.json").read_text())["rows"] == data["rows"]
    run["split"]["train_rules"] = rules[2:]
    with pytest.raises(ValueError, match="disjoint"):
        run_study(run, tmp_path)
