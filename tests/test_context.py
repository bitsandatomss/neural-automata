import torch

from neural_automata.ca import ElementaryCA
from neural_automata.context import (
    build_context_atlas,
    context_discovery_experiment,
    context_evaluate_hybrid,
    context_hybrid_rollout,
    context_metrics,
    context_rollout,
    context_teacher_forced,
    train_context_surrogate,
)
from neural_automata.models import ConvSurrogate


def test_context_rollout_and_metrics():
    ca = ElementaryCA(length=32)
    context = 3
    steps = 5
    model = ConvSurrogate(rule_dim=0, hidden=8, depth=2, kernel=(1, 3), in_channels=context)
    with torch.no_grad():
        states = ca.sample_states(2, torch.device("cpu"), kind="mixed")
        rules = torch.tensor([30, 30])
        trajectory = ca.rollout(states, rules, context + steps - 1)
    predicted = context_rollout(model, trajectory[:, :context], steps)
    assert predicted.shape == (2, steps, 1, 1, 32)
    tf = context_teacher_forced(model, trajectory, context)
    assert 0.0 <= tf <= 1.0
    metrics = context_metrics(model, trajectory, context)
    assert "teacher_forced_accuracy" in metrics
    assert len(metrics["cell_accuracy_curve"]) == steps + 1


def test_context_training_smoke():
    ca = ElementaryCA(length=16)
    context = 2
    model = ConvSurrogate(rule_dim=0, hidden=8, depth=2, kernel=(1, 3), in_channels=context)
    history = train_context_surrogate(
        ca,
        model,
        steps=2,
        context=context,
        batch_size=4,
        unroll=2,
        device="cpu",
        train_rules=torch.tensor([30, 90, 110]),
        val_rules=torch.tensor([30, 90, 110]),
        val_batch=2,
        val_steps=3,
        eval_every=2,
        log_every=1,
        seed=0,
        verbose=False,
    )
    assert history["val"]
    assert history["val"][-1]["step"] == 2
    assert 0.0 <= history["val"][-1]["teacher_forced_accuracy"] <= 1.0


def test_context_hybrid_all_exact():
    ca = ElementaryCA(length=16)
    context = 2
    steps = 3
    batch = 2
    model = ConvSurrogate(rule_dim=0, hidden=8, depth=2, kernel=(1, 3), in_channels=context)
    with torch.no_grad():
        states = ca.sample_states(batch, torch.device("cpu"), kind="mixed")
        rules = torch.tensor([30, 90])
        trajectory = ca.rollout(states, rules, context + steps - 1)
    estimate, truth, stats = context_hybrid_rollout(
        [model],
        ca,
        trajectory[:, :context],
        rules,
        steps,
        strategy="threshold",
        threshold=-1.0,
    )
    assert torch.equal(estimate, truth)
    assert stats["exact_calls"] == batch * steps
    assert stats["exact_fraction"] == 1.0


def test_context_evaluate_hybrid_schema():
    ca = ElementaryCA(length=16)
    context = 2
    steps = 3
    model = ConvSurrogate(rule_dim=0, hidden=8, depth=2, kernel=(1, 3), in_channels=context)
    with torch.no_grad():
        states = ca.sample_states(2, torch.device("cpu"), kind="mixed")
        rules = torch.tensor([30, 90])
    result = context_evaluate_hybrid(
        [model],
        ca,
        states,
        rules,
        context,
        steps,
        device="cpu",
    )
    assert result["exact"]["rollout_completion"] == 1.0
    assert "threshold_curve" in result
    assert "surrogate" in result


def test_context_atlas_and_discovery_smoke(workdir):
    ca = ElementaryCA(length=16)
    context = 2
    steps = 2
    model = ConvSurrogate(rule_dim=0, hidden=8, depth=2, kernel=(1, 3), in_channels=context)
    rules = torch.tensor([30, 90, 110])
    split_ids = torch.tensor([0, 1, 2])
    atlas = build_context_atlas(
        model,
        ca,
        rules,
        context=context,
        steps=steps,
        n_eval=2,
        device="cpu",
        out_dir=workdir,
        split_ids=split_ids,
        seed=0,
        verbose=False,
    )
    assert len(atlas["rows"]) == 3
    assert (workdir / "atlas.json").exists()
    discovery = context_discovery_experiment(
        model,
        ca,
        rules,
        context=context,
        steps=steps,
        n_ic=2,
        device="cpu",
        top_k=1,
        seed=0,
        n_random_trials=10,
    )
    assert discovery["top_k"] == 1
    assert discovery["oracle_calls_surrogate_guided"] == 1
