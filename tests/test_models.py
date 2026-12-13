import torch

from neural_automata.ca import ElementaryCA
from neural_automata.models import ConvSurrogate, RulePool, load_checkpoint, save_checkpoint, train_surrogate


def test_forward_shapes():
    ca = ElementaryCA(length=32)
    model = ConvSurrogate(rule_dim=8, hidden=16, depth=2, kernel=(1, 3))
    states = ca.sample_states(3, torch.device("cpu"), kind="random")
    rules = ca.sample_rules(3, torch.device("cpu"))
    planes = ca.rule_planes(rules, 1, 32)
    assert model(states, planes).shape == states.shape


def test_rule_pool_indices_cpu():
    ca = ElementaryCA(length=16)
    pool = RulePool(ca, torch.tensor([30, 90, 110]))
    sampled = pool.sample(8, torch.device("cpu"))
    assert sampled.shape == (8,)
    assert set(sampled.tolist()).issubset({30, 90, 110})


def test_training_and_checkpoint_roundtrip(workdir):
    ca = ElementaryCA(length=16)
    model = ConvSurrogate(rule_dim=8, hidden=16, depth=2, kernel=(1, 3))
    history = train_surrogate(
        ca,
        model,
        steps=2,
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
    assert "loss" in history
    assert len(history["loss"]) >= 1
    path = workdir / "model.pt"
    save_checkpoint(path, model, ca, {"hello": "world"})
    loaded_model, loaded_ca, payload = load_checkpoint(path, device="cpu")
    assert loaded_ca.config() == ca.config()
    assert payload["extra"]["hello"] == "world"
    states = ca.sample_states(1, torch.device("cpu"), kind="random")
    rules = torch.tensor([30])
    planes = ca.rule_planes(rules, 1, 16)
    assert torch.equal(
        model(states, planes).detach(),
        loaded_model(states, planes).detach(),
    )
