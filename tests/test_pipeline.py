import pytest

from neural_automata.config import DemoConfig
from neural_automata.demo import run_demo


@pytest.mark.parametrize("mode", ["context", "rule"])
def test_tiny_pipeline(workdir, mode):
    config = DemoConfig(
        mode=mode,
        out_dir=str(workdir / "run"),
        device="cpu",
        length=16,
        rules_limit=8,
        train_steps=2,
        batch_size=2,
        unroll=2,
        hidden=8,
        depth=2,
        eval_steps=3,
        eval_batch=2,
        ensemble=1,
        ensemble_steps=2,
        hybrid_batch=2,
        hybrid_steps=2,
        discovery_steps=2,
        discovery_ic=2,
        discovery_top_k=1,
        plots=False,
    )
    summary = run_demo(config, verbose=False)
    run_dir = workdir / "run"
    assert (run_dir / "atlas.json").exists()
    assert (run_dir / "hybrid.json").exists()
    assert (run_dir / "discovery.json").exists()
    assert (run_dir / "report.html").exists()
    assert summary["counts"]["rules"] == 8
