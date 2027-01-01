import json
import hashlib
import pytest
import numpy as np
from neural_automata.transfer import BASE, PARENT, VARIANTS, transplant, duel, run


def test_background():
    assert [transplant(t) for t in VARIANTS] == ["HAFRWJF", "HAHRWJF"]
    with pytest.raises(ValueError):
        transplant(PARENT)
    assert duel(BASE, BASE, 41000, 1.0) == [0.0] * 8
    assert np.array_equal(
        duel(PARENT, BASE, 41000, 0.25), -np.array(duel(BASE, PARENT, 41000, 0.25))
    )


def test_evidence(workdir):
    from neural_automata.ecology import FIELDS

    pair = [[dict.fromkeys(FIELDS, 1)] * 9] * 2
    src = workdir / "source.json"
    src.write_text(
        json.dumps(
            dict(
                trials=[
                    dict(tapes=[BASE, PARENT, *VARIANTS, "XXXXXXX"], archive=[pair] * 5)
                ]
            )
        )
    )
    d = run(src, workdir, 2)
    assert d["training_pairs"] == 1
    assert len(d["rows"]) == 8 and d["exact_worlds"] == 56
    manifest = json.loads((workdir / "manifest.json").read_text())
    for file, sha in manifest["sha256"].items():
        assert hashlib.sha256((workdir / file).read_bytes()).hexdigest() == sha
