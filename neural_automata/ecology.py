"""Retrospective paired intervention benchmark for digital organisms."""

from time import perf_counter
from itertools import permutations
from random import Random
import numpy as np
from .habitat import simulate, BASE, OPS
from .evolution import save

FIELDS = ("candidate", "live", "types", "births")
SCALE = np.array([64, 64, 16, 192])


def candidates(seed):
    rng = Random(seed)
    # Matched instructions in different orders, plus substitutions and duplications.
    tapes = {BASE}
    while len(tapes) < 24:
        p = list(BASE)
        i, j = rng.sample(range(len(p)), 2)
        p[i], p[j] = p[j], p[i]
        if rng.random() < 0.4:
            p.insert(rng.randrange(len(p)), rng.choice("HT"))
        tapes.add("".join(p))
    while len(tapes) < 48:
        p = list(rng.choice(sorted(tapes)))
        p[rng.randrange(len(p))] = rng.choice(OPS)
        tapes.add("".join(p))
    result = sorted(tapes)
    rng.shuffle(result)
    return result


def features(tape):
    return [
        1.0,
        *[tape.count(op) for op in OPS],
        *[float(c == op) for c in tape.ljust(8)[:8] for op in OPS],
        *[float(0 <= tape.find(a) < tape.find(b)) for a, b in permutations(OPS, 2)],
    ]


def endpoint(y):
    # The lineage must occupy at least a quarter of the lattice in both worlds.
    return y[:, :, -1, 0].min(axis=1)


def acquire(x, reveal, policy, seed, budget=16, warm=8):
    """Only the reveal callback supplies labels. Held-out cases never enter x."""
    if not 1 <= warm <= budget <= len(x):
        raise ValueError("Invalid query budget")
    rng = np.random.default_rng(seed)
    selected = []
    observed = []
    trace = []
    model = None
    for step in range(budget):
        remaining = np.setdiff1d(np.arange(len(x)), selected)
        if step < warm or policy == "uniform":
            i = step if step < warm else int(rng.choice(remaining))
        else:
            if model is None or policy != "fixed":
                labels = np.stack(observed)
                if policy == "scalar":
                    target = endpoint(labels)
                    labels = np.broadcast_to(
                        target[:, None, None, None], (len(target), 2, 1, 4)
                    )
                model = ensemble(x[selected], labels, seed)
            scores = np.array(
                [endpoint(pred) for pred in forecast(model, x[remaining])]
            )
            bonus = scores.std(0) if policy == "active" else 0
            i = int(remaining[np.argmax(scores.mean(0) + bonus)])
        selected.append(i)
        observed.append(reveal(i))
        value = float(endpoint(observed[-1][None])[0])
        trace.append(dict(index=i, robust_count=value, hit=value >= 16))
    return trace, model


def ensemble(x, y, seed):
    rng = np.random.default_rng(seed)
    weights = []
    for _ in range(12):
        idx = rng.choice(len(x), len(x))
        z = x[idx]
        target = (y[idx] / SCALE).reshape(len(z), -1)
        weights.append(z.T @ np.linalg.solve(z @ z.T + np.eye(len(z)), target))
    return np.stack(weights), y.shape[1:]


def forecast(model, x):
    weights, shape = model
    return (x @ weights).reshape(len(weights), len(x), *shape).clip(0) * SCALE


def trial(seed):
    tapes = candidates(seed)
    x = np.array([features(p) for p in tapes])
    start = perf_counter()
    archive = []
    for tape in tapes:
        archive.append(
            [
                simulate(tape, size=8, seed=seed, steps=320, interval=40, drought=d)[
                    "history"
                ]
                for d in (1.0, 0.25)
            ]
        )
    runtime = perf_counter() - start
    y = np.array(
        [
            [[[row[k] for k in FIELDS] for row in history[1:]] for history in pair]
            for pair in archive
        ]
    )
    arms = {}
    for policy in ("uniform", "fixed", "adaptive", "active"):
        start = perf_counter()
        trace, model = acquire(x[:40], lambda i: y[i], policy, seed)
        stats = dict(
            trace=trace,
            first=next((i + 1 for i, r in enumerate(trace) if r["hit"]), None),
            hits=sum(r["hit"] for r in trace),
            selection_seconds=perf_counter() - start,
        )
        if model:
            predictions = forecast(model, x[40:]).mean(0)
            err = np.abs(predictions - y[40:])
            delta = predictions[:, 1] - predictions[:, 0]
            stats.update(
                mae=err.mean(axis=(0, 1, 2)).tolist(),
                predictions=predictions.tolist(),
                effect_mae=float(
                    np.abs(delta - (y[40:, 1] - y[40:, 0]))[:, :, 0].mean()
                ),
            )
        arms[policy] = stats
    # Replicate every hit, including those missed by all policies, with swapped starts.
    start = perf_counter()
    validation = {}
    for idx in np.flatnonzero(endpoint(y[:40]) >= 16):
        counts = []
        for other in range(3):
            for swap in (False, True):
                first, second = (BASE, tapes[idx]) if swap else (tapes[idx], BASE)

                def final(d):
                    row = simulate(
                        first,
                        opponent=second,
                        size=8,
                        steps=320,
                        interval=320,
                        seed=seed + 10000 + other,
                        drought=d,
                    )["history"][-1]
                    return row["live"] - row["candidate"] if swap else row["candidate"]

                counts.append([final(1.0), final(0.25)])
        validation[str(idx)] = dict(
            counts=counts, passes=sum(min(c) >= 16 for c in counts)
        )
    for arm in arms.values():
        arm["confirmed"] = sum(
            validation[str(r["index"])]["passes"] >= 4 for r in arm["trace"] if r["hit"]
        )
    return dict(
        seed=seed,
        tapes=tapes,
        archive=archive,
        arms=arms,
        seconds=runtime,
        validation=validation,
        validation_seconds=perf_counter() - start,
        available=int((endpoint(y[:40]) >= 16).sum()),
        zero_effect_mae=float(np.abs(y[40:, 1, :, 0] - y[40:, 0, :, 0]).mean()),
    )


def compare_variants(trials):
    pairs = set()
    for item in trials:
        records = item["controls"]["baseline"]["records"]
        for r in records:
            if r["changed"] and r["faithful"]:
                pairs.add((records[r["parent"]]["tape"], r["tape"]))
    results = []
    for parent, variant in sorted(pairs):
        margins = []
        for seed in range(30001, 30005):
            pair = []
            for a, b in ((variant, parent), (parent, variant)):
                end = simulate(
                    a,
                    opponent=b,
                    size=8,
                    steps=320,
                    interval=320,
                    mutation=0,
                    seed=seed,
                )["history"][-1]
                pair.append(2 * end["candidate"] - end["live"])
            margins.append((pair[0] - pair[1]) / 2)
        results.append(
            dict(
                parent=parent,
                variant=variant,
                margins=margins,
                mean_margin=sum(margins) / len(margins),
            )
        )
    return results


def enrich(data):
    start = perf_counter()
    for item in data["trials"]:
        x = np.array([features(p) for p in item["tapes"][:40]])

        def reveal(i):
            return np.array(
                [[[r[k] for k in FIELDS] for r in h[1:]] for h in item["archive"][i]]
            )

        t = perf_counter()
        trace, _ = acquire(x, reveal, "scalar", item["seed"])
        item["arms"]["scalar"] = dict(
            trace=trace,
            hits=sum(r["hit"] for r in trace),
            first=next((i + 1 for i, r in enumerate(trace) if r["hit"]), None),
            selection_seconds=perf_counter() - t,
            confirmed=sum(
                item["validation"][str(r["index"])]["passes"] >= 4
                for r in trace
                if r["hit"]
            ),
        )
    data["variants"] = compare_variants(data["trials"])
    data["additional_seconds"] = perf_counter() - start


def run(out, seeds=(11, 29, 47), steps=800):
    if not seeds or len(set(seeds)) != len(seeds) or steps < 200:
        raise ValueError("Use distinct seeds and at least 200 habitat ticks")
    out.mkdir(exist_ok=True, parents=True)
    trials = []
    for seed in seeds:
        item = trial(seed)
        item["controls"] = {
            name: simulate(steps=steps, seed=seed, record=True, **kwargs)
            for name, kwargs in [
                ("baseline", {}),
                ("no mutation", dict(mutation=0)),
                ("no writing", dict(block_write=True)),
                ("shortage", dict(drought=0.25)),
            ]
        }
        trials.append(item)
    data = dict(steps=steps, fields=FIELDS, trials=trials)
    enrich(data)
    save(out / "ecology.json", data)
    return data
