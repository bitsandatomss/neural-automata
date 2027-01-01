"""Paired active discovery with an exact, independently charged pool audit."""

from scipy.ndimage import correlate
from time import perf_counter
import random

import numpy as np
import torch

from .alife import (
    bits,
    simulate,
    inspect_waves,
    rule_name,
    neighbors,
    interventions,
    audit,
    matrix,
    encode,
    REPLICATOR,
    PARITY,
    HIGHLIFE,
    KERNEL,
)
from .evolution import features, save
from .models.life_dynamics import fit, predict, inputs, forecast

POLICIES = ("uniform", "score", "fixed", "adaptive", "active")


def canonical(shape):
    a = matrix(shape)
    return min(encode(np.rot90(b, k)) for b in (a, a.T) for k in range(4))


def design(seed):
    rng = random.Random(seed)
    warm = []
    while len(warm) < 32:
        rule = rule_name(np.array([0] + rng.choices([0, 1], k=17)))
        if rule not in {p[0] for p in warm}:
            warm.append((rule, rng.choice(["###", "##/#.", "###/.#.", REPLICATOR])))
    pool = set()
    # Include single-bit rule mutations and fixed-rule edits of known controls.
    for rule, shape in [
        (PARITY, "##/#."),
        (HIGHLIFE, REPLICATOR),
        ("B2/S", "###"),
        ("B3/S23", "###/.#."),
    ]:
        for j in range(1, 18):
            mask = bits(rule)
            mask[j] ^= 1
            pool.add((rule_name(mask), canonical(shape)))
        variants = sorted({canonical(s) for s in neighbors(shape)})
        for s in rng.sample(variants, min(8, len(variants))):
            pool.add((rule, s))
    for _ in range(80):
        mask = np.array([0] + rng.choices([0, 1], weights=[4, 1], k=17))
        mask[rng.randint(1, 3)] = 1
        pool.add(
            (
                rule_name(mask),
                canonical(rng.choice(["###", "##/#.", "###/.#.", "##/##", "####"])),
            )
        )
    pool = sorted(p for p in pool if p[0] not in {q[0] for q in warm})
    rng.shuffle(pool)
    return warm, pool


def signature(result):
    if not result["period"] or result["compatible"]:
        return None
    # Transform both waves together to avoid counting rotations and reflections.
    orientations = []
    for swap in (False, True):
        for a in (-1, 1):
            for b in (-1, 1):
                orientations.append(
                    tuple(
                        tuple(
                            sorted(
                                (a * y, b * x) if swap else (a * x, b * y)
                                for x, y in result[key]
                            )
                        )
                        for key in ("first", "second")
                    )
                )
    return str((result["period"], min(orientations)))


def observe(pair, horizon):
    rule, shape = pair
    frames = list(simulate(rule, shape, 2 * horizon))
    result = inspect_waves(frames, bits(rule), horizon)
    labels = np.full(18, -1)
    for state, index in frames[1:]:
        labels[index] = state
    movie = np.stack([a for a, _ in frames[1:]])
    return result, (inputs(pair), labels, movie.sum((1, 2))), movie


def scalar(result, horizon):
    return (
        4 * bool(result["period"])
        + bool(result["clean_step"])
        + 0.5 * bool(result["final"])
        + 0.25 * len(set(result["populations"])) / (2 * horizon + 1)
    )


def diagnostics(pred, truth, macro):
    actual = truth.sum((1, 2))
    estimated = pred.sum((1, 2))
    union = np.logical_or(pred, truth).sum()
    return dict(
        exact=bool(np.array_equal(pred, truth)),
        iou=float(np.logical_and(pred, truth).sum() / union if union else 1),
        population_error=float(np.abs(np.log1p(estimated) - np.log1p(actual)).mean()),
        direct_error=float(np.abs(macro - np.log1p(actual)).mean()),
    )


def blind_test(models, holdout, horizon):
    probs, spread, macro = predict(models, holdout)
    errors = []
    for i, pair in enumerate(holdout):
        predicted, risk, movie = forecast(pair[1], probs[i], spread[i], horizon)
        result, _, truth = observe(pair, horizon)
        errors.append(
            dict(
                uncertainty=risk,
                period=result["period"],
                predicted_period=predicted["period"],
                **diagnostics(movie, truth, macro[i]),
            )
        )
    return errors


def search(name, warm, pool, horizon, budget, batch, seed, holdout=()):
    start = perf_counter()
    training = [observe(pair, horizon)[:2] for pair in warm]
    examples = warm.copy()
    rows = []
    found = set()
    remaining = list(range(len(pool)))
    models = None
    train_time = infer_time = 0.0
    while len(rows) < budget:
        rng = random.Random(seed + len(rows))
        rng.shuffle(remaining)
        count = min(batch, budget - len(rows))
        predictions = {}
        t = perf_counter()
        if name == "score":
            x = np.array([features(*p) for p in examples])
            y = np.array([scalar(r, horizon) for r, _ in training])
            coef = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
            train_time += perf_counter() - t
            t = perf_counter()
            remaining.sort(
                key=lambda i: float(np.dot(features(*pool[i]), coef)), reverse=True
            )
        elif name != "uniform":
            if models is None or name != "fixed":
                models = fit([sample for _, sample in training], seed)
                train_time += perf_counter() - t
            t = perf_counter()
            prob, std, macro = predict(models, [pool[i] for i in remaining])
            for j, i in enumerate(remaining):
                result, risk, movie = forecast(pool[i][1], prob[j], std[j], horizon)
                predictions[i] = (result, risk, movie, macro[j])

            def priority(i):
                result, risk, _, _ = predictions[i]
                key = signature(result)
                return (
                    bool(key and key not in found),
                    not result["compatible"],
                    bool(result["clean_step"]),
                    len(set(result["populations"])),
                )

            remaining.sort(key=priority, reverse=True)
            if name == "active":
                # Reserve half the batch for uncertainty, deduplicating predicted events.
                selected = []
                reserved = found.copy()
                for i in remaining:
                    key = signature(predictions[i][0])
                    if key and key in reserved:
                        continue
                    selected.append(i)
                    if key:
                        reserved.add(key)
                    if len(selected) >= (count + 1) // 2:
                        break
                rest = [i for i in remaining if i not in selected]
                rest.sort(key=lambda i: predictions[i][1], reverse=True)
                remaining = selected + rest
        infer_time += perf_counter() - t
        for i in remaining[:count]:
            pair = pool[i]
            exact, sample, truth = observe(pair, horizon)
            key = signature(exact)
            if key:
                found.add(key)
            row = dict(
                index=i,
                period=exact["period"],
                signature=key,
                distinct=len(found),
                calls=len(warm) + len(rows) + 1,
                control=exact["compatible"],
            )
            if predictions:
                result, risk, movie, direct = predictions[i]
                row.update(
                    predicted_period=result["period"],
                    predicted_signature=signature(result),
                    uncertainty=risk,
                    **diagnostics(movie, truth, direct),
                )
            rows.append(row)
            examples.append(pair)
            training.append((exact, sample))
        remaining = remaining[count:]
    seconds = perf_counter() - start
    check_start = perf_counter()
    # Evaluate the last deployed model. No holdout labels enter training or ranking.
    blind = blind_test(models, holdout, horizon) if models and holdout else []
    return dict(
        rows=rows,
        seconds=seconds,
        train_seconds=train_time,
        blind=blind,
        blind_seconds=perf_counter() - check_start,
        inference_seconds=infer_time,
        calls=len(examples),
        steps=2 * horizon * len(examples),
    )


def damage(rule, shape, period):
    """Delete one live cell halfway to the first wave. Test exact recovery at 2T."""
    t = max(1, period // 2)
    frames = list(simulate(rule, shape, 2 * period))
    initial = frames[t][0]
    lut = bits(rule)
    recovered = 0
    for y, x in np.argwhere(initial):
        state = initial.copy()
        state[y, x] = 0
        for _ in range(2 * period - t):
            state = lut[correlate(state, KERNEL, mode="constant")]
        recovered += int(np.array_equal(state, frames[-1][0]))
    return dict(
        at=t,
        recovered=recovered,
        total=int(initial.sum()),
        steps=2 * period + int(initial.sum()) * (2 * period - t),
    )


def run(out, seeds=(11, 29, 47), budget=32, batch=8, horizon=12):
    if min(batch, horizon, budget) < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct seeds and positive budgets, batch and horizon")
    out.mkdir(parents=True, exist_ok=True)
    trials = []
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for seed in seeds:
            warm, pool = design(seed)
            if budget > len(pool):
                raise ValueError("Budget exceeds candidate pool")
            holdout = [
                p
                for p in design(seed + 100000)[0]
                if p[0] not in {q[0] for q in warm + pool}
            ][:16]
            arms = {
                name: search(name, warm, pool, horizon, budget, batch, seed, holdout)
                for name in POLICIES
            }
            arms["uniform_all"] = search(
                "uniform",
                [],
                pool,
                horizon,
                min(budget + len(warm), len(pool)),
                batch,
                seed,
            )
            start = perf_counter()
            truth = [observe(pair, horizon)[0] for pair in pool]
            seconds = perf_counter() - start
            for arm in arms.values():
                for row in arm["rows"]:
                    assert row["signature"] == signature(truth[row["index"]])
            targets = {}
            for i, result in enumerate(truth):
                key = signature(result)
                if key:
                    targets.setdefault(key, i)
            checks = []
            check_start = perf_counter()
            for i in targets.values():
                rule, pattern = pool[i]
                checks.append(
                    dict(
                        index=i,
                        damage=damage(rule, pattern, truth[i]["period"]),
                        **audit(rule, pattern, horizon),
                        **interventions(dict(rule=rule, pattern=pattern, **truth[i])),
                    )
                )
            trials.append(
                dict(
                    seed=seed,
                    warm=warm,
                    pool=pool,
                    holdout=holdout,
                    arms=arms,
                    truth=truth,
                    check_seconds=perf_counter() - check_start,
                    audit_seconds=seconds,
                    checks=checks,
                )
            )
    finally:
        torch.set_num_threads(old)
    data = dict(horizon=horizon, batch=batch, budget=budget, trials=trials)
    save(out / "benchmark.json", data)
    return data
