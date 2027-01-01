"""Counterfactual prediction under a hidden stationary outer-totalistic rule."""

from itertools import product
from time import perf_counter
import random

import numpy as np
from scipy.ndimage import correlate

from .alife import HIGHLIFE, KERNEL, PARITY, REPLICATOR, bits, simulate
from .evolution import save


def hypotheses(frames, extra=()):
    table = np.full(18, -1, dtype=int)
    table[0] = 0
    for state, nxt in [*zip(frames, frames[1:]), *extra]:
        if state.shape != nxt.shape or not all(
            np.all((a == 0) | (a == 1)) for a in (state, nxt)
        ):
            raise ValueError("Expected matching binary frames")
        index = correlate(state.astype(np.uint8), KERNEL, mode="constant")
        for i in np.unique(index):
            values = np.unique(nxt[index == i])
            if len(values) != 1 or table[i] not in (-1, values[0]):
                raise ValueError("Inconsistent observations")
            table[i] = values[0]
    missing = np.flatnonzero(table < 0)
    if len(missing) > 6:
        raise OverflowError("Too many unobserved transitions for enumeration")
    tables = np.tile(table, (2 ** len(missing), 1))
    tables[:, missing] = list(product((0, 1), repeat=len(missing)))
    return tables.astype(np.uint8), missing.tolist()


def predict_edits(frames, tables, period):
    """For each deletion and rule, predict first reunion time or -1."""
    cases = []
    outcomes = []
    for t in range(period):
        state = frames[t]
        y, x = np.where(state)
        cases.extend((t, int(i), int(j)) for i, j in zip(y, x))
        result = np.full((len(y), len(tables)), -1, dtype=np.int16)
        # Independent batches. No spatial convolution between different edits.
        for col, table in enumerate(tables):
            damaged = np.repeat(state[None], len(y), axis=0)
            damaged[np.arange(len(y)), y, x] = 0
            ids = np.arange(len(y))
            for step in range(t + 1, len(frames)):
                damaged = table[correlate(damaged, KERNEL[None], mode="constant")]
                back = (damaged == frames[step]).all(axis=(1, 2))
                result[ids[back], col] = step
                ids = ids[~back]
                if not len(ids):
                    break
                damaged = damaged[~back]
        outcomes.append(result)
    return cases, np.concatenate(outcomes)


def exact_edit(frames, rule, case):
    t, y, x = case
    grid = frames[t].copy()
    grid[y, x] = 0
    lut = bits(rule)
    # Independent neighbour implementation with an explicit dead boundary.
    for step in range(t + 1, len(frames)):
        a = np.pad(grid, 1)
        h, w = grid.shape
        count = sum(a[i : i + h, j : j + w] for i in range(3) for j in range(3))
        grid = lut[count + 8 * grid]
        if np.array_equal(grid, frames[step]):
            return step
    return -1


def allocate(predictions, oracle, budget, seed=None):
    """Only the callback can reveal the actual binary recovery label."""
    valid = np.arange(predictions.shape[1])
    log = []
    rng = random.Random(seed)
    for _ in range(budget + 1):
        probability = predictions[:, valid].mean(axis=1)
        uncertain = np.flatnonzero((probability > 0) & (probability < 1))
        log.append(dict(remaining=len(valid), unresolved=len(uncertain)))
        if not len(uncertain) or len(log) > budget:
            break
        i = (
            int(np.argmin(abs(probability - 0.5)))
            if seed is None
            else int(rng.choice(uncertain))
        )
        value = bool(oracle(i))
        log[-1].update(index=i, recovered=value)
        valid = valid[predictions[i, valid] == value]
        if not len(valid):
            raise ValueError("No rule agrees with intervention")
    return log, probability


def experiment(rule, shape, period, budget):
    start = perf_counter()
    frames = [a for a, _ in simulate(rule, shape, 2 * period)]
    calibration = 0
    try:
        tables, missing = hypotheses(frames)
    except OverflowError:
        probe = np.pad(
            np.random.default_rng(42).integers(2, size=(16, 16), dtype=np.uint8), 2
        )
        response = bits(rule)[correlate(probe, KERNEL, mode="constant")]
        tables, missing = hypotheses(frames, [(probe, response)])
        calibration = 1
    cases, reunion = predict_edits(frames, tables, period)
    predictions = reunion >= 0

    def oracle(i):
        return exact_edit(frames, rule, cases[i]) >= 0

    log, prob = allocate(predictions, oracle, budget)
    elapsed = perf_counter() - start
    start = perf_counter()
    actual = np.array([exact_edit(frames, rule, c) for c in cases])
    audit_seconds = perf_counter() - start
    certified = (prob == 0) | (prob == 1)
    if not np.array_equal(prob[certified], actual[certified] >= 0):
        raise AssertionError("Incorrect recovery certificate")
    random_logs = [
        allocate(predictions, lambda i: actual[i] >= 0, budget, s)[0] for s in range(32)
    ]
    prior = predictions.mean(axis=1)
    rows = []
    for i, (t, y, x) in enumerate(cases):
        rows.append(
            dict(
                time=t,
                y=y - 2 * period - 1,
                x=x - 2 * period - 1,
                prior=float(prior[i]),
                posterior=float(prob[i]),
                reunion=int(actual[i]),
            )
        )
    return dict(
        rule=rule,
        shape=shape,
        period=period,
        missing=missing,
        log=log,
        random_replays=random_logs,
        rows=rows,
        seconds=elapsed,
        audit_seconds=audit_seconds,
        audit_steps=sum(
            (r["reunion"] if r["reunion"] >= 0 else 2 * period) - r["time"]
            for r in rows
        ),
        context_steps=2 * period + calibration,
        calibration_steps=calibration,
        query_steps=sum(
            (actual[q["index"]].item() if actual[q["index"]] >= 0 else 2 * period)
            - cases[q["index"]][0]
            for q in log
            if "index" in q
        ),
    )


def run(out, budget=4):
    if budget < 0:
        raise ValueError("Budget must be nonnegative")
    out.mkdir(parents=True, exist_ok=True)
    records = [
        experiment(*args, budget)
        for args in [
            (HIGHLIFE, REPLICATOR, 12),
            (PARITY, "##/#.", 4),
            ("B1/S", "###", 2),
            ("B3/S23", "##/##", 4),
            ("B267/S235678", "###/.#.", 4),
        ]
    ]
    save(out / "recovery.json", dict(budget=budget, records=records))
    lines = [
        "# Recovery after a single deletion",
        "",
        "The final rule is a deliberately selected uncertainty stress test. It is excluded from the four reference controls.",
        "",
        "A case recovers when the entire grid rejoins the intact trajectory by 2T. Coordinates are relative to the seed’s top left. The validation column counts all deletions, including queried cases.",
        "",
        "Observation counts include one random calibration step for systems with over six unobserved entries after watching the intact run.",
        "",
        "| Rule | Observed steps | Possible rules | Initially unresolved | Queries | Still unresolved | Recovered in validation |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        log = r["log"]
        rows = r["rows"]
        lines.append(
            f"| {r['rule']} | {r['context_steps']} | {log[0]['remaining']} | {log[0]['unresolved']} | {len(log) - 1} | {log[-1]['unresolved']} | {sum(a['reunion'] >= 0 for a in rows)}/{len(rows)} |"
        )
    for r in records:
        lines += [
            "",
            f"## {r['rule']} with `{r['shape']}`",
            "",
            f"Prediction and queries took {r['seconds']:.3f} s, including {r['query_steps']} exact intervention steps. The exhaustive audit took {r['audit_seconds']:.3f} s and {r['audit_steps']} exact steps.",
            "",
            "| Deletion step | Live cells | Exact recoveries | Initially uncertain |",
            "|---|---:|---:|---:|",
        ]
        for t in range(r["period"]):
            subset = [a for a in r["rows"] if a["time"] == t]
            lines.append(
                f"| {t} | {len(subset)} | {sum(a['reunion'] >= 0 for a in subset)} | {sum(0 < a['prior'] < 1 for a in subset)} |"
            )
    (out / "recovery.md").write_text("\n".join(lines), encoding="utf-8")
    return records
