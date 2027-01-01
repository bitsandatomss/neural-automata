"""Finite patterns on an unbounded quiescent plane. Rules are B/S bit masks."""

from functools import lru_cache
from scipy.ndimage import correlate, label
import numpy as np

KERNEL = np.ones((3, 3), dtype=np.uint8)
KERNEL[1, 1] = 9
HIGHLIFE = "B36/S23"
PARITY = "B1357/S1357"
REPLICATOR = "..###/.#..#/#...#/#..#./###.."


def bits(rule):
    birth, survival = rule.split("/")
    if not birth.startswith("B") or not survival.startswith("S") or "0" in birth:
        raise ValueError("Expected B/S rule with a quiescent background")
    return np.array(
        [str(i) in part for part in (birth, survival) for i in range(9)], dtype=np.uint8
    )


def rule_name(values):
    return "/".join(
        tag + "".join(str(i) for i, x in enumerate(part) if x)
        for tag, part in zip("BS", np.split(values, 2))
    )


def matrix(pattern):
    return np.array(
        [[int(c == "#") for c in row] for row in pattern.split("/")], dtype=np.uint8
    )


def encode(a):
    y, x = np.nonzero(a)
    if not len(y):
        return ""
    return "/".join(
        "".join("#" if v else "." for v in row)
        for row in a[y.min() : y.max() + 1, x.min() : x.max() + 1]
    )


def connected(a):
    return label(a, np.ones((3, 3)))[1] == 1


def copies(seed, live):
    """Unique translation tiling by peeling the lexicographically first live cell."""
    if len(live) < 2 * len(seed) or len(live) % len(seed):
        return []
    remaining = live.copy()
    origin = min(seed)
    offsets = []
    while remaining:
        y, x = min(remaining)
        dy, dx = y - origin[0], x - origin[1]
        if (dy, dx) == (0, 0):
            return []
        child = {(i + dy, j + dx) for i, j in seed}
        if not child <= remaining:
            return []
        remaining -= child
        # Require a dead moat, even diagonally.
        if any(
            (i + a, j + b) in remaining
            for i, j in child
            for a in (-1, 0, 1)
            for b in (-1, 0, 1)
        ):
            return []
        offsets.append([dy, dx])
    return offsets


def points(a):
    return set(map(tuple, np.argwhere(a).tolist()))


def simulate(rule, pattern, steps):
    a = matrix(pattern)
    if a.sum() < 3 or not connected(a):
        raise ValueError("Require one connected seed of at least three cells")
    state = np.pad(a, steps + 1)
    lut = bits(rule)
    yield state, None
    for _ in range(steps):
        index = correlate(state, KERNEL, mode="constant", cval=0)
        state = lut[index]
        yield state, index


def evaluate(rule, pattern, horizon):
    """Find the earliest period with two exact clean waves, retaining failure metrics."""
    if horizon < 1:
        raise ValueError("Horizon must be positive")
    return inspect_waves(simulate(rule, pattern, 2 * horizon), bits(rule), horizon)


def inspect_waves(frames, lut, horizon):
    """Apply identical event criteria to measured and forecast frames."""
    hits, populations, observed = {}, [], np.zeros(18, dtype=bool)
    period = 0
    for t, (state, index) in enumerate(frames):
        count = int(state.sum())
        populations.append(count)
        if t == 0:
            seed = points(state)
            continue
        observed[index] = True
        if not count:
            break
        if (
            count >= 2 * len(seed)
            and count % len(seed) == 0
            and (t <= horizon or t // 2 in hits)
        ):
            offsets = copies(seed, points(state))
            if offsets:
                hits[t] = offsets
                if t % 2 == 0 and t // 2 in hits:
                    first = hits[t // 2]
                    # The second wave must extend beyond the first.
                    if max(max(map(abs, v)) for v in offsets) > max(
                        max(map(abs, v)) for v in first
                    ):
                        period = t // 2
                        break
    matches = [
        r
        for r in (PARITY, "B1357/S02468", HIGHLIFE)
        if np.array_equal(lut[observed], bits(r)[observed])
    ]
    return dict(
        period=period,
        first=hits.get(period, []),
        second=hits.get(2 * period, []),
        clean_step=min(hits, default=0),
        peak=max(populations),
        final=populations[-1],
        steps=t,
        populations=populations,
        compatible=matches,
    )


@lru_cache(maxsize=2048)
def neighbors(pattern):
    """Every connected single-cell edit, modulo translations."""
    a = np.pad(matrix(pattern), 1)
    variants = set()
    for y, x in np.argwhere(correlate(a, KERNEL, mode="constant") > 0):
        a[y, x] ^= 1
        if a.sum() >= 3 and connected(a):
            variants.add(encode(a))
        a[y, x] ^= 1
    return sorted(variants)


def audit(rule, pattern, horizon):
    trials = []
    for mutant in neighbors(pattern):
        result = evaluate(rule, mutant, horizon)
        trials.append(
            dict(pattern=mutant, period=result["period"], steps=result["steps"])
        )
    return dict(
        rule=rule,
        pattern=pattern,
        edits=trials,
        viable=sum(bool(r["period"]) for r in trials),
    )


def interventions(record):
    """Remove one first-wave copy at a time, then score second-wave disruption."""
    rule, pattern, period = record["rule"], record["pattern"], record["period"]
    if not period:
        raise ValueError("A two-wave witness is required")
    lut = bits(rule)
    effects = []
    for t, (state, _) in enumerate(simulate(rule, pattern, 4 * period)):
        if t == 0:
            seed = points(state)
        if t == period:
            wave = state
        if t == 2 * period:
            for dy, dx in record["first"]:
                altered = wave.copy()
                for y, x in seed:
                    altered[y + dy, x + dx] = 0
                for _ in range(period):
                    altered = lut[correlate(altered, KERNEL, mode="constant")]
                lost = [
                    offset
                    for offset in record["second"]
                    if any(not altered[y + offset[0], x + offset[1]] for y, x in seed)
                ]
                effects.append(
                    dict(
                        removed=[dy, dx],
                        lost=lost,
                        changed=int(np.count_nonzero(altered != state)),
                    )
                )
    return dict(
        ablations=effects, later=copies(seed, points(state)), later_step=4 * period
    )
