"""Exhaustive binary block projections of elementary automata."""

from functools import lru_cache

import numpy as np


@lru_cache
def _blocks(width):
    if width not in (2, 3):
        raise ValueError("Block width must be 2 or 3")
    n = 1 << width
    # Fix P(0)=0 to quotient out colour inversion. Exclude constant maps.
    maps = (np.arange(2, 1 << n, 2)[:, None] >> np.arange(n)) & 1
    words = np.arange(n**3)
    cells = (words[:, None] >> np.arange(3 * width)[::-1]) & 1
    coarse = sum((maps[:, (words >> (i * width)) % n] << i) for i in range(3))
    groups = coarse + 8 * np.arange(len(maps))[:, None]
    return maps, cells, groups, np.bincount(groups.ravel()).reshape(-1, 8)


def project(rule, width):
    """Fit majority outputs for all eight coarse inputs and count contradictions."""
    maps, cells, groups, counts = _blocks(width)
    for _ in range(width):
        index = 4 * cells[:, :-2] + 2 * cells[:, 1:-1] + cells[:, 2:]
        cells = (rule >> index) & 1
    center = cells @ (1 << np.arange(width)[::-1])
    ones = np.bincount(groups.ravel(), weights=maps[:, center].ravel()).reshape(-1, 8)
    errors = np.minimum(ones, counts - ones).sum(1)
    macro = (2 * ones > counts) @ (1 << np.arange(8))
    return [
        dict(
            width=width,
            projection="".join(map(str, p)),
            macro=int(m),
            mismatches=int(e),
            cases=len(center),
        )
        for p, m, e in zip(maps, macro, errors)
    ]


def catalogue():
    rows = []
    for rule in range(256):
        candidates = project(rule, 2) + project(rule, 3)
        exact = [c for c in candidates if not c["mismatches"]]
        dynamic = [c for c in candidates if c["macro"] not in (0, 255)]
        best = min(dynamic or candidates, key=lambda c: c["mismatches"] / c["cases"])
        rows.append(dict(rule=rule, exact=exact, best=best))
    return rows
