"""Quality-diversity search over Life-like rules and connected seeds."""

import json
import random
import math

import numpy as np

from .alife import (
    HIGHLIFE,
    PARITY,
    REPLICATOR,
    bits,
    rule_name,
    neighbors,
    evaluate,
    audit,
    interventions,
)

FOUNDERS = [
    (HIGHLIFE, REPLICATOR),
    (PARITY, "##/#."),
    ("B3/S23", ".#./..#/###"),
    ("B2/S", "###"),
    ("B1357/S02468", "###/.#."),
]


def features(rule, pattern):
    a = bits(rule).astype(float)
    cells = pattern.count("#")
    height = pattern.count("/") + 1
    width = len(pattern.split("/")[0])
    return [
        1.0,
        *a,
        cells / 10,
        height / 5,
        width / 5,
        cells / (height * width),
        *(np.abs(a - bits(r)).sum() / 18 for r, _ in FOUNDERS),
    ]


def niche(record):
    r = record
    size = r["pattern"].count("#")
    if r["period"]:
        return f"copy/{r['family']}/{r['period']}/{len(r['first'])}/{size}"
    return (
        f"other/{bool(r['final'])}/{size}/{int(math.log2(r['peak']))}/{r['clean_step']}"
    )


def measure(rule, pattern, parent, rows, horizon, generation, estimate=None):
    result = evaluate(rule, pattern, horizon)
    family = "other"
    if any(r.startswith("B1357/") for r in result["compatible"]):
        family = "additive"
    elif HIGHLIFE in result["compatible"]:
        family = "HighLife"
    prev = rows[parent] if parent is not None else None
    inherited = bool(
        prev
        and prev["period"]
        and result["period"]
        and prev["rule"] == rule
        and prev["pattern"] != pattern
    )
    score = (
        4 * bool(result["period"])
        + bool(result["clean_step"])
        + 0.5 * bool(result["final"])
        + 0.25 * len(set(result["populations"])) / (2 * horizon + 1)
        + 0.5 * inherited
    )
    row = dict(
        id=len(rows),
        rule=rule,
        pattern=pattern,
        parent=parent,
        generation=generation,
        depth=prev["depth"] + 1 if prev else 0,
        family=family,
        score=score,
        inherited=inherited,
        estimate=estimate,
        **result,
    )
    row["niche"] = niche(row)
    return row


def mutate(row, rng):
    rule, pattern = row["rule"], row["pattern"]
    if rng.random() < 0.52:
        mask = bits(rule)
        mask[rng.randrange(1, 18)] ^= 1
        rule = rule_name(mask)
    else:
        pattern = rng.choice(neighbors(pattern))
    return rule, pattern


def generation(state, guided):
    settings = state["settings"]
    batch, horizon = settings["batch"], settings["horizon"]
    rows, archive = state["rows"], state["archive"]
    number = len(state["history"]) + 1
    rng = random.Random(settings["seed"] + number)
    seen = {(r["rule"], r["pattern"]) for r in rows}
    pool = {}
    parents = list(archive.values())
    for _ in range(100 * batch):
        parent = rng.choice(parents)
        pair = mutate(rows[parent], rng)
        if pair not in seen:
            pool.setdefault(pair, parent)
        if len(pool) >= 5 * batch:
            break
    if len(pool) < batch:
        raise RuntimeError(
            "Mutation frontier exhausted. Start another seed or reduce batch size."
        )
    choices = list(pool)
    estimates = {}
    if guided:
        # Online ridge regression estimates quality from the genome before simulation.
        x = np.array([features(r["rule"], r["pattern"]) for r in rows])
        y = np.array([r["score"] for r in rows])
        coef = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
        estimates = {pair: float(np.dot(features(*pair), coef)) for pair in choices}
        choices.sort(key=estimates.get, reverse=True)
        exploit = (batch + 1) // 2
        chosen = choices[:exploit] + rng.sample(choices[exploit:], batch - exploit)
    else:
        chosen = rng.sample(choices, batch)
    old = len(archive)
    replacements = 0
    for pair in chosen:
        row = measure(*pair, pool[pair], rows, horizon, number, estimates.get(pair))
        rows.append(row)
        key = row["niche"]
        if key not in archive or row["score"] > rows[archive[key]]["score"]:
            replacements += int(key in archive)
            archive[key] = row["id"]
    state["history"].append(
        dict(
            generation=number,
            proposals=len(pool),
            niches=len(archive),
            new=len(archive) - old,
            replacements=replacements,
            copies=sum(bool(r["period"]) for r in rows[-batch:]),
            inherited=sum(r["inherited"] for r in rows[-batch:]),
            steps=sum(r["steps"] for r in rows[-batch:]),
        )
    )


def initial(settings):
    rows = []
    for pair in FOUNDERS:
        rows.append(measure(*pair, None, rows, settings["horizon"], 0))
    return dict(
        settings=settings,
        rows=rows,
        archive={r["niche"]: r["id"] for r in rows},
        history=[],
    )


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def evolve(out, generations=20, batch=12, horizon=16, seed=42, resume=False):
    if min(generations, batch, horizon) < 1:
        raise ValueError("Generations, batch and horizon must be positive")
    out.mkdir(exist_ok=True, parents=True)
    path = out / "evolution.json"
    if resume:
        data = json.loads(path.read_text(encoding="utf-8"))
        for state in data.values():
            if any(i != r["id"] for i, r in enumerate(state["rows"])):
                raise ValueError("Inconsistent archive IDs")
    else:
        if path.exists():
            raise FileExistsError("Use --resume or choose a fresh output directory")
        settings = dict(batch=batch, horizon=horizon, seed=seed)
        data = {name: initial(settings) for name in ("guided", "uniform")}
    for _ in range(generations):
        for name in ("guided", "uniform"):
            generation(data[name], name == "guided")
        save(path, data)
    return data, audit_archive(data, out)


def audit_archive(data, out):
    guided = data["guided"]
    champions = {}
    for idx in guided["archive"].values():
        row = guided["rows"][idx]
        if row["period"]:
            family = row["family"]
            if family not in champions or row["depth"] > champions[family]["depth"]:
                champions[family] = row
    selected = {
        r["id"]: r for r in [*guided["rows"][:2], *champions.values()] if r["period"]
    }
    audits = [
        dict(
            population="guided",
            id=r["id"],
            **interventions(r),
            **audit(r["rule"], r["pattern"], guided["settings"]["horizon"]),
        )
        for r in selected.values()
    ]
    for r in data["uniform"]["rows"]:
        if r["period"] and r["family"] == "other":
            audits.append(
                dict(
                    population="uniform",
                    id=r["id"],
                    **interventions(r),
                    **audit(r["rule"], r["pattern"], guided["settings"]["horizon"]),
                )
            )
            break
    save(out / "edits.json", audits)
    return audits
