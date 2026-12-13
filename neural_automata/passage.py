"""Serial transfer of verified daughters in isolated chambers, at one fixed rule."""

import random
from collections import Counter

from .alife import evaluate, neighbors


def passage(rule, pattern, horizon, cycles, capacity, mutation, seed):
    if cycles < 1 or capacity < 1 or not 0 <= mutation <= 1:
        raise ValueError(
            "Require positive cycles and capacity and mutation probability in [0,1]"
        )
    rng = random.Random(seed)
    cache = {}
    history = []
    individuals = [
        dict(id=0, parent=None, pattern=pattern, cycle=0, offset=None, edits=0)
    ]
    population = individuals.copy()
    viable = set()
    for cycle in range(cycles + 1):
        offspring = []
        parents = 0
        for organism in population:
            shape = organism["pattern"]
            if shape not in cache:
                cache[shape] = evaluate(rule, shape, horizon)
            result = cache[shape]
            organism["period"] = result["period"]
            if not result["period"]:
                continue
            parents += 1
            viable.add(shape)
            for offset in result["first"]:
                offspring.append((organism, offset))
        counts = Counter(p["pattern"] for p in population)
        history.append(
            dict(
                cycle=cycle,
                size=len(population),
                reproductive=parents,
                diversity=len(counts),
                cumulative=len(viable),
                births=len(offspring),
                depth=max((p["edits"] for p in population if p["period"]), default=0),
            )
        )
        if not offspring or cycle == cycles:
            break
        population = []
        # Without replacement: each physical daughter can seed at most one new chamber.
        for parent, offset in rng.sample(offspring, min(capacity, len(offspring))):
            shape = parent["pattern"]
            changed = rng.random() < mutation
            if changed:
                shape = rng.choice(neighbors(shape))
            child = dict(
                id=len(individuals),
                parent=parent["id"],
                pattern=shape,
                cycle=cycle + 1,
                offset=offset,
                edits=parent["edits"] + int(changed),
            )
            population.append(child)
            individuals.append(child)
    return dict(
        rule=rule,
        founder=pattern,
        horizon=horizon,
        cycles=cycles,
        capacity=capacity,
        mutation=mutation,
        seed=seed,
        history=history,
        individuals=individuals,
        evaluations=len(cache),
        steps=sum(r["steps"] for r in cache.values()),
    )
