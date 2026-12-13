"""Identify deterministic local rules from observations and query only missing evidence."""

import torch

from ..ca import ElementaryCA, LifeLikeCA


def keys(ca, state):
    x = state.long()
    if isinstance(ca, ElementaryCA):
        return 4 * x.roll(1, -1) + 2 * x + x.roll(-1, -1)
    if isinstance(ca, LifeLikeCA):
        rows = x + x.roll(1, -2) + x.roll(-1, -2)
        return 8 * x + rows + rows.roll(1, -1) + rows.roll(-1, -1)
    raise TypeError("Unsupported local rule family")


def observe(table, index, target):
    """Reject conflicting labels both within and across observations."""
    index, target = index.flatten(1), target.long().flatten(1)
    updated = table.scatter_reduce(1, index, target, reduce="amax")
    if (updated.gather(1, index) != target).any() or (
        (table >= 0) & (table != updated)
    ).any():
        raise ValueError("Conflicting evidence for a stationary local rule")
    return updated


def identify(ca, context):
    table = context.new_full((len(context), ca.rule_dim), -1, dtype=torch.long)
    if context.size(1) > 1:
        table = observe(table, keys(ca, context[:, :-1]), context[:, 1:])
    return table


@torch.inference_mode()
def forecast(ca, model, context, table, steps, policy, budget, oracle, schedule=None):
    """Oracle accepts batch indices and current estimates, never future reference states."""
    if policy not in {"active", "random", "lookup", "constrained", "neural"}:
        raise ValueError(policy)
    window = context[:, :, 0]
    remaining = table.new_full((len(context),), budget)
    frames, queries, justified, inferences = [], [], [], []
    for t in range(steps):
        current = window[:, -1:]
        index = keys(ca, current)
        labels = table.gather(1, index.flatten(1)).reshape_as(current)
        missing = (labels < 0).flatten(1).any(1)
        query = torch.zeros_like(missing)
        if policy == "active":
            query = missing & (remaining > 0)
        elif policy == "random":
            query = schedule[:, t] & (remaining > 0)
        nxt = labels.clamp_min(0).float()
        if query.any():
            ids = query.nonzero().flatten()
            nxt[ids] = oracle(ids, current[ids])
            table[ids] = observe(table[ids], index[ids], nxt[ids])
            remaining[ids] -= 1
        infer = missing & ~query
        if policy == "neural":
            infer = torch.ones_like(missing)
        if policy == "lookup":
            infer = torch.zeros_like(missing)
        if infer.any():
            guess = (model(window[infer]) > 0).float()
            nxt[infer] = (
                guess
                if policy == "neural"
                else torch.where(labels[infer] < 0, guess, nxt[infer])
            )
        # A known transition certifies a prefix only if every earlier step was justified.
        matches = (nxt == labels).flatten(1).all(1)
        justified.append(query | matches)
        queries.append(query)
        inferences.append(infer)
        frames.append(nxt)
        window = torch.cat([window[:, 1:], nxt], dim=1)
    return (
        torch.stack(frames, 1),
        torch.stack(queries, 1),
        torch.stack(justified, 1).int().cumprod(1).bool(),
        torch.stack(inferences, 1),
    )
