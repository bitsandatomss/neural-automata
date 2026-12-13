"""Paired intervention trials on held-out context rules."""

import csv
import json
from collections import defaultdict
from time import perf_counter

import numpy as np
import torch

from .coarse import catalogue
from .evidence import forecast, identify


def summarize(rows, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row["scenario"], row["policy"]].append(row)
    summaries = []
    for (scenario, policy), samples in groups.items():
        # Identical rule ordering and bootstrap draws across policies.
        per_rule = defaultdict(list)
        for sample in samples:
            per_rule[sample["rule"]].append(sample["complete"])
        values = np.array([np.mean(group) for group in per_rule.values()])
        draws = np.random.default_rng(seed).choice(values, (2000, len(values)))
        low, high = np.quantile(draws.mean(1), [0.025, 0.975])
        means = {
            k: float(np.mean([r[k] for r in samples]))
            for k in (
                "complete",
                "cell",
                "density_mae",
                "certified",
                "queries",
                "inferences",
                "prefix",
            )
        }
        summaries.append(
            dict(scenario=scenario, policy=policy, low=low, high=high, **means)
        )
    return summaries


def timed(device, times, name, fn):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    result = fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    times[name] += perf_counter() - start
    return result


def score(pred, truth, queries, certified, inferences):
    correct = pred == truth
    prefix = correct.flatten(2).all(2).int().cumprod(1)
    if (certified & ~prefix.bool()).any():
        raise AssertionError("Incorrect certified prediction")
    density = (pred - truth).flatten(2).mean(2).abs()
    return torch.stack(
        [
            prefix[:, -1],
            correct.float().flatten(1).mean(1),
            density.mean(1),
            certified[:, -1],
            queries.sum(1),
            inferences.sum(1),
            prefix.sum(1),
        ],
        1,
    ).tolist()


@torch.inference_mode()
def run_study(run, out, *, steps=24, repeats=4, budgets=(1, 2, 4), seed=42):
    config, device, ca = run["config"], run["device"], run["ca"]
    if config.mode != "context":
        raise ValueError("The study requires a context checkpoint")
    if steps < 1 or repeats < 1 or any(b < 1 or b > steps for b in budgets):
        raise ValueError("Use positive steps and repeats, with budgets in 1..steps")
    model = run["model"].eval()
    split = run["split"]
    rules = split["test_rules"].unique(dim=0)
    seen = torch.cat([split["train_rules"], split["val_rules"]])
    if (
        not len(rules)
        or (rules[:, None] == seen[None])
        .reshape(len(rules), -1, ca.rule_dim if ca.name == "life" else 1)
        .all(-1)
        .any()
    ):
        raise ValueError(
            "Need nonempty test rules disjoint from training and validation"
        )
    torch.manual_seed(seed)
    rows, traces, times = [], {}, defaultdict(float)
    policies = [("neural", 0), ("lookup", 0), ("constrained", 0)]
    policies += [(p, b) for b in sorted(set(budgets)) for p in ("random", "active")]
    pool = rules.repeat_interleave(repeats, dim=0).to(device)
    for offset in range(0, len(pool), 64):
        batch = pool[offset : offset + 64]
        labels = ca.rule_label(batch)
        start = ca.sample_states(len(batch), device, "mixed")
        context = timed(
            device,
            times,
            "observations",
            lambda: ca.rollout(start, batch, config.context - 1),
        )
        evidence = timed(device, times, "identify", lambda: identify(ca, context))
        known = (evidence >= 0).sum(1).tolist()
        order = torch.rand(len(batch), steps, device=device).argsort(1)
        altered = context.clone()
        x = altered[:, -1].reshape(len(batch), -1)
        col = torch.randint(x.size(1), (len(batch),), device=device)
        idx = torch.arange(len(batch), device=device)
        x[idx, col] = 1 - x[idx, col]

        def oracle(ids, states):
            return ca.step(states, batch[ids])

        for scenario, initial in [("natural", context), ("flip", altered)]:
            truth = timed(
                device,
                times,
                "exact",
                lambda: ca.rollout(initial[:, -1], batch, steps)[:, 1:],
            )
            for policy, budget in policies:
                name = f"{policy} {budget}" if budget else policy
                pred, query, cert, infer = timed(
                    device,
                    times,
                    name,
                    lambda: forecast(
                        ca,
                        model,
                        initial,
                        evidence.clone(),
                        steps,
                        policy,
                        budget,
                        oracle,
                        order < budget,
                    ),
                )
                metrics = score(pred, truth, query, cert, infer)
                for i, (
                    complete,
                    cell,
                    density,
                    certified,
                    calls,
                    nets,
                    prefix,
                ) in enumerate(metrics):
                    rows.append(
                        dict(
                            rule=labels[i],
                            trial=(offset + i) % repeats,
                            scenario=scenario,
                            flip=int(col[i]) if scenario == "flip" else -1,
                            known=known[i],
                            policy=name,
                            complete=int(complete),
                            cell=cell,
                            density_mae=density,
                            certified=int(certified),
                            queries=int(calls),
                            inferences=int(nets),
                            prefix=int(prefix),
                        )
                    )
                if ca.name == "eca":
                    # Keep one paired example per rule, chosen before inspecting errors.
                    for i in range(len(batch)):
                        if (offset + i) % repeats:
                            continue
                        key = labels[i] + "/" + scenario
                        if key not in traces:
                            traces[key] = {
                                "exact": pack(truth[i]),
                                "start": pack(initial[i, -1:]),
                            }
                        traces[key][name] = [pack(pred[i]), query[i].int().tolist()]

    data = dict(
        seed=seed,
        steps=steps,
        repeats=repeats,
        budgets=sorted(set(budgets)),
        rules=len(rules),
        config=config.to_dict(),
        device=str(device),
        seconds=dict(times),
        context_calls=len(pool) * (config.context - 1),
        scoring_calls=2 * len(pool) * steps,
        summary=summarize(rows, seed),
        rows=rows,
        traces=traces,
        coarse=catalogue() if ca.name == "eca" else [],
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "study.json").write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    with (out / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return data


def pack(frames):
    return np.packbits(frames.cpu().numpy().astype(np.uint8), axis=-1).tobytes().hex()
