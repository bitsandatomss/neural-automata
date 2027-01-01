"""Test whether a single edit transfers across inherited program backgrounds."""

from time import perf_counter
from statistics import mean
from pathlib import Path
import hashlib
import json
import numpy as np

from .habitat import BASE, simulate
from .ecology import FIELDS, features, ensemble, forecast
from .evolution import save

PARENT = "HATRWTF"
VARIANTS = ("HAFRWTF", "HAHRWTF")


def transplant(variant):
    changes = [i for i, (a, b) in enumerate(zip(PARENT, variant)) if a != b]
    if (
        len(variant) != len(BASE)
        or len(changes) != 1
        or PARENT[changes[0]] != BASE[changes[0]]
    ):
        raise ValueError("Expected one edit at a shared site")
    i = changes[0]
    return BASE[:i] + variant[i] + BASE[i + 1 :]


def duel(a, b, seed, rain):
    histories = []
    for first, second in ((a, b), (b, a)):
        rows = simulate(
            first,
            opponent=second,
            size=8,
            steps=320,
            interval=40,
            seed=seed,
            mutation=0,
            drought=rain,
        )["history"][1:]
        histories.append([2 * r["candidate"] - r["live"] for r in rows])
    return ((np.array(histories[0]) - histories[1]) / 2).tolist()


def prior(data):
    # Train on archived programs only. Exclude every program used in this assay.
    excluded = {BASE, PARENT, *VARIANTS, *map(transplant, VARIANTS)}
    inputs = []
    outcomes = []
    for trial in data["trials"]:
        for tape, pair in zip(trial["tapes"][:40], trial["archive"][:40]):
            if tape in excluded:
                continue
            inputs.append(features(tape))
            outcomes.append([[[row[k] for k in FIELDS] for row in h[1:]] for h in pair])
    model = ensemble(np.array(inputs), np.array(outcomes), 103)
    tapes = sorted(excluded)
    y = forecast(model, np.array([features(t) for t in tapes])).mean(0)
    margins = 2 * y[:, :, :, 0] - y[:, :, :, 1]
    return dict(zip(tapes, margins.tolist())), len(inputs)


def interval(values):
    x = np.array(values)
    draws = np.random.default_rng(2026).choice(x, (5000, len(x))).mean(1)
    return [mean(values), *np.quantile(draws, [0.025, 0.975]).tolist()]


def run(source, out, n=16):
    if n < 2:
        raise ValueError("At least two environments required")
    raw = Path(source).read_bytes()
    archive = json.loads(raw)
    out.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    predicted, training = prior(archive)
    learned = perf_counter() - start
    save(out / "forecasts.json", predicted)
    rows = []
    start = perf_counter()
    for seed in range(41000, 41000 + n):
        for rain in (1.0, 0.25):
            parent = duel(PARENT, BASE, seed, rain)
            for variant in VARIANTS:
                single = transplant(variant)
                actual = duel(variant, BASE, seed, rain)
                isolated = duel(single, BASE, seed, rain)
                additive = (np.array(parent) + isolated).tolist()
                rows.append(
                    dict(
                        seed=seed,
                        rain=rain,
                        variant=variant,
                        single=single,
                        parent=parent,
                        isolated=isolated,
                        actual=actual,
                        additive=additive,
                        direct=duel(variant, PARENT, seed, rain),
                        learned=predicted[variant][int(rain < 1)],
                    )
                )
    elapsed = perf_counter() - start
    data = dict(
        schema="neural-automata.transfer.v1",
        source_sha256=hashlib.sha256(raw).hexdigest(),
        training_pairs=training,
        fit_seconds=learned,
        simulation_seconds=elapsed,
        exact_worlds=28 * n,
        steps_per_world=320,
        rows=rows,
    )
    save(out / "trials.json", data)
    report(data, out)
    return data


def report(data, out):
    lines = [
        "# Does a useful change survive a different background?",
        "",
        "Positive margins favor the edited lineage. Numbers are mean extra occupied sites at tick 320 with paired bootstrap intervals over world seeds. Each comparison averages both starting orientations.",
        "",
        "| Program | Food | vs parent | vs founder | Edit alone vs founder | Interaction |",
        "|---|---|---:|---:|---:|---:|",
    ]

    def fmt(x):
        m, low, high = interval(x)
        return f"{m:+.2f} [{low:+.2f}, {high:+.2f}]"

    errors = []
    for tape in VARIANTS:
        for rain in (1.0, 0.25):
            subset = [
                r for r in data["rows"] if r["variant"] == tape and r["rain"] == rain
            ]
            cols = [
                fmt([r[k][-1] for r in subset])
                for k in ("direct", "actual", "isolated")
            ]
            cols.append(fmt([r["actual"][-1] - r["additive"][-1] for r in subset]))
            label = "normal" if rain == 1 else "shortage"
            lines.append(f"| {tape} | {label} | " + " | ".join(cols) + " |")
            errors.append(
                (
                    tape,
                    label,
                    *[
                        np.mean([np.abs(np.array(r[k]) - r["actual"]) for r in subset])
                        for k in ("learned", "additive", "parent")
                    ],
                )
            )
    lines += [
        "",
        "## Forecast errors across eight checkpoints",
        "",
        "Mean absolute error in sites. The model and tie forecast use no new observations. Other baselines use matched parent or single-edit trajectories.",
        "",
        "| Program | Food | Learned | Additive | Parent alone | Tie |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for t, label, a, b, c in errors:
        tie = np.mean(
            [
                np.abs(r["actual"])
                for r in data["rows"]
                if r["variant"] == t and (r["rain"] == 1) == (label == "normal")
            ]
        )
        lines.append(f"| {t} | {label} | {a:.2f} | {b:.2f} | {c:.2f} | {tie:.2f} |")
    lines += [
        "",
        f"Training used {data['training_pairs']} archived pairs. Testing used {data['exact_worlds']} worlds of 320 ticks. Fit and inference took {data['fit_seconds']:.2f} s. Exact tests took {data['simulation_seconds']:.2f} s.",
        "",
        "Interaction is the double edit’s margin against the founder minus the two single-edit margins against the same founder. The direct parent duel is a separate outcome. The two variants were selected for prior success. Intervals reflect environment variation only.",
    ]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    from .analysis.transfer_report import render

    render(data, out)
