"""Rebuild the paired discovery report from the recorded ledger."""

from statistics import mean
from ..discovery_lab import signature


def report(data, out):
    trials = data["trials"]
    steps = 2 * data["horizon"]
    lines = [
        "# Dynamics-guided discovery",
        "",
        f"{len(trials)} paired pools, {data['budget']} search slots per trained policy, {steps} steps per trajectory.",
        "The first-hit column includes 32 training trajectories where applicable. A dash means no hit within budget.",
        "Hits require two clean waves outside the additive and HighLife controls. The same geometry may already be known.",
        "",
        "| Policy | Pools hit | First hit by seed | Distinct geometries summed over pools | Total exact calls | Fit s | Inference s | Search s |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for name in trials[0]["arms"]:
        arms = [t["arms"][name] for t in trials]
        first = [
            next((str(r["calls"]) for r in a["rows"] if r["signature"]), "-")
            for a in arms
        ]
        totals = [
            sum(a[k] for a in arms)
            for k in ("calls", "train_seconds", "inference_seconds", "seconds")
        ]
        lines.append(
            f"| {name} | {len(first) - first.count('-')} | {', '.join(first)} | {sum(a['rows'][-1]['distinct'] for a in arms)} | {totals[0]} | {totals[1]:.2f} | {totals[2]:.2f} | {totals[3]:.2f} |"
        )
    lines += [
        "",
        "## Forecasts on separate unseen rules",
        "",
        "Last model used for selection, before the last batch of labels. Lower log-population error is better. IoU aggregates live cells across time within each trajectory. Disagreement is an uncalibrated ranking signal.",
        "",
        "| Model | Trials | Perfect trajectories | Live IoU | Rollout log MAE | Direct log MAE | Low disagreement IoU | High disagreement IoU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("fixed", "adaptive", "active"):
        rows = sorted(
            [r for t in trials for r in t["arms"][name]["blind"]],
            key=lambda r: r["uncertainty"],
        )
        if len(rows) < 2:
            continue
        half = len(rows) // 2
        values = [
            mean(r[k] for r in rows)
            for k in ("iou", "population_error", "direct_error")
        ]
        values += [
            mean(r["iou"] for r in group) for group in (rows[:half], rows[half:])
        ]
        lines.append(
            f"| {name} | {len(rows)} | {sum(r['exact'] for r in rows)} | "
            + " | ".join(f"{v:.3f}" for v in values)
            + " |"
        )
    lines += [
        "",
        "## Exhaustive audit and follow-up experiments",
        "",
        "Each pool is audited after selection. Only the first representative of each geometry receives intervention tests. The counts below are separate from search costs.",
        "",
    ]
    for t in trials:
        targets = [r for r in t["truth"] if signature(r)]
        lines.append(f"### Seed {t['seed']}")
        lines.append(
            f"\n{len(targets)} outside-control hits among {len(t['pool'])} exact evaluations in {t['audit_seconds']:.2f} s. {len(t['checks'])} distinct geometries.\n"
        )
        follow = 0
        for c in t["checks"]:
            r = t["truth"][c["index"]]
            d = c["damage"]
            follow += (
                sum(x["steps"] for x in c["edits"])
                + d["steps"]
                + c["later_step"]
                + len(c["ablations"]) * r["period"]
            )
            lines.append(
                f"- `{c['rule']}` with `{c['pattern']}` at T={r['period']}. First displacements {r['first']}. At 4T there were {len(c['later'])} clean copies. {c['viable']}/{len(c['edits'])} connected edits reproduced. {d['recovered']}/{d['total']} deletions recovered the exact undamaged state by 2T."
            )
        blind = sum(len(a["blind"]) for a in t["arms"].values())
        lines.append(
            f"\nFollow-up used {follow} steps in {t['check_seconds']:.2f} s. Held-out checks used {blind} trajectories in {sum(a['blind_seconds'] for a in t['arms'].values()):.2f} s.\n"
        )
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
