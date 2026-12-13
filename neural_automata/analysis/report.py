from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .plots import image_to_base64


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _image_tag(path: Path, alt: str) -> str:
    if not path.exists():
        return ""
    data = image_to_base64(path)
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(alt)}">'


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(_fmt(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _best_hybrid(hybrid: dict[str, Any]) -> dict[str, Any] | None:
    exact_cost = hybrid["exact"]["cost"]
    curve = hybrid["threshold_curve"]
    affordable = [point for point in curve if point["cost"] <= 0.5 * exact_cost]
    pool = affordable or curve
    return max(pool, key=lambda point: point["rollout_completion"])


def _correlation_table(atlas: dict[str, Any]) -> str:
    summary = atlas.get("summary", {}).get("all", {})
    correlations = summary.get("correlations", {})
    targets = [
        "teacher_forced_accuracy",
        "mean_cell_accuracy",
        "final_cell_accuracy",
        "rollout_completion",
        "rule_predictability_horizon",
    ]
    rows = []
    for predictor, values in correlations.items():
        row = [predictor]
        for target in targets:
            result = values.get(target)
            row.append(result["rho"] if result else None)
        rows.append(row)
    return _table(["predictor"] + targets, rows)


def _atlas_tables(atlas: dict[str, Any]) -> tuple[str, str]:
    best = atlas["summary"].get("best_rules", [])
    worst = atlas["summary"].get("worst_rules", [])
    rows_best = [[r["rule"], r["final_cell_accuracy"], r["completion"], r["entropy"]] for r in best]
    rows_worst = [[r["rule"], r["final_cell_accuracy"], r["completion"], r["entropy"]] for r in worst]
    headers = ["rule", "final cell acc", "completion", "entropy"]
    return _table(headers, rows_best), _table(headers, rows_worst)


def _hybrid_table(hybrid: dict[str, Any]) -> str:
    rows = [
        ["exact", hybrid["exact"]["cost"], hybrid["exact"]["mean_cell_accuracy"], hybrid["exact"]["rollout_completion"]],
        ["surrogate", hybrid["surrogate"]["cost"], hybrid["surrogate"]["mean_cell_accuracy"], hybrid["surrogate"]["rollout_completion"]],
    ]
    best = _best_hybrid(hybrid)
    if best is not None:
        rows.append(["hybrid (<=50% exact cost)", best["cost"], best["mean_cell_accuracy"], best["rollout_completion"]])
    return _table(["policy", "cost", "cell accuracy", "completion"], rows)


def _discovery_table(discovery: dict[str, Any]) -> str:
    rows = [
        ["surrogate-guided", discovery["precision_at_k"], discovery["regret"]],
        ["random baseline", discovery["random_precision_mean"], discovery["random_regret_mean"]],
    ]
    return _table(["policy", "precision@k", "regret"], rows)


def build_report(run_dir: str | Path) -> tuple[Path, Path]:
    run_dir = Path(run_dir)
    atlas = _load(run_dir / "atlas.json")
    hybrid = _load(run_dir / "hybrid.json")
    discovery = _load(run_dir / "discovery.json")
    config = _load(run_dir / "config.json") or {}
    training = _load(run_dir / "training.json")
    plots_dir = run_dir / "plots"
    mode = config.get("mode", "rule")
    if mode == "context":
        model_text = (
            "A context-conditioned neural surrogate is given only a short observed trajectory and must "
            "infer the hidden local rule before forecasting. It is trained on exact trajectories from "
            "training rules, evaluated against held-out initial conditions and rules, used to schedule "
            "expensive oracle calls, and used to search unseen rule space."
        )
        atlas_text = (
            "Each rule is observed for a short context window; the surrogate must infer the rule from "
            "that context and then continue the rollout on its own."
        )
    else:
        model_text = (
            "A rule-conditioned neural surrogate receives the explicit rule description, is trained on "
            "exact trajectories, evaluated against held-out initial conditions and rules, used to schedule "
            "expensive oracle calls, and used to search unseen rule space."
        )
        atlas_text = (
            "Each rule is supplied explicitly as a rule description, so this mode isolates dynamics "
            "learning from rule inference."
        )

    summary_parts = []
    if atlas:
        all_summary = atlas["summary"]["all"]
        summary_parts.append(
            f"<div class='card'><div class='value'>{_fmt(all_summary['teacher_forced_accuracy']['mean'])}</div><div class='label'>teacher-forced accuracy</div></div>"
        )
        summary_parts.append(
            f"<div class='card'><div class='value'>{_fmt(all_summary['mean_cell_accuracy']['mean'])}</div><div class='label'>free-running cell accuracy</div></div>"
        )
        summary_parts.append(
            f"<div class='card'><div class='value'>{_fmt(all_summary['rollout_completion']['mean'])}</div><div class='label'>rollout completion</div></div>"
        )
        summary_parts.append(
            f"<div class='card'><div class='value'>{all_summary['n']}</div><div class='label'>rules evaluated</div></div>"
        )
    if hybrid:
        best = _best_hybrid(hybrid)
        if best is not None:
            summary_parts.append(
                f"<div class='card'><div class='value'>{_fmt(best['rollout_completion'])}</div><div class='label'>hybrid completion at â‰¤50% cost</div></div>"
            )
    if discovery:
        summary_parts.append(
            f"<div class='card'><div class='value'>{_fmt(discovery['precision_at_k'])}</div><div class='label'>discovery precision@{discovery['top_k']}</div></div>"
        )

    atlas_section = ""
    if atlas:
        best_table, worst_table = _atlas_tables(atlas)
        class_summary = atlas["summary"].get("by_class", {})
        class_rows = [
            [f"class {cls}", data["n"], data["teacher_forced_accuracy"], data["mean_cell_accuracy"], data["rollout_completion"]]
            for cls, data in class_summary.items()
        ]
        atlas_section = f"""
        <section id="atlas">
          <h2>1. Predictability atlas</h2>
          <p>{atlas_text} The atlas measures one-step prediction, free-running rollout accuracy, exact-grid
          completion, predictability horizons, and macro observables for every evaluated rule. Correlations
          are Spearman rank correlations; a negative value means that higher complexity or sensitivity is
          associated with worse learnability.</p>
          {_image_tag(plots_dir / 'atlas_scatter.png', 'Atlas scatter plots')}
          {_image_tag(plots_dir / 'atlas_class.png', 'Class summary')}
          <h3>Complexity and learnability correlations</h3>
          {_correlation_table(atlas)}
          <h3>Best rules by final cell accuracy</h3>
          {best_table}
          <h3>Worst rules by final cell accuracy</h3>
          {worst_table}
          <h3>Empirical behavioural classes</h3>
          {_table(['class', 'n', 'teacher forced', 'free running', 'completion'], class_rows)}
          {_image_tag(plots_dir / 'horizons.png', 'Predictability horizons')}
          {_image_tag(plots_dir / 'damage.png', 'Damage spreading')}
          {_image_tag(plots_dir / 'spacetime.png', 'Exact and surrogate spacetime diagrams')}
        </section>
        """

    hybrid_section = ""
    if hybrid:
        best = _best_hybrid(hybrid)
        summary_line = ""
        if best is not None:
            summary_line = (
                f"At an abstract cost of {_fmt(best['cost'])} "
                f"(exact baseline {_fmt(hybrid['exact']['cost'])}), the uncertainty-triggered hybrid reaches "
                f"{_fmt(best['rollout_completion'])} rollout completion versus "
                f"{_fmt(hybrid['surrogate']['rollout_completion'])} for the pure surrogate. "
                f"Uncertainty/error rank correlation: {_fmt(hybrid.get('uncertainty_error_spearman'))}."
            )
        hybrid_section = f"""
        <section id="hybrid">
          <h2>2. Adaptive-fidelity oracle scheduling</h2>
          <p>The scheduler runs an ensemble surrogate and requests an observation when ensemble disagreement
          exceeds a threshold. This measures access to selected observations from a fully simulated
          reference trajectory. The modeled cost excludes generating that reference. The cost model
          assigns each observation {_fmt(config.get('exact_cost', 1.0))} and each surrogate step
          {_fmt(config.get('surrogate_cost', 0.01))}. This is an abstraction; on cellular automata exact steps are
          cheap, but the same scheduling logic applies when the oracle is expensive.</p>
          <p>{summary_line}</p>
          {_image_tag(plots_dir / 'hybrid_curve.png', 'Hybrid cost-accuracy curves')}
          {_hybrid_table(hybrid)}
        </section>
        """

    discovery_section = ""
    if discovery:
        selected_rows = [
            [row["rule"], row["surrogate_score"], row["true_score"]] for row in discovery["selected"]
        ]
        discovery_section = f"""
        <section id="discovery">
          <h2>3. Surrogate-guided discovery on held-out rules</h2>
          <p>The surrogate ranks candidates using only predicted dynamics, then the exact automaton validates
          the top-k. The random baseline spends the same number of exact evaluations on random candidates.
          This tests whether cross-rule generalization is useful for search, not merely for interpolation.</p>
          <p>Fitness: <code>{html.escape(discovery['fitness'])}</code>. Surrogate/exact score rank correlation:
          {_fmt(discovery['spearman_surrogate_true'])}. The audit scores all candidates exactly.
          Proposed top-k validation budget:
          {discovery['oracle_calls_surrogate_guided']} of {discovery['oracle_calls_exhaustive']}.</p>
          {_image_tag(plots_dir / 'discovery.png', 'Discovery results')}
          {_discovery_table(discovery)}
          <h3>Validated candidates</h3>
          {_table(['rule', 'surrogate score', 'exact score'], selected_rows)}
        </section>
        """

    training_section = ""
    if training:
        training_section = f"""
        <section id="training">
          <h2>4. Training diagnostics</h2>
          <p>Validation uses fixed initial conditions from a separate seed. The model is trained with
          multi-step soft unrolling, so the loss includes errors that compound through time.</p>
          {_image_tag(plots_dir / 'training.png', 'Training curves')}
        </section>
        """

    limitations = """
    <section id="limits">
      <h2>Limitations and interpretation</h2>
      <ul>
        <li>Finite toroidal grids are approximations of the infinite-grid automata that Wolfram classes describe.</li>
        <li>Wolfram classes are reported from a small known table plus a behavioural heuristic; they are not a proof.</li>
        <li>One architecture and one training budget cannot establish universal learnability limits.</li>
        <li>The hybrid cost model is abstract. Cellular automata are already cheap; the point is the scheduling
        policy, which matters when the exact oracle is expensive.</li>
        <li>A surrogate cannot certify the exact behaviour of a fully specified automaton. The exact automaton
        remains the reference.</li>
        <li>Discovery uses a proxy fitness. Finding genuine self-replication with heredity remains an open
        research problem, not a solved feature of this demo.</li>
      </ul>
    </section>
    """

    reproduce = """
    <section id="reproduce">
      <h2>Reproduce</h2>
      <pre><code>python -m neural_automata.cli doctor
python -m neural_automata.cli demo --fast
python -m neural_automata.cli demo</code></pre>
      <p>Artifacts: <a href="atlas.csv">atlas.csv</a>, <a href="atlas.json">atlas.json</a>,
      <a href="hybrid.json">hybrid.json</a>, <a href="discovery.json">discovery.json</a>,
      <a href="summary.json">summary.json</a>.</p>
    </section>
    """

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Neural Automata â€” Predictability-Aware Surrogate Science</title>
<style>
:root {{ color-scheme: light; --ink:#111827; --muted:#6b7280; --line:#e5e7eb; --bg:#f8fafc; --accent:#2563eb; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; line-height:1.55; }}
main {{ max-width: 1080px; margin: 0 auto; padding: 48px 24px 80px; }}
header {{ border-bottom: 1px solid var(--line); padding-bottom: 24px; margin-bottom: 32px; }}
h1 {{ font-size: 2.2rem; margin: 0 0 8px; letter-spacing: -0.03em; }}
h2 {{ font-size: 1.35rem; margin-top: 40px; border-bottom: 1px solid var(--line); padding-bottom: 6px; }}
h3 {{ font-size: 1.0rem; margin-top: 24px; }}
p, li {{ color: #1f2937; }}
.sub {{ color: var(--muted); font-size: 1.05rem; max-width: 800px; }}
.cards {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 24px 0 8px; }}
.card {{ background: white; border: 1px solid var(--line); border-radius: 10px; padding: 14px; }}
.card .value {{ font-size: 1.5rem; font-weight: 650; letter-spacing: -0.03em; }}
.card .label {{ color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }}
img {{ max-width: 100%; height: auto; border: 1px solid var(--line); border-radius: 8px; background: white; margin: 12px 0; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0 24px; font-size: 0.86rem; background: white; }}
th, td {{ border-bottom: 1px solid var(--line); padding: 7px 8px; text-align: left; }}
th {{ background: #f1f5f9; font-weight: 600; }}
code, pre {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
pre {{ background: #0f172a; color: #e2e8f0; padding: 16px; border-radius: 8px; overflow-x: auto; }}
a {{ color: var(--accent); }}
.note {{ background:#eff6ff; border-left: 3px solid var(--accent); padding: 12px 14px; border-radius: 0 6px 6px 0; }}
footer {{ margin-top: 48px; color: var(--muted); font-size: 0.85rem; border-top: 1px solid var(--line); padding-top: 16px; }}
</style>
</head>
<body>
<main>
<header>
  <div class="sub">Neural Automata Â· predictability-aware surrogate science</div>
  <h1>Learning, predicting, and searching cellular automata</h1>
  <p class="sub">{model_text} The exact automaton is always the reference.</p>
  <div class="cards">{''.join(summary_parts)}</div>
  <p class="note">The central question is not whether a surrogate can imitate a familiar trajectory. It is
  which dynamics are learnable, at what level of abstraction, for how long, and with what evidence.</p>
</header>
{atlas_section}
{hybrid_section}
{discovery_section}
{training_section}
{limitations}
{reproduce}
<footer>Generated by neural-automata. All quantitative results in this report come from the artifacts in this directory.</footer>
</main>
</body>
</html>
"""
    html_path = run_dir / "report.html"
    html_path.write_text(html_doc, encoding="utf-8")

    md_lines = ["# Neural Automata â€” Predictability-Aware Surrogate Science", ""]
    if atlas:
        s = atlas["summary"]["all"]
        md_lines += [
            "## Atlas",
            "",
            f"- Rules evaluated: {s['n']}",
            f"- Teacher-forced accuracy: {_fmt(s['teacher_forced_accuracy']['mean'])}",
            f"- Free-running cell accuracy: {_fmt(s['mean_cell_accuracy']['mean'])}",
            f"- Rollout completion: {_fmt(s['rollout_completion']['mean'])}",
            "",
            "### Best rules",
            "",
            "| rule | final cell accuracy | completion | entropy |",
            "|---|---:|---:|---:|",
        ]
        for row in atlas["summary"].get("best_rules", []):
            md_lines.append(
                f"| {row['rule']} | {_fmt(row['final_cell_accuracy'])} | {_fmt(row['completion'])} | {_fmt(row['entropy'])} |"
            )
    if hybrid:
        best = _best_hybrid(hybrid)
        md_lines += ["", "## Adaptive fidelity", ""]
        if best:
            md_lines.append(
                f"- Hybrid at â‰¤50% exact cost: cost {_fmt(best['cost'])}, completion {_fmt(best['rollout_completion'])}, "
                f"cell accuracy {_fmt(best['mean_cell_accuracy'])}"
            )
        md_lines.append(f"- Pure surrogate completion: {_fmt(hybrid['surrogate']['rollout_completion'])}")
        md_lines.append(f"- Exact completion: {_fmt(hybrid['exact']['rollout_completion'])}")
        md_lines.append(f"- Uncertainty/error Spearman: {_fmt(hybrid.get('uncertainty_error_spearman'))}")
    if discovery:
        md_lines += [
            "",
            "## Discovery",
            "",
            f"- Fitness: {discovery['fitness']}",
            f"- Precision@{discovery['top_k']}: {_fmt(discovery['precision_at_k'])} (random {_fmt(discovery['random_precision_mean'])})",
            f"- Surrogate/exact Spearman: {_fmt(discovery['spearman_surrogate_true'])}",
            f"- Exact validations: {discovery['oracle_calls_surrogate_guided']} of {discovery['oracle_calls_exhaustive']}",
        ]
    md_lines += [
        "",
        "## Limitations",
        "",
        "Finite toroidal grids; heuristic Wolfram classes; one architecture and budget; abstract oracle cost; "
        "a surrogate cannot certify exact automaton behaviour.",
    ]
    md_path = run_dir / "report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return html_path, md_path

