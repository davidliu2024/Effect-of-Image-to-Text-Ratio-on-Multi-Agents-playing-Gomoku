"""Writes results/: summary.md, CSV tables and plots."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config, PricingConfig
from .cost import add_token_estimates, cost_usd
from .metrics import (agent_exploitability, descriptives, exploitability_tables, learning_curve,
                      load_logs, run_all_tests)


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return "n/a"
        if v.is_integer() and abs(v) >= 2:
            return f"{int(v):,}"
        return f"{v:.3f}" if abs(v) < 1000 else f"{v:,.0f}"
    return str(v)


def md_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_No data._\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def _pricing(run_dir: Path) -> PricingConfig:
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        raw = json.loads(cfg_path.read_text()).get("pricing", {})
        return PricingConfig(**raw)
    return PricingConfig()


def _plots(out: Path, curve: pd.DataFrame, effects: pd.DataFrame, reliability) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    made = []
    if not curve.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        for (h, r), sub in curve.groupby(["H", "R"]):
            ax.plot(sub["game_index"] + 1, sub["errors_per_move"], marker="o", label=f"H={h}, R={r}")
        ax.set_xlabel("Learning game")
        ax.set_ylabel("Tactical errors per move")
        ax.set_title("Learning curve")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "learning_curve.png", dpi=150)
        plt.close(fig)
        made.append("learning_curve.png")
    if not effects.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        labels = [f"{f}={lv}" for f, lv in zip(effects["factor"], effects["level"])]
        y = effects["expl_mean"].to_numpy(float)
        err = np.vstack([y - effects["ci_low"].to_numpy(float), effects["ci_high"].to_numpy(float) - y])
        ax.errorbar(range(len(y)), y, yerr=np.nan_to_num(err), fmt="o", capsize=4)
        ax.set_xticks(range(len(y)), labels, rotation=20)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_ylabel("Approximate exploitability (lower = closer)")
        ax.set_title("Exploitability by factor (95% bootstrap CI)")
        fig.tight_layout()
        fig.savefig(out / "exploitability.png", dpi=150)
        plt.close(fig)
        made.append("exploitability.png")
    if reliability is not None and not reliability.empty:
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8)
        ax.plot(reliability["mean_confidence"], reliability["no_mistake_rate"], marker="o")
        ax.set_xlabel("Stated confidence")
        ax.set_ylabel("Share of moves without a mistake")
        ax.set_title("Confidence calibration")
        fig.tight_layout()
        fig.savefig(out / "calibration.png", dpi=150)
        plt.close(fig)
        made.append("calibration.png")
    return made


def analyze(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    out = run_dir / "results"
    out.mkdir(parents=True, exist_ok=True)
    logs = load_logs(run_dir)
    games, moves, perception = logs["games"], logs["moves"], logs["perception"]
    if games.empty:
        raise SystemExit(f"No completed games found in {run_dir}. Run the experiment first.")

    expl = agent_exploitability(games)
    tables = exploitability_tables(expl)
    curve = learning_curve(games)
    desc = descriptives(games, moves, perception)
    tests = run_all_tests(games, moves)

    pricing = _pricing(run_dir)
    if not moves.empty:
        m = add_token_estimates(moves, pricing)
        tin, tout = m["est_input_tokens"].sum(), m["est_output_tokens"].sum()
        cost_rows = pd.DataFrame([
            {"metric": "estimated input tokens", "value": float(tin)},
            {"metric": "estimated output tokens", "value": float(tout)},
            {"metric": "estimated cost USD (with caching)", "value": cost_usd(tin, tout, pricing, True)},
            {"metric": "estimated cost USD (no caching)", "value": cost_usd(tin, tout, pricing, False)},
        ])
    else:
        cost_rows = pd.DataFrame()

    # CSV exports
    games.drop(columns=["events"], errors="ignore").to_csv(out / "games.csv", index=False)
    if not moves.empty:
        moves.to_csv(out / "moves.csv", index=False)
    expl.to_csv(out / "exploitability_agents.csv", index=False)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    curve.to_csv(out / "learning_curve.csv", index=False)

    rq3 = tests.get("rq3")
    plots = _plots(out, curve, tables["expl_main_effects"], rq3[1] if rq3 else None)

    lines = [f"# Results: {run_dir.name}", ""]
    if games.get("mock") is not None and games["mock"].any():
        lines += ["> **Mock run:** these numbers come from the fake LLM and only test the pipeline.", ""]
    lines += ["## Descriptives", md_table(desc), "## Estimated usage", md_table(cost_rows),
              "## Exploitability (approximate, vs. heuristic bot)",
              "Lower is closer to equilibrium. Baseline is the empty-memory agent pi0.", "",
              md_table(tables["baseline_expl"]),
              "### Main effects (run-level means, 95% bootstrap CI over runs)",
              md_table(tables["expl_main_effects"]),
              "### Single H x R cells (raw run values; too few runs for intervals)",
              md_table(tables["expl_cells_raw"][["run_id", "H", "R", "rep", "expl"]]),
              "### Learning gain per agent (Expl(pi0) - Expl(agent))",
              md_table(tables["learning_gain_agents"])]

    lines.append("## RQ1: logistic regression of evaluation wins (cluster-robust by run)")
    if tests.get("rq1"):
        res, wh, wr = tests["rq1"]
        lines += [md_table(res.table()),
                  f"Joint Wald test for H: chi2 = {_fmt(wh['chi2'])}, df = {wh['df']}, p = {_fmt(wh['p'])}  ",
                  f"Wald test for R: chi2 = {_fmt(wr['chi2'])}, df = {wr['df']}, p = {_fmt(wr['p'])}  ",
                  f"Converged: {res.converged}; games: {res.n}; clusters (runs): {res.n_clusters}  ",
                  f"Standard errors: {res.note or 'cluster-robust by run'}", ""]
    else:
        lines.append(f"_Not estimable: {tests.get('rq1_error', 'no evaluation games')}_\n")

    lines.append("## RQ2: Poisson regression of tactical errors in learning games (offset log moves)")
    if tests.get("rq2"):
        res, wg, wgh, wgr = tests["rq2"]
        lines += [md_table(res.table()),
                  f"Learning slope (g, at the reference levels): p = {_fmt(wg['p'])}  ",
                  f"Slope differs by H (g x H, joint): chi2 = {_fmt(wgh['chi2'])}, df = {wgh['df']}, p = {_fmt(wgh['p'])}  ",
                  f"Slope differs by R (g x R): chi2 = {_fmt(wgr['chi2'])}, df = {wgr['df']}, p = {_fmt(wgr['p'])}  ",
                  f"Pearson dispersion = {_fmt(res.dispersion)}  ",
                  f"Standard errors: {res.note or 'cluster-robust by run (allows for overdispersion)'}", ""]
    else:
        lines.append(f"_Not estimable: {tests.get('rq2_error', 'no learning games')}_\n")

    lines.append("## Holm correction across the four main tests")
    holm_df = pd.DataFrame([{"test": k, "p": v[0], "p_holm": v[1]} for k, v in tests["holm"].items()])
    lines.append(md_table(holm_df))

    lines.append("## RQ3: confidence calibration")
    if rq3:
        summary, rel, logit = rq3
        lines += [md_table(pd.DataFrame([summary])), md_table(rel)]
        if logit is not None and logit.estimable:
            lines += ["Logistic regression of mistake on confidence (cluster-robust):", md_table(logit.table())]
    else:
        lines.append(f"_Not estimable: {tests.get('rq3_error', 'no confidence data')}_\n")

    lines.append("## Learning curve (errors per move by learning game)")
    lines.append(md_table(curve))
    if plots:
        lines.append("## Plots")
        lines += [f"![{p}]({p})" for p in plots]
    lines += ["", "_Small-sample note: with 2 replicates only large effects are detectable; "
              "cluster-robust errors with few clusters can be too narrow._"]
    (out / "summary.md").write_text("\n".join(lines))
    return out / "summary.md"
