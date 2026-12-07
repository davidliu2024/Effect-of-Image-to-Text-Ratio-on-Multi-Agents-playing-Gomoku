"""Pilot (proposal Section 7): one condition, 4 learning games, 4 games against
the bot, and the perception check; then a projection of the full experiment's
calls and cost, and the go/no-go checks."""
from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd

from .analysis.cost import add_token_estimates, cost_usd
from .analysis.metrics import load_logs
from .analysis.report import md_table
from .config import Config
from .experiment import Experiment, RunOptions


def run_pilot(cfg: Config, run_dir: str | Path, verbose: bool = True) -> Path:
    cfg = copy.deepcopy(cfg)
    cfg.experiment.name = "pilot"
    opts = RunOptions(conditions=[0], reps=[0], skip_baseline=True, eval_agents=("A",), verbose=verbose)
    Experiment(cfg, run_dir, opts).run()
    return summarize_pilot(cfg, run_dir)


def summarize_pilot(cfg: Config, run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    logs = load_logs(run_dir)
    games, moves, perception = logs["games"], logs["moves"], logs["perception"]
    ex, pr = cfg.experiment, cfg.pricing
    per_game = games[games["color"] == "Black"]
    m = add_token_estimates(moves, pr)
    llm = m[m["is_llm"]]

    calls_per_game = llm.groupby(["phase", "game_id"])["llm_calls"].sum().groupby("phase").mean()
    selfplay_calls = float(calls_per_game.get("learning", float("nan")))
    vsbot_calls = float(calls_per_game.get("eval", float("nan")))
    n_cond = len(cfg.conditions)
    planned_calls = (ex.n_baseline_games * vsbot_calls
                     + ex.replicates * n_cond * ex.n_learning_games * selfplay_calls
                     + ex.replicates * n_cond * 2 * ex.n_eval_games * vsbot_calls
                     + ex.perception_boards)
    tin_per_call = llm["est_input_tokens"].sum() / max(llm["llm_calls"].sum(), 1)
    tout_per_call = llm["est_output_tokens"].sum() / max(llm["llm_calls"].sum(), 1)
    proj_cached = cost_usd(planned_calls * tin_per_call, planned_calls * tout_per_call, pr, True)
    proj_uncached = cost_usd(planned_calls * tin_per_call, planned_calls * tout_per_call, pr, False)

    draw_rate = float(per_game["winner"].isna().mean())
    vs_bot = games[(games["phase"] == "eval") & (games["is_llm"])]
    agent_score = float(vs_bot["outcome"].mean()) if not vs_bot.empty else float("nan")
    illegal_rate = float(llm["fallback"].mean()) if len(llm) else float("nan")
    checks = [
        ("projected cost <= $100 (with caching)", proj_cached <= 100),
        ("illegal-move rate <= 10%", illegal_rate <= 0.10),
        ("draw rate < 50%", draw_rate < 0.50),
        ("bot does not win every evaluation game (otherwise exploitability is stuck at 1)",
         not (agent_score == agent_score and agent_score <= -0.999)),
    ]
    rows = pd.DataFrame([
        {"metric": "games played", "value": len(per_game)},
        {"metric": "mean stones per game", "value": float(per_game["n_stones"].mean())},
        {"metric": "draw rate", "value": draw_rate},
        {"metric": "illegal-move (fallback) rate", "value": illegal_rate},
        {"metric": "agent mean payoff vs bot (-1 = always loses)", "value": agent_score},
        {"metric": "retry rate", "value": float(llm["retried"].mean()) if len(llm) else float("nan")},
        {"metric": "mean latency per LLM decision (s)", "value": float(llm["latency_s"].mean()) if len(llm) else float("nan")},
        {"metric": "LLM calls per self-play game", "value": selfplay_calls},
        {"metric": "LLM calls per game vs bot", "value": vsbot_calls},
        {"metric": "estimated input tokens per call", "value": float(tin_per_call)},
        {"metric": "estimated output tokens per call", "value": float(tout_per_call)},
        {"metric": "projected calls, full experiment", "value": float(planned_calls)},
        {"metric": "projected cost USD (with caching)", "value": float(proj_cached)},
        {"metric": "projected cost USD (no caching)", "value": float(proj_uncached)},
        {"metric": "image transcription accuracy",
         "value": float(perception["accuracy"].mean()) if not perception.empty else float("nan")},
    ])
    go = all(ok for _, ok in checks)
    text = ["# Pilot summary", "", md_table(rows), "## Go / no-go", ""]
    text += [f"- {'PASS' if ok else 'FAIL'}: {name}" for name, ok in checks]
    text += ["", f"**Decision: {'GO' if go else 'NO-GO'}**", "",
             "If draws dominate, raise `stone_cap` to 40 (about +30% cost). "
             "If cost is too high, drop the R-Total condition (`r_rules = [\"detail\"]`). "
             "If the bot wins every game, weaken it with `bot_random_rate` (e.g. 0.3) and say so in the report.",
             "", "_Token counts are estimates from prompt length (Pi's text mode reports no usage). "
             "Check your provider's usage dashboard after the pilot to correct `chars_per_token`._"]
    out = run_dir / "pilot_summary.md"
    out.write_text("\n".join(text))
    return out
