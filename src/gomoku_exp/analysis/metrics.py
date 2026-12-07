"""Metrics and statistical tests (proposal Section 6). No API calls."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..logs import completed_log_files, read_jsonl
from .glm import design, fit_glm, holm

H_REF, R_REF = "text", "total"


# ----------------------------------------------------------------- loading
def load_logs(run_dir) -> dict[str, pd.DataFrame]:
    out = {}
    for kind in ("games", "moves", "perception"):
        rows = read_jsonl(completed_log_files(run_dir, kind))
        out[kind] = pd.DataFrame(rows)
    return out


# ------------------------------------------------------------ exploitability
def agent_exploitability(games: pd.DataFrame) -> pd.DataFrame:
    """Expl = -1/2 [mean u as Black + mean u as White], per evaluated LLM policy,
    from games against the bot (eval and baseline phases)."""
    g = games[(games["is_llm"]) & (games["phase"].isin(["eval", "baseline"]))]
    if g.empty:
        return pd.DataFrame()
    keys = ["phase", "run_id", "player_id"]
    by_color = g.groupby(keys + ["color"])["outcome"].mean().unstack("color")
    for col in ("Black", "White"):
        if col not in by_color:
            by_color[col] = np.nan
    meta = g.groupby(keys)[["rep", "condition", "H", "R"]].first()
    out = meta.join(by_color)
    out["expl"] = -0.5 * (out["Black"] + out["White"])
    out["n_games"] = g.groupby(keys)["outcome"].size()
    return out.reset_index()


def bootstrap_mean(values: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def exploitability_tables(expl: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Run-level Expl (mean of the run's agents), bootstrapped by resampling runs
    for each main effect; single H x R cells are reported as raw values only."""
    ev = expl[expl["phase"] == "eval"]
    base = expl[expl["phase"] == "baseline"]
    runs = ev.groupby("run_id").agg(H=("H", "first"), R=("R", "first"), rep=("rep", "first"),
                                    expl=("expl", "mean")).reset_index()
    tables = {}
    rows = []
    for factor in ("H", "R"):
        for level, sub in runs.groupby(factor):
            mean, lo, hi = bootstrap_mean(sub["expl"].to_numpy())
            rows.append({"factor": factor, "level": level, "n_runs": len(sub),
                         "expl_mean": mean, "ci_low": lo, "ci_high": hi})
    tables["expl_main_effects"] = pd.DataFrame(rows)
    tables["expl_cells_raw"] = runs.sort_values(["H", "R", "rep"])
    pi0 = float(base["expl"].mean()) if not base.empty else np.nan
    gains = ev.copy()
    gains["learning_gain"] = pi0 - gains["expl"]
    tables["learning_gain_agents"] = gains[["run_id", "player_id", "H", "R", "rep", "expl", "learning_gain"]]
    tables["baseline_expl"] = pd.DataFrame([{"pi0_expl": pi0, "n_games": int(base["n_games"].sum()) if not base.empty else 0}])
    return tables


# --------------------------------------------------------------------- RQ1
def rq1_test(games: pd.DataFrame):
    d = games[(games["phase"] == "eval") & (games["is_llm"])].copy()
    if d.empty or d["H"].nunique() < 1:
        return None
    d["win"] = (d["outcome"] == 1).astype(float)
    X, names = design(d, factors={"H": H_REF, "R": R_REF, "color": "White"})
    res = fit_glm(X, d["win"], d["run_id"], "logit", names)
    h_terms = [n for n in names if n.startswith("H[")]
    r_terms = [n for n in names if n.startswith("R[")]
    return res, res.wald(h_terms), res.wald(r_terms)


# --------------------------------------------------------------------- RQ2
def rq2_test(games: pd.DataFrame):
    d = games[(games["phase"] == "learning") & (games["is_llm"]) & (games["n_moves"] > 0)].copy()
    if d.empty:
        return None
    d["g"] = d["game_index"].astype(float)
    X, names = design(d, numeric=["g"], factors={"H": H_REF, "R": R_REF},
                      interactions=[("g", "H"), ("g", "R")])
    res = fit_glm(X, d["errors"], d["run_id"], "poisson", names, offset=np.log(d["n_moves"].to_numpy(float)))
    gh = [n for n in names if n.startswith("g:H[")]
    gr = [n for n in names if n.startswith("g:R[")]
    return res, res.wald(["g"]), res.wald(gh), res.wald(gr)


def learning_curve(games: pd.DataFrame) -> pd.DataFrame:
    d = games[(games["phase"] == "learning") & (games["is_llm"])]
    if d.empty:
        return pd.DataFrame()
    agg = d.groupby(["H", "R", "game_index"]).agg(errors=("errors", "sum"), moves=("n_moves", "sum"),
                                                   games=("outcome", "size")).reset_index()
    agg["errors_per_move"] = agg["errors"] / agg["moves"].replace(0, np.nan)
    return agg


# --------------------------------------------------------------------- RQ3
def calibration(games: pd.DataFrame, moves: pd.DataFrame):
    m = moves[(moves["is_llm"]) & (moves["confidence"].notna())].copy()
    if m.empty:
        return None
    mistakes = {(r.game_id, r.player_id): set(r.mistake_moves) for r in games.itertuples()}
    m["no_mistake"] = [0.0 if mv in mistakes.get((g, p), set()) else 1.0
                       for g, p, mv in zip(m["game_id"], m["player_id"], m["move_no"])]
    y, c = m["no_mistake"].to_numpy(), m["confidence"].to_numpy(float)
    brier = float(np.mean((c - y) ** 2))
    base = float(np.mean((y.mean() - y) ** 2))
    bins = pd.cut(m["confidence"], [0, .2, .4, .6, .8, 1.0], include_lowest=True)
    rel = m.groupby(bins, observed=False).agg(n=("no_mistake", "size"), mean_confidence=("confidence", "mean"),
                                              no_mistake_rate=("no_mistake", "mean")).reset_index()
    rel["bin"] = rel["confidence"].astype(str)
    summary = {"n_moves": len(m), "no_mistake_rate": float(y.mean()), "brier": brier,
               "baseline_brier": base, "brier_skill": (1 - brier / base) if base > 0 else np.nan}
    logit = None
    if 0 < m["no_mistake"].mean() < 1:
        m["mistake"] = 1 - m["no_mistake"]
        X, names = design(m, numeric=["confidence"])
        logit = fit_glm(X, m["mistake"], m["run_id"].fillna("baseline"), "logit", names)
    return summary, rel[["bin", "n", "mean_confidence", "no_mistake_rate"]], logit


# ------------------------------------------------------------ descriptives
def descriptives(games: pd.DataFrame, moves: pd.DataFrame, perception: pd.DataFrame) -> pd.DataFrame:
    rows = []
    one_row_per_game = games[games["color"] == "Black"]
    for phase, sub in one_row_per_game.groupby("phase"):
        rows.append({"metric": f"games ({phase})", "value": len(sub)})
        rows.append({"metric": f"draw rate ({phase})", "value": float((sub["winner"].isna()).mean())})
        rows.append({"metric": f"Black win rate ({phase})", "value": float((sub["outcome"] == 1).mean())})
        rows.append({"metric": f"mean stones per game ({phase})", "value": float(sub["n_stones"].mean())})
    llm_moves = moves[moves["is_llm"]] if not moves.empty else moves
    if not llm_moves.empty:
        rows.append({"metric": "LLM decisions", "value": len(llm_moves)})
        rows.append({"metric": "LLM calls", "value": int(llm_moves["llm_calls"].sum())})
        rows.append({"metric": "illegal-move (fallback) rate", "value": float(llm_moves["fallback"].mean())})
        rows.append({"metric": "retry rate", "value": float(llm_moves["retried"].mean())})
        if "had_extra_text" in llm_moves:
            rows.append({"metric": "replies with reasoning text before the JSON",
                         "value": float(llm_moves["had_extra_text"].mean())})
        rows.append({"metric": "mean latency per decision (s)", "value": float(llm_moves["latency_s"].mean())})
    unstop = games[games["first_unstoppable_move"].notna() & games["is_llm"]]
    if not unstop.empty:
        rows.append({"metric": "LLM unstoppable positions reached", "value": len(unstop)})
        rows.append({"metric": "share converted into five", "value": float(unstop["converted"].astype(bool).mean())})
    if not perception.empty:
        rows.append({"metric": "image transcription accuracy (mean over 225 points)",
                     "value": float(perception["accuracy"].mean())})
        rows.append({"metric": "transcription parse success rate", "value": float(perception["parse_ok"].mean())})
    return pd.DataFrame(rows)


def run_all_tests(games: pd.DataFrame, moves: pd.DataFrame) -> dict:
    out = {"rq1": None, "rq2": None, "rq3": None, "holm": {}}
    pvals = {}
    try:
        r1 = rq1_test(games)
        if r1 and not r1[0].estimable:
            out["rq1_error"] = r1[0].problem
        elif r1:
            out["rq1"] = r1
            pvals["RQ1: memory composition (H)"] = r1[1]["p"]
            pvals["RQ1: feedback detail (R)"] = r1[2]["p"]
    except Exception as exc:  # noqa: BLE001 - report instead of crashing
        out["rq1_error"] = str(exc)
    try:
        r2 = rq2_test(games)
        if r2 and not r2[0].estimable:
            out["rq2_error"] = r2[0].problem
        elif r2:
            out["rq2"] = r2
            pvals["RQ2: learning rate x H"] = r2[2]["p"]
            pvals["RQ2: learning rate x R"] = r2[3]["p"]
    except Exception as exc:  # noqa: BLE001
        out["rq2_error"] = str(exc)
    try:
        out["rq3"] = calibration(games, moves)
    except Exception as exc:  # noqa: BLE001
        out["rq3_error"] = str(exc)
    out["holm"] = {k: (pvals[k], v) for k, v in holm(pvals).items()}
    return out
