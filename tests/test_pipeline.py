import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gomoku_exp import agent_tools
from gomoku_exp.analysis.glm import design, fit_glm, holm
from gomoku_exp.analysis.report import analyze
from gomoku_exp.board import BLACK, Board, parse_coord
from gomoku_exp.config import load_config
from gomoku_exp.experiment import Experiment, RunOptions
from gomoku_exp.memory import AgentMemory, MemoryFrozenError, MemorySlot, slot_format
from gomoku_exp.pilot import run_pilot
from gomoku_exp.prompts import current_game_block, memory_block

ROOT = Path(__file__).resolve().parents[1]


# ----- agent_tools parsers ---------------------------------------------------
def test_parse_move_accepts_valid_and_fenced():
    assert agent_tools.parse_move('{"move": "h8", "confidence": 0.6}') == ("H8", 0.6)
    assert agent_tools.parse_move('```json\n{"move": "O15", "confidence": 1}\n```') == ("O15", 1.0)


@pytest.mark.parametrize("reply", [
    'I play H8',
    '{"move": "H8"}',
    '{"move": "H8", "confidence": 0.5, "why": "x"}',
    '{"move": "P3", "confidence": 0.5}',
    '{"move": "H8", "confidence": 1.5}',
    '{"move": "H8", "confidence": true}',
    '{"move": "H8", "move": "H9", "confidence": 0.5}',
    'Sure! {"move": "H8", "confidence": 0.5}',
])
def test_parse_move_rejects(reply):
    with pytest.raises(ValueError):
        agent_tools.parse_move(reply)


def test_parse_transcription():
    b, w = agent_tools.parse_transcription('{"black": ["H8", "i9"], "white": []}')
    assert b == {"H8", "I9"} and w == set()


# ----- memory ------------------------------------------------------------------
def _slot(i, fmt="text"):
    return MemorySlot(i, fmt, "Black (1): H8", None, "You played Black | Result: WIN", "TOTAL SCORE: +20")


def test_memory_frozen_and_capped():
    mem = AgentMemory(k=4)
    mem.freeze()
    with pytest.raises(MemoryFrozenError):
        mem.add(_slot(0))
    mem.unfreeze()
    for i in range(6):
        mem.add(_slot(i))
    assert [s.game_index for s in mem.snapshot()] == [2, 3, 4, 5]


def test_slot_formats():
    assert [slot_format("mixed", g, 0) for g in range(4)] == ["image", "text", "image", "text"]
    assert [slot_format("mixed", g, 1) for g in range(4)] == ["text", "image", "text", "image"]
    assert slot_format("text", 3, 0) == "text" and slot_format("image", 0, 1) == "image"


def test_prompt_blocks():
    slots = (_slot(0), MemorySlot(1, "image", None, "/tmp/x.jpg", "label", "report"))
    text, images = memory_block(slots, 4, "total only")
    assert "Game slot 1 of 4" in text and "attached image #1" in text and images == ["/tmp/x.jpg"]
    b = Board()
    b.place(parse_coord("H8"), BLACK)
    cur = current_game_block(b, ["H8"], 1, 2, 30)
    assert "Stones: Black: H8 | White: " in cur


# ----- statistics ----------------------------------------------------------------
def test_logit_recovers_effect_and_flags_separation():
    rng = np.random.default_rng(1)
    n = 2000
    df = pd.DataFrame({"x": rng.normal(size=n), "grp": rng.integers(0, 40, n)})
    p = 1 / (1 + np.exp(-(0.5 + 1.0 * df["x"])))
    df["y"] = (rng.random(n) < p).astype(float)
    X, names = design(df, numeric=["x"])
    res = fit_glm(X, df["y"], df["grp"], "logit", names)
    assert res.estimable and abs(res.beta[1] - 1.0) < 0.15
    res0 = fit_glm(X, np.zeros(n), df["grp"], "logit", names)
    assert not res0.estimable


def test_poisson_offset():
    rng = np.random.default_rng(2)
    n = 3000
    exposure = rng.integers(5, 15, n)
    g = rng.integers(0, 4, n)
    y = rng.poisson(exposure * np.exp(-2 + -0.2 * g))
    df = pd.DataFrame({"g": g, "y": y, "c": rng.integers(0, 30, n)})
    X, names = design(df, numeric=["g"])
    res = fit_glm(X, df["y"], df["c"], "poisson", names, offset=np.log(exposure))
    assert abs(res.beta[1] + 0.2) < 0.05


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


# ----- end to end (mock LLM, no API calls) -------------------------------------------
@pytest.fixture
def small_cfg(monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = load_config(ROOT / "config.toml")
    cfg.mock = True
    cfg.experiment.h_rules = ["text", "image"]
    cfg.experiment.r_rules = ["detail"]
    cfg.experiment.replicates = 1
    cfg.experiment.n_baseline_games = 2
    cfg.experiment.perception_boards = 2
    return cfg


def test_end_to_end_mock(tmp_path, small_cfg):
    run_dir = tmp_path / "run"
    Experiment(small_cfg, run_dir, RunOptions(verbose=False)).run()
    markers = sorted(p.name for p in (run_dir / "markers").glob("*.done.json"))
    assert markers == ["baseline.done.json", "perception.done.json", "rep0_c0.done.json", "rep0_c1.done.json"]
    ckpt = json.loads((run_dir / "checkpoints" / "rep0_c1" / "after_g3.json").read_text())
    assert len(ckpt["memories"]["A"]["slots"]) == 4
    assert all(s["fmt"] == "image" for s in ckpt["memories"]["A"]["slots"])
    summary = analyze(run_dir)
    assert "Exploitability" in summary.read_text()
    # resuming does nothing new
    Experiment(small_cfg, run_dir, RunOptions(verbose=False)).run()
    assert len(list((run_dir / "markers").glob("*.done.json"))) == 4


def test_pilot_mock(tmp_path, small_cfg):
    out = run_pilot(small_cfg, tmp_path / "pilot", verbose=False)
    assert "Decision:" in out.read_text()


def test_lenient_parser_takes_last_json_object():
    reply = ('White has three in a row on column H, so I block at H10.\n'
             '{"move": "H10", "confidence": 0.8}')
    assert agent_tools.parse_move_lenient(reply) == ("H10", 0.8, True)
    assert agent_tools.parse_move_lenient('{"move": "H8", "confidence": 0.5}') == ("H8", 0.5, False)
    with pytest.raises(ValueError):
        agent_tools.parse_move_lenient("I think H10 is best.")
    with pytest.raises(ValueError):
        agent_tools.parse_move_lenient('Thoughts... {"move": "Z99", "confidence": 0.5}')
