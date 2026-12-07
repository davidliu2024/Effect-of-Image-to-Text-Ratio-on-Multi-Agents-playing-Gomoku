# Effects of Image-to-Text ratio on Multi-Agent Games

_Author: David Liu_  
_Email: david_liu@tamu.edu_  
_Date: Dec. 5th, 2026_

## 0. Introduction
This README.md runs the experiments and analysis for the project: Effects of Image-to-Text ratio on Multi-Agent Games.

## 1. Requirements

- **Python 3.12** (target 3.12.16) and **pip 26.2.2**
- **Pi** installed, on your `PATH`, and signed in to Anthropic (`pi --version` must work)

## 2. Setup

```bash
cd gomoku_experiment
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip==26.2.2
python -m pip install -e ".[dev]"    # or: pip install -r requirements.txt
```

## 3. Mock runs without LLM API calls

`--mock` replaces the model with a fake player, so you can check the whole pipeline first.

```bash
python -m pytest                                        # 33 tests
python -m gomoku_exp run --mock --out runs/mock --analyze
```

Open `runs/mock/results/summary.md`. The numbers are meaningless, but every table should fill in.

## 4. Real runs

Settings live in `config.toml`.

```bash
python -m gomoku_exp check-pi          # one short request: confirms Pi, auth and model ID
python -m gomoku_exp pilot             # proposal Section 7 -> runs/pilot/pilot_summary.md (GO / NO-GO)
python -m gomoku_exp run               # full experiment -> runs/main
python -m gomoku_exp analyze runs/main # metrics and tests -> runs/main/results/summary.md
```

**Resuming:** each unit of work (the baseline, each condition × replicate run, the perception check)
writes a "done" marker when it finishes. If a run is interrupted, run the same command again: finished
units are skipped and the unfinished one restarts from scratch. The analysis reads only finished units.

**Running in parallel:** units are independent, so you can split the work across terminals:

```bash
python -m gomoku_exp run --conditions 0,1 --skip-perception
python -m gomoku_exp run --conditions 2,3 --skip-baseline --skip-perception
python -m gomoku_exp run --conditions 4,5 --skip-baseline
```

Conditions are numbered in the order H × R: 0 = text/total, 1 = text/detail, 2 = mixed/total,
3 = mixed/detail, 4 = image/total, 5 = image/detail.

## 5. Outputs (`runs/<name>/`)

| Path | Contents |
|---|---|
| `logs/*.moves.jsonl` | Every move: player, color, coordinate, confidence, retry or fallback flags, latency, prompt size |
| `logs/*.games.jsonl` | One row per player per game: outcome, mistakes with move numbers, patterns, shaped score, conversion of unstoppable positions |
| `logs/*.perception.jsonl` | Image transcription results |
| `checkpoints/<run>/after_g<g>.json` | Both agents' memories after each learning game, plus settings and git commit |
| `images/` | The JPEG boards used in memory, and the perception boards |
| `results/summary.md` | All metrics, the RQ1–RQ3 tests, Holm correction, plots; CSV tables next to it |

## 6. Where each state lives in the code

In the appendix of the paper, there are descriptions of each State, and the whole things comes together in a Finite State Machine (FSM). Each states lives in the codebase, and here are their locations.

| State | Code |
|---|---|
| States 0–9 (main machine) | `experiment.py`, `Experiment.run` (state constants `S0_INIT` … `S9_TERMINATE`) |
| States 10–14 (game) | `game.py`, `play_game` |
| State 4, the only memory write | `Experiment._learning_update` |
| Memory, freezing, slot formats | `memory.py` |
| What the agent sees (4.2) | `prompts.py` |
| Agent move with one retry, then a fallback | `players.py`, `LLMAgent.choose` |
| Referee (4.3): patterns, mistakes, score, reports | `patterns.py`, `referee.py` |
| Heuristic bot | `bot.py` |
| Board image and stone list (4.4) | `render.py` |
| Openings (4.5) | `data/openings.json` |
| Pilot (Section 7) | `pilot.py` |
| Metrics and tests (Section 6) | `analysis/metrics.py`, `analysis/glm.py`, `analysis/report.py` |
