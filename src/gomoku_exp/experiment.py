"""Main state machine (proposal Section 5, States 0-9).

The game sub-machine (States 10-14) is `game.play_game`. Memory is written
only in State 4. Each run (one condition x one replicate), the baseline and the
perception check are independent units with their own log files and a "done"
marker, so the experiment can be resumed and split across processes.
"""
from __future__ import annotations

import json
import random
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from . import agent_tools
from .board import BLACK, COLOR_NAME, WHITE, Board, format_coord
from .config import Config
from .game import play_game
from .llm import MockClient, PiClient
from .logs import UnitLog, is_done, mark_done
from .memory import AgentMemory, MemorySlot, slot_format
from .players import BotPlayer, LLMAgent
from .prompts import PERCEPTION_SYSTEM_PROMPT, outcome_label
from .render import render_board_jpeg, stone_list_text

S0_INIT, S1_BASELINE, S2_START_RUN, S3_LEARN_SETUP, S4_LEARN_UPDATE = 0, 1, 2, 3, 4
S5_EVAL_SETUP, S6_EVAL_RECORD, S7_NEXT_RUN, S8_PERCEPTION, S9_TERMINATE = 5, 6, 7, 8, 9


def _rng(*parts) -> random.Random:
    """Seeded generator from a string key. Keys never include the condition, so
    every condition in a replicate gets the same openings, bot tie-breaks and
    fallback draws (common random numbers)."""
    return random.Random("|".join(str(p) for p in parts))


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass
class RunOptions:
    conditions: list[int] | None = None     # condition indices to run (None = all)
    reps: list[int] | None = None           # replicate indices to run (None = all)
    skip_baseline: bool = False
    skip_perception: bool = False
    eval_agents: tuple[str, ...] = ("A", "B")
    verbose: bool = True


@dataclass
class _RunState:
    c: int = 0
    rep: int = 0
    b: int = 0
    g: int = 0
    a_index: int = 0
    e: int = 0
    agents: dict = field(default_factory=dict)
    learning_openings: list = field(default_factory=list)
    log: UnitLog | None = None
    last_game: object = None


class Experiment:
    def __init__(self, cfg: Config, run_dir: str | Path, options: RunOptions | None = None) -> None:
        self.cfg = cfg
        self.ex = cfg.experiment
        self.run_dir = Path(run_dir)
        self.opt = options or RunOptions()
        self.client = MockClient(seed=self.ex.seed) if cfg.mock else PiClient(cfg.model)
        self.bot = BotPlayer("bot", self.ex.bot_random_rate)
        self.agent_kwargs = {"allow_reasoning_text": cfg.model.allow_reasoning_text,
                             "log_reply_chars": cfg.model.log_reply_chars}

    # ------------------------------------------------------------------ utils
    def _say(self, msg: str) -> None:
        if self.opt.verbose:
            print(msg, flush=True)

    def _selected(self, c: int, rep: int) -> bool:
        return ((self.opt.conditions is None or c in self.opt.conditions)
                and (self.opt.reps is None or rep in self.opt.reps))

    def _rngs(self, *key) -> dict[str, random.Random]:
        return {"bot": _rng(self.ex.seed, *key, "bot"), "fallback": _rng(self.ex.seed, *key, "fallback")}

    def _context(self, phase: str, **extra) -> dict:
        return {"phase": phase, "model": self.cfg.model.model, "mock": self.cfg.mock, **extra}

    # ------------------------------------------------------------- the machine
    def run(self) -> None:
        st = _RunState()
        state = S0_INIT
        n_cond, n_rep = len(self.cfg.conditions), self.ex.replicates

        while True:
            if state == S0_INIT:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                (self.run_dir / "config.json").write_text(self.cfg.to_json())
                openings = json.loads(Path(self.ex.openings_file).read_text())
                self.learning_pool = [list(o) for o in openings["learning"]]
                self.eval_openings = [list(o) for o in openings["eval"]][:2]
                if {tuple(o) for o in self.learning_pool} & {tuple(o) for o in self.eval_openings}:
                    raise ValueError("Learning and evaluation openings must not overlap.")
                self.baseline_agent = LLMAgent("pi0", AgentMemory(self.ex.k_slots), self.client,
                                               self.ex.stone_cap, "total", **self.agent_kwargs)
                self.baseline_agent.memory.freeze()          # never written
                st.b = 0
                if self.opt.skip_baseline or is_done(self.run_dir, "baseline"):
                    st.c, st.rep = 0, 0
                    state = S2_START_RUN
                else:
                    st.log = UnitLog(self.run_dir, "baseline")
                    self._say("State 1: baseline (pi0 vs bot)")
                    state = S1_BASELINE

            elif state == S1_BASELINE:
                if st.b < self.ex.n_baseline_games:
                    agent_black = st.b % 2 == 0
                    black, white = (self.baseline_agent, self.bot) if agent_black else (self.bot, self.baseline_agent)
                    opening = self.eval_openings[(st.b // 2) % len(self.eval_openings)]
                    ctx = self._context("baseline", game_id=f"baseline-b{st.b}", rep=None, condition=None,
                                        H=None, R=None, run_id="baseline", agent_label="pi0", game_index=st.b)
                    play_game(black, white, opening, self.ex.stone_cap, ctx, st.log, self._rngs("baseline", st.b))
                    st.b += 1
                else:
                    mark_done(self.run_dir, st.log)
                    st.log.close()
                    st.c, st.rep = 0, 0
                    state = S2_START_RUN

            elif state == S2_START_RUN:
                unit = f"rep{st.rep}_c{st.c}"
                if not self._selected(st.c, st.rep) or is_done(self.run_dir, unit):
                    state = S7_NEXT_RUN
                    continue
                h, r = self.cfg.conditions[st.c]
                self._say(f"State 2: run {unit} (H={h}, R={r})")
                st.log = UnitLog(self.run_dir, unit)
                st.agents = {
                    label: LLMAgent(f"{unit}_{label}", AgentMemory(self.ex.k_slots), self.client,
                                    self.ex.stone_cap, r, **self.agent_kwargs)
                    for label in ("A", "B")
                }
                st.learning_openings = _rng(self.ex.seed, f"rep{st.rep}", "openings").sample(self.learning_pool, 2)
                st.g = 0
                state = S3_LEARN_SETUP

            elif state == S3_LEARN_SETUP:
                if st.g < self.ex.n_learning_games:
                    A, B = st.agents["A"], st.agents["B"]
                    black, white = (A, B) if st.g % 2 == 0 else (B, A)
                    A.memory.freeze()
                    B.memory.freeze()
                    opening = st.learning_openings[(st.g // 2) % len(st.learning_openings)]
                    ctx = self._run_context(st, "learning", game_index=st.g,
                                            game_id=f"rep{st.rep}_c{st.c}-learn-g{st.g}")
                    st.last_game = play_game(black, white, opening, self.ex.stone_cap, ctx, st.log,
                                             self._rngs(f"rep{st.rep}", "learn", st.g))
                    st.last_colors = {A.id: BLACK if black is A else WHITE, B.id: BLACK if black is B else WHITE}
                    state = S4_LEARN_UPDATE
                else:
                    st.a_index, st.e = 0, 0
                    state = S5_EVAL_SETUP

            elif state == S4_LEARN_UPDATE:
                self._learning_update(st)
                st.g += 1
                state = S3_LEARN_SETUP

            elif state == S5_EVAL_SETUP:
                if st.a_index >= len(self.opt.eval_agents):
                    state = S7_NEXT_RUN
                    mark_done(self.run_dir, st.log, {"H": self.cfg.conditions[st.c][0],
                                                     "R": self.cfg.conditions[st.c][1]})
                    st.log.close()
                    continue
                label = self.opt.eval_agents[st.a_index]
                agent = st.agents[label]
                agent.memory.freeze()                        # nothing is written during evaluation
                if st.e < self.ex.n_eval_games:
                    black, white = (agent, self.bot) if st.e % 2 == 0 else (self.bot, agent)
                    opening = self.eval_openings[(st.e // 2) % len(self.eval_openings)]
                    ctx = self._run_context(st, "eval", game_index=st.e, agent_label=label,
                                            game_id=f"rep{st.rep}_c{st.c}-eval-{label}-e{st.e}")
                    play_game(black, white, opening, self.ex.stone_cap, ctx, st.log,
                              self._rngs(f"rep{st.rep}", "eval", label, st.e))
                    state = S6_EVAL_RECORD
                else:
                    st.a_index += 1
                    st.e = 0

            elif state == S6_EVAL_RECORD:
                # result already written to games.jsonl by the referee; memory untouched
                st.e += 1
                state = S5_EVAL_SETUP

            elif state == S7_NEXT_RUN:
                st.rep += 1
                if st.rep < n_rep:
                    state = S2_START_RUN
                else:
                    st.rep = 0
                    st.c += 1
                    state = S2_START_RUN if st.c < n_cond else S8_PERCEPTION

            elif state == S8_PERCEPTION:
                if not self.opt.skip_perception and not is_done(self.run_dir, "perception"):
                    self._perception_check()
                state = S9_TERMINATE

            elif state == S9_TERMINATE:
                self._say(f"State 9: done. Logs in {self.run_dir / 'logs'}")
                return

    # ----------------------------------------------------------- helpers
    def _run_context(self, st: _RunState, phase: str, **extra) -> dict:
        h, r = self.cfg.conditions[st.c]
        return self._context(phase, rep=st.rep, condition=st.c, H=h, R=r,
                             run_id=f"rep{st.rep}_c{st.c}", **extra)

    def _learning_update(self, st: _RunState) -> None:
        """State 4: the only place memory is written."""
        game = st.last_game
        analysis = game.analysis
        h, r = self.cfg.conditions[st.c]
        unit = f"rep{st.rep}_c{st.c}"
        winner_name = COLOR_NAME.get(analysis.winner)
        board_text = stone_list_text(game.board, analysis.winning_line, winner_name)
        fmt = slot_format(h, st.g, st.rep)
        image_path = None
        if fmt == "image":
            image_path = str(render_board_jpeg(game.board, analysis.winning_line,
                                               self.run_dir / "images" / unit / f"learn_g{st.g}.jpg",
                                               self.ex.image_size))
        for label, agent in st.agents.items():
            color = st.last_colors[agent.id]
            report = analysis.report_detail(color) if r == "detail" else analysis.report_total(color)
            slot = MemorySlot(
                game_index=st.g, fmt=fmt,
                board_text=board_text if fmt == "text" else None,
                image_path=image_path,
                outcome=outcome_label(color, analysis.winner, analysis.n_stones, analysis.n_opening),
                report=report,
            )
            agent.memory.unfreeze()
            agent.memory.add(slot)
            agent.memory.freeze()
        ckpt = self.run_dir / "checkpoints" / unit / f"after_g{st.g}.json"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_text(json.dumps({
            "unit": unit, "after_game": st.g, "H": h, "R": r, "rep": st.rep,
            "memories": {label: a.memory.to_dict() for label, a in st.agents.items()},
            "model": self.cfg.model.model, "settings": json.loads(self.cfg.to_json()),
            "git_commit": _git_commit(),
        }, indent=2))

    def _perception_check(self) -> None:
        """State 8: the agent transcribes board images (accuracy over all 225 points)."""
        self._say("State 8: perception check")
        log = UnitLog(self.run_dir, "perception")
        rng = _rng(self.ex.seed, "perception")
        for i in range(self.ex.perception_boards):
            board = Board()
            n = rng.randint(8, 30)
            pts = rng.sample([(c, r) for c in range(3, 12) for r in range(3, 12)], n)
            for j, p in enumerate(pts):
                board.place(p, BLACK if j % 2 == 0 else WHITE)
            path = render_board_jpeg(board, None, self.run_dir / "images" / "perception" / f"board{i}.jpg",
                                     self.ex.image_size)
            truth_b = {format_coord(p) for p in board.stones(BLACK)}
            truth_w = {format_coord(p) for p in board.stones(WHITE)}
            reply = self.client.query("Transcribe the attached board.", PERCEPTION_SYSTEM_PROMPT, [str(path)])
            try:
                got_b, got_w = agent_tools.parse_transcription(reply.text)
                parse_ok, error = True, None
            except ValueError as exc:
                got_b, got_w, parse_ok, error = set(), set(), False, str(exc)
            correct = 0
            for c in range(15):
                for r in range(15):
                    s = format_coord((c, r))
                    truth = "b" if s in truth_b else "w" if s in truth_w else "e"
                    got = "b" if s in got_b and s not in got_w else "w" if s in got_w and s not in got_b else (
                        "e" if s not in got_b and s not in got_w else "x")
                    correct += truth == got
            log.write("perception", {
                "board": i, "n_stones": n, "parse_ok": parse_ok, "error": error,
                "accuracy": correct / 225, "stones_found": len((got_b & truth_b) | (got_w & truth_w)),
                "truth_black": sorted(truth_b), "truth_white": sorted(truth_w),
                "got_black": sorted(got_b), "got_white": sorted(got_w),
                "latency_s": reply.latency_s, "model": self.cfg.model.model, "mock": self.cfg.mock,
            })
        mark_done(self.run_dir, log)
        log.close()
