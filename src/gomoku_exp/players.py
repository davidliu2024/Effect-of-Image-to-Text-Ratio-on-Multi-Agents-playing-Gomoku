"""Players: the LLM agent (State 12 for an agent) and the heuristic bot."""
from __future__ import annotations

import random
from dataclasses import dataclass

from . import agent_tools
from .board import Board, format_coord, parse_coord
from .bot import bot_move
from .memory import AgentMemory
from .prompts import current_game_block, memory_block, retry_note, system_prompt

FEEDBACK_LABEL = {"total": "total only", "detail": "itemized"}


@dataclass
class MoveDecision:
    move: str
    confidence: float | None = None
    valid_first: bool = True       # first reply was a legal move in the right format
    retried: bool = False
    fallback: bool = False         # random legal move after two bad replies
    error: str | None = None
    llm_calls: int = 0
    latency_s: float = 0.0
    infra_retries: int = 0
    prompt_chars: int = 0
    n_images: int = 0
    reply_chars: int = 0
    had_extra_text: bool = False   # reply contained text besides the JSON object
    reply_text: str = ""           # raw reply(ies), truncated, for checking what the model wrote


class BotPlayer:
    is_llm = False

    def __init__(self, player_id: str = "bot", random_rate: float = 0.0) -> None:
        self.id = player_id
        self.random_rate = random_rate

    def choose(self, board: Board, moves: list[str], n_opening: int, to_move: int,
               rngs: dict[str, random.Random]) -> MoveDecision:
        rng = rngs["bot"]
        if self.random_rate > 0 and rng.random() < self.random_rate:
            point = rng.choice(board.near_empties(2))     # weakened bot: random nearby move
        else:
            point = bot_move(board.copy(), to_move, rng)
        return MoveDecision(move=format_coord(point))


class LLMAgent:
    is_llm = True

    def __init__(self, agent_id: str, memory: AgentMemory, client, cap: int, feedback: str,
                 allow_reasoning_text: bool = True, log_reply_chars: int = 2000) -> None:
        self.id = agent_id
        self.memory = memory
        self.client = client
        self.cap = cap
        self.feedback = feedback
        self.allow_reasoning_text = allow_reasoning_text
        self.log_reply_chars = log_reply_chars

    def choose(self, board: Board, moves: list[str], n_opening: int, to_move: int,
               rngs: dict[str, random.Random]) -> MoveDecision:
        if not self.memory.frozen:
            raise RuntimeError("Memory must be frozen while a game is played.")
        slots = self.memory.snapshot()
        mem_text, images = memory_block(slots, self.memory.k, FEEDBACK_LABEL[self.feedback])
        prompt = mem_text + "\n\n" + current_game_block(board, moves, n_opening, to_move, self.cap)
        sys_prompt = system_prompt(self.cap, self.allow_reasoning_text)

        decision = MoveDecision(move="", n_images=len(images))
        error = None
        for attempt in range(2):                       # first reply + one retry
            text = prompt if attempt == 0 else prompt + retry_note(error)
            reply = self.client.query(text, sys_prompt, images)
            decision.llm_calls += 1
            decision.latency_s += reply.latency_s
            decision.infra_retries += reply.infra_retries
            decision.prompt_chars += len(text) + len(sys_prompt)
            decision.reply_chars += len(reply.text)
            sep = "\n---- retry ----\n" if decision.reply_text else ""
            decision.reply_text = (decision.reply_text + sep + reply.text)[: self.log_reply_chars]
            try:
                if self.allow_reasoning_text:
                    move, confidence, extra = agent_tools.parse_move_lenient(reply.text)
                    decision.had_extra_text = extra
                else:
                    move, confidence = agent_tools.parse_move(reply.text)
                if not board.is_empty(parse_coord(move)):
                    raise ValueError(f"{move} is already occupied.")
                decision.move, decision.confidence = move, confidence
                decision.retried = attempt == 1
                decision.valid_first = attempt == 0
                return decision
            except ValueError as exc:
                error = str(exc)
        decision.valid_first = False
        decision.retried = True
        decision.fallback = True
        decision.error = error
        decision.move = format_coord(rngs["fallback"].choice(board.empties()))
        return decision
