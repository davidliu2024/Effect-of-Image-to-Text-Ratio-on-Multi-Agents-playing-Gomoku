"""LLM clients. PiClient calls the real model through agent_tools.query_pi.
MockClient plays without any API call, for testing the pipeline for free."""
from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass

from . import agent_tools
from .board import BLACK, WHITE, Board, format_coord, parse_coord
from .bot import bot_move
from .config import ModelConfig


@dataclass
class LLMReply:
    text: str
    latency_s: float
    infra_retries: int


class PiClient:
    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg

    def query(self, prompt: str, system_prompt: str, images: list[str]) -> LLMReply:
        attempt = 0
        while True:
            start = time.monotonic()
            try:
                text = agent_tools.query_pi(
                    prompt, system_prompt=system_prompt, provider=self.cfg.provider,
                    model=self.cfg.model, images=images, timeout=self.cfg.timeout,
                    thinking=self.cfg.thinking,
                )
                return LLMReply(text, time.monotonic() - start, attempt)
            except agent_tools.PiCallError:
                attempt += 1
                if attempt > self.cfg.max_infra_retries:
                    raise
                time.sleep(self.cfg.retry_backoff_seconds * attempt)


class MockClient:
    """Stand-in for the model. Reads the current stones from the prompt and plays
    a mix of bot moves and random nearby moves; sometimes replies with invalid
    output so that the retry and fallback paths are exercised."""

    _STONES_RE = re.compile(r"^Stones: Black: (.*) \| White: (.*)$", re.MULTILINE)

    def __init__(self, seed: str = "mock", skill: float = 0.4, invalid_rate: float = 0.05) -> None:
        self.rng = random.Random(seed)
        self.skill = skill
        self.invalid_rate = invalid_rate

    def query(self, prompt: str, system_prompt: str, images: list[str]) -> LLMReply:
        if "transcribe" in system_prompt.lower():
            return LLMReply(self._transcribe(), 0.0, 0)
        match = list(self._STONES_RE.finditer(prompt))[-1]
        board = Board()
        black = [s for s in match.group(1).split(", ") if s]
        white = [s for s in match.group(2).split(", ") if s]
        for s in black:
            board.place(parse_coord(s), BLACK)
        for s in white:
            board.place(parse_coord(s), WHITE)
        to_move = BLACK if len(black) == len(white) else WHITE
        if self.rng.random() < self.invalid_rate:
            return LLMReply(self.rng.choice(['I will play H8.', '{"move": "Z99", "confidence": 0.5}']), 0.0, 0)
        if self.rng.random() < self.skill:
            point = bot_move(board, to_move, self.rng)
        else:
            point = self.rng.choice(board.near_empties(2))
        conf = round(self.rng.uniform(0.3, 0.95), 2)
        answer = json.dumps({"move": format_coord(point), "confidence": conf})
        if self.rng.random() < 0.5:
            answer = f"White threatens the centre, so I extend my line.\n{answer}"
        return LLMReply(answer, 0.0, 0)

    def _transcribe(self) -> str:
        pts = [format_coord((self.rng.randrange(15), self.rng.randrange(15))) for _ in range(12)]
        return json.dumps({"black": sorted(set(pts[:6])), "white": sorted(set(pts[6:]) - set(pts[:6]))})
