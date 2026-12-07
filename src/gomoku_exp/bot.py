"""Heuristic bot: the fixed, approximate best responder used in baseline and
evaluation games (proposal 3.2 and 4.1). No API calls.

Priority list:
  1. Win: make five if possible.
  2. Block: stop the opponent's five point.
  3. Winning threat: create an open four or a double threat.
  4. Answer an open three: occupy a point that would give the opponent an open four.
  5. Otherwise the best move by a simple pattern score.
Ties are broken with the seeded generator passed in by the game, so games are
reproducible and identical across conditions within a replicate.
"""
from __future__ import annotations

import random

from .board import DIRECTIONS, Board, Point, other
from .patterns import (FOUR, OPEN_FOUR, OPEN_THREE, classify_move, five_points,
                       five_points_near, open_three_blocks)

LEVEL_VALUE = {OPEN_FOUR: 1000, FOUR: 200, OPEN_THREE: 120, None: 0}


def _pattern_value(board: Board, color: int, point: Point) -> float:
    board.place(point, color)
    cls = classify_move(board, color, point)
    value = sum(LEVEL_VALUE[level] for level in cls.levels.values())
    if cls.double_threat:
        value += 500
    for d in DIRECTIONS:  # reward longer contiguous runs a little
        value += board.run_length(point, color, d) ** 2
    board.remove(point)
    return value


def _choose(rng: random.Random, points) -> Point:
    return rng.choice(sorted(points))


def bot_move(board: Board, color: int, rng: random.Random) -> Point:
    opp = other(color)
    mine = five_points(board, color)
    if mine:
        return _choose(rng, mine)
    theirs = five_points(board, opp)
    if theirs:
        return _choose(rng, theirs)

    candidates = board.near_empties(2)

    threats = []
    for q in candidates:
        board.place(q, color)
        strong = len(five_points_near(board, color, q)) >= 2 or classify_move(board, color, q).double_threat
        board.remove(q)
        if strong:
            threats.append(q)
    if threats:
        return _best(board, color, threats, rng)

    blocks = open_three_blocks(board, opp)
    if blocks:
        return _best(board, color, blocks, rng)

    return _best(board, color, candidates, rng)


def _best(board: Board, color: int, points, rng: random.Random) -> Point:
    centre = 7
    scored = []
    for q in points:
        own = _pattern_value(board, color, q)
        opp = _pattern_value(board, other(color), q)
        centrality = -0.01 * (abs(q[0] - centre) + abs(q[1] - centre))
        scored.append((own + 0.8 * opp + centrality, q))
    top = max(s for s, _ in scored)
    best = [q for s, q in scored if abs(s - top) < 1e-9]
    return _choose(rng, best)
