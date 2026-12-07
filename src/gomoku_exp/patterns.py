"""Threat patterns, defined by what they can become in one move (proposal 4.3).

* five points  : empty points where a stone completes five or more.
* four         : a line through a stone with exactly one five point.
* open four    : a line through a stone with two or more five points (cannot be stopped).
* open three   : a line where one more stone creates an open four.

All checks are per direction (horizontal, vertical, two diagonals); the board
edge and opponent stones block lines naturally because only empty points can
be filled.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .board import DIRECTIONS, Board, Point, in_bounds, other

OPEN_FOUR, FOUR, OPEN_THREE = "open_four", "four", "open_three"
LEVEL_RANK = {OPEN_FOUR: 3, FOUR: 2, OPEN_THREE: 1, None: 0}


def five_points(board: Board, color: int) -> set[Point]:
    """All empty points where `color` would make five or more."""
    out = set()
    for point in board.empties():
        if board.makes_five(point, color):
            out.add(point)
    return out


def _line_points(point: Point, direction: tuple[int, int], reach: int) -> list[Point]:
    dc, dr = direction
    col, row = point
    pts = []
    for k in range(-reach, reach + 1):
        if k == 0:
            continue
        c, r = col + k * dc, row + k * dr
        if in_bounds(c, r):
            pts.append((c, r))
    return pts


def line_five_points(board: Board, color: int, point: Point, direction: tuple[int, int]) -> set[Point]:
    """Empty points on the line through `point` (a `color` stone) that complete a
    five-or-more run along `direction` that includes `point`."""
    dc, dr = direction
    out = set()
    for q in _line_points(point, direction, 4):
        if not board.is_empty(q):
            continue
        board.place(q, color)
        back, fwd = board.run_bounds(q, color, direction)
        if back + fwd + 1 >= 5:
            # does the run through q include `point`?
            k_point = (point[0] - q[0]) // dc if dc else (point[1] - q[1]) // dr
            if -back <= k_point <= fwd:
                out.add(q)
        board.remove(q)
    return out


def direction_level(board: Board, color: int, point: Point, direction: tuple[int, int]) -> str | None:
    """Strongest pattern of `color` through the stone at `point` along `direction`."""
    fives = line_five_points(board, color, point, direction)
    if len(fives) >= 2:
        return OPEN_FOUR
    if len(fives) == 1:
        return FOUR
    for q in _line_points(point, direction, 4):
        if not board.is_empty(q):
            continue
        board.place(q, color)
        upgraded = len(line_five_points(board, color, point, direction)) >= 2
        board.remove(q)
        if upgraded:
            return OPEN_THREE
    return None


@dataclass
class MoveClassification:
    levels: dict = field(default_factory=dict)  # direction -> level
    open_fours: int = 0
    fours: int = 0          # closed or gapped fours
    open_threes: int = 0
    double_threat: bool = False


def classify_move(board: Board, color: int, point: Point) -> MoveClassification:
    """Patterns created by the stone of `color` just placed at `point`."""
    result = MoveClassification()
    for d in DIRECTIONS:
        level = direction_level(board, color, point, d)
        result.levels[d] = level
        if level == OPEN_FOUR:
            result.open_fours += 1
        elif level == FOUR:
            result.fours += 1
        elif level == OPEN_THREE:
            result.open_threes += 1
    threats = result.open_fours + result.fours + result.open_threes
    # four-four, four-three or three-three in different directions
    result.double_threat = threats >= 2
    return result


def is_unstoppable(board: Board, color: int) -> bool:
    """`color` has two or more different five points (open four or double four)
    and the opponent cannot win immediately."""
    return len(five_points(board, color)) >= 2 and not five_points(board, other(color))


def open_three_blocks(board: Board, color: int) -> set[Point]:
    """Empty points where `color` would create two or more five points,
    i.e. points that turn an open three into an open four. Occupying one of
    them is how the opponent answers an open three."""
    out = set()
    for q in board.near_empties(2):
        board.place(q, color)
        if len(five_points_near(board, color, q)) >= 2:
            out.add(q)
        board.remove(q)
    return out


def five_points_near(board: Board, color: int, point: Point) -> set[Point]:
    """Five points of `color` on the four lines through `point` (fast local check)."""
    out = set()
    for d in DIRECTIONS:
        for q in _line_points(point, d, 4):
            if board.is_empty(q) and board.makes_five(q, color):
                out.add(q)
    return out
