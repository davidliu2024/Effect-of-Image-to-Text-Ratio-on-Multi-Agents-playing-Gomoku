"""15 x 15 freestyle Gomoku board and coordinate helpers.

Coordinates: columns A-O (left to right), rows 1-15 (bottom to top).
H8 is the centre point. Internally a point is (col, row) with 0-based indices.
"""
from __future__ import annotations

import re

SIZE = 15
COLS = "ABCDEFGHIJKLMNO"
EMPTY, BLACK, WHITE = 0, 1, 2
DIRECTIONS: tuple[tuple[int, int], ...] = ((1, 0), (0, 1), (1, 1), (1, -1))
COLOR_NAME = {BLACK: "Black", WHITE: "White"}

Point = tuple[int, int]
_COORD_RE = re.compile(r"^([A-Oa-o])(1[0-5]|[1-9])$")


def other(color: int) -> int:
    return WHITE if color == BLACK else BLACK


def parse_coord(text: str) -> Point:
    """'H8' -> (7, 7). Raises ValueError for anything that is not A-O + 1-15."""
    if not isinstance(text, str):
        raise ValueError("Coordinate must be a string such as 'H8'.")
    match = _COORD_RE.match(text.strip())
    if not match:
        raise ValueError(f"'{text}' is not a coordinate between A1 and O15.")
    return COLS.index(match.group(1).upper()), int(match.group(2)) - 1


def format_coord(point: Point) -> str:
    col, row = point
    return f"{COLS[col]}{row + 1}"


def in_bounds(col: int, row: int) -> bool:
    return 0 <= col < SIZE and 0 <= row < SIZE


def color_of_move(index: int) -> int:
    """Stones alternate Black, White, ... starting with index 0 (opening included)."""
    return BLACK if index % 2 == 0 else WHITE


class Board:
    def __init__(self) -> None:
        self.grid = [[EMPTY] * SIZE for _ in range(SIZE)]  # grid[row][col]
        self.count = 0

    # ----- basic access -------------------------------------------------
    def copy(self) -> "Board":
        new = Board()
        new.grid = [r[:] for r in self.grid]
        new.count = self.count
        return new

    def get(self, point: Point) -> int:
        col, row = point
        return self.grid[row][col]

    def is_empty(self, point: Point) -> bool:
        return self.get(point) == EMPTY

    def place(self, point: Point, color: int) -> None:
        if not in_bounds(*point):
            raise ValueError(f"{point} is off the board.")
        if not self.is_empty(point):
            raise ValueError(f"{format_coord(point)} is already occupied.")
        col, row = point
        self.grid[row][col] = color
        self.count += 1

    def remove(self, point: Point) -> None:
        col, row = point
        if self.grid[row][col] != EMPTY:
            self.grid[row][col] = EMPTY
            self.count -= 1

    def empties(self) -> list[Point]:
        return [(c, r) for r in range(SIZE) for c in range(SIZE) if self.grid[r][c] == EMPTY]

    def stones(self, color: int) -> list[Point]:
        return [(c, r) for r in range(SIZE) for c in range(SIZE) if self.grid[r][c] == color]

    def is_full(self) -> bool:
        return self.count == SIZE * SIZE

    def near_empties(self, distance: int = 2) -> list[Point]:
        """Empty points within `distance` of any stone (centre if the board is empty)."""
        if self.count == 0:
            return [(7, 7)]
        out = set()
        for r in range(SIZE):
            for c in range(SIZE):
                if self.grid[r][c] == EMPTY:
                    continue
                for dr in range(-distance, distance + 1):
                    for dc in range(-distance, distance + 1):
                        cc, rr = c + dc, r + dr
                        if in_bounds(cc, rr) and self.grid[rr][cc] == EMPTY:
                            out.add((cc, rr))
        return sorted(out)

    # ----- runs and wins -------------------------------------------------
    def run_bounds(self, point: Point, color: int, direction: tuple[int, int]) -> tuple[int, int]:
        """Extent of the contiguous run of `color` through `point` along `direction`,
        treating `point` itself as `color`. Returns (steps backward, steps forward)."""
        dc, dr = direction
        col, row = point
        back = 0
        c, r = col - dc, row - dr
        while in_bounds(c, r) and self.grid[r][c] == color:
            back += 1
            c, r = c - dc, r - dr
        fwd = 0
        c, r = col + dc, row + dr
        while in_bounds(c, r) and self.grid[r][c] == color:
            fwd += 1
            c, r = c + dc, r + dr
        return back, fwd

    def run_length(self, point: Point, color: int, direction: tuple[int, int]) -> int:
        back, fwd = self.run_bounds(point, color, direction)
        return back + fwd + 1

    def makes_five(self, point: Point, color: int) -> bool:
        """Would a `color` stone at `point` complete five or more (freestyle)?"""
        return any(self.run_length(point, color, d) >= 5 for d in DIRECTIONS)

    def winning_line(self, point: Point, color: int) -> list[Point] | None:
        """Points of the five-or-more run through `point` (stone assumed present)."""
        for d in DIRECTIONS:
            back, fwd = self.run_bounds(point, color, d)
            if back + fwd + 1 >= 5:
                dc, dr = d
                col, row = point
                return [(col + k * dc, row + k * dr) for k in range(-back, fwd + 1)]
        return None
