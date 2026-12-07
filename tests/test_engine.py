import random

import pytest

from gomoku_exp.board import BLACK, WHITE, Board, format_coord, parse_coord
from gomoku_exp.bot import bot_move
from gomoku_exp.patterns import (FOUR, OPEN_FOUR, OPEN_THREE, classify_move, direction_level,
                                 five_points, is_unstoppable)
from gomoku_exp.referee import analyze_game


def board_with(black=(), white=()):
    b = Board()
    for s in black:
        b.place(parse_coord(s), BLACK)
    for s in white:
        b.place(parse_coord(s), WHITE)
    return b


# ----- board ---------------------------------------------------------------
def test_coords_roundtrip():
    assert parse_coord("H8") == (7, 7)
    assert parse_coord("a1") == (0, 0)
    assert format_coord((14, 14)) == "O15"
    for bad in ["P1", "A0", "A16", "H 8", "", "8H"]:
        with pytest.raises(ValueError):
            parse_coord(bad)


def test_five_and_overline_win():
    b = board_with(black=["D8", "E8", "F8", "G8"])
    assert b.makes_five(parse_coord("H8"), BLACK)
    b2 = board_with(black=["C8", "D8", "E8", "F8", "H8"])  # G8 makes six: freestyle win
    assert b2.makes_five(parse_coord("G8"), BLACK)


def test_diagonal_win():
    b = board_with(black=["D4", "E5", "F6", "G7"])
    assert b.makes_five(parse_coord("H8"), BLACK)


# ----- patterns ------------------------------------------------------------
H = (1, 0)


def test_open_four():
    b = board_with(black=["E8", "F8", "G8", "H8"])
    assert direction_level(b, BLACK, parse_coord("H8"), H) == OPEN_FOUR
    assert is_unstoppable(b, BLACK)


def test_closed_four_blocked_by_edge_and_stone():
    b = board_with(black=["A8", "B8", "C8", "D8"])
    assert direction_level(b, BLACK, parse_coord("D8"), H) == FOUR
    b = board_with(black=["E8", "F8", "G8", "H8"], white=["D8"])
    assert direction_level(b, BLACK, parse_coord("H8"), H) == FOUR


def test_gapped_four():
    b = board_with(black=["E8", "F8", "H8", "I8"])
    assert direction_level(b, BLACK, parse_coord("I8"), H) == FOUR
    assert five_points(b, BLACK) == {parse_coord("G8")}


def test_open_threes():
    b = board_with(black=["F8", "G8", "H8"])
    assert direction_level(b, BLACK, parse_coord("H8"), H) == OPEN_THREE
    b = board_with(black=["F8", "H8", "I8"])           # _X_XX_
    assert direction_level(b, BLACK, parse_coord("I8"), H) == OPEN_THREE


def test_blocked_three_is_not_open():
    b = board_with(black=["F8", "G8", "H8"], white=["E8", "I8"])
    assert direction_level(b, BLACK, parse_coord("H8"), H) is None


def test_double_threat():
    b = board_with(black=["F8", "G8", "H9", "H10"])
    b.place(parse_coord("H8"), BLACK)                  # three across + three up
    assert classify_move(b, BLACK, parse_coord("H8")).double_threat


# ----- referee -------------------------------------------------------------
def test_referee_missed_win_and_block():
    # opening H8 (B), A1 (W); Black builds a four, White ignores it, Black misses the win.
    moves = ["H8", "A1", "I8", "A3", "J8", "A5", "K8", "A7",  # Black has H8-K8 open four
             "B15",  # Black (move 9) misses the win at G8 / L8
             "A9",   # White (move 10) misses the block (Black still has two five points -> unblockable, not flagged)
             "L8"]   # Black wins
    a = analyze_game(moves, n_opening=2)
    black, white = a.players[BLACK], a.players[WHITE]
    assert a.winner == BLACK
    assert black.missed_wins == 1 and black.outcome == 1 and white.outcome == -1
    assert black.first_unstoppable_move == 7 and black.converted is True
    assert white.unanswered_threes >= 1   # White ignored Black's open three


def test_referee_missed_block_single_point():
    moves = ["H8", "G8", "I8", "A1", "J8", "A3", "K8",   # Black four H8-K8 closed by G8 -> five point L8
             "A5",   # White misses the block at L8
             "L8"]
    a = analyze_game(moves, n_opening=2)
    assert a.players[WHITE].missed_blocks == 1
    assert a.winner == BLACK
    assert "MISSED BLOCK" in a.report_detail(WHITE)


def test_draw_has_zero_outcome():
    moves = ["H8", "H9", "A1", "O15"]
    a = analyze_game(moves, n_opening=2)
    assert a.winner is None and a.players[BLACK].outcome == 0


# ----- bot -----------------------------------------------------------------
def test_bot_wins_when_possible():
    b = board_with(black=["E8", "F8", "G8", "H8"], white=["A1", "A2", "A3", "A4"])
    assert bot_move(b, BLACK, random.Random(0)) in {parse_coord("D8"), parse_coord("I8")}


def test_bot_blocks_four():
    b = board_with(black=["E8", "F8", "G8", "H8"], white=["D8", "A2"])
    assert bot_move(b, WHITE, random.Random(0)) == parse_coord("I8")


def test_bot_answers_open_three():
    b = board_with(black=["F8", "G8", "H8"], white=["A1", "A3"])
    move = bot_move(b, WHITE, random.Random(0))
    assert move in {parse_coord(s) for s in ["E8", "I8", "D8", "J8"]}
