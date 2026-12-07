"""Prompt construction (proposal 4.2). Every call is stateless: the whole prompt
is rebuilt from rules + frozen memory + the current game."""
from __future__ import annotations

from .board import COLOR_NAME, BLACK, WHITE, Board, color_of_move, format_coord
from .memory import MemorySlot

SYSTEM_PROMPT = """You are playing freestyle Gomoku on a 15x15 board.
Rules:
- Black moves first, then the players alternate placing one stone on an empty point.
- The first player to get FIVE OR MORE stones in an unbroken line (horizontal, vertical or diagonal) wins.
- The game is a draw if nobody has five when {cap} stones are on the board.
- Each game starts from 2 pre-placed opening stones (one Black, one White).
Coordinates: a letter A-O for the column (A = left, O = right) and a number 1-15 for the row
(1 = bottom, 15 = top). H8 is the centre.

You will be shown your memory of previous games (final boards, outcomes and a referee report)
and the current game. Use your memory to play better.

{answer_format}
{{"move": "H8", "confidence": 0.62}}
- "move": an empty point, letter then number.
- "confidence": your probability (0 to 1) that this move is NOT a tactical mistake, i.e. that you
  are not missing an immediate win and not leaving the opponent's four or open three unanswered."""

PERCEPTION_SYSTEM_PROMPT = """You transcribe images of 15x15 Gomoku boards.
Columns are A-O (left to right) and rows are 1-15 (bottom to top), as labelled on the image.
Reply with ONE JSON object and nothing else: {"black": ["H8", ...], "white": ["I9", ...]}"""


STRICT_FORMAT = "Reply with ONE JSON object and nothing else, exactly in this form:"
REASONING_FORMAT = ("You may first write brief reasoning (at most 3 short sentences). Then END your reply "
                    "with ONE JSON object on its own line, exactly in this form:")


def system_prompt(cap: int, allow_reasoning_text: bool = False) -> str:
    fmt = REASONING_FORMAT if allow_reasoning_text else STRICT_FORMAT
    return SYSTEM_PROMPT.format(cap=cap, answer_format=fmt)


def memory_block(slots: tuple[MemorySlot, ...], k: int, feedback_label: str) -> tuple[str, list[str]]:
    """Text of the memory block plus the image paths to attach, in the order they
    are referenced. Every slot has the same structure; only the board differs."""
    images: list[str] = []
    n = len(slots)
    lines = [f"=== MEMORY: YOUR PREVIOUS GAMES ({n} of {k} slots filled) ==="]
    if n == 0:
        lines.append("(No previous games yet.)")
    for i, slot in enumerate(slots):
        ago = n - i
        lines.append("")
        lines.append(f"=== Game slot {i + 1} of {k} ({ago} game{'s' if ago != 1 else ''} ago) ===")
        if slot.fmt == "image":
            images.append(slot.image_path)
            lines.append(f"FINAL BOARD (image): attached image #{len(images)}")
        else:
            lines.append("FINAL BOARD (list of stones):")
            lines.append(slot.board_text)
        lines.append("OUTCOME:")
        lines.append(slot.outcome)
        lines.append(f"REFEREE REPORT ({feedback_label}):")
        lines.append(slot.report)
    return "\n".join(lines), images


def current_game_block(board: Board, moves: list[str], n_opening: int, to_move: int, cap: int) -> str:
    lines = ["=== CURRENT GAME ===",
             f"You are {COLOR_NAME[to_move]}. Stones on the board: {len(moves)} of {cap} maximum.",
             "Moves so far:"]
    for i, mv in enumerate(moves):
        tag = ", opening" if i < n_opening else ""
        lines.append(f"{i + 1:>3}. {mv} ({COLOR_NAME[color_of_move(i)]}{tag})")
    black = ", ".join(format_coord(p) for p in sorted(board.stones(BLACK)))
    white = ", ".join(format_coord(p) for p in sorted(board.stones(WHITE)))
    lines.append(f"Stones: Black: {black} | White: {white}")
    lines.append(f"It is your move as {COLOR_NAME[to_move]}. End your reply with the JSON object.")
    return "\n".join(lines)


def outcome_label(my_color: int, winner: int | None, n_stones: int, n_opening: int) -> str:
    if winner is None:
        result, how = "DRAW", "nobody made five before the stone cap"
    else:
        result = "WIN" if winner == my_color else "LOSS"
        how = f"{COLOR_NAME[winner]} made five in a row"
    return (f"You played {COLOR_NAME[my_color]} | Result: {result} | {how} | "
            f"{n_stones} stones ({n_opening} opening + {n_stones - n_opening} played)")


def retry_note(error: str) -> str:
    return (f"\n\nYOUR PREVIOUS REPLY WAS REJECTED: {error}\n"
            "Reply again, ending with one JSON object {\"move\": ..., \"confidence\": ...} naming an EMPTY point.")
