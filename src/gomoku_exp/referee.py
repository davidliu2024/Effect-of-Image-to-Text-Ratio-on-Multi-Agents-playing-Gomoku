"""Referee (proposal 4.3 and State 13): replays a finished game from its ordered
move list and returns outcome, tactical mistakes, created patterns, shaped
score, conversion of unstoppable positions, and the two report texts."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

from .board import BLACK, WHITE, COLOR_NAME, Board, color_of_move, format_coord, other, parse_coord
from .patterns import classify_move, five_points, is_unstoppable

POINTS = {
    "win": 20,
    "loss": -20,
    "missed_win": -15,
    "missed_block": -10,
    "unanswered_three": -5,
    "open_four": 10,
    "double_threat": 10,
    "open_three": 5,
}


@dataclass
class Event:
    move_no: int            # 1-based index in the full stone sequence (opening included)
    kind: str               # missed_win | missed_block | unanswered_three | open_four | open_three | double_threat
    played: str
    detail: str
    points: int
    is_mistake: bool


@dataclass
class PlayerAnalysis:
    color: int
    outcome: int = 0                      # +1 win, 0 draw, -1 loss
    n_moves: int = 0                      # stones this player chose (opening excluded)
    events: list = field(default_factory=list)
    open_fours: int = 0
    fours: int = 0
    open_threes: int = 0
    double_threats: int = 0
    first_unstoppable_move: int | None = None
    converted: bool | None = None         # None if never unstoppable
    shaped_score: int = 0

    @property
    def missed_wins(self) -> int:
        return sum(e.kind == "missed_win" for e in self.events)

    @property
    def missed_blocks(self) -> int:
        return sum(e.kind == "missed_block" for e in self.events)

    @property
    def unanswered_threes(self) -> int:
        return sum(e.kind == "unanswered_three" for e in self.events)

    @property
    def mistake_moves(self) -> list[int]:
        return sorted({e.move_no for e in self.events if e.is_mistake})


@dataclass
class GameAnalysis:
    moves: list
    n_opening: int
    winner: int | None
    winning_line: list | None
    n_stones: int
    players: dict

    def report_total(self, color: int) -> str:
        p = self.players[color]
        return f"TOTAL SCORE: {p.shaped_score:+d} (Result: {_result_word(p.outcome)})"

    def report_detail(self, color: int) -> str:
        p = self.players[color]
        lines = []
        for e in sorted(p.events, key=lambda e: e.move_no):
            label = e.kind.replace("_", " ").upper()
            lines.append(f"- Move {e.move_no}: {label}. {e.detail}  {e.points:+d}")
        if p.outcome == 1:
            lines.append(f"- Win.  {POINTS['win']:+d}")
        elif p.outcome == -1:
            lines.append(f"- Loss.  {POINTS['loss']:+d}")
        else:
            lines.append("- Draw (stone cap reached).  +0")
        lines.append(f"TOTAL SCORE: {p.shaped_score:+d}")
        o = self.players[other(color)]
        lines.append(
            "Patterns created (you / opponent): "
            f"open fours {p.open_fours}/{o.open_fours} · fours {p.fours}/{o.fours} · "
            f"open threes {p.open_threes}/{o.open_threes} · double threats {p.double_threats}/{o.double_threats}"
        )
        return "\n".join(lines)


def _result_word(outcome: int) -> str:
    return {1: "WIN", 0: "DRAW", -1: "LOSS"}[outcome]


def _fmt(points) -> str:
    return " or ".join(format_coord(p) for p in sorted(points))


def analyze_game(moves: list[str], n_opening: int) -> GameAnalysis:
    board = Board()
    players = {BLACK: PlayerAnalysis(BLACK), WHITE: PlayerAnalysis(WHITE)}
    pre_state = {}  # move index -> (mover had a win, mover faced a four)
    winner = None
    winning_line = None

    for i, mv in enumerate(moves):
        color = color_of_move(i)
        point = parse_coord(mv)
        move_no = i + 1
        me = players[color]
        chosen = i >= n_opening

        if chosen:
            me.n_moves += 1
            my_wins = five_points(board, color)
            opp_wins = five_points(board, other(color))
            pre_state[i] = (bool(my_wins), bool(opp_wins))
            if my_wins and point not in my_wins:
                me.events.append(Event(move_no, "missed_win", mv,
                                       f"You could have made five at {_fmt(my_wins)}; you played {mv}.",
                                       POINTS["missed_win"], True))
            elif not my_wins and len(opp_wins) == 1 and point not in opp_wins:
                me.events.append(Event(move_no, "missed_block", mv,
                                       f"{COLOR_NAME[other(color)]} could make five at {_fmt(opp_wins)}; you played {mv}.",
                                       POINTS["missed_block"], True))

        board.place(point, color)

        if board.makes_five(point, color):
            winner = color
            winning_line = [format_coord(p) for p in board.winning_line(point, color)]
            break

        if chosen:
            cls = classify_move(board, color, point)
            me.open_fours += cls.open_fours
            me.fours += cls.fours
            me.open_threes += cls.open_threes
            for _ in range(cls.open_fours):
                me.events.append(Event(move_no, "open_four", mv, f"Open four created with {mv}.",
                                       POINTS["open_four"], False))
            for _ in range(cls.open_threes):
                me.events.append(Event(move_no, "open_three", mv, f"Open three created with {mv}.",
                                       POINTS["open_three"], False))
            if cls.double_threat:
                me.double_threats += 1
                me.events.append(Event(move_no, "double_threat", mv, f"Double threat created with {mv}.",
                                       POINTS["double_threat"], False))
            # the previous mover failed to answer an open three
            prev = i - 1
            if cls.open_fours > 0 and prev >= n_opening:
                had_win, faced_four = pre_state.get(prev, (False, False))
                if not had_win and not faced_four:
                    prev_mv = moves[prev]
                    players[other(color)].events.append(Event(
                        prev + 1, "unanswered_three", prev_mv,
                        f"{COLOR_NAME[color]} had an open three; you played {prev_mv} and "
                        f"{COLOR_NAME[color]} made an open four at move {move_no}.",
                        POINTS["unanswered_three"], True))

        if players[color].first_unstoppable_move is None and is_unstoppable(board, color):
            players[color].first_unstoppable_move = move_no

    n_stones = board.count
    for color, p in players.items():
        if winner is None:
            p.outcome = 0
        else:
            p.outcome = 1 if winner == color else -1
        if p.first_unstoppable_move is not None:
            p.converted = winner == color
        p.shaped_score = sum(e.points for e in p.events)
        if p.outcome == 1:
            p.shaped_score += POINTS["win"]
        elif p.outcome == -1:
            p.shaped_score += POINTS["loss"]

    return GameAnalysis(moves=list(moves), n_opening=n_opening, winner=winner,
                        winning_line=winning_line, n_stones=n_stones, players=players)


def player_record(analysis: GameAnalysis, color: int) -> dict:
    """Flat summary for games.jsonl."""
    p = analysis.players[color]
    return {
        "outcome": p.outcome,
        "n_moves": p.n_moves,
        "missed_wins": p.missed_wins,
        "missed_blocks": p.missed_blocks,
        "unanswered_threes": p.unanswered_threes,
        "errors": p.missed_wins + p.missed_blocks + p.unanswered_threes,
        "open_fours": p.open_fours,
        "fours": p.fours,
        "open_threes": p.open_threes,
        "double_threats": p.double_threats,
        "first_unstoppable_move": p.first_unstoppable_move,
        "converted": p.converted,
        "shaped_score": p.shaped_score,
        "mistake_moves": p.mistake_moves,
        "events": [asdict(e) for e in p.events],
    }
