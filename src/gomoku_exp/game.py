"""Game sub-machine (proposal States 10-14). Plays one game, logs every move,
runs the referee and logs one row per player."""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from .board import BLACK, COLOR_NAME, WHITE, Board, color_of_move, other, parse_coord
from .logs import UnitLog
from .referee import GameAnalysis, analyze_game, player_record

# State numbers, for readers matching the code to the proposal
S10_GAME_START, S11_CHOOSE, S12_PLACE_CHECK, S13_REFEREE, S14_RETURN = 10, 11, 12, 13, 14


@dataclass
class GameOutcome:
    game_id: str
    moves: list
    analysis: GameAnalysis
    board: Board


def play_game(black, white, opening: list[str], cap: int, context: dict, log: UnitLog,
              rngs: dict[str, random.Random]) -> GameOutcome:
    players = {BLACK: black, WHITE: white}
    game_id = context["game_id"]
    state = S10_GAME_START
    board = Board()
    moves: list[str] = []
    mover = BLACK
    decision = None

    while state != S14_RETURN:
        if state == S10_GAME_START:
            for i, s in enumerate(opening):
                board.place(parse_coord(s), color_of_move(i))
                moves.append(s)
            mover = BLACK if len(moves) % 2 == 0 else WHITE
            state = S11_CHOOSE

        elif state == S11_CHOOSE:
            player = players[mover]
            decision = player.choose(board, moves, len(opening), mover, rngs)
            log.write("moves", {
                **context,
                "move_no": len(moves) + 1,
                "player_id": player.id,
                "is_llm": player.is_llm,
                "color": COLOR_NAME[mover],
                **asdict(decision),
            })
            state = S12_PLACE_CHECK

        elif state == S12_PLACE_CHECK:
            point = parse_coord(decision.move)
            board.place(point, mover)
            moves.append(decision.move)
            if board.makes_five(point, mover) or len(moves) >= cap:
                state = S13_REFEREE
            else:
                mover = other(mover)
                state = S11_CHOOSE

        elif state == S13_REFEREE:
            analysis = analyze_game(moves, n_opening=len(opening))
            for color in (BLACK, WHITE):
                opp = players[other(color)]
                log.write("games", {
                    **context,
                    "player_id": players[color].id,
                    "is_llm": players[color].is_llm,
                    "opponent_id": opp.id,
                    "color": COLOR_NAME[color],
                    "winner": COLOR_NAME.get(analysis.winner),
                    "winning_line": analysis.winning_line,
                    "n_stones": analysis.n_stones,
                    "opening": opening,
                    "moves": moves,
                    **player_record(analysis, color),
                })
            state = S14_RETURN

    return GameOutcome(game_id=game_id, moves=moves, analysis=analysis, board=board)
