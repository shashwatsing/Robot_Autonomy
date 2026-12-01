"""Perfect-play move selection under the simulator's finite Nine Holes rules."""
from functools import lru_cache

from .game import MAX_SLIDES, Game, Move


@lru_cache(maxsize=65536)
def _score(game: Game) -> int:
    """Score from the side to move. Prefer earlier wins and later losses."""
    outcome = game.outcome
    if outcome == "draw":
        return 0
    if outcome:
        # Every placement fills a point and every slide increments the counter.
        magnitude = 1 + game.board.count(".") + MAX_SLIDES - game.slides
        return magnitude if outcome == game.turn else -magnitude
    return max(-_score(game.play(move)) for move in game.legal_moves())


def choose_move(game: Game) -> Move:
    moves = game.legal_moves()
    if not moves:
        raise ValueError("The game has ended.")
    return max(moves, key=lambda move: -_score(game.play(move)))
