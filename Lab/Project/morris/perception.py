"""Infer one legal human move from binary occupancy readings."""
from .game import Game, Move


class InconsistentMove(ValueError):
    pass


def sense_move(game: Game, occupied, verify=False, order=(), confirm_destination=False) -> Move:
    """Use elimination assuming one legal move, or verify the entire board."""
    candidates = game.legal_moves()
    if game.turn != "human" or not candidates:
        raise ValueError("Sensing requires a live human turn.")
    readings = {}

    def read(point):
        if point not in readings:
            readings[point] = occupied(point)
        return readings[point]

    def changed(points, expected, require_hit=False):
        possible = set(points)
        ordered = [p for p in dict.fromkeys((*order, *sorted(possible))) if p in possible]
        for point in (ordered if require_hit else ordered[:-1]):
            if read(point) == expected:
                return point
        if require_hit:
            raise InconsistentMove("No new block detected at any legal destination.")
        return ordered[-1]

    dest = changed((move[-1] for move in candidates), True, confirm_destination)
    if game.phase == "placement":
        move = (dest,)
    else:
        source = changed((move[0] for move in candidates if move[-1] == dest), False)
        move = (source, dest)
    if verify:
        after = game.play(move)
        for point, piece in enumerate(after.board, 1):
            if read(point) != (piece != "."):
                raise InconsistentMove(f"Occupancy at {point} contradicts inferred move {move}.")
    return move
