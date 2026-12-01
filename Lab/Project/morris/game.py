"""Nine Holes project rules. Points are numbered 1–9 in row-major order."""
from dataclasses import dataclass
from typing import Optional

LINES = (
    (1, 2, 3), (4, 5, 6), (7, 8, 9),
    (1, 4, 7), (2, 5, 8), (3, 6, 9),
    (1, 5, 9), (3, 5, 7),
)
OTHER = {"human": "robot", "robot": "human"}
MAX_SLIDES = 12
Move = tuple[int, ...]  # (destination,) or (source, destination)


@dataclass(frozen=True)
class Game:
    board: tuple[str, ...] = (".",) * 9
    turn: str = "human"
    slides: int = 0

    @property
    def phase(self) -> str:
        return "movement" if self.board.count(".") == 3 else "placement"

    def _candidates(self) -> tuple[Move, ...]:
        empty = [i for i, piece in enumerate(self.board, 1) if piece == "."]
        if self.phase == "placement":
            return tuple((i,) for i in empty)
        return tuple((i, j) for i, piece in enumerate(self.board, 1)
                     if piece == self.turn for j in empty)

    @property
    def outcome(self) -> Optional[str]:
        for a, b, c in LINES:
            piece = self.board[a - 1]
            if piece != "." and piece == self.board[b - 1] == self.board[c - 1]:
                return piece
        if self.slides >= MAX_SLIDES:
            return "draw"
        return None

    def legal_moves(self) -> tuple[Move, ...]:
        return () if self.outcome else self._candidates()

    def play(self, move: Move) -> "Game":
        if move not in self.legal_moves():
            raise ValueError(f"Illegal {self.phase} move: {move}")
        board = list(self.board)
        if len(move) == 2:
            board[move[0] - 1] = "."
        board[move[-1] - 1] = self.turn
        return Game(tuple(board), OTHER[self.turn], self.slides + int(len(move) == 2))

    def diagram(self) -> str:
        symbols = {"human": "H", "robot": "R"}
        cells = [symbols.get(piece, str(i)) for i, piece in enumerate(self.board, 1)]
        return "\n".join(" ".join(cells[i:i + 3]) for i in (0, 3, 6))


def format_move(move: Move) -> str:
    return " ".join(map(str, move))


def parse_move(answer: str, game: Game) -> Move:
    words = answer.split()
    if len(words) not in (1, 2) or any(w not in tuple("123456789") for w in words):
        raise ValueError("Use one point number for placement or two to move a piece.")
    move = tuple(map(int, words))
    if move not in game.legal_moves():
        raise ValueError(f"{format_move(move)} is not a legal {game.phase} move.")
    return move
