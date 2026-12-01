"""
Shifting tic-tac-toe: board geometry on the table (robot base frame) and the game logic.

Rules: each player has 3 blocks. Players first take turns placing their 3 blocks. After that a turn
is: pick up one of your own blocks and move it to a free cell. Three in a line wins.

Cells are numbered as the HUMAN player sees them (the human stands opposite the robot):

              robot base
         7 | 8 | 9
        ---+---+---
  -y     4 | 5 | 6     +y        (robot frame: +x points from the robot toward the human)
        ---+---+---
         1 | 2 | 3
             human

Index i = 0..8 corresponds to cell number i + 1.
"""
import random
from functools import lru_cache
import numpy as np

import scene

# ---------- Geometry (m, robot base frame) ----------
BOARD_CENTER = np.array([0.51, 0.00])    # x, y of cell 5
CELL = 0.08                              # cell pitch: 4 cm gap between neighbouring blocks; the
                                         # gripper opens only 6 cm so the fingers fit in the gaps

# Robot's 3 blocks start as ONE STACK on the table on the robot's right (between board and shelf).
STACK_XY = np.array([0.42, -0.22])
N_PIECES = 3

BLOCK_Z = scene.TABLE_Z + scene.BLOCK_HALF          # block center height on the table
BLOCK_TOP = scene.TABLE_Z + 2 * scene.BLOCK_HALF    # top face of a block on the table (0.055)

# ---------- Poking ----------
POKE_ABOVE = 0.12     # fingertip height above the table where every poke starts / ends (m)
POKE_DEPTH = 0.005    # fingertip target height above the table at the bottom of a poke (m):
                      # 3.5 cm below the top of a block, so "block" and "empty" end far apart
# A poke stalls on the block top (0.055) if a block is there, else goes down to about
# TABLE_Z + POKE_DEPTH (0.020). Ending above the midpoint (0.0375) means "occupied".
POKE_THRESHOLD = 0.5 * (BLOCK_TOP + scene.TABLE_Z + POKE_DEPTH)
POKE_FORCE_STOP = 5.0  # N: change of the external force (estimated from the joint torques) that
                       # means contact and stops the poke (3 readings in a row)



def cell_xy(i):
    r, c = divmod(i, 3)       # r: 0 = row nearest the human (far from the robot); c: 0 = human's left (-y)
    return BOARD_CENTER + np.array([(1 - r) * CELL, (c - 1) * CELL])


def cell_center(i):
    x, y = cell_xy(i)
    return np.array([x, y, BLOCK_Z])


def stack_center(level):
    """Center of the block at `level` of the robot's start stack (0 = on the table, 2 = top)."""
    return np.array([STACK_XY[0], STACK_XY[1], BLOCK_Z + 2 * scene.BLOCK_HALF * level])


# ---------- Game logic ----------
EMPTY, ROBOT, HUMAN = ".", "R", "H"
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
ADJACENT_ONLY = False      # False: a block may move to ANY free cell. True: only to a neighbouring
                           # cell (including diagonals).
SEARCH_DEPTH = 8           # plies the robot looks ahead (the shifting game has no natural end)
MAX_TURNS = 40             # the game is called a draw after this many turns


def winner(b):
    for a, c, d in LINES:
        if b[a] != EMPTY and b[a] == b[c] == b[d]:
            return b[a]
    return None


def empty_cells(b):
    return [i for i in range(9) if b[i] == EMPTY]


def cells_of(b, p):
    return [i for i in range(9) if b[i] == p]


def other(p):
    return HUMAN if p == ROBOT else ROBOT


def adjacent(i, j):
    return max(abs(i // 3 - j // 3), abs(i % 3 - j % 3)) == 1


def legal_moves(b, p):
    """Moves are (from, to). from = None while the player still has blocks to place."""
    free = empty_cells(b)
    if b.count(p) < N_PIECES:
        return [(None, t) for t in free]
    return [(f, t) for f in cells_of(b, p) for t in free if not ADJACENT_ONLY or adjacent(f, t)]


def apply_move(b, p, move):
    b = list(b)
    f, t = move
    if f is not None:
        b[f] = EMPTY
    b[t] = p
    return b


@lru_cache(maxsize=None)
def _value(s, to_move, depth):
    """Depth-limited minimax value of position s for ROBOT: > 0 robot wins (bigger = sooner),
    < 0 human wins, 0 = nobody wins within `depth` plies."""
    b = list(s)
    w = winner(b)
    if w is not None:
        return (1 + depth) * (1 if w == ROBOT else -1)
    if depth == 0:
        return 0
    moves = legal_moves(b, to_move)
    if not moves:
        return 0
    vals = [_value("".join(apply_move(b, to_move, m)), other(to_move), depth - 1) for m in moves]
    return max(vals) if to_move == ROBOT else min(vals)


def move_values(b, player):
    """Value (from ROBOT's point of view) of every legal move of `player`."""
    return {m: _value("".join(apply_move(b, player, m)), other(player), SEARCH_DEPTH - 1)
            for m in legal_moves(b, player)}


def best_robot_move(b, rng=random):
    vals = move_values(b, ROBOT)
    best = max(vals.values())
    return rng.choice([m for m, v in vals.items() if v == best])


PREFERENCE = [4, 0, 2, 6, 8, 1, 3, 5, 7]   # center, corners, edges (tie-break)


def likely_human_moves(b):
    """The human's legal moves, most likely first (best for the human first)."""
    vals = move_values(b, HUMAN)
    return sorted(vals, key=lambda m: (vals[m], PREFERENCE.index(m[1])))


def show(b):
    sym = {ROBOT: "X", HUMAN: "O"}
    rows = [" " + " | ".join(sym.get(b[3 * r + c], str(3 * r + c + 1)) for c in range(3)) for r in (2, 1, 0)]
    return "    (robot)\n" + "\n---+---+---\n".join(rows) + "\n    (human)      X = robot, O = human"
