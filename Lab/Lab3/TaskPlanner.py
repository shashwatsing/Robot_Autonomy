"""
Symbolic layer for Lab 3: which colour of block sits at each location.

A state is a dict {location: 'R' | 'B' | None} over all 17 locations.
Grid cells are keyed (row, col), side slots (color, i). Blocks of the same
colour are interchangeable, so the state stores colours, not block names.
"""
import heapq
import itertools
import time
from collections import namedtuple

import numpy as np

from Environment import GRID_POSITIONS, SIDE_SLOTS

RED, BLUE, EMPTY = "R", "B", None
COLOR_CODE = {"Red": RED, "Blue": BLUE}   # Environment colour name -> state symbol

GRID_CELLS = sorted(GRID_POSITIONS)        # (row, col); row 0 = far row, col 0 = robot's left
SLOTS = list(SIDE_SLOTS)                   # (color, i)
LOCATION_ORDER = GRID_CELLS + SLOTS        # fixed order, used to hash states

# Figure 2 of the handout, drawn as seen from above with the robot at the bottom.
# '.' = empty cell. Row 0 is the far row, column 0 the robot's left.
PATTERNS = {
    "pickaxe": ["BBB",
                ".R.",
                ".R."],
    "axe":     ["BB.",
                "BR.",
                ".R."],
    "box":     ["BRB",
                "R.R",
                "BRB"],
    "bow":     ["BR.",
                "B.R",
                "BR."],
}
PATTERN_ORDER = ["pickaxe", "axe", "box", "bow"]

# Top-grasp yaws, same convention as Grasps.top_down (checked in MuJoCo):
YAW_ALONG_Y = 0.0        # fingers open along world y -> they sweep the cells left/right (col +- 1)
YAW_ALONG_X = np.pi/2    # fingers open along world x -> they sweep the cells in front/behind (row +- 1)


def is_slot(loc):
    '''Side slots are keyed (color, i); grid cells (row, col)'''
    return isinstance(loc[0], str)


def start_state():
    '''Figure 1: every side slot holds a block of its own colour, the grid is empty'''
    state = {loc: EMPTY for loc in LOCATION_ORDER}
    for color, i in SLOTS:
        state[(color, i)] = COLOR_CODE[color]
    return state


def pattern_goal(rows):
    '''
    inputs: pattern as 3 strings of 3 characters from {'R', 'B', '.'}
    outputs: {(row, col): 'R' | 'B' | None} for all 9 grid cells
    '''
    assert len(rows) == 3 and all(len(r) == 3 for r in rows), "pattern must be 3x3"
    goal = {}
    for row, line in enumerate(rows):
        for col, ch in enumerate(line):
            assert ch in "RB.", f"bad pattern character {ch!r}"
            goal[(row, col)] = EMPTY if ch == "." else ch
    return goal


def is_goal(state, goal):
    '''The grid must match exactly -- cells that should be empty must be empty'''
    return all(state[cell] == goal[cell] for cell in GRID_CELLS)


def enough_blocks(state, goal):
    '''Quick infeasibility check: the pattern can't use more blocks of a colour than exist'''
    for color in (RED, BLUE):
        have = sum(1 for v in state.values() if v == color)
        need = sum(1 for v in goal.values() if v == color)
        if need > have:
            return False
    return True


def apply_move(state, src, dst):
    '''New state with the block at src moved to the empty location dst (state itself is unchanged)'''
    assert state[src] is not EMPTY, f"no block at {src}"
    assert state[dst] is EMPTY, f"{dst} is occupied"
    new = dict(state)
    new[dst], new[src] = state[src], EMPTY
    return new


def cell_free(state, row, col):
    '''True if (row, col) has no block. Off the grid counts as free -- nothing is there to hit.'''
    if not (0 <= row < 3 and 0 <= col < 3):
        return True
    return state[(row, col)] is EMPTY


def valid_yaws(state, loc):
    '''
    Top-grasp yaws whose open fingers miss every other block, for a pick or a place at loc.
    Only the neighbours of loc matter (never loc itself), so the same call works for both:
    picking the block at loc, or placing one into the empty loc.
    outputs: list of yaws (subset of [YAW_ALONG_Y, YAW_ALONG_X]); empty list = not allowed
    '''
    if is_slot(loc):
        # Side slots: open the fingers along x (yaw 90). The hand is ~20 cm wide along the
        # finger axis; along y it would reach toward the shelves, along x it stays parallel
        # to them. Slots are 9 cm apart, so the fingers clear the next slot by ~14 mm.
        return [YAW_ALONG_X]
    row, col = loc
    yaws = []
    if cell_free(state, row, col - 1) and cell_free(state, row, col + 1):
        yaws.append(YAW_ALONG_Y)
    if cell_free(state, row - 1, col) and cell_free(state, row + 1, col):
        yaws.append(YAW_ALONG_X)
    return yaws


def can_pick(state, loc):
    return state[loc] is not EMPTY and len(valid_yaws(state, loc)) > 0


def can_place(state, loc):
    return state[loc] is EMPTY and len(valid_yaws(state, loc)) > 0


# ---------------------------------------------------------------------------
# Step 4: A* search over symbolic states
# ---------------------------------------------------------------------------

# One pick-and-place. The yaw lists are what Step 5 turns into grasp candidates.
Move = namedtuple("Move", ["src", "dst", "color", "pick_yaws", "place_yaws"])


def slot_color(loc):
    '''("Red", 2) -> 'R' -- which colour a side slot stores'''
    return COLOR_CODE[loc[0]]


def successors(state):
    '''
    Every legal single move from state.
    outputs: list of (Move, next_state)
    Rules:
      - pick needs a valid yaw at src; place needs a valid yaw at dst, checked with the
        block already lifted out of src (it's in the hand, not on the table)
      - a block can go back to a side slot only on its own colour's side
      - slot -> slot moves are skipped: they never help
    '''
    out = []
    for src in LOCATION_ORDER:
        color = state[src]
        if color is EMPTY:
            continue
        pick_yaws = valid_yaws(state, src)
        if not pick_yaws:
            continue
        lifted = dict(state)
        lifted[src] = EMPTY
        for dst in LOCATION_ORDER:
            if dst == src or lifted[dst] is not EMPTY:
                continue
            if is_slot(dst) and (is_slot(src) or slot_color(dst) != color):
                continue
            place_yaws = valid_yaws(lifted, dst)
            if not place_yaws:
                continue
            nxt = dict(lifted)
            nxt[dst] = color
            out.append((Move(src, dst, color, pick_yaws, place_yaws), nxt))
    return out


def heuristic(state, goal):
    '''
    Lower bound on the moves left, so A* returns the shortest plan:
      - every target cell without the right colour needs at least one move INTO it
      - every grid cell holding a wrong or unwanted block needs at least one move OUT of it
    One move fills one location and empties one, so each count alone is a lower bound.
    '''
    to_fill = sum(1 for c in GRID_CELLS if goal[c] is not EMPTY and state[c] != goal[c])
    to_clear = sum(1 for c in GRID_CELLS if state[c] is not EMPTY and state[c] != goal[c])
    return max(to_fill, to_clear)


def plan_pattern(state, goal, max_expansions=500_000):
    '''
    A* from state to any state whose grid matches goal.
    outputs: list of Moves (empty if already there), or None if no plan exists
    '''
    if not enough_blocks(state, goal):
        return None
    tie = itertools.count()          # breaks f-ties FIFO so heapq never compares dicts
    start = state_key(state)
    best_g = {start: 0}
    parent = {start: (None, None)}   # key -> (previous key, Move that led here)
    frontier = [(heuristic(state, goal), next(tie), 0, state)]
    expansions = 0
    while frontier:
        _, _, g, s = heapq.heappop(frontier)
        k = state_key(s)
        if g > best_g[k]:
            continue                 # stale entry: a shorter route here was found later
        if is_goal(s, goal):
            moves = []
            while parent[k][0] is not None:
                k, move = parent[k]
                moves.append(move)
            return moves[::-1]
        expansions += 1
        if expansions > max_expansions:
            print(f"  A*: gave up after {max_expansions} expansions")
            return None
        for move, nxt in successors(s):
            k2 = state_key(nxt)
            if g + 1 < best_g.get(k2, float("inf")):
                best_g[k2] = g + 1
                parent[k2] = (k, move)
                heapq.heappush(frontier, (g + 1 + heuristic(nxt, goal), next(tie), g + 1, nxt))
    return None                      # every reachable state explored: the pattern is infeasible


def plan_all(state, names=PATTERN_ORDER):
    '''
    Plan the patterns in order, going straight from one to the next; infeasible ones are skipped.
    outputs: [(name, moves or None), ...], final state
    '''
    results = []
    for name in names:
        goal = pattern_goal(PATTERNS[name])
        t = time.time()
        moves = plan_pattern(state, goal)
        dt = time.time() - t
        if moves is None:
            print(f"{name}: no plan found ({dt:.1f} s) -- skipping")
        else:
            print(f"{name}: {len(moves)} moves ({dt:.1f} s)")
            for m in moves:
                state = apply_move(state, m.src, m.dst)
        results.append((name, moves))
    return results, state


def describe(move):
    names = {YAW_ALONG_Y: "y", YAW_ALONG_X: "x"}
    return (f"{move.color}: {move.src} -> {move.dst}   "
            f"pick along {[names[y] for y in move.pick_yaws]}, place along {[names[y] for y in move.place_yaws]}")


def state_key(state):
    '''Hashable version of a state, for the search's visited set'''
    return tuple(state[loc] for loc in LOCATION_ORDER)


def show(state):
    '''Text picture from above with the robot at the bottom: red slots | grid | blue slots'''
    sym = lambda loc: state[loc] or "."
    lines = []
    for i in range(4):                     # slot 0 is the farthest one (x = 0.62)
        grid = " ".join(sym((i, c)) for c in range(3)) if i < 3 else "     "
        lines.append(f"{sym(('Red', i))}   {grid}   {sym(('Blue', i))}")
    return "\n".join(lines)


def yaw_names(yaws):
    return [{YAW_ALONG_Y: "y", YAW_ALONG_X: "x"}[y] for y in yaws]


def grid_state(rows):
    '''Test helper: a state with the grid set from 3 strings and every side slot empty'''
    state = {loc: EMPTY for loc in LOCATION_ORDER}
    state.update(pattern_goal(rows))
    return state


if __name__ == "__main__":
    # 1) The yaw rule on hand-made cases. Fingers open along "y" (yaw 0) or "x" (yaw 90).
    cases = [
        (["...", "...", "..."], (1, 1), ["y", "x"]),   # empty grid: both work
        (["...", "B.B", "..."], (1, 1), ["x"]),        # left+right taken -> only along x
        ([".B.", "...", ".B."], (1, 1), ["y"]),        # front+back taken -> only along y
        ([".B.", "B.B", ".B."], (1, 1), []),           # ring: never drop a block in the middle
        (["...", "B..", "..."], (1, 0), ["y", "x"]),   # left edge: off-grid side counts as free
        ([".B.", "B..", "..."], (0, 0), []),           # corner boxed in on both axes
        ([".B.", "...", "..."], (0, 0), ["x"]),        # corner: right taken, front is off-grid
        (["BBB", ".R.", ".R."], (0, 1), []),           # finished pickaxe: head middle is locked in
        (["BBB", ".R.", ".R."], (1, 1), ["y"]),        # finished pickaxe: handle top only along y
    ]
    for rows, loc, expect in cases:
        got = yaw_names(valid_yaws(grid_state(rows), loc))
        print(f"{'ok  ' if got == expect else 'FAIL'} {loc} in {rows}: {got} (expected {expect})")
    print("side slot:", yaw_names(valid_yaws(start_state(), ("Red", 0))))  # expect ['x']

    # 2) A*: plan all four patterns in order, going straight from one to the next
    print("\nstart:\n" + show(start_state()) + "\n")
    results, _ = plan_all(start_state())
    state = start_state()
    for name, moves in results:
        if moves is None:
            continue
        print(f"\n--- {name} ---")
        for m in moves:
            # Replay with the Step 3 rule as an independent check of the plan
            assert can_pick(state, m.src), f"illegal pick {m}"
            lifted = apply_move(state, m.src, m.dst)
            lifted[m.dst] = EMPTY
            assert can_place(lifted, m.dst), f"illegal place {m}"
            print("  " + describe(m))
            state = apply_move(state, m.src, m.dst)
        assert is_goal(state, pattern_goal(PATTERNS[name]))
        print(show(state))
