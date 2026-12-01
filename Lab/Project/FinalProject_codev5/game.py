"""
The game loop for shifting tic-tac-toe, shared by the simulator (sim_game.py) and the real robot
(run_real.py).

Robot turn : minimax picks a move. While it still has blocks on its stack it places the top one;
             afterwards it picks up one of its own blocks from the board and moves it.
Human turn : places a block (first 3 turns) or moves one of their own blocks to a free cell.
Sensing    : no camera. The robot pokes cells, most likely human move first:
             1) free cells, until a poke stops on a block  -> where the human's block went
             2) (moving phase) the human's old cells, until a poke goes all the way down
                                                         -> which block was moved
             When only one candidate is left it is inferred without poking (--poke-all pokes it too).
"""
import random
import numpy as np

import board as B


class Game:
    def __init__(self, executor, tp, human_turn, robot_first=True, poke_all=False, seed=None, log=print):
        self.ex = executor          # has run(steps) -> list of poke results (cell, tip_z, occupied)
        self.tp = tp                # TTTPlanner
        self.human_turn = human_turn    # human_turn(board, attempt) -> None (the human makes a move)
        self.robot_first = robot_first
        self.poke_all = poke_all
        self.rng = random.Random(seed)
        self.log = log
        self.b = [B.EMPTY] * 9
        self.used = 0               # blocks taken from the robot's stack so far
        self.q = tp.q_home.copy()
        self.n_pokes = 0
        self.poke_log = []          # (cell, tip_z, occupied)

    # obstacles for the planner: blocks still on the stack + blocks on the board
    def _blocks(self, skip_cell=None, skip_stack_top=False):
        n = B.N_PIECES - self.used - (1 if skip_stack_top else 0)
        c = [B.stack_center(k) for k in range(n)]
        c += [B.cell_center(i) for i in range(9) if self.b[i] != B.EMPTY and i != skip_cell]
        return c

    def robot_turn(self):
        frm, to = B.best_robot_move(self.b, self.rng)
        if frm is None:
            level = B.N_PIECES - 1 - self.used
            self.log("Robot: placing the top block of its stack on cell %d" % (to + 1))
            self.tp.set_blocks(self._blocks(skip_stack_top=True))
            steps, q = self.tp.plan_place(self.q, B.stack_center(level), to, from_stack=True)
            self.used += 1
        else:
            self.log("Robot: moving its block from cell %d to cell %d" % (frm + 1, to + 1))
            self.tp.set_blocks(self._blocks(skip_cell=frm))
            steps, q = self.tp.plan_place(self.q, B.cell_center(frm), to)
        steps += self.tp.plan_home(q)
        self.ex.run(steps)
        self.q = self.tp.q_home.copy()
        self.b = B.apply_move(self.b, B.ROBOT, (frm, to))

    def _poke(self, cell, first):
        """Poke one cell; True if a block is there."""
        steps = self.tp.plan_pokes(self.q, [cell])[0]
        if not first:
            steps = steps[1:]                      # gripper is already closed
        res = self.ex.run(steps)
        self.q = self.tp.poke_configs(cell)[0]
        c, z, occ = res[0]
        self.n_pokes += 1
        self.poke_log.append((c, z, occ))
        self.log("  poke cell %d: fingertip stopped at z = %.1f mm -> %s"
                 % (c + 1, 1000 * z, "BLOCK" if occ else "empty"))
        return occ

    def _search(self, cells, want_block, what):
        """Poke `cells` in order until one is (want_block: occupied / else: empty). The last
        candidate is inferred without a poke unless --poke-all. Returns the cell or None."""
        found = None
        for k, c in enumerate(cells):
            if found is None and k == len(cells) - 1 and not self.poke_all:
                self.log("  cell %d: only candidate left for %s (not poked)" % (c + 1, what))
                return c
            hit = self._poke(c, first=self._first_poke) == want_block
            self._first_poke = False
            if hit and found is None:
                found = c
                if not self.poke_all:
                    break
            elif hit:
                self.log("  WARNING: cell %d also looks like %s; keeping cell %d" % (c + 1, what, found + 1))
        return found

    def sense_human(self):
        """Find the human's move (from, to) by poking. Returns None if it can't be found."""
        ranked = B.likely_human_moves(self.b)
        dests = list(dict.fromkeys(t for f, t in ranked))
        self.tp.set_blocks(self._blocks())
        self._first_poke = True
        self.log("Looking for the new block; cells in order %s" % [c + 1 for c in dests])
        to = self._search(dests, True, "the new block")
        frm = None
        if to is not None and ranked[0][0] is not None:        # moving phase: which block left?
            srcs = list(dict.fromkeys(f for f, t in ranked if t == to))
            self.log("Looking for the cell that was emptied; cells in order %s" % [c + 1 for c in srcs])
            frm = self._search(srcs, False, "the emptied cell")
            if frm is None:
                to = None
        self.ex.run(self.tp.plan_home(self.q))
        self.q = self.tp.q_home.copy()
        return None if to is None else (frm, to)

    def play(self):
        turn = B.ROBOT if self.robot_first else B.HUMAN
        self.log(B.show(self.b))
        n_turns = 0
        while B.winner(self.b) is None and n_turns < B.MAX_TURNS:
            if turn == B.ROBOT:
                self.robot_turn()
            else:
                for attempt in range(3):
                    self.human_turn(self.b, attempt)
                    move = self.sense_human()
                    if move is not None:
                        break
                    self.log("Could not work out the human's move.")
                else:
                    raise RuntimeError("Could not find the human's move after 3 tries")
                self.b = B.apply_move(self.b, B.HUMAN, move)
                self.log("Human %s cell %d" % ("placed a block on" if move[0] is None else
                                               "moved a block from cell %d to" % (move[0] + 1), move[1] + 1))
            self.log(B.show(self.b))
            turn = B.other(turn)
            n_turns += 1
        w = B.winner(self.b)
        self.log({B.ROBOT: "Robot wins!", B.HUMAN: "Human wins!", None: "Draw (turn limit)."}[w])
        return w


def who_first(args, interactive=True):
    """True if the robot moves first. Flags: --robot-first / --human-first; otherwise ask."""
    if "--human-first" in args:
        return False
    if "--robot-first" in args or not interactive:
        return True
    while True:
        a = input("Who moves first? [r]obot / [h]uman: ").strip().lower()
        if a[:1] in ("r", "h"):
            return a[:1] == "r"
