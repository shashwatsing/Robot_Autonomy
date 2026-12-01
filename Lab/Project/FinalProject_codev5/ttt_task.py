"""
Motion plans for shifting tic-tac-toe, built from the Lab 2 planner (IK + RRT-Connect + straight approach moves).

Step list format (same as Lab 2, plus one new step type):
    ("move", [q...])        collision-free transfer (RRT), normal speed
    ("approach", [q...])    short straight tool move, executed slowly
    ("gripper", width)      open / close
    ("poke", {"cell": i, "q_down": q, "q_path": [q...]})
                            slow guarded move straight down from the current pose toward q_down
                            (fingertip POKE_DEPTH above the table), stopped as soon as contact is felt;
                            the executor measures where the fingertip stopped, then returns to the
                            start pose. Stopped high = block there.
"""
import numpy as np

import board as B
import scene
from task import (pose, _frame, back_off, offset, GRIPPER_CLOSED, APPROACH_DIST)

GRIPPER_OPEN = 0.03          # per finger: 6 cm opening, 1 cm clearance each side of the 4 cm block,
                             # so the open fingers stay clear of neighbouring blocks

GRIPPER_POKE = 0.0           # fingers fully closed for poking (one rigid fingertip)


def down_pose(p, close_dir):
    """Gripper pointing straight down at point p, fingers closing along close_dir."""
    return pose(_frame([0, 0, -1], close_dir), p)


class TTTPlanner:
    def __init__(self, mp, q_home):
        self.mp = mp
        self.q_home = np.array(q_home, float)
        self.base_pts, self.base_axes = list(mp.pointsObs), list(mp.axesObs)
        self._poke_cache = {}

    # ---------- obstacles: table/shelves + every block currently on the table ----------
    def set_blocks(self, centers):
        boxes = [scene.block_box(c) for c in centers]
        self.mp.pointsObs = self.base_pts + [b[0] for b in boxes]
        self.mp.axesObs = self.base_axes + [b[1] for b in boxes]

    # The hand is ~20 cm wide along the finger-closing direction and thin across it. Fingers always
    # close along x, so the hand never reaches sideways (y) into the robot's block stack or the shelf.
    COMFORT = 0.6       # rad: beyond this distance from the joint limits, closeness to the seed decides

    def _ik_down(self, p, q_seed, close_dirs=([1, 0, 0], [-1, 0, 0]), pre=True):
        """Top-down pose at p with the best IK solution: far from the joint limits first (the real
        robot locks up near them), then close to the seed. Turning the gripper 180 deg about the
        vertical is the same grasp, so each solution is also tried with the wrist turned by pi."""
        cands = []
        for c in close_dirs:
            T = down_pose(p, c)
            try:
                cands.append((T, self.mp.ik_multi(T, [q_seed, self.q_home], check_collision=False)))
            except RuntimeError:
                continue
        for T, q in list(cands):                 # wrist-flipped twins of the solutions found
            for d in (np.pi, -np.pi):
                q2 = q.copy()
                q2[6] += d
                if self.mp.qlo[6] <= q2[6] <= self.mp.qhi[6]:
                    T2 = self.mp.fk_tcp(q2)
                    T2[:3, 3] = p
                    q3, ok = self.mp.ik(T2, q2)
                    if ok:
                        cands.append((T2, q3))
        # keep only solutions that are collision-free where it is checked: at the pose itself for a
        # poke start (pre=False), at the pre-grasp APPROACH_DIST above it for a pick / place (pre=True)
        def free(T, q):
            if not pre:
                return not self.mp.in_collision(q)
            q_pre, ok = self.mp.ik(back_off(T, APPROACH_DIST), q)
            return ok and not self.mp.in_collision(q_pre)
        cands = [(T, q) for T, q in cands if free(T, q)]
        # drop contorted "elbow out to the side" branches if a normal one exists
        normal = [(T, q) for T, q in cands if abs(q[2]) < 1.0 and abs(q[4]) < 1.3]
        cands = normal or cands
        best = None
        for T, q in cands:
            m = self.mp.limit_margin(q)
            m7 = min(q[6] - self.mp.qmin[6], self.mp.qmax[6] - q[6])     # wrist: keep it mid-range
            s = 0.3 * np.linalg.norm(q - np.array(q_seed)) - 10.0 * min(m, self.COMFORT) - 2.0 * min(m7, 1.5)
            if best is None or s < best[0]:
                best = (s, T, q)
        if best is None:
            raise RuntimeError("No top-down IK solution at %s" % np.round(p, 3))
        return best[1], best[2]

    def _pre(self, T, q_at, q_now):
        """Configuration APPROACH_DIST above pose T, on the same arm branch as q_at (the chosen
        solution at T); falls back to a fresh IK search if that one is not usable."""
        q_pre, ok = self.mp.ik(back_off(T, APPROACH_DIST), q_at)
        if ok and not self.mp.in_collision(q_pre):
            return q_pre
        return self.mp.ik_multi(back_off(T, APPROACH_DIST), [q_at, q_now, self.q_home])

    # ---------- poking ----------
    def poke_configs(self, cell):
        """(q_above, q_down, straight-down waypoints) for poking a cell: fingertip POKE_ABOVE / POKE_DEPTH above the table."""
        if cell not in self._poke_cache:
            x, y = B.cell_xy(cell)
            top = np.array([x, y, scene.TABLE_Z + B.POKE_ABOVE])
            T_top, q_top = self._ik_down(top, self.q_home, pre=False)
            T_bot = offset(T_top, [0, 0, B.POKE_DEPTH - B.POKE_ABOVE])
            wps = self.mp.line(q_top, T_bot, n=10, tol=0.0005)   # straight down (within 0.5 mm), same arm branch
            self._poke_cache[cell] = (q_top, wps[-1], wps)
        return self._poke_cache[cell]

    def plan_pokes(self, q_start, cells):
        """Visit each cell in order and poke it. Returns one step list per cell (so the executor can
        stop after the first cell that is occupied) and the configuration after each."""
        out, q = [], np.array(q_start, float)
        for i, cell in enumerate(cells):
            steps = [("gripper", GRIPPER_POKE)] if i == 0 else []
            q_top, q_down, q_path = self.poke_configs(cell)
            path = self.mp.rrt(q, q_top)
            steps.append(("move", path[1:]))
            steps.append(("poke", {"cell": cell, "q_down": q_down, "q_path": q_path}))
            out.append(steps)
            q = q_top
        return out

    # ---------- the robot's move: pick one of its blocks (stack or board cell), place it on a cell ----------
    def plan_place(self, q_start, pick_center, cell, from_stack=False):
        """pick_center: center of the block to pick (B.stack_center(level) or B.cell_center(i))."""
        steps, q = [], np.array(q_start, float)

        def go_to(q_goal):
            nonlocal q
            path = self.mp.rrt(q, q_goal)
            steps.append(("move", path[1:]))
            q = path[-1]

        def straight(T_goal, n=8):
            nonlocal q
            wps = self.mp.line(q, T_goal, n)
            steps.append(("approach", wps))
            q = wps[-1]

        steps.append(("gripper", GRIPPER_OPEN))
        p_pick = np.array(pick_center) + [0, 0, 0.003]
        T_pick, q_grasp = self._ik_down(p_pick, q)
        q_pre = self._pre(T_pick, q_grasp, q)
        go_to(q_pre)
        straight(T_pick)
        steps.append(("gripper", GRIPPER_CLOSED))
        straight(back_off(T_pick, APPROACH_DIST))

        # place: release 5 mm above the table
        p_place = B.cell_center(cell) + [0, 0, 0.005]
        T_place, q_rel = self._ik_down(p_place, q)
        q_pre = self._pre(T_place, q_rel, q)
        go_to(q_pre)
        straight(T_place)
        steps.append(("gripper", GRIPPER_OPEN))
        straight(back_off(T_place, APPROACH_DIST))
        return steps, q

    def plan_home(self, q_start):
        path = self.mp.rrt(q_start, self.q_home)
        return [("move", path[1:])]
