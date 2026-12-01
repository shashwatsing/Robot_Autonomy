"""
Shifting tic-tac-toe on the real Franka (frankapy). Run inside the course docker on the user PC, from this folder.

    python3 run_real.py --dry-run        # no robot: prints every command, you type the poke results
    python3 run_real.py --mark           # fingertip hovers over each cell / the stack spot so you can tape the board
    python3 run_real.py --calibrate      # ONCE, empty board: poke all 9 cells, save calibration.json
    python3 run_real.py --test-poke 5    # poke cell 5 a few times and print what it measures (tune thresholds)
    python3 run_real.py --step           # full game, Enter before every step (first hardware test)
    python3 run_real.py                  # full game; asks who moves first
    python3 run_real.py --robot-first    # or --human-first: skip the question
    python3 run_real.py --poke-all       # poke every candidate cell each turn (slower, catches mistakes)

Sensing: for each candidate cell the robot moves its closed fingertips above the cell and pushes straight
down with a Cartesian impedance controller (compliant in z) toward a point 0.5 cm above the table. On a
block the fingertip stalls on its top face and the controller keeps pushing. At the end of the poke the
cell is called a block if the fingertip is higher than on an empty poke OR the external force estimated
from the joint torques is larger than on an empty poke (values from --calibrate). Every poke is recorded
(poke_logs/, plot with plot_pokes.py).
"""
import os
import sys
import time
import random
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scene
import board as B
from planner import MotionPlanner
from ttt_task import TTTPlanner
from game import Game, who_first
from poke_log import PokeRecorder

ARGS = sys.argv
DRY_RUN = "--dry-run" in ARGS
STEP_MODE = "--step" in ARGS

# ---------- Settings: start slow on hardware (same as Lab 2) ----------
MAX_JOINT_SPEED = 0.3       # rad/s
MIN_SEGMENT_TIME = 0.5      # s
APPROACH_TIME = 3.0         # s, short straight moves near blocks
START_TOLERANCE = 0.05      # rad

GRIPPER_OPEN_WIDTH = 0.08
GRIPPER_GRASP_WIDTH = 0.035
GRIPPER_FORCE = 10.0        # N

# ---------- Poke settings ----------
POKE_TIME = 4.0                         # s for the 11.5 cm downward move (~3 cm/s)
POKE_HOLD = 0.7                         # s the controller keeps pushing toward the target after the move;
                                        # height and force are read in this window
# Cartesian stiffness [x, y, z, rot x, rot y, rot z]: stiff sideways and in rotation so the finger comes
# straight down and stays vertical; compliant in z so a block is pushed with only ~20 N (600 N/m x 3.5 cm).
POKE_IMPEDANCE = [2000.0, 2000.0, 600.0, 150.0, 150.0, 150.0]
# Decision (see RealExecutor.decide): a cell holds a block if, at the end of the poke,
#   the fingertip is more than BLOCK_MARGIN above where an empty poke ends on that cell, OR
#   the external force (estimated by the robot from its joint torques) differs from the empty-poke
#   force by more than FORCE_MARGIN: the finger is standing on something and the controller is pushing.
BLOCK_MARGIN = 0.0175                   # m
FORCE_MARGIN = 6.0                      # N
# The force does NOT stop the move unless --force-stop is given: while the arm moves the estimate drifts
# by several N, which stopped pokes in mid-air.
FORCE_STOP = "--force-stop" in ARGS
POKE_FORCE_STOP = 10.0                  # N, only used with --force-stop (5 readings in a row)


class RealExecutor:
    def __init__(self):
        self.q = None
        self.calib = {}             # per-cell empty-poke height and force from calibration.json
        self.last_poke = None
        if DRY_RUN:
            self.fa = None
        else:
            from frankapy import FrankaArm
            self.fa = FrankaArm()

    def joints(self):
        return np.array(self.fa.get_joints()) if self.fa else self.q

    def move(self, waypoints, min_time=MIN_SEGMENT_TIME):
        for q_goal in waypoints:
            q_goal = np.array(q_goal)
            q_now = self.joints()
            dt = min_time if q_now is None else \
                max(min_time, np.max(np.abs(q_goal - q_now)) / MAX_JOINT_SPEED * 1.875)
            dt = float(dt)
            print("  goto_joints  %s  (%.1f s)" % (np.round(q_goal, 3), dt))
            if self.fa:
                self.fa.goto_joints(q_goal.tolist(), duration=dt, ignore_virtual_walls=True)
            else:
                self.q = q_goal

    def gripper(self, sim_width):
        if sim_width >= 0.025:
            print("  open gripper to %.0f mm" % (2000 * sim_width))
            if self.fa:
                self.fa.goto_gripper(min(2 * sim_width, GRIPPER_OPEN_WIDTH))
        elif sim_width <= 0.001:
            print("  close gripper fully (poke finger)")
            if self.fa:
                self.fa.close_gripper()
        else:
            print("  close gripper (grasp)")
            if self.fa:
                self.fa.goto_gripper(GRIPPER_GRASP_WIDTH, grasp=True, force=GRIPPER_FORCE)

    def poke(self, cell):
        """Push straight down from the current pose with a compliant controller. With a block the
        fingertip stalls on its top face and the controller keeps pushing; without one it goes down to
        just above the table. Returns (end fingertip z, end force vector, force at the start)."""
        z_target = scene.TABLE_Z + B.POKE_DEPTH
        if not self.fa:
            ans = input("  [dry run] poke cell %d: is there a block? (y/n) " % (cell + 1)).strip().lower()
            yes = ans.startswith("y")
            return (B.BLOCK_TOP if yes else z_target), np.array([0, 0, 20.0 if yes else 0.0]), np.zeros(3)
        fa = self.fa
        q_top = fa.get_joints()
        start = fa.get_pose()
        goal = start.copy()
        goal.translation = [start.translation[0], start.translation[1], z_target]
        f0 = np.array(fa.get_ee_force_torque())[:3]         # force before moving
        rec = PokeRecorder(cell, "real")                     # logs joint torques + force + height
        end_f, end_z = [], []

        def sample(t):
            f = np.array(fa.get_ee_force_torque())[:3]
            z = float(fa.get_pose().translation[2])
            rec.add(t, fa.get_joint_torques(), f, z)
            if t > POKE_TIME + 0.2:                          # move finished, controller still pushing
                end_f.append(f)
                end_z.append(z)
            return float(np.linalg.norm(f - f0))

        sample(0.0)
        fa.goto_pose(goal, duration=POKE_TIME, use_impedance=True, cartesian_impedances=POKE_IMPEDANCE,
                     buffer_time=POKE_HOLD + 0.5, ignore_virtual_walls=True, block=False)
        t0, hits, stopped_early = time.time(), 0, False
        while time.time() - t0 < POKE_TIME + POKE_HOLD:      # always wait the full time
            df = sample(time.time() - t0)
            hits = hits + 1 if df > POKE_FORCE_STOP else 0
            if FORCE_STOP and hits >= 5:                     # optional early stop on the force estimate
                stopped_early = True
                break
            time.sleep(0.01)
        f_end = np.mean(end_f, axis=0) if end_f else np.array(fa.get_ee_force_torque())[:3]
        z = float(np.mean(end_z)) if end_z else float(fa.get_pose().translation[2])
        try:
            fa.stop_skill()
        except Exception as e:
            print("    (stop_skill: %s)" % e)
        print("    fingertip z: start %.1f mm -> target %.1f mm, ended at %.1f mm (moved down %.1f mm)%s"
              % (1000 * start.translation[2], 1000 * z_target, 1000 * z, 1000 * (start.translation[2] - z),
                 "  [stopped early by force]" if stopped_early else ""))
        occ, why = self.decide(cell, z, f_end, f0)
        cal = self.calib.get(cell)
        path = rec.save(occ, FORCE_MARGIN, (cal["z"] + BLOCK_MARGIN) if cal else B.POKE_THRESHOLD)
        print("    signal saved to %s" % os.path.relpath(path, HERE))
        dt = max(2.0, float(np.max(np.abs(np.array(fa.get_joints()) - np.array(q_top))) / MAX_JOINT_SPEED * 1.875))
        fa.goto_joints(list(q_top), duration=dt, ignore_virtual_walls=True)     # back up
        return z, f_end, f0

    def decide(self, cell, z, f_end, f0):
        """Block or empty, from the end height and the end force. Returns (occupied, explanation)."""
        cal = self.calib.get(cell)
        if cal:                                   # compare with the empty poke recorded by --calibrate
            dz = z - cal["z"]
            df = float(np.linalg.norm(np.array(f_end) - np.array(cal["f"])))
            z_hit = dz > BLOCK_MARGIN
        else:                                     # no calibration: assumed table height, force vs start of poke
            dz = z - (scene.TABLE_Z + B.POKE_DEPTH)
            df = float(np.linalg.norm(np.array(f_end) - np.array(f0)))
            z_hit = z > B.POKE_THRESHOLD
        f_hit = df > FORCE_MARGIN
        why = "height %+.1f mm vs empty (block if > %.1f)%s, force %.1f N vs empty (block if > %.1f)%s" % (
            1000 * dz, 1000 * (BLOCK_MARGIN if cal else B.POKE_THRESHOLD - scene.TABLE_Z - B.POKE_DEPTH),
            " YES" if z_hit else "", df, FORCE_MARGIN, " YES" if f_hit else "")
        return bool(z_hit or f_hit), why

    def run(self, steps):
        res = []
        for n, (k, arg) in enumerate(steps):
            if STEP_MODE and not DRY_RUN:
                input("  [step %d/%d: %s] press Enter..." % (n + 1, len(steps), k))
            if k == "move":
                self.move(arg)
            elif k == "approach":
                self.move(arg, min_time=APPROACH_TIME)
            elif k == "gripper":
                self.gripper(arg)
            elif k == "poke":
                print("  poke cell %d" % (arg["cell"] + 1))
                z, f_end, f0 = self.poke(arg["cell"])
                occ, why = self.decide(arg["cell"], z, f_end, f0)
                print("    " + why)
                self.last_poke = (z, f_end)
                res.append((arg["cell"], z, occ))
                if not self.fa:
                    self.q = self.q     # (dry run: pose unchanged)
        return res


def human_turn(b, attempt):
    if attempt:
        print("I could not work out your move. Check your blocks are centered on their cells.")
    if b.count(B.HUMAN) < B.N_PIECES:
        input("\nYour turn: put ONE new block on a free cell, move your hand away, then press Enter...")
    else:
        input("\nYour turn: move ONE of your blocks to a free cell%s, move your hand away, then press Enter..."
              % (" next to it" if B.ADJACENT_ONLY else ""))


def mark_board(ex, tp):
    """Hover the closed fingertips 1 cm above each cell center and the stack spot, to tape the board."""
    from task import offset
    ex.gripper(0.0)
    spots = [("cell %d" % (i + 1), B.cell_xy(i)) for i in range(9)] + \
            [("the robot's block stack", B.STACK_XY)]
    q = ex.joints() if ex.fa else tp.q_home
    tp.set_blocks([])
    for name, xy in spots:
        p = np.array([xy[0], xy[1], scene.TABLE_Z + B.POKE_ABOVE])
        T_top, q_top = tp._ik_down(p, tp.q_home, pre=False)
        ex.move(tp.mp.rrt(q, q_top)[1:])
        low = tp.mp.line(q_top, offset(T_top, [0, 0, 0.01 - B.POKE_ABOVE]))
        ex.move(low, min_time=APPROACH_TIME)
        input("Fingertip is 1 cm above the center of %s (x=%.2f, y=%.2f). Mark it, then press Enter..."
              % (name, xy[0], xy[1]))
        ex.move([q_top], min_time=APPROACH_TIME)
        q = q_top
    ex.move(tp.mp.rrt(q, tp.q_home)[1:])


CALIB_FILE = os.path.join(HERE, "calibration.json")


def calibrate(ex, tp):
    """One-time calibration run (python3 run_real.py --calibrate) on an EMPTY board: poke all 9 cells,
    record the height and the force at the end of an empty poke on this robot, save to
    calibration.json. Later games load the file and compare every poke with these values."""
    import json
    tp.set_blocks([B.stack_center(k) for k in range(B.N_PIECES)])
    q = ex.joints() if ex.fa else tp.q_home
    out, first = {}, True
    for cell in (4, 0, 1, 2, 5, 8, 7, 6, 3):
        steps = tp.plan_pokes(q, [cell])[0]
        ex.run(steps if first else steps[1:])
        first = False
        q = tp.poke_configs(cell)[0]
        z, f_end = ex.last_poke
        z_top = float(tp.mp.fk_tcp(q)[2, 3])
        if z_top - z < 0.06:
            print("  WARNING cell %d: the fingertip only went down %.0f mm (expected about %.0f mm): the poke is\n"
                  "  not reaching the table, so this calibration is not usable. Send the lines above."
                  % (cell + 1, 1000 * (z_top - z), 1000 * (z_top - scene.TABLE_Z - B.POKE_DEPTH)))
        out[cell] = {"z": float(z), "f": [float(x) for x in f_end]}
    ex.move(tp.mp.rrt(q, tp.q_home)[1:])
    with open(CALIB_FILE, "w") as f:
        json.dump({"cells": {str(c + 1): out[c] for c in sorted(out)},
                   "board_center": list(map(float, B.BOARD_CENTER)), "cell_pitch": float(B.CELL),
                   "time": time.strftime("%Y-%m-%d %H:%M")}, f, indent=1)
    print("\nEmpty pokes:  " + "  ".join("cell %d: z %.1f mm, force %s N" % (c + 1, 1000 * out[c]["z"],
          np.round(out[c]["f"], 1)) for c in sorted(out)))
    print("Saved %s." % CALIB_FILE)


def load_calibration(ex):
    """Per-cell empty-poke height and force from calibration.json (if it matches the board layout)."""
    import json
    if not os.path.exists(CALIB_FILE):
        print("NOTE: no calibration.json, using the assumed table height.\n"
              "      Run  python3 run_real.py --calibrate  once on an empty board.")
        return
    with open(CALIB_FILE) as f:
        c = json.load(f)
    if ("cells" not in c or abs(c.get("cell_pitch", 0) - B.CELL) > 1e-6
            or np.linalg.norm(np.array(c.get("board_center", [0, 0])) - B.BOARD_CENTER) > 1e-6):
        print("NOTE: calibration.json is from an older version or another board layout; ignoring it.\n"
              "      Run  python3 run_real.py --calibrate  again on an empty board.")
        return
    ex.calib = {int(k) - 1: v for k, v in c["cells"].items()}
    print("Loaded calibration.json (%s): empty-poke heights (mm) %s" % (c.get("time", "?"),
          ", ".join("%d: %.1f" % (k + 1, 1000 * v["z"]) for k, v in sorted(ex.calib.items()))))


def test_poke(ex, tp, cell, n=3):
    """Poke one cell n times (put a block on it or not) and print the readings."""
    tp.set_blocks([])
    ex.run([("gripper", 0.0)])
    for i in range(n):
        input("Poke %d/%d of cell %d: set the cell up (block / no block), then press Enter..." % (i + 1, n, cell + 1))
        q = ex.joints() if ex.fa else tp.q_home
        r = ex.run(tp.plan_pokes(q, [cell])[0][1:])
        print("  -> %s" % ("BLOCK" if r[0][2] else "empty"))
    ex.move(tp.mp.rrt(tp.poke_configs(cell)[0], tp.q_home)[1:])


if __name__ == "__main__":
    random.seed(13)
    mp = MotionPlanner(*scene.obstacle_boxes())
    q_home = np.array(scene.Q_HOME_RESET, float)
    tp = TTTPlanner(mp, q_home)

    ex = RealExecutor()
    if ex.fa:
        print("reset_joints() -> frankapy home")
        ex.fa.reset_joints()
    ex.move([q_home])

    if "--mark" in ARGS:
        mark_board(ex, tp)
    elif "--calibrate" in ARGS:
        if not DRY_RUN:
            input("Calibration: the board must be EMPTY (the robot's stack may stay). Press Enter to poke all 9 cells...")
        calibrate(ex, tp)
    elif "--test-poke" in ARGS:
        load_calibration(ex)
        test_poke(ex, tp, int(ARGS[ARGS.index("--test-poke") + 1]) - 1)
    else:
        print("Board cells (%.0f cm pitch, center x=%.2f y=%.2f); robot's stack of %d blocks at x=%.2f y=%.2f"
              % (100 * B.CELL, B.BOARD_CENTER[0], B.BOARD_CENTER[1], B.N_PIECES, B.STACK_XY[0], B.STACK_XY[1]))
        if not DRY_RUN:
            input("Robot's 3 blocks stacked on the stack spot, board empty, hand on the e-stop. Press Enter to start...")
        robot_first = who_first(ARGS)
        print("%s moves first." % ("Robot" if robot_first else "Human"))
        if not DRY_RUN:
            load_calibration(ex)
        game = Game(ex, tp, human_turn, robot_first=robot_first,
                    poke_all="--poke-all" in ARGS)
        game.play()
        print("Total pokes: %d" % game.n_pokes)

    if ex.fa:
        ex.fa.open_gripper()
        ex.fa.reset_joints()
