"""
Play shifting tic-tac-toe in MuJoCo with the same planner, game loop and poke sensing used on the robot.

    python sim_game.py                      # 1 game, viewer, simulated human plays randomly
    python sim_game.py --headless --games 5 --human perfect
    python sim_game.py --human ask          # you type the human's moves; asks who moves first
    python sim_game.py --human-first        # human moves first
    python sim_game.py --max-turns 14       # stop (draw) after 14 turns; default board.MAX_TURNS
    python sim_game.py --check-all          # plan every poke and every pick/place once (no sim)
    python sim_game.py --headless --video game.mp4   # record (needs MUJOCO_GL=egl or osmesa + imageio)

The simulated human places / moves its blocks; the robot never sees that choice; it has to
find out by poking (the fingertip height where the poke stops is read from the joint angles).
"""
import os
import sys
import time
import random
import numpy as np
import mujoco as mj

import RobotUtil as rt
import scene
import board as B
from planner import MotionPlanner
from ttt_task import TTTPlanner
from game import Game, who_first
from poke_log import PokeRecorder

KP = np.array([120, 120, 100, 90, 60, 40, 30], dtype=float)
KD = np.array([8, 8, 6, 5, 4, 3, 2], dtype=float)
MAX_JOINT_SPEED = 0.6
APPROACH_TIME = 2.0
GRIPPER_TIME = 1.0
POKE_TIME = 4.0          # s for the slow downward poke (same on the robot)
SAVE_POKES = "--no-poke-logs" not in sys.argv     # every poke saves its signals to poke_logs/
POKE_FORCE_STOP = 1.5    # N. Lower than on the robot (board.POKE_FORCE_STOP): the simulated signal has no
                         # noise, and the simulated fingertip pads are soft, so the force builds up slowly

DEBUG = 0                # 2: report every step that moves a block
N_HUMAN = 3
HUMAN_PARK = [np.array([1.0, -0.2 + 0.1 * j, 0.02]) for j in range(N_HUMAN)]   # on the floor, out of reach


def build_xml():
    starts = [B.stack_center(k) for k in range(B.N_PIECES)] + HUMAN_PARK
    import xml.etree.ElementTree as ET
    tree = ET.parse(scene.ROOT_MODEL_XML)
    for name, pos, size in scene.BLOCKS:
        rt.add_free_block_to_model(tree=tree, name=name, pos=pos, density=20, size=size,
                                   rgba=[0.2, 0.2, 0.9, 1], free=False)
    # board lines (visual only, no collision): thin dark strips on the table
    wb = tree.getroot().find("worldbody")
    for k in (-0.5, 0.5):
        for horiz in (True, False):
            cx, cy = B.BOARD_CENTER
            pos = [cx + k * B.CELL, cy, scene.TABLE_Z + 0.0005] if horiz else [cx, cy + k * B.CELL, scene.TABLE_Z + 0.0005]
            size = [0.002, 1.5 * B.CELL, 0.0005] if horiz else [1.5 * B.CELL, 0.002, 0.0005]
            ET.SubElement(wb, "geom", {"type": "box", "contype": "0", "conaffinity": "0",
                                       "pos": " ".join(map(str, pos)), "size": " ".join(map(str, size)),
                                       "rgba": "0.1 0.1 0.1 1"})
    for i, p in enumerate(starts):
        robot = i < B.N_PIECES
        rt.add_free_block_to_model(tree=tree, name=("R%d" % i) if robot else ("H%d" % (i - B.N_PIECES)),
                                   pos=list(p), density=20, size=[scene.BLOCK_HALF] * 3,
                                   rgba=[0.9, 0.15, 0.1, 1] if robot else [0.1, 0.5, 0.95, 1], free=True)
    tree.write(scene.MODEL_XML, encoding="utf-8", xml_declaration=True)


class SimExecutor:
    """Lab 2 executor (min-jerk + PD + gravity compensation) plus the poke step."""

    def __init__(self, model, data, mp, view=None, recorder=None):
        self.m, self.d, self.mp, self.v, self.rec = model, data, mp, view, recorder
        self.grip = 0.04
        self.block_ids = [i for i in range(model.nbody) if model.body(i).name[:1] in "RH"
                          and model.body(i).name[1:].isdigit()]
        self.disturbed = 0

    def _step(self, q_des, qd_des):
        q, qd = self.d.qpos[:7], self.d.qvel[:7]
        self.d.ctrl[:7] = KP * (q_des - q) + KD * (qd_des - qd) + self.d.qfrc_bias[:7]
        self.d.ctrl[7] = self.grip
        mj.mj_step(self.m, self.d)
        if self.rec is not None:
            self.rec.maybe_capture(self.d)
        if self.v is not None:
            self.v.sync()
            time.sleep(self.m.opt.timestep * 0.5)

    def _goto(self, q_goal, T):
        q_prev = self.d.qpos[:7].copy()
        n = int(T / self.m.opt.timestep)
        for k in range(n):
            q_des, qd_des = rt.interp_min_jerk(q_prev, q_goal, k * self.m.opt.timestep, T)
            self._step(q_des, qd_des)

    def move(self, waypoints, min_time=0.3):
        q_prev = self.d.qpos[:7].copy()
        for q_goal in waypoints:
            q_goal = np.array(q_goal)
            T = max(min_time, np.max(np.abs(q_goal - q_prev)) / MAX_JOINT_SPEED * 1.875)
            self._goto_from(q_prev, q_goal, T)
            q_prev = q_goal
        self.hold(q_prev, 0.3)

    def _goto_from(self, q_prev, q_goal, T):
        for k in range(int(T / self.m.opt.timestep)):
            q_des, qd_des = rt.interp_min_jerk(q_prev, q_goal, k * self.m.opt.timestep, T)
            self._step(q_des, qd_des)

    def hold(self, q, seconds):
        for _ in range(int(seconds / self.m.opt.timestep)):
            self._step(np.array(q), np.zeros(7))

    def gripper(self, width):
        # Ramp the command: a step to "closed" with nothing between the fingers overshoots and
        # jams the simulated fingers together. The sim actuator's range starts at 0.005.
        g0, g1 = self.grip, max(width, 0.005)
        q = self.d.qpos[:7].copy()
        n = int(0.6 * GRIPPER_TIME / self.m.opt.timestep)
        for k in range(n):
            self.grip = g0 + (g1 - g0) * (k + 1) / n
            self._step(q, np.zeros(7))
        self.hold(q, 0.4 * GRIPPER_TIME)

    def ext_force(self):
        """External joint torques (from contacts) and the fingertip force they correspond to,
        F = pinv(J^T) tau_ext: the same quantity the Franka estimates from its joint torque sensors."""
        tau = self.d.qfrc_constraint[:7].copy()
        J = np.array(self.mp.arm.ForwardKin(list(self.d.qpos[:7]))[1])
        return tau, (np.linalg.pinv(J.T) @ tau)[:3]

    def poke(self, q_path, cell=0):
        """Guarded move straight down along q_path, as on the robot: stop as soon as the external
        force estimated from the joint torques changes by more than POKE_FORCE_STOP (3 readings in
        a row), read the fingertip height, go back up. The signals are saved (poke_log.py)."""
        q_top = self.d.qpos[:7].copy()
        self.hold(q_top, 0.5)                                # settle, then take the baseline
        tip_z = lambda q: self.mp.fk_tcp(q)[2, 3]
        f0 = self.ext_force()[1]
        rec = PokeRecorder(cell, "sim")
        knots = np.array([q_top] + [np.array(q) for q in q_path])
        dt, n, hits = self.m.opt.timestep, int(POKE_TIME / self.m.opt.timestep), 0
        q_prev = q_top
        for k in range(n):
            # smooth start (first 20 % of the time), then constant speed along the waypoints
            tau_ = (k + 1) / n
            s_ = tau_ * tau_ / 0.36 if tau_ < 0.2 else (tau_ - 0.1) / 0.9
            u = s_ * (len(knots) - 1)
            i = min(int(u), len(knots) - 2)
            q_des = knots[i] + (knots[i + 1] - knots[i]) * (u - i)
            self._step(q_des, (q_des - q_prev) / dt)
            q_prev = q_des
            if k % 5 == 0:                                   # 100 Hz
                tau, f = self.ext_force()
                rec.add(k * dt, tau, f, tip_z(self.d.qpos[:7]))
                hits = hits + 1 if np.linalg.norm(f - f0) > POKE_FORCE_STOP else 0
                if hits >= 3:
                    break
        q_stop = self.d.qpos[:7].copy()
        t_stop = (k + 1) * dt
        contact = hits >= 3
        for j in range(0 if contact else int(0.3 / dt)):     # no contact: settle at the bottom.
                                                             # contact: stop pushing at once, read z now
            self._step(q_stop, np.zeros(7))
            if j % 5 == 0:
                tau, f = self.ext_force()
                rec.add(t_stop + j * dt, tau, f, tip_z(self.d.qpos[:7]))
        z = tip_z(self.d.qpos[:7])
        if SAVE_POKES:
            rec.save(z > B.POKE_THRESHOLD, POKE_FORCE_STOP, B.POKE_THRESHOLD)
        back = [q for q in knots[:i + 1]][::-1]              # retreat straight up along the same path
        T_up = POKE_TIME * 0.6 * max(u / (len(knots) - 1), 0.2) / len(back)
        q_a = q_stop
        for q_b in back:
            self._goto_from(q_a, q_b, T_up)
            q_a = q_b
        self.hold(q_top, 0.2)
        return z

    def run(self, steps):
        res = []
        before = {i: self.d.xpos[i].copy() for i in self.block_ids}
        for kind, arg in steps:
            if kind == "move":
                self.move(arg)
            elif kind == "approach":
                self.move(arg, min_time=APPROACH_TIME)
            elif kind == "gripper":
                self.gripper(arg)
            elif kind == "poke":
                z = self.poke(arg["q_path"], arg["cell"])
                res.append((arg["cell"], z, z > B.POKE_THRESHOLD))
            if kind == "poke" or DEBUG:      # a poke must not move any block by more than 1 cm
                for i, p in before.items():
                    if np.linalg.norm(self.d.xpos[i] - p) > 0.01 and (kind == "poke" or DEBUG == 2):
                        self.disturbed += 1
                        print("  NOTE: %s moved %.0f mm during a %s step" %
                              (self.m.body(i).name, 1000 * np.linalg.norm(self.d.xpos[i] - p), kind))
                        before[i] = self.d.xpos[i].copy()
        return res


class Recorder:
    def __init__(self, model, path, fps=30, speedup=2.0):
        import imageio
        self.r = mj.Renderer(model, 480, 640)
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = [0.45, 0.0, 0.15]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.6, 180, -35
        self.w = imageio.get_writer(path, fps=fps)
        self.dt = speedup / fps
        self.t_next = 0.0

    def maybe_capture(self, d):
        if d.time >= self.t_next:
            self.r.update_scene(d, self.cam)
            self.w.append_data(self.r.render())
            self.t_next += self.dt

    def close(self):
        self.w.close()


class SimHuman:
    """Simulated opponent: places / moves a blue block (the robot is not told what it did)."""

    def __init__(self, model, data, ex, policy, rng):
        self.m, self.d, self.ex, self.policy, self.rng = model, data, ex, policy, rng
        self.at = {}            # cell -> index of the human block standing there
        self.moves = []

    def _ask(self, b, legal):
        print(B.show(b))
        placing = legal[0][0] is None
        while True:
            try:
                t = [int(x) - 1 for x in input("Human, cell to place on (1-9): " if placing else
                                               "Human, move FROM TO (e.g. 1 5): ").split()]
                move = (None, t[0]) if placing else (t[0], t[1])
            except (ValueError, IndexError):
                continue
            if move in legal:
                return move

    def __call__(self, b, attempt):
        if attempt > 0:
            return        # the move is already on the board; let the robot poke again
        legal = B.legal_moves(b, B.HUMAN)
        if self.policy == "ask":
            move = self._ask(b, legal)
        elif self.policy == "perfect":
            vals = B.move_values(b, B.HUMAN)
            best = min(vals.values())
            move = self.rng.choice([m for m, v in vals.items() if v == best])
        else:
            move = self.rng.choice(legal)
        frm, to = move
        j = len(self.at) if frm is None else self.at.pop(frm)
        self.at[to] = j
        body = self.m.body("H%d" % j)
        a = self.m.jnt_qposadr[body.jntadr[0]]
        self.d.qpos[a:a + 3] = B.cell_center(to) + [0, 0, 0.002]
        self.d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        self.d.qvel[self.m.jnt_dofadr[body.jntadr[0]]:][:6] = 0
        mj.mj_forward(self.m, self.d)
        self.ex.hold(self.d.qpos[:7].copy(), 0.5)
        self.moves.append(move)
        print("  (sim human secretly %s cell %d)" % ("placed a block on" if frm is None else
                                                    "moved a block from cell %d to" % (frm + 1), to + 1))


def check_all(tp):
    """Plan every poke, every stack->cell placement and every cell->cell move (other blocks around)."""
    bad = 0
    for c in range(9):
        try:
            q_top, q_down, _ = tp.poke_configs(c)
            z = tp.mp.fk_tcp(q_down)[2, 3]
            print("poke cell %d: ok (bottom fingertip z %.3f, limit margin %.2f rad)"
                  % (c + 1, z, min(tp.mp.limit_margin(q_top), tp.mp.limit_margin(q_down))))
        except RuntimeError as e:
            bad += 1
            print("poke cell %d: FAILED %s" % (c + 1, e))
    jobs = [("stack level %d" % k, B.stack_center(k), True, [B.stack_center(j) for j in range(k)], None)
            for k in range(B.N_PIECES)]
    jobs += [("cell %d" % (f + 1), B.cell_center(f), False, [B.stack_center(j) for j in range(B.N_PIECES)], f)
             for f in range(9)]
    for name, p, from_stack, stack, f in jobs:
        for c in range(9):
            if c == f:
                continue
            tp.set_blocks(stack + [B.cell_center(i) for i in range(9) if i not in (c, f)])
            try:
                steps, q = tp.plan_place(tp.q_home, p, c, from_stack=from_stack)
                steps += tp.plan_home(q)
                m = min(tp.mp.limit_margin(q_) for kk, a in steps if kk in ("move", "approach") for q_ in a)
                print("%s -> cell %d: ok (limit margin %.2f rad)" % (name, c + 1, m))
            except RuntimeError as e:
                bad += 1
                print("%s -> cell %d: FAILED %s" % (name, c + 1, e))
    print("%d failures" % bad)
    return bad


if __name__ == "__main__":
    args = sys.argv
    opt = lambda k, d: args[args.index(k) + 1] if k in args else d
    random.seed(13)
    mp = MotionPlanner(*scene.obstacle_boxes())
    q_home = np.array(scene.Q_HOME_RESET, float)
    tp = TTTPlanner(mp, q_home)
    if "--check-all" in args:
        sys.exit(1 if check_all(tp) else 0)

    build_xml()
    model = mj.MjModel.from_xml_path(scene.MODEL_XML)
    data = mj.MjData(model)
    data.qpos[:7] = q_home
    data.qpos[7:9] = 0.04
    mj.mj_forward(model, data)
    v = None
    if "--headless" not in args:
        from mujoco import viewer
        v = viewer.launch_passive(model, data)
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.0, 180, -35
        v.cam.lookat[:] = [0.45, 0, 0.1]
    rec = Recorder(model, opt("--video", None)) if "--video" in args else None
    ex = SimExecutor(model, data, mp, v, rec)
    ex.hold(q_home, 1.0)

    B.MAX_TURNS = int(opt("--max-turns", B.MAX_TURNS))
    rng = random.Random(int(opt("--seed", 0)))
    results, n_wrong, n_bad_place = [], 0, 0
    try:
        for g in range(int(opt("--games", 1))):
            if g > 0:   # reset the blocks for the next game
                data.qpos[:] = 0
                data.qvel[:] = 0
                mj.mj_resetData(model, data)
                data.qpos[:7] = q_home
                data.qpos[7:9] = 0.04
                mj.mj_forward(model, data)
                ex.grip = 0.04
                ex.hold(q_home, 1.0)
            print("\n===== Game %d =====" % (g + 1))
            human = SimHuman(model, data, ex, opt("--human", "random"), rng)
            # asks who moves first when you play yourself (--human ask); else robot unless --human-first
            robot_first = who_first(args, interactive=opt("--human", "random") == "ask")
            game = Game(ex, tp, human, robot_first=robot_first,
                        poke_all="--poke-all" in args, seed=rng.randrange(10**6))
            results.append(game.play())
            truth = [B.EMPTY] * 9
            for c in human.at:
                truth[c] = B.HUMAN
            if [x == B.HUMAN for x in game.b] != [x == B.HUMAN for x in truth]:
                n_wrong += 1
                print("SENSING ERROR: human blocks are on %s, robot believes %s"
                      % ([c + 1 for c in sorted(human.at)], [c + 1 for c in B.cells_of(game.b, B.HUMAN)]))
            # where did the robot's blocks end up?
            errs, placed = [], B.cells_of(game.b, B.ROBOT)
            for k in range(B.N_PIECES - game.used, B.N_PIECES):
                p = data.body("R%d" % k).xpos
                cell = min(placed, key=lambda i: np.linalg.norm(B.cell_xy(i) - p[:2]))
                errs.append(1000 * np.linalg.norm(B.cell_xy(cell) - p[:2]))
                if errs[-1] > 15 or abs(p[2] - B.BLOCK_Z) > 0.005:
                    n_bad_place += 1
                    print("  robot block R%d ended at %s (nearest robot cell %d)" % (k, np.round(p, 3), cell + 1))
            print("Pokes: %d; robot block position error: max %.1f mm" % (game.n_pokes, max(errs) if errs else 0))
    finally:
        if rec is not None:
            rec.close()
        if v is not None:
            v.close()
    print("\nResults:", {k: results.count(k) for k in (B.ROBOT, B.HUMAN, None)},
          "| games with a sensing error:", n_wrong, "| misplaced robot blocks:", n_bad_place, "| blocks moved by a poke:", ex.disturbed)
