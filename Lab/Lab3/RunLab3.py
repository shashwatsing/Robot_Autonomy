"""
Step 6: plan all Lab 3 patterns, then play them in MuJoCo and check the result.

    mjpython RunLab3.py              # viewer, real time (macOS needs mjpython for the viewer)
    python   RunLab3.py --headless   # no viewer, as fast as possible -- quick check
"""
import argparse
import random
import time

import mujoco as mj
import numpy as np

import Environment as env
import Franka
import Lab3Task as lt
import TaskPlanner as tp
from RunTask import ARM_IDX, GRIPPER_IDX
from SimpleScript import KP, KD

PLACE_TOL = 0.010     # a block counts as placed if it is within 10 mm (xy) of its location
TIPPED_TOL = 0.003    # ... and its centre is no more than 3 mm above where it should be
WN = 20.0             # computed-torque bandwidth (rad/s); critically damped, so no swing
CLEARANCE_WATCH = 0.05  # track robot-shelf distances below this (m)
CLEARANCE_MIN = 0.02    # flag the run if the arm gets closer than this to a shelf (m)


def min_jerk(q0, q1, t, T):
    '''Min-jerk position, velocity AND acceleration (RobotUtil.interp_min_jerk has no acceleration)'''
    s = np.clip(t / T, 0.0, 1.0)
    d = q1 - q0
    pos = 10*s**3 - 15*s**4 + 6*s**5
    vel = (30*s**2 - 60*s**3 + 30*s**4) / T
    acc = (60*s - 180*s**2 + 120*s**3) / T**2
    return q0 + pos*d, vel*d, acc*d


class ShelfMonitor:
    '''
    Closest robot-shelf distance during the run. Keeps a separate copy of the model whose shelf geoms
    have a CLEARANCE_WATCH collision margin, so MuJoCo reports every robot geom within that distance
    as a contact with its signed distance. (mj_geomDistance gives false zeros for meshes with a large
    distmax, so it is not used.) The physics model is never changed.
    '''
    ROBOT = ["link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand", "left_finger", "right_finger"]

    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(env.OUTPUT_XML))
        self.d = mj.MjData(self.m)
        self.shelf = {self.m.body(n).id for n, _, _ in env.BLOCKS if n != "TablePlane"}
        self.robot = {self.m.body(n).id for n in self.ROBOT}
        for gid in range(self.m.ngeom):
            if self.m.geom_bodyid[gid] in self.shelf:
                self.m.geom_margin[gid] = CLEARANCE_WATCH
        self.reset()

    def reset(self):
        self.closest = (CLEARANCE_WATCH, "-", "-")   # (distance, robot body, shelf body)

    def check(self, data):
        self.d.qpos[:] = data.qpos
        mj.mj_fwdPosition(self.m, self.d)            # kinematics + collision detection
        for c in self.d.contact[:self.d.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if b1 in self.shelf:
                b1, b2 = b2, b1
            if b1 in self.robot and b2 in self.shelf and c.dist < self.closest[0]:
                self.closest = (c.dist, self.m.body(b1).name, self.m.body(b2).name)


def execute(model, data, plan, q_start, v=None, monitor=None):
    '''
    Track each plan segment with a min-jerk trajectory and computed-torque control:
        tau = M(q) (qdd_des + WN^2 (q_des - q) + 2 WN (qd_des - qd)) + bias forces
    M(q) cancels the arm's inertia, so every joint behaves like a critically damped spring at WN.
    Plain PD (SimpleScript gains) is under-damped and lets the hand swing 5-8 cm off its path.
    With a viewer (v) it runs in real time; without one it runs as fast as possible.
    '''
    dt = model.opt.timestep
    M = np.zeros((model.nv, model.nv))
    lo, hi = model.actuator_ctrlrange[ARM_IDX, 0], model.actuator_ctrlrange[ARM_IDX, 1]
    q_from = np.array(q_start, dtype=float)
    for q_goal, gripper, duration in plan:
        q_goal = np.array(q_goal, dtype=float)
        for k in range(int(duration/dt)):
            step_start = time.time()
            q_des, qd_des, qdd_des = min_jerk(q_from, q_goal, k*dt, duration)

            q = data.qpos[ARM_IDX]
            qd = data.qvel[ARM_IDX]
            mj.mj_fullM(model, M, data.qM)
            a = qdd_des + WN**2*(q_des - q) + 2*WN*(qd_des - qd)
            tau = M[np.ix_(ARM_IDX, ARM_IDX)] @ a + data.qfrc_bias[ARM_IDX]
            data.ctrl[ARM_IDX] = np.clip(tau, lo, hi)
            data.ctrl[GRIPPER_IDX] = gripper

            mj.mj_step(model, data)
            if monitor is not None and k % 20 == 0:
                monitor.check(data)
            if v is not None:
                if not v.is_running():
                    return False
                v.sync()
                time.sleep(max(0.0, dt - (time.time() - step_start)))
        q_from = q_goal
    return True


def build_model():
    '''Regenerate panda_lab3.xml from Environment.py so the sim always matches the planner's layout'''
    env.build_scene().write(env.OUTPUT_XML, encoding="utf-8", xml_declaration=True)
    return mj.MjModel.from_xml_path(str(env.OUTPUT_XML))


def sim_state(data):
    '''
    Read where the blocks really are and turn that back into a symbolic state.
    outputs: state, worst xy offset from a location (m), names of blocks that are misplaced or tipped
    '''
    state = {loc: tp.EMPTY for loc in tp.LOCATION_ORDER}
    worst, bad = 0.0, []
    for name, _, _ in env.INITIAL_BLOCKS:
        p = data.body(name).xpos
        loc = min(env.LOCATIONS, key=lambda L: np.linalg.norm(env.LOCATIONS[L][:2] - p[:2]))
        off = np.linalg.norm(env.LOCATIONS[loc][:2] - p[:2])
        worst = max(worst, off)
        if off > PLACE_TOL or p[2] > env.BLOCK_CENTER_Z + TIPPED_TOL:
            bad.append(name)
        state[loc] = tp.COLOR_CODE["Red" if name.startswith("Red") else "Blue"]
    return state, worst, bad


def hold(model, data, q, v):
    '''Keep the arm at q until the viewer window is closed'''
    while v.is_running():
        t = time.time()
        data.ctrl[ARM_IDX] = KP*(q - data.qpos[ARM_IDX]) - KD*data.qvel[ARM_IDX] + data.qfrc_bias[ARM_IDX]
        data.ctrl[GRIPPER_IDX] = lt.OPEN
        mj.mj_step(model, data)
        v.sync()
        time.sleep(max(0.0, model.opt.timestep - (time.time() - t)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plan and run the Lab 3 block patterns.")
    parser.add_argument("--headless", action="store_true", help="run without the viewer")
    parser.add_argument("--seed", type=int, default=0, help="random seed for IK restarts and RRT")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    # 1) Plan everything up front (symbolic A* + motion) so the sim plays without pauses
    print("planning...")
    arm = Franka.FrankArm()
    plans = lt.plan_lab(arm)

    # 2) Scene with the arm at home and the gripper open
    model = build_model()
    data = mj.MjData(model)
    data.qpos[ARM_IDX] = lt.HOME
    data.joint("finger_joint1").qpos[:] = lt.OPEN
    data.joint("finger_joint2").qpos[:] = lt.OPEN
    mj.mj_forward(model, data)

    v = None
    if not args.headless:
        from mujoco import viewer
        v = viewer.launch_passive(model, data)
        v.cam.lookat[:] = [env.GRID_CENTER[0], env.GRID_CENTER[1], 0.1]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.8, 180, -60

    # 3) Play each pattern straight after the previous one, then check where the blocks ended up
    all_ok = True
    monitor = ShelfMonitor()
    try:
        for name, segs, planned in plans:
            print(f"\nrunning {name} ...")
            monitor.reset()
            if not execute(model, data, segs, lt.HOME, v, monitor):
                print("viewer closed -- stopping")
                all_ok = False
                break
            real, worst, bad = sim_state(data)
            clear, link, shelf = monitor.closest
            ok = all(real[c] == planned[c] for c in tp.GRID_CELLS) and not bad and clear >= CLEARANCE_MIN
            all_ok &= ok
            near = f"{1000*clear:.0f} mm ({link} vs {shelf})" if link != "-" else f"> {1000*CLEARANCE_WATCH:.0f} mm"
            print(f"{name}: {'OK' if ok else 'PROBLEM'} -- worst block offset {1000*worst:.1f} mm, "
                  f"closest to a shelf {near}" + (f", misplaced/tipped: {bad}" if bad else ""))
            print(tp.show(real))
        print("\nall patterns OK" if all_ok else "\nsomething went wrong -- see above")
        if v is not None and v.is_running():
            print("close the viewer window to exit")
            hold(model, data, np.array(lt.HOME), v)
    finally:
        if v is not None:
            v.close()
