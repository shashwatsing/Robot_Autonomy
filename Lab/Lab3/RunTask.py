import random
import time
import numpy as np
import mujoco as mj
from mujoco import viewer
import xml.etree.ElementTree as ET

import RobotUtil as rt
import Franka
import Task
import Grasps as g
from Environment import BLOCKS
from SimpleScript import ROOT_MODEL_XML, MODEL_XML, KP, KD

HOME = [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8]

# (left shelf x, right shelf, right shelf x) -- one per demo run
RUNS = [(0.40, "RShelfBottom", 0.40),
        (0.30, "RShelfMiddle", 0.45),
        (0.50, "RShelfTop", 0.35)]

ARM_IDX = [0, 1, 2, 3, 4, 5, 6]
GRIPPER_IDX = 7


def build_model():
    '''Same scene as SimpleScript: shelves from BLOCKS plus the free green block on the table'''
    tree = ET.parse(ROOT_MODEL_XML)
    for name, pos, size in BLOCKS:
        rt.add_free_block_to_model(tree=tree, name=name, pos=pos, density=20, size=size, rgba=[0.2, 0.2, 0.9, 1], free=False)
    rt.add_free_block_to_model(tree=tree, name="Block", pos=g.TABLE_BLOCK, density=20, size=[g.BLOCK_HALF]*3, rgba=[0.0, 0.9, 0.2, 1], free=True)
    tree.write(MODEL_XML, encoding="utf-8", xml_declaration=True)
    return mj.MjModel.from_xml_path(MODEL_XML)


def reset_block(model, data):
    '''Put the block back at its start pose on the table (between runs)'''
    jnt = model.body("Block").jntadr[0]
    qadr, vadr = model.jnt_qposadr[jnt], model.jnt_dofadr[jnt]
    data.qpos[qadr:qadr+7] = list(g.TABLE_BLOCK) + [1, 0, 0, 0]
    data.qvel[vadr:vadr+6] = 0
    mj.mj_forward(model, data)


def execute(model, data, plan, q_start, v=None):
    '''
    Track each plan segment with a min-jerk trajectory and the PD + gravity compensation controller
    from SimpleScript. With a viewer (v) it runs in real time; without one it runs as fast as possible.
    '''
    dt = model.opt.timestep
    q_from = np.array(q_start, dtype=float)
    for q_goal, gripper, duration in plan:
        q_goal = np.array(q_goal, dtype=float)
        for k in range(int(duration/dt)):
            step_start = time.time()
            q_des, qd_des = rt.interp_min_jerk(q_from, q_goal, k*dt, duration)

            q = data.qpos[ARM_IDX].copy()
            qd = data.qvel[ARM_IDX].copy()
            data.ctrl[ARM_IDX] = KP*(q_des - q) + KD*(qd_des - qd) + data.qfrc_bias[ARM_IDX]
            data.ctrl[GRIPPER_IDX] = gripper

            mj.mj_step(model, data)
            if v is not None:
                if not v.is_running():
                    return False
                v.sync()
                time.sleep(max(0.0, dt - (time.time() - step_start)))
        q_from = q_goal
    return True


if __name__ == "__main__":
    random.seed(0)
    np.random.seed(0)
    arm = Franka.FrankArm()

    # 1) Plan every run up front so the simulation plays without pauses
    plans = []
    for left_x, right_shelf, right_x in RUNS:
        t = time.time()
        plans.append(Task.build_run(arm, HOME, left_x, right_shelf, right_x))
        print(f"planned run (left x={left_x}, {right_shelf} x={right_x}): {len(plans[-1])} segments, "
              f"{sum(s[2] for s in plans[-1]):.0f} s of motion, {time.time() - t:.1f} s to plan")

    # 2) Build the scene and start the arm at home
    model = build_model()
    data = mj.MjData(model)
    data.qpos[ARM_IDX] = HOME
    mj.mj_forward(model, data)

    # 3) Execute each run in the viewer, resetting the block in between
    v = viewer.launch_passive(model, data)
    v.cam.distance = 3.0
    v.cam.azimuth += 90
    try:
        for i, ((left_x, right_shelf, right_x), plan) in enumerate(zip(RUNS, plans)):
            if i > 0:
                reset_block(model, data)
            if not execute(model, data, plan, HOME, v):
                break
            target = g.block_on_shelf(right_shelf, right_x)
            block = data.body("Block").xpos
            print(f"run {i+1}: block at {np.round(block, 3)}, target {np.round(target, 3)}, "
                  f"error {1000*np.linalg.norm(block - target):.0f} mm")
    finally:
        v.close()
