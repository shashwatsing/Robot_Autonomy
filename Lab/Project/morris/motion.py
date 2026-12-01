"""Build and check Nine Holes motions in the Lab 3 MuJoCo environment."""
import argparse
import copy
import json
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

# Lab 3 modules use sibling imports. Keep this dependency out of the terminal game.
LAB3 = Path(__file__).resolve().parents[2] / "Lab3"
sys.path.insert(0, str(LAB3))
import Environment as env
import Franka
import Grasps as grasps
import Lab3Task as task
import RobotUtil
import RunLab3 as sim

BOARD = tuple(str(i) for i in range(1, 10))
SLOTS = ("slot1", "slot2", "slot3")
# At release the carried cube consistently lands about 3.5 mm forward
# of the board target. Compensate at the place pose, in the robot base frame.
SIM_RELEASE_X_CORRECTION = -.0035
DEFAULT_LIBRARY = Path(__file__).with_name("motions.json")


def layout(spacing):
    positions = {}
    for index, point in enumerate(BOARD):
        row, col = divmod(index, 3)
        positions[point] = np.array([0.43 + (1-row)*spacing, (1-col)*spacing,
                                     env.BLOCK_CENTER_Z])
    for i, name in enumerate(SLOTS):
        positions[name] = env.SIDE_SLOTS["Red", i].copy()
        positions[name][1] = .20  # keep the supply clear of the widened left column
    return positions


def scene(positions, pieces=None):
    tree = ET.parse(env.SOURCE_XML)
    root = tree.getroot()
    root.find("compiler").set("meshdir", str(env.MODEL_DIR / "assets"))
    # Lab 3 limited the finger target to 5 mm per side. Allow the project
    # probe to command zero aperture while keeping the original grasp targets.
    root.find("actuator/position[@name='actuator8']").set("ctrlrange", "0 0.04")
    world = root.find("worldbody")
    world.remove(world.find("body[@name='Block']"))
    # Midpoint at the bottom of the two fingers, in the Panda hand frame.
    ET.SubElement(world.find(".//body[@name='hand']"), "site", name="probe_tip",
                  pos="0 0 0.1123", size=".001", rgba="0 0 0 0")
    for name, pos in positions.items():
        if pieces is None or name in pieces:
            color = pieces[name] if pieces is not None else ("Red" if name in SLOTS else "Blue")
            RobotUtil.add_free_block_to_model(tree, "piece_" + name, pos, env.BLOCK_DENSITY,
                                             [env.BLOCK_HALF]*3, env.COLORS[color], True)
        if name in BOARD:
            ET.SubElement(world, "site", name="point_" + name, type="cylinder",
                          pos=f"{pos[0]} {pos[1]} {env.TABLE_TOP}", size=".024 .0002",
                          rgba=".4 .4 .4 1")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def plan(positions):
    arm = Franka.FrankArm()
    blocks = [[name, p, [env.BLOCK_HALF + task.BLOCK_MARGIN]*3] for name, p in positions.items()]
    _, points, axes = env.build_obstacles(blocks)
    obstacles = (task.SCENE[0] + points, task.SCENE[1] + axes)
    motions = {}
    for name, pos in positions.items():
        # Board fingers open along y; side-slot fingers open along x.
        yaw = np.pi / 2 if name in SLOTS else 0
        for action in (("pick",) if name in SLOTS else ("pick", "place")):
            picking = action == "pick"
            z = grasps.GRASP_DZ + (0 if picking else grasps.PLACE_DZ)
            x_offset = 0 if picking else SIM_RELEASE_X_CORRECTION
            pose = grasps.top_down(pos + [x_offset, 0, z], yaw)
            before, after = (task.OPEN, task.CLOSED) if picking else (task.CLOSED, task.OPEN)
            result = task.grasp_action(arm, task.HOME, [pose], obstacles, before, after)
            if result is None:
                raise RuntimeError(f"no reachable {action} at {name}")
            segments, pre = result
            # Finish every pick / place at a common pose so any pair can be composed.
            if picking:
                segments.insert(0, (task.HOME, task.OPEN, task.GRIP_TIME))
            motions[f"{action}_{name}"] = segments + task.transit(arm, pre, task.HOME, after, obstacles)
            if picking and name in BOARD:
                transit = task.transit(arm, task.HOME, pre, task.CLOSED, obstacles)
                # Closing abruptly in free space makes the Lab 3 finger model
                # overshoot its lower limit. Close gradually before transit.
                close = [(task.HOME, w, .35) for w in np.linspace(task.OPEN, task.CLOSED, 6)]
                motions[f"hover_{name}"] = close + transit
                motions[f"return_{name}"] = task.transit(arm, pre, task.HOME, task.CLOSED, obstacles)
    return motions


def initial_data(model):
    data = mj.MjData(model)
    data.qpos[:7] = task.HOME
    for name in ("finger_joint1", "finger_joint2"):
        data.joint(name).qpos[:] = task.OPEN
    mj.mj_forward(model, data)
    return data


class Monitor(sim.ShelfMonitor):
    """Use Lab 3's sampled clearance check with the project scene."""
    def __init__(self, model, positions):
        self.m = copy.copy(model)
        self.d = mj.MjData(self.m)
        self.shelf = {model.body(n).id for n, _, _ in env.BLOCKS if n != "TablePlane"}
        self.robot = {model.body(n).id for n in self.ROBOT}
        for gid, body in enumerate(self.m.geom_bodyid):
            if body in self.shelf:
                self.m.geom_margin[gid] = sim.CLEARANCE_WATCH
        self.expected = positions.copy()
        self.held = None
        self.reset()

    def check(self, data):
        super().check(data)
        if self.closest[0] < sim.CLEARANCE_MIN:
            raise RuntimeError(f"shelf clearance below 20 mm: {self.closest}")
        for name, pos in self.expected.items():
            if name == self.held:
                continue
            body = data.body("piece_" + name)
            if np.linalg.norm(body.xpos - pos) > .001 or body.xmat[8] < .999:
                raise RuntimeError(f"neighbour {name} disturbed during {self.action}")


def check(positions, motions):
    model = scene(positions)
    monitor = Monitor(model, positions)
    worst = 0.0
    for i, source in enumerate((*BOARD, *SLOTS)):
        # Different destination checks that the pick / place primitives compose.
        dest = BOARD[(i + 7) % len(BOARD)]
        data = initial_data(model)
        monitor.expected = positions.copy()
        monitor.held = None
        if source in BOARD:
            monitor.action = "hover_" + source
            hover = motions[monitor.action]
            sim.execute(model, data, hover, task.HOME, monitor=monitor)
            tcp = Franka.FrankArm().TcpFK(data.qpos[:7])[:3, 3]
            target = positions[source] + [0, 0, grasps.GRASP_DZ + grasps.APPROACH_DIST]
            if np.linalg.norm(tcp - target) > .003:
                raise RuntimeError(f"hover missed point {source}")
            sim.execute(model, data, motions["return_" + source], hover[-1][0], monitor=monitor)
        monitor.held = source
        monitor.action = "pick_" + source
        sim.execute(model, data, motions[monitor.action], task.HOME, monitor=monitor)
        body = data.body("piece_" + source)
        tcp = Franka.FrankArm().TcpFK(data.qpos[:7])[:3, 3]
        width = sum(float(data.joint(n).qpos[0]) for n in ("finger_joint1", "finger_joint2"))
        if np.linalg.norm(body.xpos - tcp) > .015 or not .032 < width < .048:
            raise RuntimeError(f"missed pick at {source} (width {width:.4f} m)")
        # Fixture change at home: move the destination occupant to the vacated
        # source, so every OTHER site is occupied throughout the placement too.
        joint = model.body_jntadr[model.body("piece_" + dest).id]
        addr = model.jnt_qposadr[joint]
        data.qpos[addr:addr+7] = [*positions[source], 1, 0, 0, 0]
        vel = model.jnt_dofadr[joint]
        data.qvel[vel:vel+6] = 0
        mj.mj_forward(model, data)
        monitor.expected[dest] = positions[source]
        monitor.action = "place_" + dest
        sim.execute(model, data, motions[monitor.action], task.HOME, monitor=monitor)
        error = np.linalg.norm(body.xpos[:2] - positions[dest][:2])
        if (error > sim.PLACE_TOL or abs(body.xpos[2] - env.BLOCK_CENTER_Z) > sim.TIPPED_TOL
                or body.xmat[8] < .99):
            raise RuntimeError(f"placement {source} -> {dest} failed: {body.xpos}")
        worst = max(worst, error)
        print(f"  {source} -> {dest}: {1000*error:.1f} mm", flush=True)
    return {"max_xy_error_mm": 1000*worst, "sampled_shelf_clearance_mm": 1000*monitor.closest[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spacing", type=float, default=.085, help="board spacing in metres")
    parser.add_argument("--output", type=Path, default=DEFAULT_LIBRARY)
    args = parser.parse_args()
    random.seed(0)
    positions = layout(args.spacing)
    print(f"Planning at {100*args.spacing:g} cm spacing ...", flush=True)
    motions = plan(positions)
    print("Replaying in MuJoCo ...", flush=True)
    checks = check(positions, motions)
    library = dict(spacing_m=args.spacing, home=task.HOME, positions=positions,
                   motions=motions, checks=checks)
    output = json.dumps(library, default=lambda a: a.tolist(), allow_nan=False)
    args.output.write_text(output + "\n")
    print(f"Wrote {args.output}. {checks}")


if __name__ == "__main__":
    main()
