from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

import RobotUtil as rt

# Fixed scene geometry retained from Lab 2 for collision checking.
EndofTable=0.55+0.135+0.05

# [name, center xyz, half-sizes xyz] -- MuJoCo box sizes are half-extents
BLOCKS=[
        ["TablePlane",[EndofTable-0.275,0.,-0.005],[0.275, 0.504, 0.0051]],
        ["LShelfDistal",[EndofTable-0.09-0.0225, 0.504-0.045-0.0225, 0.315],[0.0225, 0.0225, 0.315]],
        ["LShelfProximal",[EndofTable-0.55-0.0225, 0.504-0.045-0.0225, 0.3825-0.135],[0.0225, 0.0225, 0.3825]],
        ["LShelfBack",[EndofTable-0.55-0.0225-0.09, 0.504-0.045-0.0225, 0.3825-0.135],[0.0225, 0.0225, 0.3825]],
        ["LShelfMid",[EndofTable-0.32, 0.504-0.045-0.0225, 0.315],[0.0225, 0.0225, 0.315]],
        ["LShelfArch",[EndofTable-0.275-0.135+0.0225, 0.504-0.045-0.0225, 0.63+0.0225],[0.315, 0.0225, 0.0225]],
        ["LShelfBottom",[EndofTable-0.275-0.135+0.0225, 0.504-0.09-0.135/2., 0.1375+0.005],[0.2525, 0.135/2., 0.005]],
        ["LShelfBottomSupp1",[EndofTable-0.55-0.0225-0.09+0.045, 0.504-0.225/2., 0.1375-0.0225],[0.0225, 0.1125, 0.0225]],
        ["LShelfBottomSupp2",[EndofTable-0.32-0.045, 0.504-0.225/2., 0.1375-0.0225],[0.0225, 0.1125, 0.0225]],
        ["LShelfBottomSupp3",[EndofTable-0.09-0.0225-0.045, 0.504-0.225/2., 0.1375-0.0225],[0.0225, 0.1125, 0.0225]],
        ["LShelfBottomSuppB",[EndofTable-0.275-0.135+0.0225, 0.504-0.0225,0.1375+0.0225],[0.315, 0.0225, 0.0225]],
        ["RShelfDistal",[EndofTable-0.09-0.0225, -0.504+0.045+0.0225, 0.315],[0.0225, 0.0225, 0.315]],
        ["RShelfProximal",[EndofTable-0.55-0.0225, -0.504+0.045+0.0225, 0.3825-0.135],[0.0225, 0.0225, 0.3825]],
        ["RShelfBack",[EndofTable-0.55-0.0225-0.09, -0.504+0.045+0.0225, 0.3825-0.135],[0.0225, 0.0225, 0.3825]],
        ["RShelfMid",[EndofTable-0.32, -0.504+0.045+0.0225, 0.315],[0.0225, 0.0225, 0.315]],
        ["RShelfArch",[EndofTable-0.275-0.135+0.0225, -0.504+0.045+0.0225, 0.63+0.0225],[0.315, 0.0225, 0.0225]],
        ["RShelfBottom",[EndofTable-0.275-0.135+0.0225, -0.504+0.09+0.135/2., 0.1375+0.005],[0.2525, 0.135/2., 0.005]],
        ["RShelfBottomSupp1",[EndofTable-0.55-0.0225-0.09+0.045, -0.504+0.225/2., 0.1375-0.0225],[0.0225, 0.1125, 0.0225]],
        ["RShelfBottomSupp2",[EndofTable-0.32-0.045, -0.504+0.225/2., 0.1375-0.0225],[0.0225, 0.1125, 0.0225]],
        ["RShelfBottomSupp3",[EndofTable-0.09-0.0225-0.045, -0.504+0.225/2., 0.1375-0.0225],[0.0225, 0.1125, 0.0225]],
        ["RShelfBottomSuppB",[EndofTable-0.275-0.135+0.0225, -0.504+0.0225,0.1375+0.0225],[0.315, 0.0225, 0.0225]],
        ["RShelfMiddle",[EndofTable-0.275-0.135+0.0225, -0.504+0.09+0.135/2., 0.1375+0.005+.2],[0.2525, 0.135/2., 0.005]],
        ["RShelfMiddleSupp1",[EndofTable-0.55-0.0225-0.09+0.045, -0.504+0.225/2., 0.1375-0.0225+.2],[0.0225, 0.1125, 0.0225]],
        ["RShelfMiddleSupp2",[EndofTable-0.32-0.045, -0.504+0.225/2., 0.1375-0.0225+.2],[0.0225, 0.1125, 0.0225]],
        ["RShelfMiddleSupp3",[EndofTable-0.09-0.0225-0.045, -0.504+0.225/2., 0.1375-0.0225+.2],[0.0225, 0.1125, 0.0225]],
        ["RShelfMiddleSuppB",[EndofTable-0.275-0.135+0.0225, -0.504+0.0225,0.1375+0.0225+.2],[0.315, 0.0225, 0.0225]],
        ["RShelfTop",[EndofTable-0.275-0.135+0.0225, -0.504+0.09+0.135/2., 0.1375+0.005+.4],[0.2525, 0.135/2., 0.005]],
        ["RShelfTopSupp1",[EndofTable-0.55-0.0225-0.09+0.045, -0.504+0.225/2., 0.1375-0.0225+.4],[0.0225, 0.1125, 0.0225]],
        ["RShelfTopSupp2",[EndofTable-0.32-0.045, -0.504+0.225/2., 0.1375-0.0225+.4],[0.0225, 0.1125, 0.0225]],
        ["RShelfTopSupp3",[EndofTable-0.09-0.0225-0.045, -0.504+0.225/2., 0.1375-0.0225+.4],[0.0225, 0.1125, 0.0225]],
        ["RShelfTopSuppB",[EndofTable-0.275-0.135+0.0225, -0.504+0.0225,0.1375+0.0225+.4],[0.315, 0.0225, 0.0225]],
    ]


MODEL_DIR = Path(__file__).resolve().parent / "franka_emika_panda"
SOURCE_XML = MODEL_DIR / "panda_torque_table_shelves.xml"
OUTPUT_XML = MODEL_DIR / "panda_lab3.xml"

# Lab 3 layout. All sizes and positions are in meters.
BLOCK_HALF = 0.02  # MuJoCo half-extent: each block is a 4 cm cube.
BLOCK_DENSITY = 20  # Retain the Lab 2 block density.
TABLE_TOP = next(pos[2] + half[2]
                 for name, pos, half in BLOCKS if name == "TablePlane")
BLOCK_CENTER_Z = TABLE_TOP + BLOCK_HALF
GRID_CENTER = np.array([0.40, 0.0])  # 10 cm closer to the robot than the first layout
GRID_SPACING = 0.055  # 15 mm gap: room for ~5 mm placement error, fingers (4.0-5.6 cm out) still hit neighbours

# Looking forward from the robot: +x is forward, +y is left.
# Row 0 is the far row; column 0 is the left column.
# Positions represent block centers, not their bottom faces or grasp points.
GRID_POSITIONS = {
    (row, col): np.array([
        GRID_CENTER[0] + (1 - row) * GRID_SPACING,
        GRID_CENTER[1] + (1 - col) * GRID_SPACING,
        BLOCK_CENTER_Z,
    ])
    for row in range(3)
    for col in range(3)
}

# Side storage slots: 4 per colour. Red is on the robot's left (+y), blue on its right (-y).
# Keys are (color, index) so the task planner can name them, e.g. ("Red", 0).
SLOT_SPACING = 0.09  # 5 cm gaps: fingers opening along x (yaw 90) clear the next slot by ~14 mm
# The slot columns are centred 5 cm farther out than the grid: a top-down grasp closer than
# x ~ 0.30 folds joint 4 to its limit (-176 deg) and the approach stops being straight.
SLOT_CENTER_X = GRID_CENTER[0] + 0.05
SIDE_SLOTS = {
    (color, i): np.array([SLOT_CENTER_X + (1.5 - i) * SLOT_SPACING, y, BLOCK_CENTER_Z])
    for color, y in [("Red", 0.16), ("Blue", -0.16)]
    for i in range(4)
}
COLORS = {"Red": [0.9, 0.1, 0.1, 1], "Blue": [0.1, 0.3, 0.9, 1]}

# (body name, initial center xyz, RGBA). These blocks are movable and deliberately
# separate from the fixed table/shelf descriptors in BLOCKS. Names: Red1..Red4, Blue1..Blue4.
INITIAL_BLOCKS = [
    (f"{color}{i + 1}", pos, COLORS[color])
    for (color, i), pos in SIDE_SLOTS.items()
]

# Every place a block can sit: grid cells keyed (row, col), side slots keyed (color, i)
LOCATIONS = {**GRID_POSITIONS, **SIDE_SLOTS}


def build_obstacles(blocks=BLOCKS, exclude=(), margin=0.0):
    """
    Converts the scene blocks into collision boxes for Franka.DetectCollision

    Args:
        - blocks: list of [name, center xyz, half-sizes xyz]
        - exclude: names of blocks to leave out (e.g. a surface you are grasping from)
        - margin: padding added to every side of each box (m)

    Returns:
        - names, pointsObs, axesObs (same order)
    """
    names, pointsObs, axesObs = [], [], []
    for name, pos, half_size in blocks:
        if name in exclude:
            continue
        H = rt.rpyxyz2H([0, 0, 0], pos)
        points, axes = rt.BlockDesc2Points(H, 2*(np.array(half_size)+margin)) #BlockDesc2Points expects full dimensions
        names.append(name)
        pointsObs.append(points)
        axesObs.append(axes)
    return names, pointsObs, axesObs


def build_scene():
    """Build the initial Lab 3 scene from the existing shelf XML in memory."""
    tree = ET.parse(SOURCE_XML)
    world = tree.getroot().find("worldbody")

    # Replace the single green Lab 2 block; retain the robot and fixed geometry.
    old_block = world.find("body[@name='Block']")
    if old_block is not None:
        world.remove(old_block)

    # Thin visual markers indicate the nine placement locations. They must not
    # collide with blocks or the gripper, or appear in planner obstacle lists.
    for (row, col), pos in GRID_POSITIONS.items():
        ET.SubElement(world, "geom", {
            "name": f"grid_{row}_{col}",
            "type": "box",
            "pos": f"{pos[0]} {pos[1]} {TABLE_TOP + 0.0001}",
            "size": f"{BLOCK_HALF} {BLOCK_HALF} 0.0001",
            "rgba": "0.35 0.35 0.35 1",
            "contype": "0",
            "conaffinity": "0",
        })

    for name, pos, rgba in INITIAL_BLOCKS:
        rt.add_free_block_to_model(
            tree=tree,
            name=name,
            pos=pos,
            density=BLOCK_DENSITY,
            size=[BLOCK_HALF] * 3,
            rgba=rgba,
            free=True,
        )

    return tree


def preview_scene():
    """Open the generated scene and hold the robot at its Lab 2 home pose."""
    import time
    import mujoco as mj
    from mujoco import viewer
    from SimpleScript import KP, KD, WAYPOINTS

    model = mj.MjModel.from_xml_path(str(OUTPUT_XML))
    data = mj.MjData(model)
    home = WAYPOINTS[0, :7].copy()
    data.qpos[:7] = home
    data.joint("finger_joint1").qpos[:] = 0.04
    data.joint("finger_joint2").qpos[:] = 0.04
    data.ctrl[7] = 0.04
    mj.mj_forward(model, data)

    with viewer.launch_passive(model, data) as v:
        v.cam.lookat[:] = [GRID_CENTER[0], GRID_CENTER[1], 0.1]
        v.cam.distance = 1.8
        v.cam.azimuth = 180
        v.cam.elevation = -60

        while v.is_running():
            start = time.perf_counter()
            data.ctrl[:7] = (
                data.qfrc_bias[:7]
                + KP * (home - data.qpos[:7])
                - KD * data.qvel[:7]
            )
            data.ctrl[7] = 0.04
            mj.mj_step(model, data)
            v.sync()
            time.sleep(max(0.0, model.opt.timestep - (time.perf_counter() - start)))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build and preview the Lab 3 environment.")
    parser.add_argument("--view", action="store_true",
                        help="open the MuJoCo viewer (use mjpython on macOS)")
    args = parser.parse_args()

    scene = build_scene()
    # Keep the generated XML beside the template so its relative assets path
    # resolves correctly. Re-running regenerates only the Lab 3 output file.
    scene.write(OUTPUT_XML, encoding="utf-8", xml_declaration=True)
    print(f"Created: {OUTPUT_XML}")
    print(f"{len(INITIAL_BLOCKS)} movable blocks, {len(GRID_POSITIONS)} grid locations")
    if args.view:
        preview_scene()
