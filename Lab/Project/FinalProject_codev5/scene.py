import numpy as np
import xml.etree.ElementTree as ET
import RobotUtil as rt

# Scene geometry: same numbers as SimpleScript.py (MuJoCo half-sizes)

ROOT_MODEL_XML = "franka_emika_panda/panda_torque_table.xml"
MODEL_XML = "franka_emika_panda/panda_torque_table_shelves.xml"

EndofTable = 0.55 + 0.135 + 0.05

# ---- World calibrated from the taught poses (waypoints.json), no hardware measurements ----
# TABLE_Z: table surface height in the robot base frame. The taught picks hold the block with the
#   fingertips at z = 0.035-0.041 m; with the table at 1.5 cm the block center sits at that height.
# SHELF_DY: both shelf units moved away from the robot (left +y, right -y) by this much. At the
#   nominal position the simulated hand touches the shelf plate's front edge at 3 of the taught
#   side-grasp/release poses; 2.0 cm removes every contact, +0.5 cm margin. The taught side grasps
#   (fingertips at z 0.164-0.174) match the nominal shelf HEIGHT, so heights are unchanged.
TABLE_Z = 0.015
SHELF_DY = 0.025

BLOCKS = [
    ["TablePlane",[EndofTable-0.275,0.,TABLE_Z-0.005],[0.275, 0.504, 0.0051]],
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

# Manipulated block (cube, half-size 0.02 m) and where it starts on the table
BLOCK_HALF = 0.02
BLOCK_START = [EndofTable - 0.145, 0.0, TABLE_Z + BLOCK_HALF]

# Shelf surface heights (top of each shelf plate)
SHELF_Z = {
    "left":         0.1375 + 0.01,   # 0.1475
    "right_bottom": 0.1375 + 0.01,   # 0.1475
    "right_middle": 0.3375 + 0.01,   # 0.3475
    "right_top":    0.5375 + 0.01,   # 0.5475
}
SHELF_EDGE_Y = 0.504 - 0.09 - 0.135   # |y| of the shelf edge nearest the robot (0.279)

# apply the shelf calibration to the obstacle list and the surface heights
BLOCKS = [[n, [p[0], p[1] + (SHELF_DY if n[0] == "L" else -SHELF_DY), p[2]] if n[0] in "LR" else p, s]
          for n, p, s in BLOCKS]
SHELF_EDGE_Y += SHELF_DY


BLOCK_COLORS = [[0.0, 0.9, 0.2, 1], [0.95, 0.6, 0.0, 1], [0.9, 0.1, 0.6, 1]]


def block_name(i):
    return "Block%d" % (i + 1)


def build_model_xml(block_starts=None):
    """Write the MuJoCo scene (table + shelves + one free block per run) to MODEL_XML.
    block_starts: list of block-center positions on the table (default: one block at BLOCK_START)."""
    if block_starts is None:
        block_starts = [BLOCK_START]
    tree = ET.parse(ROOT_MODEL_XML)
    for name, pos, size in BLOCKS:
        rt.add_free_block_to_model(tree=tree, name=name, pos=pos, density=20,
                                   size=size, rgba=[0.2, 0.2, 0.9, 1], free=False)
    for i, p in enumerate(block_starts):
        rt.add_free_block_to_model(tree=tree, name=block_name(i), pos=[p[0], p[1], p[2]],
                                   density=20, size=[BLOCK_HALF]*3,
                                   rgba=BLOCK_COLORS[i % len(BLOCK_COLORS)], free=True)
    tree.write(MODEL_XML, encoding="utf-8", xml_declaration=True)


def block_box(center):
    """A block (cube) at `center` as an obstacle box for the collision checker."""
    pts, axes = rt.BlockDesc2Points(rt.rpyxyz2H([0, 0, 0], center), [2 * BLOCK_HALF] * 3)
    return np.array(pts), np.array(axes)


def obstacle_boxes():
    """Shelf/table boxes for the SAT collision checker (full sizes = 2 x half-sizes)."""
    pointsObs, axesObs = [], []
    for name, pos, size in BLOCKS:
        H = rt.rpyxyz2H([0, 0, 0], pos)
        pts, axes = rt.BlockDesc2Points(H, 2 * np.array(size))
        pointsObs.append(np.array(pts))
        axesObs.append(np.array(axes))
    return pointsObs, axesObs


def shelf_target(shelf, x, y_from_edge=0.021):
    """Block-center position on a shelf: x along the shelf, placed near the robot-side edge."""
    y = SHELF_EDGE_Y + y_from_edge
    if shelf.startswith("right"):
        y = -y
    return np.array([x, y, SHELF_Z[shelf] + BLOCK_HALF])


# ---------- Task settings (shared by run_lab2.py and run_real.py) ----------
# Home configuration (first waypoint of SimpleScript.py), gripper excluded
Q_HOME = [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8]

# Three runs: (left-shelf spot, right-shelf spot). Change these to vary the task.
# Right-shelf x values chosen so every joint stays >= 0.3 rad from its limit
# (the middle shelf is not reachable below x ~ 0.35 with a straight side approach).
RUNS = [
    (shelf_target("left", 0.25), shelf_target("right_bottom", 0.30)),
    (shelf_target("left", 0.35), shelf_target("right_middle", 0.42)),
    (shelf_target("left", 0.48), shelf_target("right_top",    0.48)),
]

# frankapy reset pose (read with guide_mode.py in Lab 2): the tic-tac-toe game starts every turn here
Q_HOME_RESET = [-2.92280326e-04, -7.84646157e-01, 1.63707607e-04, -2.35604089e+00,
                -3.18698273e-04, 1.57102852e+00, 7.85129541e-01]
