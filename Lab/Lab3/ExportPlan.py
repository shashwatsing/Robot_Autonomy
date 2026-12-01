"""
Step 8a -- run on YOUR LAPTOP (mujoco env). Plans everything, checks it in MuJoCo, and writes
lab3_plan.json: the only file RunReal.py needs on the lab PC.

    python ExportPlan.py              # -> lab3_plan.json (refuses to write it if the sim check fails)

The JSON holds joint-space segments [q (7), gripper "open"/"close", duration s]:
  - "guide": hover the closed fingertips just above each starting slot (and the grid cells),
             so you can put the real blocks exactly where the planner expects them
  - "task":  the full Lab 3 run, pattern by pattern (infeasible patterns are already left out)
"""
import argparse
import json
import random
import time

import mujoco as mj
import numpy as np

import Environment as env
import Franka
import Grasps as g
import Lab3Task as lt
import TaskPlanner as tp
import RunLab3 as sim

OUT_FILE = "lab3_plan.json"
FINGERTIP_BELOW_TCP = 0.0092  # closed fingertips stick out this far below the planner's TCP (m)
HOVER_GAP = 0.005             # guide mode: fingertips this far above the block top / table (m)
GUIDE_LIFT = 0.08             # guide mode: rise this far between hover points (m)


def gripper_name(width):
    return "open" if width >= lt.OPEN - 1e-6 else "close"


def to_json(segments):
    return [[[float(v) for v in q], gripper_name(w), float(T)] for q, w, T in segments]


def guide_steps(arm, with_grid):
    '''
    One step per point: [label, segments]. Each step moves to the point with the gripper closed
    and stops there; RunReal waits for Enter before the next step. Slot blocks are added to the
    obstacles as they get placed, so later moves avoid them.
    '''
    points = [("table check: fingertips 5 mm above the TABLE at the grid centre",
               "grid", (1, 1), tp.YAW_ALONG_Y, env.TABLE_TOP)]
    for loc in tp.SLOTS:
        color, i = loc
        points.append((f"put a {color.upper()} block under the fingertips ({color}{i + 1})",
                       "slot", loc, tp.valid_yaws(tp.start_state(), loc)[0],
                       env.LOCATIONS[loc][2] + env.BLOCK_HALF))
    if with_grid:
        points += [(f"grid cell {cell}: mark it on the table if you like", "grid", cell,
                    tp.YAW_ALONG_Y, env.TABLE_TOP) for cell in tp.GRID_CELLS]

    state = {loc: tp.EMPTY for loc in tp.LOCATION_ORDER}
    q, steps = list(lt.HOME), []
    for label, kind, loc, yaw, surface_z in points:
        xyz = np.array([*env.LOCATIONS[loc][:2], surface_z + HOVER_GAP + FINGERTIP_BELOW_TCP])
        T = g.top_down(xyz, yaw)
        res = g.solve_grasp(arm, q, [T], lt.with_blocks(state), lt.APPROACH_OBSTACLES, dist=GUIDE_LIFT)
        if res is None:
            raise RuntimeError(f"guide: no reachable hover pose for {label}")
        _, qUp, qHover = res
        segs = lt.transit(arm, q, qUp, lt.CLOSED, lt.with_blocks(state))
        segs += [(qHover, lt.CLOSED, lt.APPROACH_TIME)]
        steps.append([label, to_json(segs)])
        # leave the point straight up again before the next step
        q = qUp
        steps.append(["(lift)", to_json([(qUp, lt.CLOSED, lt.APPROACH_TIME)])])
        if kind == "slot":
            state[loc] = tp.COLOR_CODE[loc[0]]
    steps.append(["back to home", to_json(lt.transit(arm, q, lt.HOME, lt.OPEN, lt.with_blocks(state)))])
    return steps


def sim_check(plans):
    '''Play the task plans in MuJoCo exactly as exported; True if every pattern comes out right'''
    model = sim.build_model()
    data = mj.MjData(model)
    data.qpos[sim.ARM_IDX] = lt.HOME
    data.joint("finger_joint1").qpos[:] = lt.OPEN
    data.joint("finger_joint2").qpos[:] = lt.OPEN
    mj.mj_forward(model, data)
    monitor, ok_all = sim.ShelfMonitor(), True
    for name, segs, planned in plans:
        monitor.reset()
        sim.execute(model, data, segs, lt.HOME, None, monitor)
        real, worst, bad = sim.sim_state(data)
        clear = monitor.closest[0]
        ok = all(real[c] == planned[c] for c in tp.GRID_CELLS) and not bad and clear >= sim.CLEARANCE_MIN
        ok_all &= ok
        print(f"  sim {name}: {'OK' if ok else 'PROBLEM'} -- worst block offset {1000*worst:.1f} mm, "
              f"closest to a shelf {1000*clear:.0f} mm")
    return ok_all


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plan Lab 3, check it in sim, export it for the real robot.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-grid", action="store_true", help="guide mode: skip hovering over the 9 grid cells")
    parser.add_argument("--force", action="store_true", help="write the file even if the sim check fails")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    arm = Franka.FrankArm()

    print("planning the task...")
    plans = lt.plan_lab(arm)
    print("checking it in MuJoCo...")
    if not sim_check(plans) and not args.force:
        raise SystemExit("sim check failed -- not exporting (use --force to override)")

    print("planning the guide moves...")
    guide = guide_steps(arm, with_grid=not args.no_grid)

    out = {
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "home": [float(v) for v in lt.HOME],
        "skipped": [n for n in tp.PATTERN_ORDER if n not in [p[0] for p in plans]],
        "guide": guide,
        "task": [[name, to_json(segs)] for name, segs, _ in plans],
    }
    json.dump(out, open(OUT_FILE, "w"))
    n = sum(len(s) for _, s in out["task"])
    print(f"wrote {OUT_FILE}: {len(guide)} guide steps, {len(plans)} patterns ({n} segments), "
          f"skipped: {out['skipped']}")
