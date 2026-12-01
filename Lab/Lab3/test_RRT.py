import random
import time
import numpy as np
import Franka
import Environment as env
import Grasps as g
import Planner as pl

random.seed(0)
np.random.seed(0)

arm = Franka.FrankArm()
home = [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8]
_, P, A = env.build_obstacles()
obstacles = (P, A)

def near(surface):
    _, P, A = env.build_obstacles(exclude=g.support_names(surface))
    return (P, A)

# (left shelf x, right shelf, right shelf x) -- one per demo run
RUNS = [(0.40, "RShelfBottom", 0.40),
        (0.30, "RShelfMiddle", 0.45),
        (0.50, "RShelfTop", 0.35)]

for left_x, right_shelf, right_x in RUNS:
    print(f"=== run: left x={left_x}, {right_shelf} x={right_x}")
    lift = [0, 0, g.GRASP_DZ]
    drop = [0, 0, g.PLACE_DZ + g.GRASP_DZ]
    left_block = g.block_on_shelf("LShelfBottom", left_x)
    right_block = g.block_on_shelf(right_shelf, right_x)
    steps = [
        ("table", "TablePlane", [g.top_down(np.add(g.TABLE_BLOCK, lift), 0.0)]),
        ("left place", "LShelfBottom", [g.top_down(left_block + drop, np.pi/2), g.top_down(left_block + drop, 0.0)]),
        ("left side", "LShelfBottom", [g.side(left_block + lift, [0, 1])]),
        ("right place", right_shelf, [g.side(right_block + drop, [0, -1])]),
    ]

    # Pre-poses of every step, starting and ending at home
    stops = [("home", home)]
    q = home
    for label, surface, candidates in steps:
        T, qPre, qGrasp = g.solve_grasp(arm, q, candidates, obstacles, near(surface))
        stops.append((label, qPre))
        q = qPre
    stops.append(("home", home))

    # Plan between consecutive pre-poses
    for (name1, q1), (name2, q2) in zip(stops[:-1], stops[1:]):
        t = time.time()
        path = pl.rrt_connect(arm, q1, q2, P, A)
        dt = time.time() - t
        if path is None:
            print(f"  {name1:11s} -> {name2:11s} FAILED")
            continue
        # Re-check every edge at 4x finer resolution than the planner used
        ok = not any(pl.edge_in_collision(arm, a, b, P, A, max_seg=0.05) for a, b in zip(path[:-1], path[1:]))
        print(f"  {name1:11s} -> {name2:11s} {len(path)} waypoints, {dt:4.1f} s, collision free: {ok}")
