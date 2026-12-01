import random
import time
import numpy as np
import Franka
import Environment as env
import Grasps as g

random.seed(0)
np.random.seed(0)

arm = Franka.FrankArm()
home = [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8]
_, P, A = env.build_obstacles()
obstacles = (P, A)

def near(surface):
    _, P, A = env.build_obstacles(exclude=g.support_names(surface))
    return (P, A)

def approach_dev(qPre, qGrasp):
    # how far the joint-space approach strays from the straight fingertip line (mm)
    p0, p1 = arm.TcpFK(qPre)[:3, 3], arm.TcpFK(qGrasp)[:3, 3]
    d = (p1 - p0)/np.linalg.norm(p1 - p0)
    dev = 0
    for s in np.linspace(0, 1, 11):
        p = arm.TcpFK([a + s*(b - a) for a, b in zip(qPre, qGrasp)])[:3, 3]
        dev = max(dev, np.linalg.norm((p - p0) - np.dot(p - p0, d)*d))
    return 1000*dev

# (left shelf x, right shelf, right shelf x) -- one per demo run
RUNS = [(0.40, "RShelfBottom", 0.40),
        (0.30, "RShelfMiddle", 0.45),
        (0.50, "RShelfTop", 0.35)]

for left_x, right_shelf, right_x in RUNS:
    print(f"=== run: left x={left_x}, {right_shelf} x={right_x}")
    t = time.time()
    lift = [0, 0, g.GRASP_DZ]
    drop = [0, 0, g.PLACE_DZ + g.GRASP_DZ]
    left_block = g.block_on_shelf("LShelfBottom", left_x)
    right_block = g.block_on_shelf(right_shelf, right_x)
    steps = [
        ("pick table (top-down)", "TablePlane",
         [g.top_down(np.add(g.TABLE_BLOCK, lift), 0.0)]),
        ("place left (top-down)", "LShelfBottom",
         [g.top_down(left_block + drop, np.pi/2), g.top_down(left_block + drop, 0.0)]),
        ("regrasp left (side)", "LShelfBottom",
         [g.side(left_block + lift, [0, 1])]),
        ("place right (side)", right_shelf,
         [g.side(right_block + drop, [0, -1])]),
    ]
    q = home
    for label, surface, candidates in steps:
        res = g.solve_grasp(arm, q, candidates, obstacles, near(surface))
        if res is None:
            print(f"  {label:24s} FAILED")
            break
        T, qPre, qGrasp = res
        print(f"  {label:24s} qGrasp = {np.round(qGrasp, 2)} | approach off-line {approach_dev(qPre, qGrasp):.1f} mm")
        q = qPre   # next step starts from this step's pre-pose (the retreat)
    print(f"  ({time.time() - t:.1f} s)")
