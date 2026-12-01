import random
import time
import numpy as np
import Franka
import RobotUtil as rt
import Environment as env

random.seed(0)
np.random.seed(0)

arm = Franka.FrankArm()
names, pointsObs, axesObs = env.build_obstacles()
home = [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8]

def report(label, q, TGoal):
    if q is None:
        print(f"{label:28s} -> None")
        return
    T = arm.TcpFK(q)
    print(f"{label:28s} -> q = {np.round(q, 3)} | pos err (mm): {1000*np.linalg.norm(T[:3, 3] - TGoal[:3, 3]):.3f}")

# 1) Round trip: goal from a known config, solved starting at home (no obstacles)
q_true = [0.3, 0.2, -0.1, -1.8, 0.1, 2.0, 0.5]
TGoal = arm.TcpFK(q_true)
report("round trip", arm.TcpInvKin(home, TGoal), TGoal)

# 2) Top-down grasp of the table block (roll = pi -> gripper z axis points down)
TGoal = rt.rpyxyz2H([np.pi, 0, 0], [0.59, 0, 0.025])
report("table pick z=0.025", arm.TcpInvKin(home, TGoal, pointsObs, axesObs), TGoal)

# 3) 5 mm lower: hand collision box reaches the table -> expect None
TGoal = rt.rpyxyz2H([np.pi, 0, 0], [0.59, 0, 0.020])
report("table pick z=0.020", arm.TcpInvKin(home, TGoal, pointsObs, axesObs), TGoal)

# 4) Out of reach -> expect None
TGoal = rt.rpyxyz2H([np.pi, 0, 0], [1.5, 0, 0.5])
t = time.time()
report("unreachable", arm.TcpInvKin(home, TGoal, pointsObs, axesObs), TGoal)
print(f"unreachable took {time.time() - t:.1f} s")
