import numpy as np

import Environment as env
import Grasps as g
import Planner as pl

# Gripper commands (actuator8 target: finger opening per side, m)
OPEN = 0.04
CLOSED = 0.0125     # below the block half-width (0.02) so the fingers squeeze

# Segment timing (s)
JOINT_SPEED = 0.6   # transit segments take max joint change / JOINT_SPEED ...
MIN_MOVE_TIME = 1.0 # ... but at least this long
APPROACH_TIME = 1.5 # straight approach / retreat moves
GRIP_TIME = 1.0     # time given to the gripper to open or close

RETREAT_LIFT = 0.02 # lift while pulling a side-grasped block off a shelf (m)

_, _P, _A = env.build_obstacles()
OBSTACLES = (_P, _A)


def near(surface):
    '''Obstacles without the surface (and its supports) the block sits on -- for the last few cm of an approach'''
    _, P, A = env.build_obstacles(exclude=g.support_names(surface))
    return (P, A)


def move_time(q1, q2):
    return max(MIN_MOVE_TIME, np.max(np.abs(np.subtract(q2, q1)))/JOINT_SPEED)


def transit(arm, q_from, q_to, gripper):
    '''
    Collision-free move between two configurations with the gripper held at one setting
    outputs: plan segments [(q_goal, gripper, duration), ...]
    '''
    path = pl.rrt_connect(arm, q_from, q_to, *OBSTACLES)
    if path is None:
        raise RuntimeError("no collision-free path found")
    return [(q, gripper, move_time(a, q)) for a, q in zip(path[:-1], path[1:])]


def grasp_action(arm, q_from, candidates, surface, grip_in, grip_out, lift=0.0):
    '''
    Shared by pick and place: transit to the pre-pose, approach, switch the gripper, retreat
    outputs: plan segments, and the configuration the arm ends in
    '''
    res = g.solve_grasp(arm, q_from, candidates, OBSTACLES, near(surface))
    if res is None:
        raise RuntimeError("no reachable grasp on " + surface)
    T, qPre, qGrasp = res

    # Retreat back out along the approach, optionally lifting the block clear of the surface
    qOut = qPre
    if lift > 0:
        qLift = arm.TcpInvKin(qPre, g.back_off(T, g.APPROACH_DIST, lift), *OBSTACLES, n_random=0)
        if qLift is not None and not arm.DetectCollisionEdge(qGrasp, qLift, *near(surface)):
            qOut = qLift

    plan = transit(arm, q_from, qPre, grip_in)
    plan += [(qGrasp, grip_in, APPROACH_TIME),
             (qGrasp, grip_out, GRIP_TIME),
             (qOut, grip_out, APPROACH_TIME)]
    return plan, qOut


def pick(arm, q_from, candidates, surface, lift=0.0):
    return grasp_action(arm, q_from, candidates, surface, OPEN, CLOSED, lift)


def place(arm, q_from, candidates, surface):
    return grasp_action(arm, q_from, candidates, surface, CLOSED, OPEN)


def build_run(arm, home, left_x, right_shelf, right_x):
    '''
    Full lab task as a list of plan segments [(q_goal, gripper, duration), ...] starting and ending at home:
    top-down pick from the table -> top-down place on the left shelf -> side regrasp -> side place on a right shelf
    '''
    lift = [0, 0, g.GRASP_DZ]
    drop = [0, 0, g.PLACE_DZ + g.GRASP_DZ]
    left_block = g.block_on_shelf("LShelfBottom", left_x)
    right_block = g.block_on_shelf(right_shelf, right_x)

    plan = [(home, OPEN, GRIP_TIME)]  # settle at home with the gripper open

    seg, q = pick(arm, home, [g.top_down(np.add(g.TABLE_BLOCK, lift), 0.0)], "TablePlane")
    plan += seg
    seg, q = place(arm, q, [g.top_down(left_block + drop, np.pi/2), g.top_down(left_block + drop, 0.0)], "LShelfBottom")
    plan += seg
    seg, q = pick(arm, q, [g.side(left_block + lift, [0, 1])], "LShelfBottom", lift=RETREAT_LIFT)
    plan += seg
    seg, q = place(arm, q, [g.side(right_block + drop, [0, -1])], right_shelf)
    plan += seg
    plan += transit(arm, q, home, OPEN)
    return plan
