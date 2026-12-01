"""
Step 5: motion layer for Lab 3.

Turns the symbolic Moves from TaskPlanner into robot plan segments
[(q_goal, gripper, duration), ...] -- the same format RunTask.execute plays.
Reuses the Lab 2 stack: Grasps.solve_grasp (pre-grasp + grasp IK) and
Planner.rrt_connect (collision-free transit).
"""
import time

import numpy as np

import Environment as env
import Grasps as g
import Planner as pl
import TaskPlanner as tp
from Task import OPEN, CLOSED, APPROACH_TIME, GRIP_TIME, move_time

HOME = [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8]
SHOW_TIME = 2.0        # hold at home after each pattern so it is visible in the video (s)
BLOCK_MARGIN = 0.01    # padding around blocks on the table during transit (m)
APPROACH_STEPS = 4          # the 10 cm approach is split into this many IK waypoints on a straight line
MAX_APPROACH_DRIFT = 0.003  # ... and may then stray at most this far sideways (m)

# Fixed scene. The last few cm of an approach (pre-pose -> grasp) are checked without the
# table AND without any blocks: the Franka hand box is ~22 cm wide and would always "hit"
# the neighbours. TaskPlanner.valid_yaws already guarantees the real fingers miss them.
_, _P, _A = env.build_obstacles()
SCENE = (_P, _A)
_, _P, _A = env.build_obstacles(exclude=g.support_names("TablePlane"))
APPROACH_OBSTACLES = (_P, _A)


def block_obstacles(state, skip=()):
    '''Collision boxes (pointsObs, axesObs) for every block on the table in state, except locations in skip'''
    blocks = [[f"block{loc}", env.LOCATIONS[loc], [env.BLOCK_HALF + BLOCK_MARGIN]*3]
              for loc in tp.LOCATION_ORDER
              if state[loc] is not tp.EMPTY and loc not in skip]
    _, P, A = env.build_obstacles(blocks)
    return P, A


def with_blocks(state, skip=()):
    '''Scene + blocks: the obstacle set for transit moves and pre-poses'''
    P, A = block_obstacles(state, skip)
    return SCENE[0] + P, SCENE[1] + A


def top_down_candidates(loc, yaws, dz):
    '''One top-down fingertip pose per allowed yaw, dz above the block centre at loc'''
    pos = np.add(env.LOCATIONS[loc], [0, 0, dz])
    return [g.top_down(pos, yaw) for yaw in yaws]


def transit(arm, q_from, q_to, gripper, obstacles):
    path = pl.rrt_connect(arm, q_from, q_to, *obstacles)
    if path is None:
        raise RuntimeError("no collision-free transit path")
    return [(q, gripper, move_time(a, q)) for a, q in zip(path[:-1], path[1:])]


def approach_drift(arm, qPre, qGrasp, n=10):
    '''Largest sideways distance of the TCP from the straight pre-pose -> grasp line (joint interpolation)'''
    a, b = arm.TcpFK(qPre)[0:3, 3], arm.TcpFK(qGrasp)[0:3, 3]
    axis = (b - a)/np.linalg.norm(b - a)
    worst = 0.0
    for t in np.linspace(0, 1, n):
        p = arm.TcpFK(np.add(qPre, t*np.subtract(qGrasp, qPre)))[0:3, 3] - a
        worst = max(worst, np.linalg.norm(p - np.dot(p, axis)*axis))
    return worst


def straight_approach(arm, T, qPre, qGrasp):
    '''
    Waypoints from the pre-pose down to the grasp along a straight line: IK at APPROACH_STEPS evenly
    spaced points, each seeded from the one above, so consecutive joint moves are small.
    (One joint-space move over the whole 10 cm bows out up to ~3 cm when the arm is folded.)
    outputs: [q1, ..., qGrasp] or None if a waypoint fails or the path still isn't straight
    '''
    path, q = [], qPre
    for k in range(1, APPROACH_STEPS + 1):
        if k == APPROACH_STEPS:
            qk = qGrasp
        else:
            qk = arm.TcpInvKin(q, g.back_off(T, g.APPROACH_DIST*(1 - k/APPROACH_STEPS)),
                               *APPROACH_OBSTACLES, n_random=0)
            if qk is None:
                return None
        if arm.DetectCollisionEdge(q, qk, *APPROACH_OBSTACLES) or approach_drift(arm, q, qk) > MAX_APPROACH_DRIFT:
            return None
        path.append(qk)
        q = qk
    return path


def grasp_action(arm, q_from, candidates, obstacles, grip_in, grip_out):
    '''
    Transit to the pre-pose, straight approach, switch the gripper, straight retreat.
    Same shape as Lab 2's Task.grasp_action, but with the obstacles passed in.
    outputs: (segments, q at the end) or None if no candidate is reachable
    '''
    # Seed the IK from HOME first: that gives tidy elbow-up poses that look alike for every
    # location. Seeding from wherever the arm happens to be can drift into twisted
    # configurations (e.g. joint 1 at 80 deg) that make the next pose unreachable.
    # Each candidate and its 180 deg twin are tried as separate options: solve_grasp returns the
    # first one that solves, and that one's descent can be the crooked one.
    found = None
    options = [T for TGrasp in candidates for T in (TGrasp, g.twin(TGrasp))]
    for seed in (HOME, q_from):
        for T in options:
            sol = g.solve_grasp(arm, seed, [T], obstacles, APPROACH_OBSTACLES)
            if sol is None:
                continue
            down = straight_approach(arm, *sol)
            if down is not None:
                found = (sol[1], down)
                break
        if found:
            break
    if found is None:
        return None
    qPre, down = found
    qGrasp = down[-1]
    step = APPROACH_TIME/APPROACH_STEPS
    plan = transit(arm, q_from, qPre, grip_in, obstacles)
    plan += [(q, grip_in, step) for q in down]                     # straight down
    plan += [(qGrasp, grip_out, GRIP_TIME)]                       # close / open the gripper
    plan += [(q, grip_out, step) for q in down[-2::-1] + [qPre]]   # straight back up
    return plan, qPre


def move_segments(arm, q_from, state, move):
    '''
    One symbolic Move -> plan segments. state is the state BEFORE the move.
    outputs: (segments, q at the end)
    '''
    # Pick: every block on the table is an obstacle for the transit (the target one too --
    # the pre-pose is 10 cm above it, and the approach is checked without blocks)
    picks = top_down_candidates(move.src, move.pick_yaws, g.GRASP_DZ)
    res = grasp_action(arm, q_from, picks, with_blocks(state), OPEN, CLOSED)
    if res is None:
        raise RuntimeError(f"no reachable pick at {move.src} (yaws {move.pick_yaws})")
    plan, q = res

    # Place: the picked block is in the hand now, so leave it out of the obstacles
    places = top_down_candidates(move.dst, move.place_yaws, g.GRASP_DZ + g.PLACE_DZ)
    res = grasp_action(arm, q, places, with_blocks(state, skip=[move.src]), CLOSED, OPEN)
    if res is None:
        raise RuntimeError(f"no reachable place at {move.dst} (yaws {move.place_yaws})")
    seg, q = res
    return plan + seg, q


def pattern_segments(arm, home, state, moves):
    '''
    All the moves for one pattern, starting and ending at home (then holding there for SHOW_TIME).
    outputs: (segments, state after the pattern)
    '''
    plan, q = [(home, OPEN, GRIP_TIME)], home      # settle at home with the gripper open
    for m in moves:
        seg, q = move_segments(arm, q, state, m)
        plan += seg
        state = tp.apply_move(state, m.src, m.dst)
    plan += transit(arm, q, home, OPEN, with_blocks(state))
    plan.append((home, OPEN, SHOW_TIME))
    return plan, state


def plan_lab(arm, home=HOME):
    '''
    Symbolic plans for all patterns (TaskPlanner.plan_all), then motion for each feasible one.
    outputs: [(name, segments, state after), ...] -- infeasible patterns are left out
    '''
    results, _ = tp.plan_all(tp.start_state())
    state = tp.start_state()
    out = []
    for name, moves in results:
        if moves is None:
            continue
        t = time.time()
        segs, state = pattern_segments(arm, home, state, moves)
        print(f"  {name}: {len(segs)} segments, {sum(s[2] for s in segs):.0f} s of motion, "
              f"{time.time() - t:.1f} s to plan")
        out.append((name, segs, state))
    return out


if __name__ == "__main__":
    import random
    import Franka
    random.seed(0)
    np.random.seed(0)
    arm = Franka.FrankArm()
    plans = plan_lab(arm)

    # Independent check: no planned configuration may hit the fixed scene
    bad = sum(arm.DetectCollision(q, *APPROACH_OBSTACLES) for _, segs, _ in plans for q, _, _ in segs)
    print(f"configurations colliding with the shelves: {bad}")
