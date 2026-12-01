import random
import numpy as np

import RobotUtil as rt


def steer(qFrom, qTo, step_size):
    '''Move from qFrom toward qTo by at most step_size (straight line in joint space). Returns (qNew, reached)'''
    qFrom = np.array(qFrom, dtype=float)
    qTo = np.array(qTo, dtype=float)
    d = qTo - qFrom
    dist = np.linalg.norm(d)
    if dist <= step_size:
        return qTo.tolist(), True
    return (qFrom + d/dist*step_size).tolist(), False


def edge_in_collision(arm, q1, q2, pointsObs, axesObs, max_seg=0.2):
    '''Collision check along an edge of any length, split into pieces DetectCollisionEdge can handle'''
    q1 = np.array(q1, dtype=float)
    q2 = np.array(q2, dtype=float)
    n = max(1, int(np.ceil(np.linalg.norm(q2 - q1)/max_seg)))
    for k in range(n):
        a = q1 + (q2 - q1)*k/n
        b = q1 + (q2 - q1)*(k+1)/n
        if arm.DetectCollisionEdge(a, b, pointsObs, axesObs):
            return True
    return False


def shorten_path(arm, path, pointsObs, axesObs, n_iter=150):
    '''Random shortcutting: join two random waypoints directly when the straight edge is free'''
    path = list(path)
    for _ in range(n_iter):
        if len(path) < 3:
            break
        a, b = sorted(random.sample(range(len(path)), 2))
        if b - a < 2:
            continue
        if not edge_in_collision(arm, path[a], path[b], pointsObs, axesObs):
            del path[a+1:b]
    return path


def connect(arm, vertices, edges, qTarget, pointsObs, axesObs, step_size=0.2):
    '''
    Grow a tree from its nearest vertex toward qTarget until it gets there or hits an obstacle
    outputs: index of the last vertex reached, and whether it is qTarget
    '''
    idx = rt.FindNearest(vertices, qTarget)
    while True:
        qNew, reached = steer(vertices[idx], qTarget, step_size)
        if arm.DetectCollisionEdge(vertices[idx], qNew, pointsObs, axesObs):
            return idx, False
        vertices.append(qNew)
        edges.append(idx)
        idx = len(vertices) - 1
        if reached:
            return idx, True


def branch(vertices, edges, idx):
    '''Configurations from the root of a tree to vertex idx'''
    path = [vertices[idx]]
    while idx != 0:
        idx = edges[idx]
        path.insert(0, vertices[idx])
    return path


def rrt_connect(arm, qStart, qGoal, pointsObs, axesObs, step_size=0.2, max_vertices=6000, n_shorten=150):
    '''
    Bidirectional RRT: one tree grows from the start and one from the goal, and after each extension
    the other tree tries to reach the new vertex.

    inputs: arm (FrankArm), start and goal joint angles, obstacles (pointsObs, axesObs)
    outputs: list of joint configurations from qStart to qGoal (shortened), or None if no path was found
    '''
    qStart = [float(v) for v in qStart]
    qGoal = [float(v) for v in qGoal]

    if arm.DetectCollision(qStart, pointsObs, axesObs) or arm.DetectCollision(qGoal, pointsObs, axesObs):
        print("RRT: start or goal is in collision")
        return None

    # Easy case: the straight joint-space line is already free
    if not edge_in_collision(arm, qStart, qGoal, pointsObs, axesObs):
        return [qStart, qGoal]

    # Each tree is (vertices, parent of each vertex), rooted at index 0
    treeA = ([qStart], [0])
    treeB = ([qGoal], [0])

    while len(treeA[0]) + len(treeB[0]) < max_vertices:
        qRand = arm.SampleRobotConfig()
        idxA, _ = connect(arm, *treeA, qRand, pointsObs, axesObs, step_size)
        idxB, reached = connect(arm, *treeB, treeA[0][idxA], pointsObs, axesObs, step_size)

        if reached:
            # Both branches end at the same configuration; join them root A -> root B
            path = branch(*treeA, idxA) + branch(*treeB, idxB)[::-1][1:]
            if path[0] != qStart:
                path = path[::-1]
            return shorten_path(arm, path, pointsObs, axesObs, n_shorten)

        # Alternate which tree explores
        treeA, treeB = treeB, treeA

    print("RRT: no path found with", len(treeA[0]) + len(treeB[0]), "vertices")
    return None
