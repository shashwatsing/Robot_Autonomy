import numpy as np

import RobotUtil as rt
from Environment import BLOCKS, EndofTable

# Grasp constants (m)
BLOCK_HALF = 0.02       # manipulated block is a 4 cm cube
GRASP_DZ = 0.005        # hold the block 5 mm above its center so the hand box clears the surface below
PLACE_DZ = 0.005        # release the block this far above the surface
APPROACH_DIST = 0.10    # stand-off of the pre-grasp / pre-place pose along the approach axis

TABLE_BLOCK = [EndofTable-0.145, 0.0, BLOCK_HALF]   # block start on the table (spawned by SimpleScript)


def _block(name):
    for n, pos, half in BLOCKS:
        if n == name:
            return np.array(pos, dtype=float), np.array(half, dtype=float)
    raise KeyError(name)


def block_on_shelf(shelf, x):
    '''
    inputs: shelf surface name from BLOCKS (e.g. "LShelfBottom", "RShelfMiddle"), x position along the shelf
    outputs: center of a block resting on that shelf, flush with the front edge (the edge facing the robot)
    '''
    pos, half = _block(shelf)
    side = np.sign(pos[1])               # +1 left shelf, -1 right shelves
    y_edge = pos[1] - side*half[1]       # front edge of the surface
    return np.array([x, y_edge + side*BLOCK_HALF, pos[2] + half[2] + BLOCK_HALF])


def support_names(surface):
    '''Names of a surface and its support bars, e.g. RShelfMiddle -> RShelfMiddle, RShelfMiddleSupp1, ...'''
    return [n for n, _, _ in BLOCKS if n.startswith(surface)]


def top_down(pos, yaw=0.0):
    '''Fingertip pose pointing straight down at pos; yaw=0 opens the fingers along world y (same as home)'''
    return rt.rpyxyz2H([np.pi, 0, yaw], pos)


def side(pos, approach):
    '''Fingertip pose pointing horizontally along approach (xy direction), fingers opening horizontally'''
    z = np.array([approach[0], approach[1], 0.0])
    z = z/np.linalg.norm(z)
    x = np.array([0.0, 0.0, 1.0])
    y = np.cross(z, x)
    T = np.eye(4)
    T[0:3, 0], T[0:3, 1], T[0:3, 2], T[0:3, 3] = x, y, z, pos
    return T


def twin(T):
    '''Same grasp rotated 180 deg about the approach axis -- the parallel gripper is symmetric'''
    return np.matmul(T, rt.rpyxyz2H([0, 0, np.pi], [0, 0, 0]))


def back_off(T, dist, lift=0.0):
    '''Pose moved dist back along the approach axis (-TCP z) and lift up along world z'''
    Tb = np.array(T, dtype=float)
    Tb[0:3, 3] = Tb[0:3, 3] - dist*Tb[0:3, 2] + np.array([0, 0, lift])
    return Tb


def solve_grasp(arm, ang, candidates, obstacles, near_obstacles, dist=APPROACH_DIST):
    '''
    inputs: arm (FrankArm), seed joint angles (ang), list of candidate fingertip grasp poses,
            obstacles = (pointsObs, axesObs) for the pre-grasp pose,
            near_obstacles = (pointsObs, axesObs) for the grasp pose and approach (leaves out the support surface)
    outputs: (T, qPre, qGrasp) for the first candidate (or its twin) that works, or None
    '''
    for TGrasp in candidates:
        for T in (TGrasp, twin(TGrasp)):
            qPre = arm.TcpInvKin(ang, back_off(T, dist), *obstacles)
            if qPre is None:
                continue
            # Seed from the pre-grasp (no random restarts) so the approach stays a short move
            qGrasp = arm.TcpInvKin(qPre, T, *near_obstacles, n_random=0)
            if qGrasp is None:
                continue
            if arm.DetectCollisionEdge(qPre, qGrasp, *near_obstacles):
                continue
            return T, qPre, qGrasp
    return None
