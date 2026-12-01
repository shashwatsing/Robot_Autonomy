import numpy as np
import Franka
import RobotUtil as rt

# Gripper tool frame (TCP) relative to the flange (Franka FK end frame):
# hand is rotated -45 deg about z, fingertip pads are 0.1034 m past the flange.
_c, _s = np.cos(-np.pi/4), np.sin(-np.pi/4)
T_FLANGE_TCP = np.array([[_c, -_s, 0, 0],
                         [_s,  _c, 0, 0],
                         [0,   0,  1, 0.1034],
                         [0,   0,  0, 1]])
T_TCP_FLANGE = np.linalg.inv(T_FLANGE_TCP)

# Keep every joint at least this far (rad) from its limit: the real Franka rejects
# positions at the limit even though the simulator accepts them.
LIMIT_MARGIN = 0.1


def rot_err(R_goal, R_cur):
    """Rotation-vector error (world frame) that takes R_cur to R_goal."""
    R = R_goal @ R_cur.T
    cos = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    ang = np.arccos(cos)
    if ang < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(v) < 1e-9:      # ang ~ pi
        w, V = np.linalg.eigh((R + np.eye(3)) / 2)
        return V[:, -1] * ang
    return v / np.linalg.norm(v) * ang


class MotionPlanner:
    def __init__(self, pointsObs, axesObs, seed=13):
        self.arm = Franka.FrankArm()
        self.pointsObs = pointsObs
        self.axesObs = axesObs
        self.qmin = np.array(self.arm.qmin)
        self.qmax = np.array(self.arm.qmax)
        self.qlo = self.qmin + LIMIT_MARGIN          # limits used by IK and RRT
        self.qhi = self.qmax - LIMIT_MARGIN
        self.rng = np.random.default_rng(seed)
        # Self-collision: forearm/wrist/hand boxes (7-11) vs the robot's base/shoulder boxes (0-4)
        self.base_blocks = range(0, 5)
        self.distal_blocks = range(7, 12)

    # ---------- Kinematics ----------
    def fk_tcp(self, q):
        """Gripper tool-frame pose (4x4) for joint angles q."""
        T, _ = self.arm.ForwardKin(list(q))
        return np.array(T[-1]) @ T_FLANGE_TCP

    def ik(self, T_tcp_goal, q_seed, iters=400, pos_tol=1e-3, rot_tol=1e-2):
        """Damped least-squares IK (as in HW1) toward a TCP pose, clamped to the safe joint range."""
        T_goal = T_tcp_goal @ T_TCP_FLANGE
        q = np.clip(np.array(q_seed, float), self.qlo, self.qhi)
        W_inv = np.linalg.inv(np.diag([1, 1, 100, 100, 1, 1, 100]))  # HW1 joint weights
        C_inv = np.linalg.inv(np.diag([1e6]*3 + [1e3]*3))              # HW1 task weights
        for _ in range(iters):
            T, J = self.arm.ForwardKin(list(q))
            T = np.array(T[-1])
            e_p = T_goal[:3, 3] - T[:3, 3]
            e_r = rot_err(T_goal[:3, :3], T[:3, :3])
            if np.linalg.norm(e_p) < pos_tol and np.linalg.norm(e_r) < rot_tol:
                return q, True
            # limit step size
            if np.linalg.norm(e_p) > 0.02: e_p = e_p / np.linalg.norm(e_p) * 0.02
            if np.linalg.norm(e_r) > 0.1:  e_r = e_r / np.linalg.norm(e_r) * 0.1
            err = np.concatenate([e_p, e_r])
            J = np.array(J)
            dq = W_inv @ J.T @ np.linalg.solve(J @ W_inv @ J.T + C_inv, err)
            q = np.clip(q + dq, self.qlo, self.qhi)
        return q, False

    def limit_margin(self, q):
        """Smallest distance (rad) from any joint to its real limit."""
        q = np.array(q)
        return float(np.min(np.minimum(q - self.qmin, self.qmax - q)))

    def ik_multi(self, T_tcp_goal, seeds, n_random=200, check_collision=True):
        """Try IK from the given seeds, then random seeds; collect collision-free solutions and
        return the one with the best score (close to the first seed AND far from joint limits)."""
        found = []
        for k in range(len(seeds) + n_random):
            s = np.array(seeds[k]) if k < len(seeds) else np.array(self.arm.SampleRobotConfig())
            q, ok = self.ik(T_tcp_goal, s)
            if not ok or (check_collision and self.in_collision(q)):
                continue
            found.append((self.ik_score(q, seeds[0]), q))
            if len(found) >= 3 or (found and k >= len(seeds) + 20):   # enough candidates
                break
        if not found:
            raise RuntimeError("IK failed for pose:\n%s" % np.round(T_tcp_goal, 3))
        return min(found, key=lambda x: x[0])[1]

    def ik_score(self, q, q_ref):
        """Lower is better: joint distance from q_ref, minus a bonus for limit margin (capped at 0.5 rad)."""
        return np.linalg.norm(np.array(q) - np.array(q_ref)) - 3.0 * min(self.limit_margin(q), 0.5)

    # ---------- Collision checking ----------
    def in_collision(self, q):
        """Arm vs shelves/table, plus forearm/wrist/hand vs the robot's own base."""
        if self.arm.DetectCollision(list(q), self.pointsObs, self.axesObs):
            return True
        P, A = self.arm.Cpoints, self.arm.Caxes   # updated by DetectCollision above
        for i in self.distal_blocks:
            for j in self.base_blocks:
                if rt.CheckBoxBoxCollision(P[i], A[i], P[j], A[j]):
                    return True
        return False

    def edge_in_collision(self, q1, q2, step=0.05):
        """Check a joint-space segment in small steps (DetectCollisionEdge only checks 5 points)."""
        q1, q2 = np.array(q1), np.array(q2)
        n = max(1, int(np.ceil(np.linalg.norm(q2 - q1) / step)))
        for k in range(1, n + 1):
            if self.in_collision(q1 + (q2 - q1) * k / n):
                return True
        return False

    # ---------- RRT-Connect (from HW2 RRT) + path shortening ----------
    def rrt(self, q_start, q_goal, step=0.15, max_nodes=4000, goal_bias=0.1, shorten_iters=150):
        q_start, q_goal = np.array(q_start), np.array(q_goal)
        if not self.edge_in_collision(q_start, q_goal):
            return [q_start, q_goal]                    # straight joint move is already free

        trees = [([q_start], [0]), ([q_goal], [0])]     # (vertices, parent index)

        def extend(tree, q_target):
            V, P = tree
            i = int(np.argmin([np.linalg.norm(v - q_target) for v in V]))
            d = q_target - V[i]
            dist = np.linalg.norm(d)
            q_new = q_target if dist <= step else V[i] + d / dist * step
            if self.in_collision(q_new) or self.edge_in_collision(V[i], q_new):
                return None
            V.append(q_new); P.append(i)
            return q_new

        for it in range(max_nodes):
            a, b = trees[it % 2], trees[(it + 1) % 2]   # alternate which tree grows
            q_rand = q_goal if (it % 2 == 0 and self.rng.random() < goal_bias) else \
                     self.rng.uniform(self.qlo, self.qhi)
            q_new = extend(a, q_rand)
            if q_new is None:
                continue
            # greedily connect the other tree toward q_new
            while True:
                q_b = extend(b, q_new)
                if q_b is None:
                    break
                if np.linalg.norm(q_b - q_new) < 1e-6:
                    path = self._join(a, b, it % 2 == 0)
                    return self.shorten(path, shorten_iters)
        raise RuntimeError("RRT failed to find a path")

    def _join(self, a, b, a_is_start):
        def back(tree):
            V, P = tree
            i, out = len(V) - 1, []
            while True:
                out.append(V[i])
                if i == 0: break
                i = P[i]
            return out
        pa, pb = back(a), back(b)
        start_side, goal_side = (pa, pb) if a_is_start else (pb, pa)
        return start_side[::-1] + goal_side[1:]

    def shorten(self, path, iters=150):
        path = [np.array(p) for p in path]
        for _ in range(iters):
            if len(path) <= 2:
                break
            i, j = sorted(self.rng.choice(len(path), 2, replace=False))
            if j - i <= 1:
                continue
            if not self.edge_in_collision(path[i], path[j]):
                path = path[:i + 1] + path[j:]
        return path

    # ---------- Straight-line tool moves (approach / lift / retreat) ----------
    def line(self, q_start, T_tcp_goal, n=10, tol=0.005):
        """Joint waypoints that move the TCP in a straight line to T_tcp_goal (orientation held).
        IK is solved at n points for continuity, then only the waypoints needed to stay within
        `tol` (m) of the straight line are kept -- usually just the last one (one smooth move).
        Not collision-checked: used only for short moves into/out of a grasp."""
        T0 = self.fk_tcp(q_start)
        q, qs = np.array(q_start), []
        for k in range(1, n + 1):
            T = T_tcp_goal.copy()
            T[:3, 3] = T0[:3, 3] + (T_tcp_goal[:3, 3] - T0[:3, 3]) * k / n
            q, ok = self.ik(T, q)
            if not ok:
                raise RuntimeError("IK failed along straight-line move")
            qs.append(q)
        return self._compress(np.array(q_start), qs, T0[:3, 3], T_tcp_goal[:3, 3], tol)

    def _compress(self, q_start, qs, p0, p1, tol):
        """Greedily keep the fewest waypoints whose joint interpolation stays near the line p0-p1."""
        d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)

        def dev(qa, qb):        # max distance of the TCP from the line while moving qa -> qb
            worst = 0.0
            for s in np.linspace(0, 1, 11):
                p = self.fk_tcp(qa + (qb - qa) * s)[:3, 3] - p0
                worst = max(worst, np.linalg.norm(p - np.dot(p, d) * d))
            return worst

        out, a = [], q_start
        i = 0
        while i < len(qs):
            j = len(qs) - 1
            while j > i and dev(a, qs[j]) > tol:   # furthest waypoint reachable within tol
                j -= 1
            out.append(qs[j]); a = qs[j]; i = j + 1
        return out
