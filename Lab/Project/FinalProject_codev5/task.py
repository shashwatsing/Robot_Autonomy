import numpy as np

# ---------- Grasp poses ----------
# TCP frame convention: z = approach direction, y = finger closing direction.

GRIPPER_OPEN = 0.04
GRIPPER_CLOSED = 0.0125      # commanded width per finger (block half-size is 0.02)

APPROACH_DIST = 0.12         # pre-grasp / retreat distance along the approach axis (m)
SIDE_LIFT = 0.04             # lift after the side grasp before backing out of the left shelf (m)
SHELF_ENTRY_RAISE = 0.03     # carry the block this much above its release height while sliding into
                             # the right shelf, then lower straight down to release (m)


def pose(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def _frame(approach, close):
    z = np.array(approach, float); y = np.array(close, float)
    return np.column_stack([np.cross(y, z), y, z])


def top_down_grasps(p):
    """Gripper pointing down; fingers along +-x or +-y (the block is a cube, so any face works).
    Four options give IK room to keep the wrist (joint 7) away from its limits."""
    return [pose(_frame([0, 0, -1], c), p) for c in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0])]


def side_grasps(p, approach_y, yaws_deg=(0,)):
    """Gripper horizontal, approaching along +y (left shelf) or -y (right shelf), fingers horizontal.
    yaws_deg tilts the approach direction about z (used for placing, where the block's rotation
    on the shelf doesn't matter). For grasping keep yaw = 0 so the fingers meet flat faces."""
    out = []
    for yaw in yaws_deg:
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        a = np.array([-approach_y * s, approach_y * c, 0.0])     # approach rotated about z
        f = np.cross([0, 0, 1], a)                               # horizontal finger direction
        out += [pose(_frame(a, f), p), pose(_frame(a, -f), p)]
    return out


def offset(T, d_world):
    T2 = T.copy()
    T2[:3, 3] = T[:3, 3] + np.array(d_world)
    return T2


def back_off(T, dist):
    """Pose moved back along its own approach axis (TCP z)."""
    return offset(T, -T[:3, 2] * dist)


# ---------- Task sequencing ----------

class TaskPlanner:
    """Builds the full action list for one run:
    ("move", [q...])      big collision-free move (RRT), normal speed
    ("approach", [q...])  short straight move into/out of a grasp, executed slowly
    ("gripper", width)"""

    def __init__(self, planner, q_home):
        self.mp = planner
        self.q_home = np.array(q_home, float)

    def _choose(self, candidates, q_seed):
        """Pick the grasp candidate whose pre-grasp IK solution is closest to q_seed."""
        best = None
        for T in candidates:
            try:
                q_pre = self.mp.ik_multi(back_off(T, APPROACH_DIST), [q_seed, self.q_home])
            except RuntimeError:
                continue
            d = self.mp.ik_score(q_pre, q_seed)      # close to current pose, far from limits
            if best is None or d < best[2]:
                best = (T, q_pre, d)
        if best is None:
            raise RuntimeError("No reachable grasp candidate")
        return best[0], best[1]

    def plan_run(self, block_start, left_target, right_target):
        steps, q = [], self.q_home.copy()

        def go_to(q_goal):                      # free-space transfer with RRT
            nonlocal q
            path = self.mp.rrt(q, q_goal)
            steps.append(("move", path[1:]))
            q = path[-1]

        def straight(T_goal, n=8):              # short straight tool move
            nonlocal q
            wps = self.mp.line(q, T_goal, n)
            steps.append(("approach", wps))
            q = wps[-1]

        def gripper(w):
            steps.append(("gripper", w))

        # 1) Top-down pick from the table
        gripper(GRIPPER_OPEN)
        T_pick, q_pre = self._choose(top_down_grasps(block_start + [0, 0, 0.003]), q)
        go_to(q_pre)
        straight(T_pick)
        gripper(GRIPPER_CLOSED)
        straight(back_off(T_pick, APPROACH_DIST))

        # 2) Place on the left shelf from above (near the edge)
        T_place, q_pre = self._choose(top_down_grasps(left_target + [0, 0, 0.005]), q)
        go_to(q_pre)
        straight(T_place)
        gripper(GRIPPER_OPEN)
        straight(back_off(T_place, APPROACH_DIST))

        # 3) Re-grasp with a side grasp (approach toward +y)
        T_side, q_pre = self._choose(side_grasps(left_target, +1), q)
        go_to(q_pre)
        straight(T_side)
        gripper(GRIPPER_CLOSED)
        T_lift = offset(T_side, [0, 0, 0.02])
        straight(T_lift, n=4)
        straight(back_off(T_lift, APPROACH_DIST))

        # 4) Place on a right shelf (approach toward -y), then release
        T_rplace, q_pre = self._choose(side_grasps(right_target + [0, 0, 0.01], -1), q)
        go_to(q_pre)
        straight(T_rplace)
        straight(offset(T_rplace, [0, 0, -0.008]), n=4)
        gripper(GRIPPER_OPEN)
        straight(back_off(offset(T_rplace, [0, 0, -0.008]), APPROACH_DIST))

        # 5) Return home
        go_to(self.q_home)
        return steps

    BACKOFF_DISTS = (APPROACH_DIST, 0.10, 0.08, 0.06, 0.04)

    def _backed_off(self, T, q_seed):
        """Back off from pose T along its approach axis, as far as possible up to 12 cm (optionally
        3 cm higher), keeping the same arm branch (IK seeded from q_seed), joint-limit margin, no collision.
        Near the robot base a full 12 cm retreat can fold the elbow into its limit."""
        for d in self.BACKOFF_DISTS:
            for dz in (0.0, 0.03):        # if needed, also 3 cm higher (clears a shelf plate's edge)
                T_b = offset(back_off(T, d), [0, 0, dz])
                q_b, ok = self.mp.ik(T_b, q_seed)
                if ok and not self.mp.in_collision(q_b):
                    return T_b, q_b
        raise RuntimeError("No collision-free back-off pose (tried %s m)" % (self.BACKOFF_DISTS,))

    def _pre_from_taught(self, q_taught):
        """Pre-grasp pose/config for a taught grasp: same arm branch, backed off along the approach."""
        T = self.mp.fk_tcp(q_taught)
        _, q_pre = self._backed_off(T, q_taught)
        return T, q_pre

    # ---- choosing smooth arm configurations for the side grasp and the right-shelf release ----
    FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])   # gripper turned 180 deg about its approach axis (same grasp)

    def _config_candidates(self, T, seeds, n_random=40):
        """Distinct, valid arm configurations for gripper pose T and its 180-deg flipped twin:
        IK converges within the joint-limit margin and a collision-free straight back-off exists."""
        out = []
        for pose_ in (T, T @ self.FLIP):
            tries = [np.array(s, float) for s in seeds] + \
                    [np.array(self.mp.arm.SampleRobotConfig()) for _ in range(n_random)]
            for s in tries:
                q, ok = self.mp.ik(pose_, s)
                if not ok:      # (the grasp pose itself always touches the shelf in the conservative
                    continue    #  box model, so only the back-off pose below is collision-checked)
                if any(np.max(np.abs(q - o)) < 0.15 for o in out):
                    continue                                  # same configuration as one we have
                try:
                    self._backed_off(pose_, q)
                except RuntimeError:
                    continue
                out.append(q)
        return out

    def _config_cost(self, q):
        """Lower is better: far from joint limits, away from singular (low-manipulability) poses."""
        J = np.array(self.mp.arm.ForwardKin(list(q))[1])
        manip = np.sqrt(abs(np.linalg.det(J @ J.T)))
        margin = self.mp.limit_margin(q)
        return (-2.0 * min(margin, 0.4) + (1.0 if manip < 0.03 else 0.0)
                + (2.0 if margin < 0.25 else 0.0))            # strongly avoid near-limit configurations

    def _choose_side_and_right(self, q_now, T_side, T_right, side_seeds, right_seeds):
        """Pick the (side grasp, right release) configuration pair with the least total joint travel
        q_now -> side -> right -> home, plus the limit/singularity costs. Avoids big wrist flips."""
        sides = self._config_candidates(T_side, [q_now] + side_seeds)
        rights = self._config_candidates(T_right, right_seeds + [q_now, self.q_home])
        if not sides or not rights:
            raise RuntimeError("No valid side-grasp / right-release configuration")
        best = None
        for qs in sides:
            for qr in rights:
                cost = (np.linalg.norm(qs - q_now) + np.linalg.norm(qr - qs) + np.linalg.norm(self.q_home - qr)
                        + self._config_cost(qs) + self._config_cost(qr))
                if best is None or cost < best[0]:
                    best = (cost, qs, qr)
        return best[1], best[2]

    COMFORT_MARGIN = 0.35     # rad from joint limits wanted at the side grasp
    LEFT_SHIFT_MAX = 0.08     # m, how far the left-shelf spot may slide out along the shelf

    def _comfortable_left_spot(self, run):
        """Left-shelf release config and block x,y. Uses the taught pose unless the side grasp there
        would have < COMFORT_MARGIN joint-limit margin; then slides the spot out in +x (2 cm steps)."""
        T_left = self.mp.fk_tcp(run["left_place"])
        T_side = self.mp.fk_tcp(run["side_grasp"])
        for dx in np.arange(0.0, self.LEFT_SHIFT_MAX + 1e-9, 0.02):
            T_side[:2, 3] = T_left[:2, 3] + [dx, 0]
            cands = self._config_candidates(T_side, [run["side_grasp"]], n_random=20)
            if cands and max(self.mp.limit_margin(q) for q in cands) >= self.COMFORT_MARGIN:
                break
        if dx == 0:
            return np.array(run["left_place"]), T_left[:2, 3].copy()
        T_new = offset(T_left, [dx, 0, 0])
        q_new, ok = self.mp.ik(T_new, run["left_place"])
        if not ok:
            return np.array(run["left_place"]), T_left[:2, 3].copy()
        print("    note: left-shelf spot moved %.0f cm further along the shelf (joint 4 was near its limit)" % (100 * dx))
        return q_new, T_new[:2, 3].copy()

    def plan_run_taught(self, run):
        """Same 5 steps as plan_run, but the grasp/release poses are the joint angles taught on
        the real robot (waypoints.json). Approach/retreat and RRT transfers are planned around them."""
        steps, q = [], self.q_home.copy()

        def go_to(q_goal):
            nonlocal q
            path = self.mp.rrt(q, q_goal)
            steps.append(("move", path[1:]))
            q = path[-1]

        def straight(T_goal, q_end=None):
            nonlocal q
            wps = self.mp.line(q, T_goal)
            if q_end is not None:
                if np.max(np.abs(wps[-1] - np.array(q_end))) > 0.05:
                    raise RuntimeError("Approach ends on a different arm branch than the taught pose")
                wps[-1] = np.array(q_end, float)          # finish exactly on the taught angles
            steps.append(("approach", wps))
            q = wps[-1]

        def retreat(T):                                  # straight back out, as far as safe
            T_b, _ = self._backed_off(T, q)
            straight(T_b)

        def grasp_at(q_taught):                          # RRT to pre-pose, then straight in
            try:                                         # keep the exact taught joint angles
                T, q_pre = self._pre_from_taught(q_taught)
                go_to(q_pre)
                straight(T, q_end=q_taught)
            except RuntimeError:
                # The taught arm configuration can't back out safely (e.g. the wrist would hit the
                # robot's own shoulder). Keep the taught gripper POSE, let IK pick another arm config.
                T = self.mp.fk_tcp(q_taught)
                cands = [back_off(T, d) for d in self.BACKOFF_DISTS]
                cands += [offset(c, [0, 0, 0.03]) for c in cands]
                for T_pre in cands:
                    try:
                        q_pre = self.mp.ik_multi(T_pre, [q, self.q_home])
                        break
                    except RuntimeError:
                        continue
                else:
                    raise RuntimeError("Taught pose has no safe approach")
                print("    note: taught pose reached with a different arm configuration")
                go_to(q_pre)
                straight(T)
            return T

        # 1) Top-down pick from the table
        steps.append(("gripper", GRIPPER_OPEN))
        T = grasp_at(run["pick"])
        steps.append(("gripper", GRIPPER_CLOSED))
        retreat(T)

        # 2) Place on the left shelf. If the taught spot is so close to the robot that the later side
        # grasp would fold the elbow (joint 4) near its limit, slide the spot out along the shelf (+x).
        q_left, left_xy = self._comfortable_left_spot(run)
        T = grasp_at(q_left)
        steps.append(("gripper", GRIPPER_OPEN))
        retreat(T)

        # 3) Side re-grasp, lift 2 cm, back out.
        # The block sits where it was released (x, y of the left-place pose); the taught side grasp is
        # ~1 cm short of that in y, so center the fingers on the block: keep the taught orientation and
        # height, move x/y onto the release point, and re-solve IK from the taught angles (same arm branch).
        T_side = self.mp.fk_tcp(run["side_grasp"])
        T_side[:2, 3] = left_xy
        # Choose the side-grasp and right-release arm configurations together, so the wrist doesn't
        # have to spin ~180 deg in between (the gripper may also be turned 180 deg: the block is a cube).
        q_side, q_right = self._choose_side_and_right(
            q, T_side, self.mp.fk_tcp(run["right_place"]), [run["side_grasp"]], [run["right_place"]])
        T = grasp_at(q_side)
        steps.append(("gripper", GRIPPER_CLOSED))
        T_lift = offset(T, [0, 0, SIDE_LIFT])           # lift clear of the shelf before backing out
        straight(T_lift)
        retreat(T_lift)

        # 4) Place on the right shelf: slide in SHELF_ENTRY_RAISE above the release height (so the block
        # clears the shelf edge), lower straight down to the taught release point, open, back out.
        T_rel = self.mp.fk_tcp(q_right)
        q_high, ok = self.mp.ik(offset(T_rel, [0, 0, SHELF_ENTRY_RAISE]), q_right)
        if not ok:
            raise RuntimeError("Can't reach the raised shelf-entry pose")
        grasp_at(q_high)                                 # RRT to in front of the shelf, slide in high
        straight(T_rel, q_end=q_right)                   # lower onto the shelf
        steps.append(("gripper", GRIPPER_OPEN))
        retreat(T_rel)

        # 5) Return home
        go_to(self.q_home)
        return steps
