"""Sense a simulated human Nine Holes turn using the Franka's joint torques."""
import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
import time

import mujoco as mj
import numpy as np

from .game import Game, format_move, parse_move
from .motion import DEFAULT_LIBRARY, env, initial_data, scene, sim, task
from .perception import InconsistentMove, sense_move


CONTACT_TORQUE_NM = .008  # simulator threshold on the seven arm joints


@dataclass(frozen=True)
class Reading:
    point: int
    occupied: bool
    peak_torque_nm: float
    aperture_m: float
    center_error_m: float


class UncertainReading(RuntimeError):
    pass


class ViewerClosed(Exception):
    pass


class TouchProbe:
    def __init__(self, model, data, library, view=None, record_trace=False):
        self.model, self.data = model, data
        self.home = library["home"]
        self.motions = library["motions"]
        self.positions = library["positions"]
        self.trace = [] if record_trace else None
        self.view = view
        self.tip = model.site("probe_tip").id
        self.readings = []

    def travel(self, segments):
        if not sim.execute(self.model, self.data, segments, self.data.qpos[:7].copy(), self.view):
            raise ViewerClosed

    def stroke(self, start, end, rotation, guard=False):
        """Ramp the height reference, hold x/y and attitude, then let the arm settle."""
        m, d = self.model, self.data
        dt = m.opt.timestep
        speed = .015 if guard else .035
        duration = abs(end[2] - start[2]) / speed
        jac = np.zeros((3, m.nv))
        angular = np.zeros_like(jac)
        limits = m.actuator_ctrlrange[:7]
        peak_torque = 0.0
        for step in range(int((duration + 3.0) / dt)):
            tick = time.monotonic()
            fraction = min(1.0, step * dt / max(duration, dt))
            target = start + fraction * (end - start)
            mj.mj_jacSite(m, d, jac, angular, self.tip)
            J, W = jac[:, :7], angular[:, :7]
            vel = d.qvel[:7]
            # Softer vertical spring and bounded vertical force for contact.
            force = [700, 700, 140] * (target - d.site_xpos[self.tip]) - [50, 50, 25] * (J @ vel)
            force[2] = np.clip(force[2], -3, 8)
            actual = d.site_xmat[self.tip].reshape(3, 3)
            angular_error = .5 * np.cross(actual.T, rotation.T).sum(axis=0)
            torque = J.T @ force + W.T @ (40 * angular_error - 4 * (W @ vel))
            d.ctrl[:7] = np.clip(d.qfrc_bias[:7] + torque - 1.2 * vel, limits[:, 0], limits[:, 1])
            d.ctrl[7] = 0.0
            mj.mj_step(m, d)
            if self.view is not None:
                if not self.view.is_running():
                    raise ViewerClosed
                self.view.sync()
                time.sleep(max(0, dt - (time.monotonic() - tick)))
            # MuJoCo's constraint torques on the seven arm joints approximate
            # the external joint-torque signal. No collision/body IDs are used.
            if guard:
                if self.trace is not None:
                    self.trace.append((d.qfrc_constraint[:7].copy(), d.qfrc_actuator[:7].copy()))
                peak_torque = max(peak_torque, float(np.linalg.norm(d.qfrc_constraint[:7])))
                if peak_torque > CONTACT_TORQUE_NM:
                    break
            if fraction == 1 and np.linalg.norm(end - d.site_xpos[self.tip]) < .0015:
                break
        return peak_torque

    def __call__(self, point):
        self.travel(self.motions[f"hover_{point}"])
        # Finish the stored half-open hover with a gentle close, then hold
        # zero aperture through descent and retraction.
        q = self.data.qpos[:7].copy()
        widths = np.linspace(task.CLOSED, 0, 6)[1:]
        self.travel([(q, width, .4) for width in widths] + [(q, 0, .4)])
        aperture = sum(self.data.joint(name).qpos[0] for name in ("finger_joint1", "finger_joint2"))
        if abs(aperture) > .0001:
            self.travel(self.motions[f"return_{point}"])
            raise UncertainReading(f"Gripper failed to close at {point}: {aperture*1000:.2f} mm.")
        hover = self.data.site_xpos[self.tip].copy()
        rotation = self.data.site_xmat[self.tip].reshape(3, 3).copy()
        target = hover.copy()
        target[:2] = self.positions[str(point)][:2]
        target[2] = env.TABLE_TOP + .020
        peak_torque = self.stroke(hover, target, rotation, guard=True)
        tip = self.data.site_xpos[self.tip].copy()
        self.stroke(tip, hover, rotation)
        self.travel(self.motions[f"return_{point}"])
        if np.linalg.norm((tip-target)[:2]) > .004:
            raise UncertainReading(f"Probe drifted sideways at point {point}.")
        occupied = peak_torque > CONTACT_TORQUE_NM
        if not occupied and np.linalg.norm(tip - target) > .002:
            raise UncertainReading(f"Probe did not finish the descent at point {point}.")
        self.readings.append(Reading(point, occupied, peak_torque, aperture, float(np.linalg.norm((tip-target)[:2]))))
        return occupied


def human_fixture(phase, command, library, offset):
    # The simulated human can access the pieces. The probe receives no move or piece poses.
    before = Game()
    sequence = (1, 2, 7, 4, 9, 5) if phase == "movement" else (1, 2)
    for p in sequence:
        before = before.play((p,))
    move = parse_move(command or ("1 8" if phase == "movement" else "5"), before)
    positions = {k: np.array(v) for k, v in library["positions"].items()}
    pieces = {str(i): "Red" if piece == "robot" else "Blue"
              for i, piece in enumerate(before.board, 1) if piece != "."}
    source = str(move[0]) if phase == "movement" else "human_supply"
    if phase == "placement":
        positions[source] = np.array([.45, -.18, env.BLOCK_CENTER_Z])
        pieces[source] = "Blue"
    model = scene(positions, pieces)
    data = initial_data(model)
    joint = model.body_jntadr[model.body("piece_" + source).id]
    address = model.jnt_qposadr[joint]
    destination = positions[str(move[-1])] + [offset[0], offset[1], 0]
    data.qpos[address:address+3] = destination
    mj.mj_forward(model, data)
    expected = {k: (destination if k == source else positions[k]) for k in pieces}
    return before, move, model, data, expected


def check_center(condition, probe, read_point):
    first = read_point(5)
    if first != (condition != "empty"):
        raise SystemExit("Unexpected occupancy in the first test.")
    step = len(probe.trace) - 1
    external, _ = probe.trace[step]
    if condition == "both":
        # Reset the full dynamic state for a matched repeat. Park
        # the test block on the table clear of the descent path.
        mj.mj_resetData(probe.model, probe.data)
        probe.data.qpos[:7] = probe.home
        for name in ("finger_joint1", "finger_joint2"):
            probe.data.joint(name).qpos[:] = task.OPEN
        joint = probe.model.body_jntadr[probe.model.body("piece_5").id]
        probe.data.qpos[probe.model.jnt_qposadr[joint]:probe.model.jnt_qposadr[joint]+3] = [
            .45, -.18, env.BLOCK_CENTER_Z]
        mj.mj_forward(probe.model, probe.data)
        block_trace = np.asarray(probe.trace)
        probe.trace.clear()
        if read_point(5) or len(probe.trace) <= step:
            raise SystemExit("Empty trial failed to complete the matched descent.")
        from .poke_plot import plot_poke
        path = plot_poke(block_trace, np.asarray(probe.trace), probe.model.opt.timestep, CONTACT_TORQUE_NM)
        print(f"Saved torque plot: {path}")
    else:
        print("J1 to J7 external torques at descent stop (N·m):",
              " ".join(f"{v:+.6f}" for v in external))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["placement", "movement"], default="movement")
    parser.add_argument("--move", help='simulated human input, e.g. "9 6"')
    parser.add_argument("--offset-mm", type=float, nargs=2, default=(0, 0), metavar=("X", "Y"))
    parser.add_argument("--verify", action="store_true", help="check occupancy at all nine points")
    parser.add_argument("--check", choices=["block", "empty", "both"], help="probe point 5 with a block, without it, or compare both trials")
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    library = json.loads(DEFAULT_LIBRARY.read_text())
    if args.check:
        positions = {k: np.array(v) for k, v in library["positions"].items()}
        model = scene(positions, {"5": "Blue"} if args.check in ("block", "both") else {})
        data = initial_data(model)
    else:
        try:
            before, actual, model, data, expected = human_fixture(
                args.phase, args.move, library, np.array(args.offset_mm)/1000)
        except ValueError as exc:
            parser.error(str(exc))
        print("Board before the human turn:", before.diagram(), sep="\n", flush=True)
    window = nullcontext()
    if args.view:
        from mujoco import viewer
        window = viewer.launch_passive(model, data)
    with window as view:
        if view is not None:
            view.cam.lookat[:] = [library["positions"]["5"][0], 0, .10]
            view.cam.distance, view.cam.azimuth, view.cam.elevation = 1.2, 180, -58
        probe = TouchProbe(model, data, library, view, record_trace=bool(args.check))

        def read(point):
            occupied = probe(point)
            label = "BLOCK" if occupied else "NO BLOCK"
            print(f"Point {point}: {label} | peak joint torque norm {probe.readings[-1].peak_torque_nm:.5f} N·m "
                  f"(threshold {CONTACT_TORQUE_NM:g} N·m)", flush=True)
            if args.check:
                reading = probe.readings[-1]
                print(f"Pre-poke aperture {1000*reading.aperture_m:.4f} mm; "
                      f"fingertip offset from point center at decision {1000*reading.center_error_m:.2f} mm")
            return occupied

        try:
            if args.check:
                check_center(args.check, probe, read)
                return
            try:
                detected = sense_move(before, read, verify=args.verify)
            except (InconsistentMove, UncertainReading) as exc:
                print(f"{exc} Rechecking the board.", flush=True)
                detected = sense_move(before, read, verify=True)
        except ViewerClosed:
            return
        except (InconsistentMove, UncertainReading) as exc:
            raise SystemExit(f"Check the board and repeat the turn: {exc}")
        if detected != actual:
            raise SystemExit(f"Simulation check failed: inferred {detected}, expected {actual}.")
        for name, pos in expected.items():
            body = data.body("piece_" + name)
            if np.linalg.norm(body.xpos - pos) > .001 or body.xmat[8] < .999:
                raise SystemExit(f"Probe displaced or tipped piece {name}.")
        after = before.play(detected)
        print(f"Detected {format_move(detected)} in {len(probe.readings)} pokes.", after.diagram(), sep="\n")
        if after.outcome:
            print(f"Result: {after.outcome}")
        if view is not None:
            sim.hold(model, data, np.array(library["home"]), view)


if __name__ == "__main__":
    main()
