"""Headless validation of touch readings across the calibrated Nine Holes board."""
import json

import mujoco as mj
import numpy as np

from .motion import BOARD, DEFAULT_LIBRARY, initial_data, scene
from .touch import TouchProbe


def main():
    lib = json.loads(DEFAULT_LIBRARY.read_text())
    positions = {k: np.array(v) for k, v in lib["positions"].items()}
    trials = [(False, 0, 0), (True, 0, 0), (True, .01, 0), (True, -.01, 0),
              (True, 0, .01), (True, 0, -.01)]
    count, worst = 0, 0.0
    for occupied, dx, dy in trials:
        pieces = dict.fromkeys(BOARD, "Blue") if occupied else {}
        model = scene(positions, pieces)
        data = initial_data(model)
        expected = {}
        for point in pieces:
            body = model.body("piece_" + point)
            addr = model.jnt_qposadr[model.body_jntadr[body.id]]
            expected[point] = positions[point] + [dx, dy, 0]
            data.qpos[addr:addr+3] = expected[point]
        mj.mj_forward(model, data)
        probe = TouchProbe(model, data, lib)
        for point in BOARD:
            if probe(int(point)) != occupied:
                raise RuntimeError(f"Incorrect detection at {point} with offset {dx}, {dy}")
            for name, center in expected.items():
                body = data.body("piece_" + name)
                drift = np.linalg.norm(body.xpos[:2] - center[:2])
                if drift > .001 or abs(body.xpos[2] - center[2]) > .001 or body.xmat[8] < .999:
                    raise RuntimeError(f"Disturbed {name} while probing {point}: {drift*1000:.2f} mm")
                worst = max(worst, drift)
            count += 1
        peaks = [reading.peak_torque_nm for reading in probe.readings]
        print(f"{'occupied' if occupied else 'empty'}, offset ({dx*1000:g}, {dy*1000:g}) mm: "
              f"9/9, peak torque norm {min(peaks):.5f}–{max(peaks):.5f} N·m", flush=True)
    print(f"{count}/{count} detections correct. Maximum measured horizontal block shift: {1000*worst:.2f} mm.")


if __name__ == "__main__":
    main()
