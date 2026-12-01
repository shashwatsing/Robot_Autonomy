"""
Recording of the poke feedback signal. Every poke (simulation and real robot) saves one .npz file in
poke_logs/ with the signals sampled during the downward move:

    t      (N,)    time since the poke started (s)
    tau    (N, 7)  joint torques (Nm). Robot: measured joint torques (fa.get_joint_torques()).
                   Simulation: external (contact) joint torques.
    force  (N, 3)  external force at the fingertip estimated from the joint torques (N).
                   Robot: fa.get_ee_force_torque(). Simulation: pinv(J^T) * tau.
    z      (N,)    fingertip height (m)
    plus: cell, occupied, force_stop (N threshold), z_threshold (m), source ("sim" / "real")

Plot them with:  python3 plot_pokes.py [folder] [-o poke_signal.png]
"""
import os
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "poke_logs")
_count = [0]


class PokeRecorder:
    def __init__(self, cell, source):
        self.cell, self.source = cell, source
        self.t, self.tau, self.force, self.z = [], [], [], []

    def add(self, t, tau, force, z):
        self.t.append(float(t))
        self.tau.append(np.array(tau, float)[:7])
        self.force.append(np.array(force, float)[:3])
        self.z.append(float(z))

    def save(self, occupied, force_stop, z_threshold, folder=None):
        folder = folder or LOG_DIR
        os.makedirs(folder, exist_ok=True)
        _count[0] += 1
        name = "poke_%s_%s_%03d_cell%d_%s.npz" % (self.source, time.strftime("%Y%m%d_%H%M%S"), _count[0],
                                                 self.cell + 1, "block" if occupied else "empty")
        path = os.path.join(folder, name)
        np.savez(path, t=np.array(self.t), tau=np.array(self.tau).reshape(-1, 7),
                 force=np.array(self.force).reshape(-1, 3), z=np.array(self.z), cell=self.cell,
                 occupied=bool(occupied), force_stop=force_stop, z_threshold=z_threshold, source=self.source)
        return path
