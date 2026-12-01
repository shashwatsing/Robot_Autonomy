import numpy as np
import mujoco as mj
import Franka

arm = Franka.FrankArm()
model = mj.MjModel.from_xml_path("franka_emika_panda/panda_torque_table_shelves.xml")
data = mj.MjData(model)

# Finger pad boxes in MuJoCo -- their midpoint is the real fingertip center
lf, rf = model.body("left_finger").id, model.body("right_finger").id
pads = [g for g in range(model.ngeom)
        if model.geom_bodyid[g] in (lf, rf) and model.geom_type[g] == mj.mjtGeom.mjGEOM_BOX]

for q in [[0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8],
          [0.3, 0.2, -0.1, -1.8, 0.1, 2.0, 0.5],
          [-1.2, 0.4, 0.5, -1.5, -0.3, 2.5, -1.0]]:
    data.qpos[:7] = q
    mj.mj_forward(model, data)

    T = arm.TcpFK(q)
    mj_tip = data.geom_xpos[pads].mean(axis=0)
    mj_R = data.body("hand").xmat.reshape(3, 3)

    print("position error (mm):", round(1000*np.linalg.norm(T[:3, 3] - mj_tip), 2),
          "| rotation matches:", np.allclose(T[:3, :3], mj_R, atol=1e-6))
