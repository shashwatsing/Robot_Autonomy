"""
Plot the poke feedback signal recorded in poke_logs/ (see poke_log.py).

    python3 plot_pokes.py                      # all pokes in poke_logs/ -> poke_signal.png
    python3 plot_pokes.py my_logs -o fig.png   # another folder / output file
    python3 plot_pokes.py --source real        # only pokes from the real robot (or: sim)

Figure:
  top row     joint torque change (each joint, relative to the start of the poke) for one poke on an
              empty cell and one poke on a block: flat vs. spike
  middle      external force change of every poke, with the stop threshold
  bottom      fingertip height of every poke, with the block / empty decision height
"""
import os
import sys
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
out = args[args.index("-o") + 1] if "-o" in args else "poke_signal.png"
source = args[args.index("--source") + 1] if "--source" in args else None
skip = {args.index(k) + 1 for k in ("-o", "--source") if k in args}
pos = [a for i, a in enumerate(args) if not a.startswith("-") and i not in skip]
folder = pos[0] if pos else os.path.join(HERE, "poke_logs")

pokes = []
for f in sorted(glob.glob(os.path.join(folder, "poke_*.npz"))):
    d = dict(np.load(f, allow_pickle=True))
    if len(d["t"]) < 5 or (source and str(d["source"]) != source):
        continue
    n0 = max(1, min(5, len(d["t"]) // 10))            # baseline = first few samples
    d["dtau"] = d["tau"] - d["tau"][:n0].mean(axis=0)
    d["df"] = np.linalg.norm(d["force"] - d["force"][:n0].mean(axis=0), axis=1)
    pokes.append(d)
if not pokes:
    sys.exit("No poke logs in %s" % folder)
block = [p for p in pokes if p["occupied"]]
empty = [p for p in pokes if not p["occupied"]]
print("%d pokes: %d on a block, %d on an empty cell" % (len(pokes), len(block), len(empty)))

C_E, C_B = "#2a78d6", "#e34a33"
fig = plt.figure(figsize=(10, 9))
gs = fig.add_gridspec(3, 2)
ylim = 1.1 * max(np.abs(p["dtau"]).max() for p in pokes) + 1e-6
for col, (group, title) in enumerate(((empty, "Empty cell"), (block, "Block on the cell"))):
    ax = fig.add_subplot(gs[0, col])
    if group:
        p = max(group, key=lambda p: p["df"].max()) if col else group[len(group) // 2]
        for j in range(7):
            ax.plot(p["t"], p["dtau"][:, j], label="joint %d" % (j + 1))
        title += " (cell %d)" % (int(p["cell"]) + 1)
    ax.set_ylim(-ylim, ylim)
    ax.set_title(title + ": joint torque change")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("torque change (Nm)")
    ax.grid(alpha=0.3)
    if col == 0:
        ax.legend(ncol=2, fontsize=7)

ax = fig.add_subplot(gs[1, :])
for group, c, lab in ((empty, C_E, "empty cell"), (block, C_B, "block")):
    for k, p in enumerate(group):
        ax.plot(p["t"], p["df"], color=c, alpha=0.6, lw=1, label=("%s (%d pokes)" % (lab, len(group))) if k == 0 else None)
thr = float(pokes[0]["force_stop"])
ax.axhline(thr, color="k", ls="--", lw=1, label="stop threshold %.1f N" % thr)
ax.set_title("External force change estimated from the joint torques (all pokes)")
ax.set_xlabel("time (s)")
ax.set_ylabel("force change (N)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

ax = fig.add_subplot(gs[2, :])
for group, c in ((empty, C_E), (block, C_B)):
    for p in group:
        ax.plot(p["t"], 1000 * p["z"], color=c, alpha=0.6, lw=1)
zt = 1000 * float(pokes[0]["z_threshold"])
ax.axhline(zt, color="k", ls="--", lw=1, label="decision height %.1f mm (above = block)" % zt)
ax.set_title("Fingertip height during the poke")
ax.set_xlabel("time (s)")
ax.set_ylabel("z (mm)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig(out, dpi=160)
print("saved", out)
