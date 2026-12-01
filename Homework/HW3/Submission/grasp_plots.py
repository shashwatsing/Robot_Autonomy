"""Grasp matrices, form-closure checks and plots for HW3 Part 2."""
import numpy as np
import matplotlib.pyplot as plt


def wrench(p, f):
    """Planar wrench [Fx, Fy, tau] of force f applied at point p (tau = p x f)."""
    return np.array([f[0], f[1], p[0] * f[1] - p[1] * f[0]])


# ---------------- 2.1: box, six frictionless contacts ----------------
contacts = {
    "A": ((-0.05, 0.05), (0, -1)),
    "B": ((0.05, 0.05), (0, -1)),
    "C": ((-0.10, 0.00), (1, 0)),
    "D": ((0.10, 0.00), (-1, 0)),
    "E": ((-0.05, -0.05), (0, 1)),
    "F": ((0.05, -0.05), (0, 1)),
}
G = np.column_stack([wrench(p, n) for p, n in contacts.values()]) + 0.0
print("2.1 G =\n", G, "\nrank", np.linalg.matrix_rank(G))

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, row, xlabel in [(axes[0], 0, r"$F_x$ (N)"), (axes[1], 1, r"$F_y$ (N)")]:
    pts = {}
    for name, g in zip(contacts, G.T):
        pts.setdefault((g[row], g[2]), []).append(name)
    for (x, t), names in pts.items():
        label = ", ".join(names)
        if x == 0 and t == 0:
            ax.plot(0, 0, "o", color="C3", ms=7, zorder=5)
            ax.text(0, 0.03, f"{label}\n(zero vector)", color="C3", fontsize=11,
                    ha="center", va="bottom")
            continue
        ax.annotate("", xy=(x, t), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.8, color="C0"))
        dx = 0.08 if x >= 0 else -0.08
        ax.text(x + dx, t + (0.004 if t >= 0 else -0.004), label, fontsize=12,
                ha="left" if x >= 0 else "right", va="bottom" if t >= 0 else "top")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.axvline(0, color="0.6", lw=0.8)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-0.08, 0.08)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$\tau_\theta$ (N$\cdot$m)")
    ax.grid(alpha=0.3)
axes[0].set_title(r"$F_x$ vs. $\tau_\theta$")
axes[1].set_title(r"$F_y$ vs. $\tau_\theta$")
fig.tight_layout()
fig.savefig("grasp_vectors_2_1.png", dpi=200)

# ---------------- 2.2: triangle, three candidate grasps ----------------
# Origin at the marked dot; friction-cone edges with mu = 1 (unit length).
left_edges, right_edges = [(1, 0), (0, -1)], [(-1, 0), (0, -1)]
S = ((0, -0.1), (0, 1))
grasps = {"A": ((0, 0.1), (0, 0.1)), "B": ((-0.1, 0), (0.1, 0)), "C": ((-0.2, -0.1), (0.2, -0.1))}
for name, (pl, pr) in grasps.items():
    cols = [wrench(pl, e) for e in left_edges] + [wrench(pr, e) for e in right_edges] + [wrench(*S)]
    Gg = np.column_stack(cols) + 0.0
    M = Gg @ Gg.T
    d = max(np.linalg.det(M), 0.0)
    print(f"\n2.2 grasp {name}: G =\n{Gg}\nGG^T =\n{M}\ndet = {d:.4f}, sqrt = {np.sqrt(d):.4f}, rank = {np.linalg.matrix_rank(Gg)}")
