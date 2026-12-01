"""Plot a pair of simulated poke traces, aligned at the block detection sample."""
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


def plot_poke(block, empty, dt, threshold):
    hit = len(block) - 1
    detected_at = (hit + 1) * dt
    blue, orange, ink = "#166A88", "#C34C1D", "#192E3A"
    fig = Figure(figsize=(13, 5.1), facecolor="white")
    time_ax, external_ax, motor_ax = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.25, 1, 1]})
    fig.subplots_adjust(left=.066, right=.98, bottom=.17, top=.70, wspace=.39)
    fig.text(.066, .91, "What the Franka feels during a poke", fontsize=22, weight="bold", color=ink)
    fig.text(.066, .84, f"MuJoCo  ·  closed gripper  ·  board point 5  ·  detection at {detected_at:.3f} s",
             fontsize=11, color="#435663")
    for ax in fig.axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#A8B4BB")
        ax.tick_params(length=0, pad=6, colors=ink)

    for samples, color, style in [(block, orange, "-"), (empty, blue, "--")]:
        times = (np.arange(len(samples)) - hit) * dt * 1000
        window = (times >= -30) & (times <= 10)
        norm = np.linalg.norm(samples[window, 0], axis=1) * 1000
        time_ax.plot(times[window], norm, color=color, linestyle=style, lw=2.2)
    magnitude = np.linalg.norm(block[-1, 0]) * 1000
    time_ax.scatter(0, magnitude, s=42, color=orange, zorder=4)
    time_ax.axhline(threshold * 1000, color="#61676B", ls=":", lw=1.3)
    time_ax.text(-29, threshold * 1000, f"Trigger  {threshold*1000:g} mN·m", va="bottom", fontsize=9)
    time_ax.annotate(f"{magnitude:.2f}", (0, magnitude), xytext=(4, 7),
                     textcoords="offset points", color=orange, weight="bold")
    time_ax.set(xlim=(-30, 10), ylim=(-.6, max(magnitude, threshold*1000)*1.23),
                xlabel="Time relative to detection (ms)", ylabel="External torque norm (mN·m)")
    time_ax.set_title("Contact signal", loc="left", fontsize=13, weight="bold", pad=13)

    joints = np.arange(7)
    for ax, channel, scale, title, unit in [(external_ax, 0, 1000, "External torque at detection", "mN·m"),
                                            (motor_ax, 1, 1, "Motor torque at detection", "N·m")]:
        a, b = block[hit, channel] * scale, empty[hit, channel] * scale
        ax.axvline(0, color="#ABBBC4", lw=1)
        ax.hlines(joints, a, b, color="#CCD4D9", lw=2)
        ax.scatter(a, joints, color=orange, s=23, zorder=3)
        ax.scatter(b, joints, edgecolor=blue, facecolor="none", s=82, linewidth=1.5, zorder=4)
        ax.set_yticks(joints, [f"J{i+1}" for i in joints])
        ax.set_ylim(6.55, -.55)
        ax.margins(x=.12)
        ax.set_xlabel(f"Signed torque ({unit})")
        ax.grid(axis="x", color="#E6EBEE", lw=.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=13)
    handles = [Line2D([], [], color=orange, marker="o", label="With block"),
               Line2D([], [], color=blue, ls="--", marker="o", markerfacecolor="white", label="Without block")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.985,.95), ncol=2, frameon=False)
    fig.text(.066, .045, "The block trace ends at retraction. Joint markers use the same descent time in both trials.",
             fontsize=10, color="#435663")
    path = Path("poke_torques.png").resolve()
    fig.savefig(path, dpi=180)
    return path
