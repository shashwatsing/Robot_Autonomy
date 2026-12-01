"""Plot real Franka poke signals from this deployment. Run with Python, NumPy and Matplotlib."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
CELL = 2
HOLD_START = 4.2  # run_real.py samples the decision after POKE_TIME + 0.2 s
END = 4.7
HEIGHT_MARGIN = 0.0175
FORCE_MARGIN = 6.0
COLORS = {False: "#2869a0", True: "#bf4627"}
NAMES = {False: "Empty", True: "Block"}
INK = "#173543"
GRID = "#dce4e8"
SHADE = "#e4ebdf"


def load_trials():
    calibration = json.loads((HERE / "calibration.json").read_text())["cells"]
    trials = []
    for path in sorted((HERE / "poke_logs").glob("poke_real_*.npz")):
        with np.load(path, allow_pickle=False) as a:
            cell = int(a["cell"]) + 1
            cal = calibration[str(cell)]
            if not np.isclose(a["z_threshold"], cal["z"] + HEIGHT_MARGIN):
                continue  # logs from the uncalibrated empty-board calibration sweep
            t = a["t"]
            end = t > HOLD_START
            if not np.any(end):
                raise ValueError(f"No hold samples in {path.name}")
            z = (a["z"] - cal["z"]) * 1000
            force = a["force"] - np.asarray(cal["f"])
            # The controller averages the VECTOR before computing its norm.
            final_f = np.linalg.norm(force[end].mean(axis=0))
            final_z = z[end].mean()
            block = bool(a["occupied"])
            if block != (final_f > FORCE_MARGIN or final_z > 1000 * HEIGHT_MARGIN):
                raise ValueError(f"Reconstructed decision disagrees in {path.name}")
            trials.append(dict(cell=cell, block=block, t=t, z=z,
                               force=np.linalg.norm(force, axis=1), final_f=final_f,
                               final_z=final_z, tau=a["tau"] - a["tau"][t <= 0.1].mean(axis=0)))
    return trials


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#a3b3b9")
    ax.tick_params(length=3, colors=INK)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.7)


def curves(ax, trials, key, joint=None):
    grid = np.arange(0, min(r["t"][-1] for r in trials), 0.02)
    ax.axvspan(HOLD_START, END, color=SHADE, zorder=0)
    for block, color in COLORS.items():
        aligned = []
        for r in trials:
            if r["block"] == block:
                y = r[key] if joint is None else r[key][:, joint]
                ax.plot(r["t"], y, color=color, lw=.75, alpha=.26)
                aligned.append(np.interp(grid, r["t"], y))
        ax.plot(grid, np.median(aligned, axis=0), color=color, lw=2.4)
    ax.set(xlim=(0, END), xticks=[0, 1, 2, 3, 4, 4.7])
    style(ax)


def legend(fig, same):
    handles = [Line2D([], [], lw=3, color=c, label=f"{NAMES[b]} (n = {sum(r['block'] == b for r in same)})")
               for b, c in COLORS.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.064,.877), ncol=2, frameon=False)


def heading(fig, title, desc):
    fig.text(.065,.952,title,fontsize=23,weight="bold",color=INK,va="top")
    fig.text(.065,.891,desc,fontsize=12,color=INK)


def decision_plot(trials, same):
    fig = plt.figure(figsize=(13,7.7))
    heading(fig, "How the Franka detects a block", f"Cell {CELL} time traces   •   Thin lines show individual pokes. Bold lines show group medians.")
    legend(fig, same)
    gs=fig.add_gridspec(2,2,left=.075,right=.97,bottom=.17,top=.75,hspace=.56,wspace=.27)
    for row,(key,unit,title,threshold) in enumerate([
            ("force","Force difference (N)","Estimated fingertip force",FORCE_MARGIN),
            ("z","Height difference (mm)","Fingertip height",1000*HEIGHT_MARGIN)]):
        ax=fig.add_subplot(gs[row,0])
        curves(ax,same,key)
        ax.axhline(threshold,ls="--",lw=1,color=INK)
        ax.text(.08,threshold,f"  {threshold:g} {('N' if row==0 else 'mm')}",va="bottom",fontsize=10,color=INK)
        ax.set_title(title,loc="left",fontsize=14,weight="bold")
        ax.set_ylabel(unit)
        if row: ax.set_xlabel("Time since poke began (s)")
    ax=fig.add_subplot(gs[:,1])
    ax.axhline(FORCE_MARGIN,c=INK,ls="--",lw=1)
    ax.axvline(1000*HEIGHT_MARGIN,c=INK,ls="--",lw=1)
    for b,c in COLORS.items():
        subset=[r for r in trials if r["block"]==b]
        ax.scatter([r["final_z"] for r in subset],[r["final_f"] for r in subset],
                   c=c,marker="o" if b else "s",s=38,alpha=.73,edgecolors="white",linewidths=.55,
                   label=f"{NAMES[b]} (n = {len(subset)})")
    style(ax)
    ax.set(xlim=(-3,26),ylim=(-1,20),xlabel="End height above cell calibration (mm)",
           ylabel="End force difference from cell calibration (N)")
    ax.set_title(f"Detector decisions across all {len(trials)} calibrated pokes",loc="left",fontsize=14,weight="bold")
    ax.legend(frameon=False,loc="upper left")
    ax.text(17.15,.15,"17.5 mm",ha="right",color=INK,fontsize=10)
    ax.text(-2.7,6.3,"6 N",color=INK,fontsize=10)
    fig.text(.065,.073,"Shading marks the decision window (4.2–4.7 s). Each dot or square uses the hold-averaged force vector and height.",fontsize=11,color=INK)
    fig.text(.065,.040,"All differences use the empty-board calibration for that cell. Colors show the detector’s own labels.",fontsize=11,color=INK)
    return fig


def torque_plot(same):
    fig,axes=plt.subplots(2,4,figsize=(13,7.4),sharex=True,sharey=True)
    fig.subplots_adjust(left=.075,right=.97,top=.75,bottom=.17,hspace=.49,wspace=.19)
    heading(fig,"Which joints change during a poke?", f"Cell {CELL}   •   Measured joint torque relative to each trial’s mean in the first 0.1 s   •   Same vertical scale for every joint")
    legend(fig,same)
    for j,ax in enumerate(axes.flat):
        if j==7:
            ax.axis("off")
            ax.text(.05,.80,"Reading the traces",weight="bold",fontsize=13,transform=ax.transAxes)
            ax.text(.05,.63,"Thin lines: individual pokes\nBold lines: group medians\nShading: decision window",
                    fontsize=11,linespacing=1.6,va="top",transform=ax.transAxes)
            continue
        curves(ax,same,"tau",j)
        ax.set_title(f"Joint {j+1}",loc="left",fontsize=14,weight="bold")
        ax.axhline(0,lw=.65,color="#86989f")
        ax.set_xticks([0,2,4])
        if j%4==0: ax.set_ylabel("Torque change (N·m)")
        if j>=4 or j==3: ax.set_xlabel("Time (s)"); ax.tick_params(labelbottom=True)
    fig.text(.065,.060,"Joint torques show the arm’s response. The deployed detector thresholds fingertip height and estimated force during the hold.",fontsize=11,color=INK)
    return fig


if __name__ == "__main__":
    trials=load_trials()
    same=[r for r in trials if r["cell"]==CELL]
    with PdfPages(HERE/"hardware_poke_analysis.pdf") as pdf:
        for fig,name in [(decision_plot(trials,same),"hardware_poke_decision"),(torque_plot(same),"hardware_poke_joint_torques")]:
            fig.savefig(HERE/(name+".png"),dpi=200)
            pdf.savefig(fig)
            plt.close(fig)
