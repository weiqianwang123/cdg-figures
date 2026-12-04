"""Fig. 4, sweeping, the failure case, one column. a) The measure finds the aligned program's data within the
pretraining distribution nearly as human data is: every window's cost under the measure (assets/sweep/data.npz:
outputs/reference/both_stats_v1 on the 150 human episodes the fine-tune used, cut as trained on, and on the
150 of the aligned program's), the threshold dashed. b) Every episode's tool paths in the top camera, the human
data's and the aligned program's, the pan arm in the source's colour and the brush arm gold, over one layout's
frame. c) A human demonstration (the median-length of the 150, on its own layout) at four moments: both tools
grasped, the pan set by the scrap, the sweep, the end; and the model fine-tuned on the aligned program's data on
the layout of b) (seed 20260512), which holds the pan in the air and never sweeps the scrap in. Every frame is
rendered with ABC's Blender renderer, the model's episode replayed from its seed and recorded actions
(assets/sweep/<row>_r_<t>s.png, top camera; data.npz and the frames are made in CDG by
outputs/reports/2026-12-04/sweep_failure/{sweep_data.py, replay_record.py, render_episode.sh}).

    python figures/sweep.py
"""
import json

import numpy as np
from matplotlib.collections import LineCollection

from canvas import A, GOLD, HUMAN, INK, OUT, TEAL, Canvas

D = np.load(A / "sweep" / "data.npz")
META = json.loads((A / "sweep" / "data.json").read_text())
K, T = D["K"], D["T"]                       # the top camera, 640x480
CROP = (80, 80, 560, 400)                   # of the 640x480 top camera: the table
CROP_B = (32, 72, 608, 400)                 # wider, for the paths
ROWS = (("demo", HUMAN, (8, 14, 18, 24), "(c) A human demonstration: sets the pan by the scrap, sweeps it in"),
        ("aligned", TEAL, (11, 40, 85, 119),
         "Model fine-tuned on the aligned program's data: holds the pan in the air, never sweeps it in"))
W = 3.50
c = Canvas(W, 2.50)
top = c.overlay()


def paths(sub, name, color, crop):
    """Every episode's TCP paths of ``name``'s data over a frame's axes: the pan arm (right) in ``color``, the
    brush arm (left) gold."""
    Ti = np.linalg.inv(T)
    n = len(D[f"{name}/windows_per_episode"])
    for arm, col, z in (("left", GOLD, 2), ("right", color, 3)):
        segs = []
        for k in range(n):
            p = D[f"{name}/{k}/{arm}"] @ Ti[:3, :3].T + Ti[:3, 3]
            uv = p @ K.T
            pts = np.c_[uv[:, 0] / uv[:, 2] - crop[0], uv[:, 1] / uv[:, 2] - crop[1]][:, None]
            segs.append(np.concatenate([pts[:-1], pts[1:]], 1))
        sub.add_collection(LineCollection(np.concatenate(segs), colors=col, lw=0.3, alpha=0.28, zorder=z))
    sub.set_xlim(0, crop[2] - crop[0]); sub.set_ylim(crop[3] - crop[1], 0)


# a) the measure: every window's cost, the threshold
TOP = c.H - 0.06                            # the upper row's titles
c.text(0.0, TOP, "(a) On the measure, aligned", color=INK, fontsize=5.0, ha="left")
ax = c.fig.add_axes([0.08 / W, 1.64 / c.H, 0.92 / W, 0.58 / c.H])
bins = np.linspace(0, 3.0, 31)
for name, color in (("human", HUMAN), ("aligned", TEAL)):
    cost = np.minimum(D[f"{name}/cost"], bins[-1] - 1e-6)
    h, _ = np.histogram(cost, bins, weights=np.full(len(cost), 1 / len(cost)))
    ax.fill_between(bins, np.r_[h, h[-1]], step="post", color=color, alpha=0.30, lw=0)
    ax.step(bins, np.r_[h, h[-1]], where="post", color=color, lw=0.7)
ax.axvline(META["threshold"], color=INK, lw=0.6, ls=(0, (2.5, 2)))
ax.set_xlim(0, 3.0); ax.set_ylim(0, None); ax.set_yticks([])
ax.set_xticks([0, META["threshold"], 3.0]); ax.set_xticklabels(["0", "threshold", r"$\geq$3"], fontsize=4.0)
ax.tick_params(length=1.5, pad=1.5, width=0.4)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_linewidth(0.5)
ax.set_xlabel("Window cost", fontsize=4.2, labelpad=1.5)
share = {name: META[name]["in_distribution"] for name in ("human", "aligned")}
ax.text(2.95, ax.get_ylim()[1] * 0.95, f"human data\n{100 * share['human']:.0f}% within", color=HUMAN, fontsize=4.3,
        ha="right", va="top", linespacing=1.1)
ax.text(2.95, ax.get_ylim()[1] * 0.58, f"aligned program\n{100 * share['aligned']:.0f}% within", color=TEAL,
        fontsize=4.3, ha="right", va="top", linespacing=1.1)
c.raster(0.0, 1.50, 1.08, 0.76)

# b) every episode's tool paths, the two sources side by side
BX, BW = 1.17, 1.14
BH = BW * (CROP_B[3] - CROP_B[1]) / (CROP_B[2] - CROP_B[0])
BY = 1.60
c.text(BX, TOP, "(b) Every episode's tool paths, 150 each", color=INK, fontsize=5.0, ha="left")
for k, (name, color, label) in enumerate((("human", HUMAN, "Human data"), ("aligned", TEAL, "Aligned program's data"))):
    x = BX + k * (BW + 0.05)
    sub = c.frame(A / "sweep" / "aligned_r_000s.png", x, BY, BW, BH, CROP_B)
    paths(sub, name, color, CROP_B)
    c.text(x + BW / 2, BY + BH + 0.06, label, color=INK, fontsize=4.6)
    c.text(x + BW / 2 - 0.05, BY - 0.07, "pan arm", color=color, fontsize=4.2, ha="right")
    c.text(x + BW / 2 + 0.05, BY - 0.07, "brush arm", color=GOLD, fontsize=4.2, ha="left")

# c) the fine-tuned models on that layout, a row each
FW, GAP = 0.845, 0.04
FH = FW * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0])
for r, (name, color, times, label) in enumerate(ROWS):
    y = 0.70 - r * 0.66
    c.text(0.0, y + FH + 0.055, label, color=INK, fontsize=4.3, ha="left")
    for k, t in enumerate(times):
        x = k * (FW + GAP)
        c.frame(A / "sweep" / f"{name}_r_{t:03d}s.png", x, y, FW, FH, CROP)
        top.text(x + 0.025, y + FH - 0.025, f"{t} s", color="white", fontsize=4.0, ha="left", va="top",
                 bbox=dict(boxstyle="square,pad=0.1", fc=INK, ec="none", alpha=0.7))
c.fig.savefig(OUT / "sweep.pdf")
c.fig.savefig(OUT / "sweep.png", dpi=220)
