"""Fig. 4, sweeping, the failure case, one column. a) The measure finds the aligned program's data within the
pretraining distribution nearly as human data is: the distributions of window costs under the measure
(assets/sweep/data.npz: outputs/reference/both_stats_v1 on its held-out pretraining windows, on the 150 human
episodes the fine-tune used, cut as trained on, and on the 150 of the aligned program's), drawn as Fig. 2 c)
draws its sketch, the threshold dashed. b) The pan arm's path in the first 30 episodes of the human data and of
the aligned program's, in the top camera over one layout's frame. c) A human demonstration (the median-length of the 150, on its own layout) at four moments: both tools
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
from scipy.stats import gaussian_kde

from canvas import A, HUMAN, INK, MUTED, OUT, TEAL, Canvas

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


SHOWN = 30                                  # episodes drawn in b), the first of each source


def paths(sub, name, color, crop):
    """The pan-arm (right) TCP path of the first SHOWN episodes of ``name``'s data over a frame's axes."""
    Ti = np.linalg.inv(T)
    segs = []
    for k in range(min(SHOWN, len(D[f"{name}/windows_per_episode"]))):
        p = D[f"{name}/{k}/right"] @ Ti[:3, :3].T + Ti[:3, 3]
        uv = p @ K.T
        pts = np.c_[uv[:, 0] / uv[:, 2] - crop[0], uv[:, 1] / uv[:, 2] - crop[1]][:, None]
        segs.append(np.concatenate([pts[:-1], pts[1:]], 1))
    sub.add_collection(LineCollection(np.concatenate(segs), colors=color, lw=0.4, alpha=0.45, zorder=3))
    sub.set_xlim(0, crop[2] - crop[0]); sub.set_ylim(crop[3] - crop[1], 0)


# a) the measure: the distributions of window cost, as Fig. 2 c) sketches them (densities of log cost, each
# scaled to its peak), the pretraining data's dashed, the threshold a thin dashed line
TOP = c.H - 0.06                            # the upper row's titles
c.text(0.0, TOP, "(a) On the measure", color=INK, fontsize=5.0, ha="left")
ax = c.fig.add_axes([0.02 / W, 1.50 / c.H, 1.06 / W, 0.70 / c.H])
grid_x = np.linspace(-1.4, 1.4, 300)                                          # log10 of the cost
curves = {}
for name in ("pre", "human", "aligned"):
    lc = np.log10(D[f"{name}/cost"])
    lc = lc[(lc > grid_x[0]) & (lc < grid_x[-1])]                             # windows off the chart left out
    y = gaussian_kde(lc, bw_method=0.25)(grid_x)
    curves[name] = 0.5 * y / y.max()                                           # the upper half for the labels
ax.plot(grid_x, curves["pre"], color=MUTED, lw=0.6, ls=(0, (2, 1.5)), zorder=4)
for name, color in (("human", HUMAN), ("aligned", TEAL)):
    ax.fill_between(grid_x, 0, curves[name], color=color, alpha=0.22, lw=0, zorder=3)
    ax.plot(grid_x, curves[name], color=color, lw=0.7, zorder=4, solid_capstyle="round")
ax.plot([grid_x[0], grid_x[-1]], [0, 0], color="#BDBDBD", lw=0.5, zorder=2)         # the baseline
thr = np.log10(META["threshold"])
ax.plot([thr, thr], [0, 0.56], color=INK, lw=0.5, ls=(0, (2.5, 2)), zorder=5)
ax.text(thr, -0.07, "threshold", color=INK, fontsize=4.0, ha="center", va="top")
ax.text(grid_x[-1], -0.07, "cost", color=MUTED, fontsize=4.0, ha="right", va="top")
share = {name: META[name]["in_distribution"] for name in ("pre", "human", "aligned")}
for k, (name, color, label) in enumerate((("pre", MUTED, "Pretraining data"), ("human", HUMAN, "Human data"),
                                          ("aligned", TEAL, "Aligned program"))):
    ax.text(grid_x[0] + 0.02, 1.13 - 0.17 * k, f"{label} {100 * share[name]:.0f}%", color=color, fontsize=4.2,
            ha="left", va="top")
ax.set_xlim(grid_x[0], grid_x[-1]); ax.set_ylim(-0.25, 1.15); ax.axis("off")
c.raster(0.0, 1.46, 1.10, 0.78)

# b) every episode's tool paths, the two sources side by side
BX, BW = 1.17, 1.14
BH = BW * (CROP_B[3] - CROP_B[1]) / (CROP_B[2] - CROP_B[0])
BY = 1.60
c.text(BX, TOP, f"(b) The pan arm's path, {SHOWN} episodes each", color=INK, fontsize=5.0, ha="left")
for k, (name, color, label) in enumerate((("human", HUMAN, "Human data"), ("aligned", TEAL, "Aligned program's data"))):
    x = BX + k * (BW + 0.05)
    sub = c.frame(A / "sweep" / "aligned_r_000s.png", x, BY, BW, BH, CROP_B)
    paths(sub, name, color, CROP_B)
    c.text(x + BW / 2, BY + BH + 0.06, label, color=INK, fontsize=4.6)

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
