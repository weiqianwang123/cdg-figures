"""Fig. 4, sweeping, the failure case, one column. a) The measure finds the aligned program's data within the
pretraining distribution nearly as human data is: the distributions of window costs under the measure
(assets/sweep/data.npz: outputs/reference/both_stats_v1 on its held-out pretraining windows, on the 150 human
episodes the fine-tune used, cut as trained on, on the plain program's 150 and on the aligned program's), drawn as
Fig. 2 c) draws its sketch, the shares within the threshold in the labels. b) What came of each: the programs'
own success, and the success and rubric progress of the model fine-tuned on each source's episodes
(assets/sweep/results.json). c) One episode of each source on nearly the same scene, the gripper paths of both
arms a dot every six control steps as Figs. 1 and 2 draw them, over the episode's first frame rendered with
ABC's Blender renderer (assets/sweep/<source>_ep_000s.png, top camera; the human demonstration the median-length
of the 150, the program episodes those whose scrap lies nearest where its pan ended; CDG
outputs/reports/2026-12-04/sweep_failure/{sweep_data.py, replay_collection.py, render_episode.sh}).

    python figures/sweep.py
"""
import json

import numpy as np
from scipy.stats import gaussian_kde

from canvas import A, HUMAN, INK, MUTED, OUT, RED, TEAL, Canvas, dotted

D = np.load(A / "sweep" / "data.npz")
META = json.loads((A / "sweep" / "data.json").read_text())
RESULTS = json.loads((A / "sweep" / "results.json").read_text())
K, T = D["K"], D["T"]                       # the top camera, 640x480
CROP = (80, 80, 560, 400)                   # of the 640x480 top camera: the table
SOURCES = (("human", HUMAN, "Human data"), ("plain", RED, "Plain program"), ("aligned", TEAL, "Aligned program"))
EPISODES = {"human": 76, "plain": 42, "aligned": 10}     # c)'s episodes, data.npz's indices (pick_episodes.py)
W = 3.50
c = Canvas(W, 1.88)
TOP = c.H - 0.06                            # the upper row's titles
top = c.overlay()                           # labels over frames

# a) the measure: the distributions of window cost, as Fig. 2 c) sketches them (densities of log cost, each
# scaled to its peak), the pretraining data's dashed; the shares within the threshold in the labels
c.text(0.0, TOP, "(a) On the measure", color=INK, fontsize=5.0, ha="left")
AY, AH = 1.03, 0.70
ax = c.fig.add_axes([0.02 / W, AY / c.H, 1.06 / W, AH / c.H])
grid_x = np.linspace(-1.4, 1.4, 300)                                          # log10 of the cost
curves = {}
for name in ("pre", "human", "plain", "aligned"):
    lc = np.log10(D[f"{name}/cost"])
    lc = lc[(lc > grid_x[0]) & (lc < grid_x[-1])]                             # windows off the chart left out
    y = gaussian_kde(lc, bw_method=0.25)(grid_x)
    curves[name] = 0.42 * y / y.max()                                          # the upper part for the labels
ax.plot(grid_x, curves["pre"], color=MUTED, lw=0.6, ls=(0, (2, 1.5)), zorder=4)
for name, color, _ in SOURCES:
    ax.fill_between(grid_x, 0, curves[name], color=color, alpha=0.22, lw=0, zorder=3)
    ax.plot(grid_x, curves[name], color=color, lw=0.7, zorder=4, solid_capstyle="round")
ax.plot([grid_x[0], grid_x[-1]], [0, 0], color="#BDBDBD", lw=0.5, zorder=2)         # the baseline
ax.text(grid_x[-1], -0.07, "cost", color=MUTED, fontsize=4.0, ha="right", va="top")
share = {name: META[name]["in_distribution"] for name in ("pre", "human", "plain", "aligned")}
for k, (name, color, label) in enumerate((("pre", MUTED, "Pretraining data"), *SOURCES)):
    ax.text(grid_x[0] + 0.02, 1.15 - 0.16 * k, f"{label} {100 * share[name]:.0f}%", color=color, fontsize=4.2,
            ha="left", va="top")
ax.set_xlim(grid_x[0], grid_x[-1]); ax.set_ylim(-0.25, 1.15); ax.axis("off")
c.raster(0.0, AY - 0.05, 1.10, AH + 0.08)

# b) what came of each source: the programs' own success, the fine-tuned models' success and progress
BX, BW_ = 1.32, 2.18
c.text(BX, TOP, "(b) The programs, and the models fine-tuned on each", color=INK, fontsize=5.0, ha="left")
bx = c.fig.add_axes([BX / W, (AY + 0.10) / c.H, BW_ / W, (AH - 0.12) / c.H])
GROUPS = (("Program's own\nsuccess", lambda n: RESULTS["program"].get(n, {}).get("success")),
          ("Fine-tuned model's\nsuccess", lambda n: RESULTS["finetuned"][n]["success"]),
          ("Fine-tuned model's\nrubric progress", lambda n: RESULTS["finetuned"][n]["rubric"]))
BAR, STEP = 0.26, 0.30
for g, (label, value) in enumerate(GROUPS):
    x0 = g * 1.2
    for s, (name, color, _) in enumerate(SOURCES):
        v = value(name)
        x = x0 + (s - 1) * STEP
        if v is None:
            bx.text(x, 2.5, "–", color=color, fontsize=4.4, ha="center", va="bottom")
            continue
        bx.bar(x, v, BAR, color=color, alpha=0.85, lw=0)
        bx.text(x, v + 2.5, f"{v}", color=color, fontsize=4.2, ha="center", va="bottom")
    bx.text(x0, -9, label, color=INK, fontsize=4.2, ha="center", va="top", linespacing=1.1)
bx.set_xlim(-0.55, 2.95); bx.set_ylim(0, 108); bx.axis("off")
bx.plot([-0.55, 2.95], [0, 0], color="#BDBDBD", lw=0.5)
c.raster(BX, AY - 0.05, BW_, AH + 0.08)

# c) one episode of each source on nearly the same scene, as Figs. 1 and 2 draw an episode
FW = (W - 2 * 0.07) / 3
FH = FW * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0])
CY = 0.02
c.text(0.0, CY + FH + 0.075, "(c) One episode of each, the gripper paths of both arms", color=INK, fontsize=5.0,
       ha="left")
for k, (name, color, label) in enumerate(SOURCES):
    x = k * (FW + 0.07)
    sub = c.frame(A / "sweep" / f"{name}_ep_000s.png", x, CY, FW, FH, CROP)
    i = EPISODES[name]
    for arm in ("left", "right"):
        dotted(sub, D[f"{name}/{i}/{arm}"].astype(float), K, T, CROP, color)
    top.text(x + 0.03, CY + FH - 0.03, label, color="white", fontsize=4.4, ha="left", va="top",
             bbox=dict(boxstyle="square,pad=0.12", fc=INK, ec="none", alpha=0.7))
c.fig.savefig(OUT / "sweep.pdf")
c.fig.savefig(OUT / "sweep.png", dpi=220)
