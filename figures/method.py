"""Fig. 2, the method, drawn as Ha et al. (2023, arXiv 2307.14535) draw their system: a) the feature read
off the pretraining data (DROID frames, assets/droid_*.jpg): three of its joint-motion windows
(assets/windows.npz) and their distribution; b) the coding agent, given one demonstration (hook_toys_v2
2026-11-28_23-03-40, chosen for a path like the aligned program's; the synthesis was given
2026-11-28_22-48-09) and the objective, with its tools; c) its program in its own simulator, an early version
against the final one on the same scene (seed 0; sandbox/dev/v3_0 and regress34_0 of
real_hook_toys_v2_codex_both_stats_1201) with a sketch of their motion distributions against the pretraining
data's; d) the frozen program on the real robot (the re-collected 15 Hz data, the episode closest to the final
version's run, assets/matched.json) and its episodes, failures and idle frames dropped; e) fine-tuning the base
model on them. The demonstration, the simulator and the real robot are seen from the same exterior camera,
cropped alike, a dot every six control steps of the gripper in each.

    python figures/method.py          # out/method.{pdf,png} and an editable out/method.pptx
"""
import numpy as np

from canvas import (A, BLUE, BLUE_FILL, GOLD, GOLD_FILL, HUMAN, INK, MUTED, OUT, PURPLE, PURPLE_FILL, RED,
                    RED_FILL, TEAL, TEAL_FILL, Canvas, dotted, tint)

# Drawn as Ha et al. (2023, arXiv 2307.14535) draw their system: monospace throughout, square boxes with a
# solid border in the thing's colour over a light tint, inputs as plain text with a thin arrow, data as
# stacked discs, the stages labelled along the bottom; the stages parted by dashed rules, the agent's
# iterations framed, and the model drawn as DATAFARM draws its VLA fine-tuning.
c = Canvas(7.16, 1.40)
FW = 0.70                                   # a frame's width
CROP = (210, 95, 470, 335)                  # of the 640x360 exterior camera; the real one's is twice it
CROP_REAL = tuple(2 * v for v in CROP)
FH = FW * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0])
FY = 0.62                                   # the row of frames, bottom
MID = FY + FH / 2
TOP = FY + FH + 0.065                       # the frames' labels
LOW = 0.18                                  # the lower row's bottom
LABEL = 0.06                                # the a)-e) labels
BW = 1.3                                    # a box's border
S = np.load(A / "sim_paths.npz")


def arrow(x0, x1, y=MID, color=INK):
    c.arrow((x0, y), (x1, y), lw=0.8, color=color)


def label(x, y, s, color, **kw):
    c.text(x, y, s, color=color, fontsize=5.4, **kw)


def box(x, y, w, h, color, fill, s, fontsize=5.6):
    """A bordered box with its label centred; a one-line label set by its baseline, its capitals about centred
    and its descenders clear of the border."""
    c.box(x, y, w, h, fill, color, lw=BW)
    if "\n" in s or s == "...":            # the dots sit on the baseline: centred as a glyph
        c.text(x + w / 2, y + h / 2, s, color=INK, fontsize=fontsize, linespacing=1.05)
    else:
        c.text(x + w / 2, y + h / 2 - 0.27 * fontsize / 72, s, color=INK, fontsize=fontsize, va="baseline")


def separator(x):
    c.separator(x, 0.12, c.H - 0.02)


# a) the feature read off the pretraining data: its joint-motion windows and their distribution
for k in range(3):
    c.image(A / f"droid_{k}.jpg", 0.20 + 0.06 * k, FY + FH - 0.27 - 0.045 * k, 0.48, 0.27, z=3 + k)
label(0.50, TOP, "Pretraining data", INK)
c.arrow((0.50, 0.875), (0.50, 0.80), lw=0.8)
W = np.load(A / "windows.npz")                                               # three of its joint windows
SY, SH = 0.66, 0.12
spark = c.fig.add_axes([0.07 / c.W, SY / c.H, 0.86 / c.W, SH / c.H])
for k, key in enumerate(W.files):
    q = W[key]
    q = (q - q.mean(0)) / (np.abs(q - q.mean(0)).max() + 1e-6)
    t = np.linspace(k, k + 0.9, len(q))
    for j in range(q.shape[1]):
        spark.plot(t, q[:, j], color=MUTED, lw=0.35, alpha=0.7)
spark.set_xlim(-0.05, 2.95); spark.set_ylim(-1.25, 1.25); spark.axis("off")
c.raster(0.07, SY, 0.86, SH)
c.text(0.50, 0.62, "Joint-motion windows", color=INK, fontsize=4.2)
c.arrow((0.50, 0.57), (0.50, 0.49), lw=0.8)
c.bell(c.ax, 0.10, 0.80, 0.31, 0.16, 0.5, TEAL)                                # their distribution, plain
c.raster(0.08, 0.30, 0.84, 0.19)
label(0.50, 0.25, "Motion distribution", INK)
c.text(0.50, LABEL, "(a) Objective", fontsize=6.0)
separator(1.02)

# b) the coding agent, given one demonstration and the objective, writes a program with its tools
X = 1.12
sub = c.frame(A / "demo_start.jpg", X, FY, FW, FH, CROP_REAL)
dotted(sub, S["demo/tcp"], S["demo/K"], S["demo/T"], CROP_REAL, HUMAN)
label(X + FW / 2, TOP, "One demonstration", INK)
c.overlay_text(X + 0.04, FY + 0.05, r"$\times$1", color=INK, fontsize=6.5, fontweight="bold", ha="left",
               va="bottom", bbox=dict(boxstyle="square,pad=0.18", fc="white", ec=INK, lw=0.6, alpha=0.95))
arrow(0.94, X - 0.03, 0.40, TEAL)                                              # the feature, into the objective
c.text(X, 0.565, "Objective:", color=INK, fontsize=5.4, ha="left")
c.text(X, 0.355, "succeed, and\nmove like the\npretraining data", color=INK, fontsize=4.8, ha="left", multialignment="left",
       linespacing=1.1)
AX, AW = X + FW + 0.20, 0.76
arrow(X + FW + 0.03, AX - 0.03)
c.ax.plot([X + 0.30, AX - 0.13, AX - 0.13], [0.19, 0.19, MID - 0.08], color=INK, lw=0.8, zorder=8,
          solid_joinstyle="miter")                                              # the objective, into the agent
arrow(AX - 0.13, AX - 0.03, MID - 0.08)
box(AX, FY + FH - 0.44, AW, 0.42, PURPLE, PURPLE_FILL, "Coding\nagent", 6.2)
c.text(AX + AW / 2, 0.76, "Tools", color=INK, fontsize=4.4)
CH = 0.10
for k, tool in enumerate(("Real-to-sim", "Segmentation", "Pose estimation", "Motion planner")):
    box(AX, 0.705 - CH - k * (CH + 0.012), AW, CH, PURPLE, PURPLE_FILL, tool, 4.6)
box(AX, 0.705 - 4 * (CH + 0.012) - 0.06, AW, 0.06, PURPLE, PURPLE_FILL, "...", 4.6)     # and others
c.text((X + AX + AW) / 2, LABEL, "(b) Coding Agent", fontsize=6.0)
separator(AX + AW + 0.07)

# c) the program in its own simulator: an early version and the final one, their motion distributions
X = AX + AW + 0.20
arrow(AX + AW + 0.03, X - 0.08)
c.box(X - 0.06, 0.125, 2 * FW + 0.30, TOP + 0.05 - 0.125, "#F5F5F5", "#BDBDBD", lw=0.7, z=1)
for name, x, color, text in (("v3", X, RED, "Version 3"), ("v34", X + FW + 0.18, TEAL, "Version 34")):
    sub = c.frame(A / f"sim_{name}_start.png", x, FY, FW, FH, CROP)
    dotted(sub, S[f"{name}/tcp"], S[f"{name}/K"], S[f"{name}/T"], CROP, color)
    label(x + FW / 2, TOP - 0.008, text, INK)        # a hair lower, clear of the box
arrow(X + FW + 0.03, X + FW + 0.15)
SX, SW, SY2, SH2 = X + 0.06, 2 * FW + 0.06, 0.25, 0.20                       # the sketch
c.ax.plot([SX, SX + SW], [SY2, SY2], color="#BDBDBD", lw=0.5, zorder=3)
c.bell(c.ax, SX, SW, SY2, SH2, 0.30, MUTED, ls=(0, (2, 1.5)), fill=False, lw=0.6)   # the pretraining data's
c.bell(c.ax, SX, SW, SY2, SH2, 0.70, RED)                                           # version 3's, off it
c.bell(c.ax, SX, SW, SY2, SH2, 0.36, TEAL)                                          # version 34's, within it
c.arrow((SX + SW * 0.70 - 0.03, SY2 + SH2 + 0.025), (SX + SW * 0.36 + 0.06, SY2 + SH2 + 0.025), lw=0.6)
c.text(SX + 0.02, SY2 + SH2 + 0.085, "Pretraining data", color=INK, fontsize=4.2, ha="left")
c.text(SX + SW * 0.70, SY2 - 0.06, "Version 3", color=INK, fontsize=4.2)
c.text(SX + SW * 0.36, SY2 - 0.06, "Version 34", color=INK, fontsize=4.2)
c.raster(SX - 0.02, SY2 - 0.01, SW + 0.04, SH2 + 0.05)
c.text(X + FW + 0.09, LABEL, "(c) Versions in Simulation", fontsize=6.0)
CR = X + 2 * FW + 0.24                                                       # the box's right edge
separator(CR + 0.10)

# d) the frozen program on the real robot; its episodes, failures dropped and idle frames trimmed
X = CR + 0.20
arrow(CR + 0.03, X - 0.03)
sub = c.frame(A / "real_start.jpg", X, FY, FW, FH, CROP_REAL)
dotted(sub, S["real/tcp"], S["real/K"], S["real/T"], CROP_REAL, TEAL)
label(X + FW / 2, TOP, "Real robot", INK)
DY = 0.23                                                                   # the stacks' lowest disc
c.arrow((X + 0.13, FY - 0.03), (X + 0.13, DY + 0.25), lw=0.8)
for k, failed in enumerate((False, False, True, False, False, False)):     # what was collected ...
    c.disk(X + 0.13, DY + 0.038 * k, 0.24, 0.058, RED_FILL if failed else TEAL_FILL, RED if failed else TEAL,
           z=3 + k)
c.arrow((X + 0.28, DY + 0.095), (X + 0.44, DY + 0.095), lw=0.8)
for k in range(5):                                                         # ... and what is kept
    c.disk(X + 0.58, DY + 0.038 * k, 0.24, 0.058, TEAL_FILL, TEAL, z=3 + k)
c.text(X + 0.22, 0.525, "- failures\n- idle frames", color=INK, fontsize=4.0, ha="left", multialignment="left",
       linespacing=1.1)
c.text(X + FW / 2, LABEL, "(d) Robot Data", fontsize=6.0)
separator(X + FW + 0.10)

# e) fine-tuning the base model on them, as DATAFARM draws its VLA fine-tuning (its Fig. 2): the data into a
# flow-matching loss with the actions the action expert produces from noise, through its tokens, beside the
# VLM backbone's; here mirrored, the loss where the data arrives (below) and the noise above
EX, EY = X + FW + 0.20, LOW
EW, EH = 7.11 - EX, FY + FH - LOW
ET = EY + EH                                                                  # the panel's top
c.arrow((X + 0.73, DY + 0.095), (EX - 0.03, DY + 0.095), lw=0.8)             # the data, to the loss
c.box(EX, EY, EW, EH, BLUE_FILL, BLUE, lw=BW)
c.text(EX + EW / 2, ET - 0.075, "Base model", color=INK, fontsize=5.6)
TOK, TH_, M = 0.11, 0.05, 0.10                                                # a token, and the side margin
BB = [EX + M + TOK / 2 + 0.19 * k for k in range(3)]                          # the backbone's columns
AE = [EX + EW - M - 0.06 - TOK / 2 - 0.19 * k for k in (1, 0)]                # the action expert's
ROWS = (ET - 0.36, ET - 0.70)
for y in ROWS:
    for x in BB:
        c.box(x - TOK / 2, y - TH_ / 2, TOK, TH_, BLUE_FILL, BLUE, lw=0.5, z=4, round=True)
    for x in AE:
        c.box(x - TOK / 2, y - TH_ / 2, TOK, TH_, TEAL_FILL, TEAL, lw=0.5, z=4, round=True)
c.box(EX + 0.05, ET - 0.60, EW - 0.10, 0.14, "white", "none", lw=0, z=4)       # the bar between the rows
c.text((BB[0] + BB[-1]) / 2, ET - 0.53, "VLM backbone", color=INK, fontsize=3.9)
c.text((AE[0] + AE[-1]) / 2, ET - 0.53, "Action expert", color=INK, fontsize=3.9)
c.text((AE[0] + AE[-1]) / 2, ET - 0.20, "Noise", color=INK, fontsize=4.0)
PILL = (AE[0] - 0.12, DY + 0.095 - 0.07, AE[-1] - AE[0] + 0.24, 0.14)         # the actions, out of the expert
c.box(*PILL, GOLD_FILL, "none", lw=0, z=4, round=True)
c.text(PILL[0] + PILL[2] / 2, PILL[1] + PILL[3] + 0.045, "Actions", color=INK, fontsize=3.9)
for x, v in zip(AE, ("1.25", "-0.7")):
    c.box(x - 0.065, PILL[1] + 0.03, 0.13, 0.08, tint(GOLD, 0.45), "none", lw=0, z=5, round=True)
    c.text(x, PILL[1] + 0.07, v, color=INK, fontsize=3.2)
    for y0, y1 in ((ET - 0.24, ROWS[0] + TH_ / 2), (ROWS[0] - TH_ / 2, ROWS[1] + TH_ / 2),
                   (ROWS[1] - TH_ / 2, PILL[1] + PILL[3] + 0.07)):            # noise, down through the expert
        c.arrow((x, y0 - 0.01), (x, y1 + 0.015), color=TEAL, lw=0.5, scale=4, z=3.5)   # under the bar
LB = (BB[0] - TOK / 2, PILL[1] - 0.03, 0.50, 0.20)                             # the loss, where the data arrives
c.box(*LB, "white", BLUE, lw=0.6, z=4)
c.text(LB[0] + LB[2] / 2, LB[1] + LB[3] / 2, "Flow-matching\nloss", color=INK, fontsize=3.9, linespacing=1.1)
c.arrow((PILL[0] - 0.02, PILL[1] + PILL[3] / 2), (LB[0] + LB[2] + 0.02, PILL[1] + PILL[3] / 2), color=INK,
        lw=0.6)
c.text(EX + EW / 2, LABEL, "(e) Fine-Tuning", fontsize=6.0)
c.fig.savefig(OUT / "method.pdf")
c.fig.savefig(OUT / "method.png", dpi=220)
c.export_pptx(OUT / "method.pptx")
