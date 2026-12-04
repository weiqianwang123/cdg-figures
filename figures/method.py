"""Fig. 2, the method: a) the feature read off the pretraining data (DROID frames, assets/droid_*.jpg): its
joint-motion windows (three real ones, assets/windows.npz) and their distribution, the objective being to move
within it; b) the coding agent, given the objective and one demonstration (hook_toys_v2
2026-11-28_23-03-40, chosen for a path like the aligned program's; the synthesis was given
2026-11-28_22-48-09), with its tools; c) its program in its own simulator, an early version against the final
one on the same scene (seed 0, the layout of the demonstration it was given; sandbox/dev/v3_0 and regress34_0
of real_hook_toys_v2_codex_both_stats_1201), framed together as the agent's own iterations, with a sketch
of their motion distributions moving onto the pretraining data's (dashed); d) the aligned
program on the real robot (the re-collected 15 Hz data): the episode whose gripper path is closest to the
final version's in the simulator (assets/matched.json, 0.9 cm apart on average), its episodes kept with
failures dropped and idle frames trimmed; e) fine-tuning the base model. The demonstration, the simulator and
the real robot are seen from the same exterior camera (the same calibration), cropped alike, a dot every six
control steps of the gripper in each. Stages are separated by dashed rules; every arrow between stages is the
same length.

    python figures/method.py          # out/method.{pdf,png} and an editable out/method.pptx
"""
import numpy as np

from canvas import (A, BLUE, BLUE_FILL, GOLD, GOLD_FILL, HUMAN, INK, MUTED, OUT, PURPLE, PURPLE_FILL, RED, RED_FILL,
                    TEAL, TEAL_FILL, Canvas, dotted, tint)

c = Canvas(7.16, 1.58)
FW = 0.72                                   # a frame's width
CROP = (210, 95, 470, 335)                  # of the 640x360 exterior camera; the real one's is twice it
CROP_REAL = tuple(2 * v for v in CROP)
FH = FW * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0])
LOW, LH = 0.20, 0.42                        # the lower band, every stage's second row
FY = LOW + LH + 0.14                        # the upper row: the frames
MID = FY + FH / 2                           # the upper row's arrows
LMID = LOW + LH / 2                         # the lower band's
TOP = FY + FH + 0.07                        # the frames' labels
LABEL = 0.06                                # the a)-e) labels
GAP = 0.10                                  # every arrow's length
S = np.load(A / "sim_paths.npz")


def arrow(x, y=MID, color=INK):
    c.arrow((x, y), (x + GAP, y), color=color)


def label(x, y, s, color):
    c.text(x, y, s, color=color, fontsize=5.6)


def separator(x):
    c.separator(x, 0.13, c.H - 0.02)


# a) the feature read off the pretraining data: its motion distribution
for k in range(3):
    c.image(A / f"droid_{k}.jpg", 0.05 + 0.06 * k, FY + FH - 0.28 - 0.045 * k, 0.48, 0.28, z=3 + k)
c.text(0.05, TOP, "pretraining data", color=MUTED, fontsize=4.8, ha="left")
c.arrow((0.50, FY + FH - 0.37 - 0.03), (0.50, FY + FH - 0.37 - 0.10))
W = np.load(A / "windows.npz")                                               # three of its joint windows
spark = c.fig.add_axes([0.07 / c.W, (LOW + LH + 0.18) / c.H, 0.86 / c.W, 0.14 / c.H])
for k, key in enumerate(W.files):
    q = W[key]
    q = (q - q.mean(0)) / (np.abs(q - q.mean(0)).max() + 1e-6)
    t = np.linspace(k, k + 0.9, len(q))
    for j in range(q.shape[1]):
        spark.plot(t, q[:, j], color=MUTED, lw=0.35, alpha=0.7)
spark.set_xlim(-0.05, 2.95); spark.set_ylim(-1.25, 1.25); spark.axis("off")
c.raster(0.07, LOW + LH + 0.18, 0.86, 0.14)
c.text(0.50, LOW + LH + 0.135, "joint-motion windows", color=MUTED, fontsize=4.0)
c.arrow((0.50, LOW + LH + 0.085), (0.50, LOW + LH + 0.02))
c.distribution(0.05, LOW, 0.90, LH, "motion distribution", fontsize=4.4)
c.text(0.50, LABEL, "a) the feature", fontsize=6.0)
separator(1.02)

# b) the coding agent, given the demonstration and the objective, with its tools, writes the program
X = 1.09
sub = c.frame(A / "demo_start.jpg", X, FY, FW, FH, CROP_REAL)
dotted(sub, S["demo/tcp"], S["demo/K"], S["demo/T"], CROP_REAL, HUMAN)
label(X + FW / 2, TOP, "one demonstration", HUMAN)
c.overlay_text(X + 0.04, FY + 0.05, r"$\times$1", color=HUMAN, fontsize=6.5, fontweight="bold", ha="left",
               va="bottom", bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=HUMAN, lw=0.6, alpha=0.95))
arrow(0.95 + 0.03, LMID, TEAL)                                              # the feature, into the objective
c.box(X, LOW, FW, LH, TEAL_FILL, TEAL, lw=0.8, round=True)
c.text(X + FW / 2, LMID, "objective:\nsucceed, and\nmove within it", color=TEAL, fontsize=4.6, linespacing=1.15)
arrow(X + FW + 0.03)
arrow(X + FW + 0.03, LMID, TEAL)
AX, AW, AY, AH = X + FW + 0.16, 1.16, LOW, FY + FH - LOW                     # the agent, its tools inside
c.box(AX, AY, AW, AH, PURPLE_FILL, PURPLE, round=True)
c.text(AX + AW / 2, AY + AH - 0.12, "coding agent", color=PURPLE, fontsize=6.2)
c.text(AX + AW / 2, AY + AH - 0.27, "writes, runs and revises\na program, with its tools:", color=PURPLE,
       fontsize=4.2, linespacing=1.1)
CW, CH = 0.53, 0.14
for k, tool in enumerate(("real-to-sim", "segmentation", "pose estimation", "motion planner")):
    cx, cy = AX + 0.035 + (k % 2) * (CW + 0.03), AY + AH - 0.42 - CH - (k // 2) * (CH + 0.04)
    c.box(cx, cy, CW, CH, "white", PURPLE, lw=0.7, round=True)
    c.text(cx + CW / 2, cy + CH / 2, tool, color=PURPLE, fontsize=3.9)
c.arrow((AX + AW / 2, AY + AH - 0.42 - 2 * CH - 0.04 - 0.03), (AX + AW / 2, AY + 0.30 + 0.03))
c.box(AX + 0.14, AY + 0.08, AW - 0.28, 0.22, "white", PURPLE, lw=0.7, round=True)
c.text(AX + AW / 2, AY + 0.19, "the program", color=PURPLE, fontsize=5.0)
c.text((X + AX + AW) / 2, LABEL, "b) the agent", fontsize=6.0)
separator(AX + AW + 0.08)

# c) its program in its simulator: an early version and the final one, their motion distributions sketched
X = AX + AW + 0.15
arrow(X - 0.12)                                                              # the program, into its simulator
c.box(X, LOW - 0.03, 2 * FW + 0.26, TOP + 0.06 - LOW + 0.03, "#F6F6F6", "#BDBDBD", lw=0.7, z=1, round=True)
for name, x, color, text in (("v3", X + 0.04, RED, "version 3"), ("v34", X + FW + 0.22, TEAL, "version 34")):
    sub = c.frame(A / f"sim_{name}_start.png", x, FY, FW, FH, CROP)
    dotted(sub, S[f"{name}/tcp"], S[f"{name}/K"], S[f"{name}/T"], CROP, color)
    label(x + FW / 2, TOP, text, color)
arrow(X + FW + 0.08)
SX, SW, SY, SH = X + 0.10, 2 * FW + 0.06, LOW + 0.11, 0.18                 # the sketch
c.ax.plot([SX, SX + SW], [SY, SY], color="#BDBDBD", lw=0.5, zorder=3)
c.bell(c.ax, SX, SW, SY, SH, 0.30, MUTED, ls=(0, (2, 1.5)), fill=False, lw=0.6)   # the pretraining data's
c.bell(c.ax, SX, SW, SY, SH, 0.70, RED)                                            # version 3's, off it
c.bell(c.ax, SX, SW, SY, SH, 0.36, TEAL)                                          # version 34's, within it
c.arrow((SX + SW * 0.70 - 0.03, SY + SH + 0.035), (SX + SW * 0.36 + 0.04, SY + SH + 0.035), color=INK, lw=0.6)
c.text(SX + 0.02, SY + SH + 0.07, "pretraining data", color=MUTED, fontsize=4.0, ha="left")
c.text(SX + SW * 0.70, SY - 0.06, "version 3", color=RED, fontsize=4.0)
c.raster(SX - 0.02, SY - 0.01, SW + 0.04, SH + 0.03)
c.text(SX + SW * 0.36, SY - 0.06, "version 34", color=TEAL, fontsize=4.0)
c.text(X + FW + 0.13, LABEL, "c) versions in its simulator", fontsize=6.0)
CR = X + 2 * FW + 0.26                                                       # the box's right edge
separator(CR + 0.08)

# d) the aligned program on the real robot; its episodes, failures (red) dropped and idle frames trimmed
arrow(CR + 0.025)
X = CR + 0.15
sub = c.frame(A / "real_start.jpg", X, FY, FW, FH, CROP_REAL)
dotted(sub, S["real/tcp"], S["real/K"], S["real/T"], CROP_REAL, TEAL)
label(X + FW / 2, TOP, "real robot", TEAL)
DY = LOW + 0.03                                                              # the stacks' lowest disk
STACK = 0.044 * 5 + 0.035                                                    # a stack's height above DY
c.arrow((X + 0.14, FY - 0.03), (X + 0.14, DY + STACK + 0.04))
for k, failed in enumerate((False, False, True, False, False, False)):     # what was collected ...
    c.disk(X + 0.14, DY + 0.044 * k, 0.26, 0.07, RED_FILL if failed else TEAL_FILL, RED if failed else TEAL,
           z=3 + k)
arrow(X + 0.31, DY + 0.12)
c.text(X + 0.30, DY + STACK + 0.12, "- failures\n- idle frames", fontsize=4.0, color=RED, linespacing=1.1, ha="left",
       multialignment="left")
for k in range(5):                                                         # ... and what is kept
    c.disk(X + 0.58, DY + 0.044 * k, 0.26, 0.07, TEAL_FILL, TEAL, z=3 + k)
c.text(X + FW / 2, LABEL, "d) robot data", fontsize=6.0)
separator(X + FW + 0.08)

# e) fine-tuning the base model on them, as DATAFARM draws its VLA fine-tuning (its Fig. 2): the data into a
# flow-matching loss with the actions the action expert produces from noise, through its tokens, beside the
# VLM backbone's; here mirrored, the loss where the data arrives (below) and the noise above
c.arrow((X + FW + 0.05, DY + 0.12), (X + FW + 0.17, DY + 0.12))                  # the data, to the loss
EX, EW, EY, EH = X + FW + 0.15, 7.11 - (X + FW + 0.15), LOW, FY + FH - LOW
c.box(EX, EY, EW, EH, BLUE_FILL, BLUE, round=True)
c.text(EX + EW / 2, EY + EH - 0.09, "base model", color=BLUE, fontsize=5.6)
TOK, TH_ = 0.11, 0.05
BB = [EX + 0.11 + 0.15 * k for k in range(3)]                                 # the backbone's columns
AE = [EX + 0.72 + 0.15 * k for k in range(2)]                                 # the action expert's
ROWS = (EY + EH - 0.40, EY + EH - 0.74)
for y in ROWS:
    for x in BB:
        c.box(x - TOK / 2, y - TH_ / 2, TOK, TH_, BLUE_FILL, BLUE, lw=0.5, z=4, round=True)
    for x in AE:
        c.box(x - TOK / 2, y - TH_ / 2, TOK, TH_, TEAL_FILL, TEAL, lw=0.5, z=4, round=True)
c.box(EX + 0.05, EY + EH - 0.64, EW - 0.10, 0.14, "white", "none", lw=0, z=4, round=True)
c.text((BB[0] + BB[-1]) / 2, EY + EH - 0.57, "VLM backbone", color=BLUE, fontsize=3.8)
c.text((AE[0] + AE[-1]) / 2, EY + EH - 0.57, "action expert", color=TEAL, fontsize=3.8)
c.text((AE[0] + AE[-1]) / 2, EY + EH - 0.23, "noise", color=MUTED, fontsize=4.0)
PILL = (AE[0] - 0.11, EY + 0.08, AE[-1] - AE[0] + 0.22, 0.14)                 # the actions, out of the expert
c.box(*PILL, GOLD_FILL, "none", lw=0, z=4, round=True)
c.text(PILL[0] + PILL[2] / 2, PILL[1] - 0.045, "actions", color=MUTED, fontsize=3.8)
for x, v in zip(AE, ("1.25", "-0.7")):
    c.box(x - 0.055, PILL[1] + 0.03, 0.11, 0.08, tint(GOLD, 0.45), "none", lw=0, z=5, round=True)
    c.text(x, PILL[1] + 0.07, v, color=GOLD, fontsize=3.4)
    for y0, y1 in ((EY + EH - 0.28, ROWS[0] + TH_ / 2), (ROWS[0] - TH_ / 2, ROWS[1] + TH_ / 2),
                   (ROWS[1] - TH_ / 2, PILL[1] + PILL[3])):                   # noise, down through the expert
        c.arrow((x, y0 - 0.01), (x, y1 + 0.015), color=TEAL, lw=0.5, scale=4, z=3.5)   # under the bar
c.box(EX + 0.04, PILL[1] - 0.04, 0.43, 0.22, "white", BLUE, lw=0.6, z=4, round=True)
c.text(EX + 0.255, PILL[1] + 0.07, "flow-matching\nloss", color=BLUE, fontsize=3.6, linespacing=1.1)
c.arrow((PILL[0] - 0.02, PILL[1] + PILL[3] / 2), (EX + 0.47 + 0.02, PILL[1] + PILL[3] / 2), color=INK, lw=0.6)
c.text(EX + EW / 2, LABEL, "e) fine-tune", fontsize=6.0)
c.fig.savefig(OUT / "method.pdf")
c.fig.savefig(OUT / "method.png", dpi=220)
c.export_pptx(OUT / "method.pptx")
