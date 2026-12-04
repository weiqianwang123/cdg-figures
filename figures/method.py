"""Fig. 2, the method: a) the feature read off the pretraining data (DROID frames, assets/droid_*.jpg): its
motion distribution, the objective being to move within it; b) the coding agent, given the objective and one demonstration (hook_toys_v2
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

    python figures/method.py
"""
import numpy as np

from canvas import (A, BLUE, BLUE_FILL, GREEN, GREEN_FILL, HUMAN, INK, MUTED, ORANGE, ORANGE_FILL, OUT, RED, RED_FILL,
                    Canvas, dotted)

c = Canvas(7.16, 1.74)
FW = 0.72                                   # a frame's width
CROP = (210, 95, 470, 335)                  # of the 640x360 exterior camera; the real one's is twice it
CROP_REAL = tuple(2 * v for v in CROP)
FH = FW * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0])
LOW, LH = 0.25, 0.58                        # the lower band, every stage's second row
FY = LOW + LH + 0.08                        # the upper row: the frames
MID = FY + FH / 2                           # the upper row's arrows
LMID = LOW + LH / 2                         # the lower band's
TOP = FY + FH + 0.08                        # the frames' labels
LABEL = 0.06                                # the a)-e) labels
GAP = 0.10                                  # every arrow's length
S = np.load(A / "sim_paths.npz")


def arrow(x, y=MID, color=INK):
    c.arrow((x, y), (x + GAP, y), color=color)


def label(x, y, s, color):
    c.text(x, y, s, color=color, fontsize=5.6)


# a) the feature read off the pretraining data: its motion distribution
for k in range(3):
    c.image(A / f"droid_{k}.jpg", 0.05 + 0.06 * k, FY + FH - 0.28 - 0.045 * k, 0.48, 0.28, z=3 + k)
c.text(0.05, TOP, "pretraining data", color=MUTED, fontsize=4.8, ha="left")
c.arrow((0.33, FY + FH - 0.37 - 0.04), (0.33, LOW + LH + 0.03))
c.distribution(0.05, LOW, 0.90, LH, "motion distribution", fontsize=4.4)
c.text(0.50, LABEL, "a) the feature", fontsize=6.0)
c.separator(1.02, 0.14, c.H - 0.03)

# b) the coding agent, given the demonstration and the objective, with its tools
X = 1.09
sub = c.frame(A / "demo_start.jpg", X, FY, FW, FH, CROP_REAL)
dotted(sub, S["demo/tcp"], S["demo/K"], S["demo/T"], CROP_REAL, HUMAN)
label(X + FW / 2, TOP, "one demonstration", HUMAN)
tag = c.overlay()                                                            # just the one: a count tag
tag.text(X + 0.04, FY + 0.05, r"$\times$1", color=HUMAN, fontsize=6.5, fontweight="bold", ha="left", va="bottom",
         bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=HUMAN, lw=0.6, alpha=0.95))
arrow(0.95 + 0.03, LMID, GREEN)                                              # the feature, into the objective
c.box(X, LOW, FW, LH, "#E9F8EE", GREEN, lw=0.8, round=True)
c.text(X + FW / 2, LMID, "objective:\nsucceed, and\nmove within it", color=GREEN, fontsize=4.6, linespacing=1.15)
arrow(X + FW + 0.03)
arrow(X + FW + 0.03, LMID, GREEN)
AX = X + FW + 0.16
c.box(AX, LOW, 0.48, FY + FH - LOW, ORANGE_FILL, ORANGE, round=True)
c.text(AX + 0.24, (LOW + FY + FH) / 2, "coding\nagent", color=ORANGE, fontsize=6.2, linespacing=1.05)
arrow(AX + 0.48 + 0.03, (LOW + FY + FH) / 2)
TX, TW_, TH = AX + 0.64, 0.62, 0.15
for k, tool in enumerate(("real-to-sim", "segmentation", "pose estimation", "motion planner")):
    ty = FY + FH - TH - k * ((FY + FH - LOW - TH) / 3)
    c.box(TX, ty, TW_, TH, ORANGE_FILL, ORANGE, lw=0.8, round=True)
    c.text(TX + TW_ / 2, ty + TH / 2, tool, color=ORANGE, fontsize=4.2)
c.text(TX + TW_ / 2, TOP, "tools", color=ORANGE, fontsize=5.6)
c.text((X + TX + TW_) / 2, LABEL, "b) the agent", fontsize=6.0)
c.separator(TX + TW_ + 0.08, 0.14, c.H - 0.03)

# c) its program in its simulator: an early version and the final one, their motion distributions sketched
X = TX + TW_ + 0.15
c.box(X, LOW - 0.03, 2 * FW + 0.26, FY + FH + 0.18 - LOW + 0.03, "#F6F6F6", "#BDBDBD", lw=0.7, z=1, round=True)
for name, x, color, text in (("v3", X + 0.04, RED, "version 3"), ("v34", X + FW + 0.22, GREEN, "version 34")):
    sub = c.frame(A / f"sim_{name}_start.png", x, FY, FW, FH, CROP)
    dotted(sub, S[f"{name}/tcp"], S[f"{name}/K"], S[f"{name}/T"], CROP, color)
    label(x + FW / 2, TOP, text, color)
arrow(X + FW + 0.08)
SX, SW, SY, SH = X + 0.10, 2 * FW + 0.06, LOW + 0.13, 0.22                 # the sketch
c.ax.plot([SX, SX + SW], [SY, SY], color="#BDBDBD", lw=0.5, zorder=3)
c.bell(c.ax, SX, SW, SY, SH, 0.30, MUTED, ls=(0, (2, 1.5)), fill=False, lw=0.6)   # the pretraining data's
c.bell(c.ax, SX, SW, SY, SH, 0.74, RED)                                            # version 3's, off it
c.bell(c.ax, SX, SW, SY, SH, 0.36, GREEN)                                          # version 34's, within it
c.arrow((SX + SW * 0.74 - 0.10, SY + SH + 0.03), (SX + SW * 0.36 + 0.16, SY + SH + 0.03), color=INK, lw=0.6)
c.text(SX + 0.02, SY + SH + 0.07, "pretraining data", color=MUTED, fontsize=4.0, ha="left")
c.text(SX + SW * 0.74, SY - 0.065, "version 3", color=RED, fontsize=4.0)
c.text(SX + SW * 0.36, SY - 0.065, "version 34", color=GREEN, fontsize=4.0)
c.text(X + FW + 0.13, LABEL, "c) versions in its simulator", fontsize=6.0)
CR = X + 2 * FW + 0.26                                                       # the box's right edge
c.separator(CR + 0.08, 0.14, c.H - 0.03)

# d) the aligned program on the real robot; its episodes, failures (red) dropped and idle frames trimmed
arrow(CR - 0.02)
X = CR + 0.15
sub = c.frame(A / "real_start.jpg", X, FY, FW, FH, CROP_REAL)
dotted(sub, S["real/tcp"], S["real/K"], S["real/T"], CROP_REAL, GREEN)
label(X + FW / 2, TOP, "real robot", GREEN)
c.arrow((X + 0.14, FY - 0.03), (X + 0.14, LOW + LH + 0.04))
c.text(X + FW / 2, LOW + 0.42, "N episodes kept:\nfailures dropped,\nidle frames trimmed", fontsize=3.9,
       color=MUTED, linespacing=1.1)
DY = LOW + 0.04
for k, failed in enumerate((False, False, True, False, False, False)):     # what was collected ...
    c.disk(X + 0.14, DY + 0.044 * k, 0.26, 0.07, RED_FILL if failed else GREEN_FILL, RED if failed else GREEN,
           z=3 + k)
arrow(X + 0.30, DY + 0.14)
for k in range(5):                                                         # ... and what is kept
    c.disk(X + 0.58, DY + 0.044 * k, 0.26, 0.07, GREEN_FILL, GREEN, z=3 + k)
c.text(X + FW / 2, LABEL, "d) real-robot data", fontsize=6.0)
c.separator(X + FW + 0.08, 0.14, c.H - 0.03)

# e) fine-tuning the base foundation model on them, drawn as DATAFARM draws its VLA: a VLM backbone and an
# action expert over rows of tokens, images and language and noise in, actions out, a flow-matching loss
arrow(X + FW + 0.02, DY + 0.14)
EX, EW, EY, EH = X + FW + 0.15, 7.11 - (X + FW + 0.15), LOW, FY + FH - LOW
c.box(EX, EY, EW, EH, BLUE_FILL, BLUE, round=True)
c.text(EX + EW / 2, EY + EH - 0.09, "base model", color=BLUE, fontsize=5.6)
TOK, TH_ = 0.11, 0.05
cols = [EX + 0.11 + 0.16 * k for k in range(3)] + [EX + 0.65 + 0.16 * k for k in range(2)]   # backbone | expert
rows = (EY + 0.62, EY + 1.00)
for k, x in enumerate(cols):
    c.ax.plot([x] * 2, [rows[0] + TH_ / 2, rows[1] - TH_ / 2], color=BLUE, lw=0.35, alpha=0.5, zorder=3.5)
    for y in rows:
        c.box(x - TOK / 2, y - TH_ / 2, TOK, TH_, "#DCE2FF", BLUE, lw=0.5, z=4, round=True)
    if k >= 3:                                                               # the actions, out of the expert
        c.ax.plot([x] * 2, [rows[1] + TH_ / 2, EY + EH - 0.30], color=BLUE, lw=0.35, alpha=0.5, zorder=3.5)
        c.box(x - 0.09, EY + EH - 0.30, 0.18, 0.08, "#FFF4C2", "#D9B200", lw=0.5, z=4, round=True)
        c.text(x, EY + EH - 0.26, ("1.25", "-0.7")[k - 3], color="#8A6D00", fontsize=3.6)
c.text(EX + 0.73, EY + EH - 0.19, "actions", color=MUTED, fontsize=4.0)
c.box(EX + 0.05, EY + 0.74, EW - 0.10, 0.14, "white", "none", lw=0, z=4, round=True)
c.text(EX + 0.27, EY + 0.81, "VLM backbone", color=BLUE, fontsize=3.7)
c.text(EX + 0.73, EY + 0.81, "action expert", color=BLUE, fontsize=3.7)
c.ax.plot([EX + 0.54] * 2, [EY + 0.76, EY + 0.86], color=BLUE, lw=0.4, alpha=0.5, zorder=5)
c.text(EX + 0.27, EY + 0.47, "images,\nlanguage", color=MUTED, fontsize=4.0, linespacing=1.05)
c.text(EX + 0.73, EY + 0.47, "noise", color=MUTED, fontsize=4.0)
c.box(EX + 0.07, EY + 0.06, EW - 0.14, 0.20, "white", BLUE, lw=0.5, z=4, round=True)
c.text(EX + EW / 2, EY + 0.16, "flow-matching loss", color=BLUE, fontsize=4.2)
c.text(EX + EW / 2, LABEL, "e) fine-tune", fontsize=6.0)
c.fig.savefig(OUT / "method.pdf")
c.fig.savefig(OUT / "method.png", dpi=220)
