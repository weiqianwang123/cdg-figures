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

c = Canvas(7.16, 1.72)
FW = 0.84                                   # a frame's width
CROP = (210, 95, 470, 335)                  # of the 640x360 exterior camera; the real one's is twice it
CROP_REAL = tuple(2 * v for v in CROP)
FH = FW * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0])
LOW, LH = 0.25, 0.46                        # the lower band, every stage's second row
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


# a) the feature read off the pretraining data: its motion distribution; the objective is to move within it
for k in range(3):
    c.image(A / f"droid_{k}.jpg", 0.05 + 0.06 * k, FY + FH - 0.30 - 0.05 * k, 0.52, 0.30, z=3 + k)
c.text(0.05, TOP, "pretraining data", color=MUTED, fontsize=4.8, ha="left")
c.arrow((0.35, FY + FH - 0.40 - 0.04), (0.35, LOW + LH + 0.03))
c.distribution(0.05, LOW, 0.94, LH, "motion distribution", fontsize=4.4)
c.text(0.52, LABEL, "a) the objective", fontsize=6.0)
c.separator(1.06, 0.14, c.H - 0.03)

# b) the coding agent, given the demonstration and the objective, with its tools
sub = c.frame(A / "demo_start.jpg", 1.13, FY, FW, FH, CROP_REAL)
dotted(sub, S["demo/tcp"], S["demo/K"], S["demo/T"], CROP_REAL, HUMAN)
label(1.13 + FW / 2, TOP, "one demonstration", HUMAN)
tag = c.overlay()                                                            # just the one: a count tag
tag.text(1.17, FY + 0.05, r"$\times$1", color=HUMAN, fontsize=6.5, fontweight="bold", ha="left", va="bottom",
         bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=HUMAN, lw=0.6, alpha=0.95))
arrow(2.00)
c.box(2.13, LOW, 0.54, FY + FH - LOW, ORANGE_FILL, ORANGE, round=True)
c.text(2.40, MID, "coding\nagent", color=ORANGE, fontsize=6.2, linespacing=1.05)
c.box(1.13, LOW, FW, LH, ORANGE_FILL, ORANGE, lw=0.8, round=True)
c.text(1.13 + FW / 2, LMID, "tools:\nreal-to-sim\nsegmentation\npose estimation\nmotion planner", color=ORANGE,
       fontsize=4.2, linespacing=1.15)
arrow(2.00, LMID)
c.ax.plot([0.52, 0.52, 2.40], [LOW - 0.01, 0.15, 0.15], color=GREEN, lw=0.7, zorder=8)   # the objective, to
c.arrow((2.40, 0.15), (2.40, LOW - 0.01), color=GREEN)                                    # the agent
c.text(1.55, 0.165, "objective: move within it", color=GREEN, fontsize=4.0, va="bottom")
arrow(2.69)
c.text(1.90, LABEL, "b) agent + tools", fontsize=6.0)
c.separator(2.75, 0.14, c.H - 0.03)

# c) its program in its simulator: an early version and the final one, their motion distributions sketched
c.box(2.82, LOW - 0.03, 1.96, FY + FH + 0.18 - LOW + 0.03, "#F6F6F6", "#BDBDBD", lw=0.7, z=1, round=True)
for name, x, color, text in (("v3", 2.86, RED, "version 3"), ("v34", 3.86, GREEN, "version 34")):
    sub = c.frame(A / f"sim_{name}_start.png", x, FY, FW, FH, CROP)
    dotted(sub, S[f"{name}/tcp"], S[f"{name}/K"], S[f"{name}/T"], CROP, color)
    label(x + FW / 2, TOP, text, color)
arrow(3.73)
SX, SW, SY, SH = 2.94, 1.72, LOW + 0.11, 0.18                               # the sketch
c.ax.plot([SX, SX + SW], [SY, SY], color="#BDBDBD", lw=0.5, zorder=3)
c.bell(c.ax, SX, SW, SY, SH, 0.30, MUTED, ls=(0, (2, 1.5)), fill=False, lw=0.6)   # the pretraining data's
c.bell(c.ax, SX, SW, SY, SH, 0.74, RED)                                            # version 3's, off it
c.bell(c.ax, SX, SW, SY, SH, 0.36, GREEN)                                          # version 34's, within it
c.arrow((SX + SW * 0.74 - 0.10, SY + SH + 0.03), (SX + SW * 0.36 + 0.16, SY + SH + 0.03), color=INK, lw=0.6)
c.text(SX + 0.02, SY + SH + 0.07, "pretraining data", color=MUTED, fontsize=4.0, ha="left")
c.text(SX + SW * 0.74, SY - 0.06, "version 3", color=RED, fontsize=4.0)
c.text(SX + SW * 0.36, SY - 0.06, "version 34", color=GREEN, fontsize=4.0)
c.text(3.80, LABEL, "c) versions in its simulator", fontsize=6.0)
c.separator(4.86, 0.14, c.H - 0.03)

# d) the aligned program on the real robot; its episodes, failures (red) dropped and idle frames trimmed
X = 4.93
sub = c.frame(A / "real_start.jpg", X, FY, FW, FH, CROP_REAL)
dotted(sub, S["real/tcp"], S["real/K"], S["real/T"], CROP_REAL, GREEN)
label(X + FW / 2, TOP, "real robot", GREEN)
arrow(4.78)
c.arrow((X + 0.14, FY - 0.03), (X + 0.14, LOW + LH - 0.03))
for k, failed in enumerate((False, False, True, False, False, False)):     # what was collected ...
    c.disk(X + 0.14, LOW + 0.05 + 0.056 * k, 0.26, 0.075, RED_FILL if failed else GREEN_FILL,
           RED if failed else GREEN, z=3 + k)
arrow(X + 0.31, LOW + 0.19)
for k in range(5):                                                         # ... and what is kept
    c.disk(X + 0.68, LOW + 0.05 + 0.056 * k, 0.26, 0.075, GREEN_FILL, GREEN, z=3 + k)
c.text(X + 0.68, LOW + 0.05 + 0.056 * 5 + 0.05, "N episodes", fontsize=4.2, color=GREEN)
c.text(X + FW / 2, LABEL, "d) real-robot data", fontsize=6.0)
c.separator(5.88, 0.14, c.H - 0.03)

# e) fine-tuning the base foundation model on them, drawn as DATAFARM draws its VLA: a VLM backbone and an
# action expert over rows of tokens, images and language in, noise in, actions out, a flow-matching loss
arrow(X + 0.68 + 0.16, LOW + 0.19)
EX, EW, EY, EH = 6.00, 1.06, LOW, FY + FH - LOW
c.box(EX, EY, EW, EH, BLUE_FILL, BLUE, round=True)
c.text(EX + EW / 2, EY + EH - 0.09, "base model", color=BLUE, fontsize=5.6)
TOK, TH_ = 0.11, 0.05
cols = [EX + 0.12 + 0.17 * k for k in range(3)] + [EX + 0.68 + 0.17 * k for k in range(2)]   # backbone | expert
rows = (EY + 0.58, EY + 0.96)
for k, x in enumerate(cols):
    c.ax.plot([x] * 2, [rows[0] + TH_ / 2, rows[1] - TH_ / 2], color=BLUE, lw=0.35, alpha=0.5, zorder=3.5)
    for y in rows:
        c.box(x - TOK / 2, y - TH_ / 2, TOK, TH_, "#DCE2FF", BLUE, lw=0.5, z=4, round=True)
    if k >= 3:                                                               # the actions, out of the expert
        c.ax.plot([x] * 2, [rows[1] + TH_ / 2, EY + EH - 0.28], color=BLUE, lw=0.35, alpha=0.5, zorder=3.5)
        c.box(x - 0.09, EY + EH - 0.28, 0.18, 0.08, "#FFF4C2", "#D9B200", lw=0.5, z=4, round=True)
        c.text(x, EY + EH - 0.24, ("1.25", "-0.7")[k - 3], color="#8A6D00", fontsize=3.6)
c.text(EX + 0.68 + 0.085, EY + EH - 0.17, "actions", color=MUTED, fontsize=4.0)
c.box(EX + 0.05, EY + 0.70, EW - 0.10, 0.14, "white", "none", lw=0, z=4, round=True)
c.text(EX + 0.29, EY + 0.77, "VLM backbone", color=BLUE, fontsize=3.8)
c.text(EX + 0.775, EY + 0.77, "action expert", color=BLUE, fontsize=3.8)
c.ax.plot([EX + 0.555] * 2, [EY + 0.72, EY + 0.82], color=BLUE, lw=0.4, alpha=0.5, zorder=5)
c.text(EX + 0.29, EY + 0.44, "images,\nlanguage", color=MUTED, fontsize=4.0, linespacing=1.05)
c.text(EX + 0.765, EY + 0.44, "noise", color=MUTED, fontsize=4.0)
c.box(EX + 0.07, EY + 0.06, EW - 0.14, 0.20, "white", BLUE, lw=0.5, z=4, round=True)
c.text(EX + EW / 2, EY + 0.16, "flow-matching loss", color=BLUE, fontsize=4.2)
c.text(6.53, LABEL, "e) fine-tune", fontsize=6.0)
c.fig.savefig(OUT / "method.pdf")
c.fig.savefig(OUT / "method.png", dpi=220)
