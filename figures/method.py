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

from canvas import (A, GREEN, GREEN_FILL, HUMAN, INK, MUTED, ORANGE, ORANGE_FILL, OUT, RED, RED_FILL, Canvas,
                    dotted)

c = Canvas(7.16, 1.36)
FY, FW = 0.57, 0.66                         # the row of frames: bottom, width
CROP = (210, 95, 470, 335)                  # of the 640x360 exterior camera; the real one's is twice it
CROP_REAL = tuple(2 * v for v in CROP)
FH = FW * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0])
MID = FY + FH / 2                           # every arrow on this line
TOP = FY + FH + 0.08                        # the frames' labels
LABEL = 0.06                                # the a)-e) labels
GAP = 0.10                                  # every arrow's length
S = np.load(A / "sim_paths.npz")


def arrow(x, y=MID):
    c.arrow((x, y), (x + GAP, y))


def label(x, y, s, color):
    c.text(x, y, s, color=color, fontsize=5.6)


# a) the feature read off the pretraining data: its motion distribution; the objective is to move within it
LOW = 0.18                                  # the lower band: a)'s glyph, c)'s sketch, d)'s note share it
for k in range(3):
    c.image(A / f"droid_{k}.jpg", 0.05 + 0.05 * k, MID + 0.15 - 0.22 - 0.04 * k + 0.04, 0.40, 0.22, z=3 + k)
c.text(0.05, TOP, "pretraining data", color=MUTED, fontsize=4.8, ha="left")
c.arrow((0.30, MID - 0.15 - 0.03), (0.30, LOW + 0.28 + 0.03))
c.distribution(0.05, LOW, 0.80, 0.28, "motion distribution", fontsize=4.2)
c.text(0.45, LABEL, "a) the objective", fontsize=6.0)
c.separator(0.92, 0.16, c.H - 0.03)

# b) the coding agent, given the demonstration and the objective, with its tools
sub = c.frame(A / "demo_start.jpg", 0.99, FY, FW, FH, CROP_REAL)
dotted(sub, S["demo/tcp"], S["demo/K"], S["demo/T"], CROP_REAL, HUMAN)
label(0.99 + FW / 2, TOP, "one demonstration", HUMAN)
tag = c.overlay()                                                            # just the one: a count tag
tag.text(1.03, FY + 0.05, r"$\times$1", color=HUMAN, fontsize=6.5, fontweight="bold", ha="left", va="bottom",
         bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=HUMAN, lw=0.6, alpha=0.95))
arrow(1.68)
c.box(1.81, MID - 0.17, 0.48, 0.34, ORANGE_FILL, ORANGE, round=True)
c.text(2.05, MID, "coding\nagent", color=ORANGE, fontsize=6.2, linespacing=1.05)
c.ax.plot([0.86, 2.05], [LOW + 0.14, LOW + 0.14], color=GREEN, lw=0.7, zorder=8)   # the objective, to the agent
c.arrow((2.05, LOW + 0.14), (2.05, MID - 0.18), color=GREEN)
c.text(1.40, LOW + 0.20, "objective: move within it", color=GREEN, fontsize=4.2)
arrow(2.32)
TH, TG = 0.13, 0.03
for k, tool in enumerate(("real-to-sim", "segmentation", "pose estimation", "motion planner")):
    ty = MID + (4 * TH + 3 * TG) / 2 - TH - k * (TH + TG)
    c.box(2.45, ty, 0.60, TH, ORANGE_FILL, ORANGE, lw=0.8, round=True)
    c.text(2.75, ty + TH / 2, tool, color=ORANGE, fontsize=4.4)
c.text(2.03, LABEL, "b) agent + tools", fontsize=6.0)
c.separator(3.13, 0.16, c.H - 0.03)

# c) its program in its simulator: an early version and the final one, framed as the agent's iterations
c.box(3.20, LOW - 0.03, 1.56, FY + FH + 0.18 - LOW + 0.03, "#F6F6F6", "#BDBDBD", lw=0.7, z=1, round=True)
SX, SW, SY, SH = 3.30, 1.36, LOW + 0.09, 0.14                               # its motion, by version (a sketch)
c.ax.plot([SX, SX + SW], [SY, SY], color="#BDBDBD", lw=0.5, zorder=3)
c.bell(c.ax, SX, SW, SY, SH, 0.30, MUTED, ls=(0, (2, 1.5)), fill=False, lw=0.6)   # the pretraining data's
c.bell(c.ax, SX, SW, SY, SH, 0.74, RED)                                            # version 3's, off it
c.bell(c.ax, SX, SW, SY, SH, 0.36, GREEN)                                          # version 34's, within it
c.arrow((SX + SW * 0.74 - 0.08, SY + SH + 0.02), (SX + SW * 0.36 + 0.14, SY + SH + 0.02), color=INK, lw=0.6)
c.text(SX + 0.02, SY + SH + 0.055, "pretraining data", color=MUTED, fontsize=4.0, ha="left")
c.text(SX + SW * 0.74, SY - 0.06, "version 3", color=RED, fontsize=4.0)
c.text(SX + SW * 0.36, SY - 0.06, "version 34", color=GREEN, fontsize=4.0)
for name, x, color, text in (("v3", 3.24, RED, "version 3"), ("v34", 4.06, GREEN, "version 34")):
    sub = c.frame(A / f"sim_{name}_start.png", x, FY, FW, FH, CROP)
    dotted(sub, S[f"{name}/tcp"], S[f"{name}/K"], S[f"{name}/T"], CROP, color)
    label(x + FW / 2, TOP, text, color)
arrow(3.93)
c.text(3.98, LABEL, "c) versions in its simulator", fontsize=6.0)
c.separator(4.84, 0.16, c.H - 0.03)

# d) the aligned program on the real robot, and the data kept
sub = c.frame(A / "real_start.jpg", 4.91, FY, FW, FH, CROP_REAL)
dotted(sub, S["real/tcp"], S["real/K"], S["real/T"], CROP_REAL, GREEN)
label(4.91 + FW / 2, TOP, "real robot", GREEN)
arrow(5.60)
for k, failed in enumerate((False, False, True, False, False, False)):     # what was collected ...
    c.disk(5.87, MID - 0.17 + 0.068 * k, 0.28, 0.085, RED_FILL if failed else GREEN_FILL,
           RED if failed else GREEN, z=3 + k)
c.text(5.83, MID + 0.30, "collected", fontsize=4.4, color=MUTED)
arrow(6.04)
for k in range(5):                                                         # ... and what is kept
    c.disk(6.30, MID - 0.17 + 0.068 * k, 0.26, 0.082, GREEN_FILL, GREEN, z=3 + k)
c.text(6.28, MID + 0.30, "N episodes", fontsize=4.4, color=GREEN)
c.text(6.09, LOW + 0.14, "- failures\n- idle frames", fontsize=4.2, color=MUTED, linespacing=1.05)
c.text(5.67, LABEL, "d) real-robot data", fontsize=6.0)
c.separator(6.53, 0.16, c.H - 0.03)

# e) fine-tuning the base foundation model
arrow(6.47)
c.model(6.58, MID - 0.30, 0.54, 0.60, "base\nmodel")
c.text(7.12, LABEL, "e) fine-tune", fontsize=6.0, ha="right")
c.fig.savefig(OUT / "method.pdf")
c.fig.savefig(OUT / "method.png", dpi=220)
