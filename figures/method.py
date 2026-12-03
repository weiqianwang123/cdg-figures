"""Fig. 2, the method: a) the task's one demonstration (captures/real_hook_toys_v2_demo, the exterior
camera's first frame, the operator's gripper path drawn on it), the reference the program's versions
are read against; b) the coding agent with its tools and its objective; c) its program in its own
simulator, an early version against the final one on the same scene (seed 0; sandbox/dev/v3_0 and
anchored34_0 of real_hook_toys_v2_codex_both_stats_1201), and by version (assets/versions.json,
versions validated on at least two episodes) the share of windows within the measure's threshold and
the success rate; d) the aligned program on the real robot (the re-collected 15 Hz data, one episode),
its episodes kept with failures dropped and idle frames trimmed; e) fine-tuning the base model.
The demonstration, the simulator and the real robot are seen from the same exterior camera (the same
calibration), cropped alike, a dot every six control steps of the gripper in each.

    python figures/method.py
"""
import json

import numpy as np

from canvas import (A, BLUE, BLUE_FILL, GREEN, GREEN_FILL, HUMAN, INK, MUTED, ORANGE, ORANGE_FILL, OUT, RED,
                    RED_FILL, Canvas, dotted)

c = Canvas(7.16, 1.42)
FY, FW, FH = 0.50, 0.80, 0.74               # the row of frames: bottom, width, height
MID = FY + FH / 2                           # every arrow on this line
LABEL = 0.06                                # the a)-e) labels
CROP = (210, 95, 470, 335)                  # of the 640x360 exterior camera; the real one's is twice it
CROP_REAL = tuple(2 * v for v in CROP)
S = np.load(A / "sim_paths.npz")


def gap(x0, x1):
    c.arrow((x0 + 0.03, MID), (x1 - 0.03, MID))


# a) one demonstration, the operator's path on it
x = 0.05
sub = c.frame(A / "demo_start.png", x, FY, FW, FH, CROP, border=HUMAN, lw=1.0)
dotted(sub, S["demo/tcp"], S["demo/K"], S["demo/T"], CROP, HUMAN)
c.text(x + FW / 2, FY + FH + 0.08, "demonstration", color=HUMAN, fontsize=5.6)
c.text(x + FW / 2, 0.31, '"bring the toy onto\nthe square with\nthe hook"', fontsize=4.6, color=MUTED,
       style="italic", linespacing=1.05)
c.text(0.05, LABEL, "a) one demonstration", fontsize=6.0, ha="left")
gap(x + FW, 1.02)

# b) the coding agent, its tools, its objective
c.box(1.02, MID - 0.17, 0.60, 0.34, ORANGE_FILL, ORANGE)
c.text(1.32, MID, "coding\nagent", color=ORANGE, fontsize=6.6, linespacing=1.05)
TH, TG = 0.15, 0.043
for k, tool in enumerate(("real-to-sim", "segmentation", "pose estimation", "motion planner")):
    ty = FY + FH - TH - k * (TH + TG)
    c.box(1.74, ty, 0.84, TH, ORANGE_FILL, ORANGE, lw=0.8)
    c.text(2.16, ty + TH / 2, tool, color=ORANGE, fontsize=5.2)
c.arrow((1.62, MID), (1.73, MID))
c.box(1.02, 0.17, 1.56, 0.27, "#E9F8EE", GREEN, lw=0.8)
c.text(1.80, 0.305, "objective: succeed, and move\nlike the pretraining data", fontsize=5.2, color=GREEN,
       linespacing=1.1)
c.arrow((1.32, 0.45), (1.32, MID - 0.18), color=GREEN)
c.text(1.80, LABEL, "b) agent + tools", fontsize=6.0)
gap(2.58, 2.70)

# c) its program in its simulator: an early version and the final one, and by version
for name, x, color, label in (("v3", 2.70, RED, "version 3"), ("v34", 3.66, GREEN, "version 34")):
    sub = c.frame(A / f"sim_{name}_start.png", x, FY, FW, FH, CROP, border=color, lw=1.0)
    dotted(sub, S[f"{name}/tcp"], S[f"{name}/K"], S[f"{name}/T"], CROP, color)
    c.text(x + FW / 2, FY + FH + 0.08, label, color=color, fontsize=5.6)
gap(3.50, 3.66)
V = [v for v in json.loads((A / "versions.json").read_text()) if v[1] >= 2]
at = {v[0]: v for v in V}
for key, color, label, y0, floor in ((3, GREEN, "in distribution", 0.30, 80), (2, INK, "success", 0.15, 20)):
    sp = c.fig.add_axes([2.74 / c.W, y0 / c.H, 1.20 / c.W, 0.12 / c.H])
    sp.plot([v[0] for v in V], [100 * v[key] for v in V], color=color, lw=0.8, zorder=2)
    for ver, mc in ((3, RED), (34, GREEN)):
        sp.scatter([ver], [100 * at[ver][key]], s=12, color=mc, edgecolors="white", lw=0.5, zorder=3,
                   clip_on=False)
    sp.set_xlim(0.5, 35.5); sp.set_ylim(floor, 102); sp.axis("off")
    c.text(3.98, y0 + 0.06, label, fontsize=4.6, color=color, ha="left")
c.text(3.48, LABEL, "c) versions in its simulator", fontsize=6.0)
gap(4.46, 4.62)

# d) the aligned program on the real robot, and the data kept
R = np.load(A / "space.npz")
x = 4.62
sub = c.frame(A / "median_aligned.jpg", x, FY, FW, FH, CROP_REAL, border=GREEN, lw=1.0)
n = sum(1 for key in R.files if key.startswith("aligned/") and key.endswith("/tcp"))
i = int(np.argsort([len(R[f"aligned/{k}/tcp"]) for k in range(n)])[n // 2])   # its median-length episode
dotted(sub, R[f"aligned/{i}/tcp"], R["aligned/K"], R["aligned/T"], CROP_REAL, GREEN)
c.text(x + FW / 2, FY + FH + 0.08, "real robot", color=GREEN, fontsize=5.6)
gap(x + FW, 5.55)
for k, failed in enumerate((False, False, True, False, False, False)):     # what was collected ...
    c.disk(5.72, MID - 0.17 + 0.068 * k, 0.30, 0.088, RED_FILL if failed else GREEN_FILL,
           RED if failed else GREEN, z=3 + k)
c.text(5.70, MID + 0.30, "collected", fontsize=4.8, color=MUTED)
gap(5.87, 6.10)
for k in range(5):                                                         # ... and what is kept
    c.disk(6.26, MID - 0.17 + 0.068 * k, 0.28, 0.085, GREEN_FILL, GREEN, z=3 + k)
c.text(6.30, MID + 0.30, "N episodes", fontsize=4.8, color=GREEN)
c.text(5.99, MID - 0.36, "- failures\n- idle frames", fontsize=4.2, color=MUTED, linespacing=1.05)
c.text(5.58, LABEL, "d) real-robot data", fontsize=6.0)
gap(6.40, 6.66)

# e) fine-tuning the base foundation model
c.box(6.66, MID - 0.30, 0.46, 0.60, BLUE_FILL, BLUE)
c.text(6.89, MID, "base\nmodel", color=BLUE, fontsize=5.8, linespacing=1.05)
c.text(7.11, LABEL, "e) fine-tune", fontsize=6.0, ha="right")
c.fig.savefig(OUT / "method.pdf")
c.fig.savefig(OUT / "method.png", dpi=220)
