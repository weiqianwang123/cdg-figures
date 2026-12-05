"""Fig. 1, full width, in three columns, in Fig. 2's style (method.py): the structure of Tom's draft
(teaser_v2.py) drawn with Fig. 2's boxes, arrows, frames and labels.

    a  the setting: a model pretrained on DROID, fine-tuned on N demonstrations of a new task (hook toys:
       its instruction, and its start and end)
    b  which data: the same model fine-tuned on human teleoperation, and on a coding agent's program
    c  the hypothesis and our proposal: the pretraining data's motion distribution (DROID) with each
       source's motion windows on it, each circled at its median, and the aligned program, fine-tuned on

Each source's frame is the first of its median-length real episode, its gripper path a dot every six
control steps, cropped as Fig. 2 crops its real-robot frame. Each row ends in the fine-tuned model on the
robot: the last frame of one trial with the gripper's path the same way (assets/rollout_*, from
make_assets.py; "?" until there is one) - the human row a success, the program row a failure, the aligned row
a success - and its success rate beside it (assets/results.json; "?" until measured). A photo of the operator, assets/teleop_photo.jpg, is inset in the human frame once it
exists.

    python figures/teaser_v3.py
"""
import json

import numpy as np
from matplotlib.patches import Circle
from PIL import Image

import teaser as T
from canvas import A, BLUE, FRAME, FRAME_LW, TEAL, HUMAN, INK, MUTED, OUT, RED, Canvas, dotted

c = Canvas(7.16, 2.64)
FW, FH = 0.88, 0.88 * 500 / 520             # a frame
CROP = (420, 190, 940, 690)                 # of the 1280x720 exterior camera; 20 px lower than Fig. 2's
ROW_B = 0.28                                # the lower row's frames, bottom
ROW_A = ROW_B + FH + 0.19                   # the upper row's
LABEL = 0.08                                # the a)-c) labels
TITLE = 5.4                                 # the panels' titles, two lines each, top-aligned
RULES = (1.885, 4.50)                      # the rules between the panels
CENTRES = (RULES[0] / 2, sum(RULES) / 2, (RULES[1] + 7.16) / 2)
SP = T.SP
RESULTS = json.loads((A / "results.json").read_text())
MOUNTAIN = (3.36, 0.72, 5.06, 2.25)          # the surface's axes (inches), set so it spans column c's upper row
ROLL = np.load(A / "rollouts.npz")          # the fine-tuned models' trials on the robot (make_assets.py)
ROLLOUT = json.loads((A / "rollouts.json").read_text())
MISSED = {"hook_picked_up": "hook not picked up", "hook_touches_toy": "misses the toy",
          "toy_on_square": "toy off the square", "hook_put_back": "hook not put back"}


def episode(name, x, y, color, label):
    """A source's median-length real episode over its first frame, its name above."""
    sub = c.frame(A / f"median_{name}.jpg", x, y, FW, FH, CROP)
    n = sum(1 for key in SP.files if key.startswith(f"{name}/") and key.endswith("/tcp"))
    i = int(np.argsort([len(SP[f"{name}/{m}/tcp"]) for m in range(n)])[n // 2])
    dotted(sub, SP[f"{name}/{i}/tcp"], SP[f"{name}/K"], SP[f"{name}/T"], CROP, color)
    if name == "human" and (A / "teleop_photo.jpg").exists():
        im = Image.open(A / "teleop_photo.jpg")
        iw = 0.32
        ih = iw * im.size[1] / im.size[0]
        c.image(A / "teleop_photo.jpg", x + FW - iw - 0.02, y + 0.02, iw, ih, z=12)
    c.text(x + FW / 2, y + FH + 0.075, label, color=INK, fontsize=5.6)


def fine_tune(x, y, name, color):
    """From a frame's right edge at x: fine-tune the model on it; then one of its trials on the robot, the last
    frame with the gripper's path, its outcome on it (assets/rollout_*; "?" until there is one), and beside it
    its success rate over its trials (assets/results.json; "?" until measured), in the figure's own type."""
    mid = y + FH / 2
    c.arrow((x + 0.06, mid), (x + 0.36, mid))
    c.text(x + 0.21, mid + 0.07, "Fine-tune", fontsize=4.4)
    rx = x + 0.42
    if name in ROLLOUT:
        sub = c.frame(A / f"rollout_{name}.jpg", rx, y, FW, FH, CROP)
        dotted(sub, ROLL[f"{name}/tcp"], ROLL[f"{name}/K"], ROLL[f"{name}/T"], CROP, color)
        missed = [s for s, done in ROLLOUT[name]["subgoals"].items() if not done]
        words = rf"$\times$ {MISSED[missed[0]]}" if missed else r"$\checkmark$ success"
    else:
        c.box(rx, y, FW, FH, "#F4F4F4", FRAME, lw=FRAME_LW, round=True)
        c.text(rx + FW / 2, mid, "?", color=MUTED, fontsize=8.0)
        words = r"$\times$ failure"
    top.text(rx + 0.03, y + FH - 0.04, words, color="white", fontsize=4.4, ha="left", va="top",
             bbox=dict(boxstyle="square,pad=0.22", fc=INK, ec="none", alpha=0.95))
    c.text(rx + FW / 2, y + FH + 0.075, "On the robot", color=INK, fontsize=5.6)
    won, n = RESULTS.get(name), RESULTS["trials"]
    nx = rx + FW + 0.16
    c.text(nx, mid + 0.06, "?" if won is None else f"{100 * won / n:.0f}%", color=INK, fontsize=7.5)
    c.text(nx, mid - 0.08, "success", color=INK, fontsize=4.4)


top = c.overlay()                           # labels over frames

# ---------------------------------------------------------------- a) the setting
c.text(CENTRES[0], c.H - 0.04, "A pretrained model, fine-tuned on\ndemonstrations of a new task", fontsize=TITLE,
       va="top", linespacing=1.15)
SW, SH = 0.62, 0.35                         # DROID, three frames of it, the back one's top level with the frames'
for k in range(3):
    c.image(A / f"droid_{k}.jpg", 0.04 + 0.05 * k, ROW_A + FH - SH - 0.045 * k, SW, SH, z=3 + k)
c.text(0.04, ROW_A + FH + 0.075, "Pretraining data", color=INK, fontsize=5.6, ha="left")
MID_A = ROW_A + FH - (SH + 0.09) / 2        # the stack's middle
c.arrow((0.78, MID_A), (0.92, MID_A))
MX, MW, MH = 0.95, 0.86, 0.66
c.model(MX, MID_A - MH / 2, MW, MH, "Pretrained\nmodel")
TASK = (343, 110, 977, 720)                 # the task's frames, cropped to the other frames' aspect
TW = FW
TH = TW * (TASK[3] - TASK[1]) / (TASK[2] - TASK[0])
AX = MX + MW / 2
c.arrow((AX, MID_A - MH / 2 - 0.03), (AX, ROW_B + TH + 0.17), color=BLUE)
c.text(AX - 0.06, (MID_A - MH / 2 + ROW_B + TH + 0.17) / 2, "Fine-tune on\nN demonstrations:", fontsize=5.0,
       ha="right", multialignment="right", linespacing=1.15)
for k, stem in enumerate(("start", "end")):
    x0 = 0.02 + k * (TW + 0.05)
    c.frame(A / "domains" / f"hook_{stem}.jpg", x0, ROW_B, TW, TH, TASK)
    top.text(x0 + 0.03, ROW_B + TH - 0.04, stem.capitalize(), color="white", fontsize=4.6, ha="left", va="top",
             bbox=dict(boxstyle="square,pad=0.1", fc=INK, ec="none", alpha=0.7))
c.text(0.02 + TW + 0.025, ROW_B + TH + 0.075, '"Bring the toy onto the square with the hook"', color=INK, fontsize=4.6,
       style="italic")
c.text(CENTRES[0], LABEL, "(a) Problem Setting", fontsize=6.0)

# ---------------------------------------------------------------- b) human data and program data
X2 = RULES[0] + 0.09
c.ax.plot([RULES[0]] * 2, [0.18, c.H - 0.04], color="#D6D6D6", lw=0.6, zorder=1)
episode("human", X2, ROW_A, HUMAN, "Human teleoperation")
fine_tune(X2 + FW, ROW_A, "human", HUMAN)
episode("program", X2, ROW_B, RED, "Coding-agent program")
fine_tune(X2 + FW, ROW_B, "program", RED)
c.text(CENTRES[1], c.H - 0.04, "Why does program data fine-tune\nworse than teleoperation?", color=INK, fontsize=TITLE,
       va="top", linespacing=1.15)
c.text(CENTRES[1], LABEL, "(b) Research Question", fontsize=6.0)

# ---------------------------------------------------------------- c) the hypothesis, and our proposal
X3 = RULES[1] + 0.09
c.ax.plot([RULES[1]] * 2, [0.18, c.H - 0.04], color="#D6D6D6", lw=0.6, zorder=1)
median = T.mountain(c.fig, MOUNTAIN, c.W, c.H, circles=False, elev=22, zaspect=0.80)
over = c.overlay()
for name, color, label, (dx, dy), ha in (("human", HUMAN, "Human", (0.06, 0.05), "left"),
                                         ("aligned", TEAL, "Aligned", (0.10, 0.05), "left"),
                                         ("program", RED, "Program", (0.06, -0.10), "left")):
    x, y = median(name)
    over.add_patch(Circle((x, y), 0.03, fc="none", ec="white", lw=2.0))        # a halo, to read on the dots
    over.add_patch(Circle((x, y), 0.03, fc="none", ec=color, lw=0.9))
    over.text(x + dx, y + dy, label, color=INK, fontsize=5.0, ha=ha, va="center",
              bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.92))
x, y = median("pre")                         # DROID's own windows: the mountain, labelled on its flank
over.annotate("Pretraining\ndata", xy=(x - 0.16, y - 0.16), xytext=(RULES[1] + 0.08, ROW_A + 0.50),
              fontsize=5.0, color=INK, ha="left", va="center", multialignment="left",
              arrowprops=dict(arrowstyle="-", color="#6B7A90", lw=0.5, shrinkA=0, shrinkB=2))
c.text(CENTRES[2], c.H - 0.04, "Hypothesis: program data fine-tunes poorly because\nits motion lies outside the pretraining distribution",
       color=INK, fontsize=TITLE, va="top", linespacing=1.15)
episode("aligned", X3, ROW_B, TEAL, "Aligned program (ours)")
fine_tune(X3 + FW, ROW_B, "aligned", TEAL)
c.text(CENTRES[2], LABEL, "(c) Hypothesis and Proposal", fontsize=6.0)
c.fig.savefig(OUT / "teaser_v3.pdf")
c.fig.savefig(OUT / "teaser_v3.png", dpi=220)
