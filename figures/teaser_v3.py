"""Fig. 1, full width, in three columns, in Fig. 2's style (method.py): the structure of Tom's draft
(teaser_v2.py) drawn with Fig. 2's boxes, arrows, frames and labels.

    a  the setting: a model pretrained on DROID, fine-tuned on N episodes of a new task (hook toys:
       its instruction, and its start and end)
    b  which data: the same model fine-tuned on human teleoperation, and on a coding agent's program
    c  the hypothesis and our proposal: the pretraining data's motion distribution (DROID) with each
       source's motion windows on it, each circled at its median, and the aligned program, fine-tuned on

Each source's frame is the first of its median-length real episode, its gripper path a dot every six
control steps, cropped as Fig. 2 crops its real-robot frame. The outcomes ("good" / "poor") stand in for
the fine-tuning results. A photo of the operator, assets/teleop_photo.jpg, is inset in the human frame
once it exists.

    python figures/teaser_v3.py
"""
import numpy as np
from matplotlib.patches import Circle
from PIL import Image

import teaser as T
from canvas import A, BLUE, BLUE_FILL, GREEN, HUMAN, INK, MUTED, OUT, RED, Canvas, dotted

c = Canvas(7.16, 2.14)
FW, FH = 0.80, 0.74                         # a frame, as in Fig. 2
CROP = (420, 190, 940, 670)                 # Fig. 2's real-robot crop, of the 1280x720 exterior camera
ROW_A, ROW_B = 1.22, 0.28                   # the two rows' frames, bottom
LABEL = 0.07                                # the a)-c) labels
SP = T.SP
MOUNTAIN = (3.27, 0.602, 5.06, 2.25)         # the surface's axes (inches), set so it spans column c's upper row


def episode(name, x, y, color, label):
    """A source's median-length real episode over its first frame, its name above."""
    sub = c.frame(A / f"median_{name}.jpg", x, y, FW, FH, CROP, border=color, lw=1.0)
    n = sum(1 for key in SP.files if key.startswith(f"{name}/") and key.endswith("/tcp"))
    i = int(np.argsort([len(SP[f"{name}/{m}/tcp"]) for m in range(n)])[n // 2])
    dotted(sub, SP[f"{name}/{i}/tcp"], SP[f"{name}/K"], SP[f"{name}/T"], CROP, color)
    if name == "human" and (A / "teleop_photo.jpg").exists():
        im = Image.open(A / "teleop_photo.jpg").convert("RGB")
        iw = 0.32
        ih = iw * im.size[1] / im.size[0]
        c.ax.imshow(np.asarray(im), extent=(x + FW - iw - 0.02, x + FW - 0.02, y + 0.02, y + 0.02 + ih),
                    zorder=12)
        c.box(x + FW - iw - 0.02, y + 0.02, iw, ih, "none", "white", lw=0.7, z=13)
    c.text(x + FW / 2, y + FH + 0.08, label, color=color, fontsize=5.6)


def fine_tune(x, y, outcome, color):
    """From a frame's right edge at x: fine-tune the model on it, and how it then does."""
    mid = y + FH / 2
    c.arrow((x + 0.03, mid), (x + 0.42, mid))
    c.text(x + 0.225, mid + 0.07, "fine-tune", fontsize=4.8)
    c.box(x + 0.45, mid - 0.17, 0.46, 0.34, BLUE_FILL, BLUE)
    c.text(x + 0.68, mid, "model", color=BLUE, fontsize=5.6)
    c.arrow((x + 0.94, mid), (x + 1.06, mid))
    c.text(x + 1.30, mid + 0.05, outcome, color=color, fontsize=7.5, fontweight="bold")
    c.text(x + 1.30, mid - 0.09, "on the task", color=MUTED, fontsize=4.6)


top = c.overlay()                           # labels over frames

# ---------------------------------------------------------------- a) the setting
for k in range(3):                          # DROID, three frames of it
    x0, y0 = 0.05 + 0.05 * k, ROW_A + 0.36 - 0.045 * k
    c.ax.imshow(np.asarray(Image.open(A / f"droid_{k}.jpg").convert("RGB")),
                extent=(x0, x0 + 0.56, y0, y0 + 0.315), zorder=3 + k)
    c.box(x0, y0, 0.56, 0.315, "none", INK, lw=0.5, z=3.5 + k)
c.text(0.05, ROW_A + FH + 0.08, "pretraining data (DROID)", color=MUTED, fontsize=5.0, ha="left")
c.arrow((0.75, ROW_A + 0.42), (0.88, ROW_A + 0.42))
c.box(0.90, ROW_A + 0.25, 0.66, 0.34, BLUE_FILL, BLUE)
c.text(1.23, ROW_A + 0.42, "pretrained\nmodel", color=BLUE, fontsize=5.6, linespacing=1.05)
c.arrow((1.23, ROW_A + 0.23), (1.23, ROW_B + FH + 0.17), color=BLUE)
c.text(1.29, ROW_A + 0.01, "fine-tune on\nN episodes of:", fontsize=4.8, ha="left", multialignment="left",
       linespacing=1.15)
TASK = (330, 110, 990, 720)                 # the task's frames, cropped to Fig. 2's aspect
TW = 0.79
TH = TW * (TASK[3] - TASK[1]) / (TASK[2] - TASK[0])
for k, stem in enumerate(("start", "end")):
    x0 = 0.05 + k * (TW + 0.05)
    c.frame(A / "domains" / f"hook_{stem}.jpg", x0, ROW_B, TW, TH, TASK, lw=0.6)
    top.text(x0 + 0.03, ROW_B + TH - 0.04, stem, color="white", fontsize=4.4, ha="left", va="top",
             bbox=dict(boxstyle="square,pad=0.1", fc=INK, ec="none", alpha=0.7))
c.text(0.86, ROW_B + TH + 0.08, '"bring the toy onto the square with the hook"', color=MUTED, fontsize=4.5,
       style="italic")
c.text(0.86, LABEL, "a) the setting", fontsize=6.0)

# ---------------------------------------------------------------- b) human data and program data
X2 = 1.92
c.ax.plot([1.80, 1.80], [0.18, c.H - 0.04], color="#D6D6D6", lw=0.6, zorder=1)
episode("human", X2, ROW_A, HUMAN, "human teleoperation")
fine_tune(X2 + FW, ROW_A, "good", GREEN)
episode("program", X2, ROW_B, RED, "coding-agent program")
fine_tune(X2 + FW, ROW_B, "poor", RED)
c.text(X2 + 1.18, LABEL, "b) which data to fine-tune on?", fontsize=6.0)

# ---------------------------------------------------------------- c) the hypothesis, and our proposal
X3 = 4.50
c.ax.plot([4.38, 4.38], [0.18, c.H - 0.04], color="#D6D6D6", lw=0.6, zorder=1)
median = T.mountain(c.fig, MOUNTAIN, c.W, c.H, circles=False, elev=22, zaspect=0.80)
over = c.overlay()
for name, color, label, (dx, dy), ha in (("human", HUMAN, "human", (-0.07, -0.02), "right"),
                                         ("aligned", GREEN, "aligned", (0.10, 0.05), "left"),
                                         ("program", RED, "program", (0.06, -0.10), "left")):
    x, y = median(name)
    over.add_patch(Circle((x, y), 0.03, fc="none", ec=color, lw=0.9))
    over.text(x + dx, y + dy, label, color=color, fontsize=4.6, ha=ha, va="center",
              bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.8))
c.text(5.80, ROW_A + FH + 0.08, "hypothesis: its motion should lie in the pretraining distribution",
       color=INK, fontsize=4.9)
episode("aligned", X3, ROW_B, GREEN, "aligned program (ours)")
fine_tune(X3 + FW, ROW_B, "good", GREEN)
c.text(5.80, LABEL, "c) hypothesis, and our proposal", fontsize=6.0)
c.fig.savefig(OUT / "teaser_v3.pdf")
c.fig.savefig(OUT / "teaser_v3.png", dpi=220)
