"""Fig. 1, full width, in three columns.

    1  The Setting: a VLA pretrained on DROID, fine-tuned on N episodes of one new task, hook toys,
       with that task's instruction and its first and last frame
    2  Why teleoperation data: the same VLA fine-tuned on human episodes is good at the task, and on
       the agent's program's episodes it is bad
    3  Hypothesis and Proposal: the VLA's pretraining distribution with each source's motion windows
       on it, and the aligned program, whose episodes land back on it

The VLA is drawn as a chip wherever it appears. A photo of the operator, assets/teleop_photo.jpg, is inset
in the human row once it exists. The frames are cropped to the workspace so the toy, the
hook and the mat can be told apart at this size; the first eighth of each gripper path, the approach from
above, runs off the top. The surface and its data are teaser.py's.

    python figures/teaser_v2.py
"""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge
from PIL import Image

from canvas import A, BLUE, BLUE_FILL, GREEN, HUMAN, INK, MUTED, OUT, RED, Canvas, dotted
from teaser import SP, mountain

W, H = 7.0, 2.55
CROP = (460, 335, 940, 700)                  # the workspace, of the 1280x720 exterior camera
HOOK = (300, 110, 1120, 720)                 # the task's frames, cropped to the workspace

C1X, C1W = 0.05, 1.46                        # the three columns, and the rules between them
C2X, C2W = 1.62, 2.62
C3X, C3W = 4.35, 2.62
SEP = (1.56, 4.29)
TOP = H - 0.10                               # every column's heading sits on this line

SW = 1.20                                    # a row: the stack, the arrow, the performance box
SH = SW * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0])
SHEET = 0.025
ROW_H = SH + 2 * SHEET
LBL, GAP, ARW, BW = 0.115, 0.05, 0.38, 0.75
BH = ROW_H - 0.10

YB = 0.12                                    # the rows, shared by columns 2 and 3
YA = YB + ROW_H + 0.04
MAN_Y, MAN_H = 1.42, 0.60                    # the band the surface is seen in
MSC = 0.894                                  # the surface, scaled down to sit inside one column
MW, MH, MSHIFT = 6.86 * MSC, 2.93 * MSC, 0.096
RECT = (C3X + C3W / 2 - MW / 2, MAN_Y + MAN_H / 2 - MH / 2 + MSHIFT, MW, MH)

ROWS = (("human", HUMAN, "human\nteleoperation", "human", "Good", GREEN),
        ("program", RED, "agent-generated\nprogram", "agent", "Bad", RED),
        ("aligned", GREEN, "ours: aligned\nprogram", "agent", "Good", GREEN))


def human_icon(ax, cx, cy, s, color):
    """A head and shoulders."""
    ax.add_patch(Circle((cx, cy + 0.21 * s), 0.16 * s, fc=color, ec="none", zorder=31))
    ax.add_patch(Wedge((cx, cy - 0.30 * s), 0.40 * s, 20, 160, fc=color, ec="none", zorder=31))


def agent_icon(ax, cx, cy, s, color):
    """A screen with two eyes and an aerial."""
    ax.plot([cx, cx], [cy + 0.17 * s, cy + 0.40 * s], color=color, lw=0.6, zorder=31)
    ax.add_patch(Circle((cx, cy + 0.44 * s), 0.07 * s, fc=color, ec="none", zorder=31))
    ax.add_patch(FancyBboxPatch((cx - 0.32 * s, cy - 0.26 * s), 0.64 * s, 0.46 * s,
                                boxstyle="round,pad=0,rounding_size=0.03", fc=color, ec="none", zorder=31))
    for dx in (-0.15, 0.15):
        ax.add_patch(Circle((cx + dx * s, cy - 0.03 * s), 0.05 * s, fc="white", ec="none", zorder=32))


def icon(ax, kind, cx, cy, color, s=0.18):
    """Who produced a row's episodes, on a white disc so it reads over the photograph."""
    ax.add_patch(Circle((cx, cy), 0.50 * s, fc="white", ec=color, lw=0.6, zorder=30))
    (human_icon if kind == "human" else agent_icon)(ax, cx, cy, s, color)


def vla_icon(ax, cx, cy, s=0.15, color=BLUE, z=31):
    """The VLA, a chip, wherever it appears."""
    for dy in (-0.22, 0, 0.22):                              # the legs, left and right
        for sx in (-1, 1):
            ax.plot([sx * 0.30 * s + cx, sx * 0.44 * s + cx], [cy + dy * s] * 2, color=color, lw=0.5,
                    zorder=z, solid_capstyle="butt")
    ax.add_patch(FancyBboxPatch((cx - 0.30 * s, cy - 0.30 * s), 0.60 * s, 0.60 * s,
                                boxstyle="round,pad=0,rounding_size=0.025", fc="white", ec=color, lw=0.7,
                                zorder=z + 1))
    for dx in (-0.11, 0.11):
        for dy in (-0.11, 0.11):
            ax.add_patch(Circle((cx + dx * s, cy + dy * s), 0.055 * s, fc=color, ec="none", zorder=z + 2))


def row(c, top, x, y, name, color, label, who, verdict, vcolor):
    """One source: its episodes, fine-tuning the VLA on them, and what that VLA is then worth."""
    sx = x + LBL
    for k in (2, 1):
        c.ax.add_patch(Rectangle((sx + k * SHEET, y + k * SHEET), SW, SH, fc="white", ec=color,
                                 lw=0.5, zorder=3 - k, alpha=0.9))
    sub = c.frame(A / f"median_{name}.jpg", sx, y, SW, SH, CROP, border=color, lw=0.9)
    n = sum(1 for key in SP.files if key.startswith(f"{name}/") and key.endswith("/tcp"))
    i = int(np.argsort([len(SP[f"{name}/{m}/tcp"]) for m in range(n)])[n // 2])
    dotted(sub, SP[f"{name}/{i}/tcp"], SP[f"{name}/K"], SP[f"{name}/T"], CROP, color, size=2.4)
    if name == "human" and (A / "teleop_photo.jpg").exists():   # the operator, inset at the frame's corner
        im = Image.open(A / "teleop_photo.jpg").convert("RGB")
        iw = 0.40
        ih = iw * im.size[1] / im.size[0]
        c.ax.imshow(np.asarray(im), extent=(sx + SW - iw - 0.02, sx + SW - 0.02, y + 0.02, y + 0.02 + ih),
                    zorder=12)
        c.ax.add_patch(Rectangle((sx + SW - iw - 0.02, y + 0.02), iw, ih, fc="none", ec="white", lw=0.7,
                                 zorder=13))
    icon(top, who, sx + 0.012, y + 0.012, color)
    top.text(x + 0.038, y + ROW_H / 2, label, fontsize=4.4, color=color, ha="center", va="center",
             rotation=90, linespacing=1.1)

    ax0, cy = sx + SW + 2 * SHEET + GAP, y + ROW_H / 2
    c.arrow((ax0, cy), (ax0 + ARW, cy), lw=0.8)              # the text stays clear of the arrow
    top.text(ax0 + ARW / 2, cy + 0.165, "fine-tune", fontsize=4.4, color=INK, ha="center", va="center")
    vla_icon(top, ax0 + ARW / 2, cy + 0.075)

    bx = ax0 + ARW + GAP
    c.ax.add_patch(FancyBboxPatch((bx, cy - BH / 2), BW, BH, boxstyle="round,pad=0,rounding_size=0.05",
                                  fc="white", ec=vcolor, lw=0.9, zorder=6))
    top.text(bx + BW / 2, cy + BH / 2 - 0.10, "performance", fontsize=4.4, color=MUTED, ha="center",
             va="center")
    top.plot([bx + 0.12, bx + BW - 0.12], [cy + BH / 2 - 0.155] * 2, color=MUTED, lw=0.35)
    top.text(bx + BW / 2, cy - 0.04, verdict, fontsize=11.5, color=vcolor, ha="center", va="center")
    top.text(bx + BW / 2, cy - BH / 2 + 0.085, "on the new task", fontsize=4.4, color=MUTED,
             ha="center", va="center")


def heading(top, x, w, y, title, lines, size=5.4):
    """A column's heading and the sentence under it."""
    top.text(x + w / 2, y, title, fontsize=size, color=INK, ha="center", va="center", fontweight="bold")
    for k, line in enumerate(lines):
        top.text(x + w / 2, y - 0.105 - 0.078 * k, line, fontsize=4.2, color=MUTED, ha="center",
                 va="center")


def setting(c, top):
    """Column 1: what is being fine-tuned, and on what task."""
    heading(top, C1X, C1W, TOP, "The Setting",
            ("A VLA pretrained on DROID is fine-tuned", "on N episodes of one new task."))

    dw = 0.50                                                # DROID, three frames of it
    dh = dw * 720 / 1280
    dy = 1.76
    for k in range(3):
        im = np.asarray(Image.open(A / f"droid_{k}.jpg").convert("RGB"))
        x0, y0 = C1X + 0.04 + 0.03 * k, dy + 0.03 * (2 - k)
        c.ax.imshow(im, extent=(x0, x0 + dw, y0, y0 + dh), zorder=3 + k)
        c.ax.add_patch(Rectangle((x0, y0), dw, dh, fc="none", ec=INK, lw=0.4, zorder=3.5 + k))
    top.text(C1X + 0.04 + dw / 2 + 0.03, 1.67, "DROID", fontsize=4.4, color=MUTED, ha="center",
             va="center")

    bx, bw, by = C1X + 0.72, 0.70, 1.78                      # what it is pretrained into
    c.ax.add_patch(FancyBboxPatch((bx, by), bw, 0.28, boxstyle="round,pad=0,rounding_size=0.05",
                                  fc=BLUE_FILL, ec=BLUE, lw=0.8, zorder=6))
    vla_icon(top, bx + 0.15, by + 0.14, s=0.17)
    top.text(bx + 0.45, by + 0.14, "pretrained\nVLA", fontsize=4.4, color=BLUE, ha="center", va="center",
             linespacing=1.15)
    c.arrow((C1X + 0.61, by + 0.14), (bx - 0.025, by + 0.14), lw=0.7)

    c.arrow((bx + bw / 2, 1.56), (bx + bw / 2, 1.37), color=BLUE, lw=0.8)
    top.text(bx + bw / 2 - 0.07, 1.465, "fine-tune on", fontsize=4.2, color=INK, ha="right", va="center")

    heading(top, C1X, C1W, 1.17, "The New Task: Hook Toys",
            ("\"bring the toy onto the", "square with the hook\""), size=5.0)

    tw = (C1W - 0.14) / 2                                    # the task, start and end
    th = tw * (HOOK[3] - HOOK[1]) / (HOOK[2] - HOOK[0])
    ty = 0.34
    for k, stem in enumerate(("start", "end")):
        x0 = C1X + 0.03 + k * (tw + 0.08)
        c.frame(A / "domains" / f"hook_{stem}.jpg", x0, ty, tw, th, HOOK, border=INK, lw=0.5)
        top.text(x0 + tw / 2, ty - 0.065, stem, fontsize=4.2, color=MUTED, ha="center", va="center")
    c.arrow((C1X + 0.03 + tw + 0.012, ty + th / 2), (C1X + 0.03 + tw + 0.068, ty + th / 2), lw=0.7)


def main():
    c = Canvas(W, H)
    median = mountain(c.fig, RECT, W, H, elev=14, zaspect=0.52, circles=False)
    top = c.overlay()
    for x in SEP:
        c.ax.plot([x, x], [0.05, H - 0.04], color="#C9C9C9", lw=0.6, zorder=2)

    setting(c, top)

    heading(top, C2X, C2W, TOP, "Why Is Teleoperation Data Better?",
            ("The same VLA, fine-tuned on episodes of one task from two sources.",))
    for y, r in zip((YA, YB), ROWS[:2]):
        row(c, top, C2X, y, *r)

    heading(top, C3X, C3W, TOP, "Hypothesis: Distribution Alignment",
            ("Fine-tuning works when the new motion lies where pretraining does.",))
    top.text(C3X + C3W / 2, MAN_Y + MAN_H + 0.08, "the VLA's pretraining distribution (DROID)",
             fontsize=4.4, color=MUTED, ha="center", va="center")
    for name, col in (("human", HUMAN), ("program", RED), ("aligned", GREEN)):
        top.add_patch(Circle(median(name), 0.026, fc="none", ec=col, lw=0.8, zorder=22))

    c.ax.plot([C3X, C3X + C3W], [1.345, 1.345], color=INK, lw=0.6, zorder=5)
    heading(top, C3X, C3W, 1.27, "Proposal: Align Code Generation",
            ("Rewrite the program so its episodes land back there.",), size=5.0)
    row(c, top, C3X, YB, *ROWS[2])
    top.add_patch(FancyArrowPatch((C3X + LBL + 0.04, YB + ROW_H + 0.02), median("aligned"),
                                  arrowstyle="-|>", connectionstyle="arc3,rad=-0.17", mutation_scale=5,
                                  lw=0.8, color=GREEN, shrinkA=1, shrinkB=5, zorder=25))

    c.fig.savefig(OUT / "teaser_v2.pdf")
    c.fig.savefig(OUT / "teaser_v2.png", dpi=300)


if __name__ == "__main__":
    main()
