"""Fig. 3, the domains, one column, the domains two by two: each domain's start and end (small) and a middle
moment (large) of one episode.
Turn mug: the aligned program's episode cdg_turn_mug_right_side_up_100002
(outputs/collections/abc_turn_mug_mug8_codex_both_stats_v1_c60), replayed from its seed and actions
and rendered with ABC's Blender/Cycles renderer (front camera; frames 0, 280, 491). Pour: the first
of outputs/abc_pour_human100, rendered the same way (close camera; frames 0, 300, 630). Hook toys:
the aligned program's re-collected 15 Hz data (collections/hook_toys_v2_program_codex_both_stats_1201_15hz,
2026-12-02_22-13-04; exterior camera). Pack toys: the aligned program's collection
(pack_toys_datafarm_program_codex_both_stats; exterior camera).

    python figures/domains.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "assets" / "domains"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Noto Sans Mono", "font.size": 5.6})   # as Fig. 1
INK, MUTED = "#2B2B2B", "#6B6B6B"

# name, setting, instruction, file stem, crop (fractions x0, y0, x1, y1) shared by the three frames
DOMAINS = [
    ("turn mug", "ABC-Sim, bimanual YAM", "turn the mug right side up", "mug", (0.12, 0.18, 0.92, 0.84)),
    ("pour beads", "ABC-Sim, bimanual YAM", "pour the beads into the mug", "pour", (0.0, 0.0, 1.0, 0.89)),
    ("hook toys", "real Franka, DROID setup", "bring the toy onto the square with the hook", "hook",
     (0.10, 0.12, 0.92, 1.0)),
    ("pack toys", "real Franka, DROID setup", "pack the toys onto the wooden tray", "pack",
     (0.14, 0.12, 0.96, 1.0)),
]
W, M, GAP, CGAP, ASPECT = 3.4, 0.01, 0.025, 0.08, 1.5
CW = (W - 2 * M - CGAP) / 2                    # a domain's width
SW = (CW - GAP - ASPECT * GAP) / 3             # start and end, stacked on the left
SH = SW / ASPECT
BW = CW - SW - GAP                             # the middle, large, on the right
BH = BW / ASPECT                               # = 2 SH + GAP
LABEL = 0.26
H = 2 * (LABEL + BH) + 0.06
fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def crop(name, box, aspect=ASPECT):
    im = Image.open(A / name).convert("RGB")
    w, h = im.size
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    cw, ch = x1 - x0, y1 - y0                       # trim the longer side to the aspect
    if cw / ch > aspect:
        x0 += (cw - ch * aspect) / 2; x1 = x0 + ch * aspect
    else:
        y0 += (ch - cw / aspect) / 2; y1 = y0 + cw / aspect
    return np.asarray(im.crop((int(x0), int(y0), int(x1), int(y1))))


def tile(key, box, stem, x, y, w, h, label):
    ax.imshow(crop(f"{stem}_{key}.jpg", box), extent=(x, x + w, y, y + h), interpolation="lanczos")
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=INK, lw=0.6))
    small = w < 0.8
    ax.text(x + 0.02, y + h - 0.02, label, ha="left", va="top", fontsize=3.6 if small else 4.4,
            color="white", bbox=dict(boxstyle="square,pad=0.08" if small else "square,pad=0.12", fc=INK,
                                     ec="none", alpha=0.7))


for r, (name, setting, instruction, stem, box) in enumerate(DOMAINS):
    row, col = divmod(r, 2)
    x0 = M + col * (CW + CGAP)
    top = H - 0.02 - row * (LABEL + BH + 0.03)
    ax.text(x0, top - 0.07, f"{chr(97 + r)}) {name}", ha="left", va="center", fontsize=6.0, color=INK)
    ax.text(x0 + CW, top - 0.07, setting.split(",")[0], ha="right", va="center", fontsize=4.8, color=MUTED)
    ax.text(x0, top - 0.18, f'"{instruction}"', ha="left", va="center", fontsize=4.3, color=MUTED)
    y = top - LABEL - BH
    tile("start", box, stem, x0, y + SH + GAP, SW, SH, "start")
    tile("end", box, stem, x0, y, SW, SH, "end")
    tile("key", box, stem, x0 + SW + GAP, y, BW, BH, "middle")
fig.savefig(OUT / "domains.pdf")
fig.savefig(OUT / "domains.png", dpi=220)
