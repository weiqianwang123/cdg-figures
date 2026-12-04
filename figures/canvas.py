"""What the figures share: the style (monospace, the colours) and a
canvas in inches with the few things drawn on it (boxes, arrows, text, image frames, gripper paths dotted
or as lines)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv, to_rgb
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "assets"                         # the data the figures are drawn from
OUT = ROOT / "out"                          # the figures, as the paper includes them
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Noto Sans Mono", "font.size": 6.5})
INK, MUTED = "#2B2B2B", "#6B6B6B"
ORANGE, ORANGE_FILL = "#F0901E", "#FDEBD5"
GREEN, GREEN_FILL = "#2FA84F", "#B8EFC6"
BLUE, BLUE_FILL = "#3D5AFE", "#B3BEFF"
RED, RED_FILL = "#E0433A", "#F9C9C6"
HUMAN = "#2F6DB5"


class Canvas:
    """A figure W by H inches, drawn on in inches."""

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.fig = plt.figure(figsize=(W, H), dpi=300)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W); self.ax.set_ylim(0, H); self.ax.axis("off")

    def overlay(self):
        """An axes over everything else, in inches, for labels that must stay on top."""
        top = self.fig.add_axes([0, 0, 1, 1])
        top.set_xlim(0, self.W); top.set_ylim(0, self.H); top.axis("off")
        top.set_zorder(20); top.patch.set_alpha(0)
        return top

    def arrow(self, p0, p1, color=INK, lw=0.7, scale=6):
        self.ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=scale, lw=lw, color=color,
                                          zorder=8, shrinkA=0, shrinkB=0))

    def box(self, x, y, w, h, fc, ec, lw=1.0, z=3):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=fc, ec=ec, lw=lw, zorder=z))

    def text(self, x, y, s, **kw):
        self.ax.text(x, y, s, **({"ha": "center", "va": "center", "fontsize": 6.5, "color": INK,
                                  "zorder": 9} | kw))

    def disk(self, x, y, w, h, fc, ec, z):
        self.ax.add_patch(Ellipse((x, y), w, h, fc=fc, ec=ec, lw=0.8, zorder=z))

    def frame(self, path, x, y, w, h, crop, border=INK, lw=0.6, z=4):
        im = Image.open(path).convert("RGB").crop(crop)
        sub = self.fig.add_axes([x / self.W, y / self.H, w / self.W, h / self.H])
        sub.imshow(np.asarray(im)); sub.axis("off"); sub.set_zorder(z)
        self.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=border, lw=lw, zorder=10))
        return sub


def bright(color, value=0.93):
    """The colour at least this bright (HSV value), its hue and saturation kept."""
    h, sat, v = rgb_to_hsv(to_rgb(color))
    return hsv_to_rgb((h, sat, max(v, value)))


def dotted(sub, tcp, K, T, crop, color, every=6, size=3.0):
    """A gripper path over a camera frame, a dot every ``every`` control steps over a faint line of the path,
    in a bright version of the colour, pale to full with time: evenly spaced dots along straight segments
    are a constant speed. Smoothed over ~0.1 s, which removes only the camera-frame jitter."""
    Ti = np.linalg.inv(T)
    c = tcp @ Ti[:3, :3].T + Ti[:3, 3]
    uv = c @ K.T
    u = gaussian_filter1d(uv[:, 0] / uv[:, 2] - crop[0], 1.5)
    v = gaussian_filter1d(uv[:, 1] / uv[:, 2] - crop[1], 1.5)
    rgb = bright(color)

    def ramp(n):
        t = np.linspace(0, 1, n)[:, None]
        return (1 - t) * (0.45 * rgb + 0.55) + t * rgb

    pts = np.c_[u, v][:, None]
    seg = np.concatenate([pts[:-1], pts[1:]], 1)
    sub.add_collection(LineCollection(seg, colors=ramp(len(seg)), lw=0.6, alpha=0.6, capstyle="round", zorder=2))
    i = np.arange(0, len(u), every)
    sub.scatter(u[i], v[i], s=size, c=ramp(len(i)), lw=0, zorder=3)
    sub.set_xlim(0, crop[2] - crop[0]); sub.set_ylim(crop[3] - crop[1], 0)


def lines(sub, paths, K, T, crop, color, lw=0.45, alpha=0.5):
    """Many gripper paths over one camera frame, each a thin line in a bright version of the colour."""
    Ti = np.linalg.inv(T)
    rgb = bright(color)
    for tcp in paths:
        c = tcp @ Ti[:3, :3].T + Ti[:3, 3]
        uv = c @ K.T
        u = gaussian_filter1d(uv[:, 0] / uv[:, 2] - crop[0], 1.5)
        v = gaussian_filter1d(uv[:, 1] / uv[:, 2] - crop[1], 1.5)
        sub.plot(u, v, color=rgb, lw=lw, alpha=alpha, zorder=2)
    sub.set_xlim(0, crop[2] - crop[0]); sub.set_ylim(crop[3] - crop[1], 0)
