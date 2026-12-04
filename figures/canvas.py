"""What the figures share: the style (monospace, the colours) and a
canvas in inches with the few things drawn on it (boxes, arrows, text, image frames, dotted gripper
paths)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv, to_rgb
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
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
FRAME, FRAME_LW = "#4A4A4A", 0.6             # every image's frame
RADIUS = 0.025                               # its corners, inches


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

    def arrow(self, p0, p1, color=INK, lw=0.7, scale=6, z=8):
        self.ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=scale, lw=lw, color=color,
                                          zorder=z, shrinkA=0, shrinkB=0))

    def box(self, x, y, w, h, fc, ec, lw=1.0, z=3, round=False, ls="-"):  # pylint: disable=redefined-builtin
        style = f"round,pad=0,rounding_size={RADIUS}" if round else "square,pad=0"
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

    def text(self, x, y, s, **kw):
        self.ax.text(x, y, s, **({"ha": "center", "va": "center", "fontsize": 6.5, "color": INK,
                                  "zorder": 9} | kw))

    def disk(self, x, y, w, h, fc, ec, z):
        self.ax.add_patch(Ellipse((x, y), w, h, fc=fc, ec=ec, lw=0.8, zorder=z))

    def model(self, x, y, w, h, label, fontsize=5.2):
        """A robot foundation model, as DATAFARM draws its VLA: a rounded blue box with rows of tokens above
        and below a bar that carries the label (two lines); a tall box gets two rows each side."""
        self.box(x, y, w, h, BLUE_FILL, BLUE, round=True)
        n, pw, ph, m = 4, 0.07, 0.04, 0.07
        gx = (w - 2 * m) / n
        rows = [y + 0.07, y + h - 0.07] if h < 0.9 else [y + 0.07, y + 0.07 + (h - 0.14) / 3, y + h - 0.07 - (h - 0.14) / 3, y + h - 0.07]
        for k in range(n):
            px = x + m + gx * (k + 0.5)
            self.ax.plot([px] * 2, [rows[0], rows[-1]], color=BLUE, lw=0.35, alpha=0.5, zorder=3.5)
            for py in rows:
                self.ax.add_patch(FancyBboxPatch((px - pw / 2, py - ph / 2), pw, ph,
                                                 boxstyle="round,pad=0,rounding_size=0.02", fc="#DCE2FF", ec=BLUE,
                                                 lw=0.5, zorder=4))
        bh = 0.21
        self.ax.add_patch(FancyBboxPatch((x + m, y + h / 2 - bh / 2), w - 2 * m, bh,
                                         boxstyle="round,pad=0,rounding_size=0.02", fc="white", ec="none", zorder=4))
        self.text(x + w / 2, y + h / 2, label, color=BLUE, fontsize=fontsize, linespacing=1.05)

    @staticmethod
    def bell(ax, x0, w, y0, h, centre, color, ls="-", fill=True, lw=0.7):
        """A bell curve in a strip x0..x0+w, y0..y0+h, its peak at the strip's fraction ``centre``."""
        t = np.linspace(-2.3, 2.3, 80)
        px = x0 + w * centre + t / 2.6 * w * 0.30
        py = y0 + np.exp(-t ** 2 / 2) * h
        if fill:
            ax.fill_between(px, y0, py, color=color, alpha=0.22, lw=0, zorder=3)
        ax.plot(px, py, color=color, lw=lw, ls=ls, zorder=4, solid_capstyle="round")

    def distribution(self, x, y, w, h, label, fontsize=4.4):
        """A motion distribution, the feature read off the pretraining data: a rounded green box with a
        filled bell curve over its label."""
        self.box(x, y, w, h, "#E9F8EE", GREEN, lw=0.8, round=True)
        self.bell(self.ax, x, w, y + h * 0.34, h * 0.50, 0.5, GREEN)
        self.text(x + w / 2, y + h * 0.17, label, color=GREEN, fontsize=fontsize)

    def separator(self, x, y0, y1):
        """A dashed vertical rule between a figure's stages."""
        self.ax.plot([x, x], [y0, y1], color="#B5B5B5", lw=0.6, ls=(0, (2.5, 2)), zorder=1)

    def frame(self, path, x, y, w, h, crop, z=4):
        """An image's crop at (x, y), w by h inches, in the frame style every image has (rounded, FRAME);
        returns its axes (pixel coordinates of the crop) to draw on."""
        im = Image.open(path).convert("RGB").crop(crop)
        sub = self.fig.add_axes([x / self.W, y / self.H, w / self.W, h / self.H])
        art = sub.imshow(np.asarray(im)); sub.axis("off"); sub.set_zorder(z)
        cw, ch = crop[2] - crop[0], crop[3] - crop[1]
        art.set_clip_path(FancyBboxPatch((-0.5, -0.5), cw, ch, boxstyle=f"round,pad=0,rounding_size={RADIUS * cw / w}",
                                         transform=sub.transData))
        self.outline(x, y, w, h)
        return sub

    def image(self, path, x, y, w, h, z=4):
        """An image at (x, y), w by h inches on the canvas itself, in the same frame style."""
        art = self.ax.imshow(np.asarray(Image.open(path).convert("RGB")), extent=(x, x + w, y, y + h), zorder=z)
        art.set_clip_path(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={RADIUS}",
                                         transform=self.ax.transData))
        self.outline(x, y, w, h, z + 0.5)

    def badge(self, path, x, y, w, backing=True):
        """A small transparent picture (an emoji, assets/emoji_*.png) at (x, y), w inches wide, over
        everything (on an overlay axes, so over image frames too), on a white rounded backing if asked."""
        im = Image.open(path).convert("RGBA")
        h = w * im.size[1] / im.size[0]
        top = self.overlay()
        if backing:
            top.add_patch(FancyBboxPatch((x - 0.02, y - 0.02), w + 0.04, h + 0.04,
                                         boxstyle=f"round,pad=0,rounding_size={RADIUS / 2}", fc="white", ec="none",
                                         alpha=0.85))
        top.imshow(np.asarray(im), extent=(x, x + w, y, y + h), zorder=2, interpolation="lanczos")
        top.set_xlim(0, self.W); top.set_ylim(0, self.H)
        return h

    def outline(self, x, y, w, h, z=10):
        """The frame every image has: rounded, FRAME's colour and width."""
        self.box(x, y, w, h, "none", FRAME, lw=FRAME_LW, z=z, round=True)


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

