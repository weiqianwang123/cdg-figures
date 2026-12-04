"""What the figures share: the style (monospace, the colours) and a
canvas in inches with the few things drawn on it (boxes, arrows, text, image frames, dotted gripper
paths), which it records, so that export_pptx can write the figure as an editable slide."""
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
# The palette: simplifiedsciencepublishing.com's accessible "qualitative" six (dark blue, red, teal, purple,
# gold, gray) with its divergent medium blue, the fills each colour at 18% over white.
INK, MUTED = "#262626", "#595959"


def tint(color, share=0.18):
    """A colour at ``share`` over white, a fill for a box in that colour."""
    r, g, b = to_rgb(color)
    return "#%02x%02x%02x" % tuple(int(round(255 * (share * v + 1 - share))) for v in (r, g, b))


HUMAN = "#082a54"                            # human teleoperation
RED, RED_FILL = "#e02b35", tint("#e02b35")   # the program
TEAL, TEAL_FILL = "#59a89c", tint("#59a89c") # the aligned program, the objective, the pretraining distribution
PURPLE, PURPLE_FILL = "#a559aa", tint("#a559aa")   # the coding agent
BLUE, BLUE_FILL = "#2066a8", tint("#2066a8")       # the model
GOLD, GOLD_FILL = "#c99a2e", "#f8e6b4"             # the actions
FRAME, FRAME_LW = "#4A4A4A", 0.6             # every image's frame
RADIUS = 0.025                               # its corners, inches


class Canvas:
    """A figure W by H inches, drawn on in inches."""

    def __init__(self, W, H):
        self.items = []                     # every primitive drawn, for export_pptx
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
        self.items.append(("arrow", z, p0, p1, color, lw))

    def box(self, x, y, w, h, fc, ec, lw=1.0, z=3, round=False, ls="-"):  # pylint: disable=redefined-builtin
        style = f"round,pad=0,rounding_size={RADIUS}" if round else "square,pad=0"
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
        self.items.append(("box", z, x, y, w, h, fc, ec, lw, round))

    def text(self, x, y, s, **kw):
        kw = {"ha": "center", "va": "center", "fontsize": 6.5, "color": INK, "zorder": 9} | kw
        self.ax.text(x, y, s, **kw)
        self.items.append(("text", kw["zorder"], x, y, s, kw))

    def overlay_text(self, x, y, s, **kw):
        """Text on an overlay axes, so over image frames too (the sub-axes sit above the canvas)."""
        kw = {"ha": "center", "va": "center", "fontsize": 6.5, "color": INK} | kw
        self.overlay().text(x, y, s, **kw)
        self.items.append(("text", 20, x, y, s, kw | {"zorder": 20}))

    def raster(self, x, y, w, h, z=3):
        """A region drawn with matplotlib's own primitives (curves, plots): export_pptx pictures it."""
        self.items.append(("raster", z, x, y, w, h))

    def disk(self, x, y, w, h, fc, ec, z):
        self.ax.add_patch(Ellipse((x, y), w, h, fc=fc, ec=ec, lw=0.8, zorder=z))
        self.items.append(("disk", z, x, y, w, h, fc, ec))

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
                                                 boxstyle="round,pad=0,rounding_size=0.02", fc=BLUE_FILL, ec=BLUE,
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
        """A motion distribution, the feature read off the pretraining data: a rounded teal box with a
        filled bell curve over its label."""
        self.box(x, y, w, h, TEAL_FILL, TEAL, lw=0.8, round=True)
        self.bell(self.ax, x, w, y + h * 0.34, h * 0.50, 0.5, TEAL)
        self.raster(x + 0.03, y + h * 0.30, w - 0.06, h * 0.60)
        self.text(x + w / 2, y + h * 0.17, label, color=TEAL, fontsize=fontsize)

    def separator(self, x, y0, y1):
        """A dashed vertical rule between a figure's stages."""
        self.ax.plot([x, x], [y0, y1], color="#B5B5B5", lw=0.6, ls=(0, (2.5, 2)), zorder=1)
        self.items.append(("separator", 1, x, y0, y1))

    def frame(self, path, x, y, w, h, crop, z=4):
        """An image's crop at (x, y), w by h inches, in the frame style every image has (rounded, FRAME);
        returns its axes (pixel coordinates of the crop) to draw on."""
        im = Image.open(path).convert("RGB").crop(crop)
        sub = self.fig.add_axes([x / self.W, y / self.H, w / self.W, h / self.H])
        art = sub.imshow(np.asarray(im)); sub.axis("off"); sub.set_zorder(z)
        cw, ch = crop[2] - crop[0], crop[3] - crop[1]
        art.set_clip_path(FancyBboxPatch((-0.5, -0.5), cw, ch, boxstyle=f"round,pad=0,rounding_size={RADIUS * cw / w}",
                                         transform=sub.transData))
        self.items.append(("raster", z, x, y, w, h))
        self.outline(x, y, w, h)
        return sub

    def image(self, path, x, y, w, h, z=4):
        """An image at (x, y), w by h inches on the canvas itself, in the same frame style."""
        art = self.ax.imshow(np.asarray(Image.open(path).convert("RGB")), extent=(x, x + w, y, y + h), zorder=z)
        art.set_clip_path(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={RADIUS}",
                                         transform=self.ax.transData))
        self.items.append(("raster", z, x, y, w, h))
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
        self.items.append(("raster", 14, x - 0.02, y - 0.02, w + 0.04, h + 0.04))
        return h

    def outline(self, x, y, w, h, z=10):
        """The frame every image has: rounded, FRAME's colour and width."""
        self.box(x, y, w, h, "none", FRAME, lw=FRAME_LW, z=z, round=True)


    def export_pptx(self, path, scale=2.0, dpi=600):
        """The figure as an editable PowerPoint slide at ``scale`` times its size: every box, arrow, disk, rule
        and piece of text a shape; image frames and the regions drawn with matplotlib's own primitives
        (registered with raster) pictures, cut from a render of the figure with the shapes hidden."""
        import io
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.enum.dml import MSO_LINE
        from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
        from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
        from pptx.oxml.ns import qn
        from pptx.util import Inches, Pt

        def rgb(color):
            return RGBColor(*(int(round(255 * v)) for v in to_rgb(color)))

        hidden = [a for a in self.ax.get_children() if isinstance(a, (FancyBboxPatch, Ellipse, FancyArrowPatch))
                  or a.__class__.__name__ == "Text"]
        hidden += [ax for ax in self.fig.axes if ax is not self.ax and ax.get_zorder() >= 20]   # overlays
        hidden += [a for a in self.ax.get_children() if a.__class__.__name__ == "Line2D"
                   and a.get_linestyle() != "-" and len(a.get_xdata()) == 2]                   # the rules
        for a in hidden:
            a.set_visible(False)
        buf = io.BytesIO()
        self.fig.savefig(buf, dpi=dpi, format="png")
        for a in hidden:
            a.set_visible(True)
        render = Image.open(buf).convert("RGB")
        px = render.size[0] / self.W

        prs = Presentation()
        prs.slide_width, prs.slide_height = Inches(self.W * scale), Inches(self.H * scale)
        slide = prs.slides.add_slide(prs.slide_layouts[6])

        def at(x, y_top):
            return Inches(x * scale), Inches((self.H - y_top) * scale)

        for item in sorted(self.items, key=lambda it: it[1]):
            kind = item[0]
            if kind == "raster":
                _, _, x, y, w, h = item
                crop = render.crop((int(x * px), int((self.H - y - h) * px), int((x + w) * px),
                                    int((self.H - y) * px)))
                part = io.BytesIO(); crop.save(part, format="png"); part.seek(0)
                left, top = at(x, y + h)
                slide.shapes.add_picture(part, left, top, Inches(w * scale), Inches(h * scale))
            elif kind in ("box", "disk"):
                if kind == "box":
                    _, _, x, y, w, h, fc, ec, lw, rounded = item
                    left, top = at(x, y + h)
                    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                                   left, top, Inches(w * scale), Inches(h * scale))
                    if rounded:
                        shape.adjustments[0] = min(0.5, RADIUS / min(w, h))
                else:
                    _, _, x, y, w, h, fc, ec = item
                    lw = 0.8
                    left, top = at(x - w / 2, y + h / 2)
                    shape = slide.shapes.add_shape(MSO_SHAPE.OVAL, left, top, Inches(w * scale), Inches(h * scale))
                shape.shadow.inherit = False
                if fc in (None, "none"):
                    shape.fill.background()
                else:
                    shape.fill.solid(); shape.fill.fore_color.rgb = rgb(fc)
                if ec in (None, "none") or lw == 0:
                    shape.line.fill.background()
                else:
                    shape.line.color.rgb = rgb(ec); shape.line.width = Pt(lw * scale)
            elif kind == "arrow":
                _, _, p0, p1, color, lw = item
                (x0, y0), (x1, y1) = at(*p0), at(*p1)
                line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x0, y0, x1, y1)
                line.line.color.rgb = rgb(color); line.line.width = Pt(lw * scale)
                ln = line.line._get_or_add_ln()
                ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
            elif kind == "separator":
                _, _, x, y0, y1 = item
                (xa, ya), (xb, yb) = at(x, y1), at(x, y0)
                line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, xa, ya, xb, yb)
                line.line.color.rgb = rgb("#B5B5B5"); line.line.width = Pt(0.6 * scale)
                line.line.dash_style = MSO_LINE.DASH
            elif kind == "text":
                _, _, x, y, s_, kw = item
                s_ = s_.replace(r"$\times$", "\u00d7").replace(r"$\checkmark$", "\u2713")
                lines = s_.split("\n")
                size = kw.get("fontsize", 6.5)
                spacing = kw.get("linespacing", 1.2)
                w = max(len(line) for line in lines) * size * 0.62 / 72 + 0.06
                h = len(lines) * size * spacing * 1.15 / 72 + 0.02
                ha, va = kw.get("ha", "center"), kw.get("va", "center")
                x0 = {"center": x - w / 2, "left": x, "right": x - w}[ha]
                y0 = {"center": y - h / 2, "bottom": y, "top": y - h, "baseline": y - 0.02}[va]
                left, top = at(x0, y0 + h)
                box = slide.shapes.add_textbox(left, top, Inches(w * scale), Inches(h * scale))
                tf = box.text_frame
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
                tf.vertical_anchor = MSO_ANCHOR.MIDDLE; tf.word_wrap = False
                if "bbox" in kw:
                    box.fill.solid(); box.fill.fore_color.rgb = rgb(kw["bbox"].get("fc", "white"))
                    if kw["bbox"].get("ec", "none") != "none":
                        box.line.color.rgb = rgb(kw["bbox"]["ec"]); box.line.width = Pt(0.6 * scale)
                align = {"center": PP_ALIGN.CENTER, "left": PP_ALIGN.LEFT, "right": PP_ALIGN.RIGHT}[
                    kw.get("multialignment", ha)]
                for k, line in enumerate(lines):
                    par = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                    par.alignment = align
                    run = par.add_run(); run.text = line
                    run.font.name, run.font.size = "Noto Sans Mono", Pt(size * scale)
                    run.font.bold = kw.get("fontweight") == "bold"
                    run.font.italic = kw.get("style") == "italic"
                    run.font.color.rgb = rgb(kw.get("color", INK))
        prs.save(path)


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

