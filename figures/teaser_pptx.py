"""Fig. 1 as an editable PowerPoint slide (figures/teaser.pptx), laid out as teaser.py lays out the PDF, at
SCALE times its size: the mountain (with its circles) and each source's episode are pictures rendered
here; the DROID frames are the pictures in assets/; every box, arrow, border and piece of text is a
PowerPoint shape.

    python figures/teaser_pptx.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

import teaser as T
from canvas import A, BLUE, BLUE_FILL, INK, MUTED, OUT

SCALE = 2.0                                  # the slide is the figure at twice its size
PARTS = OUT / "pptx_parts"                  # the pictures the slide is built from
FONT = "Noto Sans Mono"


def rgb(color):
    r, g, b = (int(round(255 * v)) for v in to_rgb(color))
    return RGBColor(r, g, b)


class Slide:
    """A slide drawn on in the figure's inches, y up from the bottom as in teaser.py."""

    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(T.W * SCALE), Inches(T.H * SCALE)
        self.s = self.prs.slides.add_slide(self.prs.slide_layouts[6])

    def at(self, x, y_top):
        return Inches(x * SCALE), Inches((T.H - y_top) * SCALE)

    def picture(self, path, x, y, w, h):
        left, top = self.at(x, y + h)
        return self.s.shapes.add_picture(str(path), left, top, Inches(w * SCALE), Inches(h * SCALE))

    def rect(self, x, y, w, h, fill=None, line=INK, lw=0.6):
        left, top = self.at(x, y + h)
        shape = self.s.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, Inches(w * SCALE), Inches(h * SCALE))
        if fill is None:
            shape.fill.background()
        else:
            shape.fill.solid(); shape.fill.fore_color.rgb = rgb(fill)
        shape.line.color.rgb = rgb(line); shape.line.width = Pt(lw * SCALE)
        shape.shadow.inherit = False
        return shape

    def text(self, x, y, s, size, color=INK, align="center", bold=False, w=None, h=0.14, shape=None):
        """Text centred vertically on y; across [x - w/2, x + w/2] (centre), or from x (left)."""
        if shape is None:
            w = w or 1.6
            x0 = x - w / 2 if align == "center" else x
            left, top = self.at(x0, y + h / 2)
            shape = self.s.shapes.add_textbox(left, top, Inches(w * SCALE), Inches(h * SCALE))
        tf = shape.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.word_wrap = False
        runs = s if isinstance(s, list) else [(s, color)]
        lines = [[]]
        for piece, col in runs:
            for k, part in enumerate(piece.split("\n")):
                if k:
                    lines.append([])
                lines[-1].append((part, col))
        for k, line in enumerate(lines):
            p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER if align == "center" else PP_ALIGN.LEFT
            for part, col in line:
                r = p.add_run(); r.text = part
                r.font.name, r.font.size, r.font.bold = FONT, Pt(size * SCALE), bold
                r.font.color.rgb = rgb(col)
        return shape

    def arrow(self, p0, p1, color=INK, lw=0.7):
        (x0, y0), (x1, y1) = self.at(*p0), self.at(*p1)
        line = self.s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x0, y0, x1, y1)
        line.line.color.rgb = rgb(color); line.line.width = Pt(lw * SCALE)
        tail = line.line._get_or_add_ln().makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
        line.line._get_or_add_ln().append(tail)


def render_parts():
    """The mountain (with its circles) on a transparent background, and each source's episode."""
    PARTS.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(T.W, T.H), dpi=400)
    T.mountain(fig, T.RECT, T.W, T.H)
    fig.savefig(PARTS / "mountain_full.png", transparent=True)
    plt.close(fig)
    full = Image.open(PARTS / "mountain_full.png")
    box = full.getbbox()                           # the mountain's own extent, in pixels
    full.crop(box).save(PARTS / "mountain.png")
    px = full.size[0] / T.W
    extent = (box[0] / px, T.H - box[3] / px, (box[2] - box[0]) / px, (box[3] - box[1]) / px)
    for name, color, *_ in T.SOURCES:
        fig = plt.figure(figsize=(T.FW, T.FH), dpi=500)
        sub = fig.add_axes([0, 0, 1, 1])
        sub.imshow(Image.open(A / f"median_{name}.jpg").convert("RGB").crop(T.CROP)); sub.axis("off")
        T.episode(sub, name, color)
        fig.savefig(PARTS / f"episode_{name}.png")
        plt.close(fig)
    return extent


def main():
    mx, my, mw, mh = render_parts()
    sl = Slide()
    sl.picture(PARTS / "mountain.png", mx, my, mw, mh)

    # given: a pretrained model, a new task
    for k in range(3):
        x0, y0 = 0.04 + 0.05 * k, T.TOPY + 0.06 - 0.045 * k
        sl.picture(A / f"droid_{k}.jpg", x0, y0, 0.58, 0.326)
        sl.rect(x0, y0, 0.58, 0.326, line=INK, lw=0.5)
    sl.text(0.04, T.TOPY + 0.47, "pretraining data (DROID)", 5.0, MUTED, align="left", w=1.6)
    sl.arrow((0.76, T.TOPY + 0.20), (0.88, T.TOPY + 0.20))
    box = sl.rect(0.90, T.TOPY + 0.04, 0.56, 0.32, fill=BLUE_FILL, line=BLUE, lw=0.9)
    sl.text(0, 0, "pretrained\nmodel", 5.4, BLUE, shape=box)
    sl.arrow((1.48, T.TOPY + 0.20), (2.68, T.TOPY + 0.20), color=BLUE, lw=0.9)
    sl.text(2.08, T.TOPY + 0.29, "fine-tune on N episodes", 4.8, w=1.2)
    sl.text(2.08, T.TOPY + 0.11, "of a new task", 4.8, w=1.2)
    box = sl.rect(2.70, T.TOPY + 0.04, 0.66, 0.32, fill="#8EA0FF", line=BLUE, lw=0.9)
    sl.text(0, 0, "model for\nthe new task", 5.2, "white", shape=box)
    sl.text(T.W / 2, T.TOPY - 0.09, "Which data? Its motion should lie in the pretraining distribution:", 5.0,
            bold=True, w=T.W)

    # one real-world episode of each source
    for k, (name, color, label, tag) in enumerate(T.SOURCES):
        fx = T.panel_x(k)
        sl.picture(PARTS / f"episode_{name}.png", fx, T.FY, T.FW, T.FH)
        sl.rect(fx, T.FY, T.FW, T.FH, line=color, lw=1.1)
        sl.text(fx + T.FW / 2, T.FY + T.FH + 0.17, label, 5.8, color, w=T.FW + 0.05)
        sl.text(fx + T.FW / 2, T.FY + T.FH + 0.065, list(tag) + [(" distribution", INK)], 4.8, w=T.FW + 0.05)
    sl.prs.save(OUT / "teaser.pptx")
    print("wrote", OUT / "teaser.pptx")


if __name__ == "__main__":
    main()
