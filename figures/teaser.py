"""Fig. 1, one column, after the left panel of DATAFARM's teaser: a pretrained robot foundation model (its
pretraining data, DROID: three frames of cadene/droid_1.0.1) is fine-tuned on N episodes of a new task;
which data? The motion distribution of the pretraining data (DROID's windows, the density surface over
the plane make_assets.py's vectors span: the program windows' mean offset from the pretraining mean, and the
pretraining windows' main direction of variation across it), with the windows of hook toys' real-world
data from three sources on it (only the points the surface does not hide from this view, each source
circled at its median); below, one real-world episode of each (its median-length one, over its first
frame, a dot every six control steps), with what it costs and where it lies. A photo of the operator,
assets/teleop_photo.jpg, is inset in the human episode once it exists.

    python figures/teaser.py

The layout (in inches) is shared with teaser_pptx.py, which writes the same figure as an editable
PowerPoint slide: the mountain and the episodes as pictures, everything else as shapes and text.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import proj3d
from PIL import Image
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde

from canvas import A, BLUE, BLUE_FILL, GREEN, HUMAN, INK, MUTED, OUT, RED, Canvas, dotted

W, H = 3.4, 3.26
RECT = (-1.25, 0.66, 5.90, 2.97)            # the surface's axes
TOPY = H - 0.54                             # the top row's boxes, bottom
CROP = (400, 190, 1000, 720)                # of the 1280x720 exterior camera
GAP = 0.06
FW = (W - 0.04 - 2 * GAP) / 3
FH = FW * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0])
FY = 0.02
SOURCES = (("human", HUMAN, "human teleop.", (("expensive", RED), (", ", INK), ("in", GREEN))),
           ("program", RED, "program", (("cheap", GREEN), (", ", INK), ("off", RED))),
           ("aligned", GREEN, "aligned program", (("cheap", GREEN), (", ", INK), ("in", GREEN))))
SP = np.load(A / "space.npz")


def panel_x(k):
    return 0.02 + k * (FW + GAP)


def mountain(fig, rect, w, h, circles=True, elev=28, zaspect=1.15):
    """The density surface with the sources' windows on it, in an axes at ``rect`` (inches, on a figure
    ``w`` by ``h``); returns a function from a source to its median's position on the figure (inches).
    ``elev`` is the camera's elevation and ``zaspect`` the surface's height against the plane it sits on:
    lower either one to flatten it."""
    pre = SP["pre/v"]; mu = pre.mean(0)
    e1 = SP["program/v"].mean(0) - mu; e1 /= np.linalg.norm(e1)
    c0 = pre - mu
    e2 = np.linalg.svd(c0 - np.outer(c0 @ e1, e1), full_matrices=False)[2][0]
    P = {n: np.stack([(SP[f"{n}/v"] - mu) @ e1, (SP[f"{n}/v"] - mu) @ e2], 1)
         for n in ("pre", "human", "program", "aligned")}
    kde = gaussian_kde(P["pre"].T, bw_method=0.55)
    XL, YL = (-1.1, 2.4), (-1.3, 1.3)
    GX, GY = np.meshgrid(np.linspace(*XL, 140), np.linspace(*YL, 104))
    GZ = kde(np.vstack([GX.ravel(), GY.ravel()])).reshape(GX.shape)
    ZMAX = GZ.max(); GZ /= ZMAX
    ax3 = fig.add_axes([rect[0] / w, rect[1] / h, rect[2] / w, rect[3] / h], projection="3d")
    ax3.computed_zorder = False
    ax3.set_proj_type("persp", focal_length=0.9)
    ax3.view_init(elev=elev, azim=-75)
    relief = LinearSegmentedColormap.from_list("relief", ["#F6F8FC", "#D6E2F2", "#A8C0E2", "#6F92C4"])
    shade = LightSource(azdeg=235, altdeg=38).shade(GZ, cmap=relief, vert_exag=0.5, blend_mode="soft")
    ax3.contour(GX, GY, GZ, levels=[0.08, 0.3, 0.55, 0.8], zdir="z", offset=0, colors="#CBD7E8",
                linewidths=0.45, zorder=0)
    ax3.plot_surface(GX, GY, GZ, rstride=1, cstride=1, facecolors=shade, linewidth=0, antialiased=True,
                     shade=False, alpha=0.97, zorder=1)
    ax3.plot_wireframe(GX, GY, GZ, rstride=7, cstride=7, color="white", linewidth=0.3, alpha=0.75, zorder=2)
    ax3.set_xlim(*XL); ax3.set_ylim(*YL); ax3.set_zlim(0, 1.05)
    ax3.set_box_aspect((XL[1] - XL[0], YL[1] - YL[0], zaspect), zoom=1.0)
    M = ax3.get_proj()
    sx, sy, sz = proj3d.proj_transform(GX.ravel(), GY.ravel(), GZ.ravel(), M)
    tree = cKDTree(np.column_stack([sx, sy]))
    reach = 1.2 * float(np.median(np.hypot(np.diff(sx.reshape(GX.shape), axis=1),
                                            np.diff(sy.reshape(GX.shape), axis=1))))

    def visible(p, z):
        """Whether no part of the surface nearer the eye projects onto each point."""
        px, py, pz = proj3d.proj_transform(p[:, 0], p[:, 1], z, M)
        near = tree.query_ball_point(np.column_stack([px, py]), reach)
        return np.array([not any(sz[j] < d - 0.004 for j in idx) for idx, d in zip(near, pz)], bool)

    rng = np.random.default_rng(0)
    for name, color, size, n in (("pre", "#7D8BA3", 0.9, 160), ("human", HUMAN, 2.2, 160),
                                 ("program", RED, 2.2, 200), ("aligned", GREEN, 2.6, 104)):
        p = P[name][rng.choice(len(P[name]), min(n, len(P[name])), replace=False)]
        p = p[(p[:, 0] > XL[0]) & (p[:, 0] < XL[1]) & (p[:, 1] > YL[0]) & (p[:, 1] < YL[1])]
        z = kde(p.T) / ZMAX + 0.01
        keep = visible(p, z)
        ax3.scatter(p[keep, 0], p[keep, 1], z[keep], s=size, color=color,
                    alpha=0.55 if name == "pre" else 0.95, edgecolors="none" if name == "pre" else "white",
                    linewidths=0.15, depthshade=False, zorder=3)
    ax3.set_axis_off(); ax3.patch.set_alpha(0)
    fig.canvas.draw()
    inches = fig.dpi_scale_trans.inverted()

    def median(name):
        m = np.median(P[name], 0)
        px, py, _ = proj3d.proj_transform(m[0], m[1], float(kde(m[:, None])[0] / ZMAX), M)
        return inches.transform(ax3.transData.transform((px, py)))

    if circles:
        top = fig.add_axes([0, 0, 1, 1]); top.set_xlim(0, w); top.set_ylim(0, h); top.axis("off")
        top.set_zorder(20); top.patch.set_alpha(0)
        for name, color, *_ in SOURCES:
            top.add_patch(plt.Circle(median(name), 0.035, fc="none", ec=color, lw=0.9))
    return median


def episode(sub, name, color, size=2.2):
    """One real-world episode of a source (its median-length one), dotted over its first frame."""
    n = sum(1 for key in SP.files if key.startswith(f"{name}/") and key.endswith("/tcp"))
    i = int(np.argsort([len(SP[f"{name}/{m}/tcp"]) for m in range(n)])[n // 2])
    dotted(sub, SP[f"{name}/{i}/tcp"], SP[f"{name}/K"], SP[f"{name}/T"], CROP, color, size=size)


def main():
    c = Canvas(W, H)
    mountain(c.fig, RECT, W, H)
    top = c.overlay()

    # given: a pretrained model, a new task
    for k in range(3):
        im = np.asarray(Image.open(A / f"droid_{k}.jpg").convert("RGB"))
        x0, y0 = 0.04 + 0.05 * k, TOPY + 0.06 - 0.045 * k
        c.ax.imshow(im, extent=(x0, x0 + 0.58, y0, y0 + 0.326), zorder=3 + k)
        c.ax.add_patch(Rectangle((x0, y0), 0.58, 0.326, fc="none", ec=INK, lw=0.5, zorder=3.5 + k))
    c.text(0.04, TOPY + 0.47, "pretraining data (DROID)", fontsize=5.0, color=MUTED, ha="left")
    c.arrow((0.76, TOPY + 0.20), (0.88, TOPY + 0.20))
    c.box(0.90, TOPY + 0.04, 0.56, 0.32, BLUE_FILL, BLUE, lw=0.9)
    c.text(1.18, TOPY + 0.20, "pretrained\nmodel", fontsize=5.4, color=BLUE, linespacing=1.05)
    c.arrow((1.48, TOPY + 0.20), (2.68, TOPY + 0.20), color=BLUE, lw=0.9)
    c.text(2.08, TOPY + 0.29, "fine-tune on N episodes", fontsize=4.8)
    c.text(2.08, TOPY + 0.11, "of a new task", fontsize=4.8)
    c.box(2.70, TOPY + 0.04, 0.66, 0.32, "#8EA0FF", BLUE, lw=0.9)
    c.text(3.03, TOPY + 0.20, "model for\nthe new task", fontsize=5.2, color="white", linespacing=1.05)
    top.text(W / 2, TOPY - 0.09, "Which data? Its motion should lie in the pretraining distribution:",
             fontsize=5.0, color=INK, ha="center", va="center", fontweight="bold")

    # one real-world episode of each source
    renderer = c.fig.canvas.get_renderer()
    for k, (name, color, label, tag) in enumerate(SOURCES):
        fx = panel_x(k)
        sub = c.frame(A / f"median_{name}.jpg", fx, FY, FW, FH, CROP, border=color, lw=1.1)
        episode(sub, name, color)
        if name == "human" and (A / "teleop_photo.jpg").exists():   # the operator, inset
            im = Image.open(A / "teleop_photo.jpg").convert("RGB")
            iw = 0.42
            ih = iw * im.size[1] / im.size[0]
            c.ax.imshow(np.asarray(im), extent=(fx + FW - iw - 0.02, fx + FW - 0.02, FY + 0.02, FY + 0.02 + ih),
                        zorder=12)
            c.ax.add_patch(Rectangle((fx + FW - iw - 0.02, FY + 0.02), iw, ih, fc="none", ec="white", lw=0.8,
                                     zorder=13))
        top.text(fx + FW / 2, FY + FH + 0.17, label, color=color, fontsize=5.8, ha="center", va="center")
        # the tag in words of two colours, each placed after the last as the renderer measures it
        words = [w for w, _ in tag] + [" distribution"]
        colours = [col for _, col in tag] + [INK]
        pieces = [top.text(0, 0, w, fontsize=4.8, ha="left", va="center") for w in words]
        widths = [t.get_window_extent(renderer).width / c.fig.dpi for t in pieces]
        for t in pieces:
            t.remove()
        tx = fx + FW / 2 - sum(widths) / 2
        for w, col, wd in zip(words, colours, widths):
            top.text(tx, FY + FH + 0.065, w, color=col, fontsize=4.8, ha="left", va="center")
            tx += wd
    c.fig.savefig(OUT / "teaser.pdf")
    c.fig.savefig(OUT / "teaser.png", dpi=250)


if __name__ == "__main__":
    main()
