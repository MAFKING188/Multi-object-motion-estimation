"""Generate the two comparison figures for the report."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

PROJ = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJ / "src"))

from frames import load_frames, temporal_median_background
from masks import background_mask, frame_diff_mask
from flow import horn_schunck, horn_schunck_pyramid
from components import components

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})

frames = load_frames(PROJ / "sequences" / "real_street" / "frames")
bg = temporal_median_background(frames)
i1, i2 = frames[0], frames[1]

u_p, v_p = horn_schunck_pyramid(i1, i2)
mask = background_mask(i2, bg)
comps = components(mask)
walker = min(comps, key=lambda c: np.hypot(c["cx"] - 135, c["cy"] - 217))
print("walker", walker["id"], walker["area"], walker["cx"], walker["cy"])
print("pyramid walker u,v =",
      np.median(u_p[walker["ys"], walker["xs"]]),
      np.median(v_p[walker["ys"], walker["xs"]]))

# ---- Figure: single scale vs pyramid, crop around the left walker ----
u_s, v_s = horn_schunck(i1, i2)
x0, x1, y0, y1 = 30, 245, 160, 310
step = 7
ys, xs = np.mgrid[y0:y1:step, x0:x1:step]
maxmag = 12.0

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True)
for ax, u, v, title in (
    (axes[0], u_s, v_s, "Single scale (1 level)"),
    (axes[1], u_p, v_p, "Pyramid (4 levels)"),
):
    ax.imshow(i2, cmap="gray", vmin=0, vmax=255)
    mag = np.hypot(u[ys, xs], v[ys, xs])
    q = ax.quiver(xs, ys, u[ys, xs], v[ys, xs], mag, cmap="jet",
                  angles="xy", scale_units="xy", scale=0.25,
                  clim=(0, maxmag))
    ax.add_patch(plt.Rectangle((walker["box"][0], walker["box"][1]),
                               walker["box"][2] - walker["box"][0],
                               walker["box"][3] - walker["box"][1],
                               fill=False, edgecolor="white", lw=1.0, ls="--"))
    mu = np.median(u[walker["ys"], walker["xs"]])
    mv = np.median(v[walker["ys"], walker["xs"]])
    ax.set_title(f"{title}: $u={mu:+.2f}$ px", fontsize=10)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(q, ax=axes, fraction=0.025, pad=0.02).set_label("|flow| (px/frame)")
fig.text(0.01, 0.01, "arrows drawn x4; dashed box = measured pedestrian",
         fontsize=7.5, color="0.3")
fig.savefig(PROJ / "outputs/real_street/compare_00.png", dpi=200,
            bbox_inches="tight")
plt.close(fig)

# ---- Figure: frame differencing vs median background ----
diff = np.abs(i2 - i1)
mask_diff = frame_diff_mask(i1, i2)
mask_bg = background_mask(i2, bg)

lab_diff, n_diff = ndimage.label(mask_diff)
areas_diff = ndimage.sum(mask_diff, lab_diff, range(1, n_diff + 1))
lab_bg, n_bg = ndimage.label(mask_bg)
areas_bg = ndimage.sum(mask_bg, lab_bg, range(1, n_bg + 1))
print("diff:", n_diff, "raw comps; largest", int(areas_diff.max()),
      "; kept >=300:", int((areas_diff >= 300).sum()))
print("bg:", n_bg, "raw comps; largest", int(areas_bg.max()),
      "; kept >=300:", int((areas_bg >= 300).sum()))


def overlay(img, m):
    rgb = np.repeat(img[..., None], 3, axis=2).astype(float)
    rgb[m] = 0.35 * rgb[m] + 0.65 * np.array([225, 55, 55])
    return rgb.astype(np.uint8)


fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
for ax, m, title in (
    (axes[0], mask_diff,
     f"Frame differencing: {int((areas_diff >= 300).sum())} kept, "
     f"largest {int(areas_diff.max()):,} px"),
    (axes[1], mask_bg,
     f"Median background: {int((areas_bg >= 300).sum())} kept, "
     f"largest {int(areas_bg.max()):,} px"),
):
    ax.imshow(overlay(i2, m))
    ax.set_title(title, fontsize=9.5)
    ax.axis("off")
fig.tight_layout()
fig.savefig(PROJ / "outputs/real_street/masks_compare_00.png", dpi=200,
            bbox_inches="tight")
plt.close(fig)
print("figures written")
