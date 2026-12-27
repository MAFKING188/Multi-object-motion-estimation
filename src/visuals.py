"""Visualisations: quiver field, mask overlay, object boxes."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_flow(img, u, v, path, step=16):
    """Horn-Schunck arrows over the frame; colourbar in px/frame."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ys, xs = np.mgrid[0:img.shape[0]:step, 0:img.shape[1]:step]
    mag = np.hypot(u[ys, xs], v[ys, xs])
    q = ax.quiver(xs, ys, u[ys, xs], v[ys, xs], mag, cmap="jet",
                  angles="xy", scale_units="xy", scale=0.25)
    ax.text(0.01, 0.02, "arrows x4", transform=ax.transAxes, color="white",
            fontsize=8, bbox=dict(fc="black", alpha=0.55, pad=2))
    ax.set_title("Horn-Schunck flow")
    ax.axis("off")
    fig.colorbar(q, ax=ax, fraction=0.046, pad=0.04).set_label("|flow| (px)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_mask(img, mask, path):
    """Foreground overlay on the frame."""
    rgb = np.repeat(img[..., None], 3, axis=2).astype(float)
    rgb[mask] = 0.4 * rgb[mask] + 0.6 * np.array([220, 60, 60])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.imshow(rgb.astype(np.uint8))
    ax.set_title("Moving pixels against the median background")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_objects(img, comps, path):
    """Bounding boxes and labels for each detected component."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    for c in comps:
        x0, y0, x1, y1 = c["box"]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                   fill=False, edgecolor="tab:red", lw=2))
        ax.text(x0, y0 - 3, f"o{c['id']}", color="tab:red", fontsize=8,
                bbox=dict(fc="white", alpha=0.6, pad=1))
    ax.set_title(f"{len(comps)} detected objects")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
