"""Image gradients, derivatives, and Horn-Schunck / Lucas-Kanade flow.

Brightness-constancy equation (optical-flow equation):
    Ix * u + Iy * v + It = 0
"""

import numpy as np
from scipy import ndimage


def derivatives(i1, i2):
    """Spatial (Ix, Iy) and temporal (It) derivatives of a frame pair."""
    kx = np.array([[-1, 0, 1]] * 3, float) / 4.0
    ix = 0.5 * (ndimage.correlate(i1, kx, mode="constant") +
                ndimage.correlate(i2, kx, mode="constant"))
    iy = 0.5 * (ndimage.correlate(i1, kx.T, mode="constant") +
                ndimage.correlate(i2, kx.T, mode="constant"))
    return ix, iy, i2 - i1


def horn_schunck(i1, i2, alpha=5.0, iters=60):
    """Dense flow by Horn-Schunck: smoothness prior + Gauss-Seidel."""
    ix, iy, it = derivatives(i1, i2)
    u = np.zeros_like(ix)
    v = np.zeros_like(iy)
    kernel = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float) / 4.0
    denom = alpha**2 + ix**2 + iy**2
    for _ in range(iters):
        u_avg = ndimage.convolve(u, kernel, mode="constant")
        v_avg = ndimage.convolve(v, kernel, mode="constant")
        p = (ix * u_avg + iy * v_avg + it) / denom
        u = u_avg - ix * p
        v = v_avg - iy * p
    return u, v


def build_pyramid(img, levels):
    """Full resolution first, then each level half the size (blurred)."""
    pyr = [np.asarray(img, float)]
    for _ in range(levels - 1):
        pyr.append(ndimage.gaussian_filter(pyr[-1], 1.0)[::2, ::2])
    return pyr


def warp(img, u, v):
    """Read img at (y + v, x + u): bilinear, borders replicated."""
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    return ndimage.map_coordinates(img, [yy + v, xx + u],order=1, mode="nearest")


def upsample_flow(u, v):
    """Double the field and the displacement."""
    yy, xx = np.mgrid[0:2 * u.shape[0], 0:2 * u.shape[1]]
    uu = ndimage.map_coordinates(u, [yy / 2.0, xx / 2.0],order=1, mode="nearest")
    vv = ndimage.map_coordinates(v, [yy / 2.0, xx / 2.0],order=1, mode="nearest")
    return 2.0 * uu, 2.0 * vv


def horn_schunck_pyramid(i1, i2, levels=4, alpha=5.0, iters=60):
    """Coarse to fine: estimate, upsample, warp, estimate the residual."""
    p1, p2 = build_pyramid(i1, levels), build_pyramid(i2, levels)
    u = np.zeros_like(p1[-1])
    v = np.zeros_like(p2[-1])
    for level in range(levels - 1, -1, -1):
        if level < levels - 1:
            u, v = upsample_flow(u, v)
        du, dv = horn_schunck(p1[level], warp(p2[level], u, v), alpha, iters)
        u, v = u + du, v + dv
    return u, v
