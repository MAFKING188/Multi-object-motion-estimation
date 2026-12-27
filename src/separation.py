"""Global vs per-object motion separation."""

import numpy as np


def global_motion(u, v, mask):
    """Median flow over the background: the camera/scene motion."""
    return float(np.median(u[~mask])), float(np.median(v[~mask]))


def object_motion(u, v, comp):
    """Median flow inside one component: that object's displacement."""
    return float(np.median(u[comp["ys"], comp["xs"]])), \
           float(np.median(v[comp["ys"], comp["xs"]]))


def residual(gx, gy, u, v):
    """Object-specific motion = total flow minus global scene motion."""
    return float(u - gx), float(v - gy)
