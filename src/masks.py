"""Frame differencing and binary motion masks."""

import numpy as np
from scipy import ndimage

DIFF_THRESHOLD = 18.0
BG_THRESHOLD = 30.0
MIN_AREA = 300


def frame_diff_mask(i1, i2, threshold=DIFF_THRESHOLD):
    """Pixels that changed between two consecutive frames."""
    diff = np.abs(i2.astype(np.float64) - i1.astype(np.float64))
    mask = diff > threshold
    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_closing(mask, iterations=2)
    return mask


def background_mask(img, bg, threshold=BG_THRESHOLD):
    """Pixels that differ from the temporal-median background."""
    diff = np.abs(img.astype(np.float64) - bg)
    mask = diff > threshold
    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_closing(mask, iterations=2)
    return mask
