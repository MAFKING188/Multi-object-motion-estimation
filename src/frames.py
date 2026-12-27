"""Image array reading and temporal-median background."""

import numpy as np
from PIL import Image
from pathlib import Path


def load_frames(folder):
    """Load grayscale frames as float arrays, sorted by filename."""
    files = sorted(Path(folder).glob("frame_*.png"))
    return [np.asarray(Image.open(f).convert("L"), float) for f in files]


def temporal_median_background(frames):
    """Per-pixel median over time: the static scene without pedestrians.

    A pedestrian occupies a given pixel in only a few frames out of twenty,
    so the median returns the pavement behind them.
    """
    return np.median(np.stack(frames), axis=0)
