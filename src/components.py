"""Connected components: area, centroid, bounding box."""

import numpy as np
from scipy import ndimage


def components(mask, min_area=300):
    """Label connected components; return one dict per component.

    Each dict has: id, area, cx, cy (centroid), box (x0, y0, x1, y1),
    and the pixel coordinates ys, xs.
    """
    lab, _ = ndimage.label(mask)
    comps = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        ys, xs = np.nonzero(lab[sl] == k)
        if len(ys) < min_area:
            continue
        y0, x0 = sl[0].start, sl[1].start
        comps.append({
            "id": k, "area": len(ys),
            "cx": x0 + xs.mean(), "cy": y0 + ys.mean(),
            "ys": y0 + ys, "xs": x0 + xs,
            "box": (x0, y0, sl[1].stop, sl[0].stop),
        })
    return comps
