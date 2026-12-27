"""Integrated pipeline CLI: frames -> background -> mask -> components ->
flow -> separation -> figures -> CSV."""

import argparse
import csv
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.frames import load_frames, temporal_median_background
from src.masks import background_mask
from src.components import components
from src.flow import horn_schunck_pyramid
from src.separation import global_motion, object_motion, residual
from src.visuals import save_flow, save_mask, save_objects

BASE = Path(__file__).resolve().parent
FRAMES = BASE / "sequences" / "real_street" / "frames"
OUT = BASE / "outputs" / "real_street"

LEVELS, THRESHOLD, MIN_AREA, STEP = 4, 30.0, 300, 16


def analyse(i1, i2, bg, levels=LEVELS):
    u, v = horn_schunck_pyramid(i1, i2, levels)
    mask = background_mask(i2, bg, THRESHOLD)
    comps = components(mask, MIN_AREA)
    gx, gy = global_motion(u, v, mask)
    for c in comps:
        c["u"], c["v"] = object_motion(u, v, c)
        c["ru"], c["rv"] = residual(gx, gy, c["u"], c["v"])
    return u, v, mask, comps, (gx, gy)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seq", type=Path, default=FRAMES)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--levels", type=int, default=LEVELS)
    p.add_argument("--max-pairs", type=int, default=0)
    p.add_argument("--fig-pairs", default="0,5,10,15")
    args = p.parse_args(argv)

    frames = load_frames(args.seq)
    if len(frames) < 2:
        raise SystemExit(f"need at least two frames in {args.seq}")
    args.out.mkdir(parents=True, exist_ok=True)
    bg = temporal_median_background(frames)
    n_pairs = len(frames) - 1 if args.max_pairs <= 0 else \
        min(len(frames) - 1, args.max_pairs)
    fig_pairs = {int(v) for v in args.fig_pairs.split(",") if v.strip()}

    rows = []
    for t in range(n_pairs):
        i1, i2 = frames[t], frames[t + 1]
        u, v, mask, comps, (gx, gy) = analyse(i1, i2, bg, args.levels)
        print(f"[{t:02d}] global=({gx:+.2f},{gy:+.2f}) objects={len(comps)}")
        for c in comps:
            print(f"     o{c['id']} area={c['area']:5d} "
                  f"centre=({c['cx']:.0f},{c['cy']:.0f}) "
                  f"motion=({c['u']:+.2f},{c['v']:+.2f})")
            rows.append([t, round(gx, 3), round(gy, 3), len(comps), c["id"],
                         c["area"], round(c["cx"], 1), round(c["cy"], 1),
                         round(c["u"], 3), round(c["v"], 3),
                         round(c["ru"], 3), round(c["rv"], 3)])
        if t in fig_pairs:
            save_flow(i2, u, v, args.out / f"flow_{t:02d}.png", step=STEP)
            save_mask(i2, mask, args.out / f"mask_{t:02d}.png")
            save_objects(i2, comps, args.out / f"objects_{t:02d}.png")

    with open(args.out / "metrics.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair", "gx", "gy", "n_objects", "object", "area",
                    "cx", "cy", "u", "v", "res_u", "res_v"])
        w.writerows(rows)
    print(f"{len(rows)} object rows -> {args.out / 'metrics.csv'}")


if __name__ == "__main__":
    main()
