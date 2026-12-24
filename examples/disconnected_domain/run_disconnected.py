"""Example: Disconnected two-sphere domain & boolean intersection integration."""

from __future__ import annotations

import numpy as np

import librsbint as lr


def main() -> None:
    bmin = np.array([-4.0, -4.0, -4.0])
    bmax = np.array([4.0, 4.0, 4.0])
    with (
        lr.Partition.implicit(
            lr.IMPLICIT_TWO_SPHERES,
            bmin,
            bmax,
            center1=np.array([-1.5, 0.0, 0.0]),
            radii=np.array([1.0, 1.0, 1.0]),
            center2=np.array([1.5, 0.0, 0.0]),
            basin_id=1,
        ) as two_sph,
        lr.Partition.implicit(
            lr.IMPLICIT_HALFSPACE,
            bmin,
            bmax,
            center1=np.array([0.0, 0.0, 0.0]),
            radii=np.array([1.0, 1.0, 1.0]),
            normal=np.array([1.0, 0.0, 0.0]),
            plane_offset=0.0,
            basin_id=2,
        ) as right_half,
        lr.Partition.intersection(two_sph, right_half, common_refinement=False) as inter,
    ):
        pts = np.array([[-1.5, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
        cls = inter.classify(pts)
        print("Disconnected two-spheres ∩ (x >= 0) classification:")
        for pt, bid, st in zip(pts, cls["basin_ids"], cls["statuses"], strict=False):
            print(f"  point={pt.tolist()} -> basin_id={int(bid)}, status={int(st)}")


if __name__ == "__main__":
    main()
