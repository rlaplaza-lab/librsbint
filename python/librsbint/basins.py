"""Partition and basin Python wrappers (QTAIM, ELF, implicit domains, boolean combinations)."""

from __future__ import annotations

import contextlib

import numpy as np

from ._ffi import check_status, get_ffi_and_lib
from .model import ElectronicState, GaussianBasis, System

IMPLICIT_SPHERE = 1
IMPLICIT_ELLIPSOID = 2
IMPLICIT_CUBE = 3
IMPLICIT_TORUS = 4
IMPLICIT_TWO_SPHERES = 5
IMPLICIT_DUMBBELL = 6
IMPLICIT_HALFSPACE = 7

BOOL_INTERSECTION = 1
BOOL_UNION = 2
BOOL_DIFFERENCE = 3
BOOL_COMMON_REFINEMENT = 4


class Partition:
    """3D domain partition backed by a Fortran partition_t handle."""

    def __init__(self, handle: int, parents: tuple[Partition, ...] = ()) -> None:
        self._handle = int(handle)
        self._parents = parents  # keep Python references alive while boolean partition lives

    @classmethod
    def qtaim(
        cls,
        system: System,
        basis: GaussianBasis,
        state: ElectronicState,
        bbox_min: np.ndarray | None = None,
        bbox_max: np.ndarray | None = None,
        ngrid_axis: int = 11,
    ) -> Partition:
        ffi, lib = get_ffi_and_lib()
        if bbox_min is None or bbox_max is None:
            pad = 4.0
            bmin = np.ascontiguousarray(system.coords_bohr.min(axis=0) - pad, dtype=np.float64)
            bmax = np.ascontiguousarray(system.coords_bohr.max(axis=0) + pad, dtype=np.float64)
        else:
            bmin = np.ascontiguousarray(bbox_min, dtype=np.float64)
            bmax = np.ascontiguousarray(bbox_max, dtype=np.float64)
        h_out = ffi.new("librsbint_handle_t *")
        check_status(
            lib.librsbint_create_partition_qtaim(
                system.handle,
                basis.handle,
                state.handle,
                ffi.from_buffer("const double *", bmin),
                ffi.from_buffer("const double *", bmax),
                int(ngrid_axis),
                h_out,
            )
        )
        return cls(int(h_out[0]))

    @classmethod
    def elf(
        cls,
        system: System,
        basis: GaussianBasis,
        state: ElectronicState,
        bbox_min: np.ndarray | None = None,
        bbox_max: np.ndarray | None = None,
        ngrid_axis: int = 13,
    ) -> Partition:
        ffi, lib = get_ffi_and_lib()
        if bbox_min is None or bbox_max is None:
            pad = 3.5
            bmin = np.ascontiguousarray(system.coords_bohr.min(axis=0) - pad, dtype=np.float64)
            bmax = np.ascontiguousarray(system.coords_bohr.max(axis=0) + pad, dtype=np.float64)
        else:
            bmin = np.ascontiguousarray(bbox_min, dtype=np.float64)
            bmax = np.ascontiguousarray(bbox_max, dtype=np.float64)
        h_out = ffi.new("librsbint_handle_t *")
        check_status(
            lib.librsbint_create_partition_elf(
                system.handle,
                basis.handle,
                state.handle,
                ffi.from_buffer("const double *", bmin),
                ffi.from_buffer("const double *", bmax),
                int(ngrid_axis),
                h_out,
            )
        )
        return cls(int(h_out[0]))

    @classmethod
    def implicit(
        cls,
        implicit_kind: int,
        bbox_min: np.ndarray,
        bbox_max: np.ndarray,
        center1: np.ndarray,
        radii: np.ndarray,
        *,
        center2: np.ndarray | None = None,
        normal: np.ndarray | None = None,
        plane_offset: float = 0.0,
        neck_radius: float = 0.2,
        basin_id: int = 1,
    ) -> Partition:
        ffi, lib = get_ffi_and_lib()
        bmin = np.ascontiguousarray(bbox_min, dtype=np.float64)
        bmax = np.ascontiguousarray(bbox_max, dtype=np.float64)
        c1 = np.ascontiguousarray(center1, dtype=np.float64)
        rad = np.ascontiguousarray(radii, dtype=np.float64)
        c2 = np.ascontiguousarray(center2, dtype=np.float64) if center2 is not None else None
        nrm = np.ascontiguousarray(normal, dtype=np.float64) if normal is not None else None

        h_out = ffi.new("librsbint_handle_t *")
        check_status(
            lib.librsbint_create_partition_implicit(
                int(implicit_kind),
                ffi.from_buffer("const double *", bmin),
                ffi.from_buffer("const double *", bmax),
                ffi.from_buffer("const double *", c1),
                ffi.from_buffer("const double *", rad),
                ffi.from_buffer("const double *", c2) if c2 is not None else ffi.NULL,
                ffi.from_buffer("const double *", nrm) if nrm is not None else ffi.NULL,
                float(plane_offset),
                float(neck_radius),
                int(basin_id),
                h_out,
            )
        )
        return cls(int(h_out[0]))

    @classmethod
    def intersection(
        cls, p1: Partition, p2: Partition, *, common_refinement: bool = True
    ) -> Partition:
        ffi, lib = get_ffi_and_lib()
        op = BOOL_COMMON_REFINEMENT if common_refinement else BOOL_INTERSECTION
        h_out = ffi.new("librsbint_handle_t *")
        check_status(lib.librsbint_create_partition_boolean(op, p1.handle, p2.handle, h_out))
        return cls(int(h_out[0]), parents=(p1, p2))

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise RuntimeError("Partition handle has been closed")
        return self._handle

    @property
    def nbasins(self) -> int:
        ffi, lib = get_ffi_and_lib()
        n = ffi.new("int32_t *")
        check_status(lib.librsbint_partition_nbasins(self.handle, n))
        return int(n[0])

    def attractors(self) -> dict[str, np.ndarray]:
        ffi, lib = get_ffi_and_lib()
        n = self.nbasins
        if n == 0:
            return {
                "basin_ids": np.empty(0, dtype=np.int64),
                "coords": np.empty((0, 3), dtype=np.float64),
                "values": np.empty(0, dtype=np.float64),
            }
        bids = np.empty(n, dtype=np.int64)
        coords = np.empty((n, 3), dtype=np.float64)
        vals = np.empty(n, dtype=np.float64)
        check_status(
            lib.librsbint_partition_attractors(
                self.handle,
                int(n),
                ffi.from_buffer("int64_t *", bids),
                ffi.from_buffer("double *", coords),
                ffi.from_buffer("double *", vals),
            )
        )
        return {"basin_ids": bids, "coords": coords, "values": vals}

    def classify(self, pts_bohr: np.ndarray) -> dict[str, np.ndarray]:
        ffi, lib = get_ffi_and_lib()
        pts = np.ascontiguousarray(pts_bohr, dtype=np.float64)
        npts = pts.shape[0]
        bids = np.empty(npts, dtype=np.int64)
        conf = np.empty(npts, dtype=np.float64)
        sts = np.empty(npts, dtype=np.int32)
        check_status(
            lib.librsbint_classify_points(
                self.handle,
                int(npts),
                ffi.from_buffer("const double *", pts),
                ffi.from_buffer("int64_t *", bids),
                ffi.from_buffer("double *", conf),
                ffi.from_buffer("int32_t *", sts),
            )
        )
        return {"basin_ids": bids, "confidences": conf, "statuses": sts}

    def close(self) -> None:
        if getattr(self, "_handle", 0) != 0:
            _, lib = get_ffi_and_lib()
            rc = lib.librsbint_destroy_handle(self._handle)
            self._handle = 0
            check_status(rc)

    def __enter__(self) -> Partition:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", 0) != 0:
            with contextlib.suppress(Exception):
                self.close()
