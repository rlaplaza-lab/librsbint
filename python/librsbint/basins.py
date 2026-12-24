"""Partition and basin Python wrappers (AIM/QTAIM, ELF, AIM+ELF, scalar fields, booleans)."""

from __future__ import annotations

import contextlib
from typing import Any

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

FIELD_RHO = 1
FIELD_RHO_ALPHA = 2
FIELD_RHO_BETA = 3
FIELD_TAU = 4
FIELD_LAP_RHO = 5
FIELD_ELF = 6
FIELD_NEG_LAP_RHO = 8

_SCALAR_FIELD_ALIASES: dict[str, tuple[int, str]] = {
    "aim": (FIELD_RHO, "aim"),
    "qtaim": (FIELD_RHO, "aim"),
    "rho": (FIELD_RHO, "aim"),
    "density": (FIELD_RHO, "aim"),
    "elf": (FIELD_ELF, "elf"),
    "rho_alpha": (FIELD_RHO_ALPHA, "rho_alpha"),
    "alpha": (FIELD_RHO_ALPHA, "rho_alpha"),
    "rho_beta": (FIELD_RHO_BETA, "rho_beta"),
    "beta": (FIELD_RHO_BETA, "rho_beta"),
    "tau": (FIELD_TAU, "tau"),
    "lap_rho": (FIELD_LAP_RHO, "lap_rho"),
    "laplacian": (FIELD_LAP_RHO, "lap_rho"),
    "neg_lap_rho": (FIELD_NEG_LAP_RHO, "neg_lap_rho"),
    "-lap_rho": (FIELD_NEG_LAP_RHO, "neg_lap_rho"),
    "vscc": (FIELD_NEG_LAP_RHO, "neg_lap_rho"),
}

_AIM_ELF_ALIASES: set[str] = {"aim+elf", "qtaim+elf", "aim_elf", "qtaim_elf", "raub_jansen"}

_ATOM_SYMBOLS = [
    "X",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
]


def _atom_sym(z: int) -> str:
    return _ATOM_SYMBOLS[z] if 0 < z < len(_ATOM_SYMBOLS) else f"Z{z}"


def _unpack_wf_or_sbs(
    first: Any,
    basis: GaussianBasis | None = None,
    state: ElectronicState | None = None,
) -> tuple[System, GaussianBasis, ElectronicState]:
    """Accept either a Wavefunction bundle or explicit (system, basis, state) handles."""
    if hasattr(first, "system") and hasattr(first, "basis") and hasattr(first, "state"):
        return first.system, first.basis, first.state
    if isinstance(first, System) and basis is not None and state is not None:
        return first, basis, state
    raise TypeError("Expected either a Wavefunction object or (system, basis, state) handles")


def _default_bbox(
    system: System,
    bbox_min: np.ndarray | None,
    bbox_max: np.ndarray | None,
    pad: float,
) -> tuple[np.ndarray, np.ndarray]:
    if bbox_min is None or bbox_max is None:
        bmin = np.ascontiguousarray(system.coords_bohr.min(axis=0) - pad, dtype=np.float64)
        bmax = np.ascontiguousarray(system.coords_bohr.max(axis=0) + pad, dtype=np.float64)
    else:
        bmin = np.ascontiguousarray(bbox_min, dtype=np.float64)
        bmax = np.ascontiguousarray(bbox_max, dtype=np.float64)
    return bmin, bmax


class Partition:
    """3D real-space domain partition backed by a Fortran ``partition_t`` handle.

    Supports AIM/QTAIM (``"aim"``), ELF (``"elf"``), common refinement ``"aim+elf"``,
    spin-resolved densities (``"rho_alpha"``, ``"rho_beta"``), positive kinetic-energy
    density (``"tau"``), negative Laplacian / VSCC (``"neg_lap_rho"``), implicit
    geometric domains, and boolean combinations (``p1 & p2``, ``p1 | p2``, ``p1 - p2``).
    """

    def __init__(
        self,
        handle: int,
        parents: tuple[Partition, ...] = (),
        *,
        kind: str = "generic",
        field_name: str = "",
        owned_parents: tuple[Partition, ...] = (),
    ) -> None:
        self._handle = int(handle)
        self._parents = parents  # keep Python references alive while boolean partition lives
        self._owned_parents = owned_parents  # closed automatically when this partition closes
        self.kind = str(kind)
        self.field_name = str(field_name or kind)

    @classmethod
    def from_field(
        cls,
        wf_or_system: Any,
        field_or_basis: Any = "aim",
        state: ElectronicState | None = None,
        *,
        field: str | None = None,
        bbox_min: np.ndarray | None = None,
        bbox_max: np.ndarray | None = None,
        ngrid_axis: int | None = None,
        qtaim_ngrid_axis: int = 11,
        elf_ngrid_axis: int = 13,
    ) -> Partition:
        """Create a real-space partition from any built-in scalar field or ``"aim+elf"``.

        Call forms::

            Partition.from_field(wf, "aim")          # or "qtaim", "rho"
            Partition.from_field(wf, "elf")
            Partition.from_field(wf, "aim+elf")      # QTAIM ∩ ELF common refinement
            Partition.from_field(wf, "rho_alpha")    # or "rho_beta", "tau", "neg_lap_rho"
            Partition.from_field(sys, bas, st, field="elf")
        """
        if hasattr(wf_or_system, "system") and hasattr(wf_or_system, "basis"):
            system, basis, st = wf_or_system.system, wf_or_system.basis, wf_or_system.state
            resolved_field = field if field is not None else str(field_or_basis)
        else:
            if not isinstance(wf_or_system, System) or not isinstance(
                field_or_basis, GaussianBasis
            ):
                raise TypeError(
                    "Expected Partition.from_field(wf, field) or "
                    "Partition.from_field(system, basis, state, field=...)"
                )
            if state is None:
                raise TypeError("Missing state argument for Partition.from_field(sys, bas, state)")
            system, basis, st = wf_or_system, field_or_basis, state
            resolved_field = field if field is not None else "aim"

        key = resolved_field.strip().lower().replace(" ", "")
        if key in _AIM_ELF_ALIASES:
            return cls.aim_elf(
                system,
                basis,
                st,
                bbox_min=bbox_min,
                bbox_max=bbox_max,
                qtaim_ngrid_axis=ngrid_axis if ngrid_axis is not None else qtaim_ngrid_axis,
                elf_ngrid_axis=ngrid_axis if ngrid_axis is not None else elf_ngrid_axis,
            )

        if key not in _SCALAR_FIELD_ALIASES:
            valid = sorted(set(_SCALAR_FIELD_ALIASES) | _AIM_ELF_ALIASES)
            raise ValueError(f"Unknown scalar field {resolved_field!r}; choose from {valid}")

        fk, canonical_kind = _SCALAR_FIELD_ALIASES[key]
        pad = 3.5 if fk == FIELD_ELF else 4.0
        ng = ngrid_axis if ngrid_axis is not None else (13 if fk == FIELD_ELF else 11)
        bmin, bmax = _default_bbox(system, bbox_min, bbox_max, pad)

        ffi, lib = get_ffi_and_lib()
        h_out = ffi.new("librsbint_handle_t *")
        check_status(
            lib.librsbint_create_partition_field(
                int(fk),
                system.handle,
                basis.handle,
                st.handle,
                ffi.from_buffer("const double *", bmin),
                ffi.from_buffer("const double *", bmax),
                int(ng),
                h_out,
            )
        )
        return cls(int(h_out[0]), kind=canonical_kind, field_name=canonical_kind)

    @classmethod
    def qtaim(
        cls,
        wf_or_system: Any,
        basis: GaussianBasis | None = None,
        state: ElectronicState | None = None,
        bbox_min: np.ndarray | None = None,
        bbox_max: np.ndarray | None = None,
        ngrid_axis: int = 11,
    ) -> Partition:
        """Create a QTAIM / AIM partition of the electron density rho(r)."""
        system, bas, st = _unpack_wf_or_sbs(wf_or_system, basis, state)
        ffi, lib = get_ffi_and_lib()
        bmin, bmax = _default_bbox(system, bbox_min, bbox_max, pad=4.0)
        h_out = ffi.new("librsbint_handle_t *")
        check_status(
            lib.librsbint_create_partition_qtaim(
                system.handle,
                bas.handle,
                st.handle,
                ffi.from_buffer("const double *", bmin),
                ffi.from_buffer("const double *", bmax),
                int(ngrid_axis),
                h_out,
            )
        )
        return cls(int(h_out[0]), kind="aim", field_name="rho")

    aim = qtaim

    @classmethod
    def elf(
        cls,
        wf_or_system: Any,
        basis: GaussianBasis | None = None,
        state: ElectronicState | None = None,
        bbox_min: np.ndarray | None = None,
        bbox_max: np.ndarray | None = None,
        ngrid_axis: int = 13,
    ) -> Partition:
        """Create an Electron Localization Function (ELF) basin partition."""
        system, bas, st = _unpack_wf_or_sbs(wf_or_system, basis, state)
        ffi, lib = get_ffi_and_lib()
        bmin, bmax = _default_bbox(system, bbox_min, bbox_max, pad=3.5)
        h_out = ffi.new("librsbint_handle_t *")
        check_status(
            lib.librsbint_create_partition_elf(
                system.handle,
                bas.handle,
                st.handle,
                ffi.from_buffer("const double *", bmin),
                ffi.from_buffer("const double *", bmax),
                int(ngrid_axis),
                h_out,
            )
        )
        return cls(int(h_out[0]), kind="elf", field_name="elf")

    @classmethod
    def aim_elf(
        cls,
        wf_or_system: Any,
        basis: GaussianBasis | None = None,
        state: ElectronicState | None = None,
        *,
        bbox_min: np.ndarray | None = None,
        bbox_max: np.ndarray | None = None,
        qtaim_ngrid_axis: int = 11,
        elf_ngrid_axis: int = 13,
    ) -> Partition:
        """Create a self-contained AIM ∩ ELF common-refinement (Raub-Jansen) partition."""
        system, bas, st = _unpack_wf_or_sbs(wf_or_system, basis, state)
        p_aim = cls.qtaim(
            system, bas, st, bbox_min=bbox_min, bbox_max=bbox_max, ngrid_axis=qtaim_ngrid_axis
        )
        try:
            p_elf = cls.elf(
                system, bas, st, bbox_min=bbox_min, bbox_max=bbox_max, ngrid_axis=elf_ngrid_axis
            )
        except Exception:
            p_aim.close()
            raise
        try:
            ffi, lib = get_ffi_and_lib()
            h_out = ffi.new("librsbint_handle_t *")
            check_status(
                lib.librsbint_create_partition_boolean(
                    BOOL_COMMON_REFINEMENT, p_aim.handle, p_elf.handle, h_out
                )
            )
        except Exception:
            p_elf.close()
            p_aim.close()
            raise
        return cls(
            int(h_out[0]),
            parents=(p_aim, p_elf),
            owned_parents=(p_aim, p_elf),
            kind="aim+elf",
            field_name="aim+elf",
        )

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
        return cls(int(h_out[0]), kind="implicit", field_name="implicit")

    @classmethod
    def intersection(
        cls, p1: Partition, p2: Partition, *, common_refinement: bool = True
    ) -> Partition:
        ffi, lib = get_ffi_and_lib()
        op = BOOL_COMMON_REFINEMENT if common_refinement else BOOL_INTERSECTION
        h_out = ffi.new("librsbint_handle_t *")
        check_status(lib.librsbint_create_partition_boolean(op, p1.handle, p2.handle, h_out))
        if common_refinement and p1.kind == "aim" and p2.kind == "elf":
            comb_kind = "aim+elf"
        else:
            comb_kind = f"{p1.kind}+{p2.kind}" if common_refinement else "boolean"
        return cls(int(h_out[0]), parents=(p1, p2), kind=comb_kind, field_name=comb_kind)

    @classmethod
    def union(cls, p1: Partition, p2: Partition) -> Partition:
        ffi, lib = get_ffi_and_lib()
        h_out = ffi.new("librsbint_handle_t *")
        check_status(
            lib.librsbint_create_partition_boolean(BOOL_UNION, p1.handle, p2.handle, h_out)
        )
        return cls(
            int(h_out[0]), parents=(p1, p2), kind="boolean", field_name=f"{p1.kind}|{p2.kind}"
        )

    @classmethod
    def difference(cls, p1: Partition, p2: Partition) -> Partition:
        ffi, lib = get_ffi_and_lib()
        h_out = ffi.new("librsbint_handle_t *")
        check_status(
            lib.librsbint_create_partition_boolean(BOOL_DIFFERENCE, p1.handle, p2.handle, h_out)
        )
        return cls(
            int(h_out[0]), parents=(p1, p2), kind="boolean", field_name=f"{p1.kind}-{p2.kind}"
        )

    def __and__(self, other: Partition) -> Partition:
        return Partition.intersection(self, other, common_refinement=True)

    def __or__(self, other: Partition) -> Partition:
        return Partition.union(self, other)

    def __sub__(self, other: Partition) -> Partition:
        return Partition.difference(self, other)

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

    def basin_labels(self, system: System, basin_ids: np.ndarray | None = None) -> list[str]:
        """Return chemical basin labels aligned with ``basin_ids`` (or all discovered basins)."""
        if self.kind == "aim":
            attr = self.attractors()
            ids_all = attr["basin_ids"]
            coords_all = attr["coords"]
            id_to_lbl: dict[int, str] = {}
            for bid, pos in zip(ids_all, coords_all, strict=True):
                dists = np.linalg.norm(system.coords_bohr - pos[None, :], axis=1)
                k = int(np.argmin(dists))
                if float(dists[k]) < 0.45:
                    id_to_lbl[int(bid)] = f"{_atom_sym(int(system.atomic_numbers[k]))}{k + 1}"
                else:
                    id_to_lbl[int(bid)] = f"NNA({int(bid)})"
            target_ids = ids_all if basin_ids is None else basin_ids
            return [id_to_lbl.get(int(b), f"B{int(b)}") for b in target_ids]

        if self.kind == "elf":
            from .elf import classify_elf_basins

            attr = self.attractors()
            lbls_all, _ = classify_elf_basins(system, attr)
            id_to_lbl = {int(b): lbl for b, lbl in zip(attr["basin_ids"], lbls_all, strict=True)}
            target_ids = attr["basin_ids"] if basin_ids is None else basin_ids
            return [id_to_lbl.get(int(b), f"ELF({int(b)})") for b in target_ids]

        if len(self._parents) == 2 and basin_ids is not None:
            p1, p2 = self._parents
            b1_arr = np.array([int(c) >> 31 for c in basin_ids], dtype=np.int64)
            b2_arr = np.array([int(c) & 0x7FFFFFFF for c in basin_ids], dtype=np.int64)
            if np.all(b1_arr > 0) and np.all(b2_arr > 0):
                l1 = p1.basin_labels(system, b1_arr)
                l2 = p2.basin_labels(system, b2_arr)
                return [f"{a} ∩ {b}" for a, b in zip(l1, l2, strict=True)]

        target_ids = self.attractors()["basin_ids"] if basin_ids is None else basin_ids
        prefix = self.kind.upper() if self.kind else "B"
        return [f"{prefix}({int(b)})" for b in target_ids]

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
            for parent in getattr(self, "_owned_parents", ()):
                with contextlib.suppress(Exception):
                    parent.close()
            check_status(rc)

    def __enter__(self) -> Partition:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", 0) != 0:
            with contextlib.suppress(Exception):
                self.close()
