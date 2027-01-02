"""Partition and basin Python wrappers (AIM/QTAIM, ELF, AIM+ELF, scalar fields, booleans)."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import numpy as np

from ._common import (
    NUCLEUS_MATCH_TOL_BOHR,
    REFINEMENT_SHIFT,
    decode_refinement_ids,
    element_symbol,
)
from ._ffi import _OwnedHandle, check_status, get_ffi_and_lib
from .groups import (
    BasinGroups as BasinGroups,
)
from .groups import (
    BasinGroupSpec as BasinGroupSpec,
)
from .groups import (
    BasinInfo as BasinInfo,
)
from .groups import (
    PartitionReport as PartitionReport,
)
from .model import ElectronicState, GaussianBasis, System
from .topology import (
    _CP_TYPE_LABELS,
)
from .topology import (
    CriticalPointInfo as CriticalPointInfo,
)
from .topology import (
    CriticalPointReport as CriticalPointReport,
)

if TYPE_CHECKING:
    from .symmetry import BasinSymmetry

CLASS_OK = 0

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


def _atom_label(system: System, atom_idx: int) -> str:
    return f"{element_symbol(int(system.atomic_numbers[atom_idx]))}{atom_idx + 1}"


def _as_vec3(arr: np.ndarray, name: str) -> np.ndarray:
    v = np.ascontiguousarray(arr, dtype=np.float64)
    if v.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {v.shape}")
    return v


def _unpack_wf_or_sbs(
    first: Any,
    basis: GaussianBasis | None = None,
    state: ElectronicState | None = None,
    *,
    require_basis: bool = True,
) -> tuple[System, Any, ElectronicState]:
    """Accept either a Wavefunction bundle or explicit (system, basis, state) handles."""
    if hasattr(first, "system") and hasattr(first, "basis") and hasattr(first, "state"):
        if basis is not None or state is not None:
            raise TypeError("Pass either Wavefunction alone or (system, basis, state), not both")
        if require_basis and first.basis is None:
            raise TypeError("This operation requires a GaussianBasis")
        return first.system, first.basis, first.state
    if isinstance(first, System) and state is not None and (not require_basis or basis is not None):
        return first, basis, state
    raise TypeError("Expected either a Wavefunction object or (system, basis, state) handles")


def _unpack_wf_and_partition(
    wf_or_system: Any,
    basis_or_partition: Any,
    state: ElectronicState | None = None,
    partition: Partition | None = None,
    *,
    caller: str,
    require_basis: bool = True,
) -> tuple[Any | None, System, Any, ElectronicState, Partition]:
    """Unpack ``(wf, partition)`` or ``(system, basis, state, partition)`` with strict checking."""
    if hasattr(wf_or_system, "system") and hasattr(wf_or_system, "basis"):
        if state is not None:
            raise TypeError(f"{caller}: unexpected state argument when passing Wavefunction")
        if isinstance(basis_or_partition, Partition):
            if partition is not None:
                raise TypeError(f"{caller}: duplicate Partition argument")
            part = basis_or_partition
        elif basis_or_partition is None and partition is not None:
            part = partition
        else:
            raise TypeError(f"{caller}: expected Partition as second argument with Wavefunction")
        if require_basis and wf_or_system.basis is None:
            raise TypeError(f"{caller}: requires a GaussianBasis")
        return wf_or_system, wf_or_system.system, wf_or_system.basis, wf_or_system.state, part
    system, basis, st = _unpack_wf_or_sbs(
        wf_or_system, basis_or_partition, state, require_basis=require_basis
    )
    if partition is None:
        raise TypeError(f"Missing Partition argument in {caller}")
    return None, system, basis, st, partition


def _default_bbox(
    system: System,
    bbox_min: np.ndarray | None,
    bbox_max: np.ndarray | None,
    pad: float,
) -> tuple[np.ndarray, np.ndarray]:
    bmin = (
        np.ascontiguousarray(system.coords_bohr.min(axis=0) - pad, dtype=np.float64)
        if bbox_min is None
        else _as_vec3(bbox_min, "bbox_min")
    )
    bmax = (
        np.ascontiguousarray(system.coords_bohr.max(axis=0) + pad, dtype=np.float64)
        if bbox_max is None
        else _as_vec3(bbox_max, "bbox_max")
    )
    return bmin, bmax


class Partition(_OwnedHandle):
    """3D real-space domain partition backed by a Fortran ``partition_t`` handle."""

    def __init__(
        self,
        handle: int,
        parents: tuple[Partition, ...] = (),
        *,
        kind: str = "generic",
        field_name: str = "",
        owned_parents: tuple[Any, ...] = (),
    ) -> None:
        self._handle = int(handle)
        self._parents = parents
        self._owned_parents = owned_parents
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
        """Create a real-space partition from any built-in scalar field or ``"aim+elf"``."""
        if hasattr(wf_or_system, "system") and hasattr(wf_or_system, "basis"):
            system, basis, st = wf_or_system.system, wf_or_system.basis, wf_or_system.state
            resolved_field = field if field is not None else str(field_or_basis)
        else:
            if not isinstance(wf_or_system, System) or (
                field_or_basis is not None and not isinstance(field_or_basis, GaussianBasis)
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
                0 if basis is None else basis.handle,
                st.handle,
                ffi.from_buffer("const double *", bmin),
                ffi.from_buffer("const double *", bmax),
                int(ng),
                h_out,
            )
        )
        return cls(int(h_out[0]), kind=canonical_kind, field_name=canonical_kind)

    @classmethod
    def from_grid(
        cls,
        system: System,
        periodic_grid: Any,
        *,
        ngrid_axis: int = 11,
        use_log_flow: bool = True,
        kind: str = "aim",
        owns_grid: bool = False,
    ) -> Partition:
        """Create a real-space partition directly from a periodic B-spline grid handle."""
        ffi, lib = get_ffi_and_lib()
        h_out = ffi.new("librsbint_handle_t *")
        check_status(
            lib.librsbint_create_partition_grid(
                system.handle,
                periodic_grid.handle,
                int(ngrid_axis),
                1 if use_log_flow else 0,
                h_out,
            )
        )
        owned = (periodic_grid,) if owns_grid else ()
        return cls(int(h_out[0]), kind=kind, field_name=kind, owned_parents=owned)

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
        return cls.from_field(
            system,
            bas,
            st,
            field="aim",
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            ngrid_axis=ngrid_axis,
        )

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
        return cls.from_field(
            system,
            bas,
            st,
            field="elf",
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            ngrid_axis=ngrid_axis,
        )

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
        p_elf: Partition | None = None
        try:
            p_elf = cls.elf(
                system, bas, st, bbox_min=bbox_min, bbox_max=bbox_max, ngrid_axis=elf_ngrid_axis
            )
            ffi, lib = get_ffi_and_lib()
            h_out = ffi.new("librsbint_handle_t *")
            check_status(
                lib.librsbint_create_partition_boolean(
                    BOOL_COMMON_REFINEMENT, p_aim.handle, p_elf.handle, h_out
                )
            )
        except Exception:
            if p_elf is not None:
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
        bmin = _as_vec3(bbox_min, "bbox_min")
        bmax = _as_vec3(bbox_max, "bbox_max")
        c1 = _as_vec3(center1, "center1")
        rad = _as_vec3(radii, "radii")
        c2 = _as_vec3(center2, "center2") if center2 is not None else None
        nrm = _as_vec3(normal, "normal") if normal is not None else None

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
    def _boolean(
        cls, op: int, p1: Partition, p2: Partition, kind: str, field_name: str
    ) -> Partition:
        ffi, lib = get_ffi_and_lib()
        h_out = ffi.new("librsbint_handle_t *")
        check_status(lib.librsbint_create_partition_boolean(op, p1.handle, p2.handle, h_out))
        return cls(int(h_out[0]), parents=(p1, p2), kind=kind, field_name=field_name)

    @classmethod
    def intersection(
        cls, p1: Partition, p2: Partition, *, common_refinement: bool = True
    ) -> Partition:
        op = BOOL_COMMON_REFINEMENT if common_refinement else BOOL_INTERSECTION
        comb_kind = f"{p1.kind}+{p2.kind}" if common_refinement else "boolean"
        return cls._boolean(op, p1, p2, comb_kind, comb_kind)

    @classmethod
    def union(cls, p1: Partition, p2: Partition) -> Partition:
        return cls._boolean(BOOL_UNION, p1, p2, "boolean", f"{p1.kind}|{p2.kind}")

    @classmethod
    def difference(cls, p1: Partition, p2: Partition) -> Partition:
        return cls._boolean(BOOL_DIFFERENCE, p1, p2, "boolean", f"{p1.kind}-{p2.kind}")

    def __and__(self, other: Partition) -> Partition:
        return Partition.intersection(self, other, common_refinement=True)

    def __or__(self, other: Partition) -> Partition:
        return Partition.union(self, other)

    def __sub__(self, other: Partition) -> Partition:
        return Partition.difference(self, other)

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

    def basin_labels(
        self,
        system: System,
        basin_ids: np.ndarray | None = None,
        *,
        _attr: dict[str, np.ndarray] | None = None,
        _elf_labels: list[str] | None = None,
    ) -> list[str]:
        """Return chemical basin labels aligned with ``basin_ids`` (or all discovered basins)."""
        if self.kind == "aim":
            attr = self.attractors() if _attr is None else _attr
            ids_all = attr["basin_ids"]
            coords_all = attr["coords"]
            # Assign each nucleus exclusively to its single closest attractor within tolerance
            best_for_atom: dict[int, tuple[float, int]] = {}
            lat = getattr(system, "lattice_bohr", None)
            pbc = getattr(system, "pbc", (False, False, False))
            lat_inv = np.linalg.inv(lat) if (lat is not None and any(pbc)) else None
            for bid, pos in zip(ids_all, coords_all, strict=True):
                diff = system.coords_bohr - pos[None, :]
                if lat is not None and lat_inv is not None:
                    frac = diff @ lat_inv
                    for ax in range(3):
                        if pbc[ax]:
                            frac[:, ax] -= np.round(frac[:, ax])
                    diff = frac @ lat
                dists = np.linalg.norm(diff, axis=1)
                k = int(np.argmin(dists))
                dk = float(dists[k])
                if dk < NUCLEUS_MATCH_TOL_BOHR and (
                    k not in best_for_atom or dk < best_for_atom[k][0]
                ):
                    best_for_atom[k] = (dk, int(bid))
            bid_to_atom = {bid: k for k, (_, bid) in best_for_atom.items()}
            id_to_lbl = {
                int(bid): (
                    _atom_label(system, bid_to_atom[int(bid)])
                    if int(bid) in bid_to_atom
                    else f"NNA({int(bid)})"
                )
                for bid in ids_all
            }
            target_ids = ids_all if basin_ids is None else basin_ids
            return [id_to_lbl.get(int(b), f"B{int(b)}") for b in target_ids]

        if self.kind == "elf":
            from .elf import classify_elf_basins

            attr = self.attractors() if _attr is None else _attr
            lbls_all = classify_elf_basins(system, attr)[0] if _elf_labels is None else _elf_labels
            id_to_lbl = {int(b): lbl for b, lbl in zip(attr["basin_ids"], lbls_all, strict=True)}
            target_ids = attr["basin_ids"] if basin_ids is None else basin_ids
            return [id_to_lbl.get(int(b), f"ELF({int(b)})") for b in target_ids]

        if len(self._parents) == 2 and basin_ids is not None:
            p1, p2 = self._parents
            b1_arr, b2_arr = decode_refinement_ids(basin_ids)
            if np.all(b1_arr > 0) and np.all(b2_arr > 0):
                l1 = p1.basin_labels(system, b1_arr)
                l2 = p2.basin_labels(system, b2_arr)
                return [f"{a} ∩ {b}" for a, b in zip(l1, l2, strict=True)]

        target_ids = (
            (self.attractors() if _attr is None else _attr)["basin_ids"]
            if basin_ids is None
            else basin_ids
        )
        prefix = self.kind.upper() if self.kind else "B"
        return [f"{prefix}({int(b)})" for b in target_ids]

    def describe(
        self,
        wf_or_system: Any,
        basis: GaussianBasis | None = None,
        state: ElectronicState | None = None,
        *,
        grid: Any | None = None,
        include_1e: bool = False,
        atol: float = 1e-3,
        max_depth: int = 5,
        max_points: int = 30000,
        rule_order: int = 3,
        duffy_order: int = 6,
        max_basins: int = 512,
    ) -> PartitionReport:
        """Inspect discovered basins (IDs, labels, coords, nuclear mapping, optional 1e stats)."""
        system, bas, st = _unpack_wf_or_sbs(wf_or_system, basis, state)
        attr = self.attractors()
        attr_ids = attr["basin_ids"]
        attr_coords = attr["coords"]
        attr_vals = attr["values"]

        if attr_ids.size == 0 and grid is None and not include_1e:
            raise ValueError(
                f"Partition {self.kind!r} has no standalone attractors (e.g. boolean / aim+elf "
                "common refinement); pass grid=... or include_1e=True to enumerate basins."
            )

        res1e: dict[str, Any] | None = None
        diag: dict[str, float] = {}
        if grid is not None or include_1e:
            from .integrate import Grid, integrate_1e

            owns_grid = grid is None
            active_grid = (
                Grid.build(
                    system,
                    bas,
                    st,
                    self,
                    atol=atol,
                    max_depth=max_depth,
                    max_points=max_points,
                    rule_order=rule_order,
                )
                if owns_grid
                else grid
            )
            assert active_grid is not None
            try:
                res1e = integrate_1e(
                    active_grid,
                    self,
                    system,
                    bas,
                    st,
                    duffy_order=duffy_order,
                    max_basins=max_basins,
                )
                ginfo = active_grid.info()
                diag = {
                    "unassigned_electrons": float(res1e["unassigned_electrons"]),
                    "tail_electrons": float(res1e["tail_electrons"]),
                    "nq": float(ginfo["nq"]),
                    "ncells": float(ginfo["ncells"]),
                }
            finally:
                if owns_grid:
                    active_grid.close()

        all_id_set: set[int] = {int(b) for b in attr_ids}
        res1e_idx: dict[int, int] = {}
        if res1e is not None:
            r_bids = np.asarray(res1e["basin_ids"], dtype=np.int64)
            for idx, bid in enumerate(r_bids):
                ib = int(bid)
                all_id_set.add(ib)
                res1e_idx[ib] = idx
        sorted_ids = np.array(sorted(all_id_set), dtype=np.int64)

        attr_map: dict[int, tuple[np.ndarray, float]] = {
            int(attr_ids[i]): (attr_coords[i].copy(), float(attr_vals[i]))
            for i in range(attr_ids.size)
        }

        elf_labels_all: list[str] | None = None
        elf_cat_map: dict[int, str] = {}
        if self.kind == "elf" and attr_ids.size > 0:
            from .elf import classify_elf_basins

            elf_labels_all, syn_types = classify_elf_basins(system, attr)
            elf_cat_map = {int(attr_ids[i]): syn_types[i] for i in range(attr_ids.size)}

        labels = self.basin_labels(system, sorted_ids, _attr=attr, _elf_labels=elf_labels_all)

        natom = system.natom
        atom_to_basin: dict[int, int] = {}
        unmatched_atoms: list[int] = []
        if natom > 0:
            cls_nuc = self.classify(system.coords_bohr)
            nuc_bids = cls_nuc["basin_ids"]
            nuc_sts = cls_nuc["statuses"]
            for k in range(natom):
                bid_k = int(nuc_bids[k])
                if int(nuc_sts[k]) == CLASS_OK and bid_k in all_id_set:
                    atom_to_basin[k] = bid_k
                elif self.kind == "aim" and attr_ids.size > 0:
                    dists = np.linalg.norm(attr_coords - system.coords_bohr[k][None, :], axis=1)
                    j_min = int(np.argmin(dists))
                    if float(dists[j_min]) < NUCLEUS_MATCH_TOL_BOHR:
                        atom_to_basin[k] = int(attr_ids[j_min])
                    else:
                        unmatched_atoms.append(k)
                else:
                    unmatched_atoms.append(k)

        basin_to_nuc: dict[int, int] = {}
        for k, bid_k in atom_to_basin.items():
            basin_to_nuc.setdefault(bid_k, k)

        aim_parent_atom: dict[int, int] = {}
        if len(self._parents) == 2 and self._parents[0].kind == "aim" and natom > 0:
            p_attr = self._parents[0].attractors()
            for bid_p, pos_p in zip(p_attr["basin_ids"], p_attr["coords"], strict=True):
                dists = np.linalg.norm(system.coords_bohr - pos_p[None, :], axis=1)
                k_near = int(np.argmin(dists))
                if float(dists[k_near]) < NUCLEUS_MATCH_TOL_BOHR:
                    aim_parent_atom[int(bid_p)] = k_near

        basins: list[BasinInfo] = []
        non_nuclear: list[int] = []
        for idx, bid in enumerate(sorted_ids):
            ib = int(bid)
            coords, fval = attr_map.get(ib, (None, None))

            near: list[tuple[int, str, float]] = []
            if coords is not None and natom > 0:
                dists = np.linalg.norm(system.coords_bohr - coords[None, :], axis=1)
                for k_idx in np.argsort(dists)[: min(2, natom)]:
                    ki = int(k_idx)
                    near.append((ki, _atom_label(system, ki), float(dists[ki])))
            elif len(self._parents) == 2 and (ib >> REFINEMENT_SHIFT) in aim_parent_atom:
                ki = aim_parent_atom[ib >> REFINEMENT_SHIFT]
                near.append((ki, _atom_label(system, ki), float("nan")))

            nuc_idx = basin_to_nuc.get(ib)
            if self.kind == "aim":
                cat = "nuclear" if nuc_idx is not None else "nna"
            elif self.kind == "elf":
                cat = elf_cat_map.get(ib, "elf")
            elif len(self._parents) == 2:
                cat = "intersection"
            else:
                cat = self.kind or "basin"

            if nuc_idx is None:
                non_nuclear.append(ib)

            pop = pa = pb = kt = None
            dip: np.ndarray | None = None
            if res1e is not None and ib in res1e_idx:
                ri = res1e_idx[ib]
                pa = float(res1e["pop_alpha"][ri])
                pb = float(res1e["pop_beta"][ri])
                pop = pa + pb
                kt = float(res1e["kinetic_tau"][ri])
                dip = np.asarray(res1e["dipoles"][ri], dtype=np.float64).copy()

            basins.append(
                BasinInfo(
                    basin_id=ib,
                    label=labels[idx],
                    category=cat,
                    coords_bohr=coords,
                    field_value=fval,
                    nearest_atoms=tuple(near),
                    nucleus_index=nuc_idx,
                    population=pop,
                    pop_alpha=pa,
                    pop_beta=pb,
                    kinetic_tau=kt,
                    dipole=dip,
                )
            )

        return PartitionReport(
            partition_kind=self.kind,
            basins=basins,
            atom_to_basin=atom_to_basin,
            unmatched_atoms=unmatched_atoms,
            non_nuclear_basins=non_nuclear,
            diagnostics=diag,
        )

    def symmetry(
        self,
        wf_or_system: Any,
        basis: GaussianBasis | None = None,
        state: ElectronicState | None = None,
        *,
        tol_bohr: float = 2e-3,
        tol_density: float = 1e-5,
        tol_basin_bohr: float = 0.20,
        verify_electronic: bool = True,
    ) -> BasinSymmetry | None:
        """Analyze verified point-group symmetry and basin orbits via ``libmolsymm``."""
        from .symmetry import analyze_basin_symmetry

        return analyze_basin_symmetry(
            wf_or_system,
            self,
            basis,
            state,
            tol_bohr=tol_bohr,
            tol_density=tol_density,
            tol_basin_bohr=tol_basin_bohr,
            verify_electronic=verify_electronic,
        )

    def critical_points(
        self,
        *,
        use_degree_audit: bool = True,
        max_cps: int = 512,
    ) -> CriticalPointReport:
        """Discover all critical points (attractors, BCPs, RCPs, CCPs) with Poincare-Hopf audit."""
        ffi, lib = get_ffi_and_lib()
        out_n = ffi.new("int32_t *")
        counts = np.zeros(5, dtype=np.int32)
        cp_types = np.zeros(max_cps, dtype=np.int32)
        cp_coords = np.zeros((max_cps, 3), dtype=np.float64)
        cp_vals = np.zeros(max_cps, dtype=np.float64)
        cp_eigs = np.zeros((max_cps, 3), dtype=np.float64)
        cp_bonds = np.zeros((max_cps, 2), dtype=np.int32)

        check_status(
            lib.librsbint_find_critical_points(
                self.handle,
                1 if use_degree_audit else 0,
                int(max_cps),
                out_n,
                ffi.from_buffer("int32_t *", counts),
                ffi.from_buffer("int32_t *", cp_types),
                ffi.from_buffer("double *", cp_coords),
                ffi.from_buffer("double *", cp_vals),
                ffi.from_buffer("double *", cp_eigs),
                ffi.from_buffer("int32_t *", cp_bonds),
            )
        )
        n = min(int(out_n[0]), int(max_cps))
        cps: list[CriticalPointInfo] = []
        for i in range(n):
            ctype_name, sig = _CP_TYPE_LABELS.get(int(cp_types[i]), ("unknown", "(?,?)"))
            bpair: tuple[int, int] | None = None
            if ctype_name == "bond" and cp_bonds[i, 0] > 0 and cp_bonds[i, 1] > 0:
                bpair = (int(cp_bonds[i, 0]) - 1, int(cp_bonds[i, 1]) - 1)
            cps.append(
                CriticalPointInfo(
                    cp_type=ctype_name,
                    signature=sig,
                    coords_bohr=cp_coords[i].copy(),
                    field_value=float(cp_vals[i]),
                    hessian_eigenvalues=cp_eigs[i].copy(),
                    bond_attractors=bpair,
                )
            )
        return CriticalPointReport(
            critical_points=cps,
            n_attractors=int(counts[0]),
            n_bonds=int(counts[1]),
            n_rings=int(counts[2]),
            n_cages=int(counts[3]),
            poincare_hopf_residual=int(counts[4]),
        )

    def classify(self, pts_bohr: np.ndarray) -> dict[str, np.ndarray]:
        ffi, lib = get_ffi_and_lib()
        pts = np.ascontiguousarray(pts_bohr, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("pts_bohr must have shape (npts, 3)")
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
