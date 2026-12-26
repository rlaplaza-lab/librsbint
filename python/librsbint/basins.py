"""Partition and basin Python wrappers (AIM/QTAIM, ELF, AIM+ELF, scalar fields, booleans)."""

from __future__ import annotations

import contextlib
import fnmatch
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ._ffi import check_status, get_ffi_and_lib
from .model import ElectronicState, GaussianBasis, System

BOHR_TO_ANGSTROM = 0.529177210903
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


def _atom_label(system: System, atom_idx: int) -> str:
    return f"{_atom_sym(int(system.atomic_numbers[atom_idx]))}{atom_idx + 1}"


@dataclass(frozen=True)
class BasinInfo:
    """Metadata and optional 1e observables for a single discovered real-space basin."""

    basin_id: int
    label: str
    category: str
    coords_bohr: np.ndarray | None = None
    field_value: float | None = None
    nearest_atoms: tuple[tuple[int, str, float], ...] = ()
    nucleus_index: int | None = None
    population: float | None = None
    pop_alpha: float | None = None
    pop_beta: float | None = None
    kinetic_tau: float | None = None
    dipole: np.ndarray | None = None

    @property
    def coords_angstrom(self) -> np.ndarray | None:
        if self.coords_bohr is None:
            return None
        return self.coords_bohr * BOHR_TO_ANGSTROM

    def to_dict(self) -> dict[str, Any]:
        return {
            "basin_id": int(self.basin_id),
            "label": self.label,
            "category": self.category,
            "coords_bohr": None
            if self.coords_bohr is None
            else [float(x) for x in self.coords_bohr],
            "field_value": None if self.field_value is None else float(self.field_value),
            "nearest_atoms": [
                {"atom_index": int(k), "label": lbl, "dist_bohr": float(d)}
                for k, lbl, d in self.nearest_atoms
            ],
            "nucleus_index": None if self.nucleus_index is None else int(self.nucleus_index),
            "population": None if self.population is None else float(self.population),
            "pop_alpha": None if self.pop_alpha is None else float(self.pop_alpha),
            "pop_beta": None if self.pop_beta is None else float(self.pop_beta),
            "kinetic_tau": None if self.kinetic_tau is None else float(self.kinetic_tau),
            "dipole": None if self.dipole is None else [float(x) for x in self.dipole],
        }


@dataclass(frozen=True)
class BasinGroups:
    """Validated named mapping of raw real-space basin IDs into fragment/target groups."""

    groups: dict[str, list[int]]
    labels: list[str]
    raw_basin_ids: np.ndarray
    raw_to_group: np.ndarray

    @property
    def n_groups(self) -> int:
        return len(self.labels)

    @classmethod
    def from_groups(cls, groups: Mapping[str, Sequence[int]]) -> BasinGroups:
        if not groups:
            raise ValueError("BasinGroups requires at least one named group")
        labels: list[str] = []
        clean_groups: dict[str, list[int]] = {}
        raw_ids: list[int] = []
        raw_map: list[int] = []
        seen: dict[int, str] = {}

        for g_idx, (name, members) in enumerate(groups.items(), start=1):
            g_name = str(name)
            unique_members: list[int] = []
            for bid in members:
                if isinstance(bid, bool):
                    raise TypeError(f"Invalid boolean basin_id in group {g_name!r}")
                ib = int(bid)
                if ib in seen:
                    if seen[ib] == g_name:
                        continue
                    raise ValueError(
                        f"Basin id {ib} assigned to multiple groups: {seen[ib]!r} and {g_name!r}"
                    )
                seen[ib] = g_name
                unique_members.append(ib)
                raw_ids.append(ib)
                raw_map.append(g_idx)
            if not unique_members:
                raise ValueError(f"Group {g_name!r} has no basins")
            labels.append(g_name)
            clean_groups[g_name] = unique_members

        return cls(
            groups=clean_groups,
            labels=labels,
            raw_basin_ids=np.ascontiguousarray(raw_ids, dtype=np.int64),
            raw_to_group=np.ascontiguousarray(raw_map, dtype=np.int32),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"groups": {k: [int(b) for b in v] for k, v in self.groups.items()}}

    def to_json(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return dest

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BasinGroups:
        raw = data.get("groups", data)
        if not isinstance(raw, Mapping):
            raise ValueError("Expected mapping of {group_name: [basin_id, ...]}")
        return cls.from_groups(raw)

    @classmethod
    def from_json(cls, path: str | Path) -> BasinGroups:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


@dataclass
class PartitionReport:
    """Structured inspection summary of discovered basins for analysis and IQA targeting."""

    partition_kind: str
    basins: list[BasinInfo]
    atom_to_basin: dict[int, int] = field(default_factory=dict)
    unmatched_atoms: list[int] = field(default_factory=list)
    non_nuclear_basins: list[int] = field(default_factory=list)
    diagnostics: dict[str, float] = field(default_factory=dict)

    @property
    def basin_ids(self) -> np.ndarray:
        return np.array([b.basin_id for b in self.basins], dtype=np.int64)

    @property
    def labels(self) -> list[str]:
        return [b.label for b in self.basins]

    def basin(self, key: int | str) -> BasinInfo:
        """Look up a single basin by exact label or integer ``basin_id``."""
        if isinstance(key, str):
            for b in self.basins:
                if b.label == key:
                    return b
            raise KeyError(f"Unknown basin label {key!r}; available: {self.labels}")
        ib = int(key)
        for b in self.basins:
            if b.basin_id == ib:
                return b
        raise KeyError(f"Unknown basin_id {ib}; available: {[b.basin_id for b in self.basins]}")

    def select(
        self,
        *,
        ids: Sequence[int] | None = None,
        labels: Sequence[str] | None = None,
        pattern: str | None = None,
        category: str | Sequence[str] | None = None,
        atoms: Sequence[int] | None = None,
        near_atoms: Sequence[int] | None = None,
        predicate: Callable[[BasinInfo], bool] | None = None,
    ) -> list[int]:
        """Return ``basin_id``s matching all supplied criteria in canonical report order."""
        candidates = list(self.basins)
        if ids is not None:
            id_set = {int(x) for x in ids}
            candidates = [b for b in candidates if b.basin_id in id_set]
        if labels is not None:
            lbl_set = set(labels)
            candidates = [b for b in candidates if b.label in lbl_set]
        if pattern is not None:
            candidates = [b for b in candidates if fnmatch.fnmatchcase(b.label, pattern)]
        if category is not None:
            cats = {category} if isinstance(category, str) else set(category)
            candidates = [b for b in candidates if b.category in cats]
        if atoms is not None:
            atom_bids: set[int] = set()
            missing_atoms: list[int] = []
            for a in atoms:
                ia = int(a)
                if ia not in self.atom_to_basin:
                    missing_atoms.append(ia)
                else:
                    atom_bids.add(self.atom_to_basin[ia])
            if missing_atoms:
                raise ValueError(
                    f"Atoms {missing_atoms} have no assigned basin in this {self.partition_kind!r} "
                    "partition"
                )
            candidates = [b for b in candidates if b.basin_id in atom_bids]
        if near_atoms is not None:
            na_set = {int(a) for a in near_atoms}
            candidates = [
                b for b in candidates if b.nearest_atoms and b.nearest_atoms[0][0] in na_set
            ]
        if predicate is not None:
            candidates = [b for b in candidates if predicate(b)]
        return [b.basin_id for b in candidates]

    def _resolve_target_item(self, item: int | str | BasinInfo) -> list[int]:
        if isinstance(item, BasinInfo):
            bid = int(item.basin_id)
            self.basin(bid)
            return [bid]
        if isinstance(item, bool):
            raise TypeError("Boolean value is not a valid basin target")
        if isinstance(item, (int, np.integer)):
            bid = int(item)
            self.basin(bid)
            return [bid]
        if isinstance(item, str):
            if any(ch in item for ch in ("*", "?", "[")):
                matches = self.select(pattern=item)
                if not matches:
                    raise ValueError(
                        f"Basin label pattern {item!r} matched no basins; available: {self.labels}"
                    )
                return matches
            return [self.basin(item).basin_id]
        raise TypeError(f"Unsupported basin target {item!r} of type {type(item).__name__}")

    def make_groups(
        self,
        spec: Mapping[str, Sequence[int | str | BasinInfo]],
        *,
        unmapped: str = "error",
        rest_label: str = "rest",
    ) -> BasinGroups:
        """Build a validated :class:`BasinGroups` mapping from named basin targets.

        Parameters
        ----------
        spec
            Mapping ``{group_name: [basin_id | exact_label | glob_pattern | BasinInfo, ...]}``.
        unmapped
            Policy for discovered basins not listed in ``spec``:
            ``"error"`` (default, prevents silent electron loss),
            ``"rest"`` (merges remaining basins into ``rest_label``), or
            ``"individual"`` (keeps each remaining basin as its own standalone group).
        """
        if unmapped not in ("error", "rest", "individual"):
            raise ValueError(
                f"Unknown unmapped policy {unmapped!r}; expected 'error', 'rest', or 'individual'"
            )
        if not spec:
            raise ValueError("Group specification must contain at least one named group")

        resolved: dict[str, list[int]] = {}
        assigned: dict[int, str] = {}
        for g_name, items in spec.items():
            name = str(g_name)
            g_bids: list[int] = []
            for item in items:
                for bid in self._resolve_target_item(item):
                    if bid in assigned:
                        if assigned[bid] == name:
                            continue
                        raise ValueError(
                            f"Basin {self.basin(bid).label!r} (id={bid}) assigned to multiple "
                            f"groups: {assigned[bid]!r} and {name!r}"
                        )
                    assigned[bid] = name
                    g_bids.append(bid)
            if not g_bids:
                raise ValueError(f"Group {name!r} resolved to zero basins")
            resolved[name] = g_bids

        remaining = [b for b in self.basins if b.basin_id not in assigned]
        if remaining:
            if unmapped == "error":
                rem_desc = [f"{b.label!r} (id={b.basin_id})" for b in remaining]
                raise ValueError(
                    f"Unmapped basins in {self.partition_kind!r} partition: {', '.join(rem_desc)}. "
                    "Include them explicitly or pass unmapped='rest' / unmapped='individual'."
                )
            if unmapped == "rest":
                if rest_label in resolved:
                    raise ValueError(
                        f"rest_label={rest_label!r} collides with an existing group name"
                    )
                resolved[rest_label] = [b.basin_id for b in remaining]
            else:
                for b in remaining:
                    lbl = b.label
                    if lbl in resolved:
                        lbl = f"{lbl}({b.basin_id})"
                    resolved[lbl] = [b.basin_id]

        return BasinGroups.from_groups(resolved)

    def group_by_atoms(
        self,
        atom_groups: Mapping[str, Sequence[int]],
        *,
        unmapped: str = "error",
        rest_label: str = "rest",
    ) -> BasinGroups:
        """Build :class:`BasinGroups` from 0-based atom indices (e.g. ``{"Fe": [0], "L": [1, 2]}``).

        Uses ``atom_to_basin`` nuclear ownership; any non-nuclear basins (AIM NNAs or ELF valence
        basins) are handled explicitly according to ``unmapped``.
        """
        spec: dict[str, list[int]] = {}
        for name, atom_idxs in atom_groups.items():
            bids: list[int] = []
            missing: list[int] = []
            for a in atom_idxs:
                ia = int(a)
                if ia not in self.atom_to_basin:
                    missing.append(ia)
                else:
                    bids.append(self.atom_to_basin[ia])
            if missing:
                raise ValueError(
                    f"Group {name!r} references atoms {missing} with no assigned basin in this "
                    f"{self.partition_kind!r} partition"
                )
            spec[str(name)] = bids
        return self.make_groups(spec, unmapped=unmapped, rest_label=rest_label)

    def summary_table(self, *, units: str = "bohr") -> str:
        """Format a readable table of all discovered basins for inspection before IQA."""
        ukey = units.strip().lower()
        if ukey in ("bohr", "a0", "au"):
            scale = 1.0
            u_lbl = "bohr"
        elif ukey in ("angstrom", "ang", "a"):
            scale = BOHR_TO_ANGSTROM
            u_lbl = "A"
        else:
            raise ValueError(f"Unknown units {units!r}; expected 'bohr' or 'angstrom'")

        has_1e = any(b.population is not None for b in self.basins)
        hdr = (
            f"Partition: {self.partition_kind} | Basins: {len(self.basins)} | "
            f"Non-nuclear: {len(self.non_nuclear_basins)}"
        )
        cols = (
            f"{'ID':>8s} {'Label':<18s} {'Type':<12s} "
            f"{f'x({u_lbl})':>8s} {f'y({u_lbl})':>8s} {f'z({u_lbl})':>8s} "
            f"{'Field':>8s} {'Nearest':<18s}"
        )
        if has_1e:
            cols += f" {'N(e)':>8s} {'T_tau(Eh)':>10s}"
        sep = "-" * len(cols)
        lines = [hdr, cols, sep]

        for b in self.basins:
            if b.coords_bohr is not None:
                c = b.coords_bohr * scale
                c_str = f"{c[0]:8.3f} {c[1]:8.3f} {c[2]:8.3f}"
            else:
                c_str = f"{'--':>8s} {'--':>8s} {'--':>8s}"
            f_str = f"{b.field_value:8.3f}" if b.field_value is not None else f"{'--':>8s}"
            if b.nearest_atoms:
                near_str = ",".join(f"{lbl}({d * scale:.2f})" for _, lbl, d in b.nearest_atoms[:2])
            else:
                near_str = "--"
            row = (
                f"{b.basin_id:>8d} {b.label:<18s} {b.category:<12s} {c_str} {f_str} {near_str:<18s}"
            )
            if has_1e:
                p_str = f"{b.population:8.4f}" if b.population is not None else f"{'--':>8s}"
                t_str = f"{b.kinetic_tau:10.4f}" if b.kinetic_tau is not None else f"{'--':>10s}"
                row += f" {p_str} {t_str}"
            lines.append(row)

        lines.append(sep)
        footer_parts: list[str] = []
        if has_1e:
            tot_n = sum(b.population for b in self.basins if b.population is not None)
            footer_parts.append(f"Total N = {tot_n:.5f} e")
            if "unassigned_electrons" in self.diagnostics:
                footer_parts.append(f"Unassigned = {self.diagnostics['unassigned_electrons']:.2e}")
        if self.non_nuclear_basins:
            nna_lbls = [self.basin(bid).label for bid in self.non_nuclear_basins]
            preview = ", ".join(nna_lbls[:6]) + (" ..." if len(nna_lbls) > 6 else "")
            footer_parts.append(f"Non-nuclear basins ({len(nna_lbls)}): {preview}")
        if self.unmatched_atoms:
            footer_parts.append(f"Unmatched atoms (0-based): {self.unmatched_atoms}")
        if footer_parts:
            lines.append(" | ".join(footer_parts))
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary_table()

    def to_dict(self) -> dict[str, Any]:
        return {
            "partition_kind": self.partition_kind,
            "basins": [b.to_dict() for b in self.basins],
            "atom_to_basin": {str(k): int(v) for k, v in self.atom_to_basin.items()},
            "unmatched_atoms": [int(k) for k in self.unmatched_atoms],
            "non_nuclear_basins": [int(b) for b in self.non_nuclear_basins],
            "diagnostics": {str(k): float(v) for k, v in self.diagnostics.items()},
        }

    def to_json(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return dest

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PartitionReport:
        basins: list[BasinInfo] = []
        for entry in data.get("basins", []):
            cb = entry.get("coords_bohr")
            dp = entry.get("dipole")
            near = tuple(
                (int(n["atom_index"]), str(n["label"]), float(n["dist_bohr"]))
                for n in entry.get("nearest_atoms", [])
            )
            basins.append(
                BasinInfo(
                    basin_id=int(entry["basin_id"]),
                    label=str(entry["label"]),
                    category=str(entry["category"]),
                    coords_bohr=None if cb is None else np.asarray(cb, dtype=np.float64),
                    field_value=None
                    if entry.get("field_value") is None
                    else float(entry["field_value"]),
                    nearest_atoms=near,
                    nucleus_index=None
                    if entry.get("nucleus_index") is None
                    else int(entry["nucleus_index"]),
                    population=None
                    if entry.get("population") is None
                    else float(entry["population"]),
                    pop_alpha=None if entry.get("pop_alpha") is None else float(entry["pop_alpha"]),
                    pop_beta=None if entry.get("pop_beta") is None else float(entry["pop_beta"]),
                    kinetic_tau=None
                    if entry.get("kinetic_tau") is None
                    else float(entry["kinetic_tau"]),
                    dipole=None if dp is None else np.asarray(dp, dtype=np.float64),
                )
            )
        return cls(
            partition_kind=str(data.get("partition_kind", "generic")),
            basins=basins,
            atom_to_basin={int(k): int(v) for k, v in data.get("atom_to_basin", {}).items()},
            unmatched_atoms=[int(k) for k in data.get("unmatched_atoms", [])],
            non_nuclear_basins=[int(b) for b in data.get("non_nuclear_basins", [])],
            diagnostics={str(k): float(v) for k, v in data.get("diagnostics", {}).items()},
        )

    @classmethod
    def from_json(cls, path: str | Path) -> PartitionReport:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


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
        """Inspect discovered basins (IDs, labels, coords, nuclear mapping, optional 1e stats).

        For scalar-field partitions (``aim``, ``elf``, ``tau``, ``neg_lap_rho``, etc.), calling
        ``part.describe(wf)`` returns immediately from attractor analysis. Pass ``grid=...`` (or
        ``include_1e=True``) to include integrated electron populations/kinetic energies and to
        enumerate composite basins for ``aim+elf`` / boolean partitions.
        """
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

        # Optional 1e integration (reuses supplied grid or builds a lightweight inspection grid)
        res1e: dict[str, Any] | None = None
        diag: dict[str, float] = {}
        if grid is not None or include_1e:
            from .integrate import Grid, integrate_1e

            owns_grid = grid is None
            if grid is None:
                active_grid = Grid.build(
                    system,
                    bas,
                    st,
                    self,
                    atol=atol,
                    max_depth=max_depth,
                    max_points=max_points,
                    rule_order=rule_order,
                )
            else:
                active_grid = grid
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

        # Union of attractor IDs and 1e-populated basin IDs (sorted ascending)
        all_id_set: set[int] = {int(b) for b in attr_ids}
        res1e_idx: dict[int, int] = {}
        if res1e is not None:
            r_bids = np.asarray(res1e["basin_ids"], dtype=np.int64)
            for idx, bid in enumerate(r_bids):
                ib = int(bid)
                all_id_set.add(ib)
                res1e_idx[ib] = idx
        sorted_ids = np.array(sorted(all_id_set), dtype=np.int64)

        # Attractor metadata lookup
        attr_map: dict[int, tuple[np.ndarray, float]] = {
            int(attr_ids[i]): (attr_coords[i].copy(), float(attr_vals[i]))
            for i in range(attr_ids.size)
        }
        labels = self.basin_labels(system, sorted_ids)

        # Category per basin
        elf_cat_map: dict[int, str] = {}
        if self.kind == "elf" and attr_ids.size > 0:
            from .elf import classify_elf_basins

            _, syn_types = classify_elf_basins(system, attr)
            elf_cat_map = {int(attr_ids[i]): syn_types[i] for i in range(attr_ids.size)}

        # Nuclear ownership mapping via classify() + AIM nearest-attractor fallback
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
                    if float(dists[j_min]) < 0.45:
                        atom_to_basin[k] = int(attr_ids[j_min])
                    else:
                        unmatched_atoms.append(k)
                else:
                    unmatched_atoms.append(k)

        basin_to_nuc: dict[int, int] = {}
        for k, bid_k in atom_to_basin.items():
            basin_to_nuc.setdefault(bid_k, k)

        # Parent AIM attractor lookup for aim+elf nearest-atom hints
        aim_parent_atom: dict[int, int] = {}
        if len(self._parents) == 2 and self._parents[0].kind == "aim":
            p_aim = self._parents[0]
            p_attr = p_aim.attractors()
            for bid_p, pos_p in zip(p_attr["basin_ids"], p_attr["coords"], strict=True):
                if natom > 0:
                    dists = np.linalg.norm(system.coords_bohr - pos_p[None, :], axis=1)
                    k_near = int(np.argmin(dists))
                    if float(dists[k_near]) < 0.45:
                        aim_parent_atom[int(bid_p)] = k_near

        basins: list[BasinInfo] = []
        non_nuclear: list[int] = []
        for idx, bid in enumerate(sorted_ids):
            ib = int(bid)
            coords: np.ndarray | None = None
            fval: float | None = None
            if ib in attr_map:
                coords, fval = attr_map[ib]

            near: list[tuple[int, str, float]] = []
            if coords is not None and natom > 0:
                dists = np.linalg.norm(system.coords_bohr - coords[None, :], axis=1)
                order = np.argsort(dists)
                for k_idx in order[: min(2, natom)]:
                    ki = int(k_idx)
                    near.append((ki, _atom_label(system, ki), float(dists[ki])))
            elif len(self._parents) == 2 and (ib >> 31) in aim_parent_atom:
                ki = aim_parent_atom[ib >> 31]
                near.append((ki, _atom_label(system, ki), 0.0))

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

            pop: float | None = None
            pa: float | None = None
            pb: float | None = None
            kt: float | None = None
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
