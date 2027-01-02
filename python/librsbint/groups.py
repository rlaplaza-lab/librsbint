"""Basin metadata, grouping specifications, and partition discovery reports."""

from __future__ import annotations

import fnmatch
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ._common import BOHR_TO_ANGSTROM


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
        return None if self.coords_bohr is None else self.coords_bohr * BOHR_TO_ANGSTROM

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
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class PartitionReport:
    """Structured inspection summary of discovered basins for analysis and IQA targeting."""

    partition_kind: str
    basins: list[BasinInfo]
    atom_to_basin: dict[int, int] = field(default_factory=dict)
    unmatched_atoms: list[int] = field(default_factory=list)
    non_nuclear_basins: list[int] = field(default_factory=list)
    diagnostics: dict[str, float] = field(default_factory=dict)
    _by_id: dict[int, BasinInfo] = field(init=False, repr=False, compare=False)
    _by_label: dict[str, BasinInfo] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._by_id = {b.basin_id: b for b in self.basins}
        self._by_label = {}
        for b in self.basins:
            self._by_label.setdefault(b.label, b)

    @property
    def basin_ids(self) -> np.ndarray:
        return np.array([b.basin_id for b in self.basins], dtype=np.int64)

    @property
    def labels(self) -> list[str]:
        return [b.label for b in self.basins]

    def basin(self, key: int | str) -> BasinInfo:
        """Look up a single basin by exact label or integer ``basin_id``."""
        if isinstance(key, str):
            found = self._by_label.get(key)
            if found is None:
                raise KeyError(f"Unknown basin label {key!r}; available: {self.labels}")
            return found
        ib = int(key)
        found = self._by_id.get(ib)
        if found is None:
            raise KeyError(f"Unknown basin_id {ib}; available: {[b.basin_id for b in self.basins]}")
        return found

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
            missing_atoms = [int(a) for a in atoms if int(a) not in self.atom_to_basin]
            if missing_atoms:
                raise ValueError(
                    f"Atoms {missing_atoms} have no assigned basin in this {self.partition_kind!r} "
                    "partition"
                )
            for a in atoms:
                atom_bids.add(self.atom_to_basin[int(a)])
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
        """Build a validated :class:`BasinGroups` mapping from named basin targets."""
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
                    lbl = b.label if b.label not in resolved else f"{b.label}({b.basin_id})"
                    resolved[lbl] = [b.basin_id]

        return BasinGroups.from_groups(resolved)

    def group_by_atoms(
        self,
        atom_groups: Mapping[str, Sequence[int]],
        *,
        unmapped: str = "error",
        rest_label: str = "rest",
    ) -> BasinGroups:
        """Build :class:`BasinGroups` from 0-based atom indices."""
        spec: dict[str, list[int]] = {}
        for name, atom_idxs in atom_groups.items():
            missing = [int(a) for a in atom_idxs if int(a) not in self.atom_to_basin]
            if missing:
                raise ValueError(
                    f"Group {name!r} references atoms {missing} with no assigned basin in this "
                    f"{self.partition_kind!r} partition"
                )
            spec[str(name)] = [self.atom_to_basin[int(a)] for a in atom_idxs]
        return self.make_groups(spec, unmapped=unmapped, rest_label=rest_label)

    def summary_table(self, *, units: str = "bohr") -> str:
        """Format a readable table of all discovered basins for inspection before IQA."""
        ukey = units.strip().lower()
        if ukey in ("bohr", "a0", "au"):
            scale, u_lbl = 1.0, "bohr"
        elif ukey in ("angstrom", "ang", "a"):
            scale, u_lbl = BOHR_TO_ANGSTROM, "A"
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
                near_str = ",".join(
                    lbl if np.isnan(d) else f"{lbl}({d * scale:.2f})"
                    for _, lbl, d in b.nearest_atoms[:2]
                )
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


BasinGroupSpec = (
    BasinGroups
    | Mapping[str, Sequence[int | str | BasinInfo]]
    | Mapping[int, int]
    | Sequence[Sequence[int]]
)
