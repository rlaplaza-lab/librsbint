"""Structured IQA results container with component queries, audits, and HDF5 serialization."""

from __future__ import annotations

import fnmatch
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

from ._common import (
    POP_FLOOR,
    atomic_hdf5_write,
    decode_hdf5_attr,
    decode_hdf5_str_array,
    decode_refinement_ids,
    write_hdf5_provenance,
    write_hdf5_strings,
)
from .basins import BasinGroups, BasinInfo

if TYPE_CHECKING:
    from .symmetry import BasinSymmetry

ENERGY_UNIT_FACTORS: dict[str, tuple[float, str]] = {
    "hartree": (1.0, "Eh"),
    "eh": (1.0, "Eh"),
    "au": (1.0, "Eh"),
    "kcal/mol": (627.5094740631, "kcal/mol"),
    "kcal": (627.5094740631, "kcal/mol"),
    "kj/mol": (2625.4996394799, "kJ/mol"),
    "kj": (2625.4996394799, "kJ/mol"),
    "ev": (27.211386245988, "eV"),
}


def _energy_unit_scale(units: str) -> tuple[float, str]:
    key = units.strip().lower()
    if key not in ENERGY_UNIT_FACTORS:
        raise ValueError(
            f"Unknown energy units {units!r}; choose from 'hartree', 'kcal/mol', 'kj/mol', 'ev'"
        )
    return ENERGY_UNIT_FACTORS[key]


def compute_population_fluctuations(
    populations: np.ndarray,
    loc_idx: np.ndarray,
    deloc_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(variance, relative_fluctuation, covariance_matrix)`` for any partition."""
    var = populations - loc_idx
    lam_f = np.where(populations > POP_FLOOR, var / np.maximum(populations, POP_FLOOR), 0.0)
    cov = -0.5 * deloc_matrix.copy()
    np.fill_diagonal(cov, var)
    return var, lam_f, cov


class _FluctuationMixin:
    """Shared population, variance, relative fluctuation, and covariance properties."""

    pop_alpha: np.ndarray
    pop_beta: np.ndarray
    loc_idx: np.ndarray
    deloc_matrix: np.ndarray

    @property
    def populations(self) -> np.ndarray:
        return self.pop_alpha + self.pop_beta

    @property
    def variance(self) -> np.ndarray:
        """Basin electron-population variance ``sigma^2(Omega_A) = N_A - lambda(A)``."""
        return self.populations - self.loc_idx

    @property
    def relative_fluctuation(self) -> np.ndarray:
        """Relative population fluctuation ``lambda_F(Omega_A) = sigma^2(Omega_A) / N_A``."""
        pops = self.populations
        return np.where(pops > POP_FLOOR, self.variance / np.maximum(pops, POP_FLOOR), 0.0)

    @property
    def covariance_matrix(self) -> np.ndarray:
        """Inter-basin covariance: ``cov(A,A) = sigma^2(A)``, ``cov(A,B) = -0.5*delta(A,B)``."""
        _, _, cov = compute_population_fluctuations(
            self.populations, self.loc_idx, self.deloc_matrix
        )
        return cov


def format_delocalization_table(
    labels: list[str],
    populations: np.ndarray,
    loc_idx: np.ndarray,
    deloc_matrix: np.ndarray,
    *,
    title: str = "Localization, Delocalization, & Covariance",
    min_deloc: float = 0.0,
    show_covariance: bool = True,
) -> str:
    """Format per-basin localization/fluctuation and pairwise delocalization/covariance tables."""
    var, lam_f, cov = compute_population_fluctuations(populations, loc_idx, deloc_matrix)
    nb = len(labels)

    col1 = f"{'Basin':<18s} {'N(e)':>9s} {'lambda(A)':>10s} {'sigma^2':>10s} {'lam_F':>9s}"
    sep1 = "-" * len(col1)
    lines = [title, col1, sep1]
    for i in range(nb):
        lines.append(
            f"{labels[i]:<18s} {populations[i]:9.4f} {loc_idx[i]:10.4f} "
            f"{var[i]:10.4f} {lam_f[i]:9.4f}"
        )
    lines.append(sep1)

    pairs: list[tuple[float, int, int]] = []
    for i in range(nb):
        for j in range(i + 1, nb):
            d_ij = float(deloc_matrix[i, j])
            if abs(d_ij) >= min_deloc:
                pairs.append((abs(d_ij), i, j))
    pairs.sort(key=lambda item: item[0], reverse=True)

    if pairs:
        col2 = (
            f"{'Pair':<28s} {'delta(A,B)':>12s} {'Cov(A,B)':>12s}"
            if show_covariance
            else f"{'Pair':<28s} {'delta(A,B)':>12s}"
        )
        sep2 = "-" * len(col2)
        lines.extend(["", col2, sep2])
        for _, i, j in pairs:
            pair_lbl = f"{labels[i]} -- {labels[j]}"
            if show_covariance:
                lines.append(f"{pair_lbl:<28s} {deloc_matrix[i, j]:12.4f} {cov[i, j]:12.4f}")
            else:
                lines.append(f"{pair_lbl:<28s} {deloc_matrix[i, j]:12.4f}")
        lines.append(sep2)

    return "\n".join(lines)


@dataclass
class Results(_FluctuationMixin):
    """Structured IQA decomposition results (Hartree, bohr, elementary charge)."""

    method: str
    backend: str
    nuclear_policy: str
    all_nuclei_assigned: bool
    basin_ids: np.ndarray
    nucleus_to_basin: np.ndarray
    pop_alpha: np.ndarray
    pop_beta: np.ndarray
    kinetic_tau: np.ndarray
    kinetic_lap: np.ndarray
    v_en: np.ndarray
    v_nn: np.ndarray
    j_matrix: np.ndarray  # raw ordered J_AB (diagonal_includes_half = False)
    x_matrix: np.ndarray  # raw ordered X_AB (diagonal_includes_half = False)
    loc_idx: np.ndarray
    deloc_matrix: np.ndarray
    e_self: np.ndarray
    v_cl: np.ndarray
    v_xc: np.ndarray
    e_inter: np.ndarray
    totals: dict[str, float]
    diagnostics: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)
    exc_semi_basin: np.ndarray | None = None
    lambda_scale: np.ndarray | None = None
    vxc_intra: np.ndarray | None = None
    w_matrix: np.ndarray | None = None
    partition_kind: str = ""
    basin_labels: list[str] = field(default_factory=list)

    def delocalization_table(self, *, min_deloc: float = 0.0, show_covariance: bool = True) -> str:
        """Format localization, variance, delocalization, and covariance tables."""
        kind = self.partition_kind or "generic"
        return format_delocalization_table(
            self._resolved_labels(),
            self.populations,
            self.loc_idx,
            self.deloc_matrix,
            title=f"Delocalization & Covariance ({kind} | {self.method})",
            min_deloc=min_deloc,
            show_covariance=show_covariance,
        )

    def _resolved_labels(self) -> list[str]:
        nb = self.basin_ids.size
        return (
            list(self.basin_labels)
            if len(self.basin_labels) == nb
            else [f"B{int(b)}" for b in self.basin_ids]
        )

    def basin_index(self, key: int | str) -> int:
        """Resolve a basin/fragment label or 0-based index into its array slot."""
        nb = self.basin_ids.size
        labels = self._resolved_labels()
        if isinstance(key, str):
            try:
                return labels.index(key)
            except ValueError as exc:
                raise KeyError(
                    f"Unknown basin/fragment label {key!r}; available: {labels}"
                ) from exc
        if isinstance(key, bool):
            raise TypeError("Boolean value is not a valid basin selector")
        ik = int(key)
        if 0 <= ik < nb:
            return ik
        raise IndexError(f"Basin slot index {ik} out of range for {nb} basins")

    def interaction(
        self, a: int | str, b: int | str, *, units: str = "hartree"
    ) -> dict[str, float]:
        """Return pairwise IQA interaction terms between two basins/fragments by label or index."""
        scale, _ = _energy_unit_scale(units)
        ia = self.basin_index(a)
        ib = self.basin_index(b)
        if ia == ib:
            raise ValueError("interaction(a, b) expects two distinct basins/fragments")
        out: dict[str, float] = {
            "e_inter": float(self.e_inter[ia, ib]) * scale,
            "v_cl": float(self.v_cl[ia, ib]) * scale,
            "v_xc": float(self.v_xc[ia, ib]) * scale,
            "j": float(self.j_matrix[ia, ib]) * scale,
            "x": float(self.x_matrix[ia, ib]) * scale,
            "deloc": float(self.deloc_matrix[ia, ib]),
        }
        if self.w_matrix is not None:
            out["w"] = float(self.w_matrix[ia, ib]) * scale
        return out

    def interaction_table(self, *, min_abs_e: float = 0.0, units: str = "hartree") -> str:
        """Format a sorted table of pairwise basin/fragment interactions."""
        scale, u_lbl = _energy_unit_scale(units)
        labels = self._resolved_labels()
        nb = len(labels)
        pairs: list[tuple[float, int, int]] = []
        for i in range(nb):
            for j in range(i + 1, nb):
                val = (
                    float(self.e_inter[i, j])
                    if self.all_nuclei_assigned
                    else float(self.j_matrix[i, j] + self.x_matrix[i, j])
                ) * scale
                if abs(val) >= min_abs_e:
                    pairs.append((abs(val), i, j))
        pairs.sort(key=lambda item: item[0], reverse=True)

        header = (
            f"Pairwise Interactions ({self.partition_kind or 'generic'} | {self.method} | "
            f"min |E| >= {min_abs_e:.1e} {u_lbl})"
        )
        col_hdr = (
            f"{'Pair':<28s} {f'E_inter ({u_lbl})':>18s} {f'V_cl ({u_lbl})':>16s} "
            f"{f'V_xc ({u_lbl})':>16s} {'delta(A,B)':>10s}"
        )
        sep = "-" * len(col_hdr)
        lines = [header, col_hdr, sep]
        for _, i, j in pairs:
            pair_lbl = f"{labels[i]} -- {labels[j]}"
            if self.all_nuclei_assigned:
                ei = f"{self.e_inter[i, j] * scale:18.4f}"
                vcl = f"{self.v_cl[i, j] * scale:16.4f}"
                vxc = f"{self.v_xc[i, j] * scale:16.4f}"
            else:
                ei, vcl, vxc = f"{'--':>18s}", f"{'--':>16s}", f"{'--':>16s}"
            lines.append(f"{pair_lbl:<28s} {ei} {vcl} {vxc} {self.deloc_matrix[i, j]:10.4f}")
        lines.append(sep)
        return "\n".join(lines)

    def group(
        self,
        groups: BasinGroups
        | Mapping[str, Sequence[int | str | BasinInfo]]
        | Mapping[int, int]
        | Sequence[Sequence[int | str]],
        *,
        unmapped: str = "error",
        rest_label: str = "rest",
    ) -> Results:
        """Regroup this ``Results`` post-hoc into exact fragment/group IQA energies."""
        if unmapped not in ("error", "rest", "individual"):
            raise ValueError(
                f"Unknown unmapped policy {unmapped!r}; expected 'error', 'rest', or 'individual'"
            )

        nb = self.basin_ids.size
        labels = self._resolved_labels()
        id_to_slot = {int(self.basin_ids[i]): i for i in range(nb)}
        lbl_to_slot = {labels[i]: i for i in range(nb)}

        def _resolve_item(item: int | str | BasinInfo) -> list[int]:
            if isinstance(item, BasinInfo):
                ib = int(item.basin_id)
                if ib not in id_to_slot:
                    raise KeyError(f"Basin id {ib} not present in Results")
                return [id_to_slot[ib]]
            if isinstance(item, bool):
                raise TypeError("Boolean value is not a valid basin target")
            if isinstance(item, (int, np.integer)):
                ib = int(item)
                if ib not in id_to_slot:
                    raise KeyError(f"Basin id {ib} not present in Results")
                return [id_to_slot[ib]]
            if isinstance(item, str):
                if any(ch in item for ch in ("*", "?", "[")):
                    matched = [i for i, lbl in enumerate(labels) if fnmatch.fnmatchcase(lbl, item)]
                    if not matched:
                        raise ValueError(f"Pattern {item!r} matched no basins; available: {labels}")
                    return matched
                if item not in lbl_to_slot:
                    raise KeyError(f"Unknown basin label {item!r}; available: {labels}")
                return [lbl_to_slot[item]]
            raise TypeError(f"Unsupported group target {item!r}")

        raw_spec: dict[str, list[int]] = {}
        if isinstance(groups, BasinGroups):
            for name, bids in groups.groups.items():
                raw_spec[name] = [s for bid in bids for s in _resolve_item(bid)]
        elif isinstance(groups, Mapping):
            if not groups:
                raise ValueError("groups must contain at least one group")
            if all(isinstance(k, str) for k in groups):
                named_map: Mapping[str, Sequence[int | str | BasinInfo]] = groups  # type: ignore[assignment]
                for g_name, members in named_map.items():
                    raw_spec[str(g_name)] = [s for item in members for s in _resolve_item(item)]
            else:
                int_map: Mapping[int, int] = groups  # type: ignore[assignment]
                for g_id in sorted({int(v) for v in int_map.values()}):
                    raw_spec[f"G{g_id}"] = []
                for bid, g_id in sorted(int_map.items()):
                    raw_spec[f"G{int(g_id)}"].extend(_resolve_item(int(bid)))
        else:
            if not groups:
                raise ValueError("groups must contain at least one group")
            for g_idx, members in enumerate(groups, start=1):
                raw_spec[f"G{g_idx}"] = [s for item in members for s in _resolve_item(item)]

        clean_names: list[str] = []
        clean_slots: list[list[int]] = []
        assigned: dict[int, str] = {}
        for name, slots in raw_spec.items():
            uniq_s: list[int] = []
            for s in slots:
                if s in assigned:
                    if assigned[s] == name:
                        continue
                    raise ValueError(
                        f"Basin {labels[s]!r} (id={int(self.basin_ids[s])}) assigned to multiple "
                        f"groups: {assigned[s]!r} and {name!r}"
                    )
                assigned[s] = name
                uniq_s.append(s)
            if not uniq_s:
                raise ValueError(f"Group {name!r} resolved to zero basins")
            clean_names.append(name)
            clean_slots.append(uniq_s)

        remaining = [i for i in range(nb) if i not in assigned]
        if remaining:
            if unmapped == "error":
                rem_desc = [f"{labels[i]!r} (id={int(self.basin_ids[i])})" for i in remaining]
                raise ValueError(
                    f"Unmapped basins in Results.group: {', '.join(rem_desc)}. "
                    "Pass unmapped='rest' or unmapped='individual' to include them."
                )
            if unmapped == "rest":
                if rest_label in clean_names:
                    raise ValueError(
                        f"rest_label={rest_label!r} collides with an existing group name"
                    )
                clean_names.append(rest_label)
                clean_slots.append(remaining)
            else:
                for i in remaining:
                    lbl = (
                        labels[i]
                        if labels[i] not in clean_names
                        else f"{labels[i]}({int(self.basin_ids[i])})"
                    )
                    clean_names.append(lbl)
                    clean_slots.append([i])

        ng = len(clean_names)
        p_mat = np.zeros((ng, nb), dtype=np.float64)
        old_to_new = np.full(nb, -1, dtype=np.int32)
        for g_idx, members in enumerate(clean_slots):
            p_mat[g_idx, members] = 1.0
            old_to_new[members] = g_idx

        pa = p_mat @ self.pop_alpha
        pb = p_mat @ self.pop_beta
        kt = p_mat @ self.kinetic_tau
        kl = p_mat @ self.kinetic_lap
        ven = p_mat @ self.v_en
        j_mat = p_mat @ self.j_matrix @ p_mat.T
        x_mat = p_mat @ self.x_matrix @ p_mat.T
        w_mat = p_mat @ self.w_matrix @ p_mat.T if self.w_matrix is not None else None
        exc_semi = p_mat @ self.exc_semi_basin if self.exc_semi_basin is not None else None

        # Off-diagonal deloc folded into intra-group localization: 0.5 * diag(P @ deloc_off @ P^T)
        deloc_off = self.deloc_matrix.copy()
        np.fill_diagonal(deloc_off, 0.0)
        deloc_grp = p_mat @ deloc_off @ p_mat.T
        loc = p_mat @ self.loc_idx + 0.5 * np.diag(deloc_grp)
        deloc = deloc_grp.copy()
        np.fill_diagonal(deloc, 0.0)

        if self.all_nuclei_assigned:
            e_inter_off = self.e_inter.copy()
            np.fill_diagonal(e_inter_off, 0.0)
            e_inter_grp = p_mat @ e_inter_off @ p_mat.T
            e_self = p_mat @ self.e_self + 0.5 * np.diag(e_inter_grp)
            e_inter = e_inter_grp.copy()
            np.fill_diagonal(e_inter, 0.0)
            v_cl_off = self.v_cl.copy()
            np.fill_diagonal(v_cl_off, 0.0)
            v_cl = p_mat @ v_cl_off @ p_mat.T
            np.fill_diagonal(v_cl, 0.0)
            v_xc_off = self.v_xc.copy()
            np.fill_diagonal(v_xc_off, 0.0)
            v_xc = p_mat @ v_xc_off @ p_mat.T
            np.fill_diagonal(v_xc, 0.0)
        else:
            e_self = np.zeros(ng, dtype=np.float64)
            v_cl = np.zeros((ng, ng), dtype=np.float64)
            v_xc = np.zeros((ng, ng), dtype=np.float64)
            e_inter = np.zeros((ng, ng), dtype=np.float64)

        new_nuc_map = np.zeros_like(self.nucleus_to_basin)
        for k in range(self.nucleus_to_basin.size):
            old_slot = int(self.nucleus_to_basin[k])
            if 1 <= old_slot <= nb and old_to_new[old_slot - 1] >= 0:
                new_nuc_map[k] = int(old_to_new[old_slot - 1]) + 1

        new_totals = dict(self.totals)
        new_diag = dict(self.diagnostics)
        if self.all_nuclei_assigned:
            e_asm = float(np.sum(e_self)) + 0.5 * float(np.sum(e_inter))
            new_totals["e_total_assembled"] = e_asm
            new_diag["assembly_residual"] = abs(
                e_asm - float(new_totals.get("e_total_components", e_asm))
            )

        frag_membership = {
            clean_names[g]: [int(self.basin_ids[s]) for s in clean_slots[g]] for g in range(ng)
        }
        new_meta = dict(self.metadata)
        new_meta.update(
            {
                "grouped_fragments": True,
                "grouped_posthoc": True,
                "fragment_groups": frag_membership,
            }
        )

        return Results(
            method=self.method,
            backend=self.backend,
            nuclear_policy=self.nuclear_policy,
            all_nuclei_assigned=self.all_nuclei_assigned,
            basin_ids=np.arange(1, ng + 1, dtype=np.int64),
            nucleus_to_basin=new_nuc_map,
            pop_alpha=pa,
            pop_beta=pb,
            kinetic_tau=kt,
            kinetic_lap=kl,
            v_en=ven,
            v_nn=self.v_nn.copy(),
            j_matrix=j_mat,
            x_matrix=x_mat,
            loc_idx=loc,
            deloc_matrix=deloc,
            e_self=e_self,
            v_cl=v_cl,
            v_xc=v_xc,
            e_inter=e_inter,
            totals=new_totals,
            diagnostics=new_diag,
            metadata=new_meta,
            exc_semi_basin=exc_semi,
            lambda_scale=None,
            vxc_intra=None,
            w_matrix=w_mat,
            partition_kind=self.partition_kind,
            basin_labels=clean_names,
        )

    def energy_matrix(self, component: str) -> np.ndarray:
        """Retrieve a basin energy/interaction matrix by canonical name."""
        key = component.lower()
        mapping = {
            "j": self.j_matrix,
            "coulomb": self.j_matrix,
            "x": self.x_matrix,
            "exchange": self.x_matrix,
            "v_cl": self.v_cl,
            "v_xc": self.v_xc,
            "e_inter": self.e_inter,
            "v_en": self.v_en,
            "v_nn": self.v_nn,
            "deloc": self.deloc_matrix,
            "cov": self.covariance_matrix,
            "covariance": self.covariance_matrix,
        }
        if self.w_matrix is not None:
            mapping["w"] = self.w_matrix
            mapping["pair"] = self.w_matrix
        if key not in mapping:
            raise KeyError(f"Unknown component {component!r}; choose from {sorted(mapping)}")
        return mapping[key]

    def audit(
        self,
        *,
        expected_electrons: float | None = None,
        reference_e_total: float | None = None,
        symmetry: BasinSymmetry | None = None,
    ) -> dict[str, float]:
        """Compute conservation, symmetry, gauge, and delocalization sum-rule audits."""
        nb = self.basin_ids.size
        pops = self.populations
        if nb == 0 or (
            self.method == "rdm" and not np.any(self.loc_idx) and not np.any(self.deloc_matrix)
        ):
            max_deloc_err = 0.0
        else:
            off_sum = np.sum(self.deloc_matrix, axis=1) - np.diag(self.deloc_matrix)
            max_deloc_err = float(np.max(np.abs(self.loc_idx + 0.5 * off_sum - pops)))

        out: dict[str, float] = {
            "total_electrons": float(np.sum(pops)),
            "total_e_components": float(self.totals["e_total_components"]),
            "total_e_assembled": float(self.totals["e_total_assembled"]),
            "assembly_residual": float(self.diagnostics["assembly_residual"]),
            "kinetic_gauge_diff": float(abs(np.sum(self.kinetic_tau) - np.sum(self.kinetic_lap))),
            "max_j_asymmetry": (
                float(np.max(np.abs(self.j_matrix - self.j_matrix.T))) if nb > 0 else 0.0
            ),
            "max_x_asymmetry": (
                float(np.max(np.abs(self.x_matrix - self.x_matrix.T))) if nb > 0 else 0.0
            ),
            "max_deloc_sum_err": max_deloc_err,
            "unassigned_electrons": float(self.diagnostics["unassigned_electrons"]),
            "tail_electrons": float(self.diagnostics["tail_electrons"]),
        }
        if expected_electrons is not None:
            out["electrons_err"] = abs(out["total_electrons"] - float(expected_electrons))
        if reference_e_total is not None:
            out["ref_energy_diff"] = abs(out["total_e_components"] - float(reference_e_total))
        if symmetry is not None:
            from .symmetry import audit_results_symmetry

            out.update(audit_results_symmetry(self, symmetry))
        return out

    def symmetrize(self, symmetry: BasinSymmetry) -> Results:
        """Return a new :class:`Results` averaged over ``libmolsymm`` basin/pair symmetry orbits."""
        from .symmetry import symmetrize_results

        return symmetrize_results(self, symmetry)

    def summary_table(self, *, units: str = "hartree") -> str:
        """Format a human-readable summary table of basin populations and IQA energies."""
        scale, u_lbl = _energy_unit_scale(units)
        pops = self.populations
        nb = self.basin_ids.size
        labels = self._resolved_labels()
        header = (
            f"Partition: {self.partition_kind or 'generic'} | Method: {self.method} | "
            f"Backend: {self.backend}"
        )
        col_hdr = (
            f"{'Basin':<18s} {'N_a':>8s} {'N_b':>8s} {'N':>8s} "
            f"{f'T_A ({u_lbl})':>15s} {f'E_self ({u_lbl})':>17s}"
        )
        sep = "-" * len(col_hdr)
        lines = [header, col_hdr, sep]
        for i in range(nb):
            es = f"{self.e_self[i] * scale:17.6f}" if self.all_nuclei_assigned else f"{'--':>17s}"
            lines.append(
                f"{labels[i]:<18s} {self.pop_alpha[i]:8.4f} {self.pop_beta[i]:8.4f} "
                f"{pops[i]:8.4f} {self.kinetic_tau[i] * scale:15.6f} {es}"
            )
        lines.append(sep)
        e_comp = self.totals.get("e_total_components", 0.0) * scale
        e_asm = self.totals.get("e_total_assembled", 0.0) * scale
        res_asm = self.diagnostics.get("assembly_residual", 0.0) * scale
        lines.append(
            f"Total N = {float(np.sum(pops)):.5f} e | E_components = {e_comp:.6f} {u_lbl} | "
            f"E_assembled = {e_asm:.6f} {u_lbl} | residual = {res_asm:.2e}"
        )
        return "\n".join(lines)

    def coarsen(self, axis: str = "first") -> dict[str, np.ndarray]:
        """Coarsen common-refinement ``(b1 << 31) | b2`` results onto a parent partition axis."""
        key = axis.strip().lower()
        b1, b2 = decode_refinement_ids(self.basin_ids)
        if key in ("first", "aim", "qtaim", "1"):
            keys = b1
        elif key in ("second", "elf", "2"):
            keys = b2
        else:
            raise ValueError(f"Unknown coarsen axis {axis!r}; use 'aim'/'first' or 'elf'/'second'")

        if keys.size > 0 and np.any(keys <= 0):
            raise ValueError(
                "Results basin_ids do not appear to encode a common-refinement intersection"
            )

        uniq, inv = np.unique(keys, return_inverse=True)
        m = int(uniq.size)
        p_mat = np.zeros((m, int(keys.size)), dtype=np.float64)
        p_mat[inv, np.arange(keys.size)] = 1.0

        pop_a = p_mat @ self.pop_alpha
        pop_b = p_mat @ self.pop_beta
        return {
            "basin_ids": uniq.astype(np.int64, copy=False),
            "pop_alpha": pop_a,
            "pop_beta": pop_b,
            "populations": pop_a + pop_b,
            "kinetic_tau": p_mat @ self.kinetic_tau,
            "v_en": p_mat @ self.v_en,
            "j_matrix": p_mat @ self.j_matrix @ p_mat.T,
            "x_matrix": p_mat @ self.x_matrix @ p_mat.T,
        }

    def to_hdf5(self, path: str | Path) -> Path:
        """Write structured /results, /errors, and /provenance groups atomically to HDF5."""
        dest = Path(path)
        with atomic_hdf5_write(dest) as f:
            gres = f.create_group("results")
            gres.attrs["method"] = self.method
            gres.attrs["backend"] = self.backend
            gres.attrs["nuclear_policy"] = self.nuclear_policy
            gres.attrs["partition_kind"] = self.partition_kind
            gres.attrs["all_nuclei_assigned"] = bool(self.all_nuclei_assigned)
            if self.basin_labels:
                write_hdf5_strings(gres, "basin_labels", self.basin_labels)
            gres.attrs["matrix_convention"] = "raw_ordered"
            gres.attrs["diagonal_includes_half"] = False
            gres.attrs["inter_convention"] = "unordered_pair_sum"
            gres.attrs["diagnostic_keys"] = json.dumps(list(self.diagnostics.keys()))

            for name, arr in [
                ("basin_ids", self.basin_ids),
                ("nucleus_to_basin", self.nucleus_to_basin),
                ("pop_alpha", self.pop_alpha),
                ("pop_beta", self.pop_beta),
                ("populations", self.populations),
                ("kinetic_tau", self.kinetic_tau),
                ("kinetic_lap", self.kinetic_lap),
                ("v_en", self.v_en),
                ("v_nn", self.v_nn),
                ("j_matrix", self.j_matrix),
                ("x_matrix", self.x_matrix),
                ("loc_idx", self.loc_idx),
                ("deloc_matrix", self.deloc_matrix),
                ("e_self", self.e_self),
                ("v_cl", self.v_cl),
                ("v_xc", self.v_xc),
                ("e_inter", self.e_inter),
            ]:
                ds = gres.create_dataset(name, data=np.ascontiguousarray(arr))
                ds.attrs["units"] = (
                    "e"
                    if "pop" in name or "loc" in name
                    else ("id" if "id" in name or "to_basin" in name else "hartree")
                )
            for opt_name, opt_arr, opt_unit in [
                ("exc_semi_basin", self.exc_semi_basin, "hartree"),
                ("lambda_scale", self.lambda_scale, "dimensionless"),
                ("vxc_intra", self.vxc_intra, "hartree"),
                ("w_matrix", self.w_matrix, "hartree"),
            ]:
                if opt_arr is not None:
                    ds = gres.create_dataset(opt_name, data=np.ascontiguousarray(opt_arr))
                    ds.attrs["units"] = opt_unit
            for k, v in self.totals.items():
                gres.attrs[f"total_{k}"] = float(v)

            gerr = f.create_group("errors")
            for k, v in self.audit().items():
                gerr.attrs[k] = float(v)
            for k, v in self.diagnostics.items():
                gerr.attrs[k] = float(v)

            write_hdf5_provenance(f, extra=self.metadata)
        return dest

    @classmethod
    def from_hdf5(cls, path: str | Path) -> Results:
        """Reload a :class:`Results` archive previously written by :meth:`to_hdf5`."""
        with h5py.File(Path(path), "r") as f:
            if "results" not in f:
                raise ValueError(f"HDF5 file {path!s} does not contain a '/results' group")
            gres = f["results"]
            totals = {
                k[len("total_") :]: float(v)
                for k, v in gres.attrs.items()
                if k.startswith("total_")
            }
            basin_labels = (
                decode_hdf5_str_array(gres["basin_labels"][:]) if "basin_labels" in gres else []
            )

            diag_keys_raw = gres.attrs.get("diagnostic_keys")
            diag_keys = set(decode_hdf5_attr(diag_keys_raw)) if diag_keys_raw is not None else None
            diagnostics: dict[str, float] = {}
            if "errors" in f:
                for k, v in f["errors"].attrs.items():
                    if diag_keys is None or str(k) in diag_keys:
                        diagnostics[str(k)] = float(v)

            metadata: dict[str, Any] = {}
            if "provenance" in f:
                skip = {"library_version", "build_summary", "timestamp_utc"}
                for k, v in f["provenance"].attrs.items():
                    if k not in skip:
                        metadata[str(k)] = decode_hdf5_attr(v)

            def _opt_arr(name: str) -> np.ndarray | None:
                return np.asarray(gres[name][:], dtype=np.float64) if name in gres else None

            return cls(
                method=str(decode_hdf5_attr(gres.attrs.get("method", "unknown"))),
                backend=str(decode_hdf5_attr(gres.attrs.get("backend", "unknown"))),
                nuclear_policy=str(decode_hdf5_attr(gres.attrs.get("nuclear_policy", "by_basin"))),
                all_nuclei_assigned=bool(gres.attrs.get("all_nuclei_assigned", False)),
                basin_ids=np.asarray(gres["basin_ids"][:], dtype=np.int64),
                nucleus_to_basin=np.asarray(gres["nucleus_to_basin"][:], dtype=np.int32),
                pop_alpha=np.asarray(gres["pop_alpha"][:], dtype=np.float64),
                pop_beta=np.asarray(gres["pop_beta"][:], dtype=np.float64),
                kinetic_tau=np.asarray(gres["kinetic_tau"][:], dtype=np.float64),
                kinetic_lap=np.asarray(gres["kinetic_lap"][:], dtype=np.float64),
                v_en=np.asarray(gres["v_en"][:], dtype=np.float64),
                v_nn=np.asarray(gres["v_nn"][:], dtype=np.float64),
                j_matrix=np.asarray(gres["j_matrix"][:], dtype=np.float64),
                x_matrix=np.asarray(gres["x_matrix"][:], dtype=np.float64),
                loc_idx=np.asarray(gres["loc_idx"][:], dtype=np.float64),
                deloc_matrix=np.asarray(gres["deloc_matrix"][:], dtype=np.float64),
                e_self=np.asarray(gres["e_self"][:], dtype=np.float64),
                v_cl=np.asarray(gres["v_cl"][:], dtype=np.float64),
                v_xc=np.asarray(gres["v_xc"][:], dtype=np.float64),
                e_inter=np.asarray(gres["e_inter"][:], dtype=np.float64),
                totals=totals,
                diagnostics=diagnostics,
                metadata=metadata,
                exc_semi_basin=_opt_arr("exc_semi_basin"),
                lambda_scale=_opt_arr("lambda_scale"),
                vxc_intra=_opt_arr("vxc_intra"),
                w_matrix=_opt_arr("w_matrix"),
                partition_kind=str(decode_hdf5_attr(gres.attrs.get("partition_kind", ""))),
                basin_labels=basin_labels,
            )
