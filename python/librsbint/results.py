"""Structured IQA results container with component queries, audits, and HDF5 serialization."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from ._ffi import build_summary, version
from .io import SCHEMA_NAME, SCHEMA_VERSION


@dataclass
class Results:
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
    # Optional DFT-IQA (Francisco 2016) fields
    exc_semi_basin: np.ndarray | None = None
    lambda_scale: np.ndarray | None = None
    vxc_intra: np.ndarray | None = None
    # Optional correlated 2-RDM fields (M8)
    w_matrix: np.ndarray | None = None
    corr_matrix: np.ndarray | None = None
    # Partition metadata & chemical labels
    partition_kind: str = ""
    basin_labels: list[str] = field(default_factory=list)

    @property
    def populations(self) -> np.ndarray:
        return self.pop_alpha + self.pop_beta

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
        }
        if self.w_matrix is not None:
            mapping["w"] = self.w_matrix
            mapping["pair"] = self.w_matrix
        if self.corr_matrix is not None:
            mapping["corr"] = self.corr_matrix
            mapping["correlation"] = self.corr_matrix
        if key not in mapping:
            raise KeyError(f"Unknown component {component!r}; choose from {sorted(mapping)}")
        return mapping[key]

    def audit(
        self,
        *,
        expected_electrons: float | None = None,
        reference_e_total: float | None = None,
    ) -> dict[str, float]:
        """Compute conservation, symmetry, gauge, and delocalization sum-rule audits."""
        nb = self.basin_ids.size
        pops = self.populations
        max_deloc_err = 0.0
        for a in range(nb):
            off_sum = float(np.sum(self.deloc_matrix[a, :]) - self.deloc_matrix[a, a])
            max_deloc_err = max(
                max_deloc_err, abs(float(self.loc_idx[a]) + 0.5 * off_sum - float(pops[a]))
            )

        out: dict[str, float] = {
            "total_electrons": float(np.sum(pops)),
            "total_e_components": float(self.totals["e_total_components"]),
            "total_e_assembled": float(self.totals["e_total_assembled"]),
            "assembly_residual": float(self.diagnostics["assembly_residual"]),
            "kinetic_gauge_diff": float(abs(np.sum(self.kinetic_tau) - np.sum(self.kinetic_lap))),
            "max_j_asymmetry": float(np.max(np.abs(self.j_matrix - self.j_matrix.T)))
            if nb > 0
            else 0.0,
            "max_x_asymmetry": float(np.max(np.abs(self.x_matrix - self.x_matrix.T)))
            if nb > 0
            else 0.0,
            "max_deloc_sum_err": max_deloc_err,
            "unassigned_electrons": float(self.diagnostics["unassigned_electrons"]),
            "tail_electrons": float(self.diagnostics["tail_electrons"]),
        }
        if expected_electrons is not None:
            out["electrons_err"] = abs(out["total_electrons"] - float(expected_electrons))
        if reference_e_total is not None:
            out["ref_energy_diff"] = abs(out["total_e_components"] - float(reference_e_total))
        return out

    def summary_table(self) -> str:
        """Format a human-readable summary table of basin populations and IQA energies."""
        pops = self.populations
        nb = self.basin_ids.size
        labels = (
            self.basin_labels
            if len(self.basin_labels) == nb
            else [f"B{int(b)}" for b in self.basin_ids]
        )
        header = (
            f"Partition: {self.partition_kind or 'generic'} | Method: {self.method} | "
            f"Backend: {self.backend}"
        )
        col_hdr = (
            f"{'Basin':<18s} {'N_a':>8s} {'N_b':>8s} {'N':>8s} "
            f"{'T_A (Eh)':>11s} {'E_self (Eh)':>13s}"
        )
        lines = [header, col_hdr, "-" * 72]
        for i in range(nb):
            es = f"{self.e_self[i]:13.6f}" if self.all_nuclei_assigned else f"{'--':>13s}"
            lines.append(
                f"{labels[i]:<18s} {self.pop_alpha[i]:8.4f} {self.pop_beta[i]:8.4f} "
                f"{pops[i]:8.4f} {self.kinetic_tau[i]:11.6f} {es}"
            )
        lines.append("-" * 72)
        e_comp = self.totals.get("e_total_components", 0.0)
        e_asm = self.totals.get("e_total_assembled", 0.0)
        res_asm = self.diagnostics.get("assembly_residual", 0.0)
        lines.append(
            f"Total N = {float(np.sum(pops)):.5f} e | E_components = {e_comp:.6f} Eh | "
            f"E_assembled = {e_asm:.6f} Eh | residual = {res_asm:.2e}"
        )
        return "\n".join(lines)

    def coarsen(self, axis: str = "first") -> dict[str, np.ndarray]:
        """Coarsen common-refinement ``(b1 << 31) | b2`` results onto a parent partition axis.

        Parameters
        ----------
        axis
            ``"first"`` / ``"aim"`` / ``"qtaim"`` projects onto the high 31-bit parent ID;
            ``"second"`` / ``"elf"`` projects onto the low 31-bit parent ID.
        """
        key = axis.strip().lower()
        if key in ("first", "aim", "qtaim", "1"):
            keys = [int(cid) >> 31 for cid in self.basin_ids]
        elif key in ("second", "elf", "2"):
            keys = [int(cid) & 0x7FFFFFFF for cid in self.basin_ids]
        else:
            raise ValueError(f"Unknown coarsen axis {axis!r}; use 'aim'/'first' or 'elf'/'second'")

        if any(k <= 0 for k in keys):
            raise ValueError(
                "Results basin_ids do not appear to encode a common-refinement intersection"
            )

        uniq = sorted(set(keys))
        slot = {k: idx for idx, k in enumerate(uniq)}
        m = len(uniq)
        natom = self.v_en.shape[1]

        pop_a = np.zeros(m, dtype=np.float64)
        pop_b = np.zeros(m, dtype=np.float64)
        kin = np.zeros(m, dtype=np.float64)
        ven = np.zeros((m, natom), dtype=np.float64)
        j_mat = np.zeros((m, m), dtype=np.float64)
        x_mat = np.zeros((m, m), dtype=np.float64)

        for i, ki in enumerate(keys):
            si = slot[ki]
            pop_a[si] += self.pop_alpha[i]
            pop_b[si] += self.pop_beta[i]
            kin[si] += self.kinetic_tau[i]
            ven[si, :] += self.v_en[i, :]
            for j, kj in enumerate(keys):
                sj = slot[kj]
                j_mat[si, sj] += self.j_matrix[i, j]
                x_mat[si, sj] += self.x_matrix[i, j]

        return {
            "basin_ids": np.array(uniq, dtype=np.int64),
            "pop_alpha": pop_a,
            "pop_beta": pop_b,
            "populations": pop_a + pop_b,
            "kinetic_tau": kin,
            "v_en": ven,
            "j_matrix": j_mat,
            "x_matrix": x_mat,
        }

    def to_hdf5(self, path: str | Path) -> Path:
        """Write structured /results, /errors, and /provenance groups atomically to HDF5."""
        dest = Path(path)
        tmp = dest.with_suffix(dest.suffix + ".tmp")

        with h5py.File(tmp, "w") as f:
            f.attrs["schema_name"] = SCHEMA_NAME
            f.attrs["schema_version"] = SCHEMA_VERSION
            f.attrs["units_length"] = "bohr"
            f.attrs["units_energy"] = "hartree"
            f.attrs["units_charge"] = "e"

            gres = f.create_group("results")
            gres.attrs["method"] = self.method
            gres.attrs["backend"] = self.backend
            gres.attrs["nuclear_policy"] = self.nuclear_policy
            gres.attrs["partition_kind"] = self.partition_kind
            gres.attrs["all_nuclei_assigned"] = bool(self.all_nuclei_assigned)
            if self.basin_labels:
                gres.create_dataset("basin_labels", data=np.asarray(self.basin_labels, dtype="S48"))
            gres.attrs["matrix_convention"] = "raw_ordered"
            gres.attrs["diagonal_includes_half"] = False
            gres.attrs["inter_convention"] = "unordered_pair_sum"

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
                ("corr_matrix", self.corr_matrix, "hartree"),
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

            gprov = f.create_group("provenance")
            gprov.attrs["library_version"] = ".".join(str(x) for x in version())
            gprov.attrs["build_summary"] = build_summary()
            gprov.attrs["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
            for k, v in self.metadata.items():
                gprov.attrs[str(k)] = v

        tmp.replace(dest)
        return dest
