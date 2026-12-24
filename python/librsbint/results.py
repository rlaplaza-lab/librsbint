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
            gres.attrs["all_nuclei_assigned"] = bool(self.all_nuclei_assigned)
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
