"""Self-contained verification script for repaired librsbint wheels.

Runs inside an isolated virtualenv with zero LD_LIBRARY_PATH / DYLD_LIBRARY_PATH overrides
and zero external QC dependencies (no PySCF required), verifying:
  - OpenMP, Cell-FMM, Libxc, and libmolsymm are linked and functional from bundled wheel libraries
  - QTAIM partition inspection, HF-IQA (Cell-FMM vs Direct parity), and PBE0 DFT-IQA
  - Results HDF5 round-trip and post-hoc fragment grouping
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

import librsbint as lr


def main() -> None:
    print("Build summary:", lr.build_summary())
    feats = lr.features()
    print("Features:", feats)
    for req in ("openmp", "libxc", "molsymm"):
        if not feats[req]:
            raise RuntimeError(f"Expected bundled wheel feature {req!r}=True, got {feats}")
    print("Libxc version:", lr.libxc_version())
    print("OMP max threads:", lr.omp_max_threads(), "| MPI:", lr.mpi_rank_size())

    # Exact H2 STO-3G state (no external QC package required)
    z = np.array([1, 1], dtype=np.int32)
    coords = np.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]], dtype=np.float64)
    exps = np.array([3.425250914, 0.6239137298, 0.168855404], dtype=np.float64)
    coeffs = np.array([0.1543289673, 0.5353281423, 0.4446345422], dtype=np.float64)
    basis = {
        "shell_centers": np.array([0, 1], dtype=np.int32),
        "shell_ang_mom": np.array([0, 0], dtype=np.int32),
        "shell_is_spherical": np.array([1, 1], dtype=np.int8),
        "shell_prim_offsets": np.array([0, 3, 6], dtype=np.int32),
        "prim_exponents": np.concatenate([exps, exps]),
        "prim_coeffs": np.concatenate([coeffs, coeffs]),
        "normalization_convention": "raw_unit",
    }
    ovlp = lr.compute_ao_overlap(coords, basis)
    v0 = np.array([1.0, 1.0], dtype=np.float64)
    c0 = v0 / np.sqrt(float(v0 @ ovlp @ v0))
    dm_tot = 2.0 * np.outer(c0, c0)

    with (
        lr.from_density_matrix(z, coords, basis, dm_tot, overlap=ovlp) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, quality="coarse", max_points=4000) as grid,
    ):
        rep = part.describe(wf, grid=grid)
        assert len(rep.basins) == 2 and rep.unmatched_atoms == []
        assert wf.symmetry().point_group == "Dinfh"

        res_fmm = wf.run_iqa(part, grid=grid, method="hf", backend="octree_fmm", eps_fmm=5e-6)
        res_dir = wf.run_iqa(part, grid=grid, method="hf", backend="direct", use_symmetry=False)
        assert res_fmm.metadata["symmetry_used"] is True
        diff_e = abs(res_fmm.totals["e_total_assembled"] - res_dir.totals["e_total_assembled"])
        assert res_fmm.backend == "octree_fmm"
        assert diff_e < 2e-3, f"Cell-FMM (sym) vs direct (nosym) mismatch: {diff_e}"
        assert abs(res_fmm.totals["e_total_assembled"] - (-1.116714)) < 2.5e-2
        assert res_fmm.diagnostics["assembly_residual"] < 1e-12

        res_dft = wf.run_iqa(part, grid=grid, method="dft", functional="pbe0", backend="octree_fmm")
        assert res_dft.diagnostics["assembly_residual"] < 1e-12
        assert res_dft.diagnostics["dft_additivity_residual"] < 1e-12

        with tempfile.TemporaryDirectory() as td:
            h5 = res_dft.to_hdf5(Path(td) / "h2_pbe0.h5")
            reloaded = lr.Results.from_hdf5(h5)
            grouped = reloaded.group({"H2": ["H*"]})
            assert np.isclose(grouped.e_self[0], res_dft.totals["e_total_assembled"], atol=1e-12)

    print("Wheel verification PASSED (OpenMP + Cell-FMM + Libxc + libmolsymm + HDF5).")


if __name__ == "__main__":
    main()
