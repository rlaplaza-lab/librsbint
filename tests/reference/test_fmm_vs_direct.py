"""M5 FMM3D vs M4 Direct continuous-cell Coulomb accuracy & speed cross-validation."""

import time

import numpy as np
import pytest
from pyscf import gto, scf

import librsbint


@pytest.mark.parametrize(
    "label,atom,basis",
    [
        ("He", "He 0 0 0", "sto-3g"),
        ("H2", "H 0 0 -0.7; H 0 0 0.7", "sto-3g"),
        ("LiH", "Li 0 0 0; H 0 0 3.0", "sto-3g"),
    ],
)
def test_fmm3d_matches_direct_reference(tmp_path, label, atom, basis):
    if not librsbint.features()["fmm3d"]:
        pytest.skip("FMM3D not built")

    mol = gto.M(atom=atom, unit="Bohr", basis=basis, verbose=0)
    mf = scf.RHF(mol).run()
    dm = mf.make_rdm1()
    eh_pyscf = float(0.5 * np.einsum("ij,ij->", dm, mf.get_j(mol, dm)))

    h5 = tmp_path / f"{label}.h5"
    librsbint.export_pyscf_state(mol, mf, h5)

    with (
        librsbint.System.from_hdf5(h5) as sys,
        librsbint.GaussianBasis.from_hdf5(h5) as bas,
        librsbint.ElectronicState.from_hdf5(h5) as st,
        librsbint.Partition.qtaim(sys, bas, st, ngrid_axis=9) as qtaim,
        librsbint.Grid.build(
            sys,
            bas,
            st,
            qtaim,
            atol=2e-4,
            init_level=2,
            max_depth=4,
            max_points=35000,
            rule_order=4,
        ) as grid,
    ):
        t0 = time.perf_counter()
        res_dir = librsbint.coulomb_matrix(grid, bas, st, backend="direct")
        t_dir = time.perf_counter() - t0

        t0 = time.perf_counter()
        res_fmm = librsbint.coulomb_matrix(grid, bas, st, backend="fmm", eps_fmm=1e-7)
        t_fmm = time.perf_counter() - t0

        max_diff = float(np.max(np.abs(res_fmm["j_matrix"] - res_dir["j_matrix"])))
        assert max_diff < 1e-6, f"{label}: FMM vs Direct max|dJ| = {max_diff:.3e}"
        assert abs(res_fmm["e_hartree"] - res_dir["e_hartree"]) < 1e-6
        assert np.allclose(res_fmm["j_matrix"], res_fmm["j_matrix"].T, atol=1e-7)
        if label in ("He", "H2"):
            assert abs(res_fmm["e_hartree"] - eh_pyscf) < 3e-3
        print(
            f"\n[{label}] nq={grid.info()['nq']} max|dJ(FMM-Dir)|={max_diff:.2e} "
            f"t_dir={t_dir:.2f}s t_fmm={t_fmm:.2f}s"
        )
