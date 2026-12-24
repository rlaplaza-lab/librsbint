"""M4 molecular direct continuous-cell Coulomb cross-validation against PySCF."""

import numpy as np
from pyscf import gto, scf

import librsbint


def _pyscf_hartree_energy(mol, mf) -> float:
    dm = mf.make_rdm1()
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
    j_ao = mf.get_j(mol, dm)
    return float(0.5 * np.einsum("ij,ij->", dm, j_ao))


def test_he_direct_coulomb_vs_pyscf(tmp_path):
    mol = gto.M(atom="He 0 0 0", unit="Bohr", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    eh_ref = _pyscf_hartree_energy(mol, mf)

    h5 = tmp_path / "he.h5"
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
            atol=1e-4,
            init_level=2,
            max_depth=4,
            max_points=35000,
            rule_order=4,
        ) as grid,
    ):
        res = librsbint.direct_coulomb(grid, bas, st)
        assert res["matrix_convention"] == "raw_ordered"
        assert res["diagonal_includes_half"] is False
        assert res["j_matrix"].shape == (1, 1)
        assert res["e_hartree"] > 0.0
        assert abs(res["e_hartree"] - eh_ref) < 2e-3


def test_h2_direct_coulomb_vs_pyscf(tmp_path):
    mol = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", unit="Bohr", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    eh_ref = _pyscf_hartree_energy(mol, mf)

    h5 = tmp_path / "h2.h5"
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
            max_points=40000,
            rule_order=4,
        ) as grid,
    ):
        res = librsbint.direct_coulomb(grid, bas, st)
        j = res["j_matrix"]
        assert j.shape == (2, 2)
        # Symmetry J_AB == J_BA and H2 nuclear equivalence J_11 == J_22
        assert np.isclose(j[0, 1], j[1, 0], atol=1e-12)
        assert np.isclose(j[0, 0], j[1, 1], atol=2e-3)
        # Raw ordered convention: E_H = 0.5 * sum J_AB = sum(0.5*diag) + J_12
        assert np.isclose(res["e_hartree"], res["e_hartree_intra"].sum() + j[0, 1], atol=1e-13)
        assert abs(res["e_hartree"] - eh_ref) < 3e-3
