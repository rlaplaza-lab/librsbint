"""M3 one-electron conservation & PySCF cross-validation tests (He, H2, LiH)."""

import numpy as np
from pyscf import gto, scf

import librsbint


def _pyscf_1e_references(mol, mf):
    dm = mf.make_rdm1()
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
    t_mat = mol.intor("int1e_kin")
    v_mat = mol.intor("int1e_nuc")
    return {
        "n_elec": float(sum(mol.nelec)),
        "T": float(np.einsum("ij,ij->", dm, t_mat)),
        "V_en": float(np.einsum("ij,ij->", dm, v_mat)),
    }


def test_he_1e_conservation(tmp_path):
    mol = gto.M(atom="He 0 0 0", unit="Bohr", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    ref = _pyscf_1e_references(mol, mf)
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
            atol=1e-5,
            init_level=2,
            max_depth=5,
            max_points=120000,
            rule_order=4,
        ) as grid,
    ):
        res = librsbint.integrate_1e(grid, qtaim, sys, bas, st, duffy_order=6)
        assert len(res["basin_ids"]) == 1
        assert abs(res["populations"].sum() - ref["n_elec"]) < 5e-5
        assert abs(res["kinetic_tau"].sum() - ref["T"]) < 2e-4
        assert abs(res["kinetic_lap"].sum() - ref["T"]) < 2e-4
        assert abs(res["v_en"].sum() - ref["V_en"]) < 2e-4
        assert res["tail_electrons"] < 1e-5
        assert res["unassigned_electrons"] < 1e-6


def test_h2_qtaim_1e_conservation_and_symmetry(tmp_path):
    mol = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", unit="Bohr", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    ref = _pyscf_1e_references(mol, mf)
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
            atol=1e-5,
            init_level=2,
            max_depth=5,
            max_points=120000,
            rule_order=4,
        ) as grid,
    ):
        res = librsbint.integrate_1e(grid, qtaim, sys, bas, st, duffy_order=6)
        assert len(res["basin_ids"]) == 2
        # Symmetry between the two H basins
        assert np.isclose(res["populations"][0], res["populations"][1], atol=1e-4)
        assert np.isclose(res["populations"][0], 1.0, atol=1e-4)
        assert np.isclose(res["kinetic_tau"][0], res["kinetic_tau"][1], atol=2e-4)
        # Zero-flux QTAIM gauge check: tau_A and K_A (Laplacian) agree on each atomic basin!
        assert np.allclose(res["kinetic_tau"], res["kinetic_lap"], atol=1e-3)
        # Conservation against PySCF exact analytic integrals
        assert abs(res["populations"].sum() - ref["n_elec"]) < 1e-4
        assert abs(res["kinetic_tau"].sum() - ref["T"]) < 3e-4
        assert abs(res["v_en"].sum() - ref["V_en"]) < 3e-4
        # Cross-symmetry of V_en(A, K)
        assert np.isclose(res["v_en"][0, 0], res["v_en"][1, 1], atol=3e-4)
        assert np.isclose(res["v_en"][0, 1], res["v_en"][1, 0], atol=3e-4)
        assert res["tail_electrons"] < 1e-5


def test_lih_qtaim_charge_transfer_and_conservation(tmp_path):
    mol = gto.M(atom="Li 0 0 0; H 0 0 3.0", unit="Bohr", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    ref = _pyscf_1e_references(mol, mf)
    h5 = tmp_path / "lih.h5"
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
            max_depth=7,
            max_points=180000,
            rule_order=4,
        ) as grid,
    ):
        res = librsbint.integrate_1e(grid, qtaim, sys, bas, st, duffy_order=6)
        assert len(res["basin_ids"]) == 2
        # LiH is ionic: Li+ (~2.1 e) and H- (~1.9 e)
        assert abs(res["populations"].sum() - ref["n_elec"]) < 5e-4
        assert res["populations"][0] < 2.5 and res["populations"][1] > 1.5
        assert abs(res["kinetic_tau"].sum() - ref["T"]) < 1e-3
        assert abs(res["v_en"].sum() - ref["V_en"]) < 2e-3
        assert res["tail_electrons"] < 1e-4
