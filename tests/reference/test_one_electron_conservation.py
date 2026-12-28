"""M3 one-electron conservation & PySCF cross-validation tests (He, H2, LiH)."""

from __future__ import annotations

import numpy as np

import librsbint as lr


def test_he_1e_conservation(he_sto3g_rhf, pyscf_components):
    mol, mf = he_sto3g_rhf
    ref = pyscf_components(mol, mf)

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as qtaim,
        wf.grid(
            qtaim, atol=1e-5, init_level=2, max_depth=6, max_points=30000, rule_order=4
        ) as grid,
    ):
        res = lr.integrate_1e(grid, qtaim, wf.system, wf.basis, wf.state, duffy_order=6)
        assert len(res["basin_ids"]) == 1
        assert abs(res["populations"].sum() - ref["n_elec"]) < 5e-5
        assert abs(res["kinetic_tau"].sum() - ref["T"]) < 1e-4
        assert abs(res["kinetic_lap"].sum() - ref["T"]) < 1e-4
        assert abs(res["v_en"].sum() - ref["V_en"]) < 1e-4
        assert res["tail_electrons"] < 1e-5
        assert res["unassigned_electrons"] < 1e-6


def test_h2_qtaim_1e_conservation_and_symmetry(h2_sto3g_rhf, pyscf_components):
    mol, mf = h2_sto3g_rhf
    ref = pyscf_components(mol, mf)

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as qtaim,
        wf.grid(
            qtaim, atol=1e-5, init_level=2, max_depth=6, max_points=35000, rule_order=4
        ) as grid,
    ):
        res = lr.integrate_1e(grid, qtaim, wf.system, wf.basis, wf.state, duffy_order=6)
        assert len(res["basin_ids"]) == 2
        assert np.isclose(res["populations"][0], res["populations"][1], atol=1e-13)
        assert np.isclose(res["populations"][0], 1.0, atol=1e-4)
        assert np.isclose(res["kinetic_tau"][0], res["kinetic_tau"][1], atol=1e-13)
        assert np.allclose(res["kinetic_tau"], res["kinetic_lap"], atol=1e-3)
        assert abs(res["populations"].sum() - ref["n_elec"]) < 1e-4
        assert abs(res["kinetic_tau"].sum() - ref["T"]) < 1e-4
        assert abs(res["v_en"].sum() - ref["V_en"]) < 1e-4
        assert np.isclose(res["v_en"][0, 0], res["v_en"][1, 1], atol=1e-13)
        assert np.isclose(res["v_en"][0, 1], res["v_en"][1, 0], atol=1e-13)
        assert res["tail_electrons"] < 1e-5


def test_lih_qtaim_charge_transfer_and_conservation(lih_sto3g_rhf, pyscf_components):
    mol, mf = lih_sto3g_rhf
    ref = pyscf_components(mol, mf)

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as qtaim,
        wf.grid(
            qtaim, atol=1e-5, init_level=2, max_depth=8, max_points=60000, rule_order=4
        ) as grid,
    ):
        res = lr.integrate_1e(grid, qtaim, wf.system, wf.basis, wf.state, duffy_order=6)
        assert len(res["basin_ids"]) == 2
        assert abs(res["populations"].sum() - ref["n_elec"]) < 1e-4
        assert res["populations"][0] < 2.5 and res["populations"][1] > 1.5
        assert abs(res["kinetic_tau"].sum() - ref["T"]) < 1e-4
        assert abs(res["v_en"].sum() - ref["V_en"]) < 1e-4
        assert res["tail_electrons"] < 1e-5
