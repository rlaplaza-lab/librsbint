"""M4/M5 direct continuous-cell Coulomb conventions & FMM3D vs Direct parity against PySCF."""

from __future__ import annotations

import numpy as np
import pytest

import librsbint as lr


def test_he_and_h2_direct_coulomb_vs_pyscf(he_sto3g_rhf, h2_sto3g_rhf, pyscf_components):
    """Verify direct Coulomb conventions and PySCF E_H accuracy to <= 1e-4 Eh on He and H2."""
    mol_he, mf_he = he_sto3g_rhf
    eh_he = pyscf_components(mol_he, mf_he)["E_H"]
    with (
        lr.from_pyscf(mol_he, mf_he) as wf,
        wf.partition("aim", ngrid_axis=9) as qtaim,
        wf.grid(qtaim, atol=1e-5, init_level=2, max_depth=6, max_points=25000, rule_order=4) as g,
    ):
        res = lr.direct_coulomb(g, wf.basis, wf.state)
        assert res["matrix_convention"] == "raw_ordered"
        assert res["diagonal_includes_half"] is False
        assert res["j_matrix"].shape == (1, 1)
        assert res["e_hartree"] > 0.0
        assert abs(res["e_hartree"] - eh_he) < 1e-4

    mol_h2, mf_h2 = h2_sto3g_rhf
    eh_h2 = pyscf_components(mol_h2, mf_h2)["E_H"]
    with (
        lr.from_pyscf(mol_h2, mf_h2) as wf,
        wf.partition("aim", ngrid_axis=9) as qtaim,
        wf.grid(qtaim, atol=1e-5, init_level=2, max_depth=6, max_points=30000, rule_order=4) as g,
    ):
        res = lr.direct_coulomb(g, wf.basis, wf.state)
        j = res["j_matrix"]
        assert j.shape == (2, 2)
        assert np.isclose(j[0, 1], j[1, 0], atol=1e-12)
        assert np.isclose(j[0, 0], j[1, 1], atol=1e-4)
        assert np.isclose(res["e_hartree"], res["e_hartree_intra"].sum() + j[0, 1], atol=1e-13)
        assert abs(res["e_hartree"] - eh_h2) < 1e-4
        res_sym = lr.direct_coulomb(g, wf.basis, wf.state, symmetry=qtaim.symmetry(wf))
        assert np.isclose(res_sym["j_matrix"][0, 0], res_sym["j_matrix"][1, 1], atol=1e-13)
        assert abs(res_sym["e_hartree"] - eh_h2) < 1e-4


@pytest.mark.usefixtures("require_fmm3d")
@pytest.mark.parametrize(
    "label,fixture_name,max_depth,max_points,rule_order",
    [
        ("He", "he_sto3g_rhf", 6, 25000, 4),
        ("H2", "h2_sto3g_rhf", 6, 30000, 4),
        ("LiH", "lih_sto3g_rhf", 8, 60000, 4),
    ],
)
def test_fmm3d_matches_direct_reference(
    request, pyscf_components, label, fixture_name, max_depth, max_points, rule_order
):
    mol, mf = request.getfixturevalue(fixture_name)
    eh_pyscf = pyscf_components(mol, mf)["E_H"]

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as qtaim,
        wf.grid(
            qtaim,
            atol=1e-5,
            init_level=2,
            max_depth=max_depth,
            max_points=max_points,
            rule_order=rule_order,
        ) as grid,
    ):
        res_dir = lr.coulomb_matrix(grid, wf.basis, wf.state, backend="direct")
        res_fmm = lr.coulomb_matrix(grid, wf.basis, wf.state, backend="fmm", eps_fmm=1e-7)

        max_diff = float(np.max(np.abs(res_fmm["j_matrix"] - res_dir["j_matrix"])))
        assert max_diff < 1e-6, f"{label}: FMM vs Direct max|dJ| = {max_diff:.3e}"
        assert abs(res_fmm["e_hartree"] - res_dir["e_hartree"]) < 1e-6
        assert np.allclose(res_fmm["j_matrix"], res_fmm["j_matrix"].T, atol=1e-7)
        assert abs(res_fmm["e_hartree"] - eh_pyscf) < 1e-4
