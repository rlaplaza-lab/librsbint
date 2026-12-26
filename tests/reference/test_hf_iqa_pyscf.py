"""M6 HF-IQA reference validation against PySCF (He, H2, LiH):
- Exact exchange E_x^HF reconstruction
- Full HF-IQA energy reconstruction sum(E_self) + sum_{A<B} E_inter == E_HF^PySCF
- Occupied-orbital unitary rotation invariance of X_AB
- Localization/delocalization index sum rule
- FMM3D vs Direct exchange agreement
- Results.to_hdf5() round-trip schema validation
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from scipy.stats import ortho_group

import librsbint as lr


@pytest.mark.parametrize(
    "label,fixture_name,tol_e",
    [
        ("He", "he_sto3g_rhf", 1e-3),
        ("H2", "h2_sto3g_rhf", 1e-3),
        ("LiH", "lih_sto3g_rhf", 1.5e-3),
    ],
)
def test_hf_iqa_reconstruction_and_fmm_consistency(
    tmp_path, request, pyscf_components, label, fixture_name, tol_e
):
    mol, mf = request.getfixturevalue(fixture_name)
    ref = pyscf_components(mol, mf)

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as qtaim,
        wf.grid(
            qtaim,
            atol=2e-4,
            init_level=2,
            max_depth=7 if label == "LiH" else 4,
            max_points=45000,
            rule_order=4,
        ) as grid,
    ):
        res = wf.run_iqa(qtaim, grid=grid, method="hf", eps_fmm=1e-7)
        aud = res.audit(expected_electrons=ref["n_elec"], reference_e_total=ref["E_tot"])

        assert res.all_nuclei_assigned is True
        assert aud["assembly_residual"] < 1e-12
        assert aud["max_j_asymmetry"] < 1e-7
        assert aud["max_x_asymmetry"] < 1e-7
        assert aud["max_deloc_sum_err"] < 5e-4
        assert abs(res.totals["e_exchange"] - ref["E_x"]) < tol_e
        assert abs(res.totals["e_total_assembled"] - ref["E_tot"]) < tol_e

        # For 2-electron closed-shell (He, H2): exact single-orbital identity X_AB == -0.5 * J_AB
        if label in ("He", "H2"):
            assert np.allclose(res.x_matrix, -0.5 * res.j_matrix, atol=1e-6)

        if lr.features()["fmm3d"]:
            x_dir = lr.hf_exchange(grid, wf.basis, wf.state, backend="direct")
            assert np.max(np.abs(res.x_matrix - x_dir["x_matrix"])) < 1e-6

        res_h5 = tmp_path / f"{label}_results.h5"
        res.to_hdf5(res_h5)
        with h5py.File(res_h5, "r") as f:
            assert f.attrs["schema_name"] == "librsbint"
            assert f["results"].attrs["matrix_convention"] == "raw_ordered"
            assert bool(f["results"].attrs["diagonal_includes_half"]) is False
            assert np.allclose(f["results/e_self"][:], res.e_self)
            assert np.allclose(f["results/e_inter"][:], res.e_inter)
            assert "library_version" in f["provenance"].attrs


def test_occupied_orbital_rotation_invariance_lih(lih_sto3g_rhf):
    """Random unitary/orthogonal rotation of occupied MOs must leave X_AB strictly invariant."""
    mol, mf = lih_sto3g_rhf
    data = lr.extract_pyscf_data(mol, mf)
    e = data["electronic"]

    u2 = ortho_group.rvs(2, random_state=12345)
    ca_rot = e["mo_coeff_alpha"].copy()
    ca_rot[:, :2] = ca_rot[:, :2] @ u2

    with (
        lr.from_pyscf(mol, mf) as wf,
        lr.ElectronicState(
            e["overlap"],
            e["dm_alpha"],
            e["dm_beta"],
            e["n_alpha"],
            e["n_beta"],
            is_restricted=bool(e["is_restricted"]),
            mo_coeff_alpha=ca_rot,
            mo_occ_alpha=e["mo_occ_alpha"],
        ) as st_rot,
        wf.partition("aim", ngrid_axis=9) as qtaim,
        wf.grid(
            qtaim, atol=1e-3, init_level=2, max_depth=3, max_points=15000, rule_order=4
        ) as grid,
    ):
        x1 = lr.hf_exchange(grid, wf.basis, wf.state, backend="direct")
        x2 = lr.hf_exchange(grid, wf.basis, st_rot, backend="direct")
        assert np.max(np.abs(x1["x_matrix"] - x2["x_matrix"])) < 1e-11
        assert np.max(np.abs(x1["deloc_matrix"] - x2["deloc_matrix"])) < 1e-11
