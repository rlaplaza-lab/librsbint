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


def _assert_hf_components(
    res: lr.Results, ref: dict[str, float], tol: float, tol_tot: float | None = None
) -> None:
    """Assert every HF energy component and assembled total against PySCF (no cancellation)."""
    tt = tol if tol_tot is None else tol_tot
    assert abs(float(np.sum(res.populations)) - ref["n_elec"]) < tol
    assert abs(float(np.sum(res.kinetic_tau)) - ref["T"]) < tol
    assert abs(float(np.sum(res.v_en)) - ref["V_en"]) < tol
    assert abs(res.totals["e_hartree"] - ref["E_H"]) < tol
    assert abs(res.totals["e_exchange"] - ref["E_x"]) < tol
    assert abs(res.totals["e_total_components"] - ref["E_tot"]) < tt
    assert abs(res.totals["e_total_assembled"] - ref["E_tot"]) < tt


@pytest.mark.parametrize(
    "label,fixture_name,max_depth,max_points,rule_order,tol_e",
    [
        ("He", "he_sto3g_rhf", 6, 25000, 4, 1e-4),
        ("H2", "h2_sto3g_rhf", 6, 30000, 4, 1e-4),
        ("H2_631G", "h2_631g_rhf", 6, 30000, 4, 1e-4),
        ("LiH", "lih_sto3g_rhf", 8, 60000, 4, 1e-4),
    ],
)
def test_hf_iqa_reconstruction_and_fmm_consistency(
    tmp_path,
    request,
    pyscf_components,
    label,
    fixture_name,
    max_depth,
    max_points,
    rule_order,
    tol_e,
):
    mol, mf = request.getfixturevalue(fixture_name)
    ref = pyscf_components(mol, mf)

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
        res = wf.run_iqa(
            qtaim, grid=grid, method="hf", eps_fmm=1e-7, max_memory_mb=256, fmm_batch_cap=8
        )
        aud = res.audit(expected_electrons=ref["n_elec"], reference_e_total=ref["E_tot"])

        assert res.all_nuclei_assigned is True
        assert aud["assembly_residual"] < 1e-12
        assert aud["max_j_asymmetry"] < 1e-7
        assert aud["max_x_asymmetry"] < 1e-7
        assert aud["max_deloc_sum_err"] < 1e-4
        _assert_hf_components(res, ref, tol_e)

        # For 2-electron closed-shell (He, H2): exact single-orbital identity X_AB == -0.5 * J_AB
        if label in ("He", "H2", "H2_631G"):
            assert np.allclose(res.x_matrix, -0.5 * res.j_matrix, atol=1e-6)

        if lr.features()["fmm3d"] and label in ("He", "H2"):
            bsym = qtaim.symmetry(wf) if res.metadata.get("symmetry_used") else None
            x_dir = lr.hf_exchange(grid, wf.basis, wf.state, backend="direct", symmetry=bsym)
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


@pytest.mark.parametrize(
    "label,fixture_name,rule_order,max_points,tol_comp,tol_tot",
    [
        ("H2O_STO3G", "h2o_sto3g_rhf", 4, 80000, 1e-4, 1e-4),
        ("H2O_631G", "h2o_631g_rhf", 4, 95000, 1e-4, 1e-4),
    ],
)
def test_h2o_heavy_atom_hf_iqa_components(
    request, pyscf_components, label, fixture_name, rule_order, max_points, tol_comp, tol_tot
):
    """Verify <= 1e-4 Eh component & total HF-IQA recovery on heavy-atom H2O (STO-3G & 6-31G)."""
    mol, mf = request.getfixturevalue(fixture_name)
    ref = pyscf_components(mol, mf)

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as qtaim,
        wf.grid(
            qtaim,
            atol=1e-5,
            init_level=2,
            max_depth=8,
            max_points=max_points,
            rule_order=rule_order,
        ) as grid,
    ):
        res = wf.run_iqa(
            qtaim, grid=grid, method="hf", eps_fmm=1e-6, max_memory_mb=512, fmm_batch_cap=8
        )
        assert res.all_nuclei_assigned is True
        assert res.diagnostics["assembly_residual"] < 1e-12
        _assert_hf_components(res, ref, tol_comp, tol_tot=tol_tot)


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


def test_default_grid_energy_and_symmetry_accuracy(h2_sto3g_rhf, h2o_sto3g_rhf, pyscf_components):
    """Default run_iqa() recovers exact PySCF energies within 1e-4 Eh and <1e-13 symmetry."""
    sym_keys = (
        "max_pop_orbit_spread",
        "max_kinetic_orbit_spread",
        "max_e_self_orbit_spread",
        "max_e_inter_orbit_spread",
        "max_deloc_orbit_spread",
        "max_j_orbit_spread",
        "max_x_orbit_spread",
        "max_ven_orbit_spread",
    )
    for mol, mf in (h2_sto3g_rhf, h2o_sto3g_rhf):
        ref = pyscf_components(mol, mf)
        with lr.from_pyscf(mol, mf) as wf, wf.partition("aim", ngrid_axis=9) as qtaim:
            bsym = qtaim.symmetry(wf)
            assert bsym is not None
            res = wf.run_iqa(qtaim, method="hf", max_memory_mb=512, fmm_batch_cap=8)
            assert res.metadata["symmetry_used"] is True
            assert res.all_nuclei_assigned is True
            aud = res.audit(
                expected_electrons=ref["n_elec"], reference_e_total=ref["E_tot"], symmetry=bsym
            )
            assert aud["assembly_residual"] < 1e-13
            for key in sym_keys:
                assert aud[key] < 1e-13, f"{key}={aud[key]}"
            _assert_hf_components(res, ref, 1e-4)


def test_deeper_grid_1e6_eh_accuracy(he_sto3g_rhf, h2_sto3g_rhf, pyscf_components):
    """Deeper octree + order-6 GL + tail frusta recovers exact PySCF energies within 1e-6 Eh."""
    for label, (mol, mf) in (("He", he_sto3g_rhf), ("H2", h2_sto3g_rhf)):
        ref = pyscf_components(mol, mf)
        with (
            lr.from_pyscf(mol, mf) as wf,
            wf.partition("aim", ngrid_axis=9) as qtaim,
            wf.grid(
                qtaim,
                atol=1e-7,
                rtol=1e-8,
                init_level=2,
                max_depth=8,
                max_points=180000,
                rule_order=6,
                use_beta_spheres=(label == "He"),
                use_tail_frusta=True,
            ) as grid,
        ):
            res = wf.run_iqa(
                qtaim,
                grid=grid,
                method="hf",
                eps_fmm=1e-9,
                eps_screen=0.0,
                duffy_order=8,
                max_memory_mb=512,
                fmm_batch_cap=8,
            )
            assert res.all_nuclei_assigned is True
            assert res.diagnostics["assembly_residual"] < 1e-13
            _assert_hf_components(res, ref, 1e-6)
            if label == "H2":
                bsym = qtaim.symmetry(wf)
                assert bsym is not None
                aud = res.audit(symmetry=bsym)
                assert aud["max_pop_orbit_spread"] < 1e-13
                assert aud["max_e_self_orbit_spread"] < 1e-13
                assert aud["max_j_orbit_spread"] < 1e-13
                assert aud["max_x_orbit_spread"] < 1e-13
                assert aud["max_ven_orbit_spread"] < 1e-13
