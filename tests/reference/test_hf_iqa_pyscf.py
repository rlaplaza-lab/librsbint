"""M6 HF-IQA reference validation against PySCF (He, H2, LiH, H2O):
- Exact exchange E_x^HF reconstruction
- Full HF-IQA energy reconstruction sum(E_self) + sum_{A<B} E_inter == E_HF^PySCF
- Occupied-orbital unitary rotation invariance of X_AB
- Localization/delocalization index sum rule
- FMM3D vs Direct exchange agreement
- ELF non-atomic nuclear_policy='separate'
- Results.to_hdf5() round-trip schema validation
"""

import h5py
import numpy as np
import pytest
from pyscf import gto, scf
from scipy.stats import ortho_group

import librsbint


def _pyscf_hf_components(mol, mf):
    dm = mf.make_rdm1()
    if dm.ndim == 3:
        da, db = dm[0], dm[1]
        d_tot = da + db
        j_ao, k_ao = mf.get_jk(mol, (da, db))
        eh = float(0.5 * np.einsum("ij,ij->", d_tot, j_ao[0] + j_ao[1]))
        ex = float(-0.5 * (np.einsum("ij,ij->", da, k_ao[0]) + np.einsum("ij,ij->", db, k_ao[1])))
    else:
        d_tot = dm
        j_ao, k_ao = mf.get_jk(mol, dm)
        eh = float(0.5 * np.einsum("ij,ij->", dm, j_ao))
        ex = float(-0.25 * np.einsum("ij,ij->", dm, k_ao))
    return {
        "n_elec": float(sum(mol.nelec)),
        "T": float(np.einsum("ij,ij->", d_tot, mol.intor("int1e_kin"))),
        "V_en": float(np.einsum("ij,ij->", d_tot, mol.intor("int1e_nuc"))),
        "E_H": eh,
        "E_x": ex,
        "V_nn": float(mol.energy_nuc()),
        "E_tot": float(mf.e_tot),
    }


@pytest.mark.parametrize(
    "label,atom,basis,tol_e",
    [
        ("He", "He 0 0 0", "sto-3g", 1e-3),
        ("H2", "H 0 0 -0.7; H 0 0 0.7", "sto-3g", 1e-3),
        ("LiH", "Li 0 0 0; H 0 0 3.0", "sto-3g", 1.5e-3),
    ],
)
def test_hf_iqa_reconstruction_and_fmm_consistency(tmp_path, label, atom, basis, tol_e):
    mol = gto.M(atom=atom, unit="Bohr", basis=basis, verbose=0)
    mf = scf.RHF(mol).run()
    ref = _pyscf_hf_components(mol, mf)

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
            max_depth=7 if label == "LiH" else 4,
            max_points=45000,
            rule_order=4,
        ) as grid,
    ):
        backend = "fmm" if librsbint.features()["fmm3d"] else "direct"
        res = librsbint.run_iqa(
            sys, bas, st, qtaim, grid=grid, method="hf", backend=backend, eps_fmm=1e-7
        )
        aud = res.audit(expected_electrons=ref["n_elec"], reference_e_total=ref["E_tot"])

        assert res.all_nuclei_assigned is True
        assert aud["assembly_residual"] < 1e-12
        assert aud["max_j_asymmetry"] < 1e-7
        assert aud["max_x_asymmetry"] < 1e-7
        assert aud["max_deloc_sum_err"] < 5e-4
        assert abs(res.totals["e_exchange"] - ref["E_x"]) < tol_e
        assert abs(res.totals["e_total_assembled"] - ref["E_tot"]) < tol_e

        # For 2-electron closed-shell (He, H2): exact single-orbital identity X_AB == -0.5 * J_AB!
        if label in ("He", "H2"):
            assert np.allclose(res.x_matrix, -0.5 * res.j_matrix, atol=1e-6)

        # Verify FMM vs Direct exact agreement on X_AB when FMM3D is built
        if librsbint.features()["fmm3d"]:
            x_dir = librsbint.hf_exchange(grid, bas, st, backend="direct")
            assert np.max(np.abs(res.x_matrix - x_dir["x_matrix"])) < 1e-6

        # HDF5 Results round-trip
        res_h5 = tmp_path / f"{label}_results.h5"
        res.to_hdf5(res_h5)
        with h5py.File(res_h5, "r") as f:
            assert f.attrs["schema_name"] == "librsbint"
            assert f["results"].attrs["matrix_convention"] == "raw_ordered"
            assert bool(f["results"].attrs["diagonal_includes_half"]) is False
            assert np.allclose(f["results/e_self"][:], res.e_self)
            assert np.allclose(f["results/e_inter"][:], res.e_inter)
            assert "library_version" in f["provenance"].attrs


def test_occupied_orbital_rotation_invariance_lih(tmp_path):
    """Random unitary/orthogonal rotation of occupied MOs must leave X_AB strictly invariant."""
    mol = gto.M(atom="Li 0 0 0; H 0 0 3.0", unit="Bohr", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    h5 = tmp_path / "lih_rot.h5"
    librsbint.export_pyscf_state(mol, mf, h5)
    data = librsbint.read_state_hdf5(h5)

    # Rotate the 2 occupied MOs by a deterministic orthogonal matrix U in O(2)
    u2 = ortho_group.rvs(2, random_state=12345)
    ca_orig = data["electronic"]["mo_coeff_alpha"].copy()
    ca_rot = ca_orig.copy()
    ca_rot[:, :2] = ca_orig[:, :2] @ u2

    with (
        librsbint.System.from_hdf5(h5) as sys,
        librsbint.GaussianBasis.from_hdf5(h5) as bas,
        librsbint.ElectronicState.from_hdf5(h5) as st_orig,
        librsbint.ElectronicState.from_hdf5(h5) as st_rot,
        librsbint.Partition.qtaim(sys, bas, st_orig, ngrid_axis=9) as qtaim,
        librsbint.Grid.build(
            sys,
            bas,
            st_orig,
            qtaim,
            atol=1e-3,
            init_level=2,
            max_depth=3,
            max_points=15000,
            rule_order=4,
        ) as grid,
    ):
        st_rot.set_mos(ca_rot, data["electronic"]["mo_occ_alpha"])
        x1 = librsbint.hf_exchange(grid, bas, st_orig, backend="direct")
        x2 = librsbint.hf_exchange(grid, bas, st_rot, backend="direct")
        assert np.max(np.abs(x1["x_matrix"] - x2["x_matrix"])) < 1e-11
        assert np.max(np.abs(x1["deloc_matrix"] - x2["deloc_matrix"])) < 1e-11


def test_h2o_elf_non_atomic_separate_nuclear_policy(tmp_path):
    """Non-atomic ELF basins keep nuclear terms separate without fabricating nuclear ownership."""
    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11", unit="Bohr", basis="sto-3g", verbose=0
    )
    mf = scf.RHF(mol).run()
    h5 = tmp_path / "h2o_elf.h5"
    librsbint.export_pyscf_state(mol, mf, h5)

    with (
        librsbint.System.from_hdf5(h5) as sys,
        librsbint.GaussianBasis.from_hdf5(h5) as bas,
        librsbint.ElectronicState.from_hdf5(h5) as st,
        librsbint.Partition.elf(sys, bas, st, ngrid_axis=9) as elf,
        librsbint.Grid.build(
            sys, bas, st, elf, atol=5e-2, init_level=1, max_depth=1, max_points=1000, rule_order=2
        ) as grid,
    ):
        res = librsbint.run_iqa(
            sys, bas, st, elf, grid=grid, method="hf", backend="direct", nuclear_policy="separate"
        )
        assert res.nuclear_policy == "separate"
        assert res.all_nuclei_assigned is False
        assert np.all(res.nucleus_to_basin == 0)
        assert res.v_en.shape[1] == 3
        assert res.v_nn.shape == (3, 3)
        assert res.totals["e_exchange"] < 0.0
        assert res.totals["e_hartree"] > 0.0
