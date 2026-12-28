"""M8 reference validation: correlated 2-RDM IQA (CASSCF & MP2) against PySCF."""

from __future__ import annotations

import numpy as np
import pytest
from pyscf import gto, mcscf, mp, scf

import librsbint as lr


def test_stretched_h2_casscf22_iqa_vs_pyscf(tmp_path):
    """Validate stretched H2 (R=2.5 bohr, 6-31G) CASSCF(2,2) 2-RDM IQA vs PySCF."""
    mol = gto.M(atom="H 0 0 -1.25; H 0 0 1.25", basis="6-31g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASSCF(mf, 2, 2).run()
    assert mc.converged

    # Exercise HDF5 CASSCF export/read round-trip on the reference state
    h5 = tmp_path / "h2_casscf22.h5"
    lr.export_pyscf_casscf(mol, mc, h5)
    raw = lr.read_state_hdf5(h5)
    pd = raw["pairdensity"]

    c_mo = raw["electronic"]["mo_coeff_alpha"]
    eri_mo = np.einsum("pqrs,pi,qj,rk,sl->ijkl", mol.intor("int2e"), c_mo, c_mo, c_mo, c_mo)
    dm1_ao = c_mo @ pd["dm1_mo"] @ c_mo.T
    t_ref = float(np.einsum("ij,ij->", dm1_ao, mol.intor("int1e_kin")))
    ven_ref = float(np.einsum("ij,ij->", dm1_ao, mol.intor("int1e_nuc")))
    e_ee_ref = float(0.5 * np.einsum("pqrs,pqrs->", pd["dm2_mo"], eri_mo))

    with (
        lr.load(h5) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, atol=1e-5, init_level=2, max_depth=7, max_points=45000, rule_order=4) as grid,
    ):
        res = wf.run_iqa(
            part,
            grid=grid,
            method="rdm",
            rdm_ordering="chemist",
            eig_tol=1e-12,
            tol_invariant=1e-10,
            eps_fmm=1e-7,
            duffy_order=6,
            max_memory_mb=256,
            fmm_batch_cap=8,
        )

        assert res.basin_ids.size == 2
        assert res.all_nuclei_assigned
        assert res.diagnostics["rdm2_trace_err"] < 1e-12
        assert res.diagnostics["rdm2_contraction_err"] < 1e-12
        assert res.diagnostics["rdm2_recon_err_max"] < 1e-12
        assert res.diagnostics["assembly_residual"] < 1e-12

        assert abs(float(np.sum(res.populations)) - 2.0) < 1e-4
        assert abs(float(np.sum(res.kinetic_tau)) - t_ref) < 1e-4
        assert abs(float(np.sum(res.v_en)) - ven_ref) < 1e-4
        assert abs(res.totals["e_ee"] - e_ee_ref) < 1e-4
        assert abs(res.totals["e_total_assembled"] - float(mc.e_tot)) < 1e-4
        assert res.totals["e_total_assembled"] < float(mf.e_tot) - 0.03

        assert abs(res.e_self[0] - res.e_self[1]) < 1e-13
        assert res.w_matrix is not None
        assert np.allclose(res.w_matrix, res.w_matrix.T, atol=1e-12)
        assert res.to_hdf5(tmp_path / "h2_casscf_res.h5").exists()

        with pytest.raises(lr.LibRsbIntError):
            wf.run_iqa(
                part,
                grid=grid,
                method="rdm",
                dm1_mo=pd["dm1_mo"],
                dm2_mo=0.5 * pd["dm2_mo"],
                tol_invariant=1e-6,
            )


def test_he_mp2_iqa_vs_pyscf():
    """Validate He (6-31G) MP2 2-RDM IQA vs PySCF to <= 1e-4 Eh with contraction audit."""
    mol = gto.M(atom="He 0 0 0", basis="6-31g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run()
    pt = mp.MP2(mf).run()
    dm1_ao = mf.mo_coeff @ pt.make_rdm1() @ mf.mo_coeff.T
    t_ref = float(np.einsum("ij,ij->", dm1_ao, mol.intor("int1e_kin")))
    ven_ref = float(np.einsum("ij,ij->", dm1_ao, mol.intor("int1e_nuc")))

    with (
        lr.from_pyscf(mol, pt) as wf,
        wf.partition("aim", ngrid_axis=7) as part,
        wf.grid(part, atol=1e-5, init_level=2, max_depth=6, max_points=30000, rule_order=4) as grid,
    ):
        # Default strict tol_invariant=1e-6 catches MP2 perturbative O(t2^2) contraction defect
        with pytest.raises(lr.LibRsbIntError):
            wf.run_iqa(part, grid=grid, method="rdm", tol_invariant=1e-6)

        # Explicit perturbative opt-in (tol_invariant=-1.0) records defect and reconstructs E_MP2
        res = wf.run_iqa(
            part,
            grid=grid,
            method="rdm",
            tol_invariant=-1.0,
            eps_fmm=1e-7,
            max_memory_mb=256,
            fmm_batch_cap=8,
        )
        assert res.basin_ids.size == 1
        assert res.diagnostics["rdm2_contraction_err"] > 1e-4
        assert res.diagnostics["assembly_residual"] < 1e-12
        assert abs(float(np.sum(res.populations)) - 2.0) < 1e-4
        assert abs(float(np.sum(res.kinetic_tau)) - t_ref) < 1e-4
        assert abs(float(np.sum(res.v_en)) - ven_ref) < 1e-4
        assert abs(res.totals["e_total_assembled"] - float(pt.e_tot)) < 1e-4
        assert res.totals["e_total_assembled"] < float(mf.e_tot) - 0.01
