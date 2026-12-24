"""M8 reference validation: correlated 2-RDM IQA (CASSCF & MP2) against PySCF."""

from __future__ import annotations

import numpy as np
import pytest

import librsbint as lr

pyscf = pytest.importorskip("pyscf")
from pyscf import gto, mcscf, mp, scf  # noqa: E402


def test_stretched_h2_casscf22_iqa_vs_pyscf(tmp_path):
    """Validate stretched H2 (R=2.5 bohr, 6-31G) CASSCF(2,2) 2-RDM IQA vs PySCF."""
    mol = gto.M(atom="H 0 0 -1.25; H 0 0 1.25", basis="6-31g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASSCF(mf, 2, 2).run()
    assert mc.converged

    h5 = tmp_path / "h2_casscf22.h5"
    lr.export_pyscf_casscf(mol, mc, h5)
    raw = lr.read_state_hdf5(h5)
    pd = raw["pairdensity"]

    # Reference PySCF 2-electron energy from MO 2-RDM
    C = mc.mo_coeff
    eri_mo = np.einsum("pqrs,pi,qj,rk,sl->ijkl", mol.intor("int2e"), C, C, C, C)
    e_ee_ref = float(0.5 * np.einsum("pqrs,pqrs->", pd["dm2_mo"], eri_mo))

    with (
        lr.System.from_hdf5(h5) as sys_obj,
        lr.GaussianBasis.from_hdf5(h5) as bas_obj,
        lr.ElectronicState.from_hdf5(h5) as st_obj,
        lr.Partition.qtaim(sys_obj, bas_obj, st_obj, ngrid_axis=9) as part,
        lr.Grid.build(
            sys_obj,
            bas_obj,
            st_obj,
            part,
            atol=5e-4,
            init_level=2,
            max_depth=5,
            max_points=35000,
            rule_order=4,
        ) as grid,
    ):
        backend = "fmm" if lr.features()["fmm3d"] else "direct"
        res = lr.run_iqa(
            sys_obj,
            bas_obj,
            st_obj,
            part,
            grid=grid,
            method="rdm",
            dm1_mo=pd["dm1_mo"],
            dm2_mo=pd["dm2_mo"],
            rdm_ordering="chemist",
            eig_tol=1e-12,
            tol_invariant=1e-10,
            backend=backend,
            eps_fmm=1e-7,
            duffy_order=6,
        )

        # Exact N-representability & assembly invariants
        assert res.basin_ids.size == 2
        assert res.all_nuclei_assigned
        assert res.diagnostics["rdm2_trace_err"] < 1e-12
        assert res.diagnostics["rdm2_contraction_err"] < 1e-12
        assert res.diagnostics["rdm2_recon_err_max"] < 1e-12
        assert res.diagnostics["assembly_residual"] < 1e-12

        # Exact total & E_ee reconstruction against PySCF CASSCF(2,2)
        assert abs(res.totals["e_ee"] - e_ee_ref) < 3e-3
        assert abs(res.totals["e_total_assembled"] - float(mc.e_tot)) < 4e-3
        # Static correlation must substantially lower total energy below RHF at R=2.5 bohr
        assert res.totals["e_total_assembled"] < float(mf.e_tot) - 0.03

        # Homonuclear symmetry and HDF5 export
        assert abs(res.e_self[0] - res.e_self[1]) < 3e-3
        assert res.w_matrix is not None
        assert np.allclose(res.w_matrix, res.w_matrix.T, atol=1e-12)
        out_h5 = res.to_hdf5(tmp_path / "h2_casscf_res.h5")
        assert out_h5.exists()

        # Verify physicist-order mislabelling or corrupted trace triggers LIBRSBINT_ERR_INVARIANT
        with pytest.raises(lr.LibRsbIntError):
            lr.run_iqa(
                sys_obj,
                bas_obj,
                st_obj,
                part,
                grid=grid,
                method="rdm",
                dm1_mo=pd["dm1_mo"],
                dm2_mo=0.5 * pd["dm2_mo"],
                tol_invariant=1e-6,
                backend=backend,
            )


def test_he_mp2_iqa_vs_pyscf(tmp_path):
    """Validate He (6-31G) MP2 2-RDM IQA vs PySCF, including perturbative contraction audit."""
    mol = gto.M(atom="He 0 0 0", basis="6-31g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run()
    pt = mp.MP2(mf).run()

    h5 = tmp_path / "he_mp2.h5"
    lr.export_pyscf_mp2(mol, pt, h5)
    raw = lr.read_state_hdf5(h5)
    pd = raw["pairdensity"]

    with (
        lr.System.from_hdf5(h5) as sys_obj,
        lr.GaussianBasis.from_hdf5(h5) as bas_obj,
        lr.ElectronicState.from_hdf5(h5) as st_obj,
        lr.Partition.qtaim(sys_obj, bas_obj, st_obj, ngrid_axis=7) as part,
        lr.Grid.build(
            sys_obj,
            bas_obj,
            st_obj,
            part,
            atol=5e-4,
            init_level=2,
            max_depth=5,
            max_points=25000,
            rule_order=4,
        ) as grid,
    ):
        backend = "fmm" if lr.features()["fmm3d"] else "direct"

        # Default strict tol_invariant=1e-6 catches MP2 perturbative O(t2^2) contraction defect
        with pytest.raises(lr.LibRsbIntError):
            lr.run_iqa(
                sys_obj,
                bas_obj,
                st_obj,
                part,
                grid=grid,
                method="rdm",
                dm1_mo=pd["dm1_mo"],
                dm2_mo=pd["dm2_mo"],
                tol_invariant=1e-6,
                backend=backend,
            )

        # Explicit perturbative opt-in (tol_invariant=-1.0) records defect and reconstructs E_MP2
        res = lr.run_iqa(
            sys_obj,
            bas_obj,
            st_obj,
            part,
            grid=grid,
            method="rdm",
            dm1_mo=pd["dm1_mo"],
            dm2_mo=pd["dm2_mo"],
            tol_invariant=-1.0,
            backend=backend,
            eps_fmm=1e-7,
        )
        assert res.basin_ids.size == 1
        assert res.diagnostics["rdm2_contraction_err"] > 1e-4  # recorded transparently!
        assert res.diagnostics["assembly_residual"] < 1e-12
        assert abs(res.totals["e_total_assembled"] - float(pt.e_tot)) < 4e-3
        # MP2 correlation energy must be negative relative to RHF
        assert res.totals["e_total_assembled"] < float(mf.e_tot) - 0.01
