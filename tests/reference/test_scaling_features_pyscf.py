"""Lightweight PySCF verification for scaling features:
1. Built-in Lowdin PM localization vs canonical vs PySCF lo.PM (RKS & UKS DFT-IQA)
2. Active-space CAS 2-RDM (n_core > 0) vs full-space 2-RDM (n_core = 0)
3. Fragment / Group IQA (basin_groups) exact additivity
4. Detailed per-stage performance counters in Results.diagnostics
"""

from __future__ import annotations

import numpy as np
import pytest
from pyscf import dft, gto, lo, mcscf, scf

import librsbint as lr


def _backend() -> str:
    return "fmm" if lr.features()["fmm3d"] else "direct"


def test_localized_and_pyscf_lo_dft_iqa_invariance() -> None:
    """Built-in PM localization + screening matches canonical and PySCF lo.PM on H2O/PBE0."""
    if not lr.features()["libxc"]:
        pytest.skip("Libxc not built")

    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        basis="sto-3g",
        unit="Bohr",
        verbose=0,
    )
    mf = dft.RKS(mol)
    mf.xc = "pbe0"
    mf.grids.level = 3
    mf.kernel()

    be = _backend()
    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, atol=2e-3, max_depth=4, max_points=12000, rule_order=3) as grid,
    ):
        res_canon = lr.run_iqa(
            wf,
            part,
            grid=grid,
            method="dft_pendas2016",
            functional="pbe0",
            backend=be,
            localize_mos=False,
            eps_screen=0.0,
            eps_fmm=1e-7,
        )
        res_loc = lr.run_iqa(
            wf,
            part,
            grid=grid,
            method="dft_pendas2016",
            functional="pbe0",
            backend=be,
            localize_mos=True,
            eps_screen=1e-6,
            eps_fmm=1e-7,
            max_memory_mb=1024,
            fmm_batch_cap=16,
        )

    assert np.allclose(res_loc.x_matrix, res_canon.x_matrix, atol=2e-6, rtol=1e-6)
    assert np.allclose(res_loc.v_xc, res_canon.v_xc, atol=2e-6, rtol=1e-6)
    assert np.allclose(res_loc.e_self, res_canon.e_self, atol=2e-6, rtol=1e-6)
    assert np.allclose(res_loc.deloc_matrix, res_canon.deloc_matrix, atol=1e-10)
    assert res_loc.diagnostics["assembly_residual"] < 1e-12
    assert res_loc.diagnostics["dft_additivity_residual"] < 1e-12
    assert res_loc.diagnostics["n_pairs_total"] >= res_loc.diagnostics["n_pairs_kept"] > 0
    assert "t_localize_s" in res_loc.diagnostics
    assert "t_exchange_s" in res_loc.diagnostics

    # Verify compatibility with pre-localized PySCF orbitals (localize_mos=False)
    occ_idx = mf.mo_occ > 1e-8
    c_pm = lo.PM(mol, mf.mo_coeff[:, occ_idx]).kernel()
    mf_pm = dft.RKS(mol)
    mf_pm.mo_coeff = mf.mo_coeff.copy()
    mf_pm.mo_coeff[:, occ_idx] = c_pm
    mf_pm.mo_occ = mf.mo_occ.copy()
    mf_pm.e_tot = mf.e_tot

    with (
        lr.from_pyscf(mol, mf_pm) as wf_pm,
        wf_pm.partition("aim", ngrid_axis=9) as part,
        wf_pm.grid(part, atol=2e-3, max_depth=4, max_points=12000, rule_order=3) as grid,
    ):
        res_pyscf_lo = lr.run_iqa(
            wf_pm,
            part,
            grid=grid,
            method="dft_pendas2016",
            functional="pbe0",
            backend=be,
            localize_mos=False,
            eps_screen=1e-6,
            eps_fmm=1e-7,
        )
    e_diff = abs(res_pyscf_lo.totals["e_total_assembled"] - res_canon.totals["e_total_assembled"])
    assert e_diff < 5e-5


def test_open_shell_uks_localized_dft_iqa() -> None:
    """Open-shell UKS (O2 triplet, STO-3G) localized exchange matches canonical."""
    if not lr.features()["libxc"]:
        pytest.skip("Libxc not built")

    mol = gto.M(atom="O 0 0 -1.14; O 0 0 1.14", basis="sto-3g", spin=2, unit="Bohr", verbose=0)
    mf = dft.UKS(mol)
    mf.xc = "pbe0"
    mf.grids.level = 3
    mf.kernel()

    be = _backend()
    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, atol=3e-3, max_depth=4, max_points=10000, rule_order=3) as grid,
    ):
        r_can = lr.run_iqa(
            wf,
            part,
            grid=grid,
            method="dft_pendas2016",
            functional="pbe0",
            backend=be,
            localize_mos=False,
            eps_screen=0.0,
        )
        r_loc = lr.run_iqa(
            wf,
            part,
            grid=grid,
            method="dft_pendas2016",
            functional="pbe0",
            backend=be,
            localize_mos=True,
            eps_screen=1e-6,
        )
    assert np.allclose(r_loc.x_matrix, r_can.x_matrix, atol=2e-6, rtol=1e-6)
    assert np.allclose(r_loc.e_self, r_can.e_self, atol=2e-6, rtol=1e-6)
    assert r_loc.diagnostics["assembly_residual"] < 1e-12


def test_cas_active_space_rdm2_matches_full_space() -> None:
    """Active-space separated CAS 2-RDM (n_core > 0) reproduces full-space 2-RDM exactly."""
    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        basis="sto-3g",
        unit="Bohr",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    # H2O STO-3G has 7 MOs, 10 electrons -> CAS(4, 4) has n_core=3, n_act=4
    mc = mcscf.CASSCF(mf, 4, 4).run()
    dm1_act, dm2_act = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)

    be = _backend()
    with (
        lr.from_pyscf(mol, mc) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, atol=3e-3, max_depth=4, max_points=10000, rule_order=3) as grid,
    ):
        res_full = lr.run_iqa(
            wf,
            part,
            grid=grid,
            method="rdm",
            n_core=0,
            tol_invariant=1e-8,
            backend=be,
            eps_fmm=1e-7,
        )
        res_cas = lr.run_iqa(
            wf,
            part,
            grid=grid,
            method="rdm",
            n_core=int(mc.ncore),
            dm1_mo=dm1_act,
            dm2_mo=dm2_act,
            tol_invariant=1e-8,
            backend=be,
            eps_fmm=1e-7,
            localize_mos=True,
            eps_screen=0.0,
        )

    assert np.allclose(res_cas.j_matrix, res_full.j_matrix, atol=1e-10)
    assert np.allclose(res_cas.x_matrix, res_full.x_matrix, atol=2e-6, rtol=1e-6)
    assert np.allclose(res_cas.e_self, res_full.e_self, atol=2e-6, rtol=1e-6)
    assert np.allclose(res_cas.v_xc, res_full.v_xc, atol=2e-6, rtol=1e-6)
    assert res_cas.diagnostics["assembly_residual"] < 1e-12


def test_fragment_group_iqa_exact_additivity() -> None:
    """Fragment grouping (basin_groups) reproduces exact post-hoc summation of atomic HF-IQA."""
    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        basis="sto-3g",
        unit="Bohr",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    be = _backend()

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, atol=3e-3, max_depth=4, max_points=10000, rule_order=3) as grid,
    ):
        res_atom = lr.run_iqa(
            wf,
            part,
            grid=grid,
            method="hf",
            backend=be,
            localize_mos=False,
            eps_screen=0.0,
            eps_fmm=1e-7,
        )
        bids = [int(b) for b in res_atom.basin_ids]
        assert len(bids) == 3
        res_frag = lr.run_iqa(
            wf,
            part,
            grid=grid,
            method="hf",
            backend=be,
            localize_mos=False,
            eps_screen=0.0,
            eps_fmm=1e-7,
            basin_groups=[[bids[0]], [bids[1], bids[2]]],
        )
        res_frag_dict = lr.run_iqa(
            wf,
            part,
            grid=grid,
            method="hf",
            backend=be,
            localize_mos=False,
            eps_screen=0.0,
            eps_fmm=1e-7,
            basin_groups={bids[0]: 10, bids[1]: 20, bids[2]: 20},
        )

    assert res_frag.e_self.size == 2
    assert res_frag.diagnostics["assembly_residual"] < 1e-12
    assert np.allclose(res_frag_dict.e_self, res_frag.e_self, atol=1e-12)
    assert np.allclose(res_frag_dict.e_inter, res_frag.e_inter, atol=1e-12)
    assert res_frag_dict.basin_labels == ["G10", "G20"]
    e_self_g1_ref = res_atom.e_self[0]
    e_self_g2_ref = res_atom.e_self[1] + res_atom.e_self[2] + res_atom.e_inter[1, 2]
    e_inter_ref = res_atom.e_inter[0, 1] + res_atom.e_inter[0, 2]
    assert abs(res_frag.e_self[0] - e_self_g1_ref) < 5e-7
    assert abs(res_frag.e_self[1] - e_self_g2_ref) < 5e-7
    assert abs(res_frag.e_inter[0, 1] - e_inter_ref) < 5e-7
    assert abs(res_frag.totals["e_total_assembled"] - res_atom.totals["e_total_assembled"]) < 5e-7
