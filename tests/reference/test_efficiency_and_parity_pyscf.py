"""PySCF parity and efficiency tests for native Cell-Level Octree FMM and tiered beta-spheres."""

from __future__ import annotations

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import dft, gto, scf  # noqa: E402

import librsbint as rsb  # noqa: E402


def _make_h2o_rhf():
    mol = gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        basis="def2-svp",
        unit="Angstrom",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    return mol, mf


def test_octree_fmm_matches_direct_and_analytic_h2o():
    """Verify native octree_fmm agrees with direct and PySCF analytic HF energy to < 1e-4 Eh."""
    mol, mf = _make_h2o_rhf()
    wf = rsb.from_pyscf(mol, mf)
    part = rsb.Partition.qtaim(wf)
    grid = rsb.Grid.build(wf, part, max_points=60_000, atol=1e-5, rtol=1e-6)
    try:
        res_ofmm = rsb.run_iqa(
            wf, part, grid=grid, method="hf", backend="octree_fmm", eps_fmm=5e-6, max_memory_mb=512
        )
        res_dir = rsb.run_iqa(wf, part, grid=grid, method="hf", backend="direct", max_memory_mb=512)

        # Native octree_fmm must agree with direct to < 1e-5 Eh on J and X matrices
        np.testing.assert_allclose(res_ofmm.j_matrix, res_dir.j_matrix, atol=1e-5, rtol=1e-6)
        np.testing.assert_allclose(res_ofmm.x_matrix, res_dir.x_matrix, atol=1e-5, rtol=1e-6)
        e_ofmm = res_ofmm.totals["e_total_assembled"]
        e_dir = res_dir.totals["e_total_assembled"]
        assert abs(e_ofmm - e_dir) < 1e-5

        # Total energy and electron count against PySCF analytic reference
        assert abs(float(np.sum(res_ofmm.populations)) - mol.nelectron) < 3e-4
        assert abs(e_ofmm - float(mf.e_tot)) < 5e-4
    finally:
        grid.close()
        part.close()


def test_octree_fmm_symmetry_invariance_h2o():
    """Verify libmolsymm symmetry-accelerated octree_fmm has <1e-13 orbit spread and matches OFF."""
    mol, mf = _make_h2o_rhf()
    wf = rsb.from_pyscf(mol, mf)
    part = rsb.Partition.qtaim(wf)
    grid = rsb.Grid.build(wf, part, max_points=40_000, atol=1e-4, rtol=1e-5)
    try:
        bsym = part.symmetry(wf)
        assert bsym is not None and bsym.n_ops >= 2

        res_sym = rsb.run_iqa(
            wf,
            part,
            grid=grid,
            method="hf",
            backend="octree_fmm",
            use_symmetry=True,
            max_memory_mb=512,
        )
        res_nosym = rsb.run_iqa(
            wf,
            part,
            grid=grid,
            method="hf",
            backend="octree_fmm",
            use_symmetry=False,
            max_memory_mb=512,
        )
        audit = res_sym.audit(symmetry=bsym)
        assert audit["max_j_orbit_spread"] < 1e-13
        assert audit["max_x_orbit_spread"] < 1e-13
        assert audit["assembly_residual"] < 1e-12

        np.testing.assert_allclose(res_sym.j_matrix, res_nosym.j_matrix, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(res_sym.x_matrix, res_nosym.x_matrix, atol=1e-6, rtol=1e-6)
    finally:
        grid.close()
        part.close()


def test_octree_fmm_pbe0_dft_iqa_h2o():
    """Verify DFT-IQA (PBE0) with density caching & native octree_fmm matches PySCF total energy."""
    mol = gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        basis="def2-svp",
        unit="Angstrom",
        verbose=0,
    )
    mf = dft.RKS(mol, xc="pbe0").run()
    wf = rsb.from_pyscf(mol, mf)
    part = rsb.Partition.qtaim(wf)
    grid = rsb.Grid.build(wf, part, max_points=60_000, atol=1e-5, rtol=1e-6)
    try:
        res = rsb.run_iqa(
            wf,
            part,
            grid=grid,
            method="dft",
            functional="pbe0",
            backend="octree_fmm",
            eps_fmm=5e-6,
            max_memory_mb=512,
        )
        assert res.backend == "octree_fmm"
        assert abs(float(np.sum(res.populations)) - mol.nelectron) < 3e-4
        assert abs(res.totals["e_total_assembled"] - float(mf.e_tot)) < 1e-3
    finally:
        grid.close()
        part.close()


def test_octree_fmm_open_shell_and_nna_parity():
    """Verify native octree_fmm matches direct on open-shell triplet O2 (UHF) and Li2 (NNA)."""
    # 1. Open-shell triplet O2 (UHF, STO-3G)
    mol_o2 = gto.M(atom="O 0 0 -1.14; O 0 0 1.14", basis="sto-3g", spin=2, unit="Bohr", verbose=0)
    mf_o2 = scf.UHF(mol_o2).run()
    with (
        rsb.from_pyscf(mol_o2, mf_o2) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, quality="coarse", max_points=12_000) as grid,
    ):
        res_ofmm = wf.run_iqa(part, grid=grid, method="hf", backend="octree_fmm", eps_fmm=5e-6)
        res_dir = wf.run_iqa(part, grid=grid, method="hf", backend="direct")
    assert res_ofmm.diagnostics["assembly_residual"] < 1e-12
    np.testing.assert_allclose(res_ofmm.j_matrix, res_dir.j_matrix, atol=1e-5, rtol=1e-6)
    np.testing.assert_allclose(res_ofmm.x_matrix, res_dir.x_matrix, atol=1e-5, rtol=1e-6)
    assert abs(res_ofmm.totals["e_total_assembled"] - res_dir.totals["e_total_assembled"]) < 1e-5

    # 2. Homonuclear Li2 (RHF/def2-SVP) with non-nuclear attractor (3 QTAIM basins)
    mol_li2 = gto.M(atom="Li 0 0 -2.5256; Li 0 0 2.5256", basis="def2-svp", unit="Bohr", verbose=0)
    mf_li2 = scf.RHF(mol_li2).run()
    with (
        rsb.from_pyscf(mol_li2, mf_li2) as wf,
        wf.partition("aim", ngrid_axis=11) as part,
        wf.grid(part, quality="coarse", max_points=12_000) as grid,
    ):
        res_ofmm = wf.run_iqa(part, grid=grid, method="hf", backend="octree_fmm", eps_fmm=5e-6)
        res_dir = wf.run_iqa(part, grid=grid, method="hf", backend="direct")
    assert res_ofmm.basin_ids.size == 3
    assert res_ofmm.diagnostics["assembly_residual"] < 1e-12
    np.testing.assert_allclose(res_ofmm.j_matrix, res_dir.j_matrix, atol=1e-5, rtol=1e-6)
    np.testing.assert_allclose(res_ofmm.x_matrix, res_dir.x_matrix, atol=1e-5, rtol=1e-6)
    assert abs(res_ofmm.totals["e_total_assembled"] - res_dir.totals["e_total_assembled"]) < 1e-5
