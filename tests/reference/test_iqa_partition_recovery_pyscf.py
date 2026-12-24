"""Exact IQA total-energy recovery and coarsening invariance across QTAIM, ELF, and QTAIM∩ELF."""

from __future__ import annotations

import numpy as np
import pytest

import librsbint as lr

pyscf = pytest.importorskip("pyscf")
from pyscf import dft, gto, scf  # noqa: E402


def _pyscf_rhf_components(mol, mf) -> dict[str, float]:
    dm = mf.make_rdm1()
    j_ao, k_ao = mf.get_jk(mol, dm)
    return {
        "n_elec": float(mol.nelectron),
        "kinetic": float(np.einsum("ij,ij->", dm, mol.intor("int1e_kin"))),
        "v_en": float(np.einsum("ij,ij->", dm, mol.intor("int1e_nuc"))),
        "e_hartree": float(0.5 * np.einsum("ij,ij->", dm, j_ao)),
        "e_exchange": float(-0.25 * np.einsum("ij,ij->", dm, k_ao)),
        "v_nn": float(mol.energy_nuc()),
        "e_tot": float(mf.e_tot),
    }


def _coarsen_qtaim_elf(
    res: lr.Results, *, axis: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coarsen QTAIM∩ELF combined basin IDs `(q << 31) | e` onto QTAIM ('qtaim') or ELF ('elf')."""
    if axis == "qtaim":
        keys = [int(int(cid) >> 31) for cid in res.basin_ids]
    elif axis == "elf":
        keys = [int(int(cid) & 0x7FFFFFFF) for cid in res.basin_ids]
    else:
        raise ValueError(axis)

    uniq = sorted(set(keys))
    slot = {k: idx for idx, k in enumerate(uniq)}
    m = len(uniq)
    pops = np.zeros(m, dtype=np.float64)
    kin = np.zeros(m, dtype=np.float64)
    j_mat = np.zeros((m, m), dtype=np.float64)
    x_mat = np.zeros((m, m), dtype=np.float64)

    for i, ki in enumerate(keys):
        si = slot[ki]
        pops[si] += res.populations[i]
        kin[si] += res.kinetic_tau[i]
        for j, kj in enumerate(keys):
            sj = slot[kj]
            j_mat[si, sj] += res.j_matrix[i, j]
            x_mat[si, sj] += res.x_matrix[i, j]
    return pops, kin, j_mat, x_mat


def test_lih_hf_iqa_exact_recovery_qtaim_elf_and_intersection(tmp_path):
    """Verify exact HF-IQA component & total energy recovery on LiH for QTAIM, ELF, & QTAIM∩ELF."""
    mol = gto.M(atom="Li 0 0 0; H 0 0 3.0", basis="sto-3g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run()
    ref = _pyscf_rhf_components(mol, mf)

    h5 = tmp_path / "lih_hf.h5"
    lr.export_pyscf_state(mol, mf, h5)
    backend = "fmm" if lr.features()["fmm3d"] else "direct"

    with (
        lr.System.from_hdf5(h5) as sys_obj,
        lr.GaussianBasis.from_hdf5(h5) as bas_obj,
        lr.ElectronicState.from_hdf5(h5) as st_obj,
        lr.Partition.qtaim(sys_obj, bas_obj, st_obj, ngrid_axis=9) as qtaim,
        lr.Partition.elf(sys_obj, bas_obj, st_obj, ngrid_axis=11) as elf,
        lr.Partition.intersection(qtaim, elf, common_refinement=True) as qelf,
    ):
        assert qtaim.nbasins == 2
        assert elf.nbasins == 2

        energies: dict[str, float] = {}
        for name, part, min_nb in [("qtaim", qtaim, 2), ("elf", elf, 2), ("qtaim_elf", qelf, 3)]:
            with lr.Grid.build(
                sys_obj,
                bas_obj,
                st_obj,
                part,
                atol=2e-4,
                init_level=2,
                max_depth=7,
                max_points=30000,
                rule_order=4,
            ) as grid:
                res = lr.run_iqa(
                    sys_obj,
                    bas_obj,
                    st_obj,
                    part,
                    grid=grid,
                    method="hf",
                    backend=backend,
                    eps_fmm=1e-7,
                    nuclear_policy="by_basin",
                    duffy_order=6,
                )
            assert res.basin_ids.size >= min_nb
            assert res.all_nuclei_assigned is True
            assert res.diagnostics["assembly_residual"] < 1e-12
            assert abs(float(np.sum(res.populations)) - ref["n_elec"]) < 5e-4
            assert abs(res.totals["kinetic_tau"] - ref["kinetic"]) < 1e-3
            assert abs(res.totals["v_en"] - ref["v_en"]) < 1.5e-3
            assert abs(res.totals["e_hartree"] - ref["e_hartree"]) < 1.5e-3
            assert abs(res.totals["e_exchange"] - ref["e_exchange"]) < 1.5e-3
            assert abs(res.totals["v_nn"] - ref["v_nn"]) < 1e-12
            assert abs(res.totals["e_total_components"] - ref["e_tot"]) < 2e-3
            assert abs(res.totals["e_total_assembled"] - ref["e_tot"]) < 2e-3
            energies[name] = res.totals["e_total_assembled"]

            # On QTAIM∩ELF, verify machine-precision coarsening onto BOTH QTAIM and ELF
            if name == "qtaim_elf":
                for axis in ("qtaim", "elf"):
                    c_pop, c_kin, c_j, c_x = _coarsen_qtaim_elf(res, axis=axis)
                    assert c_pop.size == 2
                    assert abs(float(np.sum(c_pop)) - float(np.sum(res.populations))) < 1e-12
                    assert abs(float(np.sum(c_kin)) - res.totals["kinetic_tau"]) < 1e-12
                    assert abs(0.5 * float(np.sum(c_j)) - res.totals["e_hartree"]) < 1e-12
                    assert abs(0.5 * float(np.sum(c_x)) - res.totals["e_exchange"]) < 1e-12
                    assert np.allclose(c_j, c_j.T, atol=1e-10)
                    assert np.allclose(c_x, c_x.T, atol=1e-10)

        # Partition invariance: total IQA energy agrees across QTAIM, ELF, and QTAIM∩ELF
        assert abs(energies["qtaim"] - energies["elf"]) < 2e-3
        assert abs(energies["qtaim"] - energies["qtaim_elf"]) < 2e-3


def test_lih_dft_pbe0_exact_recovery_qtaim_elf_and_intersection(tmp_path):
    """Verify exact PBE0 DFT-IQA total energy & additivity across QTAIM, ELF, and QTAIM∩ELF."""
    if not lr.features()["libxc"]:
        pytest.skip("librsbint built without Libxc")

    mol = gto.M(atom="Li 0 0 0; H 0 0 3.0", basis="sto-3g", unit="Bohr", verbose=0)
    mf = dft.RKS(mol)
    mf.xc = "406"  # Libxc PBE0
    mf.grids.level = 4
    mf.kernel()
    assert mf.converged

    h5 = tmp_path / "lih_pbe0.h5"
    lr.export_pyscf_state(mol, mf, h5)
    backend = "fmm" if lr.features()["fmm3d"] else "direct"

    with (
        lr.System.from_hdf5(h5) as sys_obj,
        lr.GaussianBasis.from_hdf5(h5) as bas_obj,
        lr.ElectronicState.from_hdf5(h5) as st_obj,
        lr.Partition.qtaim(sys_obj, bas_obj, st_obj, ngrid_axis=9) as qtaim,
        lr.Partition.elf(sys_obj, bas_obj, st_obj, ngrid_axis=11) as elf,
        lr.Partition.intersection(qtaim, elf, common_refinement=True) as qelf,
    ):
        # Non-QTAIM partitions must reject DFT-IQA unless explicitly marked experimental
        for non_qtaim in (elf, qelf):
            with pytest.raises(lr.LibRsbIntError):
                lr.run_iqa(
                    sys_obj,
                    bas_obj,
                    st_obj,
                    non_qtaim,
                    method="dft_pendas2016",
                    functional="pbe0",
                    allow_experimental_non_atomic=False,
                    max_depth=3,
                    max_points=4000,
                )

        for name, part, exp_flag in [
            ("qtaim", qtaim, False),
            ("elf", elf, True),
            ("qtaim_elf", qelf, True),
        ]:
            with lr.Grid.build(
                sys_obj,
                bas_obj,
                st_obj,
                part,
                atol=3e-4,
                init_level=2,
                max_depth=7,
                max_points=26000,
                rule_order=4,
            ) as grid:
                res = lr.run_iqa(
                    sys_obj,
                    bas_obj,
                    st_obj,
                    part,
                    grid=grid,
                    method="dft_pendas2016",
                    functional="pbe0",
                    allow_experimental_non_atomic=exp_flag,
                    backend=backend,
                    eps_fmm=1e-7,
                    nuclear_policy="by_basin",
                    duffy_order=6,
                )
            assert res.all_nuclei_assigned is True
            assert res.diagnostics["dft_additivity_residual"] < 1e-12
            assert res.diagnostics["assembly_residual"] < 1e-12
            assert abs(res.totals["e_xc_dft"] - float(mf.scf_summary["exc"])) < 3e-3
            assert abs(res.totals["e_total_assembled"] - float(mf.e_tot)) < 4e-3
            expected_status = "experimental_non_atomic" if exp_flag else "validated_qtaim"
            assert res.metadata["domain_status"] == expected_status, name


def test_h2o_hf_iqa_exact_recovery_qtaim_elf_and_intersection(tmp_path):
    """Verify H2O (STO-3G) HF-IQA total energy recovery on QTAIM, ELF, and QTAIM∩ELF."""
    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        basis="sto-3g",
        unit="Bohr",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    ref = _pyscf_rhf_components(mol, mf)

    h5 = tmp_path / "h2o_hf.h5"
    lr.export_pyscf_state(mol, mf, h5)
    backend = "fmm" if lr.features()["fmm3d"] else "direct"

    with (
        lr.System.from_hdf5(h5) as sys_obj,
        lr.GaussianBasis.from_hdf5(h5) as bas_obj,
        lr.ElectronicState.from_hdf5(h5) as st_obj,
        lr.Partition.qtaim(sys_obj, bas_obj, st_obj, ngrid_axis=9) as qtaim,
        lr.Partition.elf(sys_obj, bas_obj, st_obj, ngrid_axis=11) as elf,
        lr.Partition.intersection(qtaim, elf, common_refinement=True) as qelf,
    ):
        assert qtaim.nbasins == 3
        assert elf.nbasins >= 4

        for _name, part, nuc_pol in [
            ("qtaim", qtaim, "by_basin"),
            ("elf", elf, "separate"),
            ("qtaim_elf", qelf, "by_basin"),
        ]:
            with lr.Grid.build(
                sys_obj,
                bas_obj,
                st_obj,
                part,
                atol=4e-4,
                init_level=2,
                max_depth=7,
                max_points=22000,
                rule_order=4,
            ) as grid:
                res = lr.run_iqa(
                    sys_obj,
                    bas_obj,
                    st_obj,
                    part,
                    grid=grid,
                    method="hf",
                    backend=backend,
                    eps_fmm=1e-6,
                    nuclear_policy=nuc_pol,
                    duffy_order=6,
                )
            assert abs(float(np.sum(res.populations)) - ref["n_elec"]) < 2e-3
            assert abs(res.totals["e_total_components"] - ref["e_tot"]) < 2.5e-2
            if nuc_pol == "by_basin":
                assert res.all_nuclei_assigned is True
                assert res.diagnostics["assembly_residual"] < 1e-12
                assert (
                    abs(res.totals["e_total_assembled"] - res.totals["e_total_components"]) < 1e-12
                )
            else:
                assert res.all_nuclei_assigned is False
                assert np.all(res.nucleus_to_basin == 0)
