"""Exact IQA total-energy recovery and coarsening invariance across QTAIM, ELF, and QTAIM∩ELF."""

from __future__ import annotations

import numpy as np
import pytest

import librsbint as lr


def test_lih_hf_iqa_exact_recovery_qtaim_elf_and_intersection(lih_sto3g_rhf, pyscf_components):
    """Verify exact HF-IQA component & total energy recovery on LiH for QTAIM, ELF, & QTAIM∩ELF."""
    mol, mf = lih_sto3g_rhf
    ref = pyscf_components(mol, mf)

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as qtaim,
        wf.partition("elf", ngrid_axis=11) as elf,
        lr.Partition.intersection(qtaim, elf, common_refinement=True) as qelf,
    ):
        assert qtaim.nbasins == 2
        assert elf.nbasins == 2

        energies: dict[str, float] = {}
        for name, part, min_nb in [("qtaim", qtaim, 2), ("elf", elf, 2), ("qtaim_elf", qelf, 3)]:
            with wf.grid(
                part, atol=2e-4, init_level=2, max_depth=7, max_points=30000, rule_order=4
            ) as grid:
                res = wf.run_iqa(
                    part,
                    grid=grid,
                    method="hf",
                    eps_fmm=1e-7,
                    nuclear_policy="by_basin",
                    duffy_order=6,
                )
            assert res.basin_ids.size >= min_nb
            assert res.all_nuclei_assigned is True
            assert res.diagnostics["assembly_residual"] < 1e-12
            assert abs(float(np.sum(res.populations)) - ref["n_elec"]) < 5e-4
            assert abs(res.totals["kinetic_tau"] - ref["T"]) < 1e-3
            assert abs(res.totals["v_en"] - ref["V_en"]) < 1.5e-3
            assert abs(res.totals["e_hartree"] - ref["E_H"]) < 1.5e-3
            assert abs(res.totals["e_exchange"] - ref["E_x"]) < 1.5e-3
            assert abs(res.totals["v_nn"] - ref["V_nn"]) < 1e-12
            assert abs(res.totals["e_total_components"] - ref["E_tot"]) < 2e-3
            assert abs(res.totals["e_total_assembled"] - ref["E_tot"]) < 2e-3
            energies[name] = res.totals["e_total_assembled"]

            if name == "qtaim_elf":
                for axis in ("aim", "elf"):
                    c = res.coarsen(axis)
                    assert c["populations"].size == 2
                    assert (
                        abs(float(np.sum(c["populations"])) - float(np.sum(res.populations)))
                        < 1e-12
                    )
                    assert abs(float(np.sum(c["kinetic_tau"])) - res.totals["kinetic_tau"]) < 1e-12
                    assert abs(0.5 * float(np.sum(c["j_matrix"])) - res.totals["e_hartree"]) < 1e-12
                    assert (
                        abs(0.5 * float(np.sum(c["x_matrix"])) - res.totals["e_exchange"]) < 1e-12
                    )
                    assert np.allclose(c["j_matrix"], c["j_matrix"].T, atol=1e-10)
                    assert np.allclose(c["x_matrix"], c["x_matrix"].T, atol=1e-10)

        assert abs(energies["qtaim"] - energies["elf"]) < 2e-3
        assert abs(energies["qtaim"] - energies["qtaim_elf"]) < 2e-3


@pytest.mark.usefixtures("require_libxc")
def test_lih_dft_pbe0_exact_recovery_qtaim_elf_and_intersection(lih_pbe0_rks):
    """Verify exact PBE0 DFT-IQA total energy & additivity across QTAIM, ELF, and QTAIM∩ELF."""
    mol, mf = lih_pbe0_rks

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as qtaim,
        wf.partition("elf", ngrid_axis=11) as elf,
        lr.Partition.intersection(qtaim, elf, common_refinement=True) as qelf,
    ):
        for non_qtaim in (elf, qelf):
            with pytest.raises(lr.LibRsbIntError):
                wf.run_iqa(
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
            with wf.grid(
                part, atol=3e-4, init_level=2, max_depth=7, max_points=26000, rule_order=4
            ) as grid:
                res = wf.run_iqa(
                    part,
                    grid=grid,
                    method="dft_pendas2016",
                    functional="pbe0",
                    allow_experimental_non_atomic=exp_flag,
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


def test_h2o_hf_iqa_exact_recovery_qtaim_elf_and_intersection(h2o_sto3g_rhf, pyscf_components):
    """Verify H2O (STO-3G) HF-IQA total energy recovery on QTAIM, ELF, and QTAIM∩ELF."""
    mol, mf = h2o_sto3g_rhf
    ref = pyscf_components(mol, mf)

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as qtaim,
        wf.partition("elf", ngrid_axis=11) as elf,
        lr.Partition.intersection(qtaim, elf, common_refinement=True) as qelf,
    ):
        assert qtaim.nbasins == 3
        assert elf.nbasins >= 4

        for _name, part, nuc_pol in [
            ("qtaim", qtaim, "by_basin"),
            ("elf", elf, "separate"),
            ("qtaim_elf", qelf, "by_basin"),
        ]:
            with wf.grid(
                part, atol=4e-4, init_level=2, max_depth=7, max_points=22000, rule_order=4
            ) as grid:
                res = wf.run_iqa(
                    part,
                    grid=grid,
                    method="hf",
                    eps_fmm=1e-6,
                    nuclear_policy=nuc_pol,
                    duffy_order=6,
                )
            assert abs(float(np.sum(res.populations)) - ref["n_elec"]) < 2e-3
            assert abs(res.totals["e_total_components"] - ref["E_tot"]) < 2.5e-2
            if nuc_pol == "by_basin":
                assert res.all_nuclei_assigned is True
                assert res.diagnostics["assembly_residual"] < 1e-12
                assert (
                    abs(res.totals["e_total_assembled"] - res.totals["e_total_components"]) < 1e-12
                )
            else:
                assert res.all_nuclei_assigned is False
                assert np.all(res.nucleus_to_basin == 0)
