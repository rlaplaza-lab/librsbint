"""M7 reference validation: Libxc & Francisco et al. (2016) DFT-IQA vs PySCF RKS/UKS."""

from __future__ import annotations

import numpy as np
import pytest
from pyscf import dft, gto

import librsbint as lr


def _run_pyscf_ks(atom: str, basis: str, xc_pyscf: str, spin: int = 0):
    mol = gto.M(atom=atom, basis=basis, spin=spin, unit="Bohr", verbose=0)
    mf = dft.UKS(mol) if spin > 0 else dft.RKS(mol)
    mf.xc = xc_pyscf
    mf.grids.level = 5
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    return mol, mf


def _assert_dft_components(
    res: lr.Results, mol, mf, tol: float, tol_tot: float | None = None
) -> None:
    """Assert every KS-DFT component (N, T, V_en, E_H, E_xc) and total energy vs PySCF."""
    tt = tol if tol_tot is None else tol_tot
    dm = mf.make_rdm1()
    d_tot = dm[0] + dm[1] if dm.ndim == 3 else dm
    t_ref = float(np.einsum("ij,ij->", d_tot, mol.intor("int1e_kin")))
    ven_ref = float(np.einsum("ij,ij->", d_tot, mol.intor("int1e_nuc")))
    j_ao = mf.get_j(mol, dm)
    eh_ref = float(0.5 * np.einsum("ij,ij->", d_tot, j_ao[0] + j_ao[1] if dm.ndim == 3 else j_ao))
    exc_ref = float(mf.scf_summary["exc"])

    assert abs(float(np.sum(res.populations)) - float(sum(mol.nelec))) < tol
    assert abs(float(np.sum(res.kinetic_tau)) - t_ref) < tol
    assert abs(float(np.sum(res.v_en)) - ven_ref) < tol
    assert abs(res.totals["e_hartree"] - eh_ref) < tol
    assert abs(res.totals["e_xc_dft"] - exc_ref) < tol
    assert abs(res.totals["e_total_components"] - float(mf.e_tot)) < tt
    assert abs(res.totals["e_total_assembled"] - float(mf.e_tot)) < tt


@pytest.mark.usefixtures("require_libxc")
@pytest.mark.parametrize(
    "preset,pyscf_xc,expected_ax",
    [
        ("svwn", "1,7", 0.0),
        ("pbe", "101,130", 0.0),
        ("b3lyp", "402", 0.20),
        ("pbe0", "406", 0.25),
    ],
)
def test_h2_dft_iqa_pendas2016_vs_pyscf(preset, pyscf_xc, expected_ax):
    """Validate LDA, PBE, B3LYP, and PBE0 DFT-IQA on H2 (STO-3G) vs PySCF RKS to <= 1e-4 Eh."""
    mol, mf = _run_pyscf_ks("H 0 0 -0.7; H 0 0 0.7", "sto-3g", pyscf_xc)

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, atol=1e-5, init_level=2, max_depth=6, max_points=30000, rule_order=4) as grid,
    ):
        res = wf.run_iqa(
            part,
            grid=grid,
            method="dft_pendas2016",
            functional=preset,
            eps_fmm=1e-7,
            duffy_order=6,
            max_memory_mb=256,
            fmm_batch_cap=8,
        )

        assert res.method == "dft_pendas2016"
        assert res.metadata["partition_method"] == "Francisco2016"
        assert res.metadata["domain_status"] == "validated_qtaim"
        assert abs(res.metadata["hyb_exx_frac"] - expected_ax) < 1e-12
        assert res.basin_ids.size == 2
        assert res.all_nuclei_assigned

        assert res.diagnostics["dft_additivity_residual"] < 1e-12
        assert res.diagnostics["assembly_residual"] < 1e-12
        vxc_sum = float(np.sum(res.vxc_intra) + 0.5 * np.sum(res.v_xc))
        assert abs(vxc_sum - res.totals["e_xc_dft"]) < 1e-12

        assert abs(res.populations[0] - res.populations[1]) < 1e-13
        assert abs(res.lambda_scale[0] - res.lambda_scale[1]) < 1e-13
        assert abs(res.e_self[0] - res.e_self[1]) < 1e-13
        _assert_dft_components(res, mol, mf, 1e-4)


@pytest.mark.usefixtures("require_libxc")
def test_h_atom_open_shell_uks_pbe_and_pbe0():
    """Validate spin-polarized UKS PBE and PBE0 on open-shell H atom to <= 1e-4 Eh."""
    for preset, pyscf_xc in [("pbe", "101,130"), ("pbe0", "406")]:
        mol, mf = _run_pyscf_ks("H 0 0 0", "sto-3g", pyscf_xc, spin=1)
        with (
            lr.from_pyscf(mol, mf) as wf,
            wf.partition("aim", ngrid_axis=7) as part,
            wf.grid(
                part, atol=1e-5, init_level=2, max_depth=6, max_points=25000, rule_order=4
            ) as grid,
        ):
            res = wf.run_iqa(
                part,
                grid=grid,
                method="dft_pendas2016",
                functional=preset,
                eps_fmm=1e-7,
                max_memory_mb=256,
                fmm_batch_cap=8,
            )
            assert res.basin_ids.size == 1
            assert abs(res.pop_alpha[0] - 1.0) < 1e-4
            assert abs(res.pop_beta[0]) < 1e-12
            assert res.diagnostics["dft_additivity_residual"] < 1e-12
            _assert_dft_components(res, mol, mf, 1e-4)


@pytest.mark.usefixtures("require_libxc")
def test_lih_polar_pbe0_and_elf_experimental_gate(tmp_path):
    """Validate polar LiH PBE0 QTAIM DFT-IQA to <= 1e-4 Eh + HDF5 + ELF experimental gate."""
    mol, mf = _run_pyscf_ks("Li 0 0 0; H 0 0 3.015", "sto-3g", "406")

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as part_qtaim,
        wf.grid(
            part_qtaim, atol=1e-5, init_level=2, max_depth=8, max_points=60000, rule_order=4
        ) as grid,
    ):
        res = wf.run_iqa(
            part_qtaim,
            grid=grid,
            method="dft_pendas2016",
            functional="pbe0",
            eps_fmm=1e-7,
            max_memory_mb=256,
            fmm_batch_cap=8,
        )
        assert res.basin_ids.size == 2
        assert res.all_nuclei_assigned
        assert res.diagnostics["dft_additivity_residual"] < 1e-12
        assert res.diagnostics["assembly_residual"] < 1e-12
        _assert_dft_components(res, mol, mf, 1e-4)
        assert res.v_cl[0, 1] < -0.05

        out_h5 = res.to_hdf5(tmp_path / "lih_pbe0_iqa.h5")
        assert out_h5.exists()

        with lr.Partition.implicit(
            lr.IMPLICIT_SPHERE, [-4, -4, -4], [4, 4, 4], [0, 0, 0], [3.5, 3.5, 3.5]
        ) as part_sph:
            with pytest.raises(lr.LibRsbIntError):
                wf.run_iqa(
                    part_sph,
                    method="dft_pendas2016",
                    func_ids=[433],  # CAM-B3LYP
                    allow_experimental_non_atomic=True,
                    nuclear_policy="separate",
                    max_depth=3,
                    max_points=5000,
                )
            with pytest.raises(lr.LibRsbIntError):
                wf.run_iqa(
                    part_sph,
                    method="dft_pendas2016",
                    functional="pbe",
                    allow_experimental_non_atomic=False,
                    nuclear_policy="separate",
                    max_depth=3,
                    max_points=5000,
                )


@pytest.mark.usefixtures("require_libxc")
def test_h2o_631g_pbe0_dft_iqa_components():
    """Validate <= 1e-4 Eh PBE0 DFT-IQA component & total recovery on heavy-atom H2O/6-31G."""
    mol, mf = _run_pyscf_ks("O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11", "6-31g", "406")

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, atol=1e-5, init_level=2, max_depth=8, max_points=80000, rule_order=4) as grid,
    ):
        res = wf.run_iqa(
            part,
            grid=grid,
            method="dft_pendas2016",
            functional="pbe0",
            eps_fmm=1e-6,
            max_memory_mb=512,
            fmm_batch_cap=8,
        )
        assert res.all_nuclei_assigned
        assert res.diagnostics["dft_additivity_residual"] < 1e-12
        assert res.diagnostics["assembly_residual"] < 1e-12
        _assert_dft_components(res, mol, mf, 1e-4, tol_tot=1e-4)
