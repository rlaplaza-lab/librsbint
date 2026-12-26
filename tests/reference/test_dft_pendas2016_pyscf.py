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
    mf.grids.level = 4
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    return mol, mf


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
    """Validate LDA, PBE, B3LYP, and PBE0 DFT-IQA on H2 (STO-3G) vs PySCF RKS."""
    mol, mf = _run_pyscf_ks("H 0 0 -0.7; H 0 0 0.7", "sto-3g", pyscf_xc)

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, atol=3e-4, init_level=2, max_depth=5, max_points=35000, rule_order=4) as grid,
    ):
        res = wf.run_iqa(
            part,
            grid=grid,
            method="dft_pendas2016",
            functional=preset,
            eps_fmm=1e-7,
            duffy_order=6,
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

        assert abs(res.populations[0] - res.populations[1]) < 2e-3
        assert abs(res.lambda_scale[0] - res.lambda_scale[1]) < 2e-3
        assert abs(res.e_self[0] - res.e_self[1]) < 2e-3

        e_xc_pyscf = float(mf.scf_summary["exc"])
        assert abs(res.totals["e_xc_dft"] - e_xc_pyscf) < 2e-3
        assert abs(res.totals["e_total_components"] - float(mf.e_tot)) < 4e-3
        assert abs(res.totals["e_total_assembled"] - float(mf.e_tot)) < 4e-3


@pytest.mark.usefixtures("require_libxc")
def test_h_atom_open_shell_uks_pbe_and_pbe0():
    """Validate spin-polarized UKS PBE and PBE0 on open-shell H atom."""
    for preset, pyscf_xc in [("pbe", "101,130"), ("pbe0", "406")]:
        mol, mf = _run_pyscf_ks("H 0 0 0", "sto-3g", pyscf_xc, spin=1)
        with (
            lr.from_pyscf(mol, mf) as wf,
            wf.partition("aim", ngrid_axis=7) as part,
            wf.grid(
                part, atol=3e-4, init_level=2, max_depth=5, max_points=25000, rule_order=4
            ) as grid,
        ):
            res = wf.run_iqa(
                part,
                grid=grid,
                method="dft_pendas2016",
                functional=preset,
                eps_fmm=1e-7,
            )
            assert res.basin_ids.size == 1
            assert abs(res.pop_alpha[0] - 1.0) < 2e-3
            assert abs(res.pop_beta[0]) < 1e-12
            assert res.diagnostics["dft_additivity_residual"] < 1e-12
            assert abs(res.totals["e_xc_dft"] - float(mf.scf_summary["exc"])) < 2e-3
            assert abs(res.totals["e_total_assembled"] - float(mf.e_tot)) < 3e-3


@pytest.mark.usefixtures("require_libxc")
def test_lih_polar_pbe0_and_elf_experimental_gate(tmp_path):
    """Validate polar LiH PBE0 QTAIM DFT-IQA + HDF5 round-trip + ELF experimental gate."""
    mol, mf = _run_pyscf_ks("Li 0 0 0; H 0 0 3.015", "sto-3g", "406")

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as part_qtaim,
        wf.grid(
            part_qtaim, atol=3e-4, init_level=2, max_depth=7, max_points=45000, rule_order=4
        ) as grid,
    ):
        res = wf.run_iqa(
            part_qtaim,
            grid=grid,
            method="dft_pendas2016",
            functional="pbe0",
            eps_fmm=1e-7,
        )
        assert res.basin_ids.size == 2
        assert res.all_nuclei_assigned
        assert res.diagnostics["dft_additivity_residual"] < 1e-12
        assert res.diagnostics["assembly_residual"] < 1e-12
        assert abs(res.totals["e_xc_dft"] - float(mf.scf_summary["exc"])) < 5e-3
        assert abs(res.totals["e_total_assembled"] - float(mf.e_tot)) < 1.5e-2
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
