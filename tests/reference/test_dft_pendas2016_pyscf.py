"""M7 reference validation: Libxc & Francisco et al. (2016) DFT-IQA vs PySCF RKS/UKS."""

from __future__ import annotations

import numpy as np
import pytest

import librsbint as lr

pyscf = pytest.importorskip("pyscf")
from pyscf import dft, gto  # noqa: E402


def _require_libxc():
    if not lr.features()["libxc"]:
        pytest.skip("librsbint built without Libxc")


def _run_pyscf_ks(atom: str, basis: str, xc_pyscf: str, spin: int = 0):
    mol = gto.M(atom=atom, basis=basis, spin=spin, unit="Bohr", verbose=0)
    mf = dft.UKS(mol) if spin > 0 else dft.RKS(mol)
    mf.xc = xc_pyscf
    mf.grids.level = 4
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    return mol, mf


@pytest.mark.parametrize(
    "preset,pyscf_xc,expected_ax",
    [
        ("svwn", "1,7", 0.0),
        ("pbe", "101,130", 0.0),
        ("b3lyp", "402", 0.20),
        ("pbe0", "406", 0.25),
    ],
)
def test_h2_dft_iqa_pendas2016_vs_pyscf(tmp_path, preset, pyscf_xc, expected_ax):
    """Validate LDA, PBE, B3LYP, and PBE0 DFT-IQA on H2 (STO-3G) vs PySCF RKS."""
    _require_libxc()
    mol, mf = _run_pyscf_ks("H 0 0 -0.7; H 0 0 0.7", "sto-3g", pyscf_xc)
    h5 = tmp_path / f"h2_{preset}.h5"
    lr.export_pyscf_state(mol, mf, h5)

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
            atol=3e-4,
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
            method="dft_pendas2016",
            functional=preset,
            backend=backend,
            eps_fmm=1e-7,
            duffy_order=6,
        )

        assert res.method == "dft_pendas2016"
        assert res.metadata["partition_method"] == "Francisco2016"
        assert res.metadata["domain_status"] == "validated_qtaim"
        assert abs(res.metadata["hyb_exx_frac"] - expected_ax) < 1e-12
        assert res.basin_ids.size == 2
        assert res.all_nuclei_assigned

        # Exact Francisco 2016 additivity theorem
        assert res.diagnostics["dft_additivity_residual"] < 1e-12
        assert res.diagnostics["assembly_residual"] < 1e-12
        vxc_sum = float(np.sum(res.vxc_intra) + 0.5 * np.sum(res.v_xc))
        assert abs(vxc_sum - res.totals["e_xc_dft"]) < 1e-12

        # Homonuclear H2 symmetry: equal populations, equal lambda_A, equal E_self
        assert abs(res.populations[0] - res.populations[1]) < 2e-3
        assert abs(res.lambda_scale[0] - res.lambda_scale[1]) < 2e-3
        assert abs(res.e_self[0] - res.e_self[1]) < 2e-3

        # Compare total KS energy and E_xc against PySCF RKS
        e_xc_pyscf = float(mf.scf_summary["exc"])
        assert abs(res.totals["e_xc_dft"] - e_xc_pyscf) < 2e-3
        assert abs(res.totals["e_total_components"] - float(mf.e_tot)) < 4e-3
        assert abs(res.totals["e_total_assembled"] - float(mf.e_tot)) < 4e-3


def test_h_atom_open_shell_uks_pbe_and_pbe0(tmp_path):
    """Validate spin-polarized UKS PBE and PBE0 on open-shell H atom."""
    _require_libxc()
    for preset, pyscf_xc in [("pbe", "101,130"), ("pbe0", "406")]:
        mol, mf = _run_pyscf_ks("H 0 0 0", "sto-3g", pyscf_xc, spin=1)
        h5 = tmp_path / f"h_{preset}.h5"
        lr.export_pyscf_state(mol, mf, h5)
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
                atol=3e-4,
                init_level=2,
                max_depth=5,
                max_points=25000,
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
                method="dft_pendas2016",
                functional=preset,
                backend=backend,
                eps_fmm=1e-7,
            )
            assert res.basin_ids.size == 1
            assert abs(res.pop_alpha[0] - 1.0) < 2e-3
            assert abs(res.pop_beta[0]) < 1e-12
            assert res.diagnostics["dft_additivity_residual"] < 1e-12
            assert abs(res.totals["e_xc_dft"] - float(mf.scf_summary["exc"])) < 2e-3
            assert abs(res.totals["e_total_assembled"] - float(mf.e_tot)) < 3e-3


def test_lih_polar_pbe0_and_elf_experimental_gate(tmp_path):
    """Validate polar LiH PBE0 QTAIM DFT-IQA + HDF5 round-trip + ELF experimental gate."""
    _require_libxc()
    mol, mf = _run_pyscf_ks("Li 0 0 0; H 0 0 3.015", "sto-3g", "406")
    h5 = tmp_path / "lih_pbe0.h5"
    lr.export_pyscf_state(mol, mf, h5)

    with (
        lr.System.from_hdf5(h5) as sys_obj,
        lr.GaussianBasis.from_hdf5(h5) as bas_obj,
        lr.ElectronicState.from_hdf5(h5) as st_obj,
        lr.Partition.qtaim(sys_obj, bas_obj, st_obj, ngrid_axis=9) as part_qtaim,
        lr.Grid.build(
            sys_obj,
            bas_obj,
            st_obj,
            part_qtaim,
            atol=3e-4,
            init_level=2,
            max_depth=7,
            max_points=45000,
            rule_order=4,
        ) as grid,
    ):
        backend = "fmm" if lr.features()["fmm3d"] else "direct"
        res = lr.run_iqa(
            sys_obj,
            bas_obj,
            st_obj,
            part_qtaim,
            grid=grid,
            method="dft_pendas2016",
            functional="pbe0",
            backend=backend,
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

        # Verify unsupported CAM-B3LYP fails explicitly via Python API
        with lr.Partition.implicit(
            lr.IMPLICIT_SPHERE, [-4, -4, -4], [4, 4, 4], [0, 0, 0], [3.5, 3.5, 3.5]
        ) as part_sph:
            with pytest.raises(lr.LibRsbIntError):
                lr.run_iqa(
                    sys_obj,
                    bas_obj,
                    st_obj,
                    part_sph,
                    method="dft_pendas2016",
                    func_ids=[433],  # CAM-B3LYP
                    allow_experimental_non_atomic=True,
                    nuclear_policy="separate",
                    max_depth=3,
                    max_points=5000,
                )

            # Verify non-atomic partition rejected without allow_experimental_non_atomic=True
            with pytest.raises(lr.LibRsbIntError):
                lr.run_iqa(
                    sys_obj,
                    bas_obj,
                    st_obj,
                    part_sph,
                    method="dft_pendas2016",
                    functional="pbe",
                    allow_experimental_non_atomic=False,
                    nuclear_policy="separate",
                    max_depth=3,
                    max_points=5000,
                )
