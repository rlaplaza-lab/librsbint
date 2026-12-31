"""Locked golden IQA references and point-group symmetry tests (H2, LiH, CH4 Td, C6H6 D6h)."""

from __future__ import annotations

import numpy as np
import pytest
from pyscf import dft, gto, mp, scf

import librsbint as lr

_SYM_AUDIT_KEYS = (
    "max_pop_orbit_spread",
    "max_kinetic_orbit_spread",
    "max_e_self_orbit_spread",
    "max_e_inter_orbit_spread",
    "max_deloc_orbit_spread",
    "max_j_orbit_spread",
    "max_x_orbit_spread",
    "max_ven_orbit_spread",
)


def _assert_exact_symmetry(res: lr.Results, bsym: lr.BasinSymmetry) -> None:
    aud = res.audit(symmetry=bsym)
    assert aud["assembly_residual"] < 1e-13
    for key in _SYM_AUDIT_KEYS:
        assert aud[key] < 1e-13, f"{key}={aud[key]}"


def _rotated_methane_atom_str(angle_deg: float = 17.0) -> str:
    """Return Td CH4 rotated away from Cartesian diagonals to avoid ELF separatrix aliasing."""
    a = 2.06 / np.sqrt(3.0)
    coords = np.array(
        [[0.0, 0.0, 0.0], [a, a, a], [a, -a, -a], [-a, a, -a], [-a, -a, a]],
        dtype=np.float64,
    )
    axis = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    axis /= np.linalg.norm(axis)
    th = np.deg2rad(angle_deg)
    kmat = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    rmat = np.eye(3) + np.sin(th) * kmat + (1.0 - np.cos(th)) * (kmat @ kmat)
    rc = coords @ rmat.T
    elems = ["C", "H", "H", "H", "H"]
    return "; ".join(
        f"{e} {p[0]:.15f} {p[1]:.15f} {p[2]:.15f}" for e, p in zip(elems, rc, strict=True)
    )


def test_locked_golden_iqa_values(h2_sto3g_rhf, lih_sto3g_rhf, pyscf_components):
    """Lock deterministic golden IQA terms on H2 (HF & PBE0) and LiH (HF AIM & ELF)."""
    # 1. H2 (STO-3G, HF AIM)
    mol_h2, mf_h2 = h2_sto3g_rhf
    ref_h2 = pyscf_components(mol_h2, mf_h2)
    with lr.from_pyscf(mol_h2, mf_h2) as wf, wf.partition("aim", ngrid_axis=9) as p:
        res = wf.run_iqa(
            p,
            method="hf",
            eps_fmm=1e-7,
            atol=1e-5,
            max_depth=6,
            max_points=30000,
            rule_order=4,
            max_memory_mb=256,
            fmm_batch_cap=8,
        )
    assert res.diagnostics["assembly_residual"] < 1e-12
    assert abs(float(np.sum(res.populations)) - ref_h2["n_elec"]) < 1e-4
    assert abs(float(np.sum(res.kinetic_tau)) - ref_h2["T"]) < 1e-4
    assert abs(float(np.sum(res.v_en)) - ref_h2["V_en"]) < 1e-4
    assert abs(res.totals["e_hartree"] - ref_h2["E_H"]) < 1e-4
    assert abs(res.totals["e_exchange"] - ref_h2["E_x"]) < 1e-4
    assert abs(res.totals["e_total_assembled"] - ref_h2["E_tot"]) < 1e-4
    assert np.allclose(res.populations, [1.0, 1.0], atol=1e-4)
    assert np.allclose(res.e_self, [-0.44693, -0.44693], atol=2e-4)
    assert abs(float(res.e_inter[0, 1]) - (-0.222892)) < 2e-4
    assert abs(float(res.v_cl[0, 1]) - 0.041002) < 2e-4
    assert abs(float(res.v_xc[0, 1]) - (-0.263894)) < 2e-4
    assert abs(float(res.deloc_matrix[0, 1]) - 1.0) < 2e-4
    assert abs(float(res.populations[0] - res.populations[1])) < 1e-13
    assert abs(float(res.e_self[0] - res.e_self[1])) < 1e-13

    # 2. H2 (STO-3G, PBE0 Francisco-2016 DFT-IQA AIM)
    if lr.features()["libxc"]:
        mf_pbe0 = dft.RKS(mol_h2)
        mf_pbe0.xc = "406"
        mf_pbe0.grids.level = 5
        mf_pbe0.kernel()
        with lr.from_pyscf(mol_h2, mf_pbe0) as wf, wf.partition("aim", ngrid_axis=9) as p:
            res_dft = wf.run_iqa(
                p,
                method="dft_pendas2016",
                functional="pbe0",
                eps_fmm=1e-7,
                atol=1e-5,
                max_depth=6,
                max_points=30000,
                rule_order=4,
                max_memory_mb=256,
                fmm_batch_cap=8,
            )
        assert res_dft.diagnostics["dft_additivity_residual"] < 1e-12
        assert res_dft.diagnostics["assembly_residual"] < 1e-12
        assert abs(res_dft.totals["e_xc_dft"] - float(mf_pbe0.scf_summary["exc"])) < 1e-4
        assert abs(res_dft.totals["e_total_assembled"] - float(mf_pbe0.e_tot)) < 1e-4
        assert np.allclose(res_dft.e_self, [-0.45839, -0.45839], atol=2e-4)
        assert abs(float(res_dft.e_inter[0, 1]) - (-0.237614)) < 2e-4
        assert abs(float(res_dft.v_xc[0, 1]) - (-0.278616)) < 2e-4
        assert res_dft.lambda_scale is not None
        assert np.allclose(res_dft.lambda_scale, [1.0558, 1.0558], atol=5e-4)
        assert abs(float(res_dft.populations[0] - res_dft.populations[1])) < 1e-13
        assert abs(float(res_dft.e_self[0] - res_dft.e_self[1])) < 1e-13
        assert abs(float(res_dft.lambda_scale[0] - res_dft.lambda_scale[1])) < 1e-13

    # 3. LiH (STO-3G, HF AIM & ELF golden references)
    mol_lih, mf_lih = lih_sto3g_rhf
    ref_lih = pyscf_components(mol_lih, mf_lih)
    with lr.from_pyscf(mol_lih, mf_lih) as wf:
        with wf.partition("aim", ngrid_axis=9) as p_aim:
            res_aim = wf.run_iqa(
                p_aim,
                method="hf",
                eps_fmm=1e-7,
                atol=1e-5,
                max_depth=8,
                max_points=60000,
                rule_order=4,
                max_memory_mb=256,
                fmm_batch_cap=8,
            )
        with wf.partition("elf", ngrid_axis=11) as p_elf:
            res_elf = wf.run_iqa(
                p_elf,
                method="hf",
                eps_fmm=1e-7,
                atol=1e-5,
                max_depth=8,
                max_points=45000,
                rule_order=4,
                nuclear_policy="by_basin",
                max_memory_mb=256,
                fmm_batch_cap=8,
            )

    assert abs(float(np.sum(res_aim.populations)) - ref_lih["n_elec"]) < 1e-4
    assert abs(float(np.sum(res_aim.kinetic_tau)) - ref_lih["T"]) < 1e-4
    assert abs(float(np.sum(res_aim.v_en)) - ref_lih["V_en"]) < 1e-4
    assert abs(res_aim.totals["e_hartree"] - ref_lih["E_H"]) < 1e-4
    assert abs(res_aim.totals["e_exchange"] - ref_lih["E_x"]) < 1e-4
    assert abs(res_aim.totals["e_total_assembled"] - ref_lih["E_tot"]) < 1e-4
    assert np.allclose(res_aim.populations, [2.1445, 1.8555], atol=2.5e-3)
    assert np.allclose(res_aim.e_self, [-7.1308, -0.4385], atol=3e-3)
    assert abs(float(res_aim.e_inter[0, 1]) - (-0.29294)) < 3e-3
    assert abs(float(res_aim.v_cl[0, 1]) - (-0.24038)) < 3.5e-3
    assert abs(float(res_aim.v_xc[0, 1]) - (-0.05257)) < 1.5e-3
    assert abs(float(res_aim.deloc_matrix[0, 1]) - 0.29150) < 3e-3

    assert abs(float(np.sum(res_elf.populations)) - ref_lih["n_elec"]) < 1e-4
    assert abs(float(np.sum(res_elf.kinetic_tau)) - ref_lih["T"]) < 1e-4
    assert abs(float(np.sum(res_elf.v_en)) - ref_lih["V_en"]) < 1e-4
    assert abs(res_elf.totals["e_hartree"] - ref_lih["E_H"]) < 1e-4
    assert abs(res_elf.totals["e_exchange"] - ref_lih["E_x"]) < 1e-4
    assert abs(res_elf.totals["e_total_assembled"] - ref_lih["E_tot"]) < 1e-4
    assert np.allclose(res_elf.populations, [2.0150, 1.9849], atol=2e-3)
    assert np.allclose(res_elf.e_self, [-7.1595, -0.3091], atol=3e-3)
    assert abs(float(res_elf.e_inter[0, 1]) - (-0.39338)) < 2.5e-3
    assert abs(float(res_elf.v_cl[0, 1]) - (-0.35657)) < 2.5e-3
    assert abs(float(res_elf.v_xc[0, 1]) - (-0.03681)) < 1.5e-3
    assert abs(float(res_elf.deloc_matrix[0, 1]) - 0.15269) < 2e-3


def test_methane_td_symmetry_aim_and_elf(pyscf_components):
    """Verify CH4 (Td, STO-3G) full HF-IQA recovery and Td equivalence (symmetry ON & OFF)."""
    a = 2.06 / np.sqrt(3.0)
    mol_axis = gto.M(
        atom=f"C 0 0 0; H {a} {a} {a}; H {a} {-a} {-a}; H {-a} {a} {-a}; H {-a} {-a} {a}",
        basis="sto-3g",
        unit="Bohr",
        verbose=0,
    )
    mf_axis = scf.RHF(mol_axis).run()
    ref_axis = pyscf_components(mol_axis, mf_axis)

    with (
        lr.from_pyscf(mol_axis, mf_axis) as wf,
        wf.partition("aim", ngrid_axis=9) as p_aim,
        wf.grid(p_aim, atol=1e-3, max_depth=7, max_points=25000, rule_order=4) as g_aim,
    ):
        bsym_aim = p_aim.symmetry(wf)
        assert bsym_aim is not None
        assert bsym_aim.symmetry.point_group == "Td"
        assert bsym_aim.n_orbits == 2

        # 1. Explicit unreduced (use_symmetry=False) regression check
        res_aim_off = wf.run_iqa(
            p_aim,
            grid=g_aim,
            method="hf",
            eps_fmm=1e-5,
            duffy_order=6,
            max_memory_mb=256,
            fmm_batch_cap=8,
            use_symmetry=False,
        )
        # 2. Default symmetry-reduced (use_symmetry=True) run on the same grid
        res_aim = wf.run_iqa(
            p_aim,
            grid=g_aim,
            method="hf",
            eps_fmm=1e-5,
            duffy_order=6,
            max_memory_mb=256,
            fmm_batch_cap=8,
        )

    assert res_aim.metadata["symmetry_used"] is True
    assert res_aim_off.metadata["symmetry_used"] is False
    assert len(res_aim.basin_ids) == 5
    assert res_aim.all_nuclei_assigned is True
    assert res_aim.diagnostics["assembly_residual"] < 1e-12
    assert res_aim_off.diagnostics["assembly_residual"] < 1e-12
    assert abs(float(np.sum(res_aim.populations)) - ref_axis["n_elec"]) < 5e-3
    assert abs(res_aim.totals["e_total_assembled"] - ref_axis["E_tot"]) < 5e-3
    assert abs(float(np.sum(res_aim_off.populations)) - ref_axis["n_elec"]) < 5e-3
    assert abs(res_aim_off.totals["e_total_assembled"] - ref_axis["E_tot"]) < 5e-3

    # Exact Td invariance when symmetry is ON (audited via libmolsymm orbits)
    _assert_exact_symmetry(res_aim, bsym_aim)

    # Unreduced (OFF) quality audit via libmolsymm orbits + ON/OFF parity
    aud_off = res_aim_off.audit(symmetry=bsym_aim)
    assert aud_off["max_pop_orbit_spread"] < 2e-3
    assert aud_off["max_kinetic_orbit_spread"] < 3e-3
    assert aud_off["max_e_self_orbit_spread"] < 3e-3
    assert aud_off["max_e_inter_orbit_spread"] < 2e-3
    assert aud_off["max_deloc_orbit_spread"] < 2e-3
    assert np.allclose(res_aim.populations, res_aim_off.populations, atol=2e-3)
    assert np.allclose(res_aim.e_self, res_aim_off.e_self, atol=3e-3)
    assert np.allclose(res_aim.e_inter, res_aim_off.e_inter, atol=2e-3)

    c_idx = next(i for i, lbl in enumerate(res_aim.basin_labels) if lbl.startswith("C"))
    h_idx = [i for i, lbl in enumerate(res_aim.basin_labels) if lbl.startswith("H")]
    assert len(h_idx) == 4
    assert 5.75 < float(res_aim.populations[c_idx]) < 5.95
    assert 1.00 < float(np.mean(res_aim.populations[h_idx])) < 1.08

    mol_rot = gto.M(atom=_rotated_methane_atom_str(17.0), basis="sto-3g", unit="Bohr", verbose=0)
    mf_rot = scf.RHF(mol_rot).run()
    assert abs(float(mf_rot.e_tot) - ref_axis["E_tot"]) < 1e-10

    with (
        lr.from_pyscf(mol_rot, mf_rot) as wf,
        wf.partition("elf", ngrid_axis=9) as p_elf,
        wf.grid(p_elf, atol=5e-4, max_depth=7, max_points=40000, rule_order=4) as g_elf,
    ):
        bsym_elf = p_elf.symmetry(wf)
        assert bsym_elf is not None
        assert bsym_elf.symmetry.point_group == "Td"
        assert bsym_elf.n_orbits == 2

        res_elf_off = wf.run_iqa(
            p_elf,
            grid=g_elf,
            method="hf",
            eps_fmm=1e-5,
            nuclear_policy="by_basin",
            duffy_order=6,
            max_memory_mb=256,
            fmm_batch_cap=8,
            use_symmetry=False,
        )
        res_elf = wf.run_iqa(
            p_elf,
            grid=g_elf,
            method="hf",
            eps_fmm=1e-5,
            nuclear_policy="by_basin",
            duffy_order=6,
            max_memory_mb=256,
            fmm_batch_cap=8,
        )

    assert res_elf.metadata["symmetry_used"] is True
    assert len(res_elf.basin_ids) == 5
    assert res_elf.all_nuclei_assigned is True
    assert res_elf.diagnostics["assembly_residual"] < 1e-12
    assert abs(float(np.sum(res_elf.populations)) - ref_axis["n_elec"]) < 5e-2
    assert abs(res_elf.totals["e_total_assembled"] - ref_axis["E_tot"]) < 0.15

    _assert_exact_symmetry(res_elf, bsym_elf)

    aud_elf_off = res_elf_off.audit(symmetry=bsym_elf)
    assert aud_elf_off["max_pop_orbit_spread"] < 3e-2
    assert aud_elf_off["max_e_self_orbit_spread"] < 0.10
    assert aud_elf_off["max_e_inter_orbit_spread"] < 5e-2

    core_idx = next(i for i, lbl in enumerate(res_elf.basin_labels) if lbl.startswith("C("))
    val_idx = [i for i, lbl in enumerate(res_elf.basin_labels) if lbl.startswith("V(")]
    assert len(val_idx) == 4
    assert 1.95 < float(res_elf.populations[core_idx]) < 2.15
    assert 1.90 < float(np.mean(res_elf.populations[val_idx])) < 2.08


def test_benzene_d6h_symmetry_aim_and_elf(pyscf_components):
    """Verify C6H6 (D6h, STO-3G) AIM (12 basins) and ELF (24 basins) symmetry (ON & OFF)."""
    rcc, rch = 2.63, 2.05
    atoms = []
    for k in range(6):
        th = k * np.pi / 3.0
        atoms.append(f"C {rcc * np.cos(th):.8f} {rcc * np.sin(th):.8f} 0.0")
        atoms.append(f"H {(rcc + rch) * np.cos(th):.8f} {(rcc + rch) * np.sin(th):.8f} 0.0")
    mol = gto.M(atom="; ".join(atoms), basis="sto-3g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run()
    ref = pyscf_components(mol, mf)

    with lr.from_pyscf(mol, mf) as wf:
        assert wf.system.point_group == "D6h"
        with wf.partition("aim", ngrid_axis=9) as p_aim:
            bsym_aim = p_aim.symmetry(wf)
            assert bsym_aim is not None
            assert bsym_aim.symmetry.point_group == "D6h"
            assert bsym_aim.n_orbits == 2
            assert bsym_aim.speedup_factor == pytest.approx(6.0)
            lbls_aim = p_aim.basin_labels(wf.system)
            with wf.grid(
                p_aim, atol=2e-3, init_level=2, max_depth=7, max_points=85000, rule_order=4
            ) as g_aim:
                # Explicit unreduced (OFF) check
                r1_off = lr.integrate_1e(
                    g_aim, p_aim, wf.system, wf.basis, wf.state, duffy_order=4, use_symmetry=False
                )
                j_off = lr.coulomb_matrix(g_aim, wf.basis, wf.state, eps_fmm=1e-5)
                ov_off = lr.basin_overlaps(g_aim, wf.basis, wf.state)

                # Symmetry-reduced (ON) check on the exact same grid
                r1_on = lr.integrate_1e(
                    g_aim, p_aim, wf.system, wf.basis, wf.state, duffy_order=4, symmetry=bsym_aim
                )
                j_on = lr.coulomb_matrix(g_aim, wf.basis, wf.state, eps_fmm=1e-5, symmetry=bsym_aim)
                ov_on = lr.basin_overlaps(g_aim, wf.basis, wf.state, symmetry=bsym_aim)

        assert len(lbls_aim) == 12
        c_idx = [i for i, lbl in enumerate(lbls_aim) if lbl.startswith("C")]
        h_idx = [i for i, lbl in enumerate(lbls_aim) if lbl.startswith("H")]
        assert len(c_idx) == 6 and len(h_idx) == 6

        # Unreduced (OFF) quality checks
        assert abs(float(np.sum(r1_off["populations"])) - ref["n_elec"]) < 5e-3
        assert abs(float(np.sum(r1_off["kinetic_tau"])) - ref["T"]) < 0.35
        assert abs(float(j_off["e_hartree"]) - ref["E_H"]) < 0.50

        c_pops = r1_off["populations"][c_idx]
        h_pops = r1_off["populations"][h_idx]
        assert np.ptp(h_pops) < 2e-2
        assert np.ptp(r1_off["kinetic_tau"][h_idx]) < 1e-2
        assert np.ptp(c_pops) < 0.12
        assert np.ptp(r1_off["kinetic_tau"][c_idx]) < 0.25

        # Symmetry-reduced (ON) exact D6h invariance + conservation parity with OFF
        assert np.ptp(r1_on["populations"][c_idx]) < 1e-13
        assert np.ptp(r1_on["populations"][h_idx]) < 1e-13
        assert np.ptp(np.diag(j_on["j_matrix"])[c_idx]) < 1e-13
        assert np.ptp(np.diag(j_on["j_matrix"])[h_idx]) < 1e-13
        assert abs(float(np.sum(r1_on["populations"])) - ref["n_elec"]) < 5e-3
        assert (
            abs(float(np.sum(r1_on["populations"])) - float(np.sum(r1_off["populations"]))) < 2e-3
        )
        assert (
            abs(float(np.sum(r1_on["kinetic_tau"])) - float(np.sum(r1_off["kinetic_tau"]))) < 2e-2
        )
        assert abs(float(j_on["e_hartree"]) - float(j_off["e_hartree"])) < 2e-2

        deloc = ov_on["deloc_matrix"]
        ortho = [float(deloc[c_idx[i], c_idx[(i + 1) % 6]]) for i in range(6)]
        meta = [float(deloc[c_idx[i], c_idx[(i + 2) % 6]]) for i in range(6)]
        para = [float(deloc[c_idx[i], c_idx[(i + 3) % 6]]) for i in range(3)]
        ch_deloc = [float(deloc[c_idx[i], h_idx[i]]) for i in range(6)]
        assert 1.35 < float(np.mean(ortho)) < 1.43
        assert np.ptp(ortho) < 1e-13
        assert 0.94 < float(np.mean(ch_deloc)) < 0.99
        assert np.ptp(ch_deloc) < 1e-13
        assert float(np.mean(ortho)) > float(np.mean(para)) > float(np.mean(meta)) > 0.0
        assert np.ptp([float(ov_off["deloc_matrix"][c_idx[i], h_idx[i]]) for i in range(6)]) < 8e-3

        with wf.partition("elf", ngrid_axis=11) as p_elf:
            bsym_elf = p_elf.symmetry(wf)
            assert bsym_elf is not None
            assert bsym_elf.symmetry.point_group == "D6h"
            assert bsym_elf.n_orbits == 3
            assert bsym_elf.speedup_factor == pytest.approx(8.0)
            lbls_elf = p_elf.basin_labels(wf.system)
            with wf.grid(
                p_elf, atol=5e-3, init_level=2, max_depth=6, max_points=55000, rule_order=4
            ) as g_elf:
                r1_elf_off = lr.integrate_1e(
                    g_elf, p_elf, wf.system, wf.basis, wf.state, duffy_order=4, use_symmetry=False
                )
                r1_elf_on = lr.integrate_1e(
                    g_elf, p_elf, wf.system, wf.basis, wf.state, duffy_order=4, symmetry=bsym_elf
                )

        cc_core = [i for i, lbl in enumerate(lbls_elf) if lbl.startswith("C(")]
        ch_val = [i for i, lbl in enumerate(lbls_elf) if lbl.startswith("V(") and "H" in lbl]
        cc_val = [i for i, lbl in enumerate(lbls_elf) if lbl.startswith("V(") and "H" not in lbl]
        assert len(cc_core) == 6
        assert len(ch_val) == 6
        assert len(cc_val) == 12
        assert abs(float(np.sum(r1_elf_off["populations"])) - ref["n_elec"]) < 0.50
        assert 1.80 < float(np.mean(r1_elf_off["populations"][cc_core])) < 2.15
        assert 2.00 < float(np.mean(r1_elf_off["populations"][ch_val])) < 2.20
        assert 1.35 < float(np.mean(r1_elf_off["populations"][cc_val])) < 1.55
        assert np.ptp(r1_elf_off["populations"][ch_val]) < 2.5e-2
        assert np.ptp(r1_elf_off["populations"][cc_val]) < 6e-2
        assert np.ptp(r1_elf_on["populations"][ch_val]) < 1e-13
        assert np.ptp(r1_elf_on["populations"][cc_val]) < 1e-13


def test_h2o_c2v_correlated_rdm2_and_fmm_speedup():
    """Verify H2O (C2v) symmetry ON vs OFF parity for HF and MP2 2-RDM."""

    mol = gto.M(
        atom="O 0 0 0.22; H 0 1.43 -0.89; H 0 -1.43 -0.89",
        basis="sto-3g",
        unit="Bohr",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    mp2 = mp.MP2(mf).run()
    dm1 = mp2.make_rdm1(ao_repr=False)
    dm2 = mp2.make_rdm2(ao_repr=False)

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, quality="coarse", max_points=12000) as grid,
    ):
        bsym = part.symmetry(wf)
        assert bsym is not None
        assert bsym.symmetry.point_group == "C2v"
        assert bsym.n_orbits == 2

        res_hf_on = wf.run_iqa(part, grid=grid, method="hf", eps_fmm=1e-6)
        res_hf_off = wf.run_iqa(part, grid=grid, method="hf", eps_fmm=1e-6, use_symmetry=False)
        assert res_hf_on.metadata["symmetry_used"] is True
        _assert_exact_symmetry(res_hf_on, bsym)
        assert np.allclose(res_hf_on.populations, res_hf_off.populations, atol=5e-3)
        assert np.allclose(res_hf_on.e_self, res_hf_off.e_self, atol=1e-2)
        if lr.features()["fmm3d"]:
            assert res_hf_on.diagnostics["n_fmm_calls"] <= res_hf_off.diagnostics["n_fmm_calls"]

        res_rdm_on = wf.run_iqa(
            part,
            grid=grid,
            method="rdm",
            dm1_mo=dm1,
            dm2_mo=dm2,
            tol_invariant=-1.0,
            eps_fmm=1e-6,
        )
        res_rdm_off = wf.run_iqa(
            part,
            grid=grid,
            method="rdm",
            dm1_mo=dm1,
            dm2_mo=dm2,
            tol_invariant=-1.0,
            eps_fmm=1e-6,
            use_symmetry=False,
        )
        assert res_rdm_on.metadata["symmetry_used"] is True
        _assert_exact_symmetry(res_rdm_on, bsym)
        assert np.allclose(res_rdm_on.e_self, res_rdm_off.e_self, atol=1e-2)
        assert np.allclose(res_rdm_on.e_inter, res_rdm_off.e_inter, atol=1e-2)


def test_nh3_c3v_non_cubic_symmetry_conservation(pyscf_components):
    """Verify non-cubic C3v NH3 preserves exact conservation and full C3v invariance."""
    r_nh, z_h = 1.77, -0.72
    atoms = ["N 0 0 0.12"] + [
        f"H {r_nh * np.cos(k * 2.0 * np.pi / 3.0):.12f} "
        f"{r_nh * np.sin(k * 2.0 * np.pi / 3.0):.12f} {z_h:.12f}"
        for k in range(3)
    ]
    mol = gto.M(atom="; ".join(atoms), basis="sto-3g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run()
    ref = pyscf_components(mol, mf)

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, atol=5e-4, max_depth=6, max_points=25000, rule_order=4) as grid,
    ):
        bsym = part.symmetry(wf)
        assert bsym is not None
        assert bsym.symmetry.point_group == "C3v"
        assert bsym.n_orbits == 2

        res_on = wf.run_iqa(part, grid=grid, method="hf", eps_fmm=5e-6)
        res_off = wf.run_iqa(part, grid=grid, method="hf", eps_fmm=5e-6, use_symmetry=False)

    assert res_on.metadata["symmetry_used"] is True
    assert res_on.metadata.get("symmetrized_posthoc") is True
    _assert_exact_symmetry(res_on, bsym)
    assert abs(float(np.sum(res_on.populations)) - float(np.sum(res_off.populations))) < 2e-4
    assert abs(res_on.totals["e_total_assembled"] - res_off.totals["e_total_assembled"]) < 5e-4
    assert abs(float(np.sum(res_on.populations)) - ref["n_elec"]) < 5e-3
    assert abs(res_on.totals["e_total_assembled"] - ref["E_tot"]) < 5e-3
