"""Locked golden IQA references and point-group symmetry tests (H2, LiH, CH4 Td, C6H6 D6h)."""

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
        f"{e} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for e, p in zip(elems, rc, strict=True)
    )


def test_locked_golden_iqa_values():
    """Lock deterministic golden IQA terms on H2 (HF & PBE0) and LiH (HF AIM & ELF)."""
    backend = "fmm" if lr.features()["fmm3d"] else "direct"

    # 1. H2 (STO-3G, HF AIM)
    mol_h2 = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", basis="sto-3g", unit="Bohr", verbose=0)
    mf_h2 = scf.RHF(mol_h2).run()
    ref_h2 = _pyscf_rhf_components(mol_h2, mf_h2)
    with lr.from_pyscf(mol_h2, mf_h2) as wf, wf.partition("aim", ngrid_axis=9) as p:
        res = wf.run_iqa(
            p,
            method="hf",
            backend=backend,
            eps_fmm=1e-7,
            atol=2e-4,
            max_depth=5,
            max_points=25000,
            rule_order=4,
        )
    assert res.diagnostics["assembly_residual"] < 1e-12
    assert abs(res.totals["e_total_assembled"] - ref_h2["e_tot"]) < 5e-4
    assert np.allclose(res.populations, [1.0, 1.0], atol=2e-4)
    assert np.allclose(res.e_self, [-0.44693, -0.44693], atol=5e-4)
    assert abs(float(res.e_inter[0, 1]) - (-0.222892)) < 5e-4
    assert abs(float(res.v_cl[0, 1]) - 0.041002) < 5e-4
    assert abs(float(res.v_xc[0, 1]) - (-0.263894)) < 5e-4
    assert abs(float(res.deloc_matrix[0, 1]) - 1.0) < 5e-4
    assert abs(float(res.populations[0] - res.populations[1])) < 1e-4
    assert abs(float(res.e_self[0] - res.e_self[1])) < 2e-4

    # 2. H2 (STO-3G, PBE0 Francisco-2016 DFT-IQA AIM)
    if lr.features()["libxc"]:
        mf_pbe0 = dft.RKS(mol_h2)
        mf_pbe0.xc = "406"
        mf_pbe0.grids.level = 4
        mf_pbe0.kernel()
        with lr.from_pyscf(mol_h2, mf_pbe0) as wf, wf.partition("aim", ngrid_axis=9) as p:
            res_dft = wf.run_iqa(
                p,
                method="dft_pendas2016",
                functional="pbe0",
                backend=backend,
                eps_fmm=1e-7,
                atol=2e-4,
                max_depth=5,
                max_points=25000,
                rule_order=4,
            )
        assert res_dft.diagnostics["dft_additivity_residual"] < 1e-12
        assert res_dft.diagnostics["assembly_residual"] < 1e-12
        assert abs(res_dft.totals["e_xc_dft"] - float(mf_pbe0.scf_summary["exc"])) < 5e-4
        assert abs(res_dft.totals["e_total_assembled"] - float(mf_pbe0.e_tot)) < 5e-4
        assert np.allclose(res_dft.e_self, [-0.45839, -0.45839], atol=5e-4)
        assert abs(float(res_dft.e_inter[0, 1]) - (-0.237614)) < 5e-4
        assert abs(float(res_dft.v_xc[0, 1]) - (-0.278616)) < 5e-4
        assert res_dft.lambda_scale is not None
        assert np.allclose(res_dft.lambda_scale, [1.0558, 1.0558], atol=5e-4)

    # 3. LiH (STO-3G, HF AIM & ELF golden references)
    mol_lih = gto.M(atom="Li 0 0 0; H 0 0 3.0", basis="sto-3g", unit="Bohr", verbose=0)
    mf_lih = scf.RHF(mol_lih).run()
    ref_lih = _pyscf_rhf_components(mol_lih, mf_lih)
    with lr.from_pyscf(mol_lih, mf_lih) as wf:
        with wf.partition("aim", ngrid_axis=9) as p_aim:
            res_aim = wf.run_iqa(
                p_aim,
                method="hf",
                backend=backend,
                eps_fmm=1e-7,
                atol=2e-4,
                max_depth=7,
                max_points=30000,
                rule_order=4,
            )
        with wf.partition("elf", ngrid_axis=11) as p_elf:
            res_elf = wf.run_iqa(
                p_elf,
                method="hf",
                backend=backend,
                eps_fmm=1e-7,
                atol=2e-4,
                max_depth=7,
                max_points=30000,
                rule_order=4,
                nuclear_policy="by_basin",
            )

    assert abs(res_aim.totals["e_total_assembled"] - ref_lih["e_tot"]) < 1.5e-3
    assert np.allclose(res_aim.populations, [2.1438, 1.8561], atol=1.5e-3)
    assert np.allclose(res_aim.e_self, [-7.1301, -0.4385], atol=2.5e-3)
    assert abs(float(res_aim.e_inter[0, 1]) - (-0.29298)) < 2e-3
    assert abs(float(res_aim.v_cl[0, 1]) - (-0.24044)) < 2e-3
    assert abs(float(res_aim.v_xc[0, 1]) - (-0.05254)) < 1.5e-3
    assert abs(float(res_aim.deloc_matrix[0, 1]) - 0.29085) < 2e-3

    assert abs(res_elf.totals["e_total_assembled"] - ref_lih["e_tot"]) < 1.5e-3
    assert np.allclose(res_elf.populations, [2.0195, 1.9804], atol=2e-3)
    assert np.allclose(res_elf.e_self, [-7.1550, -0.3191], atol=3e-3)
    assert abs(float(res_elf.e_inter[0, 1]) - (-0.38761)) < 2.5e-3
    assert abs(float(res_elf.v_cl[0, 1]) - (-0.35129)) < 2.5e-3
    assert abs(float(res_elf.v_xc[0, 1]) - (-0.03632)) < 1.5e-3
    assert abs(float(res_elf.deloc_matrix[0, 1]) - 0.15344) < 2e-3


def test_methane_td_symmetry_aim_and_elf():
    """Verify CH4 (Td, STO-3G) full HF-IQA recovery and Td equivalence across AIM and ELF."""
    backend = "fmm" if lr.features()["fmm3d"] else "direct"
    a = 2.06 / np.sqrt(3.0)
    mol_axis = gto.M(
        atom=f"C 0 0 0; H {a} {a} {a}; H {a} {-a} {-a}; H {-a} {a} {-a}; H {-a} {-a} {a}",
        basis="sto-3g",
        unit="Bohr",
        verbose=0,
    )
    mf_axis = scf.RHF(mol_axis).run()
    ref_axis = _pyscf_rhf_components(mol_axis, mf_axis)

    # 1. Axis-aligned CH4 AIM full HF-IQA
    with lr.from_pyscf(mol_axis, mf_axis) as wf, wf.partition("aim", ngrid_axis=9) as p_aim:
        res_aim = wf.run_iqa(
            p_aim,
            method="hf",
            backend=backend,
            eps_fmm=1e-5,
            atol=1e-3,
            max_depth=7,
            max_points=18000,
            rule_order=4,
            duffy_order=6,
        )

    assert len(res_aim.basin_ids) == 5
    assert res_aim.all_nuclei_assigned is True
    assert res_aim.diagnostics["assembly_residual"] < 1e-12
    assert abs(float(np.sum(res_aim.populations)) - ref_axis["n_elec"]) < 5e-3
    assert abs(res_aim.totals["e_total_assembled"] - ref_axis["e_tot"]) < 5e-3

    c_idx = next(i for i, lbl in enumerate(res_aim.basin_labels) if lbl.startswith("C"))
    h_idx = [i for i, lbl in enumerate(res_aim.basin_labels) if lbl.startswith("H")]
    assert len(h_idx) == 4
    assert np.ptp(res_aim.populations[h_idx]) < 2e-3
    assert np.ptp(res_aim.kinetic_tau[h_idx]) < 3e-3
    assert np.ptp(res_aim.e_self[h_idx]) < 3e-3
    assert np.ptp([res_aim.e_inter[c_idx, h] for h in h_idx]) < 2e-3
    assert np.ptp([res_aim.deloc_matrix[c_idx, h] for h in h_idx]) < 2e-3
    hh_einter = [res_aim.e_inter[h_idx[i], h_idx[j]] for i in range(4) for j in range(i + 1, 4)]
    hh_deloc = [res_aim.deloc_matrix[h_idx[i], h_idx[j]] for i in range(4) for j in range(i + 1, 4)]
    assert np.ptp(hh_einter) < 1e-3
    assert np.ptp(hh_deloc) < 1e-3
    assert 5.75 < float(res_aim.populations[c_idx]) < 5.95
    assert 1.00 < float(np.mean(res_aim.populations[h_idx])) < 1.08

    # 2. Rotated Td CH4 ELF full HF-IQA (off Cartesian diagonal separatrices)
    mol_rot = gto.M(atom=_rotated_methane_atom_str(17.0), basis="sto-3g", unit="Bohr", verbose=0)
    mf_rot = scf.RHF(mol_rot).run()
    assert abs(float(mf_rot.e_tot) - ref_axis["e_tot"]) < 1e-10

    with lr.from_pyscf(mol_rot, mf_rot) as wf, wf.partition("elf", ngrid_axis=9) as p_elf:
        res_elf = wf.run_iqa(
            p_elf,
            method="hf",
            backend=backend,
            eps_fmm=1e-5,
            atol=1e-3,
            max_depth=7,
            max_points=18000,
            rule_order=4,
            nuclear_policy="by_basin",
            duffy_order=6,
        )

    assert len(res_elf.basin_ids) == 5
    assert res_elf.all_nuclei_assigned is True
    assert res_elf.diagnostics["assembly_residual"] < 1e-12
    assert abs(float(np.sum(res_elf.populations)) - ref_axis["n_elec"]) < 5e-3
    assert abs(res_elf.totals["e_total_assembled"] - ref_axis["e_tot"]) < 0.10

    core_idx = next(i for i, lbl in enumerate(res_elf.basin_labels) if lbl.startswith("C("))
    val_idx = [i for i, lbl in enumerate(res_elf.basin_labels) if lbl.startswith("V(")]
    assert len(val_idx) == 4
    assert 1.95 < float(res_elf.populations[core_idx]) < 2.15
    assert 1.90 < float(np.mean(res_elf.populations[val_idx])) < 2.08
    assert np.ptp(res_elf.populations[val_idx]) < 3e-2
    assert np.ptp(res_elf.e_self[val_idx]) < 0.10
    assert np.ptp([res_elf.e_inter[core_idx, v] for v in val_idx]) < 4e-2
    vv_einter = [res_elf.e_inter[val_idx[i], val_idx[j]] for i in range(4) for j in range(i + 1, 4)]
    assert np.ptp(vv_einter) < 2e-2


def test_benzene_d6h_symmetry_aim_and_elf():
    """Verify C6H6 (D6h, STO-3G) AIM (12 basins) and ELF (24 basins) symmetry and aromaticity."""
    backend = "fmm" if lr.features()["fmm3d"] else "direct"
    rcc, rch = 2.63, 2.05
    atoms = []
    for k in range(6):
        th = k * np.pi / 3.0
        atoms.append(f"C {rcc * np.cos(th):.8f} {rcc * np.sin(th):.8f} 0.0")
        atoms.append(f"H {(rcc + rch) * np.cos(th):.8f} {(rcc + rch) * np.sin(th):.8f} 0.0")
    mol = gto.M(atom="; ".join(atoms), basis="sto-3g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run()
    ref = _pyscf_rhf_components(mol, mf)

    with lr.from_pyscf(mol, mf) as wf:
        # 1. Benzene AIM (12 basins): 1e + Coulomb J_AB + delocalization indices
        with wf.partition("aim", ngrid_axis=9) as p_aim:
            lbls_aim = p_aim.basin_labels(wf.system)
            with wf.grid(
                p_aim, atol=2e-3, init_level=2, max_depth=7, max_points=70000, rule_order=4
            ) as g_aim:
                r1_aim = lr.integrate_1e(g_aim, p_aim, wf.system, wf.basis, wf.state, duffy_order=4)
                j_aim = lr.coulomb_matrix(g_aim, wf.basis, wf.state, backend=backend, eps_fmm=1e-5)
                ov_aim = lr.basin_overlaps(g_aim, wf.basis, wf.state)

        assert len(lbls_aim) == 12
        c_idx = [i for i, lbl in enumerate(lbls_aim) if lbl.startswith("C")]
        h_idx = [i for i, lbl in enumerate(lbls_aim) if lbl.startswith("H")]
        assert len(c_idx) == 6 and len(h_idx) == 6

        assert abs(float(np.sum(r1_aim["populations"])) - ref["n_elec"]) < 5e-3
        assert abs(float(np.sum(r1_aim["kinetic_tau"])) - ref["kinetic"]) < 0.35
        assert abs(float(j_aim["e_hartree"]) - ref["e_hartree"]) < 0.50

        c_pops = r1_aim["populations"][c_idx]
        h_pops = r1_aim["populations"][h_idx]
        assert np.ptp(h_pops) < 2e-2
        assert np.ptp(r1_aim["kinetic_tau"][h_idx]) < 1e-2
        assert np.ptp(c_pops) < 0.12
        assert np.ptp(r1_aim["kinetic_tau"][c_idx]) < 0.25
        # Exact D2h mirror-pair equivalence on Cartesian grid
        assert abs(float(c_pops[0] - c_pops[3])) < 5e-4
        assert abs(float(c_pops[1] - c_pops[5])) < 5e-4
        assert abs(float(c_pops[2] - c_pops[4])) < 5e-4

        # Aromatic delocalization indices: ortho > para > meta > 0 with D6h equivalence
        deloc = ov_aim["deloc_matrix"]
        ortho = [float(deloc[c_idx[i], c_idx[(i + 1) % 6]]) for i in range(6)]
        meta = [float(deloc[c_idx[i], c_idx[(i + 2) % 6]]) for i in range(6)]
        para = [float(deloc[c_idx[i], c_idx[(i + 3) % 6]]) for i in range(3)]
        ch_deloc = [float(deloc[c_idx[i], h_idx[i]]) for i in range(6)]
        assert 1.35 < float(np.mean(ortho)) < 1.43
        assert np.ptp(ortho) < 2e-2
        assert 0.94 < float(np.mean(ch_deloc)) < 0.99
        assert np.ptp(ch_deloc) < 8e-3
        assert float(np.mean(ortho)) > float(np.mean(para)) > float(np.mean(meta)) > 0.0

        # 2. Benzene ELF (24 aromatic basins: 6 C(C), 6 V(C,H), 12 V(C,C) pi pairs)
        with wf.partition("elf", ngrid_axis=11) as p_elf:
            lbls_elf = p_elf.basin_labels(wf.system)
            with wf.grid(
                p_elf, atol=5e-3, init_level=2, max_depth=6, max_points=32000, rule_order=4
            ) as g_elf:
                r1_elf = lr.integrate_1e(g_elf, p_elf, wf.system, wf.basis, wf.state, duffy_order=4)

        cc_core = [i for i, lbl in enumerate(lbls_elf) if lbl.startswith("C(")]
        ch_val = [i for i, lbl in enumerate(lbls_elf) if lbl.startswith("V(") and "H" in lbl]
        cc_val = [i for i, lbl in enumerate(lbls_elf) if lbl.startswith("V(") and "H" not in lbl]
        assert len(cc_core) == 6
        assert len(ch_val) == 6
        assert len(cc_val) == 12
        assert abs(float(np.sum(r1_elf["populations"])) - ref["n_elec"]) < 0.50
        assert 1.80 < float(np.mean(r1_elf["populations"][cc_core])) < 2.15
        assert 2.00 < float(np.mean(r1_elf["populations"][ch_val])) < 2.20
        assert 1.35 < float(np.mean(r1_elf["populations"][cc_val])) < 1.55
        assert np.ptp(r1_elf["populations"][ch_val]) < 2.5e-2
        assert np.ptp(r1_elf["populations"][cc_val]) < 6e-2
