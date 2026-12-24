"""End-to-end toy-system tests for all wavefunction and density-matrix input pathways.

Covers:
  1. Pure-NumPy exact analytic AO overlap S vs PySCF (s, p, d, f; spherical & Cartesian)
  2. AIMPAC .wfn & AIMAll .wfx (closed-shell H2, s/p/d H2O, open-shell UHF H2+)
  3. Gaussian .fchk (spherical 5D, Cartesian 6D, SP shells, Total SCF Density, open-shell UHF)
  4. Molden .molden / .molden.input (PySCF spherical & Cartesian, ORCA 5D/7F dialect, UHF)
  5. Direct PySCF in-memory: RHF, UHF, RKS, CASSCF, MP2, and raw AO density matrices
  6. Direct Psi4 in-memory: CCA spherical & Cartesian Wavefunction and raw DM overrides
  7. Direct NumPy density matrix: with & without overlap, idempotent HF-IQA, non-idempotent guard
  8. Auto-dispatch lr.load(...) + Wavefunction.to_hdf5(...) round-trip
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import librsbint as lr
from librsbint.adapters._conventions import build_block_ao_transform
from librsbint.adapters._overlap import gto_radial_norm

pyscf = pytest.importorskip("pyscf")
from pyscf import dft, gto, mcscf, mp, scf  # noqa: E402
from pyscf.tools import molden as pyscf_molden  # noqa: E402

# ---------------------------------------------------------------------------
# Faithful duck-typed Psi4 Wavefunction fixture (CCA/libint2 AO conventions)
# ---------------------------------------------------------------------------


class _MockPsi4Matrix:
    def __init__(self, arr: np.ndarray) -> None:
        self.np = np.ascontiguousarray(arr, dtype=np.float64)


class _MockPsi4Shell:
    def __init__(self, center: int, am: int, pure: bool, exps: list[float], coefs: list[float]):
        self.ncenter = center
        self.am = am
        self._pure = pure
        self._exps = exps
        self._coefs = coefs
        self.nprimitive = len(exps)

    def is_pure(self) -> bool:
        return self._pure

    def exp(self, p: int) -> float:
        return self._exps[p]

    def original_coef(self, p: int) -> float:
        return self._coefs[p]

    def coef(self, p: int) -> float:
        return self._coefs[p]


class _MockPsi4Basis:
    def __init__(self, shells: list[_MockPsi4Shell]) -> None:
        self._shells = shells

    def nshell(self) -> int:
        return len(self._shells)

    def shell(self, i: int) -> _MockPsi4Shell:
        return self._shells[i]


class _MockPsi4Molecule:
    def __init__(
        self,
        z: np.ndarray,
        coords: np.ndarray,
        charge: float,
        mult: int,
        vnn: float,
    ) -> None:
        self._z = z
        self._coords = coords
        self._charge = charge
        self._mult = mult
        self._vnn = vnn

    def natom(self) -> int:
        return int(self._z.size)

    def Z(self, i: int) -> float:
        return float(self._z[i])

    def fZ(self, i: int) -> float:
        return float(self._z[i])

    def xyz(self, i: int) -> np.ndarray:
        return self._coords[i]

    def molecular_charge(self) -> float:
        return self._charge

    def multiplicity(self) -> int:
        return self._mult

    def nuclear_repulsion_energy(self) -> float:
        return self._vnn


class _MockPsi4Wavefunction:
    """Faithful psi4.core.Wavefunction constructed from PySCF in exact CCA/libint2 AO ordering."""

    def __init__(self, mol: Any, mf: Any) -> None:
        data = lr.extract_pyscf_data(mol, mf)
        s_d = data["system"]
        b_d = data["basis"]
        e_d = data["electronic"]

        self._mol = _MockPsi4Molecule(
            s_d["atomic_numbers"],
            s_d["coords_bohr"],
            s_d["net_charge"],
            s_d["spin_mult"],
            s_d["nuclear_repulsion"],
        )

        shells: list[_MockPsi4Shell] = []
        centers = b_d["shell_centers"]
        ang_moms = b_d["shell_ang_mom"]
        is_sph = b_d["shell_is_spherical"]
        offsets = b_d["shell_prim_offsets"]
        exps = b_d["prim_exponents"]
        coeffs = b_d["prim_coeffs"]
        for i in range(int(centers.size)):
            p0, p1 = int(offsets[i]), int(offsets[i + 1])
            ang_l = int(ang_moms[i])
            ex_list = [float(exps[p]) for p in range(p0, p1)]
            # Convert pyscf_radial coeffs back to raw contraction weights
            co_list = [
                float(coeffs[p]) / gto_radial_norm(ang_l, float(exps[p])) for p in range(p0, p1)
            ]
            shells.append(
                _MockPsi4Shell(int(centers[i]), ang_l, bool(int(is_sph[i]) != 0), ex_list, co_list)
            )
        self._bas = _MockPsi4Basis(shells)

        # Convert canonical PySCF operators into Psi4 CCA AO basis via inverse of T_psi4
        t_mat = build_block_ao_transform(ang_moms, is_sph, convention="psi4")
        t_inv = np.linalg.inv(t_mat)

        self._s = _MockPsi4Matrix(t_mat.T @ e_d["overlap"] @ t_mat)
        self._da = _MockPsi4Matrix(t_inv @ e_d["dm_alpha"] @ t_inv.T)
        self._db = _MockPsi4Matrix(t_inv @ e_d["dm_beta"] @ t_inv.T)
        self._ca = _MockPsi4Matrix(t_inv @ e_d["mo_coeff_alpha"])
        self._cb = _MockPsi4Matrix(t_inv @ e_d["mo_coeff_beta"])
        self._na = round(float(e_d["n_alpha"]))
        self._nb = round(float(e_d["n_beta"]))
        self._rest = bool(e_d["is_restricted"])
        self._energy = float(s_d["reference_e_total"])

    def molecule(self) -> _MockPsi4Molecule:
        return self._mol

    def basisset(self) -> _MockPsi4Basis:
        return self._bas

    def S(self) -> _MockPsi4Matrix:
        return self._s

    def Da(self) -> _MockPsi4Matrix:
        return self._da

    def Db(self) -> _MockPsi4Matrix:
        return self._db

    def Ca(self) -> _MockPsi4Matrix:
        return self._ca

    def Cb(self) -> _MockPsi4Matrix:
        return self._cb

    def nalpha(self) -> int:
        return self._na

    def nbeta(self) -> int:
        return self._nb

    def same_a_b_orbs(self) -> bool:
        return self._rest

    def same_a_b_dens(self) -> bool:
        return self._rest

    def energy(self) -> float:
        return self._energy

    def name(self) -> str:
        return "RHF" if self._rest else "UHF"


def _sample_points() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [0.15, -0.25, 0.45],
            [-0.4, 0.7, 0.9],
            [0.6, -0.5, -0.35],
            [0.0, 1.1, 0.85],
            [1.2, 0.3, -0.6],
        ],
        dtype=np.float64,
    )


def _assert_fields_match(wf_ref: lr.Wavefunction, wf_test: lr.Wavefunction, atol: float = 1e-8):
    pts = _sample_points()
    f_ref = wf_ref.state.eval_fields(wf_ref.basis, pts, grad=True, tau=True, lap=True, elf=True)
    f_tst = wf_test.state.eval_fields(wf_test.basis, pts, grad=True, tau=True, lap=True, elf=True)
    for key in ("rho_alpha", "rho_beta", "rho", "grad_rho", "tau", "lap_rho", "elf"):
        assert np.allclose(f_tst[key], f_ref[key], atol=atol, rtol=1e-7), f"Mismatch in {key}"


def _assert_h2_qtaim_iqa_recovery(wf: lr.Wavefunction, ref_etot: float):
    """Run full QTAIM HF-IQA on toy H2 and verify exact total energy recovery."""
    backend = "fmm" if lr.features()["fmm3d"] else "direct"
    with (
        lr.Partition.qtaim(wf.system, wf.basis, wf.state, ngrid_axis=9) as qtaim,
        lr.Grid.build(
            wf.system,
            wf.basis,
            wf.state,
            qtaim,
            atol=3e-4,
            init_level=2,
            max_depth=4,
            max_points=12000,
            rule_order=4,
        ) as grid,
    ):
        res = lr.run_iqa(
            wf.system,
            wf.basis,
            wf.state,
            qtaim,
            grid=grid,
            method="hf",
            backend=backend,
            eps_fmm=1e-7,
            duffy_order=6,
        )
        assert res.all_nuclei_assigned is True
        assert res.diagnostics["assembly_residual"] < 1e-12
        assert abs(float(np.sum(res.populations)) - 2.0) < 2e-3
        assert abs(res.totals["e_total_assembled"] - ref_etot) < 3e-3


# ---------------------------------------------------------------------------
# 1. Pure-NumPy analytic Gaussian overlap S (s, p, d, f; spherical & Cartesian)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cart", [False, True])
def test_analytic_ao_overlap_matches_pyscf_spdf(cart: bool):
    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        basis="cc-pvtz",
        cart=cart,
        unit="Bohr",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    data = lr.extract_pyscf_data(mol, mf)
    s_analytic = lr.compute_ao_overlap(data["system"]["coords_bohr"], data["basis"])
    s_pyscf = mol.intor("int1e_ovlp")
    assert s_analytic.shape == s_pyscf.shape
    assert np.allclose(s_analytic, s_pyscf, atol=1e-13, rtol=1e-13)


# ---------------------------------------------------------------------------
# 2. AIMPAC .wfn and AIMAll .wfx (toy H2 IQA + H2O s/p/d + open-shell UHF)
# ---------------------------------------------------------------------------


def test_wfn_and_wfx_closed_and_open_shell(tmp_path: Path):
    # Toy H2 (STO-3G) -> exact field parity + full QTAIM HF-IQA energy recovery
    mol_h2 = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", basis="sto-3g", unit="Bohr", verbose=0)
    mf_h2 = scf.RHF(mol_h2).run()
    data_h2 = lr.extract_pyscf_data(mol_h2, mf_h2)

    wfn_path = lr.write_wfn(tmp_path / "h2.wfn", data_h2)
    wfx_path = lr.write_wfx(tmp_path / "h2.wfx", data_h2)

    with lr.from_pyscf(mol_h2, mf_h2) as wf_ref:
        for p in (wfn_path, wfx_path):
            with lr.load(p) as wf_in:
                _assert_fields_match(wf_ref, wf_in, atol=1e-7)
                _assert_h2_qtaim_iqa_recovery(wf_in, float(mf_h2.e_tot))

    # H2O 6-31G* (s, p, d spherical shells expanded into WFN/WFX Cartesian primitives)
    mol_w = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        basis="6-31g*",
        unit="Bohr",
        verbose=0,
    )
    mf_w = scf.RHF(mol_w).run()
    wfx_w = lr.write_wfx(tmp_path / "h2o.wfx", lr.extract_pyscf_data(mol_w, mf_w))
    with lr.from_pyscf(mol_w, mf_w) as wf_ref, lr.from_wfx(wfx_w) as wf_wfx:
        _assert_fields_match(wf_ref, wf_wfx, atol=1e-8)

    # Open-shell UHF LiH+ (spin=1 -> 2 alpha, 1 beta)
    mol_u = gto.M(
        atom="Li 0 0 0; H 0 0 3.0", basis="sto-3g", charge=1, spin=1, unit="Bohr", verbose=0
    )
    mf_u = scf.UHF(mol_u).run()
    data_u = lr.extract_pyscf_data(mol_u, mf_u)
    wfn_u = lr.write_wfn(tmp_path / "lihp.wfn", data_u)
    wfx_u = lr.write_wfx(tmp_path / "lihp.wfx", data_u)
    with (
        lr.from_pyscf(mol_u, mf_u) as wf_ref,
        lr.from_wfn(wfn_u, n_alpha=2) as wf_wfn,
        lr.from_wfx(wfx_u) as wf_wfx,
    ):
        _assert_fields_match(wf_ref, wf_wfn, atol=1e-7)
        _assert_fields_match(wf_ref, wf_wfx, atol=1e-8)


# ---------------------------------------------------------------------------
# 3. Gaussian .fchk (5D spherical, 6D Cartesian, Total SCF Density, UHF)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cart", [False, True])
def test_gaussian_fchk_spherical_cartesian_and_density_mode(tmp_path: Path, cart: bool):
    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        basis="6-31g*",
        cart=cart,
        unit="Bohr",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    fchk_path = lr.write_fchk(
        tmp_path / f"h2o_cart{int(cart)}.fchk", lr.extract_pyscf_data(mol, mf)
    )

    with (
        lr.from_pyscf(mol, mf) as wf_ref,
        lr.load(fchk_path) as wf_mo,
        lr.from_fchk(fchk_path, density="scf") as wf_scf_dm,
    ):
        _assert_fields_match(wf_ref, wf_mo, atol=1e-7)
        _assert_fields_match(wf_ref, wf_scf_dm, atol=1e-7)


def test_gaussian_fchk_toy_h2_iqa_and_uhf(tmp_path: Path):
    mol_h2 = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", basis="sto-3g", unit="Bohr", verbose=0)
    mf_h2 = scf.RHF(mol_h2).run()
    fchk_h2 = lr.write_fchk(tmp_path / "h2.fchk", lr.extract_pyscf_data(mol_h2, mf_h2))
    with lr.from_fchk(fchk_h2, density="scf") as wf_h2:
        _assert_h2_qtaim_iqa_recovery(wf_h2, float(mf_h2.e_tot))

    mol_u = gto.M(
        atom="Li 0 0 0; H 0 0 3.0", basis="sto-3g", charge=1, spin=1, unit="Bohr", verbose=0
    )
    mf_u = scf.UHF(mol_u).run()
    fchk_u = lr.write_fchk(tmp_path / "lihp.fchk", lr.extract_pyscf_data(mol_u, mf_u))
    with (
        lr.from_pyscf(mol_u, mf_u) as wf_ref,
        lr.from_fchk(fchk_u) as wf_u,
        lr.from_fchk(fchk_u, density="scf") as wf_u_dm,
    ):
        _assert_fields_match(wf_ref, wf_u, atol=1e-7)
        _assert_fields_match(wf_ref, wf_u_dm, atol=1e-7)


# ---------------------------------------------------------------------------
# 4. Molden (.molden / .molden.input) — PySCF spherical/Cartesian + ORCA dialect
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cart", [False, True])
def test_molden_pyscf_spherical_and_cartesian(tmp_path: Path, cart: bool):
    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        basis="6-31g*",
        cart=cart,
        unit="Bohr",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    mld_path = tmp_path / f"h2o_cart{int(cart)}.molden"
    pyscf_molden.from_scf(mf, str(mld_path))

    with lr.from_pyscf(mol, mf) as wf_ref, lr.load(mld_path) as wf_mld:
        _assert_fields_match(wf_ref, wf_mld, atol=1e-7)


def test_molden_toy_h2_iqa_and_orca_input_extension(tmp_path: Path):
    mol_h2 = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", basis="sto-3g", unit="Bohr", verbose=0)
    mf_h2 = scf.RHF(mol_h2).run()
    mld_path = tmp_path / "h2.molden.input"
    pyscf_molden.from_scf(mf_h2, str(mld_path))
    with lr.load(mld_path) as wf_h2:
        _assert_h2_qtaim_iqa_recovery(wf_h2, float(mf_h2.e_tot))

    # Open-shell UHF Molden
    mol_u = gto.M(
        atom="Li 0 0 0; H 0 0 3.0", basis="sto-3g", charge=1, spin=1, unit="Bohr", verbose=0
    )
    mf_u = scf.UHF(mol_u).run()
    buf = io.StringIO()
    pyscf_molden.header(mol_u, buf)
    pyscf_molden.orbital_coeff(
        mol_u, buf, mf_u.mo_coeff[0], spin="Alpha", ene=mf_u.mo_energy[0], occ=mf_u.mo_occ[0]
    )
    pyscf_molden.orbital_coeff(
        mol_u, buf, mf_u.mo_coeff[1], spin="Beta", ene=mf_u.mo_energy[1], occ=mf_u.mo_occ[1]
    )
    u_path = tmp_path / "lihp.molden"
    u_path.write_text(buf.getvalue(), encoding="utf-8")

    with lr.from_pyscf(mol_u, mf_u) as wf_ref, lr.from_molden(u_path) as wf_u:
        _assert_fields_match(wf_ref, wf_u, atol=1e-7)

    # ORCA dialect Molden with [Atoms] (Angs) and 7F phase flip on m = +-3
    mol_f = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11", basis="cc-pvtz", unit="Bohr", verbose=0
    )
    mf_f = scf.RHF(mol_f).run()
    buf_f = io.StringIO()
    pyscf_molden.header(mol_f, buf_f)
    pyscf_molden.orbital_coeff(mol_f, buf_f, mf_f.mo_coeff, ene=mf_f.mo_energy, occ=mf_f.mo_occ)
    # Convert coordinates to Angstrom and inject ORCA header + flip f_{+-3} signs
    bohr_to_angs = 0.529177210903
    orca_lines: list[str] = []
    in_atoms = False
    for ln in buf_f.getvalue().splitlines():
        if ln.startswith("made by pyscf"):
            orca_lines.append("Molden file created by orca_2mkl")
            continue
        if ln.startswith("[Atoms]"):
            orca_lines.append("[Atoms] (Angs)")
            in_atoms = True
            continue
        if ln.startswith("["):
            in_atoms = False
        if in_atoms and ln.strip():
            p = ln.split()
            x, y, z = (
                float(p[3]) * bohr_to_angs,
                float(p[4]) * bohr_to_angs,
                float(p[5]) * bohr_to_angs,
            )
            orca_lines.append(f"{p[0]:<3s} {p[1]:>3s} {p[2]:>3s} {x:18.12f} {y:18.12f} {z:18.12f}")
            continue
        orca_lines.append(ln)

    # Flip m = +3, -3 signs on the 7f shell (1-based AO indices 29 and 30 in Molden order)
    # Identify 1-based Molden indices for f+3 and f-3 from mol_f shells
    f_flip_1based: set[int] = set()
    ao_c = 0
    for ish in range(mol_f.nbas):
        ang_l = int(mol_f.bas_angular(ish))
        n_s = 2 * ang_l + 1
        for _ in range(int(mol_f.bas_nctr(ish))):
            if ang_l == 3:
                # Molden 7f order: 0, +1, -1, +2, -2, +3 (idx 5), -3 (idx 6)
                f_flip_1based.add(ao_c + 6)
                f_flip_1based.add(ao_c + 7)
            ao_c += n_s

    final_orca_lines: list[str] = []
    in_mo = False
    for ln in orca_lines:
        if ln.strip() == "[MO]":
            in_mo = True
        elif in_mo:
            parts = ln.split()
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in f_flip_1based:
                final_orca_lines.append(f"  {parts[0]}  {-float(parts[1]):.15e}")
                continue
        final_orca_lines.append(ln)

    orca_mld = tmp_path / "h2o_orca.molden.input"
    orca_mld.write_text("\n".join(final_orca_lines) + "\n", encoding="utf-8")
    with lr.from_pyscf(mol_f, mf_f) as wf_ref, lr.load(orca_mld) as wf_orca:
        assert wf_orca.metadata["dialect"] == "orca"
        _assert_fields_match(wf_ref, wf_orca, atol=1e-7)


# ---------------------------------------------------------------------------
# 5. Direct PySCF in-memory: RHF, UHF, RKS, CASSCF, MP2, and raw AO DM
# ---------------------------------------------------------------------------


def test_pyscf_direct_wavefunction_and_density_matrix(tmp_path: Path):
    mol = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", basis="sto-3g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run()
    dm_tot = mf.make_rdm1()

    # Auto-dispatch lr.load(mol, mf) and direct raw DM lr.from_pyscf(mol, dm_tot)
    with (
        lr.load(mol, mf) as wf_mf,
        lr.from_pyscf(mol, dm_tot) as wf_dm,
        lr.from_pyscf(mol, dm_alpha=0.5 * dm_tot, dm_beta=0.5 * dm_tot) as wf_spin_dm,
    ):
        _assert_fields_match(wf_mf, wf_dm, atol=1e-11)
        _assert_fields_match(wf_mf, wf_spin_dm, atol=1e-11)
        _assert_h2_qtaim_iqa_recovery(wf_dm, float(mf.e_tot))

        # Round-trip to canonical HDF5
        h5_path = wf_dm.to_hdf5(tmp_path / "from_dm.h5")
        with lr.load(h5_path) as wf_h5:
            _assert_fields_match(wf_mf, wf_h5, atol=1e-11)

    # Correlated PySCF CASSCF and MP2 directly in memory
    mc = mcscf.CASCI(mf, 2, 2).run()
    with lr.from_pyscf(mol, mc) as wf_cas:
        assert wf_cas.dm1_mo is not None and wf_cas.dm2_mo is not None
        assert abs(float(np.trace(wf_cas.dm1_mo)) - 2.0) < 1e-10

    pt = mp.MP2(mf).run()
    with lr.from_pyscf(mol, pt) as wf_mp2:
        assert wf_mp2.dm1_mo is not None and wf_mp2.dm2_mo is not None

    # RKS directly
    mf_ks = dft.RKS(mol, xc="pbe").run()
    with lr.from_pyscf(mol, mf_ks) as wf_ks:
        assert wf_ks.system.natom == 2


# ---------------------------------------------------------------------------
# 6. Direct Psi4 Wavefunction & raw DM (CCA spherical 5D & Cartesian 6D)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cart", [False, True])
def test_psi4_direct_wavefunction_and_dm(cart: bool):
    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        basis="6-31g*",
        cart=cart,
        unit="Bohr",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    psi4_wfn = _MockPsi4Wavefunction(mol, mf)

    with (
        lr.from_pyscf(mol, mf) as wf_ref,
        lr.load(psi4_wfn) as wf_p4,
        lr.from_psi4(psi4_wfn, dm=2.0 * psi4_wfn.Da().np) as wf_p4_dm,
    ):
        _assert_fields_match(wf_ref, wf_p4, atol=1e-10)
        _assert_fields_match(wf_ref, wf_p4_dm, atol=1e-10)


def test_psi4_toy_h2_iqa_and_uhf():
    mol_h2 = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", basis="sto-3g", unit="Bohr", verbose=0)
    mf_h2 = scf.RHF(mol_h2).run()
    psi4_h2 = _MockPsi4Wavefunction(mol_h2, mf_h2)
    with lr.from_psi4(psi4_h2) as wf_h2:
        _assert_h2_qtaim_iqa_recovery(wf_h2, float(mf_h2.e_tot))

    mol_u = gto.M(
        atom="Li 0 0 0; H 0 0 3.0", basis="sto-3g", charge=1, spin=1, unit="Bohr", verbose=0
    )
    mf_u = scf.UHF(mol_u).run()
    psi4_u = _MockPsi4Wavefunction(mol_u, mf_u)
    with (
        lr.from_pyscf(mol_u, mf_u) as wf_ref,
        lr.from_psi4(psi4_u) as wf_u,
        lr.from_psi4(psi4_u, dm_alpha=psi4_u.Da(), dm_beta=psi4_u.Db()) as wf_u_dm,
    ):
        _assert_fields_match(wf_ref, wf_u, atol=1e-10)
        _assert_fields_match(wf_ref, wf_u_dm, atol=1e-10)


# ---------------------------------------------------------------------------
# 7. Direct NumPy density matrix (with/without overlap + non-idempotent guard)
# ---------------------------------------------------------------------------


def test_direct_numpy_density_matrix_and_non_idempotent_guard():
    mol = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", basis="sto-3g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run()
    data = lr.extract_pyscf_data(mol, mf)
    dm_tot = mf.make_rdm1()

    # Omit overlap -> computed analytically; idempotent DM -> HF-IQA works directly!
    with (
        lr.from_pyscf(mol, mf) as wf_ref,
        lr.from_density_matrix(
            data["system"]["atomic_numbers"],
            data["system"]["coords_bohr"],
            data["basis"],
            dm_tot,
        ) as wf_dm,
    ):
        assert wf_dm.metadata["is_idempotent"] is True
        _assert_fields_match(wf_ref, wf_dm, atol=1e-11)
        _assert_h2_qtaim_iqa_recovery(wf_dm, float(mf.e_tot))

    # Non-idempotent correlated CASSCF 1-RDM -> should NOT silently attach single-det MOs
    mc = mcscf.CASCI(mf, 2, 2).run()
    dm_cas_ao = mc.mo_coeff @ mc.fcisolver.make_rdm1(mc.ci, 2, 2) @ mc.mo_coeff.T
    with lr.from_density_matrix(
        data["system"]["atomic_numbers"],
        data["system"]["coords_bohr"],
        data["basis"],
        dm_cas_ao,
    ) as wf_corr:
        assert wf_corr.metadata["is_idempotent"] is False
        # 1e density evaluation still works cleanly
        vals = wf_corr.state.eval_fields(wf_corr.basis, _sample_points())
        assert np.all(vals["rho"] >= 0.0)
        # HF-IQA must reject because single-determinant MOs were not silently fabricated
        with (
            lr.Partition.qtaim(wf_corr.system, wf_corr.basis, wf_corr.state, ngrid_axis=7) as part,
            pytest.raises(lr.LibRsbIntError),
        ):
            lr.run_iqa(
                wf_corr.system,
                wf_corr.basis,
                wf_corr.state,
                part,
                method="hf",
                max_depth=3,
                max_points=2000,
            )
