"""Psi4 Wavefunction and direct density-matrix adapter (duck-typed, no hard psi4 import)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .._common import (
    assemble_wavefunction_data,
    build_basis_dict,
    dm_from_mo,
    maybe_recover_natural_orbitals,
    unpack_spin_dm,
)
from ._conventions import build_block_ao_transform, transform_mo_and_dm
from ._overlap import audit_wavefunction_data, compute_ao_overlap


def _as_numpy(mat: Any) -> np.ndarray:
    """Convert a psi4.core.Matrix or array-like to contiguous float64 NumPy array."""
    if hasattr(mat, "np"):
        return np.ascontiguousarray(mat.np, dtype=np.float64)
    return np.ascontiguousarray(np.asarray(mat, dtype=np.float64), dtype=np.float64)


def _call_or_attr(obj: Any, name: str) -> Any:
    val = getattr(obj, name)
    return val() if callable(val) else val


def _extract_occ_mos(
    wfn: Any, spin: str, n_occ: int, t_mat: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract occupied AO-basis MO coefficients, preferring ``Ca_subset('AO', 'OCC')``."""
    subset_name = "Ca_subset" if spin == "alpha" else "Cb_subset"
    full_name = "Ca" if spin == "alpha" else "Cb"
    if hasattr(wfn, subset_name):
        c_sub = getattr(wfn, subset_name)("AO", "OCC")
        if c_sub is not None:
            c_dst, _ = transform_mo_and_dm(t_mat, mo_coeff=_as_numpy(c_sub))
            assert c_dst is not None
            return c_dst, np.ones(c_dst.shape[1], dtype=np.float64)
    if hasattr(wfn, full_name):
        c_raw = getattr(wfn, full_name)()
        if c_raw is not None:
            c_dst, _ = transform_mo_and_dm(t_mat, mo_coeff=_as_numpy(c_raw))
            assert c_dst is not None
            occ = np.zeros(c_dst.shape[1], dtype=np.float64)
            occ[:n_occ] = 1.0
            return c_dst, occ
    return None


def extract_psi4_data(
    wfn: Any,
    *,
    dm: Any | None = None,
    dm_alpha: Any | None = None,
    dm_beta: Any | None = None,
    derive_natural_orbitals: bool = True,
    allow_non_idempotent_mos: bool = False,
    tol_audit: float = 1e-4,
) -> dict[str, Any]:
    """Extract canonical librsbint dicts from a ``psi4.core.Wavefunction`` (or raw DM override)."""
    mol = wfn.molecule()
    bas = wfn.basisset()

    natom = int(_call_or_attr(mol, "natom"))
    z_int = np.array([round(float(mol.Z(i))) for i in range(natom)], dtype=np.int32)
    z_chg = np.array(
        [float(mol.fZ(i) if hasattr(mol, "fZ") else mol.Z(i)) for i in range(natom)],
        dtype=np.float64,
    )
    if hasattr(mol, "geometry"):
        coords = _as_numpy(mol.geometry())
    else:
        coords = np.array(
            [[float(mol.xyz(i)[c]) for c in range(3)] for i in range(natom)], dtype=np.float64
        )

    net_charge = float(_call_or_attr(mol, "molecular_charge"))
    spin_mult = int(_call_or_attr(mol, "multiplicity"))
    vnn = float(_call_or_attr(mol, "nuclear_repulsion_energy"))

    nshell = int(_call_or_attr(bas, "nshell"))
    shell_centers: list[int] = []
    shell_ang_mom: list[int] = []
    shell_is_sph: list[int] = []
    shell_is_pure_src: list[int] = []
    shell_prim_offsets: list[int] = [0]
    prim_exps: list[float] = []
    prim_coeffs: list[float] = []
    used_original = True

    for s_idx in range(nshell):
        sh = bas.shell(s_idx)
        atom_0 = int(_call_or_attr(sh, "ncenter"))
        ang_l = int(_call_or_attr(sh, "am"))
        if ang_l > 4:
            raise ValueError(f"Unsupported Psi4 shell angular momentum l={ang_l} (max 4)")
        is_pure = bool(_call_or_attr(sh, "is_pure"))
        nprim = int(_call_or_attr(sh, "nprimitive"))
        shell_centers.append(atom_0)
        shell_ang_mom.append(ang_l)
        shell_is_pure_src.append(1 if is_pure else 0)
        shell_is_sph.append(1 if (is_pure or ang_l <= 1) else 0)
        has_orig = hasattr(sh, "original_coef")
        if not has_orig:
            used_original = False
        for p in range(nprim):
            prim_exps.append(float(sh.exp(p)))
            prim_coeffs.append(float(sh.original_coef(p) if has_orig else sh.coef(p)))
        shell_prim_offsets.append(len(prim_exps))

    sh_l_arr = np.array(shell_ang_mom, dtype=np.int32)
    sh_sph_arr = np.array(shell_is_sph, dtype=np.int8)
    t_mat = build_block_ao_transform(
        sh_l_arr, np.array(shell_is_pure_src, dtype=np.int8), convention="psi4"
    )
    nao = int(t_mat.shape[0])

    n_alpha = int(_call_or_attr(wfn, "nalpha"))
    n_beta = int(_call_or_attr(wfn, "nbeta"))

    has_explicit_dm = (dm is not None) or (dm_alpha is not None) or (dm_beta is not None)
    if has_explicit_dm:
        da_src, db_src, is_restricted = unpack_spin_dm(
            dm, dm_alpha, dm_beta, converter=_as_numpy, default_restricted=(n_alpha == n_beta)
        )
    else:
        same_ab = (
            bool(_call_or_attr(wfn, "same_a_b_orbs"))
            if hasattr(wfn, "same_a_b_orbs")
            else (n_alpha == n_beta)
        )
        same_dens = (
            bool(_call_or_attr(wfn, "same_a_b_dens"))
            if hasattr(wfn, "same_a_b_dens")
            else (same_ab and n_alpha == n_beta)
        )
        is_restricted = same_ab and same_dens
        da_src = _as_numpy(wfn.Da())
        db_src = da_src.copy() if is_restricted else _as_numpy(wfn.Db())

    _, dm_a_opt = transform_mo_and_dm(t_mat, dm=da_src)
    _, dm_b_opt = transform_mo_and_dm(t_mat, dm=db_src)
    assert dm_a_opt is not None and dm_b_opt is not None
    dm_a, dm_b = dm_a_opt, dm_b_opt

    norm_candidates = ("raw_unit",) if used_original else ("pyscf_radial", "raw_unit")
    ref_e = float(_call_or_attr(wfn, "energy")) if hasattr(wfn, "energy") else float("nan")
    wfn_name = str(_call_or_attr(wfn, "name")) if hasattr(wfn, "name") else "psi4"

    first_err: Exception | None = None
    for norm_conv in norm_candidates:
        basis_dict = build_basis_dict(
            shell_centers=shell_centers,
            shell_ang_mom=sh_l_arr,
            shell_is_spherical=sh_sph_arr,
            shell_prim_offsets=shell_prim_offsets,
            prim_exponents=prim_exps,
            prim_coeffs=prim_coeffs,
            nao=nao,
            normalization_convention=norm_conv,
        )
        ovlp = compute_ao_overlap(coords, basis_dict)

        mo_ca: np.ndarray | None = None
        mo_cb: np.ndarray | None = None
        mo_oa: np.ndarray | None = None
        mo_ob: np.ndarray | None = None

        if has_explicit_dm:
            n_alpha_f = float(np.einsum("ij,ij->", dm_a, ovlp))
            n_beta_f = float(np.einsum("ij,ij->", dm_b, ovlp))
            mo_ca, mo_cb, mo_oa, mo_ob, _ = maybe_recover_natural_orbitals(
                ovlp,
                dm_a,
                dm_b,
                is_restricted=is_restricted,
                derive=derive_natural_orbitals,
                allow_non_idempotent=allow_non_idempotent_mos,
            )
        else:
            n_alpha_f = float(n_alpha)
            n_beta_f = float(n_beta)
            res_a = _extract_occ_mos(wfn, "alpha", n_alpha, t_mat)
            if res_a is not None:
                cand_ca, cand_oa = res_a
                if is_restricted:
                    cand_cb, cand_ob = cand_ca.copy(), cand_oa.copy()
                else:
                    res_b = _extract_occ_mos(wfn, "beta", n_beta, t_mat)
                    if res_b is not None:
                        cand_cb, cand_ob = res_b
                    else:
                        # ROHF: shared spatial orbitals, beta occupies first n_beta MOs
                        cand_cb = cand_ca.copy()
                        cand_ob = np.zeros(cand_ca.shape[1], dtype=np.float64)
                        cand_ob[:n_beta] = 1.0

                # Verify MOs reproduce Da/Db (guards symmetry ordering and post-HF)
                err_da = float(np.max(np.abs(dm_from_mo(cand_ca, cand_oa) - dm_a)))
                err_db = float(np.max(np.abs(dm_from_mo(cand_cb, cand_ob) - dm_b)))
                if err_da <= max(tol_audit, 1e-4) and err_db <= max(tol_audit, 1e-4):
                    mo_ca, mo_oa, mo_cb, mo_ob = cand_ca, cand_oa, cand_cb, cand_ob
                else:
                    mo_ca, mo_cb, mo_oa, mo_ob, _ = maybe_recover_natural_orbitals(
                        ovlp,
                        dm_a,
                        dm_b,
                        is_restricted=is_restricted,
                        derive=derive_natural_orbitals,
                        allow_non_idempotent=allow_non_idempotent_mos,
                    )

        data = assemble_wavefunction_data(
            atomic_numbers=z_int,
            nuclear_charges=z_chg,
            coords_bohr=coords,
            net_charge=net_charge,
            spin_mult=spin_mult,
            nuclear_repulsion=vnn,
            basis=basis_dict,
            overlap=ovlp,
            dm_alpha=dm_a,
            dm_beta=dm_b,
            mo_coeff_alpha=mo_ca,
            mo_coeff_beta=mo_cb,
            mo_occ_alpha=mo_oa,
            mo_occ_beta=mo_ob,
            n_alpha=n_alpha_f,
            n_beta=n_beta_f,
            is_restricted=is_restricted,
            method=wfn_name.lower(),
            source_format="psi4",
            reference_e_total=ref_e,
        )
        try:
            audit_wavefunction_data(data, tol_tr=tol_audit, tol_ortho=tol_audit)
            return data
        except ValueError as exc:
            if first_err is None:
                first_err = exc

    assert first_err is not None
    raise first_err
