"""Pure-NumPy analytic Gaussian AO overlap engine & natural-orbital utilities.

Matches the exact radial/angular normalization and spherical-harmonic conventions of
``src/fields/basis.f90`` so every imported wavefunction format (.wfn, .wfx, .fchk,
.molden, Psi4, PySCF, or raw density matrices) can be audited via Tr(D S) = N and
C^T S C = I without requiring an external quantum-chemistry package.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np

from .._common import OCC_TOL, resolve_norm_mode

FOUR_PI = 4.0 * math.pi


def double_factorial(n: int) -> float:
    """Compute n!! for integer n (with n!! = 1 for n <= 1)."""
    if n <= 1:
        return 1.0
    res = 1.0
    k = n
    while k > 1:
        res *= float(k)
        k -= 2
    return res


def ncart_for_l(ang_l: int) -> int:
    return ((ang_l + 1) * (ang_l + 2)) // 2


def nsph_for_l(ang_l: int) -> int:
    return 2 * ang_l + 1


def gto_radial_norm(ang_l: int, alpha: float) -> float:
    """Matches PySCF ``gto.gto_norm(l, alpha)`` and ``src/fields/basis.f90``."""
    gam = math.gamma(float(ang_l) + 1.5)
    return math.sqrt(2.0 * (2.0 * alpha) ** (float(ang_l) + 1.5) / gam)


def get_libcint_cart_angular_norm(ang_l: int) -> float:
    """Matches ``get_libcint_cart_angular_norm`` in ``src/fields/basis.f90``."""
    if ang_l == 0:
        return 1.0 / math.sqrt(FOUR_PI)
    if ang_l == 1:
        return math.sqrt(3.0 / FOUR_PI)
    return 1.0


@functools.lru_cache(maxsize=16)
def get_cart_exponents(ang_l: int) -> list[tuple[int, int, int]]:
    """Lexicographic descending (ix, iy, iz) matching PySCF/libcint and ``basis.f90``."""
    return [
        (ix, iy, ang_l - ix - iy) for ix in range(ang_l, -1, -1) for iy in range(ang_l - ix, -1, -1)
    ]


@functools.lru_cache(maxsize=16)
def _cart_exp_arrays(ang_l: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    exps = get_cart_exponents(ang_l)
    return (
        np.array([e[0] for e in exps], dtype=np.intp),
        np.array([e[1] for e in exps], dtype=np.intp),
        np.array([e[2] for e in exps], dtype=np.intp),
    )


@functools.lru_cache(maxsize=16)
def get_cart_to_sph_matrix(ang_l: int) -> np.ndarray:
    """Exact real solid-harmonic matrix T(nsph, ncart) matching ``src/fields/basis.f90``."""
    mat = np.zeros((nsph_for_l(ang_l), ncart_for_l(ang_l)), dtype=np.float64)
    pi = math.pi
    if ang_l == 0:
        mat[0, 0] = 1.0 / math.sqrt(FOUR_PI)
    elif ang_l == 1:
        c = math.sqrt(3.0 / FOUR_PI)
        mat[0, 0] = mat[1, 1] = mat[2, 2] = c
    elif ang_l == 2:
        mat[0, 1] = mat[1, 4] = mat[3, 2] = math.sqrt(15.0 / FOUR_PI)
        c = math.sqrt(5.0 / (16.0 * pi))
        mat[2, 0] = mat[2, 3] = -c
        mat[2, 5] = 2.0 * c
        c = math.sqrt(15.0 / (16.0 * pi))
        mat[4, 0], mat[4, 3] = c, -c
    elif ang_l == 3:
        c = math.sqrt(35.0 / (32.0 * pi))
        mat[0, 1], mat[0, 6] = 3.0 * c, -c
        mat[1, 4] = math.sqrt(105.0 / FOUR_PI)
        c = math.sqrt(21.0 / (32.0 * pi))
        mat[2, 1] = mat[2, 6] = -c
        mat[2, 8] = 4.0 * c
        c = math.sqrt(7.0 / (16.0 * pi))
        mat[3, 2] = mat[3, 7] = -3.0 * c
        mat[3, 9] = 2.0 * c
        c = math.sqrt(21.0 / (32.0 * pi))
        mat[4, 0] = mat[4, 3] = -c
        mat[4, 5] = 4.0 * c
        c = math.sqrt(105.0 / (16.0 * pi))
        mat[5, 2], mat[5, 7] = c, -c
        c = math.sqrt(35.0 / (32.0 * pi))
        mat[6, 0], mat[6, 3] = c, -3.0 * c
    elif ang_l == 4:
        c = math.sqrt(315.0 / (16.0 * pi))
        mat[0, 1], mat[0, 6] = c, -c
        c = math.sqrt(315.0 / (32.0 * pi))
        mat[1, 4], mat[1, 11] = 3.0 * c, -c
        c = math.sqrt(45.0 / (16.0 * pi))
        mat[2, 1] = mat[2, 6] = -c
        mat[2, 8] = 6.0 * c
        c = math.sqrt(45.0 / (32.0 * pi))
        mat[3, 4] = mat[3, 11] = -3.0 * c
        mat[3, 13] = 4.0 * c
        c = math.sqrt(9.0 / (256.0 * pi))
        mat[4, 0] = mat[4, 10] = 3.0 * c
        mat[4, 3] = 6.0 * c
        mat[4, 5] = mat[4, 12] = -24.0 * c
        mat[4, 14] = 8.0 * c
        c = math.sqrt(45.0 / (32.0 * pi))
        mat[5, 2] = mat[5, 7] = -3.0 * c
        mat[5, 9] = 4.0 * c
        c = math.sqrt(45.0 / (64.0 * pi))
        mat[6, 0], mat[6, 5], mat[6, 10], mat[6, 12] = -c, 6.0 * c, c, -6.0 * c
        c = math.sqrt(315.0 / (32.0 * pi))
        mat[7, 2], mat[7, 7] = c, -3.0 * c
        c = math.sqrt(315.0 / (256.0 * pi))
        mat[8, 0], mat[8, 3], mat[8, 10] = c, -6.0 * c, c
    else:
        raise ValueError(f"Unsupported angular momentum l={ang_l} (supported: 0..4)")
    mat.setflags(write=False)
    return mat


@functools.lru_cache(maxsize=32)
def _shell_ao_transform(ang_l: int, is_spherical: bool) -> np.ndarray:
    if is_spherical:
        return get_cart_to_sph_matrix(ang_l)
    mat = get_libcint_cart_angular_norm(ang_l) * np.eye(ncart_for_l(ang_l), dtype=np.float64)
    mat.setflags(write=False)
    return mat


def _os_overlap_1d(
    la: int, lb: int, pa: np.ndarray, pb: np.ndarray, p: np.ndarray, s0: np.ndarray
) -> np.ndarray:
    """Vectorized Obara-Saika 1D overlap table of shape (la+1, lb+1, ...)."""
    out = np.zeros((la + 1, lb + 1, *p.shape), dtype=np.float64)
    out[0, 0] = s0
    inv2p = 0.5 / p
    for i in range(la):
        val = pa * out[i, 0]
        if i > 0:
            val = val + (i * inv2p) * out[i - 1, 0]
        out[i + 1, 0] = val
    for j in range(lb):
        for i in range(la + 1):
            val = pb * out[i, j]
            if i > 0:
                val = val + (i * inv2p) * out[i - 1, j]
            if j > 0:
                val = val + (j * inv2p) * out[i, j - 1]
            out[i, j + 1] = val
    return out


def shell_radial_norm(ang_l: int, exps: np.ndarray, rad_coeffs: np.ndarray) -> float:
    """Compute contracted radial L2 norm sqrt(int_0^inf r^(2l+2) R(r)^2 dr)."""
    e = np.asarray(exps, dtype=np.float64)
    r = np.asarray(rad_coeffs, dtype=np.float64)
    gam = math.gamma(float(ang_l) + 1.5)
    ov = 0.5 * gam / ((e[:, None] + e[None, :]) ** (float(ang_l) + 1.5))
    s_norm = float(r @ ov @ r)
    if s_norm <= 0.0:
        raise ValueError("Zero or negative contracted shell radial norm")
    return math.sqrt(s_norm)


def normalize_shell_rad_coeffs(
    ang_l: int, exps: np.ndarray, coeffs: np.ndarray, norm_mode: int
) -> np.ndarray:
    """Resolve effective radial primitive coefficients matching ``basis_build``."""
    e = np.asarray(exps, dtype=np.float64)
    c = np.asarray(coeffs, dtype=np.float64)
    if norm_mode == 0:
        return c.copy()
    if norm_mode != 1:
        raise ValueError(f"Invalid norm_mode={norm_mode}; expected 0 or 1")
    gam = math.gamma(float(ang_l) + 1.5)
    rad = c * np.sqrt(2.0 * ((2.0 * e) ** (float(ang_l) + 1.5)) / gam)
    return rad / shell_radial_norm(ang_l, e, rad)


def compute_ao_overlap(coords_bohr: np.ndarray, basis: dict[str, Any]) -> np.ndarray:
    """Compute exact analytic AO overlap S(nao, nao) for a canonical librsbint basis dict."""
    coords = np.asarray(coords_bohr, dtype=np.float64)
    centers = np.asarray(basis["shell_centers"], dtype=np.int32)
    ang_moms = np.asarray(basis["shell_ang_mom"], dtype=np.int32)
    is_sph = np.asarray(basis["shell_is_spherical"], dtype=np.int32)
    offsets = np.asarray(basis["shell_prim_offsets"], dtype=np.int32)
    prim_exps = np.asarray(basis["prim_exponents"], dtype=np.float64)
    prim_coeffs = np.asarray(basis["prim_coeffs"], dtype=np.float64)
    norm_mode = resolve_norm_mode(basis)

    nshell = int(centers.size)
    shell_exps: list[np.ndarray] = []
    shell_rads: list[np.ndarray] = []
    shell_trans: list[np.ndarray] = []
    shell_slices: list[slice] = []

    ao_pos = 0
    for s in range(nshell):
        ang_l = int(ang_moms[s])
        p0, p1 = int(offsets[s]), int(offsets[s + 1])
        exps_s = prim_exps[p0:p1]
        shell_exps.append(exps_s)
        shell_rads.append(normalize_shell_rad_coeffs(ang_l, exps_s, prim_coeffs[p0:p1], norm_mode))
        tmat = _shell_ao_transform(ang_l, bool(int(is_sph[s]) != 0))
        shell_trans.append(tmat)
        nao_s = tmat.shape[0]
        shell_slices.append(slice(ao_pos, ao_pos + nao_s))
        ao_pos += nao_s

    smat = np.zeros((ao_pos, ao_pos), dtype=np.float64)

    for s1 in range(nshell):
        l1 = int(ang_moms[s1])
        r1 = coords[int(centers[s1])]
        e1, c1 = shell_exps[s1], shell_rads[s1]
        ia1, ja1, ka1 = _cart_exp_arrays(l1)
        t1, sl1 = shell_trans[s1], shell_slices[s1]

        for s2 in range(s1, nshell):
            l2 = int(ang_moms[s2])
            r2 = coords[int(centers[s2])]
            e2, c2 = shell_exps[s2], shell_rads[s2]
            ia2, ja2, ka2 = _cart_exp_arrays(l2)
            t2, sl2 = shell_trans[s2], shell_slices[s2]

            p = e1[:, None] + e2[None, :]
            mu = (e1[:, None] * e2[None, :]) / p
            diff = r1 - r2
            p_cent = (e1[:, None, None] * r1 + e2[None, :, None] * r2) / p[:, :, None]
            pa = p_cent - r1
            pb = p_cent - r2
            pref = np.sqrt(math.pi / p)
            sx0 = pref * np.exp(-mu * (diff[0] * diff[0]))
            sy0 = pref * np.exp(-mu * (diff[1] * diff[1]))
            sz0 = pref * np.exp(-mu * (diff[2] * diff[2]))

            ix_tab = _os_overlap_1d(l1, l2, pa[:, :, 0], pb[:, :, 0], p, sx0)
            iy_tab = _os_overlap_1d(l1, l2, pa[:, :, 1], pb[:, :, 1], p, sy0)
            iz_tab = _os_overlap_1d(l1, l2, pa[:, :, 2], pb[:, :, 2], p, sz0)

            w_pq = c1[:, None] * c2[None, :]
            s_cart = np.einsum(
                "pq,abpq,abpq,abpq->ab",
                w_pq,
                ix_tab[ia1[:, None], ia2[None, :]],
                iy_tab[ja1[:, None], ja2[None, :]],
                iz_tab[ka1[:, None], ka2[None, :]],
            )

            blk = t1 @ s_cart @ t2.T
            smat[sl1, sl2] = blk
            if s2 != s1:
                smat[sl2, sl1] = blk.T

    return np.ascontiguousarray(smat, dtype=np.float64)


def recover_natural_orbitals(
    overlap: np.ndarray,
    dm_spin: np.ndarray,
    *,
    tol_idemp: float = 1e-5,
    eig_cut: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    """Recover natural orbitals (C, occ) from a single-spin AO density matrix via Lowdin S^{1/2}.

    Diagonalizes in the reduced ``n_indep``-dimensional linearly independent subspace so near-null
    overlap eigenvectors never mix with zero-occupancy virtual orbitals.
    """
    s = 0.5 * (overlap + overlap.T)
    d = 0.5 * (dm_spin + dm_spin.T)

    evals_s, evecs_s = np.linalg.eigh(s)
    keep = evals_s > eig_cut
    if not np.any(keep):
        raise ValueError("AO overlap matrix has no positive eigenvalues")
    vs = evecs_s[:, keep]
    es = evals_s[keep]
    x_orth = vs / np.sqrt(es)[None, :]  # (nao, n_indep), X^T S X = I
    s_half_red = vs * np.sqrt(es)[None, :]  # (nao, n_indep)

    dsd = d @ s @ d
    idemp_err = float(np.max(np.abs(dsd - d)))

    m_orth = s_half_red.T @ d @ s_half_red  # (n_indep, n_indep)
    m_orth = 0.5 * (m_orth + m_orth.T)
    occ, u_mat = np.linalg.eigh(m_orth)
    order = np.argsort(occ)[::-1]
    occ = occ[order]
    u_mat = u_mat[:, order]

    c_no = x_orth @ u_mat  # exact C^T S C = I in linearly independent subspace
    is_idempotent = idemp_err <= tol_idemp and float(np.max(np.abs(occ * (1.0 - occ)))) <= tol_idemp
    occ = np.where(occ > 0.5, 1.0, 0.0) if is_idempotent else np.clip(occ, 0.0, 1.0)
    return (
        np.ascontiguousarray(c_no, dtype=np.float64),
        np.ascontiguousarray(occ, dtype=np.float64),
        is_idempotent,
        idemp_err,
    )


def pad_mos_orthonormal(
    overlap: np.ndarray,
    mo_coeff: np.ndarray,
    mo_occ: np.ndarray,
    target_nmo: int,
    *,
    eig_cut: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad MO matrix with zero-occupancy S-orthonormal virtual columns up to ``target_nmo``."""
    cur = mo_coeff.shape[1]
    if cur >= target_nmo:
        return mo_coeff, mo_occ
    n_add = target_nmo - cur
    s = 0.5 * (overlap + overlap.T)
    evals_s, evecs_s = np.linalg.eigh(s)
    keep = evals_s > eig_cut
    vs = evecs_s[:, keep]
    es = evals_s[keep]
    if vs.shape[1] < target_nmo:
        raise ValueError(
            f"Cannot pad MOs to {target_nmo} columns: overlap rank is only {vs.shape[1]}"
        )
    x_orth = vs / np.sqrt(es)[None, :]
    s_half_red = vs * np.sqrt(es)[None, :]
    q_occ = s_half_red.T @ mo_coeff  # (n_indep, cur)
    p_perp = np.eye(vs.shape[1], dtype=np.float64) - q_occ @ q_occ.T
    p_perp = 0.5 * (p_perp + p_perp.T)
    _, u_perp = np.linalg.eigh(p_perp)
    q_virt = u_perp[:, -n_add:]
    c_virt = x_orth @ q_virt
    c_pad = np.ascontiguousarray(np.hstack([mo_coeff, c_virt]), dtype=np.float64)
    o_pad = np.ascontiguousarray(
        np.concatenate([mo_occ, np.zeros(n_add, dtype=np.float64)]), dtype=np.float64
    )
    return c_pad, o_pad


def audit_wavefunction_data(
    data: dict[str, Any],
    *,
    tol_tr: float = 1e-4,
    tol_ortho: float = 1e-4,
) -> dict[str, float]:
    """Validate Tr(D_a S) = N_a, Tr(D_b S) = N_b, and C_occ^T S C_occ = I on canonical data."""
    el = data["electronic"]
    s = np.asarray(el["overlap"], dtype=np.float64)
    da = np.asarray(el["dm_alpha"], dtype=np.float64)
    db = np.asarray(el["dm_beta"], dtype=np.float64)
    na = float(el["n_alpha"])
    nb = float(el["n_beta"])

    tr_a = float(np.einsum("ij,ij->", da, s))
    tr_b = float(np.einsum("ij,ij->", db, s))
    err_a = abs(tr_a - na)
    err_b = abs(tr_b - nb)
    if err_a > tol_tr or err_b > tol_tr:
        raise ValueError(
            f"Wavefunction convention audit failed: Tr(D_a S)={tr_a:.6f} (expected {na:.6f}), "
            f"Tr(D_b S)={tr_b:.6f} (expected {nb:.6f}); check basis ordering/normalization."
        )

    max_ortho_err = 0.0
    for c_key, o_key in (("mo_coeff_alpha", "mo_occ_alpha"), ("mo_coeff_beta", "mo_occ_beta")):
        c = el.get(c_key)
        o = el.get(o_key)
        if c is not None and o is not None:
            c_arr = np.asarray(c, dtype=np.float64)
            o_arr = np.asarray(o, dtype=np.float64)
            occ_mask = o_arr > OCC_TOL
            if np.any(occ_mask):
                c_occ = c_arr[:, occ_mask]
                gram = c_occ.T @ s @ c_occ
                err_o = float(np.max(np.abs(gram - np.eye(gram.shape[0]))))
                max_ortho_err = max(max_ortho_err, err_o)
                if err_o > tol_ortho:
                    raise ValueError(
                        f"MO orthonormality audit failed for {c_key}: "
                        f"max|C^T S C - I| = {err_o:.3e} > {tol_ortho:.1e}."
                    )

    return {"err_n_alpha": err_a, "err_n_beta": err_b, "max_ortho_err": max_ortho_err}
