"""AO ordering, normalization, and phase conversion tables (l = 0..4).

Canonical target convention is librsbint / PySCF / libcint:
  - Spherical:
      l=0: [s]
      l=1: [px, py, pz]                         (m = +1, -1, 0)
      l=2: [d-2, d-1, d0, d+1, d+2]             (xy, yz, z2, xz, x2-y2)
      l=3: [f-3, f-2, f-1, f0, f+1, f+2, f+3]
      l=4: [g-4, g-3, g-2, g-1, g0, g+1, g+2, g+3, g+4]
  - Cartesian:
      lexicographic descending (ix, iy, iz), radial norm gto_radial_norm(l, alpha),
      angular norm 1/sqrt(4*pi) (l=0), sqrt(3/(4*pi)) (l=1), 1.0 (l>=2).
"""

from __future__ import annotations

import math

import numpy as np

from ._overlap import (
    FOUR_PI,
    double_factorial,
    get_cart_exponents,
    ncart_for_l,
    nsph_for_l,
)

_VALID_CONVENTIONS = frozenset({"pyscf", "gaussian", "psi4", "molden", "molden_orca"})


def _cca_m_order(ang_l: int, *, p_starts_at_0: bool = False) -> list[int]:
    if ang_l == 0:
        return [0]
    if ang_l == 1 and not p_starts_at_0:
        return [1, -1, 0]
    order = [0]
    for m in range(1, ang_l + 1):
        order.extend((m, -m))
    return order


def _pyscf_m_order(ang_l: int) -> list[int]:
    if ang_l == 1:
        return [1, -1, 0]
    return list(range(-ang_l, ang_l + 1))


# ORCA spherical phase flips relative to PySCF/libcint solid harmonics
_ORCA_NEG_M: dict[int, frozenset[int]] = {
    3: frozenset({-3, 3}),
    4: frozenset({-4, -3, 3, 4}),
}

# Shared Cartesian orderings for l = 0..2 (Gaussian, Molden, WFN/WFX) and l = 3 (Gaussian, Molden)
_CART_012: dict[int, list[tuple[int, int, int]]] = {
    0: [(0, 0, 0)],
    1: [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    2: [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)],
}
_CART_3_GAUSS_MOLDEN: list[tuple[int, int, int]] = [
    (3, 0, 0),
    (0, 3, 0),
    (0, 0, 3),
    (1, 2, 0),
    (2, 1, 0),
    (2, 0, 1),
    (1, 0, 2),
    (0, 1, 2),
    (0, 2, 1),
    (1, 1, 1),
]
_CART_3_WFN: list[tuple[int, int, int]] = [
    (3, 0, 0),
    (0, 3, 0),
    (0, 0, 3),
    (2, 1, 0),
    (2, 0, 1),
    (0, 2, 1),
    (1, 2, 0),
    (1, 0, 2),
    (0, 1, 2),
    (1, 1, 1),
]
_CART_4_GAUSS_WFN: list[tuple[int, int, int]] = [
    (0, 0, 4),
    (0, 1, 3),
    (0, 2, 2),
    (0, 3, 1),
    (0, 4, 0),
    (1, 0, 3),
    (1, 1, 2),
    (1, 2, 1),
    (1, 3, 0),
    (2, 0, 2),
    (2, 1, 1),
    (2, 2, 0),
    (3, 0, 1),
    (3, 1, 0),
    (4, 0, 0),
]
_CART_4_MOLDEN: list[tuple[int, int, int]] = [
    (4, 0, 0),
    (0, 4, 0),
    (0, 0, 4),
    (3, 1, 0),
    (3, 0, 1),
    (1, 3, 0),
    (0, 3, 1),
    (1, 0, 3),
    (0, 1, 3),
    (2, 2, 0),
    (2, 0, 2),
    (0, 2, 2),
    (2, 1, 1),
    (1, 2, 1),
    (1, 1, 2),
]

GAUSSIAN_CART_ORDER: dict[int, list[tuple[int, int, int]]] = {
    **_CART_012,
    3: _CART_3_GAUSS_MOLDEN,
    4: _CART_4_GAUSS_WFN,
}
MOLDEN_CART_ORDER: dict[int, list[tuple[int, int, int]]] = {
    **_CART_012,
    3: _CART_3_GAUSS_MOLDEN,
    4: _CART_4_MOLDEN,
}

# Standard AIMPAC / WFN / WFX Cartesian primitive types 1..35 (1-based index -> (ix, iy, iz))
_WFN_SEQ = _CART_012[0] + _CART_012[1] + _CART_012[2] + _CART_3_WFN + _CART_4_GAUSS_WFN
WFN_TYPE_TO_IJK: dict[int, tuple[int, int, int]] = {
    idx: ijk for idx, ijk in enumerate(_WFN_SEQ, start=1)
}
IJK_TO_WFN_TYPE: dict[tuple[int, int, int], int] = {v: k for k, v in WFN_TYPE_TO_IJK.items()}


def unit_cart_to_pyscf_scale(ix: int, iy: int, iz: int) -> float:
    """Scale factor converting a unit-normalized Cartesian GTO to librsbint/PySCF Cartesian GTO."""
    ang_l = ix + iy + iz
    if ang_l <= 1:
        return 1.0
    num = double_factorial(2 * ang_l + 1)
    den = (
        FOUR_PI
        * double_factorial(2 * ix - 1)
        * double_factorial(2 * iy - 1)
        * double_factorial(2 * iz - 1)
    )
    return math.sqrt(num / den)


def shell_ao_transform_to_pyscf(
    ang_l: int,
    *,
    is_spherical: bool,
    convention: str,
) -> np.ndarray:
    """Return matrix T(n_pyscf, n_src) such that C_pyscf = T @ C_src (chi_src = T.T @ chi_pyscf)."""
    if convention not in _VALID_CONVENTIONS:
        raise ValueError(f"Unknown AO convention: {convention!r}")
    if not (0 <= ang_l <= 4):
        raise ValueError(f"Unsupported angular momentum l={ang_l} (supported: 0..4)")

    if convention == "pyscf":
        n = nsph_for_l(ang_l) if is_spherical else ncart_for_l(ang_l)
        return np.eye(n, dtype=np.float64)

    if is_spherical:
        src_m = _cca_m_order(ang_l, p_starts_at_0=(convention == "psi4"))
        dst_m = _pyscf_m_order(ang_l)
        neg_set = (
            _ORCA_NEG_M.get(ang_l, frozenset()) if convention == "molden_orca" else frozenset()
        )
        n = len(dst_m)
        tmat = np.zeros((n, n), dtype=np.float64)
        for j_src, m_val in enumerate(src_m):
            tmat[dst_m.index(m_val), j_src] = -1.0 if m_val in neg_set else 1.0
        return tmat

    if convention == "psi4":
        nc = ncart_for_l(ang_l)
        scale = 1.0 if ang_l <= 1 else math.sqrt((2 * ang_l + 1) / FOUR_PI)
        return scale * np.eye(nc, dtype=np.float64)

    dst_ijk = get_cart_exponents(ang_l)
    src_ijk = GAUSSIAN_CART_ORDER[ang_l] if convention == "gaussian" else MOLDEN_CART_ORDER[ang_l]
    n = len(dst_ijk)
    tmat = np.zeros((n, n), dtype=np.float64)
    for j_src, ijk in enumerate(src_ijk):
        tmat[dst_ijk.index(ijk), j_src] = unit_cart_to_pyscf_scale(*ijk)
    return tmat


def build_block_ao_transform(
    shell_ang_mom: np.ndarray,
    shell_is_spherical: np.ndarray,
    convention: str,
) -> np.ndarray:
    """Assemble global block-diagonal matrix T(nao, nao) mapping source AOs -> librsbint AOs."""
    blocks = [
        shell_ao_transform_to_pyscf(
            int(ang_l), is_spherical=bool(int(sph) != 0), convention=convention
        )
        for ang_l, sph in zip(shell_ang_mom, shell_is_spherical, strict=True)
    ]
    nao = sum(b.shape[0] for b in blocks)
    t_full = np.zeros((nao, nao), dtype=np.float64)
    pos = 0
    for blk in blocks:
        n = blk.shape[0]
        t_full[pos : pos + n, pos : pos + n] = blk
        pos += n
    return t_full


def transform_mo_and_dm(
    tmat: np.ndarray,
    *,
    mo_coeff: np.ndarray | None = None,
    dm: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Transform MO coefficients C and AO density matrix D via C' = T @ C, D' = T @ D @ T^T."""
    mo_out = (
        np.ascontiguousarray(tmat @ mo_coeff, dtype=np.float64) if mo_coeff is not None else None
    )
    dm_out = np.ascontiguousarray(tmat @ dm @ tmat.T, dtype=np.float64) if dm is not None else None
    return mo_out, dm_out
