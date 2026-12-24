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

# ---------------------------------------------------------------------------
# Spherical harmonic permutations: source order -> PySCF/librsbint order
# Given source AO vector chi_src, chi_src[idx] = sign * chi_pyscf[k]
# Equivalently, C_pyscf = T @ C_src where chi_src = T.T @ chi_pyscf.
# ---------------------------------------------------------------------------

# Psi4 pure spherical order (libint2 CCA): ALL l >= 1 start at m = 0 (including p: pz, px, py!)
_PSI4_SPH_M_ORDER: dict[int, list[int]] = {
    0: [0],
    1: [0, 1, -1],  # pz, px, py
    2: [0, 1, -1, 2, -2],
    3: [0, 1, -1, 2, -2, 3, -3],
    4: [0, 1, -1, 2, -2, 3, -3, 4, -4],
}

# Gaussian / Molden pure spherical order: p is [px, py, pz]; l >= 2 is [0, +1, -1, +2, -2, ...]
_CCA_SPH_M_ORDER: dict[int, list[int]] = {
    0: [0],
    1: [1, -1, 0],  # px, py, pz
    2: [0, 1, -1, 2, -2],
    3: [0, 1, -1, 2, -2, 3, -3],
    4: [0, 1, -1, 2, -2, 3, -3, 4, -4],
}

# ORCA spherical order (ORCA Molden & ORCA internal):
#   l=1: [pz, px, py] (m = 0, +1, -1) in ORCA internal; Molden uses [px, py, pz]
#   l=2..4: [0, +1, -1, +2, -2, ...] with phase flips on f_{+-3}, g_{+-3}, g_{+-4}
_ORCA_SPH_PHASES: dict[int, dict[int, float]] = {
    0: {0: 1.0},
    1: {1: 1.0, -1: 1.0, 0: 1.0},
    2: {0: 1.0, 1: 1.0, -1: 1.0, 2: 1.0, -2: 1.0},
    3: {0: 1.0, 1: 1.0, -1: 1.0, 2: 1.0, -2: 1.0, 3: -1.0, -3: -1.0},
    4: {0: 1.0, 1: 1.0, -1: 1.0, 2: 1.0, -2: 1.0, 3: -1.0, -3: -1.0, 4: -1.0, -4: -1.0},
}

_PYSCF_SPH_M_ORDER: dict[int, list[int]] = {
    0: [0],
    1: [1, -1, 0],  # px, py, pz
    2: [-2, -1, 0, 1, 2],
    3: [-3, -2, -1, 0, 1, 2, 3],
    4: [-4, -3, -2, -1, 0, 1, 2, 3, 4],
}


# ---------------------------------------------------------------------------
# Cartesian AO orderings (list of (ix, iy, iz) tuples in each format's order)
# ---------------------------------------------------------------------------

# Standard AIMPAC / WFN / WFX Cartesian primitive types 1..35 (1-based index -> (ix, iy, iz))
WFN_TYPE_TO_IJK: dict[int, tuple[int, int, int]] = {
    # s (1)
    1: (0, 0, 0),
    # p (2..4)
    2: (1, 0, 0),
    3: (0, 1, 0),
    4: (0, 0, 1),
    # d (5..10): xx, yy, zz, xy, xz, yz
    5: (2, 0, 0),
    6: (0, 2, 0),
    7: (0, 0, 2),
    8: (1, 1, 0),
    9: (1, 0, 1),
    10: (0, 1, 1),
    # f (11..20): xxx, yyy, zzz, xxy, xxz, yyz, xyy, xzz, yzz, xyz
    11: (3, 0, 0),
    12: (0, 3, 0),
    13: (0, 0, 3),
    14: (2, 1, 0),
    15: (2, 0, 1),
    16: (0, 2, 1),
    17: (1, 2, 0),
    18: (1, 0, 2),
    19: (0, 1, 2),
    20: (1, 1, 1),
    # g (21..35): AIMPAC/WFX standard order
    21: (0, 0, 4),
    22: (0, 1, 3),
    23: (0, 2, 2),
    24: (0, 3, 1),
    25: (0, 4, 0),
    26: (1, 0, 3),
    27: (1, 1, 2),
    28: (1, 2, 1),
    29: (1, 3, 0),
    30: (2, 0, 2),
    31: (2, 1, 1),
    32: (2, 2, 0),
    33: (3, 0, 1),
    34: (3, 1, 0),
    35: (4, 0, 0),
}
IJK_TO_WFN_TYPE: dict[tuple[int, int, int], int] = {v: k for k, v in WFN_TYPE_TO_IJK.items()}

# Gaussian .fchk Cartesian ordering
GAUSSIAN_CART_ORDER: dict[int, list[tuple[int, int, int]]] = {
    0: [(0, 0, 0)],
    1: [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    2: [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)],
    3: [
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
    ],
    4: [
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
    ],
}

# Molden Cartesian ordering (matches Molden specification: 6D, 10F, 15G)
MOLDEN_CART_ORDER: dict[int, list[tuple[int, int, int]]] = {
    0: [(0, 0, 0)],
    1: [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    2: [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)],
    3: [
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
    ],
    4: [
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
    ],
}


def unit_cart_to_pyscf_scale(ix: int, iy: int, iz: int) -> float:
    """Scale factor converting a unit-normalized Cartesian GTO to librsbint/PySCF Cartesian GTO.

    For l <= 1, librsbint Cartesian GTOs are already unit-normalized (scale = 1.0).
    For l >= 2, chi_unit(r) = scale * chi_pyscf(r) where:
      scale = sqrt((2l+1)!! / (4*pi * (2i-1)!! * (2j-1)!! * (2k-1)!!)).
    """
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
    """Return matrix T(n_pyscf, n_src) such that C_pyscf = T @ C_src (chi_src = T.T @ chi_pyscf).

    Supported conventions:
      - ``"pyscf"``: identity
      - ``"gaussian"``: Gaussian .fchk (5D/7F/9G or 6D/10F/15G unit-normalized)
      - ``"psi4"``: Psi4 / libint2 CCA (5D/7F/9G or lexicographic Cartesian unit-normalized)
      - ``"molden"``: standard / PySCF Molden (5D/7F/9G or Molden 6D/10F/15G unit-normalized)
      - ``"molden_orca"``: ORCA Molden (5D/7F/9G with ORCA f/g phase signs)
    """
    if convention == "pyscf":
        n = nsph_for_l(ang_l) if is_spherical else ncart_for_l(ang_l)
        return np.eye(n, dtype=np.float64)

    if is_spherical:
        src_m = _PSI4_SPH_M_ORDER[ang_l] if convention == "psi4" else _CCA_SPH_M_ORDER[ang_l]
        dst_m = _PYSCF_SPH_M_ORDER[ang_l]
        phases = (
            _ORCA_SPH_PHASES[ang_l] if convention == "molden_orca" else dict.fromkeys(src_m, 1.0)
        )
        n = len(dst_m)
        tmat = np.zeros((n, n), dtype=np.float64)
        for j_src, m_val in enumerate(src_m):
            i_dst = dst_m.index(m_val)
            tmat[i_dst, j_src] = phases[m_val]
        return tmat

    # Cartesian shell
    dst_ijk = get_cart_exponents(ang_l)
    if convention == "psi4":
        # Psi4/libint2 Cartesian shells use lexicographic (ix, iy, iz) with uniform shell
        # factor sqrt((2l+1)/(4*pi)) for l >= 2 (dxx=1, dxy=1/3, etc.) and 1.0 for l <= 1.
        nc = ncart_for_l(ang_l)
        scale = 1.0 if ang_l <= 1 else math.sqrt((2 * ang_l + 1) / FOUR_PI)
        return scale * np.eye(nc, dtype=np.float64)
    if convention == "gaussian":
        src_ijk = GAUSSIAN_CART_ORDER[ang_l]
    elif convention in ("molden", "molden_orca"):
        src_ijk = MOLDEN_CART_ORDER[ang_l]
    else:
        raise ValueError(f"Unknown AO convention: {convention!r}")

    n = len(dst_ijk)
    tmat = np.zeros((n, n), dtype=np.float64)
    for j_src, ijk in enumerate(src_ijk):
        i_dst = dst_ijk.index(ijk)
        tmat[i_dst, j_src] = unit_cart_to_pyscf_scale(*ijk)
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
    """Transform MO coefficients C and AO density matrix D via C' = T @ C, D' = T @ D @ T^T.

    Invariant preserved:
      phi_i(r) = chi_src(r)^T C_src = (T^T chi_dst)^T C_src = chi_dst^T (T C_src)
      rho(r)   = chi_src(r)^T D_src chi_src(r) = chi_dst^T (T D_src T^T) chi_dst
    """
    mo_out = (
        np.ascontiguousarray(tmat @ mo_coeff, dtype=np.float64) if mo_coeff is not None else None
    )
    dm_out = np.ascontiguousarray(tmat @ dm @ tmat.T, dtype=np.float64) if dm is not None else None
    return mo_out, dm_out
