"""PySCF-PBC adapter (0D/1D/2D slab/3D solid, Gamma & multi-k, RHF/RKS/UHF/UKS/KRHF/KRKS/KUHF)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..._common import build_basis_dict


def _extract_cell_shells(cell: Any) -> dict[str, Any]:
    """Extract canonical segmented Gaussian basis dictionary from a PySCF-PBC Cell."""
    from pyscf import gto

    shell_centers: list[int] = []
    shell_ang_mom: list[int] = []
    shell_is_sph: list[int] = []
    shell_prim_offsets: list[int] = [0]
    prim_exps: list[float] = []
    prim_coeffs: list[float] = []

    is_sph = 0 if cell.cart else 1
    for ish in range(cell.nbas):
        atom_id = int(cell.bas_atom(ish))
        ang_l = int(cell.bas_angular(ish))
        exps = np.asarray(cell.bas_exp(ish), dtype=np.float64)
        nprim = int(cell.bas_nprim(ish))
        nctr = int(cell.bas_nctr(ish))
        ptr_c = int(cell._bas[ish, gto.PTR_COEFF])
        c_env = np.asarray(cell._env[ptr_c : ptr_c + nprim * nctr], dtype=np.float64).reshape(
            nctr, nprim
        )
        for ictr in range(nctr):
            shell_centers.append(atom_id)
            shell_ang_mom.append(ang_l)
            shell_is_sph.append(is_sph)
            prim_exps.extend(exps.tolist())
            prim_coeffs.extend(c_env[ictr].tolist())
            shell_prim_offsets.append(len(prim_exps))

    return build_basis_dict(
        shell_centers=shell_centers,
        shell_ang_mom=shell_ang_mom,
        shell_is_spherical=shell_is_sph,
        shell_prim_offsets=shell_prim_offsets,
        prim_exponents=prim_exps,
        prim_coeffs=prim_coeffs,
        nao=int(cell.nao),
        normalization_convention="pyscf_radial",
    )


def _stack_k_mats(mats: Any, nk: int, nao: int) -> np.ndarray:
    arr = np.asarray(mats, dtype=np.complex128)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.shape[0] != nk or arr.shape[1] != nao:
        raise ValueError(f"Expected shape ({nk}, {nao}, *), got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.complex128)


def _stack_k_vecs(vecs: Any, nk: int) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[0] != nk:
        raise ValueError(f"Expected leading k-dimension {nk}, got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def extract_pyscf_pbc_data(
    cell: Any,
    mf: Any,
    *,
    pbc: tuple[bool, bool, bool] | None = None,
) -> dict[str, Any]:
    """Extract canonical PBC system, Gaussian basis, and Bloch k-point data from PySCF-PBC."""
    from pyscf import gto

    natom = int(cell.natm)
    z_int = np.array([gto.charge(cell.atom_pure_symbol(i)) for i in range(natom)], dtype=np.int32)
    z_chg = np.array([float(cell.atom_charge(i)) for i in range(natom)], dtype=np.float64)
    coords = np.ascontiguousarray(cell.atom_coords(unit="Bohr"), dtype=np.float64)
    lattice = np.ascontiguousarray(cell.lattice_vectors(), dtype=np.float64)

    dim = int(getattr(cell, "dimension", 3))
    if pbc is None:
        pbc_flags = (dim >= 1, dim >= 2, dim >= 3)
    else:
        pbc_flags = (bool(pbc[0]), bool(pbc[1]), bool(pbc[2]))

    bas_dict = _extract_cell_shells(cell)
    nao = int(cell.nao)

    # Extract k-points and weights (handles single-k RHF/UHF and multi-k KRHF/KUHF + KPoints)
    is_kscf = hasattr(mf, "kpts") and (
        hasattr(mf.kpts, "kpts_ibz") or type(mf).__name__.upper().startswith("K")
    )
    if is_kscf:
        raw_kpts = mf.kpts
        if hasattr(raw_kpts, "kpts_ibz") and hasattr(raw_kpts, "weights_ibz"):
            n_bz = len(getattr(raw_kpts, "kpts", raw_kpts.kpts_ibz))
            n_ibz = len(raw_kpts.kpts_ibz)
            if n_ibz < n_bz:
                raise ValueError(
                    "PySCF KPoints IBZ-reduced wavefunctions (n_ibz < n_bz) cannot be passed "
                    "directly to full-BZ Bloch integration; pass an unfolded full-BZ k-mesh "
                    "(e.g. cell.make_kpts([...]) without space_group_symmetry=True)."
                )
            kpts_cart = np.ascontiguousarray(raw_kpts.kpts_ibz, dtype=np.float64)
            k_weights = np.ascontiguousarray(raw_kpts.weights_ibz, dtype=np.float64)
        else:
            kpts_cart = np.ascontiguousarray(raw_kpts, dtype=np.float64).reshape(-1, 3)
            k_weights = np.full(kpts_cart.shape[0], 1.0 / kpts_cart.shape[0], dtype=np.float64)
    else:
        kpt = np.asarray(getattr(mf, "kpt", np.zeros(3)), dtype=np.float64).reshape(1, 3)
        kpts_cart = np.ascontiguousarray(kpt, dtype=np.float64)
        k_weights = np.ones(1, dtype=np.float64)

    nk = int(kpts_cart.shape[0])
    k_weights = np.ascontiguousarray(k_weights / np.sum(k_weights), dtype=np.float64)

    ovlp_raw = cell.pbc_intor("int1e_ovlp", kpts=kpts_cart)
    ovlp_k = _stack_k_mats(ovlp_raw, nk, nao)

    dm_raw = mf.make_rdm1()
    mo_c = mf.mo_coeff
    mo_o = mf.mo_occ

    # Detect spin-unrestricted vs restricted
    if is_kscf:
        is_unrestricted = (
            isinstance(dm_raw, tuple)
            or (isinstance(dm_raw, np.ndarray) and dm_raw.ndim == 4 and dm_raw.shape[0] == 2)
            or (
                isinstance(mo_o, (tuple, list))
                and len(mo_o) == 2
                and isinstance(mo_o[0], (tuple, list, np.ndarray))
                and np.asarray(mo_o).ndim == 3
            )
        )
    else:
        is_unrestricted = isinstance(dm_raw, tuple) or (
            isinstance(dm_raw, np.ndarray) and dm_raw.ndim == 3 and dm_raw.shape[0] == 2
        )

    if is_unrestricted:
        dm_k_a = _stack_k_mats(dm_raw[0], nk, nao)
        dm_k_b = _stack_k_mats(dm_raw[1], nk, nao)
        is_restricted = False
        if isinstance(mo_c, tuple) or (
            isinstance(mo_c, np.ndarray) and mo_c.ndim == (4 if is_kscf else 3)
        ):
            mo_k_a = _stack_k_mats(mo_c[0], nk, nao)
            mo_k_b = _stack_k_mats(mo_c[1], nk, nao)
            occ_k_a = _stack_k_vecs(mo_o[0], nk)
            occ_k_b = _stack_k_vecs(mo_o[1], nk)
        else:
            # ROHF/KROHF: shared spatial orbitals, split occupations
            mo_k_a = _stack_k_mats(mo_c, nk, nao)
            mo_k_b = mo_k_a.copy()
            occ_tot = _stack_k_vecs(mo_o, nk)
            occ_k_a = np.ascontiguousarray(np.minimum(1.0, occ_tot), dtype=np.float64)
            occ_k_b = np.ascontiguousarray(np.maximum(0.0, occ_tot - 1.0), dtype=np.float64)
    else:
        dm_tot = _stack_k_mats(dm_raw, nk, nao)
        dm_k_a = np.ascontiguousarray(0.5 * dm_tot, dtype=np.complex128)
        dm_k_b = dm_k_a.copy()
        is_restricted = True
        mo_k_a = _stack_k_mats(mo_c, nk, nao)
        mo_k_b = mo_k_a.copy()
        occ_k_a = np.ascontiguousarray(0.5 * _stack_k_vecs(mo_o, nk), dtype=np.float64)
        occ_k_b = occ_k_a.copy()

    # Exact spin electron counts via k-weighted trace (handles smearing & ECPs)
    n_alpha = float(np.sum(k_weights[:, None, None] * np.real(dm_k_a * np.swapaxes(ovlp_k, 1, 2))))
    n_beta = float(np.sum(k_weights[:, None, None] * np.real(dm_k_b * np.swapaxes(ovlp_k, 1, 2))))

    return {
        "system": {
            "atomic_numbers": z_int,
            "nuclear_charges": z_chg,
            "coords_bohr": coords,
            "lattice_bohr": lattice,
            "pbc": pbc_flags,
            "net_charge": float(cell.charge),
            "spin_mult": int(cell.spin + 1),
            "nuclear_repulsion": float(cell.energy_nuc()),
            "method": type(mf).__name__.lower(),
            "reference_e_total": float(getattr(mf, "e_tot", float("nan"))),
            "reference_e_xc": float("nan"),
        },
        "basis": bas_dict,
        "electronic": {
            "kpts_cart": kpts_cart,
            "k_weights": k_weights,
            "overlap_k": ovlp_k,
            "dm_k_alpha": dm_k_a,
            "dm_k_beta": dm_k_b,
            "mo_k_alpha": mo_k_a,
            "mo_k_beta": mo_k_b,
            "mo_occ_k_alpha": occ_k_a,
            "mo_occ_k_beta": occ_k_b,
            "n_alpha": n_alpha,
            "n_beta": n_beta,
            "is_restricted": is_restricted,
            "is_complex": True,
            "method": type(mf).__name__.lower(),
            "functional_id": str(getattr(mf, "xc", "")),
        },
        "metadata": {
            "source_format": "pyscf_pbc",
            "dimension": dim,
            "exxdiv": str(getattr(mf, "exxdiv", "ewald")),
            "nk": nk,
        },
    }
