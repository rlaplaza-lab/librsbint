"""Psi4 Wavefunction and direct density-matrix adapter (duck-typed, no hard psi4 import)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._conventions import build_block_ao_transform, transform_mo_and_dm
from ._overlap import (
    audit_wavefunction_data,
    compute_ao_overlap,
    recover_natural_orbitals,
)


def _as_numpy(mat: Any) -> np.ndarray:
    """Convert a psi4.core.Matrix or array-like to contiguous float64 NumPy array."""
    if hasattr(mat, "np"):
        return np.ascontiguousarray(mat.np, dtype=np.float64)
    return np.ascontiguousarray(np.asarray(mat, dtype=np.float64), dtype=np.float64)


def _call_or_attr(obj: Any, name: str) -> Any:
    val = getattr(obj, name)
    return val() if callable(val) else val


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
    """Extract canonical librsbint dicts from a ``psi4.core.Wavefunction`` (or raw DM override).

    Handles Psi4's CCA/libint2 spherical (``0, +1, -1, ...``) and Cartesian AO orderings,
    transforms operators into canonical ``librsbint`` conventions, and audits ``Tr(D S) = N``
    and ``C^T S C = I``.
    """
    mol = wfn.molecule()
    bas = wfn.basisset()

    natom = int(_call_or_attr(mol, "natom"))
    z_int = np.array([round(float(mol.Z(i))) for i in range(natom)], dtype=np.int32)
    z_chg = np.array(
        [float(mol.fZ(i) if hasattr(mol, "fZ") else mol.Z(i)) for i in range(natom)],
        dtype=np.float64,
    )
    if hasattr(mol, "geometry"):
        coords = np.ascontiguousarray(
            np.asarray(mol.geometry(), dtype=np.float64), dtype=np.float64
        )
    else:
        coords = np.empty((natom, 3), dtype=np.float64)
        for i in range(natom):
            xyz = mol.xyz(i)
            coords[i, 0] = float(xyz[0])
            coords[i, 1] = float(xyz[1])
            coords[i, 2] = float(xyz[2])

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
        for p in range(nprim):
            prim_exps.append(float(sh.exp(p)))
            # Use original_coef when available (raw contraction weight normalized by basis_build);
            # fall back to coef(p).
            if hasattr(sh, "original_coef"):
                prim_coeffs.append(float(sh.original_coef(p)))
            else:
                prim_coeffs.append(float(sh.coef(p)))
        shell_prim_offsets.append(len(prim_exps))

    sh_l_arr = np.array(shell_ang_mom, dtype=np.int32)
    sh_sph_arr = np.array(shell_is_sph, dtype=np.int8)
    # Use source is_pure flag so puream=True p-shells (pz, px, py) permute properly while
    # Cartesian p-shells (px, py, pz) remain identity!
    t_mat = build_block_ao_transform(
        sh_l_arr, np.array(shell_is_pure_src, dtype=np.int8), convention="psi4"
    )
    nao = int(t_mat.shape[0])

    basis_dict: dict[str, Any] = {
        "shell_centers": np.array(shell_centers, dtype=np.int32),
        "shell_ang_mom": sh_l_arr,
        "shell_is_spherical": sh_sph_arr,
        "shell_prim_offsets": np.array(shell_prim_offsets, dtype=np.int32),
        "prim_exponents": np.array(prim_exps, dtype=np.float64),
        "prim_coeffs": np.array(prim_coeffs, dtype=np.float64),
        "ao_ordering": "pyscf_cart",
        "spherical_convention": "pyscf_sph",
        "normalization_convention": "raw_unit",
        "nao": nao,
    }
    ovlp = compute_ao_overlap(coords, basis_dict)

    n_alpha = int(_call_or_attr(wfn, "nalpha"))
    n_beta = int(_call_or_attr(wfn, "nbeta"))

    mo_ca: np.ndarray | None = None
    mo_cb: np.ndarray | None = None
    mo_oa: np.ndarray | None = None
    mo_ob: np.ndarray | None = None

    has_explicit_dm = (dm is not None) or (dm_alpha is not None) or (dm_beta is not None)
    if has_explicit_dm:
        if dm_alpha is not None and dm_beta is not None:
            da_src = _as_numpy(dm_alpha)
            db_src = _as_numpy(dm_beta)
            is_restricted = False
        elif dm is not None:
            if isinstance(dm, tuple):
                da_src = _as_numpy(dm[0])
                db_src = _as_numpy(dm[1])
                is_restricted = False
            else:
                dm_arr = _as_numpy(dm)
                if dm_arr.ndim == 3 and dm_arr.shape[0] == 2:
                    da_src, db_src = dm_arr[0], dm_arr[1]
                    is_restricted = False
                elif dm_arr.ndim == 2:
                    da_src = 0.5 * dm_arr
                    db_src = da_src.copy()
                    is_restricted = n_alpha == n_beta
                else:
                    raise ValueError(f"Unsupported Psi4 density matrix shape: {dm_arr.shape}")
        else:
            raise ValueError("Provide both dm_alpha and dm_beta, or a single dm")

        _, dm_a_opt = transform_mo_and_dm(t_mat, dm=da_src)
        _, dm_b_opt = transform_mo_and_dm(t_mat, dm=db_src)
        assert dm_a_opt is not None and dm_b_opt is not None
        dm_a, dm_b = dm_a_opt, dm_b_opt
        n_alpha_f = float(np.einsum("ij,ij->", dm_a, ovlp))
        n_beta_f = float(np.einsum("ij,ij->", dm_b, ovlp))

        if derive_natural_orbitals:
            ca_no, oa_no, idemp_a, _ = recover_natural_orbitals(ovlp, dm_a)
            if is_restricted:
                cb_no, ob_no, idemp_b = ca_no.copy(), oa_no.copy(), idemp_a
            else:
                cb_no, ob_no, idemp_b, _ = recover_natural_orbitals(ovlp, dm_b)
            if (idemp_a and idemp_b) or allow_non_idempotent_mos:
                mo_ca, mo_oa = ca_no, oa_no
                mo_cb, mo_ob = cb_no, ob_no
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
        n_alpha_f = float(n_alpha)
        n_beta_f = float(n_beta)

        if hasattr(wfn, "Ca") and wfn.Ca() is not None:
            ca_src = _as_numpy(wfn.Ca())
            mo_ca, _ = transform_mo_and_dm(t_mat, mo_coeff=ca_src)
            assert mo_ca is not None
            nmo_a = mo_ca.shape[1]
            mo_oa = np.zeros(nmo_a, dtype=np.float64)
            mo_oa[:n_alpha] = 1.0
            if is_restricted:
                mo_cb = mo_ca.copy()
                mo_ob = mo_oa.copy()
            elif hasattr(wfn, "Cb") and wfn.Cb() is not None:
                cb_src = _as_numpy(wfn.Cb())
                mo_cb, _ = transform_mo_and_dm(t_mat, mo_coeff=cb_src)
                assert mo_cb is not None
                nmo_b = mo_cb.shape[1]
                mo_ob = np.zeros(nmo_b, dtype=np.float64)
                mo_ob[:n_beta] = 1.0

    ref_e = float(_call_or_attr(wfn, "energy")) if hasattr(wfn, "energy") else float("nan")
    wfn_name = str(_call_or_attr(wfn, "name")) if hasattr(wfn, "name") else "psi4"

    data: dict[str, Any] = {
        "system": {
            "atomic_numbers": z_int,
            "nuclear_charges": z_chg,
            "coords_bohr": coords,
            "net_charge": net_charge,
            "spin_mult": spin_mult,
            "nuclear_repulsion": vnn,
            "method": wfn_name.lower(),
            "reference_e_total": ref_e,
            "reference_e_xc": float("nan"),
        },
        "basis": basis_dict,
        "electronic": {
            "overlap": ovlp,
            "dm_alpha": dm_a,
            "dm_beta": dm_b,
            "mo_coeff_alpha": mo_ca,
            "mo_coeff_beta": mo_cb,
            "mo_occ_alpha": mo_oa,
            "mo_occ_beta": mo_ob,
            "n_alpha": n_alpha_f,
            "n_beta": n_beta_f,
            "is_restricted": is_restricted,
            "is_complex": False,
            "method": wfn_name.lower(),
            "functional_id": "",
        },
        "metadata": {"source_format": "psi4"},
    }
    audit_wavefunction_data(data, tol_tr=tol_audit, tol_ortho=tol_audit)
    return data
