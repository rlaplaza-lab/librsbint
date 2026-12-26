"""Gaussian formatted checkpoint (.fchk) reader and writer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .._common import (
    assemble_wavefunction_data,
    build_basis_dict,
    compute_vnn,
    dm_from_mo,
    maybe_recover_natural_orbitals,
    resolve_norm_mode,
)
from ._conventions import build_block_ao_transform, transform_mo_and_dm
from ._overlap import (
    audit_wavefunction_data,
    compute_ao_overlap,
    gto_radial_norm,
    ncart_for_l,
    nsph_for_l,
    shell_radial_norm,
)


def _unpack_lower_tri(vec: np.ndarray, n: int) -> np.ndarray:
    """Unpack Gaussian lower-triangular packed symmetric matrix (length n*(n+1)//2)."""
    expected = (n * (n + 1)) // 2
    if vec.size != expected:
        raise ValueError(f"Lower-triangular array length {vec.size} != expected {expected}")
    mat = np.zeros((n, n), dtype=np.float64)
    ii, jj = np.tril_indices(n)
    mat[ii, jj] = vec
    mat[jj, ii] = vec
    return mat


def _pack_lower_tri(mat: np.ndarray) -> np.ndarray:
    ii, jj = np.tril_indices(mat.shape[0])
    return np.ascontiguousarray(mat[ii, jj], dtype=np.float64)


def _invert_monomial(t_mat: np.ndarray) -> np.ndarray:
    """Exact O(nao^2) inverse of a monomial (scaled permutation) AO transformation matrix."""
    nz = t_mat != 0.0
    inv = np.zeros_like(t_mat)
    inv[nz] = 1.0 / t_mat[nz]
    return np.ascontiguousarray(inv.T, dtype=np.float64)


def _parse_fchk_sections(path: str | Path) -> dict[str, Any]:
    """Parse Gaussian .fchk scalar and array key-value sections."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 3:
        raise ValueError(f"Invalid or empty FCHK file: {path}")

    sections: dict[str, Any] = {}
    idx = 2
    n_lines = len(lines)

    while idx < n_lines:
        line = lines[idx]
        idx += 1
        if len(line) < 44:
            continue
        label = line[:40].strip()
        rest = line[40:].split()
        if not label or not rest:
            continue
        dtype = rest[0]
        if len(rest) >= 3 and rest[1] == "N=":
            count = int(rest[2])
            if dtype in ("I", "R"):
                vals: list[str] = []
                while len(vals) < count and idx < n_lines:
                    vals.extend(lines[idx].split())
                    idx += 1
                if len(vals) != count:
                    raise ValueError(
                        f"FCHK section {label!r}: expected {count} entries, got {len(vals)}"
                    )
                sections[label] = np.array(
                    [int(v) for v in vals] if dtype == "I" else [float(v) for v in vals],
                    dtype=np.int64 if dtype == "I" else np.float64,
                )
            else:
                # Gaussian fixed-width line counts: C=5/line (A12), H=9/line (A8), L=72/line (A1)
                per_line = {"C": 5, "H": 9, "L": 72}.get(dtype, 5)
                idx += math.ceil(count / per_line)
        elif len(rest) >= 2:
            if dtype == "I":
                sections[label] = int(rest[1])
            elif dtype == "R":
                sections[label] = float(rest[1])
            else:
                sections[label] = " ".join(rest[1:])

    return sections


def read_fchk(
    path: str | Path,
    *,
    density: str = "auto",
    derive_natural_orbitals: bool = True,
    allow_non_idempotent_mos: bool = False,
    tol_audit: float = 1e-4,
) -> dict[str, Any]:
    """Read a Gaussian ``.fchk`` file into a validated canonical librsbint dict."""
    sec = _parse_fchk_sections(path)

    def _req(key: str) -> Any:
        if key not in sec:
            raise ValueError(f"Missing required FCHK section {key!r} in {path}")
        return sec[key]

    natom = int(_req("Number of atoms"))
    net_charge = float(sec.get("Charge", 0))
    spin_mult = int(sec.get("Multiplicity", 1))
    n_alpha = int(_req("Number of alpha electrons"))
    n_beta = int(_req("Number of beta electrons"))

    z_int = np.asarray(_req("Atomic numbers"), dtype=np.int32)
    z_chg = np.asarray(sec.get("Nuclear charges", z_int.astype(np.float64)), dtype=np.float64)
    coords = np.asarray(_req("Current cartesian coordinates"), dtype=np.float64).reshape(natom, 3)

    raw_shell_types = np.asarray(_req("Shell types"), dtype=np.int32)
    raw_nprim = np.asarray(_req("Number of primitives per shell"), dtype=np.int32)
    raw_shell_map = np.asarray(_req("Shell to atom map"), dtype=np.int32)
    raw_exps = np.asarray(_req("Primitive exponents"), dtype=np.float64)
    raw_c = np.asarray(_req("Contraction coefficients"), dtype=np.float64)
    raw_cp = sec.get("P(S=P) Contraction coefficients")

    shell_centers: list[int] = []
    shell_ang_mom: list[int] = []
    shell_is_sph: list[int] = []
    shell_prim_offsets: list[int] = [0]
    prim_exps: list[float] = []
    prim_coeffs: list[float] = []

    p_cursor = 0
    for s_idx in range(int(raw_shell_types.size)):
        st = int(raw_shell_types[s_idx])
        np_s = int(raw_nprim[s_idx])
        atom_0 = int(raw_shell_map[s_idx]) - 1
        exps_s = raw_exps[p_cursor : p_cursor + np_s]
        c_s = raw_c[p_cursor : p_cursor + np_s]

        if st == -1:
            if raw_cp is None:
                raise ValueError(
                    "FCHK contains SP shell (-1) without P(S=P) Contraction coefficients"
                )
            cp_s = np.asarray(raw_cp, dtype=np.float64)[p_cursor : p_cursor + np_s]
            for ang_l, coeffs_l in ((0, c_s), (1, cp_s)):
                shell_centers.append(atom_0)
                shell_ang_mom.append(ang_l)
                shell_is_sph.append(1)
                prim_exps.extend(exps_s.tolist())
                prim_coeffs.extend(coeffs_l.tolist())
                shell_prim_offsets.append(len(prim_exps))
        else:
            ang_l = abs(st)
            if ang_l > 4:
                raise ValueError(f"Unsupported Gaussian shell angular momentum l={ang_l} (max 4)")
            shell_centers.append(atom_0)
            shell_ang_mom.append(ang_l)
            shell_is_sph.append(1 if (st < 0 or ang_l <= 1) else 0)
            prim_exps.extend(exps_s.tolist())
            prim_coeffs.extend(c_s.tolist())
            shell_prim_offsets.append(len(prim_exps))

        p_cursor += np_s

    sh_l_arr = np.array(shell_ang_mom, dtype=np.int32)
    sh_sph_arr = np.array(shell_is_sph, dtype=np.int8)
    t_mat = build_block_ao_transform(sh_l_arr, sh_sph_arr, convention="gaussian")
    nao = int(t_mat.shape[0])

    basis_dict = build_basis_dict(
        shell_centers=shell_centers,
        shell_ang_mom=sh_l_arr,
        shell_is_spherical=sh_sph_arr,
        shell_prim_offsets=shell_prim_offsets,
        prim_exponents=prim_exps,
        prim_coeffs=prim_coeffs,
        nao=nao,
        normalization_convention="raw_unit",
    )
    ovlp = compute_ao_overlap(coords, basis_dict)

    has_mo_a = "Alpha MO coefficients" in sec
    has_mo_b = "Beta MO coefficients" in sec
    dens_key = density.lower()

    mo_ca: np.ndarray | None = None
    mo_cb: np.ndarray | None = None
    mo_oa: np.ndarray | None = None
    mo_ob: np.ndarray | None = None

    use_mos = (dens_key == "mo") or (dens_key == "auto" and has_mo_a)
    if use_mos:
        if not has_mo_a:
            raise ValueError(f"FCHK file {path} has no 'Alpha MO coefficients' section")
        raw_ca = np.asarray(sec["Alpha MO coefficients"], dtype=np.float64)
        nmo = int(raw_ca.size // nao)
        if nmo * nao != raw_ca.size:
            raise ValueError(f"Alpha MO coefficients size {raw_ca.size} not divisible by nao={nao}")
        mo_ca, _ = transform_mo_and_dm(t_mat, mo_coeff=raw_ca.reshape(nmo, nao).T)
        assert mo_ca is not None
        mo_oa = np.zeros(nmo, dtype=np.float64)
        mo_oa[:n_alpha] = 1.0
        dm_a = dm_from_mo(mo_ca, mo_oa)

        if has_mo_b:
            raw_cb = np.asarray(sec["Beta MO coefficients"], dtype=np.float64)
            nmo_b = int(raw_cb.size // nao)
            if nmo_b * nao != raw_cb.size:
                raise ValueError(
                    f"Beta MO coefficients size {raw_cb.size} not divisible by nao={nao}"
                )
            mo_cb, _ = transform_mo_and_dm(t_mat, mo_coeff=raw_cb.reshape(nmo_b, nao).T)
            assert mo_cb is not None
            mo_ob = np.zeros(nmo_b, dtype=np.float64)
            mo_ob[:n_beta] = 1.0
            dm_b = dm_from_mo(mo_cb, mo_ob)
            is_restricted = False
        elif n_alpha == n_beta:
            mo_cb = mo_ca.copy()
            mo_ob = mo_oa.copy()
            dm_b = dm_a.copy()
            is_restricted = True
        else:
            mo_cb = mo_ca.copy()
            mo_ob = np.zeros(nmo, dtype=np.float64)
            mo_ob[:n_beta] = 1.0
            dm_b = dm_from_mo(mo_cb, mo_ob)
            is_restricted = False
    else:
        tag = "SCF" if dens_key == "auto" else dens_key.upper()
        tot_key = f"Total {tag} Density"
        spin_key = f"Spin {tag} Density"
        if tot_key not in sec:
            raise ValueError(f"FCHK file {path} does not contain section {tot_key!r}")
        p_tot_src = _unpack_lower_tri(np.asarray(sec[tot_key], dtype=np.float64), nao)
        if spin_key in sec:
            p_spin_src = _unpack_lower_tri(np.asarray(sec[spin_key], dtype=np.float64), nao)
            da_src = 0.5 * (p_tot_src + p_spin_src)
            db_src = 0.5 * (p_tot_src - p_spin_src)
            is_restricted = False
        else:
            da_src = 0.5 * p_tot_src
            db_src = da_src.copy()
            is_restricted = n_alpha == n_beta

        _, dm_a_opt = transform_mo_and_dm(t_mat, dm=da_src)
        _, dm_b_opt = transform_mo_and_dm(t_mat, dm=db_src)
        assert dm_a_opt is not None and dm_b_opt is not None
        dm_a, dm_b = dm_a_opt, dm_b_opt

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
        nuclear_repulsion=compute_vnn(z_chg, coords),
        basis=basis_dict,
        overlap=ovlp,
        dm_alpha=dm_a,
        dm_beta=dm_b,
        mo_coeff_alpha=mo_ca,
        mo_coeff_beta=mo_cb,
        mo_occ_alpha=mo_oa,
        mo_occ_beta=mo_ob,
        n_alpha=float(n_alpha),
        n_beta=float(n_beta),
        is_restricted=is_restricted,
        method=f"fchk:{dens_key}",
        source_format="fchk",
        reference_e_total=float(sec.get("Total Energy", sec.get("SCF Energy", float("nan")))),
        metadata={"density": dens_key},
    )
    audit_wavefunction_data(data, tol_tr=tol_audit, tol_ortho=tol_audit)
    return data


def _fmt_fchk_int_block(label: str, vals: np.ndarray) -> list[str]:
    arr = np.asarray(vals, dtype=np.int64).ravel()
    out = [f"{label:<40s}   I   N={arr.size:12d}"]
    for i in range(0, arr.size, 6):
        out.append("".join(f"{int(v):12d}" for v in arr[i : i + 6]))
    return out


def _fmt_fchk_real_block(label: str, vals: np.ndarray) -> list[str]:
    arr = np.asarray(vals, dtype=np.float64).ravel()
    out = [f"{label:<40s}   R   N={arr.size:12d}"]
    for i in range(0, arr.size, 5):
        out.append("".join(f"{float(v):16.8E}" for v in arr[i : i + 5]))
    return out


def write_fchk(path: str | Path, data: dict[str, Any], title: str = "librsbint FCHK") -> Path:
    """Write a canonical librsbint dict to Gaussian ``.fchk`` format."""
    sys_d = data["system"]
    bas = data["basis"]
    el = data["electronic"]

    z_int = np.asarray(sys_d["atomic_numbers"], dtype=np.int32)
    z_chg = np.asarray(sys_d["nuclear_charges"], dtype=np.float64)
    coords = np.asarray(sys_d["coords_bohr"], dtype=np.float64)
    natom = int(z_int.size)

    centers = np.asarray(bas["shell_centers"], dtype=np.int32)
    ang_moms = np.asarray(bas["shell_ang_mom"], dtype=np.int32)
    is_sph = np.asarray(bas["shell_is_spherical"], dtype=np.int32)
    offsets = np.asarray(bas["shell_prim_offsets"], dtype=np.int32)
    prim_exps = np.asarray(bas["prim_exponents"], dtype=np.float64)
    prim_coeffs = np.asarray(bas["prim_coeffs"], dtype=np.float64)
    norm_mode = resolve_norm_mode(bas)

    shell_types = np.array(
        [
            (-int(ang_l) if (int(sph) != 0 and int(ang_l) >= 2) else int(ang_l))
            for ang_l, sph in zip(ang_moms, is_sph, strict=True)
        ],
        dtype=np.int32,
    )
    nprim_per_shell = np.diff(offsets).astype(np.int32)
    shell_to_atom = centers + 1

    # Convert rad_coeffs back to raw contraction weights and capture any non-unit shell radial
    # norm (e.g., uncontracted .wfn shells) so C and D remain exact after raw_unit renormalization.
    raw_c = prim_coeffs.copy()
    nao = int(bas["nao"])
    ao_rad_scale = np.ones(nao, dtype=np.float64)
    if norm_mode == 0:
        ao_pos = 0
        for s in range(int(centers.size)):
            ang_l = int(ang_moms[s])
            p0, p1 = int(offsets[s]), int(offsets[s + 1])
            s_norm = shell_radial_norm(ang_l, prim_exps[p0:p1], prim_coeffs[p0:p1])
            nao_s = nsph_for_l(ang_l) if int(is_sph[s]) != 0 else ncart_for_l(ang_l)
            ao_rad_scale[ao_pos : ao_pos + nao_s] = s_norm
            ao_pos += nao_s
            for p in range(p0, p1):
                raw_c[p] = prim_coeffs[p] / (s_norm * gto_radial_norm(ang_l, float(prim_exps[p])))

    t_inv = _invert_monomial(build_block_ao_transform(ang_moms, is_sph, convention="gaussian"))
    t_inv_scaled = t_inv * ao_rad_scale[None, :]

    n_alpha = round(float(el["n_alpha"]))
    n_beta = round(float(el["n_beta"]))
    is_rest = bool(el.get("is_restricted", False))

    lines: list[str] = [
        title,
        f"SP        {'RHF' if is_rest else 'UHF':<30s}          librsbint",
        f"{'Number of atoms':<40s}   I     {natom:12d}",
        f"{'Charge':<40s}   I     {round(float(sys_d['net_charge'])):12d}",
        f"{'Multiplicity':<40s}   I     {int(sys_d['spin_mult']):12d}",
        f"{'Number of electrons':<40s}   I     {n_alpha + n_beta:12d}",
        f"{'Number of alpha electrons':<40s}   I     {n_alpha:12d}",
        f"{'Number of beta electrons':<40s}   I     {n_beta:12d}",
        f"{'Number of basis functions':<40s}   I     {nao:12d}",
    ]
    ref_e = float(sys_d.get("reference_e_total", float("nan")))
    if not math.isnan(ref_e):
        lines.append(f"{'Total Energy':<40s}   R   {ref_e:22.15E}")

    lines.extend(_fmt_fchk_int_block("Atomic numbers", z_int))
    lines.extend(_fmt_fchk_real_block("Nuclear charges", z_chg))
    lines.extend(_fmt_fchk_real_block("Current cartesian coordinates", coords.ravel()))
    lines.extend(_fmt_fchk_int_block("Shell types", shell_types))
    lines.extend(_fmt_fchk_int_block("Number of primitives per shell", nprim_per_shell))
    lines.extend(_fmt_fchk_int_block("Shell to atom map", shell_to_atom))
    lines.extend(_fmt_fchk_real_block("Primitive exponents", prim_exps))
    lines.extend(_fmt_fchk_real_block("Contraction coefficients", raw_c))

    if el.get("mo_coeff_alpha") is not None:
        ca_g = t_inv_scaled @ np.asarray(el["mo_coeff_alpha"], dtype=np.float64)
        lines.extend(_fmt_fchk_real_block("Alpha MO coefficients", ca_g.T.ravel()))
    if not is_rest and el.get("mo_coeff_beta") is not None:
        cb_g = t_inv_scaled @ np.asarray(el["mo_coeff_beta"], dtype=np.float64)
        lines.extend(_fmt_fchk_real_block("Beta MO coefficients", cb_g.T.ravel()))

    da_g = t_inv_scaled @ np.asarray(el["dm_alpha"], dtype=np.float64) @ t_inv_scaled.T
    db_g = t_inv_scaled @ np.asarray(el["dm_beta"], dtype=np.float64) @ t_inv_scaled.T
    lines.extend(_fmt_fchk_real_block("Total SCF Density", _pack_lower_tri(da_g + db_g)))
    if not is_rest:
        lines.extend(_fmt_fchk_real_block("Spin SCF Density", _pack_lower_tri(da_g - db_g)))

    dest = Path(path)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest
