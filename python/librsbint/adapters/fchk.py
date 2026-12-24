"""Gaussian formatted checkpoint (.fchk) reader and writer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ._conventions import build_block_ao_transform, transform_mo_and_dm
from ._overlap import (
    audit_wavefunction_data,
    compute_ao_overlap,
    recover_natural_orbitals,
)


def _compute_vnn(charges: np.ndarray, coords: np.ndarray) -> float:
    natom = int(charges.size)
    vnn = 0.0
    for i in range(natom):
        for j in range(i + 1, natom):
            r = float(np.linalg.norm(coords[i] - coords[j]))
            if r > 0.0:
                vnn += float(charges[i] * charges[j]) / r
    return vnn


def _unpack_lower_tri(vec: np.ndarray, n: int) -> np.ndarray:
    """Unpack Gaussian lower-triangular packed symmetric matrix (length n*(n+1)//2)."""
    expected = (n * (n + 1)) // 2
    if vec.size != expected:
        raise ValueError(f"Lower-triangular array length {vec.size} != expected {expected}")
    mat = np.zeros((n, n), dtype=np.float64)
    idx = 0
    for i in range(n):
        row = vec[idx : idx + i + 1]
        mat[i, : i + 1] = row
        mat[: i + 1, i] = row
        idx += i + 1
    return mat


def _pack_lower_tri(mat: np.ndarray) -> np.ndarray:
    n = mat.shape[0]
    out = np.empty((n * (n + 1)) // 2, dtype=np.float64)
    idx = 0
    for i in range(n):
        out[idx : idx + i + 1] = mat[i, : i + 1]
        idx += i + 1
    return out


def _parse_fchk_sections(path: str | Path) -> dict[str, Any]:
    """Parse Gaussian .fchk scalar and array key-value sections."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 3:
        raise ValueError(f"Invalid or empty FCHK file: {path}")

    sections: dict[str, Any] = {}
    idx = 2  # skip title & route/method line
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
                if dtype == "I":
                    sections[label] = np.array([int(v) for v in vals], dtype=np.int64)
                else:
                    sections[label] = np.array([float(v) for v in vals], dtype=np.float64)
            else:
                # Character/Logical blocks: advance past lines
                n_chars = count * (12 if dtype == "C" else 1)
                read_chars = 0
                while read_chars < n_chars and idx < n_lines:
                    read_chars += max(len(lines[idx]), 1)
                    idx += 1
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
    """Read a Gaussian ``.fchk`` file into a validated canonical librsbint dict.

    Parameters
    ----------
    path
        Path to the ``.fchk`` file.
    density
        Which electronic representation to load:
        - ``"auto"`` (default): use MO coefficients if present (with exact occupations), else
          ``Total SCF Density``.
        - ``"mo"``: require MO coefficients and construct ``dm_alpha`` / ``dm_beta`` from them.
        - ``"scf"`` / ``"mp2"`` / ``"ci"`` / ``"cc"``: load ``Total <TYPE> Density`` (and
          ``Spin <TYPE> Density`` if present) directly.
    derive_natural_orbitals
        When loading a density block without MOs, recover natural orbitals via Lowdin S^{1/2}.
    allow_non_idempotent_mos
        Allow attaching non-idempotent natural orbitals as ``mo_coeff`` (disabled by default to
        prevent silent single-determinant exchange on correlated densities).
    """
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
            # SP shell -> split cleanly into S (l=0) + P (l=1)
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
            # st < 0 -> spherical (5D=-2, 7F=-3, 9G=-4); st >= 2 -> Cartesian; s/p -> spherical
            is_sph = 1 if (st < 0 or ang_l <= 1) else 0
            shell_centers.append(atom_0)
            shell_ang_mom.append(ang_l)
            shell_is_sph.append(is_sph)
            prim_exps.extend(exps_s.tolist())
            prim_coeffs.extend(c_s.tolist())
            shell_prim_offsets.append(len(prim_exps))

        p_cursor += np_s

    sh_l_arr = np.array(shell_ang_mom, dtype=np.int32)
    sh_sph_arr = np.array(shell_is_sph, dtype=np.int8)
    t_mat = build_block_ao_transform(sh_l_arr, sh_sph_arr, convention="gaussian")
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

    has_mo_a = "Alpha MO coefficients" in sec
    has_mo_b = "Beta MO coefficients" in sec
    dens_key = density.lower()

    mo_ca: np.ndarray | None = None
    mo_cb: np.ndarray | None = None
    mo_oa: np.ndarray | None = None
    mo_ob: np.ndarray | None = None
    is_restricted = (not has_mo_b) and (n_alpha == n_beta) and ("Spin SCF Density" not in sec)

    use_mos = (dens_key == "mo") or (dens_key == "auto" and has_mo_a)
    if use_mos:
        if not has_mo_a:
            raise ValueError(f"FCHK file {path} has no 'Alpha MO coefficients' section")
        raw_ca = np.asarray(sec["Alpha MO coefficients"], dtype=np.float64)
        nmo = int(raw_ca.size // nao)
        if nmo * nao != raw_ca.size:
            raise ValueError(f"Alpha MO coefficients size {raw_ca.size} not divisible by nao={nao}")
        ca_src = raw_ca.reshape(nmo, nao).T  # Gaussian stores each MO contiguously
        mo_ca, _ = transform_mo_and_dm(t_mat, mo_coeff=ca_src)
        assert mo_ca is not None
        mo_oa = np.zeros(nmo, dtype=np.float64)
        mo_oa[:n_alpha] = 1.0
        dm_a = np.ascontiguousarray((mo_ca * mo_oa[None, :]) @ mo_ca.T, dtype=np.float64)

        if has_mo_b:
            raw_cb = np.asarray(sec["Beta MO coefficients"], dtype=np.float64)
            nmo_b = int(raw_cb.size // nao)
            cb_src = raw_cb.reshape(nmo_b, nao).T
            mo_cb, _ = transform_mo_and_dm(t_mat, mo_coeff=cb_src)
            assert mo_cb is not None
            mo_ob = np.zeros(nmo_b, dtype=np.float64)
            mo_ob[:n_beta] = 1.0
            dm_b = np.ascontiguousarray((mo_cb * mo_ob[None, :]) @ mo_cb.T, dtype=np.float64)
            is_restricted = False
        elif n_alpha == n_beta:
            mo_cb = mo_ca.copy()
            mo_ob = mo_oa.copy()
            dm_b = dm_a.copy()
            is_restricted = True
        else:
            # ROHF: shared spatial MOs with different alpha/beta occupation counts
            mo_cb = mo_ca.copy()
            mo_ob = np.zeros(nmo, dtype=np.float64)
            mo_ob[:n_beta] = 1.0
            dm_b = np.ascontiguousarray((mo_cb * mo_ob[None, :]) @ mo_cb.T, dtype=np.float64)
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

        if derive_natural_orbitals:
            ca_no, oa_no, idemp_a, _ = recover_natural_orbitals(ovlp, dm_a)
            if is_restricted:
                cb_no, ob_no, idemp_b = ca_no.copy(), oa_no.copy(), idemp_a
            else:
                cb_no, ob_no, idemp_b, _ = recover_natural_orbitals(ovlp, dm_b)
            if (idemp_a and idemp_b) or allow_non_idempotent_mos:
                mo_ca, mo_oa = ca_no, oa_no
                mo_cb, mo_ob = cb_no, ob_no

    ref_e = float(sec.get("Total Energy", sec.get("SCF Energy", float("nan"))))

    data: dict[str, Any] = {
        "system": {
            "atomic_numbers": z_int,
            "nuclear_charges": z_chg,
            "coords_bohr": coords,
            "net_charge": net_charge,
            "spin_mult": spin_mult,
            "nuclear_repulsion": _compute_vnn(z_chg, coords),
            "method": f"fchk:{dens_key}",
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
            "n_alpha": float(n_alpha),
            "n_beta": float(n_beta),
            "is_restricted": is_restricted,
            "is_complex": False,
            "method": f"fchk:{dens_key}",
            "functional_id": "",
        },
        "metadata": {"source_format": "fchk", "density": dens_key},
    }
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
    from ._overlap import gto_radial_norm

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
    norm_mode = 0 if bas.get("normalization_convention", "pyscf_radial") == "pyscf_radial" else 1

    shell_types = np.array(
        [
            (-int(ang_l) if (int(sph) != 0 and int(ang_l) >= 2) else int(ang_l))
            for ang_l, sph in zip(ang_moms, is_sph, strict=True)
        ],
        dtype=np.int32,
    )
    nprim_per_shell = np.diff(offsets).astype(np.int32)
    shell_to_atom = centers + 1

    # Convert rad_coeffs back to raw primitive contraction weights (dividing by gto_radial_norm)
    raw_c = prim_coeffs.copy()
    if norm_mode == 0:
        for s in range(int(centers.size)):
            ang_l = int(ang_moms[s])
            for p in range(int(offsets[s]), int(offsets[s + 1])):
                raw_c[p] = prim_coeffs[p] / gto_radial_norm(ang_l, float(prim_exps[p]))

    # Inverse of T (pyscf <- gaussian): C_gauss = T^{-1} C_pyscf, D_gauss = T^{-1} D_pyscf T^{-T}
    t_mat = build_block_ao_transform(ang_moms, is_sph, convention="gaussian")
    t_inv = np.linalg.inv(t_mat)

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
        f"{'Number of basis functions':<40s}   I     {int(bas['nao']):12d}",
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
        ca_g = t_inv @ np.asarray(el["mo_coeff_alpha"], dtype=np.float64)
        lines.extend(_fmt_fchk_real_block("Alpha MO coefficients", ca_g.T.ravel()))
    if not is_rest and el.get("mo_coeff_beta") is not None:
        cb_g = t_inv @ np.asarray(el["mo_coeff_beta"], dtype=np.float64)
        lines.extend(_fmt_fchk_real_block("Beta MO coefficients", cb_g.T.ravel()))

    da_g = t_inv @ np.asarray(el["dm_alpha"], dtype=np.float64) @ t_inv.T
    db_g = t_inv @ np.asarray(el["dm_beta"], dtype=np.float64) @ t_inv.T
    lines.extend(_fmt_fchk_real_block("Total SCF Density", _pack_lower_tri(da_g + db_g)))
    if not is_rest:
        lines.extend(_fmt_fchk_real_block("Spin SCF Density", _pack_lower_tri(da_g - db_g)))

    dest = Path(path)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest
