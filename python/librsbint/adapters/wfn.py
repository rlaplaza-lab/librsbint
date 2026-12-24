"""AIMPAC (.wfn) and AIMAll (.wfx) wavefunction readers and writers."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from ._conventions import IJK_TO_WFN_TYPE, WFN_TYPE_TO_IJK
from ._overlap import (
    audit_wavefunction_data,
    compute_ao_overlap,
    get_cart_exponents,
    get_libcint_cart_angular_norm,
    gto_radial_norm,
    ncart_for_l,
    normalize_shell_rad_coeffs,
)

_ELEMENT_SYMBOLS: dict[str, int] = {
    "H": 1,
    "HE": 2,
    "LI": 3,
    "BE": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "NE": 10,
    "NA": 11,
    "MG": 12,
    "AL": 13,
    "SI": 14,
    "P": 15,
    "S": 16,
    "CL": 17,
    "AR": 18,
    "K": 19,
    "CA": 20,
    "SC": 21,
    "TI": 22,
    "V": 23,
    "CR": 24,
    "MN": 25,
    "FE": 26,
    "CO": 27,
    "NI": 28,
    "CU": 29,
    "ZN": 30,
    "GA": 31,
    "GE": 32,
    "AS": 33,
    "SE": 34,
    "BR": 35,
    "KR": 36,
}
_Z_TO_SYMBOL: dict[int, str] = {v: k.capitalize() for k, v in _ELEMENT_SYMBOLS.items()}


def _parse_fortran_float(token: str) -> float:
    return float(token.replace("D", "E").replace("d", "e"))


def _compute_vnn(charges: np.ndarray, coords: np.ndarray) -> float:
    natom = int(charges.size)
    vnn = 0.0
    for i in range(natom):
        for j in range(i + 1, natom):
            r = float(np.linalg.norm(coords[i] - coords[j]))
            if r > 0.0:
                vnn += float(charges[i] * charges[j]) / r
    return vnn


def _assemble_wfn_primitives(
    *,
    atomic_numbers: np.ndarray,
    nuclear_charges: np.ndarray,
    coords_bohr: np.ndarray,
    prim_centers_1based: list[int],
    prim_types_1based: list[int],
    prim_exps: list[float],
    mo_occs: list[float],
    mo_coeffs_prim: np.ndarray,  # (nprim, nmo)
    mo_spins: list[str],  # "both", "alpha", or "beta"
    reference_e_total: float,
    source_format: str,
    tol_audit: float = 1e-4,
) -> dict[str, Any]:
    """Convert raw WFN/WFX Cartesian primitives into compact librsbint shells + audited state."""
    nprim = len(prim_centers_1based)
    nmo = len(mo_occs)
    if mo_coeffs_prim.shape != (nprim, nmo):
        raise ValueError(
            f"WFN/WFX MO coefficient array shape {mo_coeffs_prim.shape} != ({nprim}, {nmo})"
        )

    # Group primitives sharing (center_0based, ang_l, exponent) into 1-prim Cartesian shells.
    shell_key_to_idx: dict[tuple[int, int, float], int] = {}
    shell_centers: list[int] = []
    shell_ang_mom: list[int] = []
    shell_is_sph: list[int] = []
    shell_prim_offsets: list[int] = [0]
    shell_exps_list: list[float] = []
    shell_coeffs_list: list[float] = []
    shell_ao_starts: list[int] = []
    prim_to_ao: list[tuple[int, float]] = []

    cart_idx_maps = {
        ang_l: {ijk: idx for idx, ijk in enumerate(get_cart_exponents(ang_l))} for ang_l in range(5)
    }

    ao_cursor = 0
    for p in range(nprim):
        cid = int(prim_centers_1based[p]) - 1
        ptype = int(prim_types_1based[p])
        if ptype not in WFN_TYPE_TO_IJK:
            raise ValueError(f"Unsupported WFN/WFX primitive type {ptype} (supported: 1..35)")
        ijk = WFN_TYPE_TO_IJK[ptype]
        ang_l = ijk[0] + ijk[1] + ijk[2]
        alpha = float(prim_exps[p])
        key = (cid, ang_l, alpha)
        if key not in shell_key_to_idx:
            s_idx = len(shell_centers)
            shell_key_to_idx[key] = s_idx
            shell_centers.append(cid)
            shell_ang_mom.append(ang_l)
            shell_is_sph.append(0)  # Cartesian
            shell_exps_list.append(alpha)
            shell_coeffs_list.append(1.0)
            shell_prim_offsets.append(len(shell_exps_list))
            shell_ao_starts.append(ao_cursor)
            ao_cursor += ncart_for_l(ang_l)
        else:
            s_idx = shell_key_to_idx[key]

        ao_idx = shell_ao_starts[s_idx] + cart_idx_maps[ang_l][ijk]
        # WFN/WFX MO coeff multiplies raw x^i y^j z^k exp(-alpha r^2); librsbint multiplies by
        # ang_fac(l) * rad_coeff(1.0) * x^i y^j z^k exp(-alpha r^2), so divide by ang_fac(l).
        inv_ang = 1.0 / get_libcint_cart_angular_norm(ang_l)
        prim_to_ao.append((ao_idx, inv_ang))

    nao = ao_cursor
    mo_ao = np.zeros((nao, nmo), dtype=np.float64)
    for p, (ao_idx, scale) in enumerate(prim_to_ao):
        mo_ao[ao_idx, :] += scale * mo_coeffs_prim[p, :]

    is_restricted = all(sp == "both" for sp in mo_spins)
    if is_restricted:
        occ_half = 0.5 * np.asarray(mo_occs, dtype=np.float64)
        mo_ca = np.ascontiguousarray(mo_ao, dtype=np.float64)
        mo_cb = mo_ca.copy()
        mo_oa = np.ascontiguousarray(occ_half, dtype=np.float64)
        mo_ob = mo_oa.copy()
        dm_a = np.ascontiguousarray((mo_ca * mo_oa[None, :]) @ mo_ca.T, dtype=np.float64)
        dm_b = dm_a.copy()
    else:
        a_cols = [i for i, sp in enumerate(mo_spins) if sp in ("alpha", "both")]
        b_cols = [i for i, sp in enumerate(mo_spins) if sp in ("beta", "both")]
        mo_oa = np.array(
            [0.5 * mo_occs[i] if mo_spins[i] == "both" else mo_occs[i] for i in a_cols],
            dtype=np.float64,
        )
        mo_ob = np.array(
            [0.5 * mo_occs[i] if mo_spins[i] == "both" else mo_occs[i] for i in b_cols],
            dtype=np.float64,
        )
        mo_ca = (
            np.ascontiguousarray(mo_ao[:, a_cols], dtype=np.float64)
            if a_cols
            else np.zeros((nao, 0), dtype=np.float64)
        )
        mo_cb = (
            np.ascontiguousarray(mo_ao[:, b_cols], dtype=np.float64)
            if b_cols
            else np.zeros((nao, 0), dtype=np.float64)
        )
        dm_a = (
            np.ascontiguousarray((mo_ca * mo_oa[None, :]) @ mo_ca.T, dtype=np.float64)
            if a_cols
            else np.zeros((nao, nao), dtype=np.float64)
        )
        dm_b = (
            np.ascontiguousarray((mo_cb * mo_ob[None, :]) @ mo_cb.T, dtype=np.float64)
            if b_cols
            else np.zeros((nao, nao), dtype=np.float64)
        )

    n_alpha = float(np.sum(mo_oa))
    n_beta = float(np.sum(mo_ob))
    net_charge = float(np.sum(nuclear_charges)) - (n_alpha + n_beta)
    spin_mult = round(abs(n_alpha - n_beta)) + 1

    basis_dict: dict[str, Any] = {
        "shell_centers": np.array(shell_centers, dtype=np.int32),
        "shell_ang_mom": np.array(shell_ang_mom, dtype=np.int32),
        "shell_is_spherical": np.array(shell_is_sph, dtype=np.int8),
        "shell_prim_offsets": np.array(shell_prim_offsets, dtype=np.int32),
        "prim_exponents": np.array(shell_exps_list, dtype=np.float64),
        "prim_coeffs": np.array(shell_coeffs_list, dtype=np.float64),
        "ao_ordering": "pyscf_cart",
        "spherical_convention": "pyscf_sph",
        "normalization_convention": "pyscf_radial",
        "nao": nao,
    }
    ovlp = compute_ao_overlap(coords_bohr, basis_dict)

    data: dict[str, Any] = {
        "system": {
            "atomic_numbers": np.ascontiguousarray(atomic_numbers, dtype=np.int32),
            "nuclear_charges": np.ascontiguousarray(nuclear_charges, dtype=np.float64),
            "coords_bohr": np.ascontiguousarray(coords_bohr, dtype=np.float64),
            "net_charge": net_charge,
            "spin_mult": spin_mult,
            "nuclear_repulsion": _compute_vnn(nuclear_charges, coords_bohr),
            "method": source_format,
            "reference_e_total": float(reference_e_total),
            "reference_e_xc": float("nan"),
        },
        "basis": basis_dict,
        "electronic": {
            "overlap": ovlp,
            "dm_alpha": dm_a,
            "dm_beta": dm_b,
            "mo_coeff_alpha": mo_ca if mo_ca.shape[1] > 0 else None,
            "mo_coeff_beta": mo_cb if mo_cb.shape[1] > 0 else None,
            "mo_occ_alpha": mo_oa if mo_oa.size > 0 else None,
            "mo_occ_beta": mo_ob if mo_ob.size > 0 else None,
            "n_alpha": n_alpha,
            "n_beta": n_beta,
            "is_restricted": is_restricted,
            "is_complex": False,
            "method": source_format,
            "functional_id": "",
        },
        "metadata": {"source_format": source_format},
    }
    audit_wavefunction_data(data, tol_tr=tol_audit, tol_ortho=tol_audit)
    return data


def read_wfn(
    path: str | Path,
    *,
    n_alpha: int | None = None,
    spin_types: list[str] | None = None,
    tol_audit: float = 1e-4,
) -> dict[str, Any]:
    """Read an AIMPAC ``.wfn`` file into a validated canonical librsbint dict."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 4:
        raise ValueError(f"Invalid or empty WFN file: {path}")

    # Header line 2: GAUSSIAN  <nmo> MOL ORBITALS  <nprim> PRIMITIVES  <natom> NUCLEI
    hdr_idx = 1
    m_hdr = re.search(
        r"(\d+)\s+MOL\s+ORBITALS\s+(\d+)\s+PRIMITIVES\s+(\d+)\s+NUCLEI",
        lines[hdr_idx],
        re.IGNORECASE,
    )
    if m_hdr is None:
        raise ValueError(f"Could not parse WFN header line: {lines[hdr_idx]!r}")
    nmo = int(m_hdr.group(1))
    nprim = int(m_hdr.group(2))
    natom = int(m_hdr.group(3))

    z_int = np.empty(natom, dtype=np.int32)
    z_chg = np.empty(natom, dtype=np.float64)
    coords = np.empty((natom, 3), dtype=np.float64)

    idx = hdr_idx + 1
    for a in range(natom):
        line = lines[idx]
        idx += 1
        m_atom = re.search(
            r"^\s*([A-Za-z]+).*?\(CENTRE\s*\d+\)\s+([+-]?\d+\.\d+(?:[EeDd][+-]?\d+)?)\s+"
            r"([+-]?\d+\.\d+(?:[EeDd][+-]?\d+)?)\s+([+-]?\d+\.\d+(?:[EeDd][+-]?\d+)?)\s+"
            r"CHARGE\s*=\s*([+-]?\d+(?:\.\d+)?(?:[EeDd][+-]?\d+)?)",
            line,
            re.IGNORECASE,
        )
        if m_atom is None:
            raise ValueError(f"Failed to parse WFN atom line {idx}: {line!r}")
        sym = m_atom.group(1).upper()
        coords[a, 0] = _parse_fortran_float(m_atom.group(2))
        coords[a, 1] = _parse_fortran_float(m_atom.group(3))
        coords[a, 2] = _parse_fortran_float(m_atom.group(4))
        chg = _parse_fortran_float(m_atom.group(5))
        z_chg[a] = chg
        z_int[a] = _ELEMENT_SYMBOLS.get(sym, round(chg))

    centres: list[int] = []
    types: list[int] = []
    exps: list[float] = []
    mo_occs: list[float] = []
    mo_cols: list[list[float]] = []
    ref_e = float("nan")

    float_re = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[EeDd][+-]?\d+)?")

    while idx < len(lines):
        line = lines[idx]
        up = line.upper().strip()
        idx += 1
        if up.startswith("CENTRE ASSIGNMENTS"):
            centres.extend(int(tok) for tok in re.findall(r"\d+", line[18:]))
        elif up.startswith("TYPE ASSIGNMENTS"):
            types.extend(int(tok) for tok in re.findall(r"\d+", line[16:]))
        elif up.startswith("EXPONENTS"):
            exps.extend(_parse_fortran_float(tok) for tok in float_re.findall(line[9:]))
        elif up.startswith("MO "):
            m_occ = re.search(
                r"OCC\s+NO\s*=\s*([+-]?\d+(?:\.\d+)?(?:[EeDd][+-]?\d+)?)",
                line,
                re.IGNORECASE,
            )
            if m_occ is None:
                raise ValueError(f"Could not parse OCC NO in WFN MO header: {line!r}")
            mo_occs.append(_parse_fortran_float(m_occ.group(1)))
            coeffs: list[float] = []
            while len(coeffs) < nprim and idx < len(lines):
                coeffs.extend(_parse_fortran_float(tok) for tok in float_re.findall(lines[idx]))
                idx += 1
            if len(coeffs) != nprim:
                raise ValueError(
                    f"Expected {nprim} primitive coefficients for MO {len(mo_occs)}, "
                    f"got {len(coeffs)}"
                )
            mo_cols.append(coeffs)
        elif "TOTAL ENERGY" in up or "ENERGY" in up:
            m_e = re.search(r"ENERGY\s*=\s*([+-]?\d+\.\d+(?:[EeDd][+-]?\d+)?)", line, re.IGNORECASE)
            if m_e is not None:
                ref_e = _parse_fortran_float(m_e.group(1))

    if len(centres) != nprim or len(types) != nprim or len(exps) != nprim:
        raise ValueError(
            f"WFN primitive table length mismatch: centres={len(centres)}, "
            f"types={len(types)}, exps={len(exps)}, expected {nprim}"
        )
    if len(mo_cols) != nmo:
        raise ValueError(f"WFN MO count mismatch: parsed {len(mo_cols)}, header declared {nmo}")

    mo_mat = np.asarray(mo_cols, dtype=np.float64).T  # (nprim, nmo)

    if spin_types is not None:
        if len(spin_types) != nmo:
            raise ValueError("spin_types length must equal number of MOs in WFN")
        resolved_spins = [s.lower() for s in spin_types]
    elif n_alpha is not None:
        resolved_spins = ["alpha" if i < n_alpha else "beta" for i in range(nmo)]
    elif any(o > 1.0 + 1e-6 for o in mo_occs):
        resolved_spins = ["both"] * nmo
    else:
        # Unrestricted WFN without explicit spin block: check if occupations sum to integer N
        # and split in half if even, or require n_alpha if ambiguous.
        tot_e = round(sum(mo_occs))
        if nmo == tot_e:
            na_guess = (tot_e + 1) // 2
            resolved_spins = ["alpha" if i < na_guess else "beta" for i in range(nmo)]
        else:
            resolved_spins = ["both"] * nmo

    return _assemble_wfn_primitives(
        atomic_numbers=z_int,
        nuclear_charges=z_chg,
        coords_bohr=coords,
        prim_centers_1based=centres,
        prim_types_1based=types,
        prim_exps=exps,
        mo_occs=mo_occs,
        mo_coeffs_prim=mo_mat,
        mo_spins=resolved_spins,
        reference_e_total=ref_e,
        source_format="wfn",
        tol_audit=tol_audit,
    )


def _extract_wfx_tag(text: str, tag: str) -> str | None:
    pattern = re.compile(rf"<{re.escape(tag)}>\s*(.*?)\s*</{re.escape(tag)}>", re.DOTALL)
    m = pattern.search(text)
    return m.group(1).strip() if m is not None else None


def read_wfx(
    path: str | Path,
    *,
    ignore_edf: bool = False,
    tol_audit: float = 1e-4,
) -> dict[str, Any]:
    """Read an AIMAll ``.wfx`` extended wavefunction file into a validated canonical dict."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")

    if not ignore_edf and _extract_wfx_tag(text, "Number of EDF Primitives") is not None:
        n_edf_txt = _extract_wfx_tag(text, "Number of EDF Primitives")
        if n_edf_txt and int(n_edf_txt.split()[0]) > 0:
            raise ValueError(
                "WFX file contains Additional Electron Density Functions (ECP core EDFs), "
                "which are not supported in v1. Pass ignore_edf=True to load valence MOs only."
            )

    def _req(tag: str) -> str:
        val = _extract_wfx_tag(text, tag)
        if val is None:
            raise ValueError(f"Missing required WFX tag <{tag}> in {path}")
        return val

    natom = int(_req("Number of Nuclei").split()[0])
    nprim = int(_req("Number of Primitives").split()[0])
    nmo = int(_req("Number of Occupied Molecular Orbitals").split()[0])

    z_int = np.array([int(x) for x in _req("Atomic Numbers").split()], dtype=np.int32)
    z_chg = np.array(
        [_parse_fortran_float(x) for x in _req("Nuclear Charges").split()], dtype=np.float64
    )
    coords = np.array(
        [_parse_fortran_float(x) for x in _req("Nuclear Cartesian Coordinates").split()],
        dtype=np.float64,
    ).reshape(natom, 3)

    centres = [int(x) for x in _req("Primitive Centers").split()]
    types = [int(x) for x in _req("Primitive Types").split()]
    exps = [_parse_fortran_float(x) for x in _req("Primitive Exponents").split()]
    mo_occs = [
        _parse_fortran_float(x) for x in _req("Molecular Orbital Occupation Numbers").split()
    ]

    spin_raw = _req("Molecular Orbital Spin Types").splitlines()
    mo_spins: list[str] = []
    for ln in spin_raw:
        s = ln.strip().lower()
        if not s:
            continue
        if "alpha" in s and "beta" in s:
            mo_spins.append("both")
        elif "alpha" in s:
            mo_spins.append("alpha")
        elif "beta" in s:
            mo_spins.append("beta")
        else:
            raise ValueError(f"Unrecognized WFX spin type: {ln!r}")

    mo_block = _req("Molecular Orbital Primitive Coefficients")
    mo_sections = re.split(r"<MO\s+Number>\s*\d+\s*</MO\s+Number>", mo_block)
    mo_cols: list[list[float]] = []
    for sec in mo_sections[1:]:
        vals = [_parse_fortran_float(tok) for tok in sec.split()]
        if len(vals) != nprim:
            raise ValueError(f"WFX MO block has {len(vals)} coefficients, expected {nprim}")
        mo_cols.append(vals)
    if len(mo_cols) != nmo:
        raise ValueError(f"WFX parsed {len(mo_cols)} MO blocks, expected {nmo}")

    mo_mat = np.asarray(mo_cols, dtype=np.float64).T

    ref_e = float("nan")
    e_tag = _extract_wfx_tag(text, "Energy = T + Vne + Vee + Vnn")
    if e_tag is not None:
        ref_e = _parse_fortran_float(e_tag.split()[0])

    return _assemble_wfn_primitives(
        atomic_numbers=z_int,
        nuclear_charges=z_chg,
        coords_bohr=coords,
        prim_centers_1based=centres,
        prim_types_1based=types,
        prim_exps=exps,
        mo_occs=mo_occs,
        mo_coeffs_prim=mo_mat,
        mo_spins=mo_spins,
        reference_e_total=ref_e,
        source_format="wfx",
        tol_audit=tol_audit,
    )


def _expand_canonical_to_wfn_primitives(
    data: dict[str, Any],
) -> tuple[list[int], list[int], list[float], list[float], list[str], np.ndarray]:
    """Expand a canonical librsbint dict into uncontracted WFN/WFX Cartesian primitives."""
    from ._overlap import get_cart_to_sph_matrix

    bas = data["basis"]
    el = data["electronic"]
    centers = np.asarray(bas["shell_centers"], dtype=np.int32)
    ang_moms = np.asarray(bas["shell_ang_mom"], dtype=np.int32)
    is_sph = np.asarray(bas["shell_is_spherical"], dtype=np.int32)
    offsets = np.asarray(bas["shell_prim_offsets"], dtype=np.int32)
    prim_exps = np.asarray(bas["prim_exponents"], dtype=np.float64)
    prim_coeffs = np.asarray(bas["prim_coeffs"], dtype=np.float64)
    norm_mode = 0 if bas.get("normalization_convention", "pyscf_radial") == "pyscf_radial" else 1

    # Gather occupied MOs in canonical AO space
    is_rest = bool(el.get("is_restricted", False))
    mo_ca = np.asarray(el["mo_coeff_alpha"], dtype=np.float64)
    mo_oa = np.asarray(el["mo_occ_alpha"], dtype=np.float64)

    occ_a = np.where(mo_oa > 1e-10)[0]
    if is_rest:
        c_list = mo_ca[:, occ_a]
        mo_occs = [2.0 * float(mo_oa[i]) for i in occ_a]
        mo_spins = ["both"] * len(occ_a)
    else:
        mo_cb = np.asarray(el["mo_coeff_beta"], dtype=np.float64)
        mo_ob = np.asarray(el["mo_occ_beta"], dtype=np.float64)
        occ_b = np.where(mo_ob > 1e-10)[0]
        c_list = np.hstack([mo_ca[:, occ_a], mo_cb[:, occ_b]])
        mo_occs = [float(mo_oa[i]) for i in occ_a] + [float(mo_ob[i]) for i in occ_b]
        mo_spins = ["alpha"] * len(occ_a) + ["beta"] * len(occ_b)

    nmo = c_list.shape[1]
    out_centers: list[int] = []
    out_types: list[int] = []
    out_exps: list[float] = []
    out_rows: list[np.ndarray] = []

    ao_pos = 0
    for s in range(int(centers.size)):
        ang_l = int(ang_moms[s])
        cid_1 = int(centers[s]) + 1
        p0, p1 = int(offsets[s]), int(offsets[s + 1])
        exps_s = prim_exps[p0:p1]
        rads_s = normalize_shell_rad_coeffs(ang_l, exps_s, prim_coeffs[p0:p1], norm_mode)
        ijk_list = get_cart_exponents(ang_l)

        if int(is_sph[s]) != 0:
            tmat = get_cart_to_sph_matrix(ang_l)  # (nsph, ncart)
            nao_s = tmat.shape[0]
            # chi_sph = tmat @ chi_cart_raw -> c_cart = tmat.T @ c_sph
            c_cart_shell = tmat.T @ c_list[ao_pos : ao_pos + nao_s, :]
        else:
            af = get_libcint_cart_angular_norm(ang_l)
            nao_s = ncart_for_l(ang_l)
            c_cart_shell = af * c_list[ao_pos : ao_pos + nao_s, :]
        ao_pos += nao_s

        for p_idx in range(exps_s.size):
            alpha = float(exps_s[p_idx])
            rc = float(rads_s[p_idx])
            for c_idx, ijk in enumerate(ijk_list):
                out_centers.append(cid_1)
                out_types.append(IJK_TO_WFN_TYPE[ijk])
                out_exps.append(alpha)
                out_rows.append(rc * c_cart_shell[c_idx, :])

    mo_prim = np.vstack(out_rows) if out_rows else np.zeros((0, nmo), dtype=np.float64)
    return out_centers, out_types, out_exps, mo_occs, mo_spins, mo_prim


def write_wfn(path: str | Path, data: dict[str, Any], title: str = "librsbint WFN") -> Path:
    """Write a canonical librsbint dict to standard AIMPAC ``.wfn`` format."""
    sys_d = data["system"]
    z_int = np.asarray(sys_d["atomic_numbers"], dtype=np.int32)
    z_chg = np.asarray(sys_d["nuclear_charges"], dtype=np.float64)
    coords = np.asarray(sys_d["coords_bohr"], dtype=np.float64)
    natom = int(z_int.size)

    centres, types, exps, mo_occs, _spins, mo_prim = _expand_canonical_to_wfn_primitives(data)
    nprim = len(centres)
    nmo = len(mo_occs)

    lines = [
        title,
        f"GAUSSIAN  {nmo:5d} MOL ORBITALS  {nprim:5d} PRIMITIVES  {natom:5d} NUCLEI",
    ]
    for a in range(natom):
        sym = _Z_TO_SYMBOL.get(int(z_int[a]), f"X{int(z_int[a])}")
        lines.append(
            f"  {sym:<2s}{a + 1:4d}    (CENTRE {a + 1:3d}) "
            f"{coords[a, 0]:12.8f}{coords[a, 1]:12.8f}{coords[a, 2]:12.8f}  "
            f"CHARGE = {z_chg[a]:5.1f}"
        )

    for i in range(0, nprim, 20):
        chunk = "".join(f"{c:3d}" for c in centres[i : i + 20])
        lines.append(f"CENTRE ASSIGNMENTS  {chunk}")
    for i in range(0, nprim, 20):
        chunk = "".join(f"{t:3d}" for t in types[i : i + 20])
        lines.append(f"TYPE ASSIGNMENTS    {chunk}")
    for i in range(0, nprim, 5):
        chunk = "".join(f"{e:14.7E}" for e in exps[i : i + 5])
        lines.append(f"EXPONENTS {chunk}")

    for m in range(nmo):
        lines.append(
            f"MO {m + 1:4d}     MO 0.0        OCC NO = {mo_occs[m]:12.7f}  ORB. ENERGY =   0.000000"
        )
        col = mo_prim[:, m]
        for i in range(0, nprim, 5):
            lines.append("".join(f"{val:16.8E}" for val in col[i : i + 5]))

    lines.append("END DATA")
    ref_e = float(sys_d.get("reference_e_total", float("nan")))
    if not math.isnan(ref_e):
        lines.append(f" TOTAL ENERGY = {ref_e:20.12f} THE VIRIAL(-V/T)=   2.00000000")

    dest = Path(path)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def write_wfx(path: str | Path, data: dict[str, Any], title: str = "librsbint WFX") -> Path:
    """Write a canonical librsbint dict to AIMAll ``.wfx`` format."""
    sys_d = data["system"]
    el = data["electronic"]
    z_int = np.asarray(sys_d["atomic_numbers"], dtype=np.int32)
    z_chg = np.asarray(sys_d["nuclear_charges"], dtype=np.float64)
    coords = np.asarray(sys_d["coords_bohr"], dtype=np.float64)
    natom = int(z_int.size)

    centres, types, exps, mo_occs, mo_spins, mo_prim = _expand_canonical_to_wfn_primitives(data)
    nprim = len(centres)
    nmo = len(mo_occs)

    spin_map = {"both": "Alpha and Beta", "alpha": "Alpha", "beta": "Beta"}
    na_i = round(float(el["n_alpha"]))
    nb_i = round(float(el["n_beta"]))
    out: list[str] = [
        f"<Title>\n {title}\n</Title>",
        "<Keywords>\n GTO\n</Keywords>",
        f"<Number of Nuclei>\n {natom}\n</Number of Nuclei>",
        f"<Number of Primitives>\n {nprim}\n</Number of Primitives>",
        f"<Number of Occupied Molecular Orbitals>\n {nmo}\n"
        "</Number of Occupied Molecular Orbitals>",
        f"<Number of Electrons>\n {na_i + nb_i}\n</Number of Electrons>",
        f"<Number of Alpha Electrons>\n {na_i}\n</Number of Alpha Electrons>",
        f"<Number of Beta Electrons>\n {nb_i}\n</Number of Beta Electrons>",
        "<Atomic Numbers>\n" + "\n".join(f" {int(z)}" for z in z_int) + "\n</Atomic Numbers>",
        "<Nuclear Charges>\n"
        + "\n".join(f" {float(q):.10E}" for q in z_chg)
        + "\n</Nuclear Charges>",
        "<Nuclear Cartesian Coordinates>\n"
        + "\n".join(f" {r[0]:20.12E} {r[1]:20.12E} {r[2]:20.12E}" for r in coords)
        + "\n</Nuclear Cartesian Coordinates>",
        "<Primitive Centers>\n" + " ".join(str(c) for c in centres) + "\n</Primitive Centers>",
        "<Primitive Types>\n" + " ".join(str(t) for t in types) + "\n</Primitive Types>",
        "<Primitive Exponents>\n"
        + "\n".join(f" {e:20.12E}" for e in exps)
        + "\n</Primitive Exponents>",
        "<Molecular Orbital Occupation Numbers>\n"
        + "\n".join(f" {o:20.12E}" for o in mo_occs)
        + "\n</Molecular Orbital Occupation Numbers>",
        "<Molecular Orbital Spin Types>\n"
        + "\n".join(f" {spin_map[sp]}" for sp in mo_spins)
        + "\n</Molecular Orbital Spin Types>",
    ]

    mo_lines = ["<Molecular Orbital Primitive Coefficients>"]
    for m in range(nmo):
        mo_lines.append(f"<MO Number>\n {m + 1}\n</MO Number>")
        col = mo_prim[:, m]
        for i in range(0, nprim, 5):
            mo_lines.append(" ".join(f"{val:20.12E}" for val in col[i : i + 5]))
    mo_lines.append("</Molecular Orbital Primitive Coefficients>")
    out.append("\n".join(mo_lines))

    ref_e = float(sys_d.get("reference_e_total", float("nan")))
    if not math.isnan(ref_e):
        out.append(
            f"<Energy = T + Vne + Vee + Vnn>\n {ref_e:20.12E}\n</Energy = T + Vne + Vee + Vnn>"
        )

    dest = Path(path)
    dest.write_text("\n".join(out) + "\n", encoding="utf-8")
    return dest


__all__ = ["gto_radial_norm", "read_wfn", "read_wfx", "write_wfn", "write_wfx"]
