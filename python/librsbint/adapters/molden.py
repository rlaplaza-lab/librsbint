"""Molden (.molden / .molden.input / .mld) wavefunction reader.

Supports standard, PySCF, ORCA (``orca_2mkl -molden``), Psi4, and Molpro Molden files
with ``[Atoms] (AU|Angs)``, ``[GTO]``, ``[5D]``/``[7F]``/``[9G]``/``[5D7F]``/``[5D7F9G]``/
``[6D]``/``[10F]``/``[15G]`` cartesian/spherical flags, and ``[MO]`` blocks (RHF/ROHF/UHF).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from .._common import (
    ANGSTROM_TO_BOHR,
    assemble_wavefunction_data,
    build_basis_dict,
    compute_vnn,
    dm_from_mo,
    parse_fortran_float,
)
from ._conventions import build_block_ao_transform, transform_mo_and_dm
from ._overlap import (
    audit_wavefunction_data,
    compute_ao_overlap,
    pad_mos_orthonormal,
)

_SHELL_LETTER_TO_L: dict[str, int] = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
_UNSUPPORTED_SHELLS: frozenset[str] = frozenset({"h", "i", "k"})

# Mapping of Molden spherical/Cartesian flag tags -> (sph_d, sph_f, sph_g) overrides (None = keep)
_SPH_TAG_MAP: dict[str, tuple[bool | None, bool | None, bool | None]] = {
    "5d": (True, None, None),
    "6d": (False, None, None),
    "7f": (None, True, None),
    "10f": (None, False, None),
    "9g": (None, None, True),
    "15g": (None, None, False),
    "5d7f": (True, True, None),
    "5d10f": (True, False, None),
    "6d7f": (False, True, None),
    "6d10f": (False, False, None),
    "7f9g": (None, True, True),
    "5d7f9g": (True, True, True),
    "6d10f15g": (False, False, False),
}


def read_molden(
    path: str | Path,
    *,
    dialect: str = "auto",
    tol_audit: float = 1e-4,
) -> dict[str, Any]:
    """Read a Molden file into a validated canonical librsbint dict."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    if not lines:
        raise ValueError(f"Empty Molden file: {path}")

    low_header = "\n".join(lines[:15]).lower()
    resolved_dialect = (
        ("orca" if "orca" in low_header else "standard") if dialect == "auto" else dialect.lower()
    )
    conv = "molden_orca" if resolved_dialect == "orca" else "molden"

    sph_d = False
    sph_f = False
    sph_g = False

    atoms_z: list[int] = []
    atoms_coords: list[list[float]] = []
    atoms_unit_scale = 1.0

    shell_centers: list[int] = []
    shell_ang_mom: list[int] = []
    shell_prim_offsets: list[int] = [0]
    prim_exps: list[float] = []
    prim_coeffs: list[float] = []

    mo_spins: list[str] = []
    mo_occs: list[float] = []
    mo_cols: list[dict[int, float]] = []

    section = ""
    current_atom_0 = -1
    i = 0
    n_lines = len(lines)

    while i < n_lines:
        raw = lines[i].strip()
        i += 1
        if not raw or raw.startswith("#"):
            continue

        if raw.startswith("["):
            m_sec = re.match(r"^\[([^\]]+)\](.*)$", raw)
            if m_sec is not None:
                tag = m_sec.group(1).strip().lower()
                rest = m_sec.group(2).strip().lower()
                if tag == "atoms":
                    section = "atoms"
                    atoms_unit_scale = ANGSTROM_TO_BOHR if "ang" in rest else 1.0
                elif tag == "gto":
                    section = "gto"
                    current_atom_0 = -1
                elif tag == "mo":
                    section = "mo"
                elif tag in _SPH_TAG_MAP:
                    sd, sf, sg = _SPH_TAG_MAP[tag]
                    if sd is not None:
                        sph_d = sd
                    if sf is not None:
                        sph_f = sf
                    if sg is not None:
                        sph_g = sg
                    section = ""
                else:
                    section = tag
                continue

        if section == "atoms":
            parts = raw.split()
            if len(parts) >= 6:
                atoms_z.append(round(parse_fortran_float(parts[2])))
                atoms_coords.append(
                    [
                        parse_fortran_float(parts[3]) * atoms_unit_scale,
                        parse_fortran_float(parts[4]) * atoms_unit_scale,
                        parse_fortran_float(parts[5]) * atoms_unit_scale,
                    ]
                )
        elif section == "gto":
            parts = raw.split()
            head = parts[0].lower()
            if len(parts) == 2 and parts[0].isdigit():
                current_atom_0 = int(parts[0]) - 1
            elif head in _UNSUPPORTED_SHELLS:
                raise ValueError(f"Unsupported Molden shell angular momentum {head!r} (max g)")
            elif head in _SHELL_LETTER_TO_L or head == "sp":
                if current_atom_0 < 0:
                    raise ValueError(f"Molden [GTO] shell encountered before atom index: {raw!r}")
                nprim_s = int(parts[1])
                exps_s: list[float] = []
                cs_s: list[float] = []
                cp_s: list[float] = []
                for _ in range(nprim_s):
                    while i < n_lines and not lines[i].strip():
                        i += 1
                    if i >= n_lines:
                        raise ValueError(f"Truncated Molden [GTO] shell block in {path}")
                    p_toks = lines[i].strip().split()
                    i += 1
                    exps_s.append(parse_fortran_float(p_toks[0]))
                    cs_s.append(parse_fortran_float(p_toks[1]))
                    if head == "sp":
                        cp_s.append(parse_fortran_float(p_toks[2]))
                shells_to_add = (
                    ((0, cs_s), (1, cp_s)) if head == "sp" else ((_SHELL_LETTER_TO_L[head], cs_s),)
                )
                for ang_l, coeffs_l in shells_to_add:
                    shell_centers.append(current_atom_0)
                    shell_ang_mom.append(ang_l)
                    prim_exps.extend(exps_s)
                    prim_coeffs.extend(coeffs_l)
                    shell_prim_offsets.append(len(prim_exps))
        elif section == "mo":
            if "=" in raw:
                key, val_str = raw.split("=", 1)
                k_low = key.strip().lower()
                if k_low in ("sym", "ene", "spin", "occup"):
                    if not mo_cols or len(mo_cols[-1]) > 0:
                        mo_spins.append("alpha")
                        mo_occs.append(0.0)
                        mo_cols.append({})
                    if k_low == "spin":
                        mo_spins[-1] = "beta" if "beta" in val_str.strip().lower() else "alpha"
                    elif k_low == "occup":
                        mo_occs[-1] = parse_fortran_float(val_str.strip())
                    continue
            parts = raw.split()
            if len(parts) == 2 and parts[0].isdigit():
                if not mo_cols:
                    mo_spins.append("alpha")
                    mo_occs.append(0.0)
                    mo_cols.append({})
                mo_cols[-1][int(parts[0]) - 1] = parse_fortran_float(parts[1])

    if not atoms_z:
        raise ValueError(f"No atoms parsed from Molden file: {path}")
    if not shell_centers:
        raise ValueError(f"No [GTO] shells parsed from Molden file: {path}")
    if not mo_cols:
        raise ValueError(f"No [MO] orbitals parsed from Molden file: {path}")

    z_int = np.array(atoms_z, dtype=np.int32)
    z_chg = z_int.astype(np.float64)
    coords = np.array(atoms_coords, dtype=np.float64)

    shell_is_sph = np.array(
        [
            1
            if (ang_l <= 1)
            or (ang_l == 2 and sph_d)
            or (ang_l == 3 and sph_f)
            or (ang_l == 4 and sph_g)
            else 0
            for ang_l in shell_ang_mom
        ],
        dtype=np.int8,
    )
    sh_l_arr = np.array(shell_ang_mom, dtype=np.int32)
    t_mat = build_block_ao_transform(sh_l_arr, shell_is_sph, convention=conv)
    nao = int(t_mat.shape[0])

    c_src = np.zeros((nao, len(mo_cols)), dtype=np.float64)
    for m_idx, col_map in enumerate(mo_cols):
        for ao_idx, cval in col_map.items():
            if not (0 <= ao_idx < nao):
                raise ValueError(
                    f"Molden [MO] AO index {ao_idx + 1} out of range 1..{nao} in {path}"
                )
            c_src[ao_idx, m_idx] = cval

    c_dst, _ = transform_mo_and_dm(t_mat, mo_coeff=c_src)
    assert c_dst is not None

    has_beta = any(sp == "beta" for sp in mo_spins)
    has_doubly = any(o > 1.0 + 1e-6 for o in mo_occs)
    has_singly = any(1e-6 < o < 2.0 - 1e-6 for o in mo_occs)

    if not has_beta and has_doubly and not has_singly:
        is_restricted = True
        mo_ca = np.ascontiguousarray(c_dst, dtype=np.float64)
        mo_cb = mo_ca.copy()
        mo_oa = np.ascontiguousarray(0.5 * np.asarray(mo_occs, dtype=np.float64), dtype=np.float64)
        mo_ob = mo_oa.copy()
    else:
        is_restricted = False
        a_idx = [k for k, sp in enumerate(mo_spins) if sp == "alpha"]
        b_idx = [k for k, sp in enumerate(mo_spins) if sp == "beta"]
        mo_ca = np.ascontiguousarray(c_dst[:, a_idx], dtype=np.float64)
        mo_oa = np.ascontiguousarray([mo_occs[k] for k in a_idx], dtype=np.float64)
        if b_idx:
            mo_cb = np.ascontiguousarray(c_dst[:, b_idx], dtype=np.float64)
            mo_ob = np.ascontiguousarray([mo_occs[k] for k in b_idx], dtype=np.float64)
        else:
            # ROHF Molden with only Spin=Alpha entries and occupations in {0, 1, 2}
            mo_cb = mo_ca.copy()
            mo_ob = np.maximum(0.0, mo_oa - 1.0)
            mo_oa = np.minimum(1.0, mo_oa)

    dm_a = dm_from_mo(mo_ca, mo_oa)
    dm_b = dm_a.copy() if is_restricted else dm_from_mo(mo_cb, mo_ob)
    n_alpha = float(np.sum(mo_oa))
    n_beta = float(np.sum(mo_ob))

    first_err: Exception | None = None
    for norm_conv in ("raw_unit", "pyscf_radial"):
        basis_dict = build_basis_dict(
            shell_centers=shell_centers,
            shell_ang_mom=sh_l_arr,
            shell_is_spherical=shell_is_sph,
            shell_prim_offsets=shell_prim_offsets,
            prim_exponents=prim_exps,
            prim_coeffs=prim_coeffs,
            nao=nao,
            normalization_convention=norm_conv,
        )
        ovlp = compute_ao_overlap(coords, basis_dict)
        ca_use, oa_use = mo_ca, mo_oa
        cb_use, ob_use = mo_cb, mo_ob
        if not is_restricted and ca_use.shape[1] != cb_use.shape[1]:
            nmo_max = max(ca_use.shape[1], cb_use.shape[1])
            ca_use, oa_use = pad_mos_orthonormal(ovlp, ca_use, oa_use, nmo_max)
            cb_use, ob_use = pad_mos_orthonormal(ovlp, cb_use, ob_use, nmo_max)
        data = assemble_wavefunction_data(
            atomic_numbers=z_int,
            nuclear_charges=z_chg,
            coords_bohr=coords,
            net_charge=float(np.sum(z_chg)) - (n_alpha + n_beta),
            spin_mult=round(abs(n_alpha - n_beta)) + 1,
            nuclear_repulsion=compute_vnn(z_chg, coords),
            basis=basis_dict,
            overlap=ovlp,
            dm_alpha=dm_a,
            dm_beta=dm_b,
            mo_coeff_alpha=ca_use,
            mo_coeff_beta=cb_use,
            mo_occ_alpha=oa_use,
            mo_occ_beta=ob_use,
            n_alpha=n_alpha,
            n_beta=n_beta,
            is_restricted=is_restricted,
            method=f"molden:{resolved_dialect}",
            source_format="molden",
            metadata={"dialect": resolved_dialect, "normalization_convention": norm_conv},
        )
        try:
            audit_wavefunction_data(data, tol_tr=tol_audit, tol_ortho=tol_audit)
            return data
        except ValueError as exc:
            if first_err is None:
                first_err = exc

    assert first_err is not None
    raise first_err
