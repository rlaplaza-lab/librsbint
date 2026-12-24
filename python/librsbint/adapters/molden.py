"""Molden (.molden / .molden.input / .mld) wavefunction reader.

Supports standard, PySCF, ORCA (``orca_2mkl -molden``), Psi4, and Molpro Molden files
with ``[Atoms] (AU|Angs)``, ``[GTO]``, ``[5D]``/``[7F]``/``[9G]``/``[5D7F]``/``[6D]``/``[10F]``
cartesian/spherical flags, and ``[MO]`` blocks (closed- and open-shell).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from ._conventions import build_block_ao_transform, transform_mo_and_dm
from ._overlap import audit_wavefunction_data, compute_ao_overlap

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903

_SHELL_LETTER_TO_L: dict[str, int] = {
    "s": 0,
    "p": 1,
    "d": 2,
    "f": 3,
    "g": 4,
}


def _parse_float(tok: str) -> float:
    return float(tok.replace("D", "E").replace("d", "e"))


def _compute_vnn(charges: np.ndarray, coords: np.ndarray) -> float:
    natom = int(charges.size)
    vnn = 0.0
    for i in range(natom):
        for j in range(i + 1, natom):
            r = float(np.linalg.norm(coords[i] - coords[j]))
            if r > 0.0:
                vnn += float(charges[i] * charges[j]) / r
    return vnn


def read_molden(
    path: str | Path,
    *,
    dialect: str = "auto",
    tol_audit: float = 1e-4,
) -> dict[str, Any]:
    """Read a Molden file into a validated canonical librsbint dict.

    Parameters
    ----------
    path
        Path to ``.molden`` / ``.molden.input`` / ``.mld`` file.
    dialect
        AO sign/normalization dialect: ``"auto"`` (detects ``orca`` from header comments,
        defaults to standard/PySCF Molden), ``"standard"``/``"pyscf"``, or ``"orca"``.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    if not lines:
        raise ValueError(f"Empty Molden file: {path}")

    low_header = "\n".join(lines[:15]).lower()
    if dialect == "auto":
        resolved_dialect = "orca" if "orca" in low_header else "standard"
    else:
        resolved_dialect = dialect.lower()

    conv = "molden_orca" if resolved_dialect == "orca" else "molden"

    # Spherical flags default to Cartesian per Molden spec unless [5D]/[7F]/[9G] appear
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

        # Check section headers like [Atoms] (AU), [GTO], [5D], [5d7f], [9g], [MO]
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
                elif tag in ("5d", "5d7f"):
                    sph_d = True
                    if tag == "5d7f":
                        sph_f = True
                    section = ""
                elif tag == "5d10f":
                    sph_d = True
                    sph_f = False
                    section = ""
                elif tag == "6d":
                    sph_d = False
                    section = ""
                elif tag == "7f":
                    sph_f = True
                    section = ""
                elif tag == "10f":
                    sph_f = False
                    section = ""
                elif tag == "9g":
                    sph_g = True
                    section = ""
                elif tag == "15g":
                    sph_g = False
                    section = ""
                else:
                    section = tag
                continue

        if section == "atoms":
            parts = raw.split()
            if len(parts) >= 6:
                atoms_z.append(int(parts[2]))
                atoms_coords.append(
                    [
                        _parse_float(parts[3]) * atoms_unit_scale,
                        _parse_float(parts[4]) * atoms_unit_scale,
                        _parse_float(parts[5]) * atoms_unit_scale,
                    ]
                )
        elif section == "gto":
            parts = raw.split()
            if len(parts) == 2 and parts[0].isdigit():
                current_atom_0 = int(parts[0]) - 1
            elif parts[0].lower() in ("s", "p", "sp", "d", "f", "g"):
                if current_atom_0 < 0:
                    raise ValueError(f"Molden [GTO] shell encountered before atom index: {raw!r}")
                stype = parts[0].lower()
                nprim_s = int(parts[1])
                exps_s: list[float] = []
                cs_s: list[float] = []
                cp_s: list[float] = []
                for _ in range(nprim_s):
                    while i < n_lines and not lines[i].strip():
                        i += 1
                    p_toks = lines[i].strip().split()
                    i += 1
                    exps_s.append(_parse_float(p_toks[0]))
                    cs_s.append(_parse_float(p_toks[1]))
                    if stype == "sp":
                        cp_s.append(_parse_float(p_toks[2]))
                if stype == "sp":
                    for ang_l, coeffs_l in ((0, cs_s), (1, cp_s)):
                        shell_centers.append(current_atom_0)
                        shell_ang_mom.append(ang_l)
                        prim_exps.extend(exps_s)
                        prim_coeffs.extend(coeffs_l)
                        shell_prim_offsets.append(len(prim_exps))
                else:
                    ang_l = _SHELL_LETTER_TO_L[stype]
                    shell_centers.append(current_atom_0)
                    shell_ang_mom.append(ang_l)
                    prim_exps.extend(exps_s)
                    prim_coeffs.extend(cs_s)
                    shell_prim_offsets.append(len(prim_exps))
        elif section == "mo":
            low = raw.lower()
            if (
                low.startswith("sym=")
                or low.startswith("ene=")
                or low.startswith("spin=")
                or low.startswith("occup=")
            ):
                if not mo_cols or len(mo_cols[-1]) > 0:
                    mo_spins.append("alpha")
                    mo_occs.append(0.0)
                    mo_cols.append({})
                if low.startswith("spin="):
                    val = raw.split("=", 1)[1].strip().lower()
                    mo_spins[-1] = "beta" if "beta" in val else "alpha"
                elif low.startswith("occup="):
                    mo_occs[-1] = _parse_float(raw.split("=", 1)[1].strip())
            else:
                parts = raw.split()
                if len(parts) == 2 and parts[0].isdigit():
                    if not mo_cols:
                        mo_spins.append("alpha")
                        mo_occs.append(0.0)
                        mo_cols.append({})
                    mo_cols[-1][int(parts[0]) - 1] = _parse_float(parts[1])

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

    # Build source MO matrix (nao, nmo)
    nmo_tot = len(mo_cols)
    c_src = np.zeros((nao, nmo_tot), dtype=np.float64)
    for m_idx, col_map in enumerate(mo_cols):
        for ao_idx, cval in col_map.items():
            if 0 <= ao_idx < nao:
                c_src[ao_idx, m_idx] = cval

    c_dst, _ = transform_mo_and_dm(t_mat, mo_coeff=c_src)
    assert c_dst is not None

    has_beta = any(sp == "beta" for sp in mo_spins)
    is_restricted = (not has_beta) and any(o > 1.0 + 1e-6 for o in mo_occs)

    if is_restricted:
        mo_ca = np.ascontiguousarray(c_dst, dtype=np.float64)
        mo_cb = mo_ca.copy()
        mo_oa = np.ascontiguousarray(0.5 * np.asarray(mo_occs, dtype=np.float64), dtype=np.float64)
        mo_ob = mo_oa.copy()
    else:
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

    dm_a = np.ascontiguousarray((mo_ca * mo_oa[None, :]) @ mo_ca.T, dtype=np.float64)
    dm_b = (
        dm_a.copy()
        if is_restricted
        else np.ascontiguousarray((mo_cb * mo_ob[None, :]) @ mo_cb.T, dtype=np.float64)
    )
    n_alpha = float(np.sum(mo_oa))
    n_beta = float(np.sum(mo_ob))

    # Molden GTO contraction normalization: try standard raw_unit first; if ORCA/dialect
    # pre-multiplied radial norms into prim_coeffs, verify via exact overlap audit.
    last_err: Exception | None = None
    for norm_conv in ("raw_unit", "pyscf_radial"):
        basis_dict: dict[str, Any] = {
            "shell_centers": np.array(shell_centers, dtype=np.int32),
            "shell_ang_mom": sh_l_arr,
            "shell_is_spherical": shell_is_sph,
            "shell_prim_offsets": np.array(shell_prim_offsets, dtype=np.int32),
            "prim_exponents": np.array(prim_exps, dtype=np.float64),
            "prim_coeffs": np.array(prim_coeffs, dtype=np.float64),
            "ao_ordering": "pyscf_cart",
            "spherical_convention": "pyscf_sph",
            "normalization_convention": norm_conv,
            "nao": nao,
        }
        ovlp = compute_ao_overlap(coords, basis_dict)
        data: dict[str, Any] = {
            "system": {
                "atomic_numbers": z_int,
                "nuclear_charges": z_chg,
                "coords_bohr": coords,
                "net_charge": float(np.sum(z_chg)) - (n_alpha + n_beta),
                "spin_mult": round(abs(n_alpha - n_beta)) + 1,
                "nuclear_repulsion": _compute_vnn(z_chg, coords),
                "method": f"molden:{resolved_dialect}",
                "reference_e_total": float("nan"),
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
                "n_alpha": n_alpha,
                "n_beta": n_beta,
                "is_restricted": is_restricted,
                "is_complex": False,
                "method": f"molden:{resolved_dialect}",
                "functional_id": "",
            },
            "metadata": {
                "source_format": "molden",
                "dialect": resolved_dialect,
                "normalization_convention": norm_conv,
            },
        }
        try:
            audit_wavefunction_data(data, tol_tr=tol_audit, tol_ortho=tol_audit)
            return data
        except ValueError as exc:
            last_err = exc

    assert last_err is not None
    raise last_err
