"""Fast vectorized volumetric grid readers for .cube, VASP CHGCAR/AECCAR/ELFCAR, and .xsf."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..._common import ANGSTROM_TO_BOHR, SYMBOL_TO_Z


def _symbol_to_z(sym: str) -> int:
    clean = "".join(ch for ch in sym.strip() if ch.isalpha())
    if not clean:
        raise ValueError(f"Cannot parse element symbol {sym!r}")
    z = SYMBOL_TO_Z.get(clean.upper())
    if z is None:
        raise ValueError(f"Unknown element symbol {sym!r}")
    return z


def read_cube(
    path: str | Path,
    *,
    pbc: tuple[bool, bool, bool] = (True, True, True),
    is_density: bool = True,
) -> dict[str, Any]:
    """Read a Gaussian ``.cube`` volumetric grid into Bohr units (C-order ``(nx, ny, nz)``)."""
    src = Path(path)
    with src.open("r", encoding="utf-8", errors="replace") as fh:
        comment1 = fh.readline().strip()
        comment2 = fh.readline().strip()

        hdr = fh.readline().split()
        natom_raw = int(hdr[0])
        natom = abs(natom_raw)
        origin = np.array([float(hdr[1]), float(hdr[2]), float(hdr[3])], dtype=np.float64)

        counts = np.zeros(3, dtype=np.int32)
        step_vecs = np.zeros((3, 3), dtype=np.float64)
        neg_axes = 0
        for ax in range(3):
            parts = fh.readline().split()
            ni = int(parts[0])
            scale = ANGSTROM_TO_BOHR if ni < 0 else 1.0
            if ni < 0:
                neg_axes += 1
            counts[ax] = abs(ni)
            step_vecs[ax, :] = (
                np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
                * scale
            )

        coord_scale = ANGSTROM_TO_BOHR if neg_axes == 3 else 1.0
        origin = origin * coord_scale

        z_int = np.zeros(natom, dtype=np.int32)
        z_chg = np.zeros(natom, dtype=np.float64)
        coords = np.zeros((natom, 3), dtype=np.float64)
        for i in range(natom):
            parts = fh.readline().split()
            z_int[i] = int(parts[0])
            z_chg[i] = float(parts[1]) if float(parts[1]) > 0.0 else float(z_int[i])
            coords[i, :] = (
                np.array([float(parts[2]), float(parts[3]), float(parts[4])], dtype=np.float64)
                * coord_scale
                - origin
            )

        if natom_raw < 0:
            # Skip MO index header line(s)
            mo_hdr = fh.readline().split()
            n_mo = int(mo_hdr[0])
            have = len(mo_hdr) - 1
            while have < n_mo:
                have += len(fh.readline().split())

        raw_text = fh.read()

    nx, ny, nz = int(counts[0]), int(counts[1]), int(counts[2])
    npts = nx * ny * nz
    vals = np.fromstring(raw_text, dtype=np.float64, sep=" ")
    if vals.size < npts:
        raise ValueError(f"{src.name}: expected {npts} grid values, found {vals.size}")
    grid_vals = np.ascontiguousarray(vals[:npts].reshape((nx, ny, nz)), dtype=np.float64)

    lattice = np.ascontiguousarray(step_vecs * counts[:, None], dtype=np.float64)
    vol = abs(float(np.linalg.det(lattice)))
    n_tot = float(np.sum(grid_vals) * vol / npts) if is_density else float(np.sum(z_chg))

    return {
        "system": {
            "atomic_numbers": z_int,
            "nuclear_charges": z_chg,
            "coords_bohr": coords,
            "lattice_bohr": lattice,
            "pbc": (bool(pbc[0]), bool(pbc[1]), bool(pbc[2])),
            "net_charge": float(np.sum(z_chg)) - n_tot,
            "spin_mult": 1,
            "nuclear_repulsion": 0.0,
            "method": "cube",
        },
        "grid": {
            "rho_a": np.ascontiguousarray(0.5 * grid_vals, dtype=np.float64),
            "rho_b": np.ascontiguousarray(0.5 * grid_vals, dtype=np.float64),
            "raw_grid": grid_vals,
            "is_restricted": True,
            "source_format": "cube",
        },
        "electronic": {
            "n_alpha": 0.5 * n_tot,
            "n_beta": 0.5 * n_tot,
            "is_restricted": True,
            "is_complex": False,
            "method": "cube",
        },
        "metadata": {
            "source_format": "cube",
            "origin_bohr": origin.tolist(),
            "comments": [comment1, comment2],
            "grid_shape": (nx, ny, nz),
        },
    }


def read_vasp_grid(
    path: str | Path,
    *,
    kind: str = "auto",
    species: Sequence[str | int] | None = None,
    pbc: tuple[bool, bool, bool] = (True, True, True),
) -> dict[str, Any]:
    """Read VASP 4/5 ``CHGCAR``, ``AECCAR0``, ``AECCAR2``, ``ELFCAR``, or ``LOCPOT``.

    Charge density files (``CHGCAR``, ``CHG``, ``AECCAR*``, ``PARCHG``) are divided by the
    unit-cell volume in Bohr^3 so ``rho_a + rho_b`` integrates directly to ``N_e``.
    ``ELFCAR`` and ``LOCPOT`` are preserved unscaled.
    """
    src = Path(path)
    name_up = src.name.upper()
    if kind == "auto":
        if "ELF" in name_up:
            resolved_kind = "elfcar"
        elif "LOCPOT" in name_up:
            resolved_kind = "locpot"
        elif "AECCAR" in name_up:
            resolved_kind = "aeccar"
        else:
            resolved_kind = "chgcar"
    else:
        resolved_kind = kind.strip().lower()

    is_charge = resolved_kind in ("chgcar", "chg", "aeccar", "charge", "parchg")

    with src.open("r", encoding="utf-8", errors="replace") as fh:
        comment = fh.readline().strip()
        scale_raw = float(fh.readline().split()[0])
        lat_ang = np.array(
            [[float(x) for x in fh.readline().split()[:3]] for _ in range(3)], dtype=np.float64
        )
        if scale_raw < 0.0:
            vol_raw = abs(float(np.linalg.det(lat_ang)))
            lat_ang *= (abs(scale_raw) / vol_raw) ** (1.0 / 3.0)
        else:
            lat_ang *= scale_raw
        lattice = np.ascontiguousarray(lat_ang * ANGSTROM_TO_BOHR, dtype=np.float64)

        toks = fh.readline().split()
        try:
            counts_species = [int(t) for t in toks]
            # VASP 4 format (no species symbol line)
            if species is not None:
                spec_z = [s if isinstance(s, int) else _symbol_to_z(str(s)) for s in species]
            else:
                # Fallback: try parsing symbols from comment line
                ctoks = comment.split()
                if len(ctoks) >= len(counts_species):
                    try:
                        spec_z = [_symbol_to_z(t) for t in ctoks[: len(counts_species)]]
                    except ValueError:
                        spec_z = list(range(1, len(counts_species) + 1))
                else:
                    spec_z = list(range(1, len(counts_species) + 1))
        except ValueError:
            # VASP 5 format: element symbols followed by integer counts
            spec_z = [_symbol_to_z(t) for t in toks]
            counts_species = [int(t) for t in fh.readline().split()]

        if len(spec_z) != len(counts_species):
            raise ValueError(
                f"{src.name}: species count ({len(spec_z)}) != "
                f"atom count list ({len(counts_species)})"
            )
        z_int = np.array(
            [z for z, n in zip(spec_z, counts_species, strict=True) for _ in range(n)],
            dtype=np.int32,
        )
        natom = int(z_int.size)

        mode_line = fh.readline().strip()
        if mode_line and mode_line[0].lower() == "s":
            # Optional "Selective dynamics" line
            mode_line = fh.readline().strip()
        is_direct = mode_line[0].lower() == "d"

        coords_raw = np.zeros((natom, 3), dtype=np.float64)
        for i in range(natom):
            parts = fh.readline().split()
            coords_raw[i, :] = [float(parts[0]), float(parts[1]), float(parts[2])]

        if is_direct:
            coords = np.ascontiguousarray(coords_raw @ lattice, dtype=np.float64)
        else:
            cscale = scale_raw if scale_raw > 0.0 else 1.0
            coords = np.ascontiguousarray(coords_raw * cscale * ANGSTROM_TO_BOHR, dtype=np.float64)

        # Skip blank line(s) before grid dimensions
        dim_line = fh.readline()
        while dim_line and not dim_line.strip():
            dim_line = fh.readline()
        nx, ny, nz = (int(x) for x in dim_line.split()[:3])
        npts = nx * ny * nz

        def _read_vasp_block(strict: bool) -> np.ndarray | None:
            flat = np.empty(npts, dtype=np.float64)
            filled = 0
            cols_per_line = 0
            while filled < npts:
                rem = npts - filled
                if cols_per_line > 0 and rem >= cols_per_line * 2:
                    n_lines = min(4096, rem // cols_per_line)
                    buf = "".join(fh.readline() for _ in range(n_lines))
                    if not buf:
                        break
                    arr = np.fromstring(buf, dtype=np.float64, sep=" ")
                    if arr.size == 0:
                        break
                else:
                    line = fh.readline()
                    if not line:
                        break
                    arr = np.fromstring(line, dtype=np.float64, sep=" ")
                    if arr.size == 0:
                        continue
                    if cols_per_line == 0:
                        cols_per_line = int(arr.size)
                take = min(int(arr.size), npts - filled)
                flat[filled : filled + take] = arr[:take]
                filled += take
            if filled < npts:
                if strict:
                    raise ValueError(f"{src.name}: truncated primary grid ({filled}/{npts})")
                return None
            return np.ascontiguousarray(flat.reshape((nz, ny, nx)).transpose(2, 1, 0))

        # Read primary grid (VASP Fortran order: x fastest, y middle, z slowest)
        grid1 = _read_vasp_block(strict=True)
        assert grid1 is not None

        # Check for optional second spin block (rho_up - rho_dn in CHGCAR, or beta ELF in ELFCAR)
        grid2: np.ndarray | None = None
        if resolved_kind in ("chgcar", "chg", "elfcar", "parchg"):
            while True:
                line = fh.readline()
                if not line:
                    break
                st = line.strip()
                if not st:
                    continue
                parts = st.split()
                if len(parts) == 3:
                    try:
                        gx, gy, gz = int(parts[0]), int(parts[1]), int(parts[2])
                    except ValueError:
                        continue
                    if (gx, gy, gz) == (nx, ny, nz):
                        grid2 = _read_vasp_block(strict=False)
                        break

    vol = abs(float(np.linalg.det(lattice)))
    if is_charge:
        rho_tot = grid1 / vol
        if grid2 is not None:
            rho_mag = grid2 / vol
            rho_a = np.ascontiguousarray(0.5 * (rho_tot + rho_mag), dtype=np.float64)
            rho_b = np.ascontiguousarray(0.5 * (rho_tot - rho_mag), dtype=np.float64)
            is_restricted = False
        else:
            rho_a = np.ascontiguousarray(0.5 * rho_tot, dtype=np.float64)
            rho_b = rho_a.copy()
            is_restricted = True
        n_alpha = float(np.sum(rho_a) * vol / npts)
        n_beta = float(np.sum(rho_b) * vol / npts)
    else:
        if grid2 is not None:
            rho_a = grid1
            rho_b = grid2
            is_restricted = False
        else:
            rho_a = grid1
            rho_b = grid1.copy()
            is_restricted = True
        n_alpha = 0.5 * float(np.sum(z_int))
        n_beta = n_alpha

    z_chg = z_int.astype(np.float64)
    return {
        "system": {
            "atomic_numbers": z_int,
            "nuclear_charges": z_chg,
            "coords_bohr": coords,
            "lattice_bohr": lattice,
            "pbc": (bool(pbc[0]), bool(pbc[1]), bool(pbc[2])),
            "net_charge": float(np.sum(z_chg)) - (n_alpha + n_beta),
            "spin_mult": max(1, round(abs(n_alpha - n_beta)) + 1),
            "nuclear_repulsion": 0.0,
            "method": f"vasp_{resolved_kind}",
        },
        "grid": {
            "rho_a": rho_a,
            "rho_b": rho_b,
            "raw_grid": grid1 / vol if is_charge else grid1,
            "is_restricted": is_restricted,
            "source_format": f"vasp_{resolved_kind}",
        },
        "electronic": {
            "n_alpha": n_alpha,
            "n_beta": n_beta,
            "is_restricted": is_restricted,
            "is_complex": False,
            "method": f"vasp_{resolved_kind}",
        },
        "metadata": {
            "source_format": f"vasp_{resolved_kind}",
            "vasp_kind": resolved_kind,
            "comment": comment,
            "grid_shape": (nx, ny, nz),
            "is_charge_density": is_charge,
        },
    }


def read_xsf(
    path: str | Path,
    *,
    grid_index: int = 0,
    pbc: tuple[bool, bool, bool] | None = None,
    is_density: bool = True,
) -> dict[str, Any]:
    """Read an XCrySDen ``.xsf`` file (CRYSTAL/SLAB/POLYMER/MOLECULE + DATAGRID_3D).

    Strips XCrySDen's redundant periodic endpoint planes ``(nx+1, ny+1, nz+1) -> (nx, ny, nz)``
    on periodic axes so FFT and periodic B-spline evaluations remain exact.
    """
    src = Path(path)
    lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
    nlines = len(lines)

    detected_pbc: tuple[bool, bool, bool] = (True, True, True)
    primvec: np.ndarray | None = None
    z_list: list[int] = []
    coords_list: list[list[float]] = []

    grids_found: list[tuple[str, tuple[int, int, int], np.ndarray, np.ndarray, np.ndarray]] = []

    i = 0
    while i < nlines:
        tok = lines[i].strip()
        up = tok.upper()
        if not tok or tok.startswith("#"):
            i += 1
            continue
        if up == "CRYSTAL":
            detected_pbc = (True, True, True)
        elif up == "SLAB":
            detected_pbc = (True, True, False)
        elif up == "POLYMER":
            detected_pbc = (True, False, False)
        elif up in ("MOLECULE", "ATOMS"):
            detected_pbc = (False, False, False)
            if up == "ATOMS":
                i += 1
                while i < nlines:
                    parts = lines[i].split()
                    if not parts or parts[0].upper().startswith(("BEGIN_", "PRIM", "CONV")):
                        i -= 1
                        break
                    z_list.append(int(parts[0]) if parts[0].isdigit() else _symbol_to_z(parts[0]))
                    coords_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    i += 1
        elif up.startswith("PRIMVEC"):
            primvec = np.array(
                [[float(x) for x in lines[i + 1 + r].split()[:3]] for r in range(3)],
                dtype=np.float64,
            )
            i += 3
        elif up.startswith("PRIMCOORD"):
            natom = int(lines[i + 1].split()[0])
            z_list.clear()
            coords_list.clear()
            for a in range(natom):
                parts = lines[i + 2 + a].split()
                z_list.append(int(parts[0]) if parts[0].isdigit() else _symbol_to_z(parts[0]))
                coords_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
            i += 1 + natom
        elif up.startswith("BEGIN_DATAGRID_3D") or up.startswith("DATAGRID_3D"):
            label = tok
            nx, ny, nz = (int(x) for x in lines[i + 1].split()[:3])
            origin = np.array([float(x) for x in lines[i + 2].split()[:3]], dtype=np.float64)
            span = np.array(
                [[float(x) for x in lines[i + 3 + r].split()[:3]] for r in range(3)],
                dtype=np.float64,
            )
            i += 6
            val_lines: list[str] = []
            while i < nlines and not lines[i].strip().upper().startswith("END_DATAGRID_3D"):
                val_lines.append(lines[i])
                i += 1
            raw = np.fromstring(" ".join(val_lines), dtype=np.float64, sep=" ")
            npts = nx * ny * nz
            if raw.size < npts:
                raise ValueError(f"{src.name}: truncated DATAGRID_3D ({raw.size}/{npts})")
            # XSF stores Fortran order (x fastest, z slowest)
            arr3 = np.ascontiguousarray(raw[:npts].reshape((nz, ny, nx)).transpose(2, 1, 0))
            grids_found.append((label, (nx, ny, nz), origin, span, arr3))
        i += 1

    if not grids_found:
        raise ValueError(f"{src.name}: no DATAGRID_3D block found")
    if not (0 <= grid_index < len(grids_found)):
        raise IndexError(f"grid_index={grid_index} out of range for {len(grids_found)} grids")

    label, _, origin_ang, span_ang, grid_raw = grids_found[grid_index]
    pbc_flags = detected_pbc if pbc is None else (bool(pbc[0]), bool(pbc[1]), bool(pbc[2]))

    # Strip redundant general-grid periodic endpoint planes (n+1 -> n)
    slices = [
        slice(0, grid_raw.shape[ax] - 1)
        if (pbc_flags[ax] and grid_raw.shape[ax] > 1)
        else slice(None)
        for ax in range(3)
    ]
    grid_vals = np.ascontiguousarray(grid_raw[slices[0], slices[1], slices[2]], dtype=np.float64)

    lat_ang = span_ang if primvec is None else primvec
    lattice = np.ascontiguousarray(lat_ang * ANGSTROM_TO_BOHR, dtype=np.float64)
    origin_bohr = origin_ang * ANGSTROM_TO_BOHR

    z_int = np.asarray(z_list, dtype=np.int32)
    z_chg = z_int.astype(np.float64)
    coords = (
        np.ascontiguousarray(
            np.asarray(coords_list, dtype=np.float64) * ANGSTROM_TO_BOHR - origin_bohr
        )
        if coords_list
        else np.zeros((0, 3), dtype=np.float64)
    )

    vol = abs(float(np.linalg.det(lattice)))
    npts_eff = int(grid_vals.size)
    n_tot = float(np.sum(grid_vals) * vol / npts_eff) if is_density else float(np.sum(z_chg))

    return {
        "system": {
            "atomic_numbers": z_int,
            "nuclear_charges": z_chg,
            "coords_bohr": coords,
            "lattice_bohr": lattice,
            "pbc": pbc_flags,
            "net_charge": float(np.sum(z_chg)) - n_tot,
            "spin_mult": 1,
            "nuclear_repulsion": 0.0,
            "method": "xsf",
        },
        "grid": {
            "rho_a": np.ascontiguousarray(0.5 * grid_vals, dtype=np.float64),
            "rho_b": np.ascontiguousarray(0.5 * grid_vals, dtype=np.float64),
            "raw_grid": grid_vals,
            "is_restricted": True,
            "source_format": "xsf",
        },
        "electronic": {
            "n_alpha": 0.5 * n_tot,
            "n_beta": 0.5 * n_tot,
            "is_restricted": True,
            "is_complex": False,
            "method": "xsf",
        },
        "metadata": {
            "source_format": "xsf",
            "grid_label": label,
            "origin_bohr": origin_bohr.tolist(),
            "grid_shape": tuple(int(s) for s in grid_vals.shape),
        },
    }
