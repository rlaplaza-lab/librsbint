"""High-level Periodic Boundary Conditions (0D/1D/2D slab/3D solid) API.

Provides:
  - :class:`PeriodicGrid`: periodic/slab 3D C^2 B-spline density, tau, and Bloch-orbital handle.
  - :class:`PeriodicWavefunction`: unified context manager for PySCF-PBC (periodic GTOs),
    Quantum ESPRESSO ``.save`` / VASP ``WAVECAR`` (plane waves), and volumetric grids
    (``.cube``, VASP ``CHGCAR``/``AECCAR*``/``ELFCAR``, XCrySDen ``.xsf``).
  - :class:`YTResults`, :class:`BlochDelocResults`, :class:`PeriodicIQAResults`.
  - Factory loaders: :func:`from_pyscf_pbc`, :func:`from_cube`, :func:`from_vasp`,
    :func:`from_xsf`, :func:`from_qe`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ._common import NUCLEUS_MATCH_TOL_BOHR, element_symbol, resolve_norm_mode
from ._ffi import _OwnedHandle, check_status, get_ffi_and_lib
from .adapters.pbc import (
    extract_pyscf_pbc_data,
    read_cube,
    read_qe_save,
    read_vasp_grid,
    read_vasp_wavecar,
    read_xsf,
)
from .basins import Partition
from .integrate import Grid, _check_max_basins, integrate_1e
from .io import read_state_hdf5, write_data_hdf5
from .iqa import DFT_FUNCTIONAL_EXX, DFT_FUNCTIONAL_PRESETS
from .model import ElectronicState, GaussianBasis, System


def _to_f_grid3(arr: np.ndarray) -> np.ndarray:
    """Convert C-order ``(nx, ny, nz)`` to C-order ``(nz, ny, nx)`` == F-order ``(nx, ny, nz)``."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 3:
        raise ValueError(f"Expected 3D grid (nx, ny, nz), got shape {a.shape}")
    return np.ascontiguousarray(a.transpose(2, 1, 0), dtype=np.float64)


def _exact_mic_dists(
    system: System,
    targets: np.ndarray,
    ref_point: np.ndarray,
) -> np.ndarray:
    """Exact minimum-image distances from ``ref_point`` to ``targets`` (handles triclinic cells)."""
    diff = targets - ref_point[None, :]
    lat = system.lattice_bohr
    pbc = system.pbc
    if lat is None or not any(pbc):
        return np.linalg.norm(diff, axis=1)
    lat_inv = np.linalg.inv(lat)
    frac = diff @ lat_inv
    for ax in range(3):
        if pbc[ax]:
            frac[:, ax] -= np.round(frac[:, ax])
    r0 = (-1, 0, 1) if pbc[0] else (0,)
    r1 = (-1, 0, 1) if pbc[1] else (0,)
    r2 = (-1, 0, 1) if pbc[2] else (0,)
    best_d2 = np.full(targets.shape[0], np.inf, dtype=np.float64)
    for s0 in r0:
        for s1 in r1:
            for s2 in r2:
                shifted = (frac + np.array([s0, s1, s2], dtype=np.float64)[None, :]) @ lat
                d2 = np.einsum("ij,ij->i", shifted, shifted)
                best_d2 = np.minimum(best_d2, d2)
    return np.sqrt(best_d2)


def _mic_labels_for_coords(system: System, coords: np.ndarray) -> list[str]:
    """Label basin attractors by nearest MIC nucleus (or NNA if outside match tolerance)."""
    best_for_atom: dict[int, tuple[float, int]] = {}
    for ib, pos in enumerate(coords):
        dists = _exact_mic_dists(system, system.coords_bohr, pos)
        k = int(np.argmin(dists))
        dk = float(dists[k])
        if dk < NUCLEUS_MATCH_TOL_BOHR and (k not in best_for_atom or dk < best_for_atom[k][0]):
            best_for_atom[k] = (dk, ib)
    ib_to_atom = {ib: k for k, (_, ib) in best_for_atom.items()}
    labels: list[str] = []
    nna = 0
    for ib in range(coords.shape[0]):
        if ib in ib_to_atom:
            k = ib_to_atom[ib]
            labels.append(f"{element_symbol(int(system.atomic_numbers[k]))}{k + 1}")
        else:
            nna += 1
            labels.append(f"NNA{nna}")
    return labels


class PeriodicGrid(_OwnedHandle):
    """Periodic/slab 3D tricubic C^2 B-spline grid handle (rho, optional tau & Bloch u_nk)."""

    def __init__(
        self,
        system: System,
        val_a: np.ndarray,
        val_b: np.ndarray | None = None,
    ) -> None:
        ffi, lib = get_ffi_and_lib()
        ga = np.asarray(val_a, dtype=np.float64)
        if ga.ndim != 3:
            raise ValueError(f"val_a must have shape (nx, ny, nz), got {ga.shape}")
        nx, ny, nz = (int(s) for s in ga.shape)
        ga_f = _to_f_grid3(ga)
        gb_f: np.ndarray | None = None
        if val_b is not None:
            gb = np.asarray(val_b, dtype=np.float64)
            if gb.shape != ga.shape:
                raise ValueError(f"val_b shape {gb.shape} != val_a shape {ga.shape}")
            gb_f = _to_f_grid3(gb)

        h_out = ffi.new("librsbint_handle_t *")
        check_status(
            lib.librsbint_create_periodic_grid(
                system.handle,
                nx,
                ny,
                nz,
                ffi.from_buffer("const double *", ga_f),
                ffi.from_buffer("const double *", gb_f) if gb_f is not None else ffi.NULL,
                h_out,
            )
        )
        self._handle = int(h_out[0])
        self.shape = (nx, ny, nz)
        self.is_restricted = gb_f is None

    def set_tau(self, tau_a: np.ndarray, tau_b: np.ndarray | None = None) -> None:
        """Attach precomputed exact kinetic energy density ``tau_a`` (and optional ``tau_b``)."""
        ffi, lib = get_ffi_and_lib()
        ta_f = _to_f_grid3(tau_a)
        if tuple(int(s) for s in np.asarray(tau_a).shape) != self.shape:
            raise ValueError(f"tau_a shape must match grid shape {self.shape}")
        tb_f = _to_f_grid3(tau_b) if tau_b is not None else None
        check_status(
            lib.librsbint_periodic_grid_set_tau(
                self.handle,
                ffi.from_buffer("const double *", ta_f),
                ffi.from_buffer("const double *", tb_f) if tb_f is not None else ffi.NULL,
            )
        )

    def set_bloch(
        self,
        kpts_cart: np.ndarray,
        k_weights: np.ndarray,
        occ_a: np.ndarray,
        u_a: np.ndarray,
        *,
        occ_b: np.ndarray | None = None,
        u_b: np.ndarray | None = None,
    ) -> None:
        """Attach complex cell-periodic Bloch orbitals ``u_nk(r)`` of shape ``(nk,nb,ux,uy,uz)``."""
        ffi, lib = get_ffi_and_lib()
        kpts = np.ascontiguousarray(kpts_cart, dtype=np.float64)
        kw = np.ascontiguousarray(k_weights, dtype=np.float64)
        oa = np.ascontiguousarray(occ_a, dtype=np.float64)
        ua = np.asarray(u_a, dtype=np.complex128)
        if ua.ndim != 5:
            raise ValueError(f"u_a must have shape (nk, nband, ux, uy, uz), got {ua.shape}")
        nk, nband_a, ux, uy, uz = (int(s) for s in ua.shape)
        if kpts.shape != (nk, 3) or kw.shape != (nk,) or oa.shape != (nk, nband_a):
            raise ValueError("kpts_cart, k_weights, occ_a shapes inconsistent with u_a")

        # (nk, nb, ux, uy, uz) -> (nk, nb, uz, uy, ux) C-order == (ux, uy, uz, nb, nk) F-order
        ua_f = np.ascontiguousarray(ua.transpose(0, 1, 4, 3, 2))
        ua_re = np.ascontiguousarray(ua_f.real, dtype=np.float64)
        ua_im = np.ascontiguousarray(ua_f.imag, dtype=np.float64)

        nband_b = 0
        ob = ub_re = ub_im = None
        if u_b is not None and occ_b is not None:
            ub = np.asarray(u_b, dtype=np.complex128)
            ob = np.ascontiguousarray(occ_b, dtype=np.float64)
            if ub.ndim != 5 or ub.shape[0] != nk or ub.shape[2:] != (ux, uy, uz):
                raise ValueError("u_b shape incompatible with u_a")
            nband_b = int(ub.shape[1])
            ub_f = np.ascontiguousarray(ub.transpose(0, 1, 4, 3, 2))
            ub_re = np.ascontiguousarray(ub_f.real, dtype=np.float64)
            ub_im = np.ascontiguousarray(ub_f.imag, dtype=np.float64)

        check_status(
            lib.librsbint_periodic_grid_set_bloch(
                self.handle,
                ux,
                uy,
                uz,
                nk,
                nband_a,
                ffi.from_buffer("const double *", kpts),
                ffi.from_buffer("const double *", kw),
                ffi.from_buffer("const double *", oa),
                ffi.from_buffer("const double *", ua_re),
                ffi.from_buffer("const double *", ua_im),
                nband_b,
                ffi.from_buffer("const double *", ob) if ob is not None else ffi.NULL,
                ffi.from_buffer("const double *", ub_re) if ub_re is not None else ffi.NULL,
                ffi.from_buffer("const double *", ub_im) if ub_im is not None else ffi.NULL,
            )
        )


@dataclass(frozen=True)
class YTResults:
    """Results of OpenMP parallel radix-sort Yu-Trinkle (2011) volumetric grid partitioning."""

    nbasins: int
    basin_labels: list[str]
    attractor_coords: np.ndarray
    attractor_values: np.ndarray
    volumes: np.ndarray
    ref_integrals: np.ndarray
    extra_integrals: dict[str, np.ndarray]
    n_active_voxels: int
    n_boundary_voxels: int
    n_vacuum_voxels: int
    vacuum_volume: float
    vacuum_ref_integral: float

    def summary(self) -> str:
        lines = [
            f"YT Grid Integration: {self.nbasins} basins "
            f"(active={self.n_active_voxels}, boundary={self.n_boundary_voxels}, "
            f"vacuum={self.n_vacuum_voxels})",
            f"{'Basin':<10s} {'Vol(bohr^3)':>14s} {'RefInt':>14s}"
            + "".join(f" {k:>14s}" for k in self.extra_integrals),
        ]
        for i in range(self.nbasins):
            row = (
                f"{self.basin_labels[i]:<10s} {self.volumes[i]:14.6f} {self.ref_integrals[i]:14.6f}"
            )
            for vals in self.extra_integrals.values():
                row += f" {vals[i]:14.6f}"
            lines.append(row)
        tot = (
            f"{'TOTAL':<10s} {float(np.sum(self.volumes)):14.6f} "
            f"{float(np.sum(self.ref_integrals)):14.6f}"
        )
        for vals in self.extra_integrals.values():
            tot += f" {float(np.sum(vals)):14.6f}"
        lines.append(tot)
        return "\n".join(lines)


@dataclass(frozen=True)
class BlochDelocResults:
    """Periodic Bloch localization indices lambda(A) and lattice-resolved delta(A_0, B_T)."""

    basin_ids: np.ndarray
    basin_labels: list[str]
    loc_idx: np.ndarray
    t_int: np.ndarray
    t_cart: np.ndarray
    deloc_t: np.ndarray

    @property
    def deloc_total(self) -> np.ndarray:
        """Lattice-summed delocalization matrix sum_T delta(A_0, B_T) (excluding self (A,0))."""
        nb = int(self.basin_ids.size)
        out = np.zeros((nb, nb), dtype=np.float64)
        for it in range(self.t_int.shape[0]):
            is_zero = bool(np.all(self.t_int[it] == 0))
            mat = self.deloc_t[it].copy()
            if is_zero:
                np.fill_diagonal(mat, 0.0)
            out += mat
        return out

    def sum_rule_residuals(self, populations: np.ndarray) -> np.ndarray:
        """Return ``lambda(A) + 0.5 * sum_{(B,T)!=(A,0)} delta(A_0, B_T) - N_A`` per basin."""
        dtot = self.deloc_total
        return self.loc_idx + 0.5 * np.sum(dtot, axis=1) - np.asarray(populations, dtype=np.float64)

    def summary(self) -> str:
        dtot = self.deloc_total
        lines = [
            f"Bloch Localization/Delocalization ({len(self.basin_labels)} basins, "
            f"{self.t_int.shape[0]} lattice vectors):"
        ]
        for i, lbl in enumerate(self.basin_labels):
            half_d = 0.5 * float(np.sum(dtot[i]))
            lines.append(
                f"  {lbl:<10s} lambda={self.loc_idx[i]:10.5f}  0.5*sum_delta={half_d:10.5f}"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class PeriodicIQAResults:
    """Periodic HF-IQA or Francisco (2016) DFT-IQA energy decomposition per unit cell."""

    method: str
    functional: str
    exxdiv: str
    basin_ids: np.ndarray
    basin_labels: list[str]
    populations: np.ndarray
    pop_alpha: np.ndarray
    pop_beta: np.ndarray
    kinetic_tau: np.ndarray
    kinetic_lap: np.ndarray
    j_pbc: np.ndarray
    v_en_pbc: np.ndarray
    j_self_bare: np.ndarray
    v_en_self: np.ndarray
    x_pbc: np.ndarray
    exc_semi_basin: np.ndarray | None
    lambda_scale: np.ndarray | None
    vxc_intra: np.ndarray
    vxc_inter: np.ndarray
    e_self: np.ndarray
    e_inter_lattice: np.ndarray
    e_kinetic: float
    e_hartree: float
    e_ven: float
    e_vnn: float
    e_exchange: float
    e_xc: float
    e_total: float
    e_assembled: float
    assembly_residual: float
    dft_additivity_residual: float

    def summary(self) -> str:
        hdr = (
            f"Periodic IQA ({self.method.upper()}, "
            f"functional={self.functional or 'HF'}, exxdiv={self.exxdiv})"
        )
        lines = [
            hdr,
            f"  E_kin={self.e_kinetic:+.8f}  E_ven={self.e_ven:+.8f}  E_H={self.e_hartree:+.8f}  "
            f"E_nn={self.e_vnn:+.8f}  E_xc={self.e_xc:+.8f}",
            f"  E_tot={self.e_total:+.8f}  E_assembled={self.e_assembled:+.8f}  "
            f"residual={self.assembly_residual:.2e} Eh",
            f"{'Basin':<10s} {'N_e':>10s} {'T_A':>12s} {'E_self':>14s} "
            f"{'0.5*E_lat':>14s} {'E_add':>14s}",
        ]
        for i, lbl in enumerate(self.basin_labels):
            e_add = self.e_self[i] + 0.5 * self.e_inter_lattice[i]
            lines.append(
                f"{lbl:<10s} {self.populations[i]:10.5f} {self.kinetic_tau[i]:12.6f} "
                f"{self.e_self[i]:14.6f} {0.5 * self.e_inter_lattice[i]:14.6f} {e_add:14.6f}"
            )
        return "\n".join(lines)


class PeriodicWavefunction:
    """Unified periodic wavefunction container for GTOs, plane waves, and volumetric grids."""

    def __init__(
        self,
        data: dict[str, Any],
        *,
        reference_grid: np.ndarray | None = None,
        tol_norm: float = 1e-5,
    ) -> None:
        self._data = data
        s = data["system"]
        self.system = System(
            atomic_numbers=s["atomic_numbers"],
            coords_bohr=s["coords_bohr"],
            nuclear_charges=s["nuclear_charges"],
            net_charge=float(s["net_charge"]),
            spin_mult=int(s["spin_mult"]),
            lattice_bohr=s["lattice_bohr"],
            pbc=s.get("pbc", (True, True, True)),
        )
        self.basis: GaussianBasis | None = None
        self.periodic_grid: PeriodicGrid | None = None
        self.ref_periodic_grid: PeriodicGrid | None = None
        self._raw_rho_a: np.ndarray | None = None
        self._raw_rho_b: np.ndarray | None = None
        self._raw_ref_grid: np.ndarray | None = None

        try:
            if "basis" in data and data["basis"] is not None:
                b = data["basis"]
                e = data["electronic"]
                self.basis = GaussianBasis(
                    coords_bohr=s["coords_bohr"],
                    shell_centers=b["shell_centers"],
                    shell_ang_mom=b["shell_ang_mom"],
                    shell_is_spherical=b["shell_is_spherical"],
                    shell_prim_offsets=b["shell_prim_offsets"],
                    prim_exponents=b["prim_exponents"],
                    prim_coeffs=b["prim_coeffs"],
                    norm_mode=resolve_norm_mode(b),
                )
                self.basis.set_lattice(self.system)
                self.state = ElectronicState.from_bloch(
                    self.basis,
                    kpts_cart=e["kpts_cart"],
                    k_weights=e["k_weights"],
                    overlap_k=e["overlap_k"],
                    dm_k_alpha=e["dm_k_alpha"],
                    dm_k_beta=e["dm_k_beta"],
                    n_alpha=float(e["n_alpha"]),
                    n_beta=float(e["n_beta"]),
                    is_restricted=bool(e.get("is_restricted", False)),
                    mo_k_alpha=e.get("mo_k_alpha"),
                    mo_occ_k_alpha=e.get("mo_occ_k_alpha"),
                    mo_k_beta=e.get("mo_k_beta"),
                    mo_occ_k_beta=e.get("mo_occ_k_beta"),
                    tol_norm=tol_norm,
                )
            elif "grid" in data and data["grid"] is not None:
                g = data["grid"]
                e = data["electronic"]
                rho_a = np.asarray(g["rho_a"], dtype=np.float64)
                is_res = bool(g.get("is_restricted", True))
                rho_b_raw = rho_a if is_res else np.asarray(g["rho_b"], dtype=np.float64)
                self._raw_rho_a = rho_a
                self._raw_rho_b = rho_b_raw
                # Unpolarized PeriodicGrid stores total rho and splits 0.5 in Fortran
                if is_res:
                    self.periodic_grid = PeriodicGrid(self.system, rho_a + rho_b_raw, None)
                else:
                    self.periodic_grid = PeriodicGrid(self.system, rho_a, rho_b_raw)
                if g.get("tau_a") is not None:
                    ta = np.asarray(g["tau_a"], dtype=np.float64)
                    if is_res:
                        tb = (
                            ta
                            if g.get("tau_b") is None
                            else np.asarray(g["tau_b"], dtype=np.float64)
                        )
                        self.periodic_grid.set_tau(ta + tb, None)
                    else:
                        self.periodic_grid.set_tau(ta, g.get("tau_b"))
                if g.get("u_a") is not None and g.get("kpts_cart") is not None:
                    self.periodic_grid.set_bloch(
                        kpts_cart=g["kpts_cart"],
                        k_weights=g["k_weights"],
                        occ_a=g["occ_a"],
                        u_a=g["u_a"],
                        occ_b=None if is_res else g.get("occ_b"),
                        u_b=None if is_res else g.get("u_b"),
                    )
                self.state = ElectronicState.from_grid(
                    self.periodic_grid,
                    n_alpha=float(e["n_alpha"]),
                    n_beta=float(e["n_beta"]),
                    is_restricted=is_res,
                )
            else:
                raise ValueError("PeriodicWavefunction requires either 'basis' or 'grid' in data")

            if reference_grid is not None:
                self._raw_ref_grid = np.ascontiguousarray(reference_grid, dtype=np.float64)
                self.ref_periodic_grid = PeriodicGrid(self.system, self._raw_ref_grid)
        except Exception:
            with contextlib.suppress(Exception):
                self.close()
            raise

        self.metadata: dict[str, Any] = dict(data.get("metadata") or {})
        self.metadata.setdefault("method", str(s.get("method", "unknown")))
        self.metadata.setdefault(
            "reference_e_total", float(s.get("reference_e_total", float("nan")))
        )

    @property
    def is_grid(self) -> bool:
        return self.periodic_grid is not None

    def eval_fields(
        self,
        pts_bohr: np.ndarray,
        *,
        grad: bool = False,
        tau: bool = False,
        lap: bool = False,
        elf: bool = False,
    ) -> dict[str, np.ndarray]:
        return self.state.eval_fields(self.basis, pts_bohr, grad=grad, tau=tau, lap=lap, elf=elf)

    def partition(
        self,
        field: str = "aim",
        *,
        reference_grid: PeriodicGrid | np.ndarray | None = None,
        ngrid_axis: int = 11,
        use_log_flow: bool | None = None,
        **kwargs: Any,
    ) -> Partition:
        """Build a periodic real-space :class:`Partition` (from field or reference grid)."""
        if reference_grid is not None:
            if isinstance(reference_grid, PeriodicGrid):
                return Partition.from_grid(
                    self.system,
                    reference_grid,
                    ngrid_axis=ngrid_axis,
                    use_log_flow=True if use_log_flow is None else bool(use_log_flow),
                )
            pg = PeriodicGrid(self.system, np.asarray(reference_grid, dtype=np.float64))
            try:
                return Partition.from_grid(
                    self.system,
                    pg,
                    ngrid_axis=ngrid_axis,
                    use_log_flow=True if use_log_flow is None else bool(use_log_flow),
                    owns_grid=True,
                )
            except Exception:
                pg.close()
                raise

        key = field.strip().lower()
        if key in ("aim", "qtaim", "rho", "density") and self.ref_periodic_grid is not None:
            return Partition.from_grid(
                self.system,
                self.ref_periodic_grid,
                ngrid_axis=ngrid_axis,
                use_log_flow=True if use_log_flow is None else bool(use_log_flow),
            )
        return Partition.from_field(self, field, ngrid_axis=ngrid_axis, **kwargs)

    def grid(self, partition: Partition, **kwargs: Any) -> Grid:
        """Build an anisotropic vacuum-culled adaptive octree :class:`Grid` in the unit cell."""
        return Grid.build(self, partition, **kwargs)

    def integrate_1e(self, grid: Grid, partition: Partition, **kwargs: Any) -> dict[str, Any]:
        """Integrate 1e basin observables (N_A, T_A(tau), T_A(lap), V_en, dipoles)."""
        kwargs.setdefault("use_symmetry", False)
        return integrate_1e(grid, partition, self, **kwargs)

    def integrate_yt(
        self,
        *,
        ref_grid: np.ndarray | None = None,
        extra_grids: Mapping[str, np.ndarray] | None = None,
        rho_vac: float = 1e-10,
        merge_tol: float = 1e-12,
        max_basins: int = 1024,
    ) -> YTResults:
        """Run OpenMP parallel radix-sort Yu-Trinkle (2011) integration on volumetric grids."""
        ffi, lib = get_ffi_and_lib()
        if ref_grid is not None:
            rgrid = np.asarray(ref_grid, dtype=np.float64)
        elif self._raw_ref_grid is not None:
            rgrid = self._raw_ref_grid
        elif self._raw_rho_a is not None and self._raw_rho_b is not None:
            rgrid = self._raw_rho_a + self._raw_rho_b
        else:
            raise ValueError(
                "integrate_yt requires a volumetric grid wavefunction or explicit ref_grid"
            )

        nx, ny, nz = (int(s) for s in rgrid.shape)
        ref_f = _to_f_grid3(rgrid)

        extra_names: list[str] = []
        if extra_grids is not None:
            extra_names = list(extra_grids.keys())
            ex_list = []
            for name in extra_names:
                eg = np.asarray(extra_grids[name], dtype=np.float64)
                if eg.shape != (nx, ny, nz):
                    raise ValueError(f"extra_grids[{name!r}] shape {eg.shape} != {(nx, ny, nz)}")
                ex_list.append(_to_f_grid3(eg))
            ex_buf: np.ndarray | None = (
                np.ascontiguousarray(np.stack(ex_list, axis=0), dtype=np.float64)
                if ex_list
                else None
            )
        elif (
            self._raw_rho_a is not None
            and self._raw_rho_b is not None
            and (ref_grid is not None or self._raw_ref_grid is not None)
        ):
            # Integrate valence rho on the reference grid (e.g. AECCAR0+AECCAR2)
            extra_names = ["rho"]
            ex_buf = np.ascontiguousarray(
                _to_f_grid3(self._raw_rho_a + self._raw_rho_b)[None, :, :, :],
                dtype=np.float64,
            )
        else:
            ex_buf = None

        n_extra = len(extra_names)
        out_nb = ffi.new("int32_t *")
        attr_coords = np.zeros((max_basins, 3), dtype=np.float64)
        attr_vals = np.zeros(max_basins, dtype=np.float64)
        vols = np.zeros(max_basins, dtype=np.float64)
        ref_ints = np.zeros(max_basins, dtype=np.float64)
        extra_ints = np.zeros((max(1, n_extra), max_basins), dtype=np.float64)
        stats = np.zeros(5, dtype=np.float64)

        check_status(
            lib.librsbint_yt_integrate_grid(
                self.system.handle,
                nx,
                ny,
                nz,
                ffi.from_buffer("const double *", ref_f),
                n_extra,
                ffi.from_buffer("const double *", ex_buf) if ex_buf is not None else ffi.NULL,
                float(rho_vac),
                float(merge_tol),
                int(max_basins),
                out_nb,
                ffi.from_buffer("double *", attr_coords),
                ffi.from_buffer("double *", attr_vals),
                ffi.from_buffer("double *", vols),
                ffi.from_buffer("double *", ref_ints),
                ffi.from_buffer("double *", extra_ints) if n_extra > 0 else ffi.NULL,
                ffi.from_buffer("double *", stats),
            )
        )
        nb = _check_max_basins(int(out_nb[0]), max_basins, "integrate_yt")
        coords_out = attr_coords[:nb].copy()
        labels = _mic_labels_for_coords(self.system, coords_out)
        ex_dict = {name: extra_ints[i, :nb].copy() for i, name in enumerate(extra_names)}
        return YTResults(
            nbasins=nb,
            basin_labels=labels,
            attractor_coords=coords_out,
            attractor_values=attr_vals[:nb].copy(),
            volumes=vols[:nb].copy(),
            ref_integrals=ref_ints[:nb].copy(),
            extra_integrals=ex_dict,
            n_active_voxels=round(float(stats[0])),
            n_boundary_voxels=round(float(stats[1])),
            n_vacuum_voxels=round(float(stats[2])),
            vacuum_volume=float(stats[3]),
            vacuum_ref_integral=float(stats[4]),
        )

    def bloch_delocalization(
        self,
        grid: Grid,
        partition: Partition | None = None,
        *,
        r_max: float = 15.0,
        max_basins: int = 256,
        max_t: int = 512,
    ) -> BlochDelocResults:
        """Compute periodic Bloch localization lambda(A) and lattice-resolved delta(A_0, B_T)."""
        ffi, lib = get_ffi_and_lib()
        out_nb = ffi.new("int32_t *")
        out_nt = ffi.new("int32_t *")
        bids = np.zeros(max_basins, dtype=np.int64)
        loc = np.zeros(max_basins, dtype=np.float64)
        t_int = np.zeros((max_t, 3), dtype=np.int32)
        t_cart = np.zeros((max_t, 3), dtype=np.float64)
        deloc_t = np.zeros((max_t, max_basins, max_basins), dtype=np.float64)

        check_status(
            lib.librsbint_bloch_delocalization(
                grid.handle,
                0 if self.basis is None else self.basis.handle,
                self.state.handle,
                float(r_max),
                int(max_basins),
                int(max_t),
                out_nb,
                out_nt,
                ffi.from_buffer("int64_t *", bids),
                ffi.from_buffer("double *", loc),
                ffi.from_buffer("int32_t *", t_int),
                ffi.from_buffer("double *", t_cart),
                ffi.from_buffer("double *", deloc_t),
            )
        )
        nb = _check_max_basins(int(out_nb[0]), max_basins, "bloch_delocalization")
        nt = int(out_nt[0])
        if nt > max_t:
            raise ValueError(f"bloch_delocalization generated {nt} lattice vectors > max_t={max_t}")
        ids = bids[:nb].copy()
        labels = (
            partition.basin_labels(self.system, ids)
            if partition is not None
            else [f"B{int(b)}" for b in ids]
        )
        return BlochDelocResults(
            basin_ids=ids,
            basin_labels=labels,
            loc_idx=loc[:nb].copy(),
            t_int=t_int[:nt].copy(),
            t_cart=t_cart[:nt].copy(),
            deloc_t=deloc_t[:nt, :nb, :nb].copy(),
        )

    def run_pbc_iqa(
        self,
        partition: Partition,
        *,
        grid: Grid | None = None,
        method: str = "auto",
        functional: str | None = None,
        exxdiv: str = "ewald",
        exx_fraction: float | None = None,
        eta: float = 0.0,
        quality: str = "standard",
        max_basins: int = 256,
        **grid_kwargs: Any,
    ) -> PeriodicIQAResults:
        """Run Periodic HF-IQA or Francisco (2016) Periodic DFT-IQA (3D solids & 2D slabs)."""
        ffi, lib = get_ffi_and_lib()
        exx_key = exxdiv.strip().lower()
        if exx_key not in ("none", "ewald"):
            raise ValueError(f"exxdiv must be 'ewald' or 'none', got {exxdiv!r}")
        exxdiv_code = 1 if exx_key == "ewald" else 0

        # Resolve HF vs DFT method & functional
        func_name = (
            functional or self._data.get("electronic", {}).get("functional_id", "")
        ).strip()
        meth_key = method.strip().lower()
        if meth_key == "auto":
            meth_key = "dft" if func_name else "hf"
        if meth_key not in ("hf", "dft"):
            raise ValueError(f"method must be 'auto', 'hf', or 'dft', got {method!r}")
        if meth_key == "dft" and not func_name:
            raise ValueError("method='dft' requires a functional name (e.g. 'pbe', 'pbe0', 'lda')")

        owned_grid = grid is None
        qgrid = self.grid(partition, quality=quality, **grid_kwargs) if grid is None else grid
        try:
            bas_h = 0 if self.basis is None else self.basis.handle
            res_1e = self.integrate_1e(qgrid, partition, max_basins=max_basins)
            bids_1e = np.asarray(res_1e["basin_ids"], dtype=np.int64)
            nb = int(bids_1e.size)
            natom = self.system.natom

            # 1. Unified 3D/2D Periodic Ewald Coulomb + V_en + bare self-energies + exact V_nn_pair
            out_nb_c = ffi.new("int32_t *")
            bids_c = np.zeros(max_basins, dtype=np.int64)
            j_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
            ven_buf = np.zeros((max_basins, natom), dtype=np.float64)
            jb_buf = np.zeros(max_basins, dtype=np.float64)
            vens_buf = np.zeros((max_basins, natom), dtype=np.float64)
            vnn_pair_buf = np.zeros((natom, natom), dtype=np.float64)
            sc_c = np.zeros(4, dtype=np.float64)
            check_status(
                lib.librsbint_pbc_ewald_coulomb(
                    qgrid.handle,
                    self.system.handle,
                    bas_h,
                    self.state.handle,
                    float(eta),
                    int(max_basins),
                    out_nb_c,
                    ffi.from_buffer("int64_t *", bids_c),
                    ffi.from_buffer("double *", j_buf),
                    ffi.from_buffer("double *", ven_buf),
                    ffi.from_buffer("double *", jb_buf),
                    ffi.from_buffer("double *", vens_buf),
                    ffi.from_buffer("double *", vnn_pair_buf),
                    ffi.from_buffer("double *", sc_c),
                )
            )
            nb_c = _check_max_basins(int(out_nb_c[0]), max_basins, "pbc_ewald_coulomb")
            if nb_c != nb or not np.array_equal(bids_c[:nb_c], bids_1e):
                raise RuntimeError("Basin ID mismatch between integrate_1e and pbc_ewald_coulomb")
            j_pbc = j_buf[:nb, :nb].copy()
            v_en_pbc = ven_buf[:nb, :].copy()
            j_self_bare = jb_buf[:nb].copy()
            v_en_self = vens_buf[:nb, :].copy()
            v_nn_pair = vnn_pair_buf.copy()
            e_hartree, e_ven, e_vnn = float(sc_c[0]), float(sc_c[1]), float(sc_c[2])

            # 2. Periodic Bloch HF/KS Exchange
            out_nb_x = ffi.new("int32_t *")
            bids_x = np.zeros(max_basins, dtype=np.int64)
            x_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
            e_x_ptr = ffi.new("double *")
            check_status(
                lib.librsbint_pbc_hf_exchange(
                    qgrid.handle,
                    bas_h,
                    self.state.handle,
                    exxdiv_code,
                    float(eta),
                    int(max_basins),
                    out_nb_x,
                    ffi.from_buffer("int64_t *", bids_x),
                    ffi.from_buffer("double *", x_buf),
                    e_x_ptr,
                )
            )
            nb_x = _check_max_basins(int(out_nb_x[0]), max_basins, "pbc_hf_exchange")
            if nb_x != nb or not np.array_equal(bids_x[:nb_x], bids_1e):
                raise RuntimeError("Basin ID mismatch between integrate_1e and pbc_hf_exchange")
            x_pbc = 0.5 * (x_buf[:nb, :nb] + x_buf[:nb, :nb].T)
            e_exchange = float(e_x_ptr[0])

            # 3. XC partitioning: pure HF vs Francisco (2016) periodic DFT-IQA
            exc_semi_basin: np.ndarray | None = None
            lambda_scale: np.ndarray | None = None
            dft_add_res = 0.0
            if meth_key == "hf":
                vxc_intra = 0.5 * np.diag(x_pbc).copy()
                vxc_inter = x_pbc.copy()
                np.fill_diagonal(vxc_inter, 0.0)
                e_xc = e_exchange
            else:
                fkey = func_name.strip().lower().replace("-", "").replace("_", "")
                if fkey not in DFT_FUNCTIONAL_PRESETS:
                    raise ValueError(
                        f"Unknown DFT functional {func_name!r}; supported presets: "
                        f"{sorted(DFT_FUNCTIONAL_PRESETS)}"
                    )
                fids, wts = DFT_FUNCTIONAL_PRESETS[fkey]
                fids_arr = np.ascontiguousarray(fids, dtype=np.int32)
                wts_arr = np.ascontiguousarray(wts, dtype=np.float64)
                out_nb_xc = ffi.new("int32_t *")
                bids_xc = np.zeros(max_basins, dtype=np.int64)
                exc_buf = np.zeros(max_basins, dtype=np.float64)
                exc_tot_ptr = ffi.new("double *")
                check_status(
                    lib.librsbint_pbc_semilocal_xc(
                        qgrid.handle,
                        bas_h,
                        self.state.handle,
                        int(fids_arr.size),
                        ffi.from_buffer("const int32_t *", fids_arr),
                        ffi.from_buffer("const double *", wts_arr),
                        int(max_basins),
                        out_nb_xc,
                        ffi.from_buffer("int64_t *", bids_xc),
                        ffi.from_buffer("double *", exc_buf),
                        exc_tot_ptr,
                    )
                )
                nb_xc = _check_max_basins(int(out_nb_xc[0]), max_basins, "pbc_semilocal_xc")
                if nb_xc != nb or not np.array_equal(bids_xc[:nb_xc], bids_1e):
                    raise RuntimeError(
                        "Basin ID mismatch between integrate_1e and pbc_semilocal_xc"
                    )
                exc_semi_basin = exc_buf[:nb].copy()
                ax = DFT_FUNCTIONAL_EXX[fkey] if exx_fraction is None else float(exx_fraction)
                ex_ks_add = 0.5 * np.sum(x_pbc, axis=1)
                exc_dft_add = ax * ex_ks_add + exc_semi_basin
                lambda_scale = np.empty(nb, dtype=np.float64)
                vxc_intra = np.zeros(nb, dtype=np.float64)
                guarded = np.abs(ex_ks_add) < 1e-10
                lambda_scale[~guarded] = exc_dft_add[~guarded] / ex_ks_add[~guarded]
                lambda_scale[guarded] = ax
                vxc_intra[~guarded] = lambda_scale[~guarded] * (0.5 * np.diag(x_pbc)[~guarded])
                vxc_intra[guarded] = ax * (0.5 * np.diag(x_pbc)[guarded]) + exc_semi_basin[guarded]
                vxc_inter = 0.5 * (lambda_scale[:, None] + lambda_scale[None, :]) * x_pbc
                np.fill_diagonal(vxc_inter, 0.0)
                e_xc = float(np.sum(exc_dft_add))
                dft_add_res = abs(float(np.sum(vxc_intra) + 0.5 * np.sum(vxc_inter)) - e_xc)

            # 4. Exact unit-cell periodic IQA assembly
            # Map each nucleus to its basin via exact 27-shift MIC closest attractor
            attr = partition.attractors()
            nuc_to_slot = np.full(natom, -1, dtype=np.int32)
            if attr["coords"].shape[0] > 0:
                id_to_slot = {int(bid): idx for idx, bid in enumerate(bids_1e)}
                for k in range(natom):
                    dists = _exact_mic_dists(
                        self.system, attr["coords"], self.system.coords_bohr[k]
                    )
                    jmin = int(np.argmin(dists))
                    if float(dists[jmin]) < NUCLEUS_MATCH_TOL_BOHR:
                        slot = id_to_slot.get(int(attr["basin_ids"][jmin]), -1)
                        nuc_to_slot[k] = slot

            kin_tau = np.asarray(res_1e["kinetic_tau"], dtype=np.float64)
            kin_lap = np.asarray(res_1e["kinetic_lap"], dtype=np.float64)
            pop_a = np.asarray(res_1e["pop_alpha"], dtype=np.float64)
            pop_b = np.asarray(res_1e["pop_beta"], dtype=np.float64)

            e_self = kin_tau + j_self_bare + vxc_intra
            e_lat = np.zeros(nb, dtype=np.float64)

            # Classical electron-electron lattice interaction (self-image Madelung + inter-basin)
            for a in range(nb):
                e_lat[a] += 2.0 * (0.5 * j_pbc[a, a] - j_self_bare[a])
                for b in range(nb):
                    if b != a:
                        e_lat[a] += j_pbc[a, b] + vxc_inter[a, b]

            # Electron-nuclear intra-basin + lattice interactions
            for k in range(natom):
                sk = int(nuc_to_slot[k])
                if 0 <= sk < nb:
                    e_self[sk] += v_en_self[sk, k]
                    e_lat[sk] += 2.0 * (v_en_pbc[sk, k] - v_en_self[sk, k])
                    for a in range(nb):
                        if a != sk:
                            e_lat[a] += v_en_pbc[a, k]
                            e_lat[sk] += v_en_pbc[a, k]
                else:
                    # Unassigned nucleus: split e-n evenly onto basin a
                    for a in range(nb):
                        e_lat[a] += 2.0 * v_en_pbc[a, k]

            # Exact pairwise nuclear-nuclear Ewald lattice energy per assigned nuclear basin:
            # 0.5 * sum_k sum_l v_nn_pair[k, l] == e_vnn (exact for heteronuclear crystals).
            assigned_mask = (nuc_to_slot >= 0) & (nuc_to_slot < nb)
            if natom > 0 and np.all(assigned_mask):
                for k in range(natom):
                    sk = int(nuc_to_slot[k])
                    e_lat[sk] += float(np.sum(v_nn_pair[k, :]))
            elif nb > 0:
                e_lat += 2.0 * (e_vnn / nb)

            e_kin = float(np.sum(kin_tau))
            e_total = e_kin + e_ven + e_hartree + e_vnn + e_xc
            e_assembled = float(np.sum(e_self + 0.5 * e_lat))
            labels = partition.basin_labels(self.system, bids_1e)

            return PeriodicIQAResults(
                method=meth_key,
                functional=func_name,
                exxdiv=exx_key,
                basin_ids=bids_1e.copy(),
                basin_labels=labels,
                populations=(pop_a + pop_b).copy(),
                pop_alpha=pop_a.copy(),
                pop_beta=pop_b.copy(),
                kinetic_tau=kin_tau.copy(),
                kinetic_lap=kin_lap.copy(),
                j_pbc=j_pbc,
                v_en_pbc=v_en_pbc,
                j_self_bare=j_self_bare,
                v_en_self=v_en_self,
                x_pbc=x_pbc,
                exc_semi_basin=exc_semi_basin,
                lambda_scale=lambda_scale,
                vxc_intra=vxc_intra,
                vxc_inter=vxc_inter,
                e_self=e_self,
                e_inter_lattice=e_lat,
                e_kinetic=e_kin,
                e_hartree=e_hartree,
                e_ven=e_ven,
                e_vnn=e_vnn,
                e_exchange=e_exchange,
                e_xc=e_xc,
                e_total=e_total,
                e_assembled=e_assembled,
                assembly_residual=abs(e_assembled - e_total),
                dft_additivity_residual=dft_add_res,
            )
        finally:
            if owned_grid:
                qgrid.close()

    def to_hdf5(self, path: str | Path) -> Path:
        """Write this periodic wavefunction to a canonical librsbint HDF5 v0.2 file."""
        return write_data_hdf5(path, self._data)

    def close(self) -> None:
        first_err: Exception | None = None
        for attr in ("state", "ref_periodic_grid", "periodic_grid", "basis", "system"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception as exc:
                    if first_err is None:
                        first_err = exc
        if first_err is not None:
            raise first_err

    def __enter__(self) -> PeriodicWavefunction:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


def from_pyscf_pbc(
    cell: Any,
    mf: Any,
    *,
    pbc: tuple[bool, bool, bool] | None = None,
    tol_norm: float = 1e-6,
) -> PeriodicWavefunction:
    """Construct a :class:`PeriodicWavefunction` directly from a PySCF-PBC ``(cell, mf)`` pair."""
    data = extract_pyscf_pbc_data(cell, mf, pbc=pbc)
    return PeriodicWavefunction(data, tol_norm=tol_norm)


def from_cube(
    path: str | Path,
    *,
    reference_cube: str | Path | None = None,
    pbc: tuple[bool, bool, bool] = (True, True, True),
    is_density: bool = True,
) -> PeriodicWavefunction:
    """Load a Gaussian ``.cube`` file as a :class:`PeriodicWavefunction`."""
    data = read_cube(path, pbc=pbc, is_density=is_density)
    ref_arr: np.ndarray | None = None
    if reference_cube is not None:
        ref_data = read_cube(reference_cube, pbc=pbc, is_density=True)
        ref_arr = ref_data["grid"]["rho_a"] + ref_data["grid"]["rho_b"]
    return PeriodicWavefunction(data, reference_grid=ref_arr)


def from_vasp(
    path: str | Path,
    *,
    aeccar0: str | Path | None = None,
    aeccar2: str | Path | None = None,
    poscar: str | Path | None = None,
    kind: str = "auto",
    species: Sequence[str | int] | None = None,
    pbc: tuple[bool, bool, bool] = (True, True, True),
    unfold: bool = False,
    fft_shape: tuple[int, int, int] | None = None,
) -> PeriodicWavefunction:
    """Load VASP ``CHGCAR``/``AECCAR*``/``ELFCAR`` or ``WAVECAR`` as ``PeriodicWavefunction``.

    Pass ``aeccar0`` and ``aeccar2`` alongside ``CHGCAR`` (or ``WAVECAR``) to partition basins
    on the reconstructed all-electron density ``AECCAR0 + AECCAR2`` while integrating the
    valence/wavefunction observables (critic2 / Henkelman Bader workflow).
    """
    src = Path(path)
    if src.name.upper().startswith("WAVECAR") or kind.strip().lower() == "wavecar":
        data = read_vasp_wavecar(src, poscar=poscar, unfold=unfold, fft_shape=fft_shape, pbc=pbc)
    else:
        data = read_vasp_grid(src, kind=kind, species=species, pbc=pbc)

    ref_arr: np.ndarray | None = None
    if aeccar0 is not None or aeccar2 is not None:
        parts = []
        for p_ae in (aeccar0, aeccar2):
            if p_ae is not None:
                d_ae = read_vasp_grid(p_ae, kind="aeccar", species=species, pbc=pbc)
                parts.append(d_ae["grid"]["rho_a"] + d_ae["grid"]["rho_b"])
        ref_arr = sum(parts[1:], parts[0])
    return PeriodicWavefunction(data, reference_grid=ref_arr)


def from_xsf(
    path: str | Path,
    *,
    grid_index: int = 0,
    pbc: tuple[bool, bool, bool] | None = None,
    is_density: bool = True,
) -> PeriodicWavefunction:
    """Load an XCrySDen ``.xsf`` file as a :class:`PeriodicWavefunction`."""
    data = read_xsf(path, grid_index=grid_index, pbc=pbc, is_density=is_density)
    return PeriodicWavefunction(data)


def from_qe(
    save_dir: str | Path,
    *,
    reference_cube: str | Path | None = None,
    unfold: bool = True,
    load_wavefunctions: bool = True,
    fft_shape: tuple[int, int, int] | None = None,
    bloch_shape: tuple[int, int, int] | None = None,
    pbc: tuple[bool, bool, bool] = (True, True, True),
) -> PeriodicWavefunction:
    """Load a Quantum ESPRESSO ``prefix.save`` directory as a :class:`PeriodicWavefunction`."""
    data = read_qe_save(
        save_dir,
        unfold=unfold,
        load_wavefunctions=load_wavefunctions,
        fft_shape=fft_shape,
        bloch_shape=bloch_shape,
        pbc=pbc,
    )
    ref_arr: np.ndarray | None = None
    if reference_cube is not None:
        ref_data = read_cube(reference_cube, pbc=pbc, is_density=True)
        ref_arr = ref_data["grid"]["rho_a"] + ref_data["grid"]["rho_b"]
    return PeriodicWavefunction(data, reference_grid=ref_arr)


def from_pbc_hdf5(path: str | Path, *, tol_norm: float = 1e-6) -> PeriodicWavefunction:
    """Load a periodic HDF5 v0.2 file as a :class:`PeriodicWavefunction`."""
    data = read_state_hdf5(path)
    return PeriodicWavefunction(data, tol_norm=tol_norm)
