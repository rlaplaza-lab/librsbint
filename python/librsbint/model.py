"""Core Python data model wrappers backed by opaque Fortran handles."""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np

from ._ffi import check_status, get_ffi_and_lib
from .io import read_state_hdf5


class System:
    """Molecular system backed by a Fortran system_t handle."""

    def __init__(
        self,
        atomic_numbers: np.ndarray,
        coords_bohr: np.ndarray,
        nuclear_charges: np.ndarray | None = None,
        net_charge: float = 0.0,
        spin_mult: int = 1,
    ) -> None:
        ffi, lib = get_ffi_and_lib()
        z_int = np.ascontiguousarray(atomic_numbers, dtype=np.int32)
        if nuclear_charges is None:
            z_chg = np.ascontiguousarray(z_int, dtype=np.float64)
        else:
            z_chg = np.ascontiguousarray(nuclear_charges, dtype=np.float64)
        coords = np.ascontiguousarray(coords_bohr, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] != z_int.shape[0]:
            raise ValueError("coords_bohr must have shape (natom, 3)")

        # Fortran expects column-major (3, natom), matching C-contiguous row-major (natom, 3).
        handle_out = ffi.new("librsbint_handle_t *")
        rc = lib.librsbint_create_system(
            int(z_int.shape[0]),
            ffi.from_buffer("const int32_t *", z_int),
            ffi.from_buffer("const double *", z_chg),
            ffi.from_buffer("const double *", coords),
            float(net_charge),
            int(spin_mult),
            handle_out,
        )
        check_status(rc)

        self._handle: int = int(handle_out[0])
        self.atomic_numbers = z_int.copy()
        self.nuclear_charges = z_chg.copy()
        self.coords_bohr = coords.copy()
        self.net_charge = float(net_charge)
        self.spin_mult = int(spin_mult)

    @classmethod
    def from_hdf5(cls, path: str | Path) -> System:
        data = read_state_hdf5(path)
        s = data["system"]
        return cls(
            atomic_numbers=s["atomic_numbers"],
            coords_bohr=s["coords_bohr"],
            nuclear_charges=s["nuclear_charges"],
            net_charge=s["net_charge"],
            spin_mult=s["spin_mult"],
        )

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise RuntimeError("System handle has been closed")
        return self._handle

    @property
    def natom(self) -> int:
        ffi, lib = get_ffi_and_lib()
        n = ffi.new("int32_t *")
        check_status(lib.librsbint_system_natom(self.handle, n))
        return int(n[0])

    @property
    def nuclear_repulsion(self) -> float:
        ffi, lib = get_ffi_and_lib()
        v = ffi.new("double *")
        check_status(lib.librsbint_system_nuclear_repulsion(self.handle, v))
        return float(v[0])

    def close(self) -> None:
        if getattr(self, "_handle", 0) != 0:
            _, lib = get_ffi_and_lib()
            rc = lib.librsbint_destroy_handle(self._handle)
            self._handle = 0
            check_status(rc)

    def __enter__(self) -> System:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", 0) != 0:
            with contextlib.suppress(Exception):
                self.close()


class GaussianBasis:
    """Gaussian AO basis backed by a Fortran gaussian_basis_t handle."""

    def __init__(
        self,
        coords_bohr: np.ndarray,
        shell_centers: np.ndarray,
        shell_ang_mom: np.ndarray,
        shell_is_spherical: np.ndarray,
        shell_prim_offsets: np.ndarray,
        prim_exponents: np.ndarray,
        prim_coeffs: np.ndarray,
        norm_mode: int = 0,
    ) -> None:
        ffi, lib = get_ffi_and_lib()
        coords = np.ascontiguousarray(coords_bohr, dtype=np.float64)
        sc = np.ascontiguousarray(shell_centers, dtype=np.int32)
        sl = np.ascontiguousarray(shell_ang_mom, dtype=np.int32)
        ss = np.ascontiguousarray(shell_is_spherical, dtype=np.int32)
        so = np.ascontiguousarray(shell_prim_offsets, dtype=np.int32)
        pe = np.ascontiguousarray(prim_exponents, dtype=np.float64)
        pc = np.ascontiguousarray(prim_coeffs, dtype=np.float64)

        h_out = ffi.new("librsbint_handle_t *")
        rc = lib.librsbint_create_basis(
            int(coords.shape[0]),
            ffi.from_buffer("const double *", coords),
            int(sc.size),
            ffi.from_buffer("const int32_t *", sc),
            ffi.from_buffer("const int32_t *", sl),
            ffi.from_buffer("const int32_t *", ss),
            ffi.from_buffer("const int32_t *", so),
            int(pe.size),
            ffi.from_buffer("const double *", pe),
            ffi.from_buffer("const double *", pc),
            int(norm_mode),
            h_out,
        )
        check_status(rc)
        self._handle = int(h_out[0])

    @classmethod
    def from_hdf5(cls, path: str | Path) -> GaussianBasis:
        data = read_state_hdf5(path)
        b = data["basis"]
        norm = 0 if b.get("normalization_convention", "pyscf_radial") == "pyscf_radial" else 1
        return cls(
            coords_bohr=data["system"]["coords_bohr"],
            shell_centers=b["shell_centers"],
            shell_ang_mom=b["shell_ang_mom"],
            shell_is_spherical=b["shell_is_spherical"],
            shell_prim_offsets=b["shell_prim_offsets"],
            prim_exponents=b["prim_exponents"],
            prim_coeffs=b["prim_coeffs"],
            norm_mode=norm,
        )

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise RuntimeError("GaussianBasis handle has been closed")
        return self._handle

    @property
    def nao(self) -> int:
        ffi, lib = get_ffi_and_lib()
        n = ffi.new("int32_t *")
        check_status(lib.librsbint_basis_nao(self.handle, n))
        return int(n[0])

    def eval_ao(
        self, pts_bohr: np.ndarray, *, grad: bool = False, lap: bool = False
    ) -> dict[str, np.ndarray]:
        ffi, lib = get_ffi_and_lib()
        pts = np.ascontiguousarray(pts_bohr, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("pts_bohr must have shape (npts, 3)")
        npts = pts.shape[0]
        nao = self.nao
        val = np.empty((npts, nao), dtype=np.float64)
        g_arr = np.empty((3, npts, nao), dtype=np.float64) if grad else None
        l_arr = np.empty((npts, nao), dtype=np.float64) if lap else None
        check_status(
            lib.librsbint_eval_ao(
                self.handle,
                int(npts),
                ffi.from_buffer("const double *", pts),
                ffi.from_buffer("double *", val),
                ffi.from_buffer("double *", g_arr) if g_arr is not None else ffi.NULL,
                ffi.from_buffer("double *", l_arr) if l_arr is not None else ffi.NULL,
            )
        )
        out: dict[str, np.ndarray] = {"val": val}
        if g_arr is not None:
            out["grad"] = g_arr
        if l_arr is not None:
            out["lap"] = l_arr
        return out

    def close(self) -> None:
        if getattr(self, "_handle", 0) != 0:
            _, lib = get_ffi_and_lib()
            rc = lib.librsbint_destroy_handle(self._handle)
            self._handle = 0
            check_status(rc)

    def __enter__(self) -> GaussianBasis:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", 0) != 0:
            with contextlib.suppress(Exception):
                self.close()


class ElectronicState:
    """Validated spin-resolved electronic state backed by a Fortran handle."""

    def __init__(
        self,
        overlap: np.ndarray,
        dm_alpha: np.ndarray,
        dm_beta: np.ndarray,
        n_alpha: float,
        n_beta: float,
        *,
        is_restricted: bool = False,
        is_complex: bool = False,
        tol_norm: float = 1e-7,
        mo_coeff_alpha: np.ndarray | None = None,
        mo_occ_alpha: np.ndarray | None = None,
        mo_coeff_beta: np.ndarray | None = None,
        mo_occ_beta: np.ndarray | None = None,
    ) -> None:
        ffi, lib = get_ffi_and_lib()
        s = np.ascontiguousarray(overlap, dtype=np.float64)
        da = np.ascontiguousarray(dm_alpha, dtype=np.float64)
        db = np.ascontiguousarray(dm_beta, dtype=np.float64)
        if s.ndim != 2 or s.shape[0] != s.shape[1] or da.shape != s.shape or db.shape != s.shape:
            raise ValueError("overlap, dm_alpha, dm_beta must be square (nao, nao)")
        h_out = ffi.new("librsbint_handle_t *")
        rc = lib.librsbint_create_state(
            int(s.shape[0]),
            ffi.from_buffer("const double *", s),
            ffi.from_buffer("const double *", da),
            ffi.from_buffer("const double *", db),
            float(n_alpha),
            float(n_beta),
            1 if is_restricted else 0,
            1 if is_complex else 0,
            float(tol_norm),
            h_out,
        )
        check_status(rc)
        self._handle = int(h_out[0])
        self.n_alpha = float(n_alpha)
        self.n_beta = float(n_beta)
        self.is_restricted = bool(is_restricted)
        if mo_coeff_alpha is not None and mo_occ_alpha is not None:
            self.set_mos(
                mo_coeff_alpha,
                mo_occ_alpha,
                mo_coeff_beta=mo_coeff_beta,
                mo_occ_beta=mo_occ_beta,
                tol_ortho=tol_norm,
            )

    def set_mos(
        self,
        mo_coeff_alpha: np.ndarray,
        mo_occ_alpha: np.ndarray,
        *,
        mo_coeff_beta: np.ndarray | None = None,
        mo_occ_beta: np.ndarray | None = None,
        tol_ortho: float = 1e-7,
    ) -> None:
        ffi, lib = get_ffi_and_lib()
        ca = np.ascontiguousarray(mo_coeff_alpha, dtype=np.float64)
        oa = np.ascontiguousarray(mo_occ_alpha, dtype=np.float64)
        if ca.ndim != 2 or oa.ndim != 1 or ca.shape[1] != oa.shape[0]:
            raise ValueError(
                "mo_coeff_alpha must have shape (nao, nmo) matching mo_occ_alpha (nmo,)"
            )
        cb = (
            np.ascontiguousarray(mo_coeff_beta, dtype=np.float64)
            if mo_coeff_beta is not None
            else None
        )
        ob = (
            np.ascontiguousarray(mo_occ_beta, dtype=np.float64) if mo_occ_beta is not None else None
        )
        check_status(
            lib.librsbint_state_set_mos(
                self.handle,
                int(ca.shape[1]),
                ffi.from_buffer("const double *", ca),
                ffi.from_buffer("const double *", oa),
                ffi.from_buffer("const double *", cb) if cb is not None else ffi.NULL,
                ffi.from_buffer("const double *", ob) if ob is not None else ffi.NULL,
                float(tol_ortho),
            )
        )

    @classmethod
    def from_hdf5(cls, path: str | Path) -> ElectronicState:
        data = read_state_hdf5(path)
        e = data["electronic"]
        return cls(
            overlap=e["overlap"],
            dm_alpha=e["dm_alpha"],
            dm_beta=e["dm_beta"],
            n_alpha=float(e["n_alpha"]),
            n_beta=float(e["n_beta"]),
            is_restricted=bool(e.get("is_restricted", False)),
            is_complex=bool(e.get("is_complex", False)),
            mo_coeff_alpha=e.get("mo_coeff_alpha"),
            mo_occ_alpha=e.get("mo_occ_alpha"),
            mo_coeff_beta=e.get("mo_coeff_beta"),
            mo_occ_beta=e.get("mo_occ_beta"),
        )

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise RuntimeError("ElectronicState handle has been closed")
        return self._handle

    def eval_fields(
        self,
        basis: GaussianBasis,
        pts_bohr: np.ndarray,
        *,
        grad: bool = False,
        tau: bool = False,
        lap: bool = False,
        elf: bool = False,
    ) -> dict[str, np.ndarray]:
        ffi, lib = get_ffi_and_lib()
        pts = np.ascontiguousarray(pts_bohr, dtype=np.float64)
        npts = pts.shape[0]
        ra = np.empty(npts, dtype=np.float64)
        rb = np.empty(npts, dtype=np.float64)
        gtot = np.empty((npts, 3), dtype=np.float64) if grad else None
        ttot = np.empty(npts, dtype=np.float64) if tau else None
        ltot = np.empty(npts, dtype=np.float64) if lap else None
        elfv = np.empty(npts, dtype=np.float64) if elf else None
        check_status(
            lib.librsbint_eval_density_fields(
                basis.handle,
                self.handle,
                int(npts),
                ffi.from_buffer("const double *", pts),
                ffi.from_buffer("double *", ra),
                ffi.from_buffer("double *", rb),
                ffi.from_buffer("double *", gtot) if gtot is not None else ffi.NULL,
                ffi.from_buffer("double *", ttot) if ttot is not None else ffi.NULL,
                ffi.from_buffer("double *", ltot) if ltot is not None else ffi.NULL,
                ffi.from_buffer("double *", elfv) if elfv is not None else ffi.NULL,
            )
        )
        out = {"rho_alpha": ra, "rho_beta": rb, "rho": ra + rb}
        if gtot is not None:
            out["grad_rho"] = gtot
        if ttot is not None:
            out["tau"] = ttot
        if ltot is not None:
            out["lap_rho"] = ltot
        if elfv is not None:
            out["elf"] = elfv
        return out

    def close(self) -> None:
        if getattr(self, "_handle", 0) != 0:
            _, lib = get_ffi_and_lib()
            rc = lib.librsbint_destroy_handle(self._handle)
            self._handle = 0
            check_status(rc)

    def __enter__(self) -> ElectronicState:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", 0) != 0:
            with contextlib.suppress(Exception):
                self.close()
