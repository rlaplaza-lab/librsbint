"""Core Python data model wrappers backed by opaque Fortran handles."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ._common import resolve_norm_mode
from ._ffi import _OwnedHandle, check_status, get_ffi_and_lib
from .io import read_state_hdf5

if TYPE_CHECKING:
    from .pbc import PeriodicGrid
    from .symmetry import SymmetryInfo


class System(_OwnedHandle):
    """Molecular or periodic (0D/1D/2D slab/3D solid) system backed by a Fortran handle."""

    def __init__(
        self,
        atomic_numbers: np.ndarray,
        coords_bohr: np.ndarray,
        nuclear_charges: np.ndarray | None = None,
        net_charge: float = 0.0,
        spin_mult: int = 1,
        *,
        lattice_bohr: np.ndarray | None = None,
        pbc: Sequence[bool | int] | None = None,
    ) -> None:
        ffi, lib = get_ffi_and_lib()
        z_int = np.ascontiguousarray(atomic_numbers, dtype=np.int32)
        if z_int.ndim != 1 or z_int.size == 0:
            raise ValueError("atomic_numbers must be a non-empty 1D array")
        z_chg = (
            np.ascontiguousarray(z_int, dtype=np.float64)
            if nuclear_charges is None
            else np.ascontiguousarray(nuclear_charges, dtype=np.float64)
        )
        if z_chg.shape != z_int.shape:
            raise ValueError("nuclear_charges must have the same shape as atomic_numbers")
        coords = np.ascontiguousarray(coords_bohr, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] != z_int.shape[0]:
            raise ValueError("coords_bohr must have shape (natom, 3)")

        handle_out = ffi.new("librsbint_handle_t *")
        if lattice_bohr is not None:
            lat = np.ascontiguousarray(lattice_bohr, dtype=np.float64)
            if lat.shape != (3, 3):
                raise ValueError(f"lattice_bohr must have shape (3, 3), got {lat.shape}")
            pbc_arr = np.ascontiguousarray(
                [1, 1, 1] if pbc is None else [1 if x else 0 for x in pbc],
                dtype=np.int32,
            )
            if pbc_arr.shape != (3,):
                raise ValueError("pbc must have length 3")
            check_status(
                lib.librsbint_create_system_pbc(
                    int(z_int.shape[0]),
                    ffi.from_buffer("const int32_t *", z_int),
                    ffi.from_buffer("const double *", z_chg),
                    ffi.from_buffer("const double *", coords),
                    ffi.from_buffer("const double *", lat),
                    ffi.from_buffer("const int32_t *", pbc_arr),
                    float(net_charge),
                    int(spin_mult),
                    handle_out,
                )
            )
            self.lattice_bohr: np.ndarray | None = lat.copy()
            self.pbc: tuple[bool, bool, bool] = (
                bool(pbc_arr[0]),
                bool(pbc_arr[1]),
                bool(pbc_arr[2]),
            )
        else:
            check_status(
                lib.librsbint_create_system(
                    int(z_int.shape[0]),
                    ffi.from_buffer("const int32_t *", z_int),
                    ffi.from_buffer("const double *", z_chg),
                    ffi.from_buffer("const double *", coords),
                    float(net_charge),
                    int(spin_mult),
                    handle_out,
                )
            )
            self.lattice_bohr = None
            self.pbc = (False, False, False)

        self._handle = int(handle_out[0])
        self.atomic_numbers = z_int.copy()
        self.nuclear_charges = z_chg.copy()
        self.coords_bohr = coords.copy()
        self.net_charge = float(net_charge)
        self.spin_mult = int(spin_mult)
        self._natom: int | None = None
        self._nuclear_repulsion: float | None = None
        self._point_group: str | None = None

    @property
    def is_periodic(self) -> bool:
        return self.lattice_bohr is not None and any(self.pbc)

    @classmethod
    def from_hdf5(cls, path: str | Path) -> System:
        s = read_state_hdf5(path)["system"]
        return cls(
            atomic_numbers=s["atomic_numbers"],
            coords_bohr=s["coords_bohr"],
            nuclear_charges=s["nuclear_charges"],
            net_charge=s["net_charge"],
            spin_mult=s["spin_mult"],
            lattice_bohr=s.get("lattice_bohr"),
            pbc=s.get("pbc"),
        )

    @property
    def natom(self) -> int:
        h = self.handle
        if self._natom is None:
            ffi, lib = get_ffi_and_lib()
            n = ffi.new("int32_t *")
            check_status(lib.librsbint_system_natom(h, n))
            self._natom = int(n[0])
        return self._natom

    @property
    def nuclear_repulsion(self) -> float:
        h = self.handle
        if self._nuclear_repulsion is None:
            ffi, lib = get_ffi_and_lib()
            v = ffi.new("double *")
            check_status(lib.librsbint_system_nuclear_repulsion(h, v))
            self._nuclear_repulsion = float(v[0])
        return self._nuclear_repulsion

    def symmetry(
        self,
        *,
        tol_bohr: float = 2e-3,
        subgroup: str | None = None,
    ) -> SymmetryInfo:
        """Analyze molecular point-group symmetry via ``libmolsymm``."""
        from .symmetry import analyze_symmetry

        return analyze_symmetry(self, tol_bohr=tol_bohr, subgroup=subgroup)

    @property
    def point_group(self) -> str:
        """Detected Schönflies point-group label from ``libmolsymm``."""
        if self._point_group is None:
            self._point_group = self.symmetry().point_group
        return self._point_group


class GaussianBasis(_OwnedHandle):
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

        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("coords_bohr must have shape (natom, 3)")
        nshell = int(sc.size)
        if sc.ndim != 1 or sl.shape != (nshell,) or ss.shape != (nshell,):
            raise ValueError(
                "shell_centers, shell_ang_mom, shell_is_spherical must be 1D (nshell,)"
            )
        if so.shape != (nshell + 1,):
            raise ValueError("shell_prim_offsets must have shape (nshell + 1,)")
        if pe.ndim != 1 or pc.shape != pe.shape:
            raise ValueError("prim_exponents and prim_coeffs must be 1D arrays of equal length")

        h_out = ffi.new("librsbint_handle_t *")
        check_status(
            lib.librsbint_create_basis(
                int(coords.shape[0]),
                ffi.from_buffer("const double *", coords),
                nshell,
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
        )
        self._handle = int(h_out[0])
        self._nao: int | None = None

    @classmethod
    def from_hdf5(cls, path: str | Path) -> GaussianBasis:
        data = read_state_hdf5(path)
        b = data["basis"]
        return cls(
            coords_bohr=data["system"]["coords_bohr"],
            shell_centers=b["shell_centers"],
            shell_ang_mom=b["shell_ang_mom"],
            shell_is_spherical=b["shell_is_spherical"],
            shell_prim_offsets=b["shell_prim_offsets"],
            prim_exponents=b["prim_exponents"],
            prim_coeffs=b["prim_coeffs"],
            norm_mode=resolve_norm_mode(b),
        )

    @property
    def nao(self) -> int:
        h = self.handle
        if self._nao is None:
            ffi, lib = get_ffi_and_lib()
            n = ffi.new("int32_t *")
            check_status(lib.librsbint_basis_nao(h, n))
            self._nao = int(n[0])
        return self._nao

    def set_lattice(self, system: System, *, r_cut: float = 0.0) -> None:
        """Attach periodic lattice translation vectors from ``system`` to this Gaussian basis."""
        _, lib = get_ffi_and_lib()
        check_status(lib.librsbint_basis_set_lattice(self.handle, system.handle, float(r_cut)))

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


class ElectronicState(_OwnedHandle):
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
        check_status(
            lib.librsbint_create_state(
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
        )
        self._handle = int(h_out[0])
        self._nao = int(s.shape[0])
        self.n_alpha = float(n_alpha)
        self.n_beta = float(n_beta)
        self.is_restricted = bool(is_restricted)
        self.mo_coeff_alpha: np.ndarray | None = None
        if mo_coeff_alpha is not None and mo_occ_alpha is not None:
            try:
                self.set_mos(
                    mo_coeff_alpha,
                    mo_occ_alpha,
                    mo_coeff_beta=mo_coeff_beta,
                    mo_occ_beta=mo_occ_beta,
                    tol_ortho=tol_norm,
                )
            except Exception:
                self.close()
                raise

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
        if ca.ndim != 2 or oa.ndim != 1 or ca.shape[0] != self._nao or ca.shape[1] != oa.shape[0]:
            raise ValueError(
                f"mo_coeff_alpha must have shape ({self._nao}, nmo) matching mo_occ_alpha (nmo,)"
            )
        if (mo_coeff_beta is None) != (mo_occ_beta is None):
            raise ValueError("Provide both mo_coeff_beta and mo_occ_beta, or neither")
        cb: np.ndarray | None = None
        ob: np.ndarray | None = None
        if mo_coeff_beta is not None and mo_occ_beta is not None:
            cb = np.ascontiguousarray(mo_coeff_beta, dtype=np.float64)
            ob = np.ascontiguousarray(mo_occ_beta, dtype=np.float64)
            if cb.shape != ca.shape or ob.shape != oa.shape:
                raise ValueError(
                    "mo_coeff_beta and mo_occ_beta must match alpha shapes "
                    f"{ca.shape} and {oa.shape}"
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
        self.mo_coeff_alpha = ca.copy()

    @classmethod
    def from_hdf5(cls, path: str | Path) -> ElectronicState:
        e = read_state_hdf5(path)["electronic"]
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

    @classmethod
    def from_bloch(
        cls,
        basis: GaussianBasis,
        kpts_cart: np.ndarray,
        k_weights: np.ndarray,
        overlap_k: np.ndarray,
        dm_k_alpha: np.ndarray,
        dm_k_beta: np.ndarray,
        n_alpha: float,
        n_beta: float,
        *,
        is_restricted: bool = False,
        mo_k_alpha: np.ndarray | None = None,
        mo_occ_k_alpha: np.ndarray | None = None,
        mo_k_beta: np.ndarray | None = None,
        mo_occ_k_beta: np.ndarray | None = None,
        tol_norm: float = 1e-6,
    ) -> ElectronicState:
        """Construct a Bloch k-point electronic state on a periodic ``GaussianBasis``."""
        ffi, lib = get_ffi_and_lib()
        kpts = np.ascontiguousarray(kpts_cart, dtype=np.float64)
        kw = np.ascontiguousarray(k_weights, dtype=np.float64)
        ov = np.ascontiguousarray(overlap_k, dtype=np.complex128)
        da = np.ascontiguousarray(dm_k_alpha, dtype=np.complex128)
        db = np.ascontiguousarray(dm_k_beta, dtype=np.complex128)
        nk, nao = int(kpts.shape[0]), int(ov.shape[1])
        if kpts.shape != (nk, 3) or kw.shape != (nk,):
            raise ValueError("kpts_cart must be (nk, 3) and k_weights must be (nk,)")
        if ov.shape != (nk, nao, nao) or da.shape != ov.shape or db.shape != ov.shape:
            raise ValueError("overlap_k, dm_k_alpha, dm_k_beta must have shape (nk, nao, nao)")

        ov_re, ov_im = np.ascontiguousarray(ov.real), np.ascontiguousarray(ov.imag)
        da_re, da_im = np.ascontiguousarray(da.real), np.ascontiguousarray(da.imag)
        db_re, db_im = np.ascontiguousarray(db.real), np.ascontiguousarray(db.imag)

        nmo = 0
        ca_re = ca_im = oa = cb_re = cb_im = ob = None
        if mo_k_alpha is not None and mo_occ_k_alpha is not None:
            ca = np.ascontiguousarray(mo_k_alpha, dtype=np.complex128)
            oa = np.ascontiguousarray(mo_occ_k_alpha, dtype=np.float64)
            if ca.ndim != 3 or ca.shape[0] != nk or ca.shape[1] != nao:
                raise ValueError(f"mo_k_alpha must have shape ({nk}, {nao}, nmo), got {ca.shape}")
            nmo = int(ca.shape[2])
            if oa.shape != (nk, nmo):
                raise ValueError(f"mo_occ_k_alpha must have shape ({nk}, {nmo}), got {oa.shape}")
            # Transpose (nk, nao, nmo) -> (nk, nmo, nao) C-order == (nao, nmo, nk) F-order
            ca_t = np.ascontiguousarray(np.swapaxes(ca, 1, 2))
            ca_re, ca_im = np.ascontiguousarray(ca_t.real), np.ascontiguousarray(ca_t.imag)
            if mo_k_beta is not None and mo_occ_k_beta is not None:
                cb = np.ascontiguousarray(mo_k_beta, dtype=np.complex128)
                ob = np.ascontiguousarray(mo_occ_k_beta, dtype=np.float64)
                if cb.shape != ca.shape or ob.shape != oa.shape:
                    raise ValueError("mo_k_beta and mo_occ_k_beta must match alpha shapes")
                cb_t = np.ascontiguousarray(np.swapaxes(cb, 1, 2))
                cb_re, cb_im = np.ascontiguousarray(cb_t.real), np.ascontiguousarray(cb_t.imag)

        h_out = ffi.new("librsbint_handle_t *")
        check_status(
            lib.librsbint_create_state_bloch(
                basis.handle,
                nao,
                nk,
                ffi.from_buffer("const double *", kpts),
                ffi.from_buffer("const double *", kw),
                ffi.from_buffer("const double *", ov_re),
                ffi.from_buffer("const double *", ov_im),
                ffi.from_buffer("const double *", da_re),
                ffi.from_buffer("const double *", da_im),
                ffi.from_buffer("const double *", db_re),
                ffi.from_buffer("const double *", db_im),
                float(n_alpha),
                float(n_beta),
                1 if is_restricted else 0,
                nmo,
                ffi.from_buffer("const double *", ca_re) if ca_re is not None else ffi.NULL,
                ffi.from_buffer("const double *", ca_im) if ca_im is not None else ffi.NULL,
                ffi.from_buffer("const double *", oa) if oa is not None else ffi.NULL,
                ffi.from_buffer("const double *", cb_re) if cb_re is not None else ffi.NULL,
                ffi.from_buffer("const double *", cb_im) if cb_im is not None else ffi.NULL,
                ffi.from_buffer("const double *", ob) if ob is not None else ffi.NULL,
                float(tol_norm),
                h_out,
            )
        )
        obj = cls.__new__(cls)
        obj._handle = int(h_out[0])
        obj._nao = nao
        obj.n_alpha = float(n_alpha)
        obj.n_beta = float(n_beta)
        obj.is_restricted = bool(is_restricted)
        obj.mo_coeff_alpha = None
        return obj

    @classmethod
    def from_grid(
        cls,
        periodic_grid: PeriodicGrid,
        n_alpha: float,
        n_beta: float,
        *,
        is_restricted: bool = True,
    ) -> ElectronicState:
        """Construct an electronic state backed by a periodic 3D B-spline grid/PW handle."""
        ffi, lib = get_ffi_and_lib()
        h_out = ffi.new("librsbint_handle_t *")
        check_status(
            lib.librsbint_create_state_from_grid(
                periodic_grid.handle,
                float(n_alpha),
                float(n_beta),
                h_out,
            )
        )
        obj = cls.__new__(cls)
        obj._handle = int(h_out[0])
        obj._nao = 0
        obj.n_alpha = float(n_alpha)
        obj.n_beta = float(n_beta)
        obj.is_restricted = bool(is_restricted)
        obj.mo_coeff_alpha = None
        return obj

    def eval_fields(
        self,
        basis: GaussianBasis | None,
        pts_bohr: np.ndarray,
        *,
        grad: bool = False,
        tau: bool = False,
        lap: bool = False,
        elf: bool = False,
    ) -> dict[str, np.ndarray]:
        ffi, lib = get_ffi_and_lib()
        pts = np.ascontiguousarray(pts_bohr, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("pts_bohr must have shape (npts, 3)")
        npts = pts.shape[0]
        ra = np.empty(npts, dtype=np.float64)
        rb = np.empty(npts, dtype=np.float64)
        gtot = np.empty((npts, 3), dtype=np.float64) if grad else None
        ttot = np.empty(npts, dtype=np.float64) if tau else None
        ltot = np.empty(npts, dtype=np.float64) if lap else None
        elfv = np.empty(npts, dtype=np.float64) if elf else None
        check_status(
            lib.librsbint_eval_density_fields(
                0 if basis is None else basis.handle,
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
