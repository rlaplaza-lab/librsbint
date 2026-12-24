"""Adaptive quadrature grid builder and one-electron integration frontends."""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np

from ._ffi import check_status, get_ffi_and_lib
from .basins import Partition, _unpack_wf_or_sbs
from .model import ElectronicState, GaussianBasis


def compensated_sum(values: np.ndarray) -> float:
    """Deterministic Neumaier compensated sum executed in Fortran core."""
    ffi, lib = get_ffi_and_lib()
    arr = np.ascontiguousarray(values, dtype=np.float64).ravel()
    out = ffi.new("double *")
    check_status(
        lib.librsbint_compensated_sum(
            int(arr.size),
            ffi.from_buffer("const double *", arr) if arr.size > 0 else ffi.NULL,
            out,
        )
    )
    return float(out[0])


class Grid:
    """Adaptive octree quadrature point cloud backed by a Fortran quadrature_t handle."""

    def __init__(self, handle: int) -> None:
        self._handle = int(handle)

    @classmethod
    def build(
        cls,
        wf_or_system: Any,
        basis_or_partition: Any,
        state: ElectronicState | None = None,
        partition: Partition | None = None,
        *,
        atol: float = 1e-4,
        rtol: float = 1e-5,
        init_level: int = 2,
        max_depth: int = 6,
        max_points: int = 300000,
        rule_order: int = 4,
    ) -> Grid:
        """Build an adaptive octree quadrature grid for a partition.

        Accepts either ``Grid.build(wf, partition, ...)`` or legacy
        ``Grid.build(system, basis, state, partition, ...)``.
        """
        if hasattr(wf_or_system, "system") and hasattr(wf_or_system, "basis"):
            system, basis, st = wf_or_system.system, wf_or_system.basis, wf_or_system.state
            part = basis_or_partition if isinstance(basis_or_partition, Partition) else partition
        else:
            system, basis, st = _unpack_wf_or_sbs(wf_or_system, basis_or_partition, state)
            part = partition
        if part is None:
            raise TypeError("Missing Partition argument in Grid.build")
        ffi, lib = get_ffi_and_lib()
        h_out = ffi.new("librsbint_handle_t *")
        check_status(
            lib.librsbint_build_quadrature_electronic(
                system.handle,
                basis.handle,
                st.handle,
                part.handle,
                float(atol),
                float(rtol),
                int(init_level),
                int(max_depth),
                int(max_points),
                int(rule_order),
                h_out,
            )
        )
        return cls(int(h_out[0]))

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise RuntimeError("Grid handle has been closed")
        return self._handle

    def info(self) -> dict[str, int | float]:
        ffi, lib = get_ffi_and_lib()
        nq = ffi.new("int64_t *")
        nc = ffi.new("int32_t *")
        ml = ffi.new("int32_t *")
        es = ffi.new("double *")
        eg = ffi.new("double *")
        na = ffi.new("int64_t *")
        check_status(lib.librsbint_quadrature_info(self.handle, nq, nc, ml, es, eg, na))
        return {
            "nq": int(nq[0]),
            "ncells": int(nc[0]),
            "max_level": int(ml[0]),
            "est_err_smooth": float(es[0]),
            "est_err_geometry": float(eg[0]),
            "n_ambiguous_pts": int(na[0]),
        }

    def close(self) -> None:
        if getattr(self, "_handle", 0) != 0:
            _, lib = get_ffi_and_lib()
            rc = lib.librsbint_destroy_handle(self._handle)
            self._handle = 0
            check_status(rc)

    def __enter__(self) -> Grid:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", 0) != 0:
            with contextlib.suppress(Exception):
                self.close()


def integrate_1e(
    grid: Grid,
    partition: Partition,
    wf_or_system: Any,
    basis: GaussianBasis | None = None,
    state: ElectronicState | None = None,
    *,
    duffy_order: int = 6,
    max_basins: int = 256,
) -> dict[str, np.ndarray | float]:
    """Integrate 1e observables (N_A, T_A(tau), T_A(lap), V_en(A,K), dipoles) + tail audit."""
    system, bas, st = _unpack_wf_or_sbs(wf_or_system, basis, state)
    ffi, lib = get_ffi_and_lib()
    natom = system.natom
    out_nb = ffi.new("int32_t *")
    bids = np.empty(max_basins, dtype=np.int64)
    pa = np.empty(max_basins, dtype=np.float64)
    pb = np.empty(max_basins, dtype=np.float64)
    kt = np.empty(max_basins, dtype=np.float64)
    kl = np.empty(max_basins, dtype=np.float64)
    ven = np.empty((max_basins, natom), dtype=np.float64)
    dip = np.empty((max_basins, 3), dtype=np.float64)
    unass = ffi.new("double *")
    tail = ffi.new("double *")

    check_status(
        lib.librsbint_integrate_1e(
            grid.handle,
            partition.handle,
            system.handle,
            bas.handle,
            st.handle,
            int(duffy_order),
            int(max_basins),
            out_nb,
            ffi.from_buffer("int64_t *", bids),
            ffi.from_buffer("double *", pa),
            ffi.from_buffer("double *", pb),
            ffi.from_buffer("double *", kt),
            ffi.from_buffer("double *", kl),
            ffi.from_buffer("double *", ven),
            ffi.from_buffer("double *", dip),
            unass,
            tail,
        )
    )
    nb = min(int(out_nb[0]), max_basins)
    return {
        "basin_ids": bids[:nb].copy(),
        "pop_alpha": pa[:nb].copy(),
        "pop_beta": pb[:nb].copy(),
        "populations": (pa[:nb] + pb[:nb]).copy(),
        "kinetic_tau": kt[:nb].copy(),
        "kinetic_lap": kl[:nb].copy(),
        "v_en": ven[:nb, :].copy(),
        "dipoles": dip[:nb, :].copy(),
        "unassigned_electrons": float(unass[0]),
        "tail_electrons": float(tail[0]),
    }


def coulomb_matrix(
    grid: Grid,
    basis: GaussianBasis,
    state: ElectronicState,
    *,
    backend: str = "fmm",
    eps_fmm: float = 1e-7,
    max_basins: int = 256,
) -> dict[str, np.ndarray | float | str | bool]:
    """Compute basin Coulomb matrix J_AB using 'direct' (M4) or 'fmm' (M5 FMM3D) backend."""
    ffi, lib = get_ffi_and_lib()
    b_map = {"direct": 0, "fmm": 1}
    if backend not in b_map:
        raise ValueError(f"Unknown backend {backend!r}; expected 'direct' or 'fmm'")
    out_nb = ffi.new("int32_t *")
    bids = np.empty(max_basins, dtype=np.int64)
    j_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
    e_h = ffi.new("double *")

    check_status(
        lib.librsbint_coulomb_matrix(
            grid.handle,
            basis.handle,
            state.handle,
            b_map[backend],
            float(eps_fmm),
            int(max_basins),
            out_nb,
            ffi.from_buffer("int64_t *", bids),
            ffi.from_buffer("double *", j_buf),
            e_h,
        )
    )
    nb = min(int(out_nb[0]), max_basins)
    j_mat = j_buf[:nb, :nb].copy()
    return {
        "basin_ids": bids[:nb].copy(),
        "j_matrix": j_mat,
        "e_hartree": float(e_h[0]),
        "e_hartree_intra": 0.5 * np.diag(j_mat),
        "backend": backend,
        "matrix_convention": "raw_ordered",
        "diagonal_includes_half": False,
    }


def direct_coulomb(
    grid: Grid,
    basis: GaussianBasis,
    state: ElectronicState,
    *,
    max_basins: int = 256,
) -> dict[str, np.ndarray | float | str | bool]:
    """Compute classical basin Coulomb matrix J_AB using continuous-cell direct reference solver."""
    return coulomb_matrix(grid, basis, state, backend="direct", max_basins=max_basins)


def basin_overlaps(
    grid: Grid,
    basis: GaussianBasis,
    state: ElectronicState,
    *,
    rho_vol_cut: float = 1e-3,
    max_basins: int = 256,
) -> dict[str, np.ndarray]:
    """Compute localization indices lambda(A), delocalization delta(A,B), and basin volumes."""
    ffi, lib = get_ffi_and_lib()
    out_nb = ffi.new("int32_t *")
    bids = np.empty(max_basins, dtype=np.int64)
    loc = np.zeros(max_basins, dtype=np.float64)
    deloc = np.zeros((max_basins, max_basins), dtype=np.float64)
    vols = np.zeros(max_basins, dtype=np.float64)

    check_status(
        lib.librsbint_basin_overlaps(
            grid.handle,
            basis.handle,
            state.handle,
            float(rho_vol_cut),
            int(max_basins),
            out_nb,
            ffi.from_buffer("int64_t *", bids),
            ffi.from_buffer("double *", loc),
            ffi.from_buffer("double *", deloc),
            ffi.from_buffer("double *", vols),
        )
    )
    nb = min(int(out_nb[0]), max_basins)
    return {
        "basin_ids": bids[:nb].copy(),
        "loc_idx": loc[:nb].copy(),
        "deloc_matrix": deloc[:nb, :nb].copy(),
        "volumes": vols[:nb].copy(),
    }
