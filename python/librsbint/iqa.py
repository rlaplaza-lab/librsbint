"""High-level IQA runner (HF, Francisco 2016 DFT-IQA, full & active-space CAS 2-RDM)."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ._ffi import check_status, get_ffi_and_lib
from .basins import BasinGroups, BasinGroupSpec, BasinInfo, Partition, _unpack_wf_and_partition
from .integrate import BACKEND_MAP, Grid, _check_max_basins, resolve_backend
from .model import ElectronicState, GaussianBasis, System
from .results import Results

if TYPE_CHECKING:
    from .symmetry import BasinSymmetry

NUCLEAR_POLICY_MAP = {"separate": 0, "by_basin": 1, "auto": 1}
RDM_ORDER_MAP = {"chemist": 1, "physicist": 2}
ISDF_MODE_MAP = {"off": 0, "auto": 1, "on": 2}

DFT_FUNCTIONAL_PRESETS: dict[str, tuple[list[int], list[float]]] = {
    "lda": ([1, 7], [1.0, 1.0]),
    "svwn": ([1, 7], [1.0, 1.0]),
    "pbe": ([101, 130], [1.0, 1.0]),
    "b3lyp": ([402], [1.0]),
    "pbe0": ([406], [1.0]),
    "pbeh": ([406], [1.0]),
}

DFT_FUNCTIONAL_EXX: dict[str, float] = {
    "lda": 0.0,
    "svwn": 0.0,
    "pbe": 0.0,
    "b3lyp": 0.20,
    "pbe0": 0.25,
    "pbeh": 0.25,
}


def libxc_version() -> tuple[int, int, int]:
    """Return linked Libxc (major, minor, micro) version tuple."""
    ffi, lib = get_ffi_and_lib()
    mj = ffi.new("int32_t *")
    mn = ffi.new("int32_t *")
    mc = ffi.new("int32_t *")
    check_status(lib.librsbint_libxc_version(mj, mn, mc))
    return int(mj[0]), int(mn[0]), int(mc[0])


def _fetch_last_perf(ffi: Any, lib: Any) -> dict[str, float]:
    timings = np.zeros(8, dtype=np.float64)
    counts = np.zeros(3, dtype=np.int64)
    check_status(
        lib.librsbint_get_last_perf(
            ffi.from_buffer("double *", timings),
            ffi.from_buffer("int64_t *", counts),
        )
    )
    return {
        "t_1e_s": float(timings[0]),
        "t_coulomb_s": float(timings[1]),
        "t_fmm_solve_s": float(timings[2]),
        "t_nearfield_s": float(timings[3]),
        "t_localize_s": float(timings[4]),
        "t_exchange_s": float(timings[5]),
        "t_xc_s": float(timings[6]),
        "n_fmm_calls": float(counts[0]),
        "n_pairs_total": float(counts[1]),
        "n_pairs_kept": float(counts[2]),
    }


def _apply_basin_groups(
    ffi: Any, lib: Any, bg: BasinGroups
) -> tuple[bool, list[str], dict[str, list[int]], BasinGroups]:
    check_status(
        lib.librsbint_set_basin_groups(
            int(bg.raw_basin_ids.size),
            ffi.from_buffer("int64_t *", bg.raw_basin_ids),
            ffi.from_buffer("int32_t *", bg.raw_to_group),
            int(bg.n_groups),
        )
    )
    return True, list(bg.labels), {k: list(v) for k, v in bg.groups.items()}, bg


def _configure_basin_groups(
    ffi: Any,
    lib: Any,
    basin_groups: BasinGroupSpec | None,
    *,
    system: System,
    basis: GaussianBasis,
    state: ElectronicState,
    partition: Partition,
    grid: Grid,
    unmapped_basins: str = "error",
) -> tuple[bool, list[str] | None, dict[str, list[int]] | None, BasinGroups | None]:
    if basin_groups is None:
        check_status(lib.librsbint_set_basin_groups(0, ffi.NULL, ffi.NULL, 0))
        return False, None, None, None

    if isinstance(basin_groups, BasinGroups):
        return _apply_basin_groups(ffi, lib, basin_groups)

    if isinstance(basin_groups, Mapping):
        if not basin_groups:
            raise ValueError("basin_groups must map at least one basin to one group")
        if all(isinstance(k, str) for k in basin_groups):
            use_grid = grid if partition.nbasins == 0 else None
            report = partition.describe(system, basis, state, grid=use_grid)
            named_spec: Mapping[str, Sequence[int | str | BasinInfo]] = basin_groups  # type: ignore[assignment]
            return _apply_basin_groups(
                ffi, lib, report.make_groups(named_spec, unmapped=unmapped_basins)
            )
        int_map: Mapping[int, int] = basin_groups  # type: ignore[assignment]
        grouped_int: dict[str, list[int]] = {
            f"G{g}": [] for g in sorted({int(v) for v in int_map.values()})
        }
        for bid, g in sorted(int_map.items()):
            grouped_int[f"G{int(g)}"].append(int(bid))
        return _apply_basin_groups(ffi, lib, BasinGroups.from_groups(grouped_int))

    if not basin_groups:
        raise ValueError("basin_groups must map at least one basin to one group")
    grouped_seq = {
        f"G{g_idx}": [int(bid) for bid in members]
        for g_idx, members in enumerate(basin_groups, start=1)
    }
    return _apply_basin_groups(ffi, lib, BasinGroups.from_groups(grouped_seq))


def hf_exchange(
    grid: Grid,
    basis: GaussianBasis,
    state: ElectronicState,
    *,
    backend: str = "auto",
    eps_fmm: float = 5e-6,
    localize_mos: bool = True,
    eps_screen: float = 1e-6,
    max_memory_mb: int = 4096,
    fmm_batch_cap: int = 48,
    isdf_mode: str = "auto",
    isdf_rank_factor: float = 8.0,
    symmetry: BasinSymmetry | None = None,
    max_basins: int = 256,
) -> dict[str, np.ndarray | float | str | bool]:
    """Compute exact HF/KS exchange matrix X_AB and localization/delocalization indices."""
    from .symmetry import (
        active_basin_symmetry,
        needs_post_symmetrization,
        symmetrize_basin_dict,
    )

    ffi, lib = get_ffi_and_lib()
    resolved_backend = resolve_backend(backend)
    isdf_key = isdf_mode.strip().lower()
    if isdf_key not in ISDF_MODE_MAP:
        raise ValueError(f"Unknown isdf_mode {isdf_mode!r}; expected 'off', 'auto', or 'on'")

    check_status(
        lib.librsbint_set_iqa_options(
            1 if localize_mos else 0,
            float(eps_screen),
            int(max_memory_mb),
            int(fmm_batch_cap),
        )
    )
    check_status(
        lib.librsbint_set_advanced_options(
            -1, -1, -1, -1, -1, -1, ISDF_MODE_MAP[isdf_key], float(isdf_rank_factor)
        )
    )

    out_nb = ffi.new("int32_t *")
    bids = np.empty(max_basins, dtype=np.int64)
    x_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
    loc_buf = np.zeros(max_basins, dtype=np.float64)
    deloc_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
    e_x = ffi.new("double *")

    with active_basin_symmetry(symmetry):
        check_status(
            lib.librsbint_hf_exchange(
                grid.handle,
                basis.handle,
                state.handle,
                BACKEND_MAP[resolved_backend],
                float(eps_fmm),
                int(max_basins),
                out_nb,
                ffi.from_buffer("int64_t *", bids),
                ffi.from_buffer("double *", x_buf),
                ffi.from_buffer("double *", loc_buf),
                ffi.from_buffer("double *", deloc_buf),
                e_x,
            )
        )
    nb = _check_max_basins(int(out_nb[0]), max_basins, "hf_exchange")
    x_mat = x_buf[:nb, :nb].copy()
    out: dict[str, np.ndarray | float | str | bool] = {
        "basin_ids": bids[:nb].copy(),
        "x_matrix": x_mat,
        "e_exchange": float(e_x[0]),
        "e_exchange_intra": 0.5 * np.diag(x_mat),
        "loc_idx": loc_buf[:nb].copy(),
        "deloc_matrix": deloc_buf[:nb, :nb].copy(),
        "backend": resolved_backend,
        "matrix_convention": "raw_ordered",
        "diagonal_includes_half": False,
    }
    if symmetry is not None and needs_post_symmetrization(symmetry):
        return symmetrize_basin_dict(
            out, symmetry, vec_keys=("loc_idx",), mat_keys=("x_matrix", "deloc_matrix")
        )
    return out


def run_iqa(
    wf_or_system: Any,
    basis_or_partition: Any,
    state: ElectronicState | None = None,
    partition: Partition | None = None,
    *,
    grid: Grid | None = None,
    method: str = "hf",
    functional: str | None = None,
    func_ids: list[int] | None = None,
    func_weights: list[float] | None = None,
    exx_override: float | None = None,
    allow_experimental_non_atomic: bool = False,
    dm1_mo: np.ndarray | None = None,
    dm2_mo: np.ndarray | None = None,
    n_core: int = 0,
    rdm_ordering: str = "chemist",
    eig_tol: float = 1e-12,
    tol_invariant: float = 1e-6,
    backend: str = "auto",
    eps_fmm: float = 5e-6,
    localize_mos: bool = True,
    eps_screen: float = 1e-6,
    max_memory_mb: int = 4096,
    fmm_batch_cap: int = 48,
    basin_groups: BasinGroupSpec | None = None,
    unmapped_basins: str = "error",
    duffy_order: int = 6,
    nuclear_policy: str = "by_basin",
    quality: str | None = None,
    atol: float | None = None,
    rtol: float | None = None,
    init_level: int = 2,
    max_depth: int | None = None,
    max_points: int | None = None,
    rule_order: int | None = None,
    cutcell_mode: str = "implicit",
    rule_family: str = "tensor_gl",
    use_beta_spheres: bool = True,
    use_tail_frusta: bool = False,
    use_multipoles: bool = True,
    use_analytic_rowsum: bool = False,
    isdf_mode: str = "auto",
    isdf_rank_factor: float = 8.0,
    use_symmetry: bool = True,
    symmetry: BasinSymmetry | None = None,
    symmetry_tol: float = 2e-3,
    symmetry_density_tol: float = 1e-5,
    max_basins: int = 256,
) -> Results:
    """Run full real-space IQA energy decomposition on ANY real-space Partition."""
    from .symmetry import (
        active_basin_symmetry,
        adapt_basin_symmetry_for_groups,
        needs_post_symmetrization,
        resolve_basin_symmetry,
        symmetrize_results,
        symmetry_metadata,
    )

    wf_obj, system, basis, st, part = _unpack_wf_and_partition(
        wf_or_system, basis_or_partition, state, partition, caller="run_iqa"
    )

    method_key = method.strip().lower()
    if method_key == "dft":
        method_key = "dft_pendas2016"
    if method_key not in ("hf", "dft_pendas2016", "rdm"):
        raise NotImplementedError(
            f"Unknown or unimplemented method {method!r}; supported: 'hf', 'dft' / "
            "'dft_pendas2016', 'rdm'"
        )
    if method_key == "rdm" and wf_obj is not None:
        if dm1_mo is None:
            dm1_mo = getattr(wf_obj, "dm1_mo", None)
        if dm2_mo is None:
            dm2_mo = getattr(wf_obj, "dm2_mo", None)

    resolved_backend = resolve_backend(backend)
    if nuclear_policy not in NUCLEAR_POLICY_MAP:
        raise ValueError(
            f"Unknown nuclear_policy {nuclear_policy!r}; expected 'by_basin', 'separate', or 'auto'"
        )

    resolved_fids: np.ndarray | None = None
    resolved_fwts: np.ndarray | None = None
    func_label = ""
    if method_key == "dft_pendas2016":
        if func_ids is not None:
            resolved_fids = np.ascontiguousarray(func_ids, dtype=np.int32)
            resolved_fwts = np.ascontiguousarray(
                func_weights if func_weights is not None else [1.0] * len(func_ids),
                dtype=np.float64,
            )
            if resolved_fids.size == 0 or resolved_fwts.size != resolved_fids.size:
                raise ValueError("func_ids and func_weights must be non-empty and of equal length")
            func_label = ",".join(str(int(x)) for x in resolved_fids)
        else:
            key = (functional or "pbe").lower()
            if key not in DFT_FUNCTIONAL_PRESETS:
                raise ValueError(
                    f"Unknown functional preset {key!r}; choose from "
                    f"{sorted(DFT_FUNCTIONAL_PRESETS)} or pass explicit func_ids=[...]"
                )
            fids_l, fwts_l = DFT_FUNCTIONAL_PRESETS[key]
            resolved_fids = np.ascontiguousarray(fids_l, dtype=np.int32)
            resolved_fwts = np.ascontiguousarray(fwts_l, dtype=np.float64)
            func_label = key

    d1: np.ndarray | None = None
    d2: np.ndarray | None = None
    nmo = 0
    if method_key == "rdm":
        if n_core < 0:
            raise ValueError(f"n_core must be non-negative, got {n_core}")
        if dm1_mo is None or dm2_mo is None:
            raise ValueError(
                "method='rdm' requires dm1_mo (nmo, nmo) and dm2_mo (nmo, nmo, nmo, nmo)"
            )
        if rdm_ordering not in RDM_ORDER_MAP:
            raise ValueError(
                f"Unknown rdm_ordering {rdm_ordering!r}; expected 'chemist' or 'physicist'"
            )
        d1 = np.ascontiguousarray(dm1_mo, dtype=np.float64)
        d2 = np.ascontiguousarray(dm2_mo, dtype=np.float64)
        nmo = int(d1.shape[0])
        if d1.shape != (nmo, nmo) or d2.shape != (nmo, nmo, nmo, nmo):
            raise ValueError(
                f"dm1_mo {d1.shape} and dm2_mo {d2.shape} must have shapes "
                "(nmo,nmo) and (nmo,nmo,nmo,nmo)"
            )

    isdf_key = isdf_mode.strip().lower()
    if isdf_key not in ISDF_MODE_MAP:
        raise ValueError(f"Unknown isdf_mode {isdf_mode!r}; expected 'off', 'auto', or 'on'")

    owns_grid = grid is None
    if owns_grid:
        active_grid = Grid.build(
            system,
            basis,
            st,
            part,
            quality=quality,
            atol=atol,
            rtol=rtol,
            init_level=init_level,
            max_depth=max_depth,
            max_points=max_points,
            rule_order=rule_order,
            cutcell_mode=cutcell_mode,
            rule_family=rule_family,
            use_beta_spheres=use_beta_spheres,
            use_tail_frusta=use_tail_frusta,
        )
    else:
        assert grid is not None
        active_grid = grid

    ffi, lib = get_ffi_and_lib()
    grouped = False
    sym_stack = contextlib.ExitStack()
    try:
        check_status(
            lib.librsbint_set_iqa_options(
                1 if localize_mos else 0,
                float(eps_screen),
                int(max_memory_mb),
                int(fmm_batch_cap),
            )
        )
        check_status(
            lib.librsbint_set_advanced_options(
                -1,
                -1,
                -1,
                -1,
                1 if use_multipoles else 0,
                1 if use_analytic_rowsum else 0,
                ISDF_MODE_MAP[isdf_key],
                float(isdf_rank_factor),
            )
        )
        grouped, group_labels, group_membership, bg_obj = _configure_basin_groups(
            ffi,
            lib,
            basin_groups,
            system=system,
            basis=basis,
            state=st,
            partition=part,
            grid=active_grid,
            unmapped_basins=unmapped_basins,
        )

        active_bsym = resolve_basin_symmetry(
            system,
            part,
            basis,
            st,
            use_symmetry=use_symmetry,
            symmetry=symmetry,
            tol_bohr=symmetry_tol,
            tol_density=symmetry_density_tol,
            dm1_mo=d1,
            dm2_mo=d2,
            n_core=n_core,
            rdm_ordering=rdm_ordering,
        )
        if grouped and bg_obj is not None and active_bsym is not None:
            active_bsym = adapt_basin_symmetry_for_groups(active_bsym, bg_obj)

        natom = system.natom
        out_nb = ffi.new("int32_t *")
        out_all_nuc = ffi.new("int32_t *")
        bids = np.empty(max_basins, dtype=np.int64)
        nuc_map = np.zeros(natom, dtype=np.int32)
        pa = np.zeros(max_basins, dtype=np.float64)
        pb = np.zeros(max_basins, dtype=np.float64)
        kt = np.zeros(max_basins, dtype=np.float64)
        kl = np.zeros(max_basins, dtype=np.float64)
        ven = np.zeros((max_basins, natom), dtype=np.float64)
        vnn = np.zeros((natom, natom), dtype=np.float64)
        j_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
        e_self = np.zeros(max_basins, dtype=np.float64)
        v_cl = np.zeros((max_basins, max_basins), dtype=np.float64)
        v_xc = np.zeros((max_basins, max_basins), dtype=np.float64)
        e_inter = np.zeros((max_basins, max_basins), dtype=np.float64)

        common_handles = (active_grid.handle, part.handle, system.handle, basis.handle, st.handle)
        common_out_prefix = (
            ffi.from_buffer("int64_t *", bids),
            ffi.from_buffer("int32_t *", nuc_map),
            ffi.from_buffer("double *", pa),
            ffi.from_buffer("double *", pb),
            ffi.from_buffer("double *", kt),
            ffi.from_buffer("double *", kl),
            ffi.from_buffer("double *", ven),
            ffi.from_buffer("double *", vnn),
            ffi.from_buffer("double *", j_buf),
        )
        common_out_suffix = (
            ffi.from_buffer("double *", e_self),
            ffi.from_buffer("double *", v_cl),
            ffi.from_buffer("double *", v_xc),
            ffi.from_buffer("double *", e_inter),
        )

        extra_totals: dict[str, float] = {}
        extra_diag: dict[str, float] = {}
        extra_meta: dict[str, Any] = {}
        exc_semi_out: np.ndarray | None = None
        lambda_out: np.ndarray | None = None
        vxc_intra_out: np.ndarray | None = None
        w_out: np.ndarray | None = None

        sym_activated = sym_stack.enter_context(active_basin_symmetry(active_bsym))
        if method_key == "rdm":
            assert d1 is not None and d2 is not None
            out_rank = ffi.new("int32_t *")
            w_xc_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
            w_full_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
            loc_buf = np.zeros(max_basins, dtype=np.float64)
            deloc_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
            scalars = np.zeros(18, dtype=np.float64)
            rdm_tail = (
                nmo,
                ffi.from_buffer("double *", d1),
                ffi.from_buffer("double *", d2),
                RDM_ORDER_MAP[rdm_ordering],
                float(eig_tol),
                float(tol_invariant),
                BACKEND_MAP[resolved_backend],
                float(eps_fmm),
                int(duffy_order),
                NUCLEAR_POLICY_MAP[nuclear_policy],
                int(max_basins),
                out_nb,
                out_all_nuc,
                out_rank,
                *common_out_prefix,
                ffi.from_buffer("double *", w_xc_buf),
                ffi.from_buffer("double *", w_full_buf),
                ffi.from_buffer("double *", loc_buf),
                ffi.from_buffer("double *", deloc_buf),
                *common_out_suffix,
                ffi.from_buffer("double *", scalars),
            )
            if n_core > 0:
                check_status(
                    lib.librsbint_run_cas_rdm2_iqa(*common_handles, int(n_core), *rdm_tail)
                )
            else:
                check_status(lib.librsbint_run_rdm2_iqa(*common_handles, *rdm_tail))
            nb = _check_max_basins(int(out_nb[0]), max_basins, "run_iqa(rdm)")
            x_mat = w_xc_buf[:nb, :nb].copy()
            loc_arr = loc_buf[:nb].copy()
            deloc_arr = deloc_buf[:nb, :nb].copy()
            w_out = w_full_buf[:nb, :nb].copy()
            extra_totals = {"e_xc_pair": float(scalars[3]), "e_ee": float(scalars[17])}
            extra_diag = {
                "rdm2_trace": float(scalars[12]),
                "rdm2_trace_err": float(scalars[13]),
                "rdm2_contraction_err": float(scalars[14]),
                "rdm2_discarded_frob_norm": float(scalars[15]),
                "rdm2_recon_err_max": float(scalars[16]),
                "factor_rank": float(out_rank[0]),
            }
            extra_meta = {
                "rdm_ordering": rdm_ordering,
                "n_core": int(n_core),
                "eig_tol": float(eig_tol),
                "tol_invariant": float(tol_invariant),
            }
        else:
            x_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
            loc_buf = np.zeros(max_basins, dtype=np.float64)
            deloc_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
            if method_key == "hf":
                scalars = np.zeros(12, dtype=np.float64)
                check_status(
                    lib.librsbint_run_hf_iqa(
                        *common_handles,
                        BACKEND_MAP[resolved_backend],
                        float(eps_fmm),
                        int(duffy_order),
                        NUCLEAR_POLICY_MAP[nuclear_policy],
                        int(max_basins),
                        out_nb,
                        out_all_nuc,
                        *common_out_prefix,
                        ffi.from_buffer("double *", x_buf),
                        ffi.from_buffer("double *", loc_buf),
                        ffi.from_buffer("double *", deloc_buf),
                        *common_out_suffix,
                        ffi.from_buffer("double *", scalars),
                    )
                )
                nb = _check_max_basins(int(out_nb[0]), max_basins, "run_iqa(hf)")
                extra_totals = {"e_exchange": float(scalars[3])}
                extra_meta = {
                    "localize_mos": bool(localize_mos),
                    "eps_screen": float(eps_screen),
                }
            else:
                assert resolved_fids is not None and resolved_fwts is not None
                out_n_guarded = ffi.new("int32_t *")
                exc_semi_b = np.zeros(max_basins, dtype=np.float64)
                lam_b = np.zeros(max_basins, dtype=np.float64)
                vxc_in_b = np.zeros(max_basins, dtype=np.float64)
                scalars = np.zeros(16, dtype=np.float64)
                exx_ovr = -1.0 if exx_override is None else float(exx_override)
                check_status(
                    lib.librsbint_run_dft_iqa(
                        *common_handles,
                        int(resolved_fids.size),
                        ffi.from_buffer("int32_t *", resolved_fids),
                        ffi.from_buffer("double *", resolved_fwts),
                        exx_ovr,
                        1 if allow_experimental_non_atomic else 0,
                        BACKEND_MAP[resolved_backend],
                        float(eps_fmm),
                        int(duffy_order),
                        NUCLEAR_POLICY_MAP[nuclear_policy],
                        int(max_basins),
                        out_nb,
                        out_all_nuc,
                        out_n_guarded,
                        *common_out_prefix,
                        ffi.from_buffer("double *", x_buf),
                        ffi.from_buffer("double *", loc_buf),
                        ffi.from_buffer("double *", deloc_buf),
                        ffi.from_buffer("double *", exc_semi_b),
                        ffi.from_buffer("double *", lam_b),
                        ffi.from_buffer("double *", vxc_in_b),
                        *common_out_suffix,
                        ffi.from_buffer("double *", scalars),
                    )
                )
                nb = _check_max_basins(int(out_nb[0]), max_basins, "run_iqa(dft)")
                exc_semi_out = exc_semi_b[:nb].copy()
                lambda_out = lam_b[:nb].copy()
                vxc_intra_out = vxc_in_b[:nb].copy()
                extra_totals = {
                    "e_exchange_ks": float(scalars[3]),
                    "e_xc_semi": float(scalars[12]),
                    "e_xc_dft": float(scalars[13]),
                }
                extra_diag = {
                    "dft_additivity_residual": float(scalars[15]),
                    "n_guarded_basins": float(out_n_guarded[0]),
                }
                extra_meta = {
                    "partition_method": "Francisco2016",
                    "domain_status": (
                        "experimental_non_atomic"
                        if allow_experimental_non_atomic
                        else "validated_qtaim"
                    ),
                    "functional": func_label,
                    "hyb_exx_frac": float(scalars[14]),
                    "localize_mos": bool(localize_mos),
                    "eps_screen": float(eps_screen),
                }
            x_mat = x_buf[:nb, :nb].copy()
            loc_arr = loc_buf[:nb].copy()
            deloc_arr = deloc_buf[:nb, :nb].copy()

        sym_meta = symmetry_metadata(active_bsym, nb, activated=sym_activated)

        ginfo = active_grid.info()
        perf = _fetch_last_perf(ffi, lib)
        labels = (
            group_labels[:nb]
            if (grouped and group_labels is not None)
            else part.basin_labels(system, bids[:nb])
        )
        res = Results(
            method=method_key,
            backend=resolved_backend,
            nuclear_policy=nuclear_policy,
            all_nuclei_assigned=bool(out_all_nuc[0]),
            basin_ids=bids[:nb].copy(),
            nucleus_to_basin=nuc_map.copy(),
            pop_alpha=pa[:nb].copy(),
            pop_beta=pb[:nb].copy(),
            kinetic_tau=kt[:nb].copy(),
            kinetic_lap=kl[:nb].copy(),
            v_en=ven[:nb, :].copy(),
            v_nn=vnn.copy(),
            j_matrix=j_buf[:nb, :nb].copy(),
            x_matrix=x_mat,
            loc_idx=loc_arr,
            deloc_matrix=deloc_arr,
            e_self=e_self[:nb].copy(),
            v_cl=v_cl[:nb, :nb].copy(),
            v_xc=v_xc[:nb, :nb].copy(),
            e_inter=e_inter[:nb, :nb].copy(),
            exc_semi_basin=exc_semi_out,
            lambda_scale=lambda_out,
            vxc_intra=vxc_intra_out,
            w_matrix=w_out,
            totals={
                "kinetic_tau": float(scalars[0]),
                "v_en": float(scalars[1]),
                "e_hartree": float(scalars[2]),
                "v_nn": float(scalars[4]),
                "e_total_components": float(scalars[5]),
                "e_total_assembled": float(scalars[6]),
                **extra_totals,
            },
            diagnostics={
                "assembly_residual": float(scalars[7]),
                "unassigned_electrons": float(scalars[8]),
                "tail_electrons": float(scalars[9]),
                "wall_time_s": float(scalars[10]),
                "peak_rss_mb": float(scalars[11]),
                "nq": float(ginfo["nq"]),
                "ncells": float(ginfo["ncells"]),
                "est_err_smooth": float(ginfo["est_err_smooth"]),
                "est_err_geometry": float(ginfo["est_err_geometry"]),
                **extra_diag,
                **perf,
            },
            metadata={
                "eps_fmm": float(eps_fmm),
                "duffy_order": int(duffy_order),
                "grouped_fragments": bool(grouped),
                **({"fragment_groups": group_membership} if group_membership is not None else {}),
                **sym_meta,
                **extra_meta,
            },
            partition_kind=part.kind,
            basin_labels=labels,
        )
        if (
            active_bsym is not None
            and needs_post_symmetrization(active_bsym)
            and nb == int(active_bsym.basin_ids.size)
        ):
            return symmetrize_results(res, active_bsym)
        return res
    finally:
        sym_stack.close()
        if grouped:
            lib.librsbint_set_basin_groups(0, ffi.NULL, ffi.NULL, 0)
        lib.librsbint_set_iqa_options(1, 1e-6, 4096, 48)
        lib.librsbint_set_advanced_options(-1, -1, -1, -1, 1, 0, ISDF_MODE_MAP["auto"], 8.0)
        if owns_grid:
            active_grid.close()
