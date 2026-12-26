"""High-level IQA runner (HF, Francisco 2016 DFT-IQA, full & active-space CAS 2-RDM)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._ffi import check_status, get_ffi_and_lib
from .basins import BasinGroups, BasinInfo, Partition, _unpack_wf_or_sbs
from .integrate import Grid, _check_max_basins, resolve_backend
from .model import ElectronicState, GaussianBasis, System
from .results import Results

BACKEND_MAP = {"direct": 0, "fmm": 1}
NUCLEAR_POLICY_MAP = {"separate": 0, "by_basin": 1, "auto": 1}
RDM_ORDER_MAP = {"chemist": 1, "physicist": 2}

# Canonical Libxc functional presets (docs/pendas_equations.md)
DFT_FUNCTIONAL_PRESETS: dict[str, tuple[list[int], list[float]]] = {
    "lda": ([1, 7], [1.0, 1.0]),  # Slater exchange + VWN5 correlation
    "svwn": ([1, 7], [1.0, 1.0]),
    "pbe": ([101, 130], [1.0, 1.0]),  # PBE exchange + PBE correlation
    "b3lyp": ([402], [1.0]),  # Libxc HYB_GGA_XC_B3LYP
    "pbe0": ([406], [1.0]),  # Libxc HYB_GGA_XC_PBEH (a_x = 0.25)
    "pbeh": ([406], [1.0]),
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


BasinGroupSpec = (
    BasinGroups
    | Mapping[str, Sequence[int | str | BasinInfo]]
    | Mapping[int, int]
    | Sequence[Sequence[int]]
)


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
) -> tuple[bool, list[str] | None, dict[str, list[int]] | None]:
    if basin_groups is None:
        check_status(lib.librsbint_set_basin_groups(0, ffi.NULL, ffi.NULL, 0))
        return False, None, None

    if isinstance(basin_groups, BasinGroups):
        bg = basin_groups
        check_status(
            lib.librsbint_set_basin_groups(
                int(bg.raw_basin_ids.size),
                ffi.from_buffer("int64_t *", bg.raw_basin_ids),
                ffi.from_buffer("int32_t *", bg.raw_to_group),
                int(bg.n_groups),
            )
        )
        return True, list(bg.labels), {k: list(v) for k, v in bg.groups.items()}

    if isinstance(basin_groups, Mapping):
        if not basin_groups:
            raise ValueError("basin_groups must map at least one basin to one group")
        if all(isinstance(k, str) for k in basin_groups):
            use_grid = grid if partition.nbasins == 0 else None
            report = partition.describe(system, basis, state, grid=use_grid)
            named_spec: Mapping[str, Sequence[int | str | BasinInfo]] = basin_groups  # type: ignore[assignment]
            bg = report.make_groups(named_spec, unmapped=unmapped_basins)
            check_status(
                lib.librsbint_set_basin_groups(
                    int(bg.raw_basin_ids.size),
                    ffi.from_buffer("int64_t *", bg.raw_basin_ids),
                    ffi.from_buffer("int32_t *", bg.raw_to_group),
                    int(bg.n_groups),
                )
            )
            return True, list(bg.labels), {k: list(v) for k, v in bg.groups.items()}

        raw_ids_list: list[int] = []
        raw_map_list: list[int] = []
        int_map: Mapping[int, int] = basin_groups  # type: ignore[assignment]
        uniq_g = sorted({int(v) for v in int_map.values()})
        g_to_slot = {g: idx + 1 for idx, g in enumerate(uniq_g)}
        grouped_dict: dict[str, list[int]] = {f"G{g}": [] for g in uniq_g}
        for bid, g in sorted(int_map.items()):
            ib = int(bid)
            ig = int(g)
            raw_ids_list.append(ib)
            raw_map_list.append(int(g_to_slot[ig]))
            grouped_dict[f"G{ig}"].append(ib)
        n_groups = len(uniq_g)
        group_labels = [f"G{g}" for g in uniq_g]
    else:
        raw_ids_list = []
        raw_map_list = []
        grouped_dict = {}
        seen: set[int] = set()
        for g_idx, members in enumerate(basin_groups, start=1):
            g_lbl = f"G{g_idx}"
            grouped_dict[g_lbl] = []
            for bid in members:
                ib = int(bid)
                if ib in seen:
                    raise ValueError(f"Duplicate basin id {ib} in basin_groups")
                seen.add(ib)
                raw_ids_list.append(ib)
                raw_map_list.append(g_idx)
                grouped_dict[g_lbl].append(ib)
        n_groups = len(basin_groups)
        group_labels = [f"G{i}" for i in range(1, n_groups + 1)]

    if n_groups <= 0 or not raw_ids_list:
        raise ValueError("basin_groups must map at least one basin to one group")

    raw_ids = np.ascontiguousarray(raw_ids_list, dtype=np.int64)
    raw_map = np.ascontiguousarray(raw_map_list, dtype=np.int32)
    check_status(
        lib.librsbint_set_basin_groups(
            int(raw_ids.size),
            ffi.from_buffer("int64_t *", raw_ids),
            ffi.from_buffer("int32_t *", raw_map),
            int(n_groups),
        )
    )
    return True, group_labels, grouped_dict


def hf_exchange(
    grid: Grid,
    basis: GaussianBasis,
    state: ElectronicState,
    *,
    backend: str = "auto",
    eps_fmm: float = 1e-7,
    localize_mos: bool = True,
    eps_screen: float = 1e-6,
    max_memory_mb: int = 4096,
    fmm_batch_cap: int = 32,
    max_basins: int = 256,
) -> dict[str, np.ndarray | float | str | bool]:
    """Compute exact HF/KS exchange matrix X_AB and localization/delocalization indices."""
    ffi, lib = get_ffi_and_lib()
    resolved_backend = resolve_backend(backend)

    check_status(
        lib.librsbint_set_iqa_options(
            1 if localize_mos else 0,
            float(eps_screen),
            int(max_memory_mb),
            int(fmm_batch_cap),
        )
    )

    out_nb = ffi.new("int32_t *")
    bids = np.empty(max_basins, dtype=np.int64)
    x_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
    loc_buf = np.zeros(max_basins, dtype=np.float64)
    deloc_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
    e_x = ffi.new("double *")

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
    return {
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
    eps_fmm: float = 1e-7,
    localize_mos: bool = True,
    eps_screen: float = 1e-6,
    max_memory_mb: int = 4096,
    fmm_batch_cap: int = 32,
    basin_groups: BasinGroupSpec | None = None,
    unmapped_basins: str = "error",
    duffy_order: int = 6,
    nuclear_policy: str = "by_basin",
    quality: str | None = None,
    atol: float | None = None,
    max_depth: int | None = None,
    max_points: int | None = None,
    rule_order: int | None = None,
    max_basins: int = 256,
) -> Results:
    """Run full real-space IQA energy decomposition on ANY real-space Partition.

    Call forms (identical regardless of whether ``partition`` is AIM, ELF, AIM+ELF, or
    another scalar-field / boolean partition)::

        res = lr.run_iqa(wf, partition, method="hf" | "dft_pendas2016" | "rdm", ...)
        res = lr.run_iqa(system, basis, state, partition, ...)

    Scaling controls:
      - ``localize_mos``: built-in Löwdin Pipek-Mezey orthogonal localization of occupied MOs
        (set ``False`` if you already pre-localized orbitals in PySCF or want canonical MOs).
      - ``eps_screen``: energy-audited Young L1-L2 screening budget in Eh (``0.0`` disables).
      - ``max_memory_mb`` / ``fmm_batch_cap``: FMM3D workspace budget and batch width ``nd``.
      - ``basin_groups``: optional :class:`BasinGroups`, named mapping
        ``{"Fe": ["Fe1"], "CO": ["C2", "O3"]}`` (supporting labels, glob patterns, or basin IDs),
        ``{raw_basin_id: group_id}``, or list of basin-ID lists to run exact fragment/group IQA
        (IQF) with reduced 2e cost.
      - ``unmapped_basins``: policy when passing a named ``basin_groups`` dict and some
        discovered basins are omitted: ``"error"`` (default), ``"rest"``, or ``"individual"``.
      - ``n_core`` (for ``method='rdm'``): number of doubly-occupied inactive orbitals when passing
        compact active-space ``(n_act, n_act)`` / ``(n_act, n_act, n_act, n_act)`` RDMs.
    """
    wf_obj: Any = None
    if hasattr(wf_or_system, "system") and hasattr(wf_or_system, "basis"):
        wf_obj = wf_or_system
        system: System = wf_or_system.system
        basis: GaussianBasis = wf_or_system.basis
        st: ElectronicState = wf_or_system.state
        part = basis_or_partition if isinstance(basis_or_partition, Partition) else partition
    else:
        system, basis, st = _unpack_wf_or_sbs(wf_or_system, basis_or_partition, state)
        part = partition
    if part is None:
        raise TypeError("Missing Partition argument in run_iqa")

    if method.lower() == "rdm" and wf_obj is not None:
        if dm1_mo is None:
            dm1_mo = getattr(wf_obj, "dm1_mo", None)
        if dm2_mo is None:
            dm2_mo = getattr(wf_obj, "dm2_mo", None)

    method_key = method.strip().lower()
    if method_key == "dft":
        method_key = "dft_pendas2016"
    if method_key not in ("hf", "dft_pendas2016", "rdm"):
        raise NotImplementedError(
            f"Unknown or unimplemented method {method!r}; supported: 'hf', 'dft' / "
            "'dft_pendas2016', 'rdm'"
        )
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

    owns_grid = grid is None
    if owns_grid:
        if quality is not None:
            active_grid = Grid.build(
                system,
                basis,
                st,
                part,
                quality=quality,
                atol=atol,
                max_depth=max_depth,
                max_points=max_points,
                rule_order=rule_order,
            )
        else:
            active_grid = Grid.build(
                system,
                basis,
                st,
                part,
                atol=1e-4 if atol is None else atol,
                max_depth=5 if max_depth is None else max_depth,
                max_points=60000 if max_points is None else max_points,
                rule_order=4 if rule_order is None else rule_order,
            )
    else:
        assert grid is not None
        active_grid = grid

    state = st
    partition = part

    ffi, lib = get_ffi_and_lib()
    grouped = False
    group_labels: list[str] | None = None
    group_membership: dict[str, list[int]] | None = None
    try:
        check_status(
            lib.librsbint_set_iqa_options(
                1 if localize_mos else 0,
                float(eps_screen),
                int(max_memory_mb),
                int(fmm_batch_cap),
            )
        )
        grouped, group_labels, group_membership = _configure_basin_groups(
            ffi,
            lib,
            basin_groups,
            system=system,
            basis=basis,
            state=state,
            partition=partition,
            grid=active_grid,
            unmapped_basins=unmapped_basins,
        )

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
        x_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
        loc_buf = np.zeros(max_basins, dtype=np.float64)
        deloc_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
        e_self = np.zeros(max_basins, dtype=np.float64)
        v_cl = np.zeros((max_basins, max_basins), dtype=np.float64)
        v_xc = np.zeros((max_basins, max_basins), dtype=np.float64)
        e_inter = np.zeros((max_basins, max_basins), dtype=np.float64)

        if method_key == "hf":
            scalars = np.zeros(12, dtype=np.float64)
            check_status(
                lib.librsbint_run_hf_iqa(
                    active_grid.handle,
                    partition.handle,
                    system.handle,
                    basis.handle,
                    state.handle,
                    BACKEND_MAP[resolved_backend],
                    float(eps_fmm),
                    int(duffy_order),
                    NUCLEAR_POLICY_MAP[nuclear_policy],
                    int(max_basins),
                    out_nb,
                    out_all_nuc,
                    ffi.from_buffer("int64_t *", bids),
                    ffi.from_buffer("int32_t *", nuc_map),
                    ffi.from_buffer("double *", pa),
                    ffi.from_buffer("double *", pb),
                    ffi.from_buffer("double *", kt),
                    ffi.from_buffer("double *", kl),
                    ffi.from_buffer("double *", ven),
                    ffi.from_buffer("double *", vnn),
                    ffi.from_buffer("double *", j_buf),
                    ffi.from_buffer("double *", x_buf),
                    ffi.from_buffer("double *", loc_buf),
                    ffi.from_buffer("double *", deloc_buf),
                    ffi.from_buffer("double *", e_self),
                    ffi.from_buffer("double *", v_cl),
                    ffi.from_buffer("double *", v_xc),
                    ffi.from_buffer("double *", e_inter),
                    ffi.from_buffer("double *", scalars),
                )
            )
            nb = _check_max_basins(int(out_nb[0]), max_basins, "run_iqa(hf)")
            ginfo = active_grid.info()
            perf = _fetch_last_perf(ffi, lib)
            labels = (
                group_labels[:nb]
                if (grouped and group_labels is not None)
                else partition.basin_labels(system, bids[:nb])
            )
            return Results(
                method="hf",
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
                x_matrix=x_buf[:nb, :nb].copy(),
                loc_idx=loc_buf[:nb].copy(),
                deloc_matrix=deloc_buf[:nb, :nb].copy(),
                e_self=e_self[:nb].copy(),
                v_cl=v_cl[:nb, :nb].copy(),
                v_xc=v_xc[:nb, :nb].copy(),
                e_inter=e_inter[:nb, :nb].copy(),
                totals={
                    "kinetic_tau": float(scalars[0]),
                    "v_en": float(scalars[1]),
                    "e_hartree": float(scalars[2]),
                    "e_exchange": float(scalars[3]),
                    "v_nn": float(scalars[4]),
                    "e_total_components": float(scalars[5]),
                    "e_total_assembled": float(scalars[6]),
                },
                diagnostics={
                    "assembly_residual": float(scalars[7]),
                    "unassigned_electrons": float(scalars[8]),
                    "tail_electrons": float(scalars[9]),
                    "wall_time_s": float(scalars[10]),
                    "peak_rss_mb": float(scalars[11]),
                    "nq": float(ginfo["nq"]),
                    "ncells": float(ginfo["ncells"]),
                    **perf,
                },
                metadata={
                    "eps_fmm": float(eps_fmm),
                    "duffy_order": int(duffy_order),
                    "localize_mos": bool(localize_mos),
                    "eps_screen": float(eps_screen),
                    "grouped_fragments": bool(grouped),
                    **(
                        {"fragment_groups": group_membership}
                        if group_membership is not None
                        else {}
                    ),
                },
                partition_kind=partition.kind,
                basin_labels=labels,
            )

        if method_key == "rdm":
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

            out_rank = ffi.new("int32_t *")
            w_xc_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
            w_full_buf = np.zeros((max_basins, max_basins), dtype=np.float64)
            scalars18 = np.zeros(18, dtype=np.float64)

            if n_core > 0:
                check_status(
                    lib.librsbint_run_cas_rdm2_iqa(
                        active_grid.handle,
                        partition.handle,
                        system.handle,
                        basis.handle,
                        state.handle,
                        int(n_core),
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
                        ffi.from_buffer("int64_t *", bids),
                        ffi.from_buffer("int32_t *", nuc_map),
                        ffi.from_buffer("double *", pa),
                        ffi.from_buffer("double *", pb),
                        ffi.from_buffer("double *", kt),
                        ffi.from_buffer("double *", kl),
                        ffi.from_buffer("double *", ven),
                        ffi.from_buffer("double *", vnn),
                        ffi.from_buffer("double *", j_buf),
                        ffi.from_buffer("double *", w_xc_buf),
                        ffi.from_buffer("double *", w_full_buf),
                        ffi.from_buffer("double *", e_self),
                        ffi.from_buffer("double *", v_cl),
                        ffi.from_buffer("double *", v_xc),
                        ffi.from_buffer("double *", e_inter),
                        ffi.from_buffer("double *", scalars18),
                    )
                )
            else:
                check_status(
                    lib.librsbint_run_rdm2_iqa(
                        active_grid.handle,
                        partition.handle,
                        system.handle,
                        basis.handle,
                        state.handle,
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
                        ffi.from_buffer("int64_t *", bids),
                        ffi.from_buffer("int32_t *", nuc_map),
                        ffi.from_buffer("double *", pa),
                        ffi.from_buffer("double *", pb),
                        ffi.from_buffer("double *", kt),
                        ffi.from_buffer("double *", kl),
                        ffi.from_buffer("double *", ven),
                        ffi.from_buffer("double *", vnn),
                        ffi.from_buffer("double *", j_buf),
                        ffi.from_buffer("double *", w_xc_buf),
                        ffi.from_buffer("double *", w_full_buf),
                        ffi.from_buffer("double *", e_self),
                        ffi.from_buffer("double *", v_cl),
                        ffi.from_buffer("double *", v_xc),
                        ffi.from_buffer("double *", e_inter),
                        ffi.from_buffer("double *", scalars18),
                    )
                )
            nb = _check_max_basins(int(out_nb[0]), max_basins, "run_iqa(rdm)")
            ginfo = active_grid.info()
            perf = _fetch_last_perf(ffi, lib)
            labels = (
                group_labels[:nb]
                if (grouped and group_labels is not None)
                else partition.basin_labels(system, bids[:nb])
            )
            return Results(
                method="rdm",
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
                x_matrix=w_xc_buf[:nb, :nb].copy(),
                loc_idx=np.zeros(nb, dtype=np.float64),
                deloc_matrix=np.zeros((nb, nb), dtype=np.float64),
                e_self=e_self[:nb].copy(),
                v_cl=v_cl[:nb, :nb].copy(),
                v_xc=v_xc[:nb, :nb].copy(),
                e_inter=e_inter[:nb, :nb].copy(),
                w_matrix=w_full_buf[:nb, :nb].copy(),
                totals={
                    "kinetic_tau": float(scalars18[0]),
                    "v_en": float(scalars18[1]),
                    "e_hartree": float(scalars18[2]),
                    "e_xc_pair": float(scalars18[3]),
                    "e_ee": float(scalars18[17]),
                    "v_nn": float(scalars18[4]),
                    "e_total_components": float(scalars18[5]),
                    "e_total_assembled": float(scalars18[6]),
                },
                diagnostics={
                    "assembly_residual": float(scalars18[7]),
                    "unassigned_electrons": float(scalars18[8]),
                    "tail_electrons": float(scalars18[9]),
                    "wall_time_s": float(scalars18[10]),
                    "peak_rss_mb": float(scalars18[11]),
                    "rdm2_trace": float(scalars18[12]),
                    "rdm2_trace_err": float(scalars18[13]),
                    "rdm2_contraction_err": float(scalars18[14]),
                    "rdm2_discarded_frob_norm": float(scalars18[15]),
                    "rdm2_recon_err_max": float(scalars18[16]),
                    "factor_rank": float(out_rank[0]),
                    "nq": float(ginfo["nq"]),
                    "ncells": float(ginfo["ncells"]),
                    **perf,
                },
                metadata={
                    "rdm_ordering": rdm_ordering,
                    "n_core": int(n_core),
                    "eig_tol": float(eig_tol),
                    "tol_invariant": float(tol_invariant),
                    "eps_fmm": float(eps_fmm),
                    "duffy_order": int(duffy_order),
                    "grouped_fragments": bool(grouped),
                    **(
                        {"fragment_groups": group_membership}
                        if group_membership is not None
                        else {}
                    ),
                },
                partition_kind=partition.kind,
                basin_labels=labels,
            )

        # DFT-IQA (Francisco et al., 2016)
        assert resolved_fids is not None and resolved_fwts is not None
        out_n_guarded = ffi.new("int32_t *")
        exc_semi_b = np.zeros(max_basins, dtype=np.float64)
        lam_b = np.zeros(max_basins, dtype=np.float64)
        vxc_in_b = np.zeros(max_basins, dtype=np.float64)
        scalars = np.zeros(16, dtype=np.float64)
        exx_ovr = -1.0 if exx_override is None else float(exx_override)

        check_status(
            lib.librsbint_run_dft_iqa(
                active_grid.handle,
                partition.handle,
                system.handle,
                basis.handle,
                state.handle,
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
                ffi.from_buffer("int64_t *", bids),
                ffi.from_buffer("int32_t *", nuc_map),
                ffi.from_buffer("double *", pa),
                ffi.from_buffer("double *", pb),
                ffi.from_buffer("double *", kt),
                ffi.from_buffer("double *", kl),
                ffi.from_buffer("double *", ven),
                ffi.from_buffer("double *", vnn),
                ffi.from_buffer("double *", j_buf),
                ffi.from_buffer("double *", x_buf),
                ffi.from_buffer("double *", loc_buf),
                ffi.from_buffer("double *", deloc_buf),
                ffi.from_buffer("double *", exc_semi_b),
                ffi.from_buffer("double *", lam_b),
                ffi.from_buffer("double *", vxc_in_b),
                ffi.from_buffer("double *", e_self),
                ffi.from_buffer("double *", v_cl),
                ffi.from_buffer("double *", v_xc),
                ffi.from_buffer("double *", e_inter),
                ffi.from_buffer("double *", scalars),
            )
        )
        nb = _check_max_basins(int(out_nb[0]), max_basins, "run_iqa(dft)")
        ginfo = active_grid.info()
        perf = _fetch_last_perf(ffi, lib)
        domain_status = (
            "validated_qtaim" if not allow_experimental_non_atomic else "experimental_non_atomic"
        )
        labels = (
            group_labels[:nb]
            if (grouped and group_labels is not None)
            else partition.basin_labels(system, bids[:nb])
        )
        return Results(
            method="dft_pendas2016",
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
            x_matrix=x_buf[:nb, :nb].copy(),
            loc_idx=loc_buf[:nb].copy(),
            deloc_matrix=deloc_buf[:nb, :nb].copy(),
            e_self=e_self[:nb].copy(),
            v_cl=v_cl[:nb, :nb].copy(),
            v_xc=v_xc[:nb, :nb].copy(),
            e_inter=e_inter[:nb, :nb].copy(),
            exc_semi_basin=exc_semi_b[:nb].copy(),
            lambda_scale=lam_b[:nb].copy(),
            vxc_intra=vxc_in_b[:nb].copy(),
            totals={
                "kinetic_tau": float(scalars[0]),
                "v_en": float(scalars[1]),
                "e_hartree": float(scalars[2]),
                "e_exchange_ks": float(scalars[3]),
                "v_nn": float(scalars[4]),
                "e_total_components": float(scalars[5]),
                "e_total_assembled": float(scalars[6]),
                "e_xc_semi": float(scalars[12]),
                "e_xc_dft": float(scalars[13]),
            },
            diagnostics={
                "assembly_residual": float(scalars[7]),
                "unassigned_electrons": float(scalars[8]),
                "tail_electrons": float(scalars[9]),
                "wall_time_s": float(scalars[10]),
                "peak_rss_mb": float(scalars[11]),
                "dft_additivity_residual": float(scalars[15]),
                "n_guarded_basins": float(out_n_guarded[0]),
                "nq": float(ginfo["nq"]),
                "ncells": float(ginfo["ncells"]),
                **perf,
            },
            metadata={
                "partition_method": "Francisco2016",
                "domain_status": domain_status,
                "functional": func_label,
                "hyb_exx_frac": float(scalars[14]),
                "eps_fmm": float(eps_fmm),
                "duffy_order": int(duffy_order),
                "localize_mos": bool(localize_mos),
                "eps_screen": float(eps_screen),
                "grouped_fragments": bool(grouped),
                **({"fragment_groups": group_membership} if group_membership is not None else {}),
            },
            partition_kind=partition.kind,
            basin_labels=labels,
        )
    finally:
        if grouped:
            lib.librsbint_set_basin_groups(0, ffi.NULL, ffi.NULL, 0)
        if owns_grid:
            active_grid.close()
