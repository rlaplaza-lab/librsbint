"""Point-group symmetry analysis, electronic verification, auditing, and symmetrization.

All point-group detection, symmetry operations, subgroups, atom-orbit fragmentation,
coordinate symmetrization, and continuous symmetry measures (CSM) delegate directly
to ``libmolsymm`` (``import molsymm``) rather than reimplementing point-group logic.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import molsymm
import numpy as np

from ._common import ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM
from ._ffi import check_status, get_ffi_and_lib
from .basins import CLASS_OK, BasinGroups, Partition, _unpack_wf_or_sbs

if TYPE_CHECKING:
    from .model import ElectronicState, GaussianBasis, System
    from .results import Results

_FINITE_SUBGROUP_PREFERENCE: tuple[str, ...] = (
    "Oh",
    "Td",
    "D6h",
    "D4h",
    "D3h",
    "D2h",
    "C2v",
    "C2h",
    "D2",
    "Ci",
    "Cs",
    "C2",
    "C1",
)

_PROBE_OFFSETS_BOHR: np.ndarray = np.array(
    [[0.31, 0.53, 0.71], [-0.43, 0.29, -0.61], [0.67, -0.37, 0.23]],
    dtype=np.float64,
)

_CHARGE_EQ_TOL = 1e-6
_MIN_ATOM_MATCH_TOL = 1e-2
_BASIN_VAL_REL_TOL = 0.10
_MAX_RDM_PROBES = 6


def _recover_frame(
    coords_bohr: np.ndarray, frame_xyz_bohr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Recover SO(3) rotation ``Q`` and ``origin`` such that ``frame = Q @ (coords - origin)``."""
    n = int(coords_bohr.shape[0])
    if n <= 1:
        origin = coords_bohr[0].copy() if n == 1 else np.zeros(3, dtype=np.float64)
        return np.eye(3, dtype=np.float64), np.ascontiguousarray(origin, dtype=np.float64)

    c_in = np.mean(coords_bohr, axis=0)
    c_fr = np.mean(frame_xyz_bohr, axis=0)
    u_mat, _, vt_mat = np.linalg.svd((frame_xyz_bohr - c_fr).T @ (coords_bohr - c_in))
    sign = 1.0 if float(np.linalg.det(u_mat @ vt_mat)) >= 0.0 else -1.0
    q_mat = u_mat @ np.diag([1.0, 1.0, sign]) @ vt_mat
    origin = c_in - q_mat.T @ c_fr
    return (
        np.ascontiguousarray(q_mat, dtype=np.float64),
        np.ascontiguousarray(origin, dtype=np.float64),
    )


def _find_identity_index(ops: np.ndarray) -> int:
    errs = np.max(np.abs(ops - np.eye(3, dtype=np.float64)[None, :, :]), axis=(1, 2))
    return int(np.argmin(errs))


def _match_op_in_subset(target: np.ndarray, sub_ops: np.ndarray, mat_tol: float) -> int:
    errs = np.max(np.abs(sub_ops - target[None, :, :]), axis=(1, 2))
    idx = int(np.argmin(errs))
    return idx if float(errs[idx]) <= mat_tol else -1


def _has_valid_inverse(
    pos_i: int, kept: list[int], sub_ops: np.ndarray, perms: np.ndarray | None, mat_tol: float
) -> bool:
    j_inv = _match_op_in_subset(sub_ops[pos_i].T, sub_ops, mat_tol)
    if j_inv < 0:
        return False
    if perms is None:
        return True
    p_i = perms[kept[pos_i]]
    return bool(np.array_equal(perms[kept[j_inv]][p_i], np.arange(p_i.size, dtype=p_i.dtype)))


def _find_unclosed_ops(
    kept: list[int], ops: np.ndarray, perms: np.ndarray | None, mat_tol: float
) -> set[int]:
    sub_ops = ops[kept]
    bad: set[int] = set()
    for pos_i, g_i in enumerate(kept):
        if not _has_valid_inverse(pos_i, kept, sub_ops, perms, mat_tol):
            bad.add(g_i)
            continue
        for pos_j, g_j in enumerate(kept):
            j_prod = _match_op_in_subset(sub_ops[pos_i] @ sub_ops[pos_j], sub_ops, mat_tol)
            if j_prod < 0 or (
                perms is not None
                and not np.array_equal(perms[g_i][perms[g_j]], perms[kept[j_prod]])
            ):
                bad.update((g_i, g_j))
                break
    return bad


def _filter_closed_subgroup(
    ops: np.ndarray,
    candidate_indices: list[int],
    perms: np.ndarray | None = None,
    *,
    mat_tol: float = 1e-4,
) -> list[int]:
    """Return the largest subset of ``candidate_indices`` closed under composition & inverses."""
    id_idx = _find_identity_index(ops)
    kept = sorted(set(candidate_indices) | {id_idx})
    while len(kept) > 1:
        bad = _find_unclosed_ops(kept, ops, perms, mat_tol)
        bad.discard(id_idx)
        if not bad:
            return kept
        kept = sorted(set(kept) - bad)
    return [id_idx]


def _compute_orbits(perms: np.ndarray, n_items: int) -> tuple[tuple[int, ...], ...]:
    """Partition ``0..n_items-1`` into sorted orbits under ``perms`` ``(n_ops, n_items)``."""
    visited = [False] * n_items
    orbits: list[tuple[int, ...]] = []
    for i in range(n_items):
        if visited[i]:
            continue
        orb = tuple(sorted({int(p) for p in perms[:, i]}))
        for j in orb:
            visited[j] = True
        orbits.append(orb)
    return tuple(orbits)


def _compute_pair_orbits(
    basin_perms: np.ndarray, nb: int
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Partition unordered basin pairs ``(a, b)`` (``a <= b``) into symmetry orbits."""
    visited: set[tuple[int, int]] = set()
    orbits: list[tuple[tuple[int, int], ...]] = []
    n_ops = int(basin_perms.shape[0])
    for a in range(nb):
        for b in range(a, nb):
            if (a, b) in visited:
                continue
            orb_set = {
                (min(ga, gb), max(ga, gb))
                for g in range(n_ops)
                for ga, gb in ((int(basin_perms[g, a]), int(basin_perms[g, b])),)
            }
            orb_sorted = tuple(sorted(orb_set))
            visited.update(orb_sorted)
            orbits.append(orb_sorted)
    return tuple(orbits)


def _match_point_permutation(
    coords: np.ndarray,
    mapped: np.ndarray,
    compat_mask: np.ndarray,
    tol: float,
) -> np.ndarray | None:
    """Match each ``mapped[i]`` uniquely to ``coords[j]`` within ``tol`` respecting compat_mask."""
    n = int(coords.shape[0])
    perm = np.full(n, -1, dtype=np.int32)
    used = np.zeros(n, dtype=bool)
    for i in range(n):
        cand = compat_mask[i] & (~used)
        if not np.any(cand):
            return None
        dists = np.where(cand, np.linalg.norm(coords - mapped[i], axis=1), np.inf)
        j = int(np.argmin(dists))
        if float(dists[j]) > tol:
            return None
        perm[i] = j
        used[j] = True
    return perm


@dataclass(frozen=True)
class SymmetryInfo:
    """Molecular point-group symmetry metadata produced by ``libmolsymm``."""

    point_group: str
    active_subgroup: str
    electronic_point_group: str | None
    order: int
    symmetry_number: int
    is_infinite: bool
    subgroups: tuple[str, ...]
    irrep_names: tuple[str, ...]
    origin_bohr: np.ndarray
    orientation: np.ndarray
    operations_bohr: np.ndarray
    atom_permutations: np.ndarray
    atom_orbits: tuple[tuple[int, ...], ...]
    atom_representatives: tuple[int, ...]
    molsymm_analysis: Any
    bbox_center_bohr: np.ndarray | None = None

    @property
    def n_ops(self) -> int:
        return int(self.operations_bohr.shape[0])

    def apply_operation(self, op_index: int, pts_bohr: np.ndarray) -> np.ndarray:
        """Apply input-frame symmetry operation ``op_index`` to ``(n, 3)`` or ``(3,)`` coords."""
        pts = np.asarray(pts_bohr, dtype=np.float64)
        rot = self.operations_bohr[int(op_index)]
        if pts.ndim == 1:
            return self.origin_bohr + rot @ (pts - self.origin_bohr)
        return (pts - self.origin_bohr[None, :]) @ rot.T + self.origin_bohr[None, :]

    def summary(self) -> str:
        el = f", electronic={self.electronic_point_group}" if self.electronic_point_group else ""
        return (
            f"Point group: {self.point_group} (active={self.active_subgroup}{el}, "
            f"order={self.order}, sigma={self.symmetry_number}, "
            f"n_ops={self.n_ops}, atom_orbits={len(self.atom_orbits)})"
        )


@dataclass(frozen=True)
class BasinSymmetry:
    """Verified point-group symmetry action on a real-space partition's basins and atoms."""

    symmetry: SymmetryInfo
    basin_ids: np.ndarray
    basin_labels: tuple[str, ...]
    operations_bohr: np.ndarray
    basin_permutations: np.ndarray
    atom_permutations: np.ndarray
    basin_orbits: tuple[tuple[int, ...], ...]
    basin_representatives: tuple[int, ...]
    pair_orbits: tuple[tuple[tuple[int, int], ...], ...]
    verified_electronic: bool
    max_density_asymmetry: float
    partition_kind: str = "qtaim"

    @property
    def n_ops(self) -> int:
        return int(self.operations_bohr.shape[0])

    @property
    def n_orbits(self) -> int:
        return len(self.basin_orbits)

    @property
    def speedup_factor(self) -> float:
        return float(self.basin_ids.size) / float(max(1, len(self.basin_representatives)))

    def orbit_labels(self) -> list[list[str]]:
        return [[self.basin_labels[i] for i in orb] for orb in self.basin_orbits]


def _extract_system(system_or_wf: Any) -> System:
    if hasattr(system_or_wf, "system") and hasattr(system_or_wf, "basis"):
        return system_or_wf.system
    return system_or_wf


def _select_active_subgroup(
    analysis: Any, subgroups: tuple[str, ...], *, is_infinite: bool, subgroup: str | None
) -> str:
    if subgroup is not None:
        analysis.select_subgroup(subgroup)
    elif is_infinite:
        selected = next((s for s in _FINITE_SUBGROUP_PREFERENCE if s in subgroups), "C1")
        if selected in subgroups:
            analysis.select_subgroup(selected)
    return str(analysis.point_group)


def analyze_symmetry(
    system_or_wf: Any,
    *,
    tol_bohr: float = 2e-3,
    subgroup: str | None = None,
) -> SymmetryInfo:
    """Detect molecular point-group symmetry via ``libmolsymm`` (coordinates converted to Å)."""
    system = _extract_system(system_or_wf)
    if tol_bohr <= 0.0:
        raise ValueError(f"tol_bohr must be positive, got {tol_bohr}")

    z_arr = np.asarray(system.atomic_numbers, dtype=np.int32)
    q_arr = np.asarray(system.nuclear_charges, dtype=np.float64)
    coords_bohr = np.asarray(system.coords_bohr, dtype=np.float64)

    analysis = molsymm.analyze(
        z_arr.tolist(), coords_bohr * BOHR_TO_ANGSTROM, primary=float(tol_bohr) * BOHR_TO_ANGSTROM
    )
    detected_pg = str(analysis.point_group)
    detected_order = int(analysis.order)
    subgroups = tuple(str(s) for s in analysis.subgroups)
    is_infinite = detected_order == 0
    active_sg = _select_active_subgroup(
        analysis, subgroups, is_infinite=is_infinite, subgroup=subgroup
    )

    frame_bohr = np.asarray(analysis.frame_xyz, dtype=np.float64) * ANGSTROM_TO_BOHR
    orientation, origin_bohr = _recover_frame(coords_bohr, frame_bohr)
    raw_ops = [np.asarray(m, dtype=np.float64) for m in analysis.operations] or [np.eye(3)]
    ops_in = np.ascontiguousarray(
        np.stack([orientation.T @ m @ orientation for m in raw_ops], axis=0), dtype=np.float64
    )

    natom = int(coords_bohr.shape[0])
    atom_compat = (z_arr[:, None] == z_arr[None, :]) & (
        np.abs(q_arr[:, None] - q_arr[None, :]) <= _CHARGE_EQ_TOL
    )
    match_tol = max(5.0 * float(tol_bohr), _MIN_ATOM_MATCH_TOL)

    valid_idx: list[int] = []
    all_perms = np.zeros((ops_in.shape[0], natom), dtype=np.int32)
    for g in range(ops_in.shape[0]):
        mapped = (coords_bohr - origin_bohr) @ ops_in[g].T + origin_bohr
        perm = _match_point_permutation(coords_bohr, mapped, atom_compat, match_tol)
        if perm is not None:
            all_perms[g] = perm
            valid_idx.append(g)

    closed = _filter_closed_subgroup(ops_in, valid_idx, perms=all_perms)
    atom_perms = np.ascontiguousarray(all_perms[closed], dtype=np.int32)
    atom_orbits = _compute_orbits(atom_perms, natom)
    bbox_center = (
        np.ascontiguousarray(
            0.5 * (np.min(coords_bohr, axis=0) + np.max(coords_bohr, axis=0)), dtype=np.float64
        )
        if natom > 0
        else np.zeros(3, dtype=np.float64)
    )
    return SymmetryInfo(
        point_group=detected_pg,
        active_subgroup=active_sg,
        electronic_point_group=None,
        order=detected_order,
        symmetry_number=int(analysis.symmetry_number),
        is_infinite=is_infinite,
        subgroups=subgroups,
        irrep_names=tuple(str(x) for x in analysis.irrep_names),
        origin_bohr=origin_bohr,
        orientation=orientation,
        operations_bohr=np.ascontiguousarray(ops_in[closed], dtype=np.float64),
        atom_permutations=atom_perms,
        atom_orbits=atom_orbits,
        atom_representatives=tuple(orb[0] for orb in atom_orbits),
        molsymm_analysis=analysis,
        bbox_center_bohr=bbox_center,
    )


def symmetrize_geometry(
    system_or_wf: Any,
    *,
    point_group: str | None = None,
    tol_bohr: float = 2e-3,
) -> tuple[float, np.ndarray]:
    """Project molecular coordinates onto a point group via ``libmolsymm`` (bohr in/out)."""
    if tol_bohr <= 0.0:
        raise ValueError(f"tol_bohr must be positive, got {tol_bohr}")
    system = _extract_system(system_or_wf)
    z_list = np.asarray(system.atomic_numbers, dtype=np.int32).tolist()
    coords_ang = np.asarray(system.coords_bohr, dtype=np.float64) * BOHR_TO_ANGSTROM
    tol_ang = float(tol_bohr) * BOHR_TO_ANGSTROM

    if point_group is not None:
        out = molsymm.symmetrize(z_list, coords_ang, point_group, primary=tol_ang)
        rms_ang, xyz_ang = float(out.rmsd), np.asarray(out.positions, dtype=np.float64)
    else:
        analysis = molsymm.analyze(z_list, coords_ang, primary=tol_ang)
        rms_ang, xyz_ang = analysis.symmetrize()
    return (
        float(rms_ang) * ANGSTROM_TO_BOHR,
        np.asarray(xyz_ang, dtype=np.float64) * ANGSTROM_TO_BOHR,
    )


def continuous_symmetry_measure(
    system_or_wf: Any,
    point_group: str,
    *,
    mass_weighted: bool = False,
    n_orientations: int = 64,
) -> dict[str, Any]:
    """Compute Continuous Symmetry Measure S(G) in [0, 100] via ``libmolsymm`` (>=3.3)."""
    csm_fn = getattr(molsymm, "csm", None)
    if csm_fn is None:
        raise NotImplementedError(
            "continuous_symmetry_measure requires libmolsymm>=3.3.0 "
            f"(installed: {getattr(molsymm, '__version__', 'unknown')})"
        )
    system = _extract_system(system_or_wf)
    res = csm_fn(
        np.asarray(system.atomic_numbers, dtype=np.int32).tolist(),
        np.asarray(system.coords_bohr, dtype=np.float64) * BOHR_TO_ANGSTROM,
        point_group,
        mass_weighted=bool(mass_weighted),
        n_orientations=int(n_orientations),
    )
    return {
        "point_group": str(res.point_group),
        "value": float(res.value),
        "rmsd_bohr": float(res.rmsd) * ANGSTROM_TO_BOHR,
        "positions_bohr": np.asarray(res.positions, dtype=np.float64) * ANGSTROM_TO_BOHR,
        "orientation": np.asarray(res.orientation, dtype=np.float64),
    }


def _build_probe_points(system: System, sym: SymmetryInfo, max_probes: int = 24) -> np.ndarray:
    coords = np.asarray(system.coords_bohr, dtype=np.float64)
    pts = [coords[rep] + off for rep in sym.atom_representatives for off in _PROBE_OFFSETS_BOHR][
        :max_probes
    ]
    if not pts:
        pts = [sym.origin_bohr + _PROBE_OFFSETS_BOHR[0]]
    return np.ascontiguousarray(np.vstack(pts), dtype=np.float64)


def _eval_rdm2_xc_probe(
    ao_vals: np.ndarray,
    mo_core: np.ndarray | None,
    mo_act: np.ndarray,
    d1_act: np.ndarray | None,
    d2_chem: np.ndarray,
) -> np.ndarray:
    phi_act = ao_vals @ mo_act
    rdm = np.einsum("ip,iq,jr,js,pqrs->ij", phi_act, phi_act, phi_act, phi_act, d2_chem)
    if mo_core is not None:
        phi_core = ao_vals @ mo_core
        d_core = phi_core @ phi_core.T
        rdm = rdm - 2.0 * (d_core * d_core)
        if d1_act is not None:
            d_act = phi_act @ d1_act @ phi_act.T
            rdm = rdm - 2.0 * (d_core * d_act)
    return rdm


def _prepare_rdm2_probe(
    bas: GaussianBasis,
    probes: np.ndarray,
    dm1_mo: np.ndarray | None,
    dm2_mo: np.ndarray | None,
    n_core: int,
    rdm_ordering: str,
    mo_coeff_alpha: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, float] | None:
    if dm2_mo is None or mo_coeff_alpha is None:
        return None
    n_act = int(dm2_mo.shape[0])
    mo_core = np.asarray(mo_coeff_alpha[:, :n_core], dtype=np.float64) if n_core > 0 else None
    mo_act = np.asarray(mo_coeff_alpha[:, n_core : n_core + n_act], dtype=np.float64)
    d1 = np.asarray(dm1_mo, dtype=np.float64) if dm1_mo is not None else None
    d2 = np.asarray(dm2_mo, dtype=np.float64)
    d2_chem = np.transpose(d2, (0, 2, 1, 3)) if rdm_ordering.strip().lower() == "physicist" else d2
    if d1 is not None:
        d2_chem = d2_chem - np.einsum("pq,rs->pqrs", d1, d1)
    ao0 = bas.eval_ao(probes[: min(_MAX_RDM_PROBES, probes.shape[0])])["val"]
    ref = _eval_rdm2_xc_probe(ao0, mo_core, mo_act, d1, d2_chem)
    return mo_core, mo_act, d1, d2_chem, ref, max(1.0, float(np.max(np.abs(ref))))


def verify_electronic_symmetry(
    wf_or_system: Any,
    basis: GaussianBasis | None = None,
    state: ElectronicState | None = None,
    *,
    sym: SymmetryInfo | None = None,
    tol_bohr: float = 2e-3,
    tol_density: float = 1e-5,
    field: str = "aim",
    dm1_mo: np.ndarray | None = None,
    dm2_mo: np.ndarray | None = None,
    n_core: int = 0,
    rdm_ordering: str = "chemist",
    mo_coeff_alpha: np.ndarray | None = None,
) -> tuple[SymmetryInfo, np.ndarray, float]:
    """Filter nuclear symmetry operations to the subgroup preserving electronic fields & 2-RDM."""
    system, bas, st = _unpack_wf_or_sbs(wf_or_system, basis, state)
    base_sym = analyze_symmetry(system, tol_bohr=tol_bohr) if sym is None else sym
    n_ops = base_sym.n_ops
    if n_ops <= 1:
        return (
            replace(base_sym, electronic_point_group=base_sym.active_subgroup),
            np.array([0], dtype=np.int32),
            0.0,
        )

    mo_c = mo_coeff_alpha
    if mo_c is None:
        mo_c = getattr(st, "mo_coeff_alpha", None)
    if mo_c is None and hasattr(wf_or_system, "_data"):
        mo_c = wf_or_system._data.get("electronic", {}).get("mo_coeff_alpha")

    asym = np.zeros(n_ops, dtype=np.float64)
    if dm2_mo is not None and mo_c is None:
        # Cannot verify 2-RDM symmetry without MO coefficients; downgrade safely to C1
        closed = [_find_identity_index(base_sym.operations_bohr)]
    else:
        probes = _build_probe_points(system, base_sym)
        n_probe = int(probes.shape[0])
        check_elf = field.strip().lower() not in ("aim", "qtaim", "rho")
        all_pts = np.vstack([base_sym.apply_operation(g, probes) for g in range(n_ops)])
        ref_f = st.eval_fields(bas, probes, tau=check_elf, elf=check_elf)
        trn_f = st.eval_fields(bas, all_pts, tau=check_elf, elf=check_elf)

        scales = {
            "rho_alpha": max(1.0, float(np.max(np.abs(ref_f["rho_alpha"])))),
            "rho_beta": max(1.0, float(np.max(np.abs(ref_f["rho_beta"])))),
        }
        if check_elf and "tau" in ref_f:
            scales["tau"] = max(1.0, float(np.max(np.abs(ref_f["tau"]))))
            scales["elf"] = 1.0

        rdm_probe = _prepare_rdm2_probe(bas, probes, dm1_mo, dm2_mo, n_core, rdm_ordering, mo_c)
        kept: list[int] = []
        for g in range(n_ops):
            sl = slice(g * n_probe, (g + 1) * n_probe)
            err_g = max(
                float(np.max(np.abs(trn_f[k][sl] - ref_f[k]))) / sc for k, sc in scales.items()
            )
            if err_g <= tol_density and rdm_probe is not None:
                mo_core, mo_act, d1_act, d2_chem, rdm_ref, rdm_scale = rdm_probe
                n_rp = min(_MAX_RDM_PROBES, n_probe)
                ao_g = bas.eval_ao(all_pts[g * n_probe : g * n_probe + n_rp])["val"]
                rdm_g = _eval_rdm2_xc_probe(ao_g, mo_core, mo_act, d1_act, d2_chem)
                err_g = max(err_g, float(np.max(np.abs(rdm_g - rdm_ref))) / rdm_scale)
            asym[g] = err_g
            if err_g <= tol_density:
                kept.append(g)

        closed = _filter_closed_subgroup(
            base_sym.operations_bohr, kept, perms=base_sym.atom_permutations
        )
    keep_arr = np.asarray(closed, dtype=np.int32)
    atom_perms = np.ascontiguousarray(base_sym.atom_permutations[keep_arr], dtype=np.int32)
    atom_orbits = _compute_orbits(atom_perms, int(atom_perms.shape[1]))
    el_pg = (
        base_sym.active_subgroup
        if len(closed) == n_ops
        else ("C1" if len(closed) == 1 else f"subgroup({len(closed)})")
    )
    el_sym = replace(
        base_sym,
        active_subgroup=el_pg,
        electronic_point_group=el_pg,
        order=base_sym.order if len(closed) == n_ops else len(closed),
        is_infinite=base_sym.is_infinite and len(closed) == n_ops,
        operations_bohr=np.ascontiguousarray(base_sym.operations_bohr[keep_arr], dtype=np.float64),
        atom_permutations=atom_perms,
        atom_orbits=atom_orbits,
        atom_representatives=tuple(orb[0] for orb in atom_orbits),
    )
    return el_sym, keep_arr, float(np.max(asym[keep_arr])) if keep_arr.size else 0.0


def _classifier_agrees(
    partition: Partition,
    el_sym: SymmetryInfo,
    g: int,
    probes: np.ndarray,
    ref_slots: np.ndarray,
    id_to_slot: dict[int, int],
    perm: np.ndarray,
) -> bool:
    if not np.any(ref_slots >= 0):
        return True
    cls_t = partition.classify(el_sym.apply_operation(g, probes))
    t_ok = np.asarray(cls_t["statuses"], dtype=np.int32) == CLASS_OK
    t_bids = np.asarray(cls_t["basin_ids"], dtype=np.int64)
    for ip, s0 in enumerate(ref_slots):
        if s0 >= 0 and bool(t_ok[ip]):
            s1 = id_to_slot.get(int(t_bids[ip]), -1)
            if s1 >= 0 and s1 != int(perm[int(s0)]):
                return False
    return True


def analyze_basin_symmetry(
    wf_or_system: Any,
    partition: Partition,
    basis: GaussianBasis | None = None,
    state: ElectronicState | None = None,
    *,
    sym: SymmetryInfo | None = None,
    basin_ids: np.ndarray | None = None,
    tol_bohr: float = 2e-3,
    tol_density: float = 1e-5,
    tol_basin_bohr: float = 0.20,
    verify_electronic: bool = True,
    dm1_mo: np.ndarray | None = None,
    dm2_mo: np.ndarray | None = None,
    n_core: int = 0,
    rdm_ordering: str = "chemist",
    mo_coeff_alpha: np.ndarray | None = None,
) -> BasinSymmetry | None:
    """Determine verified symmetry permutations and orbits of a partition's basins."""
    system, bas, st = _unpack_wf_or_sbs(wf_or_system, basis, state)
    attr = partition.attractors()
    attr_ids = np.asarray(attr["basin_ids"], dtype=np.int64)
    if attr_ids.size == 0:
        return None

    if basin_ids is not None:
        id_map = {int(b): i for i, b in enumerate(attr_ids)}
        if not all(int(b) in id_map for b in basin_ids):
            return None
        order_idx = np.array([id_map[int(b)] for b in basin_ids], dtype=np.int64)
    else:
        order_idx = np.argsort(attr_ids)

    b_ids = attr_ids[order_idx].copy()
    b_coords = np.asarray(attr["coords"], dtype=np.float64)[order_idx]
    b_vals = np.asarray(attr["values"], dtype=np.float64)[order_idx]
    nb = int(b_ids.size)
    labels = tuple(partition.basin_labels(system, b_ids))

    if verify_electronic:
        el_sym, _, max_asym = verify_electronic_symmetry(
            system,
            bas,
            st,
            sym=sym,
            tol_bohr=tol_bohr,
            tol_density=tol_density,
            field=partition.kind,
            dm1_mo=dm1_mo,
            dm2_mo=dm2_mo,
            n_core=n_core,
            rdm_ordering=rdm_ordering,
            mo_coeff_alpha=mo_coeff_alpha,
        )
    else:
        el_sym = analyze_symmetry(system, tol_bohr=tol_bohr) if sym is None else sym
        max_asym = 0.0

    id_to_slot = {int(b): i for i, b in enumerate(b_ids)}
    probes = _build_probe_points(system, el_sym, max_probes=12)
    cls_ref = partition.classify(probes)
    ref_slots = np.array(
        [
            id_to_slot.get(int(b), -1) if int(ok) == CLASS_OK else -1
            for b, ok in zip(cls_ref["basin_ids"], cls_ref["statuses"], strict=True)
        ],
        dtype=np.int32,
    )

    val_tol = np.maximum(_BASIN_VAL_REL_TOL, _BASIN_VAL_REL_TOL * np.abs(b_vals))
    basin_compat = np.abs(b_vals[:, None] - b_vals[None, :]) <= val_tol[:, None]

    valid_ops: list[int] = []
    all_bperms = np.zeros((el_sym.n_ops, nb), dtype=np.int32)
    for g in range(el_sym.n_ops):
        perm = _match_point_permutation(
            b_coords, el_sym.apply_operation(g, b_coords), basin_compat, tol_basin_bohr
        )
        if perm is not None and _classifier_agrees(
            partition, el_sym, g, probes, ref_slots, id_to_slot, perm
        ):
            all_bperms[g] = perm
            valid_ops.append(g)

    closed = _filter_closed_subgroup(el_sym.operations_bohr, valid_ops, perms=all_bperms)
    keep_arr = np.asarray(closed, dtype=np.int32)
    b_perms = np.ascontiguousarray(all_bperms[keep_arr], dtype=np.int32)
    orbits = _compute_orbits(b_perms, nb)
    return BasinSymmetry(
        symmetry=el_sym,
        basin_ids=b_ids,
        basin_labels=labels,
        operations_bohr=np.ascontiguousarray(el_sym.operations_bohr[keep_arr], dtype=np.float64),
        basin_permutations=b_perms,
        atom_permutations=np.ascontiguousarray(el_sym.atom_permutations[keep_arr], dtype=np.int32),
        basin_orbits=orbits,
        basin_representatives=tuple(orb[0] for orb in orbits),
        pair_orbits=_compute_pair_orbits(b_perms, nb),
        verified_electronic=bool(verify_electronic),
        max_density_asymmetry=max_asym,
        partition_kind=partition.kind,
    )


def resolve_basin_symmetry(
    system: System,
    partition: Partition,
    basis: GaussianBasis,
    state: ElectronicState,
    *,
    use_symmetry: bool = True,
    symmetry: BasinSymmetry | None = None,
    tol_bohr: float = 2e-3,
    tol_density: float = 1e-5,
    dm1_mo: np.ndarray | None = None,
    dm2_mo: np.ndarray | None = None,
    n_core: int = 0,
    rdm_ordering: str = "chemist",
    mo_coeff_alpha: np.ndarray | None = None,
) -> BasinSymmetry | None:
    """Resolve active ``BasinSymmetry`` from explicit override or auto-analysis."""
    if symmetry is not None:
        return symmetry
    if not use_symmetry:
        return None
    return analyze_basin_symmetry(
        system,
        partition,
        basis,
        state,
        tol_bohr=tol_bohr,
        tol_density=tol_density,
        dm1_mo=dm1_mo,
        dm2_mo=dm2_mo,
        n_core=n_core,
        rdm_ordering=rdm_ordering,
        mo_coeff_alpha=mo_coeff_alpha,
    )


def symmetry_metadata(
    basin_sym: BasinSymmetry | None,
    n_basins: int,
    *,
    activated: bool | None = None,
    posthoc: bool = False,
) -> dict[str, Any]:
    """Return canonical ``symmetry_*`` metadata entries for result containers."""
    used = (
        bool(activated)
        if activated is not None
        else bool(basin_sym is not None and basin_sym.n_ops > 1 and basin_sym.n_orbits < n_basins)
    )
    meta: dict[str, Any] = {"symmetry_used": used}
    if posthoc:
        meta["symmetrized_posthoc"] = True
    if basin_sym is not None:
        meta.update(
            {
                "symmetry_point_group": basin_sym.symmetry.point_group,
                "symmetry_active_subgroup": basin_sym.symmetry.active_subgroup,
                "symmetry_n_ops": basin_sym.n_ops,
                "symmetry_n_orbits": basin_sym.n_orbits,
                "symmetry_speedup_factor": basin_sym.speedup_factor,
            }
        )
    return meta


def _group_perm_for_op(raw_perm: np.ndarray, raw_to_grp: np.ndarray, ng: int) -> np.ndarray | None:
    gperm = np.full(ng, -1, dtype=np.int32)
    for raw_s, src_g in enumerate(raw_to_grp):
        dst_g = int(raw_to_grp[int(raw_perm[raw_s])])
        if gperm[int(src_g)] == -1:
            gperm[int(src_g)] = dst_g
        elif gperm[int(src_g)] != dst_g:
            return None
    return gperm if (np.all(gperm >= 0) and np.unique(gperm).size == ng) else None


def adapt_basin_symmetry_for_groups(
    basin_sym: BasinSymmetry, basin_groups: BasinGroups
) -> BasinSymmetry | None:
    """Project a raw ``BasinSymmetry`` onto user-defined ``BasinGroups`` if preserved."""
    raw_id_to_slot = {int(b): i for i, b in enumerate(basin_sym.basin_ids)}
    ng = int(basin_groups.n_groups)
    raw_to_grp = np.full(int(basin_sym.basin_ids.size), -1, dtype=np.int32)
    for rid, g1 in zip(basin_groups.raw_basin_ids, basin_groups.raw_to_group, strict=True):
        slot = raw_id_to_slot.get(int(rid), -1)
        if slot < 0:
            return None
        raw_to_grp[slot] = int(g1) - 1
    if np.any(raw_to_grp < 0):
        return None

    valid_ops: list[int] = []
    grp_perms = np.zeros((basin_sym.n_ops, ng), dtype=np.int32)
    for g in range(basin_sym.n_ops):
        gperm = _group_perm_for_op(basin_sym.basin_permutations[g], raw_to_grp, ng)
        if gperm is not None:
            grp_perms[g] = gperm
            valid_ops.append(g)

    closed = _filter_closed_subgroup(basin_sym.operations_bohr, valid_ops, perms=grp_perms)
    if len(closed) <= 1:
        return None
    keep_arr = np.asarray(closed, dtype=np.int32)
    b_perms = np.ascontiguousarray(grp_perms[keep_arr], dtype=np.int32)
    orbits = _compute_orbits(b_perms, ng)
    if len(orbits) >= ng:
        return None

    return replace(
        basin_sym,
        basin_ids=np.arange(1, ng + 1, dtype=np.int64),
        basin_labels=tuple(basin_groups.labels),
        operations_bohr=np.ascontiguousarray(basin_sym.operations_bohr[keep_arr], dtype=np.float64),
        basin_permutations=b_perms,
        atom_permutations=np.ascontiguousarray(
            basin_sym.atom_permutations[keep_arr], dtype=np.int32
        ),
        basin_orbits=orbits,
        basin_representatives=tuple(orb[0] for orb in orbits),
        pair_orbits=_compute_pair_orbits(b_perms, ng),
    )


def _is_axis_flip_matrix(rot: np.ndarray, tol: float = 1e-4) -> bool:
    """Return True iff orthogonal ``rot`` (3x3) is a diagonal flip ``diag(+-1,+-1,+-1)``."""
    diag_abs = np.abs(np.diag(rot))
    off_diag = np.abs(rot - np.diag(np.diag(rot)))
    return bool(np.all(diag_abs >= 1.0 - tol) and float(np.max(off_diag)) <= tol)


def octree_compatible_basin_symmetry(
    basin_sym: BasinSymmetry | None,
    *,
    mat_tol: float = 1e-4,
    center_tol: float = 1e-3,
) -> BasinSymmetry | None:
    """Return the largest closed subgroup of ``basin_sym`` preserving octree cells cleanly.

    Non-cubic rotations (e.g. 60/120 deg in D6h/C3v) map octree cells across cell boundaries, and
    axis-swap reflections (x <-> y, x <-> z, y <-> z) place O(rord^2) Gauss-Legendre nodes directly
    on diagonal zero-flux planes where tie-breaking bias amplifies across orbits. Restricting
    Fortran integration to axis-aligned diagonal flips diag(+-1,+-1,+-1) fixing the root box center
    (whose invariant planes x=0, y=0, z=0 are cell faces with zero interior quadrature nodes) and
    post-averaging over the full point group guarantees both conservation and exact symmetry.
    """
    if basin_sym is None or basin_sym.n_ops <= 1:
        return None
    # Non-QTAIM partitions (ELF, aim+elf) have off-axis separatrix curvature and degenerate
    # attractor manifolds where Fortran representative-skipping breaks exact electron conservation;
    # integrate all basins and apply conservation-preserving post-hoc orbit averaging instead.
    if basin_sym.partition_kind not in ("qtaim", "aim"):
        return None
    ops = basin_sym.operations_bohr
    c_box = basin_sym.symmetry.bbox_center_bohr
    origin = basin_sym.symmetry.origin_bohr
    cand: list[int] = []
    for g in range(basin_sym.n_ops):
        rot = ops[g]
        if not _is_axis_flip_matrix(rot, tol=mat_tol):
            continue
        if c_box is not None:
            mapped_c = origin + rot @ (c_box - origin)
            if float(np.linalg.norm(mapped_c - c_box)) > center_tol:
                continue
        cand.append(g)

    closed = _filter_closed_subgroup(ops, cand, perms=basin_sym.basin_permutations, mat_tol=mat_tol)
    if len(closed) == basin_sym.n_ops:
        return basin_sym
    if len(closed) <= 1:
        return None
    keep = np.asarray(closed, dtype=np.int32)
    b_perms = np.ascontiguousarray(basin_sym.basin_permutations[keep], dtype=np.int32)
    nb = int(basin_sym.basin_ids.size)
    orbits = _compute_orbits(b_perms, nb)
    if len(orbits) >= nb:
        return None
    return replace(
        basin_sym,
        operations_bohr=np.ascontiguousarray(ops[keep], dtype=np.float64),
        basin_permutations=b_perms,
        atom_permutations=np.ascontiguousarray(basin_sym.atom_permutations[keep], dtype=np.int32),
        basin_orbits=orbits,
        basin_representatives=tuple(orb[0] for orb in orbits),
        pair_orbits=_compute_pair_orbits(b_perms, nb),
    )


def needs_post_symmetrization(basin_sym: BasinSymmetry | None) -> bool:
    """Return True when ``basin_sym`` has non-octree operations requiring post-averaging."""
    if basin_sym is None or basin_sym.n_ops <= 1:
        return False
    if basin_sym.n_orbits >= int(basin_sym.basin_ids.size):
        return False
    grid_sym = octree_compatible_basin_symmetry(basin_sym)
    return grid_sym is None or grid_sym.n_ops < basin_sym.n_ops


@contextlib.contextmanager
def active_basin_symmetry(basin_sym: BasinSymmetry | None) -> Iterator[bool]:
    """Context manager activating the octree-safe subgroup of ``basin_sym`` in Fortran C ABI."""
    ffi, lib = get_ffi_and_lib()
    grid_sym = octree_compatible_basin_symmetry(basin_sym)
    activated = False
    if (
        grid_sym is not None
        and grid_sym.n_ops > 1
        and grid_sym.n_orbits < int(grid_sym.basin_ids.size)
    ):
        bids = np.ascontiguousarray(grid_sym.basin_ids, dtype=np.int64)
        bperm_1 = np.ascontiguousarray(grid_sym.basin_permutations + 1, dtype=np.int32)
        aperm_1 = np.ascontiguousarray(grid_sym.atom_permutations + 1, dtype=np.int32)
        rots = np.ascontiguousarray(grid_sym.operations_bohr, dtype=np.float64)
        orig = np.ascontiguousarray(grid_sym.symmetry.origin_bohr, dtype=np.float64)
        natom = int(aperm_1.shape[1])
        check_status(
            lib.librsbint_set_basin_symmetry(
                int(bids.size),
                natom,
                int(grid_sym.n_ops),
                ffi.from_buffer("const int64_t *", bids),
                ffi.from_buffer("const int32_t *", bperm_1),
                ffi.from_buffer("const int32_t *", aperm_1) if natom > 0 else ffi.NULL,
                ffi.from_buffer("const double *", rots),
                ffi.from_buffer("const double *", orig),
            )
        )
        activated = True
    try:
        yield activated
    finally:
        if activated:
            lib.librsbint_set_basin_symmetry(
                0, 0, 0, ffi.NULL, ffi.NULL, ffi.NULL, ffi.NULL, ffi.NULL
            )


def _align_ids_to_basin_sym(basin_ids: np.ndarray, basin_sym: BasinSymmetry) -> np.ndarray:
    res_map = {int(b): i for i, b in enumerate(basin_ids)}
    if int(basin_ids.size) != int(basin_sym.basin_ids.size):
        raise ValueError(
            f"Results has {basin_ids.size} basins, but BasinSymmetry has {basin_sym.basin_ids.size}"
        )
    idx = np.empty(basin_sym.basin_ids.size, dtype=np.int64)
    for i, b in enumerate(basin_sym.basin_ids):
        if int(b) not in res_map:
            raise ValueError(f"Basin ID {int(b)} from BasinSymmetry not found in Results")
        idx[i] = res_map[int(b)]
    return idx


def _align_basin_sym_slots(results: Results, basin_sym: BasinSymmetry) -> np.ndarray:
    return _align_ids_to_basin_sym(results.basin_ids, basin_sym)


def _basin_atom_orbits(basin_sym: BasinSymmetry, natom: int) -> list[set[tuple[int, int]]]:
    if natom <= 0 or natom != int(basin_sym.atom_permutations.shape[1]):
        return []
    visited: set[tuple[int, int]] = set()
    orbits: list[set[tuple[int, int]]] = []
    for b in range(int(basin_sym.basin_ids.size)):
        for k in range(natom):
            if (b, k) in visited:
                continue
            orb = {
                (int(basin_sym.basin_permutations[g, b]), int(basin_sym.atom_permutations[g, k]))
                for g in range(basin_sym.n_ops)
            }
            visited.update(orb)
            orbits.append(orb)
    return orbits


def _orbit_ptp_1d(
    arr: np.ndarray, orbits: tuple[tuple[int, ...], ...], slot_map: np.ndarray
) -> float:
    return max(
        (float(np.ptp(arr[slot_map[list(orb)]])) for orb in orbits if len(orb) > 1), default=0.0
    )


def _orbit_ptp_2d(
    mat: np.ndarray,
    pair_orbits: tuple[tuple[tuple[int, int], ...], ...],
    slot_map: np.ndarray,
) -> float:
    spread = 0.0
    for porb in pair_orbits:
        if len(porb) > 1:
            vals = [float(mat[slot_map[a], slot_map[b]]) for a, b in porb]
            spread = max(spread, max(vals) - min(vals))
    return spread


def audit_results_symmetry(results: Results, basin_sym: BasinSymmetry) -> dict[str, float]:
    """Compute exact orbit-spread symmetry diagnostics on ``Results`` using ``BasinSymmetry``."""
    slot_map = _align_basin_sym_slots(results, basin_sym)
    orbits, porbits = basin_sym.basin_orbits, basin_sym.pair_orbits
    ven_spread = 0.0
    for orb in _basin_atom_orbits(basin_sym, int(results.v_en.shape[1])):
        if len(orb) > 1:
            vals = [float(results.v_en[slot_map[bb], kk]) for bb, kk in orb]
            ven_spread = max(ven_spread, max(vals) - min(vals))

    return {
        "max_pop_orbit_spread": _orbit_ptp_1d(results.populations, orbits, slot_map),
        "max_kinetic_orbit_spread": _orbit_ptp_1d(results.kinetic_tau, orbits, slot_map),
        "max_e_self_orbit_spread": (
            _orbit_ptp_1d(results.e_self, orbits, slot_map) if results.all_nuclei_assigned else 0.0
        ),
        "max_e_inter_orbit_spread": (
            _orbit_ptp_2d(results.e_inter, porbits, slot_map)
            if results.all_nuclei_assigned
            else 0.0
        ),
        "max_deloc_orbit_spread": _orbit_ptp_2d(results.deloc_matrix, porbits, slot_map),
        "max_j_orbit_spread": _orbit_ptp_2d(results.j_matrix, porbits, slot_map),
        "max_x_orbit_spread": _orbit_ptp_2d(results.x_matrix, porbits, slot_map),
        "max_ven_orbit_spread": ven_spread,
    }


def _avg_1d(
    arr: np.ndarray, orbits: tuple[tuple[int, ...], ...], slot_map: np.ndarray
) -> np.ndarray:
    out = arr.copy()
    for orb in orbits:
        idx = slot_map[list(orb)]
        out[idx] = float(np.mean(arr[idx]))
    return out


def _avg_2d(
    mat: np.ndarray,
    pair_orbits: tuple[tuple[tuple[int, int], ...], ...],
    slot_map: np.ndarray,
) -> np.ndarray:
    sym_m = 0.5 * (mat + mat.T)
    out = sym_m.copy()
    for porb in pair_orbits:
        mean_val = float(np.mean([sym_m[slot_map[a], slot_map[b]] for a, b in porb]))
        for a, b in porb:
            ra, rb = int(slot_map[a]), int(slot_map[b])
            out[ra, rb] = out[rb, ra] = mean_val
    return out


def _reassemble_nuclear_iqa(
    kt: np.ndarray,
    j_mat: np.ndarray,
    x_mat: np.ndarray,
    v_xc: np.ndarray,
    ven: np.ndarray,
    v_nn: np.ndarray,
    nuc_map: np.ndarray,
    vxc_intra: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _nb, natom = ven.shape
    xc_diag = vxc_intra if vxc_intra is not None else 0.5 * np.diag(x_mat)
    e_self = kt + 0.5 * np.diag(j_mat) + xc_diag
    v_cl = j_mat.copy()
    np.fill_diagonal(v_cl, 0.0)
    for k in range(natom):
        ba = int(nuc_map[k]) - 1
        e_self[ba] += float(ven[ba, k])
        v_cl[:, ba] += ven[:, k]
        v_cl[ba, :] += ven[:, k]
        v_cl[ba, ba] = 0.0
        for l_idx in range(k + 1, natom):
            bb = int(nuc_map[l_idx]) - 1
            v_kl = float(v_nn[k, l_idx])
            if ba == bb:
                e_self[ba] += v_kl
            else:
                v_cl[ba, bb] += v_kl
                v_cl[bb, ba] += v_kl
    e_inter = v_cl + v_xc
    np.fill_diagonal(e_inter, 0.0)
    return e_self, v_cl, e_inter


def symmetrize_results(results: Results, basin_sym: BasinSymmetry) -> Results:
    """Return a new ``Results`` with all basin/pair observables averaged over symmetry orbits."""
    slot_map = _align_basin_sym_slots(results, basin_sym)
    orbits, porbits = basin_sym.basin_orbits, basin_sym.pair_orbits
    nb = int(results.basin_ids.size)

    pa = _avg_1d(results.pop_alpha, orbits, slot_map)
    pb = _avg_1d(results.pop_beta, orbits, slot_map)
    kt = _avg_1d(results.kinetic_tau, orbits, slot_map)
    kl = _avg_1d(results.kinetic_lap, orbits, slot_map)
    loc = _avg_1d(results.loc_idx, orbits, slot_map)
    j_mat = _avg_2d(results.j_matrix, porbits, slot_map)
    x_mat = _avg_2d(results.x_matrix, porbits, slot_map)
    deloc = _avg_2d(results.deloc_matrix, porbits, slot_map)
    w_mat = _avg_2d(results.w_matrix, porbits, slot_map) if results.w_matrix is not None else None

    ven = results.v_en.copy()
    for orb in _basin_atom_orbits(basin_sym, int(results.v_en.shape[1])):
        mean_v = float(np.mean([results.v_en[slot_map[bb], kk] for bb, kk in orb]))
        for bb, kk in orb:
            ven[slot_map[bb], kk] = mean_v

    exc_semi = (
        _avg_1d(results.exc_semi_basin, orbits, slot_map)
        if results.exc_semi_basin is not None
        else None
    )
    lam_scale = (
        _avg_1d(results.lambda_scale, orbits, slot_map)
        if results.lambda_scale is not None
        else None
    )
    vxc_intra = (
        _avg_1d(results.vxc_intra, orbits, slot_map) if results.vxc_intra is not None else None
    )

    is_dft = results.method == "dft_pendas2016" and exc_semi is not None and vxc_intra is not None
    v_xc = _avg_2d(results.v_xc, porbits, slot_map) if is_dft else x_mat.copy()
    np.fill_diagonal(v_xc, 0.0)

    new_totals = dict(results.totals)
    new_totals["kinetic_tau"] = float(np.sum(kt))
    new_totals["v_en"] = float(np.sum(ven))
    new_totals["e_hartree"] = float(0.5 * np.sum(j_mat))
    new_totals["v_nn"] = float(0.5 * np.sum(results.v_nn))
    if is_dft:
        assert exc_semi is not None and vxc_intra is not None
        e_xc_term = float(np.sum(vxc_intra) + 0.5 * np.sum(v_xc))
        new_totals["e_exchange_ks"] = float(0.5 * np.sum(x_mat))
        new_totals["e_xc_semi"] = float(np.sum(exc_semi))
        new_totals["e_xc_dft"] = e_xc_term
    else:
        e_xc_term = float(0.5 * np.sum(x_mat))
        if results.method == "rdm":
            new_totals["e_xc_pair"] = e_xc_term
            if w_mat is not None:
                new_totals["e_ee"] = float(0.5 * np.sum(w_mat))
        else:
            new_totals["e_exchange"] = e_xc_term
    e_comp = (
        new_totals["kinetic_tau"]
        + new_totals["v_en"]
        + new_totals["e_hartree"]
        + e_xc_term
        + new_totals["v_nn"]
    )
    new_totals["e_total_components"] = e_comp

    new_diag = dict(results.diagnostics)
    if is_dft and "hyb_exx_frac" in results.metadata:
        hyb = float(results.metadata["hyb_exx_frac"])
        new_diag["dft_additivity_residual"] = abs(
            e_xc_term - (new_totals["e_xc_semi"] + hyb * new_totals["e_exchange_ks"])
        )
    if results.all_nuclei_assigned:
        e_self, v_cl, _ = _reassemble_nuclear_iqa(
            kt,
            j_mat,
            x_mat,
            v_xc,
            ven,
            results.v_nn,
            results.nucleus_to_basin,
            vxc_intra if is_dft else None,
        )
        e_self = _avg_1d(e_self, orbits, slot_map)
        v_cl = _avg_2d(v_cl, porbits, slot_map)
        np.fill_diagonal(v_cl, 0.0)
        e_inter = v_cl + v_xc
        np.fill_diagonal(e_inter, 0.0)
        e_asm = float(np.sum(e_self) + 0.5 * np.sum(e_inter))
        new_totals["e_total_assembled"] = e_asm
        new_diag["assembly_residual"] = abs(e_asm - e_comp)
    else:
        e_self = np.zeros(nb, dtype=np.float64)
        v_cl = np.zeros((nb, nb), dtype=np.float64)
        e_inter = np.zeros((nb, nb), dtype=np.float64)
        new_totals["e_total_assembled"] = 0.0
        new_diag["assembly_residual"] = 0.0

    new_meta = {**results.metadata, **symmetry_metadata(basin_sym, nb, posthoc=True)}
    return replace(
        results,
        pop_alpha=pa,
        pop_beta=pb,
        kinetic_tau=kt,
        kinetic_lap=kl,
        v_en=ven,
        j_matrix=j_mat,
        x_matrix=x_mat,
        loc_idx=loc,
        deloc_matrix=deloc,
        e_self=e_self,
        v_cl=v_cl,
        v_xc=v_xc,
        e_inter=e_inter,
        totals=new_totals,
        diagnostics=new_diag,
        metadata=new_meta,
        exc_semi_basin=exc_semi,
        lambda_scale=lam_scale,
        vxc_intra=vxc_intra,
        w_matrix=w_mat,
    )


def _avg_dipoles(
    dipoles: np.ndarray, pops: np.ndarray, basin_sym: BasinSymmetry, slot_map: np.ndarray
) -> np.ndarray:
    orig = basin_sym.symmetry.origin_bohr
    out = np.zeros_like(dipoles)
    n_ops = basin_sym.n_ops
    for g in range(n_ops):
        rot = basin_sym.operations_bohr[g]
        perm = basin_sym.basin_permutations[g]
        for src in range(int(basin_sym.basin_ids.size)):
            dst = int(perm[src])
            s_idx = int(slot_map[src])
            d_idx = int(slot_map[dst])
            p_src = float(pops[s_idx])
            out[d_idx] += p_src * orig + rot @ (dipoles[s_idx] - p_src * orig)
    out /= float(n_ops)
    return out


def symmetrize_1e_dict(res: dict[str, Any], basin_sym: BasinSymmetry) -> dict[str, Any]:
    """Conservation-preserving orbit-average of an ``integrate_1e`` result dictionary."""
    bids = np.asarray(res["basin_ids"], dtype=np.int64)
    if int(bids.size) != int(basin_sym.basin_ids.size):
        return res
    slot_map = _align_ids_to_basin_sym(bids, basin_sym)
    orbits = basin_sym.basin_orbits
    pa = _avg_1d(np.asarray(res["pop_alpha"], dtype=np.float64), orbits, slot_map)
    pb = _avg_1d(np.asarray(res["pop_beta"], dtype=np.float64), orbits, slot_map)
    pops = pa + pb
    ven_in = np.asarray(res["v_en"], dtype=np.float64)
    ven = ven_in.copy()
    for orb in _basin_atom_orbits(basin_sym, int(ven_in.shape[1])):
        mean_v = float(np.mean([ven_in[slot_map[bb], kk] for bb, kk in orb]))
        for bb, kk in orb:
            ven[slot_map[bb], kk] = mean_v
    return {
        **res,
        "pop_alpha": pa,
        "pop_beta": pb,
        "populations": pops,
        "kinetic_tau": _avg_1d(np.asarray(res["kinetic_tau"], dtype=np.float64), orbits, slot_map),
        "kinetic_lap": _avg_1d(np.asarray(res["kinetic_lap"], dtype=np.float64), orbits, slot_map),
        "v_en": ven,
        "dipoles": _avg_dipoles(
            np.asarray(res["dipoles"], dtype=np.float64),
            np.asarray(res["populations"], dtype=np.float64),
            basin_sym,
            slot_map,
        ),
    }


def symmetrize_basin_dict(
    res: dict[str, Any],
    basin_sym: BasinSymmetry,
    *,
    vec_keys: tuple[str, ...] = (),
    mat_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Conservation-preserving orbit-average of basin vectors and pair matrices in a dict."""
    bids = np.asarray(res["basin_ids"], dtype=np.int64)
    if int(bids.size) != int(basin_sym.basin_ids.size):
        return res
    slot_map = _align_ids_to_basin_sym(bids, basin_sym)
    out = dict(res)
    for k in vec_keys:
        out[k] = _avg_1d(np.asarray(res[k], dtype=np.float64), basin_sym.basin_orbits, slot_map)
    for k in mat_keys:
        out[k] = _avg_2d(np.asarray(res[k], dtype=np.float64), basin_sym.pair_orbits, slot_map)
    if "j_matrix" in mat_keys:
        jm = np.asarray(out["j_matrix"], dtype=np.float64)
        out["e_hartree"] = float(0.5 * np.sum(jm))
        out["e_hartree_intra"] = 0.5 * np.diag(jm)
    if "x_matrix" in mat_keys:
        xm = np.asarray(out["x_matrix"], dtype=np.float64)
        out["e_exchange"] = float(0.5 * np.sum(xm))
        out["e_exchange_intra"] = 0.5 * np.diag(xm)
    return out
