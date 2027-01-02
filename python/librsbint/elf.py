"""ELF basin integration, synaptic classification, and optional QTAIM ∩ ELF polarity analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._common import (
    align_basin_overlaps,
    atomic_hdf5_write,
    decode_refinement_ids,
    element_symbol,
    write_hdf5_provenance,
    write_hdf5_strings,
)
from .basins import Partition, _unpack_wf_or_sbs
from .integrate import Grid, basin_overlaps, integrate_1e
from .iqa import run_iqa
from .model import ElectronicState, GaussianBasis, System
from .results import Results, _FluctuationMixin, format_delocalization_table

if TYPE_CHECKING:
    from .symmetry import BasinSymmetry


def classify_elf_basins(
    system: System,
    attractors: dict[str, np.ndarray],
    *,
    core_radius_bohr: float = 0.35,
    proton_radius_bohr: float = 0.85,
    bond_angle_cos_max: float = -0.02,
    bond_max_dist_bohr: float = 3.2,
) -> tuple[list[str], list[str]]:
    """Assign chemical ELF synaptic labels (C(X), V(X,H), V(X,Y), V(X)) to ELF attractors."""
    coords = np.asarray(system.coords_bohr, dtype=np.float64)
    z_arr = np.asarray(system.atomic_numbers, dtype=np.int32)
    natom = coords.shape[0]
    a_coords = np.asarray(attractors["coords"], dtype=np.float64)
    nb = a_coords.shape[0]

    raw_labels: list[str] = []
    syn_types: list[str] = []

    for i in range(nb):
        pos = a_coords[i]
        dists = np.linalg.norm(coords - pos[None, :], axis=1)
        order = np.argsort(dists)
        k0 = int(order[0])
        z0 = int(z_arr[k0])
        d0 = float(dists[k0])

        # 1. Heavy-atom core basin C(X)
        if z0 > 2 and d0 <= core_radius_bohr:
            raw_labels.append(f"C({element_symbol(z0)}{k0 + 1})")
            syn_types.append("core")
            continue

        # 2. Protonated valence basin V(X,H) (attractor near H nucleus)
        if z0 == 1 and d0 <= proton_radius_bohr:
            if natom > 1 and float(dists[int(order[1])]) <= bond_max_dist_bohr:
                k1 = int(order[1])
                z1 = int(z_arr[k1])
                if z1 == 1:
                    ia, ib = (k0, k1) if k0 < k1 else (k1, k0)
                    raw_labels.append(f"V(H{ia + 1},H{ib + 1})")
                else:
                    raw_labels.append(f"V({element_symbol(z1)}{k1 + 1},H{k0 + 1})")
            else:
                raw_labels.append(f"V(H{k0 + 1})")
            syn_types.append("protonated")
            continue

        # 3. Disynaptic heavy-atom bond V(X,Y): attractor between two atoms with obtuse angle
        if natom >= 2:
            k1 = int(order[1])
            d1 = float(dists[k1])
            v0 = coords[k0] - pos
            v1 = coords[k1] - pos
            cos_ang = float(np.dot(v0, v1) / max(d0 * d1, 1e-15))
            r_pair = float(np.linalg.norm(coords[k0] - coords[k1]))
            if (
                max(d0, d1) <= bond_max_dist_bohr
                and r_pair <= 1.25 * bond_max_dist_bohr
                and cos_ang <= bond_angle_cos_max
            ):
                ia, ib = (k0, k1) if k0 < k1 else (k1, k0)
                raw_labels.append(
                    f"V({element_symbol(int(z_arr[ia]))}{ia + 1},"
                    f"{element_symbol(int(z_arr[ib]))}{ib + 1})"
                )
                syn_types.append("disynaptic")
                continue

        # 4. Monosynaptic valence / lone-pair basin V(X)
        if d0 <= bond_max_dist_bohr:
            raw_labels.append(f"V({element_symbol(z0)}{k0 + 1})")
            syn_types.append("monosynaptic")
        else:
            raw_labels.append("NNA")
            syn_types.append("nna")

    counts: dict[str, int] = {}
    for lbl in raw_labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    seen: dict[str, int] = {}
    labels: list[str] = []
    for lbl in raw_labels:
        if counts[lbl] > 1:
            seen[lbl] = seen.get(lbl, 0) + 1
            labels.append(f"{lbl}_{seen[lbl]}")
        else:
            labels.append(lbl)

    return labels, syn_types


@dataclass
class ELFResults(_FluctuationMixin):
    """Structured ELF basin integration results (synaptic labels, 1e, delocalization/covariance)."""

    basin_ids: np.ndarray
    labels: list[str]
    synaptic_types: list[str]
    attractor_coords: np.ndarray
    attractor_values: np.ndarray
    pop_alpha: np.ndarray
    pop_beta: np.ndarray
    volumes: np.ndarray
    kinetic_tau: np.ndarray
    kinetic_lap: np.ndarray
    v_en: np.ndarray
    dipoles: np.ndarray
    loc_idx: np.ndarray
    deloc_matrix: np.ndarray
    diagnostics: dict[str, float]
    iqa: Results | None = None
    qtaim_elf_populations: dict[str, dict[int, float]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def delocalization_table(self, *, min_deloc: float = 0.0, show_covariance: bool = True) -> str:
        """Format per-basin localization/fluctuation and pairwise delocalization/covariance."""
        return format_delocalization_table(
            self.labels,
            self.populations,
            self.loc_idx,
            self.deloc_matrix,
            title="Delocalization & Covariance (elf)",
            min_deloc=min_deloc,
            show_covariance=show_covariance,
        )

    def summary_table(self) -> str:
        """Format a TopMod/Critic2-style ELF basin population & fluctuation table."""
        pops = self.populations
        var = self.variance
        lam_f = self.relative_fluctuation
        lines = [
            f"{'ID':>3} {'Basin':<14} {'Type':<12} {'ELF':>6} {'N(e)':>8} "
            f"{'sigma^2':>8} {'lam_F':>7} {'Vol(a0^3)':>10} {'T_tau(Eh)':>10}",
            "-" * 86,
        ]
        for i in range(self.basin_ids.size):
            lines.append(
                f"{int(self.basin_ids[i]):>3d} {self.labels[i]:<14} {self.synaptic_types[i]:<12} "
                f"{self.attractor_values[i]:>6.3f} {pops[i]:>8.4f} {var[i]:>8.4f} "
                f"{lam_f[i]:>7.4f} {self.volumes[i]:>10.3f} {self.kinetic_tau[i]:>10.4f}"
            )
        lines.append("-" * 86)
        lines.append(
            f"Total N = {float(np.sum(pops)):.5f} e | Unassigned = "
            f"{self.diagnostics['unassigned_electrons']:.2e} e | "
            f"Tail = {self.diagnostics['tail_electrons']:.2e} e | "
            f"nq = {int(self.diagnostics['nq'])}"
        )
        return "\n".join(lines)

    def to_hdf5(self, path: str | Path) -> Path:
        """Atomically write ELF basin properties and covariance matrices to HDF5."""
        dest = Path(path)
        with atomic_hdf5_write(dest) as f:
            g = f.create_group("elf_results")
            g.create_dataset("basin_ids", data=np.ascontiguousarray(self.basin_ids))
            write_hdf5_strings(g, "labels", self.labels)
            write_hdf5_strings(g, "synaptic_types", self.synaptic_types)
            for name, arr in [
                ("attractor_coords", self.attractor_coords),
                ("attractor_values", self.attractor_values),
                ("populations", self.populations),
                ("pop_alpha", self.pop_alpha),
                ("pop_beta", self.pop_beta),
                ("volumes", self.volumes),
                ("kinetic_tau", self.kinetic_tau),
                ("kinetic_lap", self.kinetic_lap),
                ("v_en", self.v_en),
                ("dipoles", self.dipoles),
                ("loc_idx", self.loc_idx),
                ("deloc_matrix", self.deloc_matrix),
                ("variance", self.variance),
                ("relative_fluctuation", self.relative_fluctuation),
                ("covariance_matrix", self.covariance_matrix),
            ]:
                g.create_dataset(name, data=np.ascontiguousarray(arr))
            for k, v in self.diagnostics.items():
                g.attrs[k] = float(v)
            write_hdf5_provenance(f, extra=self.metadata)
        return dest


def integrate_elf(
    wf_or_system: Any,
    basis: GaussianBasis | None = None,
    state: ElectronicState | None = None,
    *,
    partition: Partition | None = None,
    grid: Grid | None = None,
    ngrid_axis: int = 13,
    quality: str | None = None,
    atol: float | None = None,
    rtol: float | None = None,
    init_level: int = 2,
    max_depth: int | None = None,
    max_points: int | None = None,
    rule_order: int | None = None,
    duffy_order: int = 6,
    rho_vol_cut: float = 1e-3,
    include_iqa: bool = False,
    iqa_method: str = "hf",
    iqa_backend: str = "auto",
    eps_fmm: float = 5e-6,
    allow_experimental_dft: bool = False,
    functional: str | None = None,
    include_qtaim_intersection: bool = False,
    qtaim_ngrid_axis: int = 9,
    use_symmetry: bool = True,
    symmetry: BasinSymmetry | None = None,
    symmetry_tol: float = 2e-3,
    symmetry_density_tol: float = 1e-5,
    max_basins: int = 256,
) -> ELFResults:
    """Integrate 1e properties, delocalization/covariance, and synaptic labels on ELF basins."""
    from .symmetry import resolve_basin_symmetry, symmetry_metadata

    system, bas, st = _unpack_wf_or_sbs(wf_or_system, basis, state)
    owns_part = partition is None
    elf_part = Partition.elf(system, bas, st, ngrid_axis=ngrid_axis) if owns_part else partition
    assert elf_part is not None

    owns_grid = grid is None
    active_grid: Grid | None = None
    try:
        active_bsym = resolve_basin_symmetry(
            system,
            elf_part,
            bas,
            st,
            use_symmetry=use_symmetry,
            symmetry=symmetry,
            tol_bohr=symmetry_tol,
            tol_density=symmetry_density_tol,
        )
        active_grid = (
            Grid.build(
                system,
                bas,
                st,
                elf_part,
                quality=quality,
                atol=2e-3 if (quality is None and atol is None) else atol,
                rtol=1e-4 if (quality is None and rtol is None) else rtol,
                init_level=init_level,
                max_depth=6 if (quality is None and max_depth is None) else max_depth,
                max_points=30000 if (quality is None and max_points is None) else max_points,
                rule_order=4 if (quality is None and rule_order is None) else rule_order,
            )
            if owns_grid
            else grid
        )
        assert active_grid is not None

        attr = elf_part.attractors()
        all_labels, all_syn = classify_elf_basins(system, attr)
        attr_by_id = {
            int(attr["basin_ids"][i]): (
                all_labels[i],
                all_syn[i],
                attr["coords"][i].copy(),
                float(attr["values"][i]),
            )
            for i in range(attr["basin_ids"].size)
        }

        res1e = integrate_1e(
            active_grid,
            elf_part,
            system,
            bas,
            st,
            duffy_order=duffy_order,
            use_symmetry=active_bsym is not None,
            symmetry=active_bsym,
            max_basins=max_basins,
        )
        ovlp = basin_overlaps(
            active_grid,
            bas,
            st,
            rho_vol_cut=rho_vol_cut,
            symmetry=active_bsym,
            max_basins=max_basins,
        )

        bids = np.asarray(res1e["basin_ids"], dtype=np.int64)
        nb = bids.size
        loc_aligned, deloc_aligned, vol_aligned = align_basin_overlaps(bids, ovlp)

        labels: list[str] = []
        syn_types: list[str] = []
        a_coords = np.zeros((nb, 3), dtype=np.float64)
        a_vals = np.zeros(nb, dtype=np.float64)
        for i in range(nb):
            bid = int(bids[i])
            if bid in attr_by_id:
                lbl, syn, c, v = attr_by_id[bid]
                labels.append(lbl)
                syn_types.append(syn)
                a_coords[i] = c
                a_vals[i] = v
            else:
                labels.append(f"Basin_{bid}")
                syn_types.append("unknown")

        iqa_res: Results | None = None
        if include_iqa:
            iqa_res = run_iqa(
                system,
                bas,
                st,
                elf_part,
                grid=active_grid,
                method=iqa_method,
                functional=functional,
                allow_experimental_non_atomic=allow_experimental_dft,
                backend=iqa_backend,
                eps_fmm=eps_fmm,
                duffy_order=duffy_order,
                nuclear_policy="separate",
                use_symmetry=active_bsym is not None,
                symmetry=active_bsym,
                max_basins=max_basins,
            )

        qtaim_elf: dict[str, dict[int, float]] | None = None
        if include_qtaim_intersection:
            qtaim_elf = {}
            with (
                Partition.qtaim(system, bas, st, ngrid_axis=qtaim_ngrid_axis) as qpart,
                Partition.intersection(qpart, elf_part, common_refinement=True) as inter_part,
                Grid.build(
                    system,
                    bas,
                    st,
                    inter_part,
                    quality=quality,
                    atol=2e-3 if (quality is None and atol is None) else atol,
                    rtol=1e-4 if (quality is None and rtol is None) else rtol,
                    init_level=init_level,
                    max_depth=(
                        max(4, max_depth - 1)
                        if max_depth is not None
                        else (5 if quality is None else None)
                    ),
                    max_points=30000 if (quality is None and max_points is None) else max_points,
                    rule_order=4 if (quality is None and rule_order is None) else rule_order,
                ) as igrid,
            ):
                ires = integrate_1e(
                    igrid,
                    inter_part,
                    system,
                    bas,
                    st,
                    duffy_order=duffy_order,
                    max_basins=max_basins * 4,
                )
                q_ids, e_ids = decode_refinement_ids(np.asarray(ires["basin_ids"], dtype=np.int64))
                ipops = np.asarray(ires["populations"], dtype=np.float64)
                for q_id, e_id, pop in zip(q_ids, e_ids, ipops, strict=True):
                    ei = int(e_id)
                    lbl = attr_by_id[ei][0] if ei in attr_by_id else f"Basin_{ei}"
                    qtaim_elf.setdefault(lbl, {})[int(q_id)] = float(pop)

        ginfo = active_grid.info()
        elf_meta: dict[str, Any] = {
            "rho_vol_cut": float(rho_vol_cut),
            "ngrid_axis": int(ngrid_axis),
            **symmetry_metadata(active_bsym, int(bids.size)),
        }
        return ELFResults(
            basin_ids=bids.copy(),
            labels=labels,
            synaptic_types=syn_types,
            attractor_coords=a_coords,
            attractor_values=a_vals,
            pop_alpha=np.asarray(res1e["pop_alpha"], dtype=np.float64).copy(),
            pop_beta=np.asarray(res1e["pop_beta"], dtype=np.float64).copy(),
            volumes=vol_aligned,
            kinetic_tau=np.asarray(res1e["kinetic_tau"], dtype=np.float64).copy(),
            kinetic_lap=np.asarray(res1e["kinetic_lap"], dtype=np.float64).copy(),
            v_en=np.asarray(res1e["v_en"], dtype=np.float64).copy(),
            dipoles=np.asarray(res1e["dipoles"], dtype=np.float64).copy(),
            loc_idx=loc_aligned,
            deloc_matrix=deloc_aligned,
            diagnostics={
                "unassigned_electrons": float(res1e["unassigned_electrons"]),
                "tail_electrons": float(res1e["tail_electrons"]),
                "nq": float(ginfo["nq"]),
                "ncells": float(ginfo["ncells"]),
                "max_level": float(ginfo["max_level"]),
                "est_err_smooth": float(ginfo["est_err_smooth"]),
                "est_err_geometry": float(ginfo["est_err_geometry"]),
            },
            iqa=iqa_res,
            qtaim_elf_populations=qtaim_elf,
            metadata=elf_meta,
        )
    finally:
        if owns_grid and active_grid is not None:
            active_grid.close()
        if owns_part:
            elf_part.close()
