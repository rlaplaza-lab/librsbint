"""ELF basin integration, synaptic classification, and optional QTAIM ∩ ELF polarity analysis."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from ._ffi import build_summary, version
from .basins import Partition, _unpack_wf_or_sbs
from .integrate import Grid, basin_overlaps, integrate_1e
from .io import SCHEMA_NAME, SCHEMA_VERSION
from .iqa import run_iqa
from .model import ElectronicState, GaussianBasis, System
from .results import Results, format_delocalization_table

_ELEMENT_SYMBOLS = [
    "X",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
]


def _symbol(z: int) -> str:
    if 0 < z < len(_ELEMENT_SYMBOLS):
        return _ELEMENT_SYMBOLS[z]
    return f"Z{z}"


def classify_elf_basins(
    system: System,
    attractors: dict[str, np.ndarray],
    *,
    core_radius_bohr: float = 0.35,
    proton_radius_bohr: float = 0.85,
    bond_angle_cos_max: float = -0.02,
    bond_max_dist_bohr: float = 3.2,
) -> tuple[list[str], list[str]]:
    """Assign chemical ELF synaptic labels (C(X), V(X,H), V(X,Y), V(X)) to ELF attractors.

    Returns ``(labels, synaptic_types)`` aligned with ``attractors["basin_ids"]``.
    """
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
            raw_labels.append(f"C({_symbol(z0)}{k0 + 1})")
            syn_types.append("core")
            continue

        # 2. Protonated valence basin V(X,H) (attractor near H nucleus)
        if z0 == 1 and d0 <= proton_radius_bohr:
            if natom > 1:
                k1 = int(order[1])
                z1 = int(z_arr[k1])
                raw_labels.append(f"V({_symbol(z1)}{k1 + 1},H{k0 + 1})")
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
                    f"V({_symbol(int(z_arr[ia]))}{ia + 1},{_symbol(int(z_arr[ib]))}{ib + 1})"
                )
                syn_types.append("disynaptic")
                continue

        # 4. Monosynaptic valence / lone-pair basin V(X)
        if d0 <= bond_max_dist_bohr:
            raw_labels.append(f"V({_symbol(z0)}{k0 + 1})")
            syn_types.append("monosynaptic")
        else:
            raw_labels.append("NNA")
            syn_types.append("nna")

    # Disambiguate duplicate labels (e.g., two lone pairs V(O1)_1, V(O1)_2 or banana V(C1,C2)_1, _2)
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
class ELFResults:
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

    @property
    def populations(self) -> np.ndarray:
        return self.pop_alpha + self.pop_beta

    @property
    def variance(self) -> np.ndarray:
        """Basin electron-population variance ``sigma^2(Omega_A) = N_A - lambda(A)``."""
        return self.populations - self.loc_idx

    @property
    def relative_fluctuation(self) -> np.ndarray:
        """Relative population fluctuation ``lambda_F(Omega_A) = sigma^2(Omega_A) / N_A``."""
        pops = self.populations
        return np.where(pops > 1e-12, self.variance / np.maximum(pops, 1e-12), 0.0)

    @property
    def covariance_matrix(self) -> np.ndarray:
        """Inter-basin covariance matrix: cov(A,A)=sigma^2(A), cov(A,B)=-0.5*delta(A,B) (A!=B)."""
        cov = -0.5 * self.deloc_matrix.copy()
        np.fill_diagonal(cov, self.variance)
        return cov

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
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        with h5py.File(tmp, "w") as f:
            f.attrs["schema_name"] = SCHEMA_NAME
            f.attrs["schema_version"] = SCHEMA_VERSION
            f.attrs["units_length"] = "bohr"
            f.attrs["units_energy"] = "hartree"
            f.attrs["units_charge"] = "e"

            g = f.create_group("elf_results")
            g.create_dataset("basin_ids", data=np.ascontiguousarray(self.basin_ids))
            g.create_dataset("labels", data=np.asarray(self.labels, dtype="S32"))
            g.create_dataset("synaptic_types", data=np.asarray(self.synaptic_types, dtype="S32"))
            g.create_dataset("attractor_coords", data=np.ascontiguousarray(self.attractor_coords))
            g.create_dataset("attractor_values", data=np.ascontiguousarray(self.attractor_values))
            g.create_dataset("populations", data=np.ascontiguousarray(self.populations))
            g.create_dataset("pop_alpha", data=np.ascontiguousarray(self.pop_alpha))
            g.create_dataset("pop_beta", data=np.ascontiguousarray(self.pop_beta))
            g.create_dataset("volumes", data=np.ascontiguousarray(self.volumes))
            g.create_dataset("kinetic_tau", data=np.ascontiguousarray(self.kinetic_tau))
            g.create_dataset("kinetic_lap", data=np.ascontiguousarray(self.kinetic_lap))
            g.create_dataset("v_en", data=np.ascontiguousarray(self.v_en))
            g.create_dataset("dipoles", data=np.ascontiguousarray(self.dipoles))
            g.create_dataset("loc_idx", data=np.ascontiguousarray(self.loc_idx))
            g.create_dataset("deloc_matrix", data=np.ascontiguousarray(self.deloc_matrix))
            g.create_dataset("variance", data=np.ascontiguousarray(self.variance))
            g.create_dataset(
                "relative_fluctuation", data=np.ascontiguousarray(self.relative_fluctuation)
            )
            g.create_dataset("covariance_matrix", data=np.ascontiguousarray(self.covariance_matrix))
            for k, v in self.diagnostics.items():
                g.attrs[k] = float(v)

            gp = f.create_group("provenance")
            gp.attrs["library_version"] = ".".join(str(x) for x in version())
            gp.attrs["build_summary"] = build_summary()
            gp.attrs["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
            for k, v in self.metadata.items():
                gp.attrs[str(k)] = v

        tmp.replace(dest)
        return dest


def integrate_elf(
    wf_or_system: Any,
    basis: GaussianBasis | None = None,
    state: ElectronicState | None = None,
    *,
    partition: Partition | None = None,
    grid: Grid | None = None,
    ngrid_axis: int = 13,
    atol: float = 2e-3,
    rtol: float = 1e-4,
    init_level: int = 2,
    max_depth: int = 6,
    max_points: int = 30000,
    rule_order: int = 4,
    duffy_order: int = 6,
    rho_vol_cut: float = 1e-3,
    include_iqa: bool = False,
    iqa_method: str = "hf",
    iqa_backend: str = "auto",
    eps_fmm: float = 1e-7,
    allow_experimental_dft: bool = False,
    functional: str | None = None,
    include_qtaim_intersection: bool = False,
    qtaim_ngrid_axis: int = 9,
    max_basins: int = 256,
) -> ELFResults:
    """Integrate 1e properties, delocalization/covariance, and synaptic labels on ELF basins."""
    system, bas, st = _unpack_wf_or_sbs(wf_or_system, basis, state)
    basis = bas
    state = st
    owns_part = partition is None
    elf_part = (
        Partition.elf(system, basis, state, ngrid_axis=ngrid_axis) if owns_part else partition
    )
    assert elf_part is not None

    owns_grid = grid is None
    active_grid = (
        Grid.build(
            system,
            basis,
            state,
            elf_part,
            atol=atol,
            rtol=rtol,
            init_level=init_level,
            max_depth=max_depth,
            max_points=max_points,
            rule_order=rule_order,
        )
        if owns_grid
        else grid
    )
    assert active_grid is not None

    try:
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
            basis,
            state,
            duffy_order=duffy_order,
            max_basins=max_basins,
        )
        ovlp = basin_overlaps(
            active_grid, basis, state, rho_vol_cut=rho_vol_cut, max_basins=max_basins
        )

        bids = np.asarray(res1e["basin_ids"], dtype=np.int64)
        pa_arr = np.asarray(res1e["pop_alpha"], dtype=np.float64)
        pb_arr = np.asarray(res1e["pop_beta"], dtype=np.float64)
        kt_arr = np.asarray(res1e["kinetic_tau"], dtype=np.float64)
        kl_arr = np.asarray(res1e["kinetic_lap"], dtype=np.float64)
        ven_arr = np.asarray(res1e["v_en"], dtype=np.float64)
        dip_arr = np.asarray(res1e["dipoles"], dtype=np.float64)
        nb = bids.size

        # Align overlap & volume arrays with res1e basin_ids (both sorted ascending)
        ovlp_idx = {int(ovlp["basin_ids"][i]): i for i in range(ovlp["basin_ids"].size)}
        loc_aligned = np.zeros(nb, dtype=np.float64)
        deloc_aligned = np.zeros((nb, nb), dtype=np.float64)
        vol_aligned = np.zeros(nb, dtype=np.float64)
        for i in range(nb):
            ii = ovlp_idx.get(int(bids[i]))
            if ii is not None:
                loc_aligned[i] = ovlp["loc_idx"][ii]
                vol_aligned[i] = ovlp["volumes"][ii]
                for j in range(nb):
                    jj = ovlp_idx.get(int(bids[j]))
                    if jj is not None:
                        deloc_aligned[i, j] = ovlp["deloc_matrix"][ii, jj]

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
                basis,
                state,
                elf_part,
                grid=active_grid,
                method=iqa_method,
                functional=functional,
                allow_experimental_non_atomic=allow_experimental_dft,
                backend=iqa_backend,
                eps_fmm=eps_fmm,
                duffy_order=duffy_order,
                nuclear_policy="separate",
                max_basins=max_basins,
            )

        qtaim_elf: dict[str, dict[int, float]] | None = None
        if include_qtaim_intersection:
            qtaim_elf = {}
            with (
                Partition.qtaim(system, basis, state, ngrid_axis=qtaim_ngrid_axis) as qpart,
                Partition.intersection(qpart, elf_part, common_refinement=True) as inter_part,
                Grid.build(
                    system,
                    basis,
                    state,
                    inter_part,
                    atol=atol,
                    rtol=rtol,
                    init_level=init_level,
                    max_depth=max(4, max_depth - 1),
                    max_points=max_points,
                    rule_order=rule_order,
                ) as igrid,
            ):
                ires = integrate_1e(
                    igrid,
                    inter_part,
                    system,
                    basis,
                    state,
                    duffy_order=duffy_order,
                    max_basins=max_basins * 4,
                )
                # Fortran combine_basin_ids(b1, b2) = (b1 << 31) | b2
                ibids = np.asarray(ires["basin_ids"], dtype=np.int64)
                ipops = np.asarray(ires["populations"], dtype=np.float64)
                for cid, pop in zip(ibids, ipops, strict=True):
                    q_id = int(int(cid) >> 31)
                    e_id = int(int(cid) & 0x7FFFFFFF)
                    lbl = attr_by_id[e_id][0] if e_id in attr_by_id else f"Basin_{e_id}"
                    qtaim_elf.setdefault(lbl, {})[q_id] = float(pop)

        ginfo = active_grid.info()
        return ELFResults(
            basin_ids=bids.copy(),
            labels=labels,
            synaptic_types=syn_types,
            attractor_coords=a_coords,
            attractor_values=a_vals,
            pop_alpha=pa_arr.copy(),
            pop_beta=pb_arr.copy(),
            volumes=vol_aligned,
            kinetic_tau=kt_arr.copy(),
            kinetic_lap=kl_arr.copy(),
            v_en=ven_arr.copy(),
            dipoles=dip_arr.copy(),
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
            metadata={"rho_vol_cut": float(rho_vol_cut), "ngrid_axis": int(ngrid_axis)},
        )
    finally:
        if owns_grid:
            active_grid.close()
        if owns_part:
            elf_part.close()
