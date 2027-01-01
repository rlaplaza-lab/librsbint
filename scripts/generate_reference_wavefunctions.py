#!/usr/bin/env python3
"""Generate canonical PySCF reference wavefunctions (HDF5 v0.1) and exact energy logs on HPC.

Designed to run on any HPC node with PySCF + NumPy + h5py (no compiled librsbint required unless
``--run-iqa`` is requested). Produces:
  - ``<out>/wavefunctions/<case_id>.h5``: canonical ``librsbint`` HDF5 v0.1 wavefunctions
  - ``<out>/manifest.json``: full IEEE-754 energy components, metadata, and optional IQA audits
  - ``<out>/summary.tsv``: human-readable tabular log of all completed cases

Examples
--------
  # Preview planned cases without running PySCF:
  python3 scripts/generate_reference_wavefunctions.py --tier fast --dry-run

  # Run curated fast reference set (12 molecules across C1..Oh):
  OMP_NUM_THREADS=8 python3 scripts/generate_reference_wavefunctions.py --tier fast -o ref_out

  # Run specific systems/methods/bases with Slurm sharding and resume:
  python3 scripts/generate_reference_wavefunctions.py \\
      --systems li2,nh3,pyridine,benzene --methods hf,pbe,pbe0,b3lyp,casscf \\
      --bases 6-31g,def2-svp --shard 1/4 --resume -o ref_out

  # Also run librsbint IQA (if compiled) and log golden basin energies:
  python3 scripts/generate_reference_wavefunctions.py \\
      --tier fast --run-iqa --grid-quality standard -o ref_out
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.append(str(REPO_ROOT / "python"))

ANG_TO_BOHR = 1.0 / 0.529177210903


@dataclass(frozen=True)
class MoleculeSpec:
    name: str
    point_group: str
    atom_bohr: str
    charge: int = 0
    spin: int = 0  # 2S (0=singlet, 1=doublet, 2=triplet)
    cas_space: tuple[int, int] | None = None  # (ncas, nelecas)
    size_class: str = "small"  # small, medium, large
    notes: str = ""


def _fmt_atoms(entries: list[tuple[str, float, float, float]]) -> str:
    return "; ".join(f"{el} {x:.12f} {y:.12f} {z:.12f}" for el, x, y, z in entries)


def _build_nh3_c3v() -> str:
    r_nh = 1.9130
    # H-N-H = 106.7 deg => polar angle alpha from C3 axis: cos(theta) = 1 - 1.5 * sin^2(alpha)
    sin_a = math.sqrt((1.0 - math.cos(math.radians(106.7))) / 1.5)
    cos_a = math.sqrt(1.0 - sin_a * sin_a)
    rho = r_nh * sin_a
    z_h = -r_nh * cos_a
    atoms = [("N", 0.0, 0.0, 0.0)]
    for k in range(3):
        phi = 2.0 * math.pi * k / 3.0
        atoms.append(("H", rho * math.cos(phi), rho * math.sin(phi), z_h))
    return _fmt_atoms(atoms)


def _build_ch4_td() -> str:
    a = 2.06 / math.sqrt(3.0)
    return _fmt_atoms(
        [
            ("C", 0.0, 0.0, 0.0),
            ("H", a, a, a),
            ("H", a, -a, -a),
            ("H", -a, a, -a),
            ("H", -a, -a, a),
        ]
    )


def _build_benzene_d6h() -> str:
    r_cc, r_ch = 2.6330, 2.0520
    atoms: list[tuple[str, float, float, float]] = []
    for k in range(6):
        th = k * math.pi / 3.0
        atoms.append(("C", r_cc * math.cos(th), r_cc * math.sin(th), 0.0))
        atoms.append(("H", (r_cc + r_ch) * math.cos(th), (r_cc + r_ch) * math.sin(th), 0.0))
    return _fmt_atoms(atoms)


def _build_pyridine_c2v() -> str:
    # Experimental C2v equilibrium geometry (Angstrom -> Bohr), C2 along z, molecular plane yz
    ang = [
        ("N", 0.0, 0.0, 1.3840),
        ("C", 0.0, 1.1426, 0.7204),
        ("C", 0.0, -1.1426, 0.7204),
        ("C", 0.0, 1.1965, -0.6728),
        ("C", 0.0, -1.1965, -0.6728),
        ("C", 0.0, 0.0, -1.3870),
        ("H", 0.0, 2.0604, 1.3046),
        ("H", 0.0, -2.0604, 1.3046),
        ("H", 0.0, 2.1566, -1.1820),
        ("H", 0.0, -2.1566, -1.1820),
        ("H", 0.0, 0.0, -2.4730),
    ]
    return _fmt_atoms(
        [(el, x * ANG_TO_BOHR, y * ANG_TO_BOHR, z * ANG_TO_BOHR) for el, x, y, z in ang]
    )


def _build_sf6_oh() -> str:
    r = 2.9560
    return _fmt_atoms(
        [
            ("S", 0.0, 0.0, 0.0),
            ("F", r, 0.0, 0.0),
            ("F", -r, 0.0, 0.0),
            ("F", 0.0, r, 0.0),
            ("F", 0.0, -r, 0.0),
            ("F", 0.0, 0.0, r),
            ("F", 0.0, 0.0, -r),
        ]
    )


MOLECULES: dict[str, MoleculeSpec] = {
    "li2": MoleculeSpec(
        "li2",
        "Dinfh",
        _fmt_atoms([("Li", 0.0, 0.0, -2.5256), ("Li", 0.0, 0.0, 2.5256)]),
        cas_space=(2, 2),
        size_class="small",
        notes="Homonuclear alkali dimer with QTAIM non-nuclear attractor (NNA)",
    ),
    "co": MoleculeSpec(
        "co",
        "Cinfv",
        _fmt_atoms([("C", 0.0, 0.0, -1.0660), ("O", 0.0, 0.0, 1.0660)]),
        cas_space=(6, 6),
        size_class="small",
        notes="Polar heteronuclear triple bond with axial lone pairs",
    ),
    "h2o": MoleculeSpec(
        "h2o",
        "C2v",
        _fmt_atoms([("O", 0.0, 0.0, 0.0), ("H", 0.0, 1.4300, 1.1100), ("H", 0.0, -1.4300, 1.1100)]),
        cas_space=(4, 4),
        size_class="small",
        notes="Bent polar molecule, 2 OH bonds + 2 ELF lone pairs",
    ),
    "nh3": MoleculeSpec(
        "nh3",
        "C3v",
        _build_nh3_c3v(),
        cas_space=(6, 6),
        size_class="small",
        notes="Trigonal pyramidal C3v, 3 equivalent H + apical lone pair",
    ),
    "ch4": MoleculeSpec(
        "ch4",
        "Td",
        _build_ch4_td(),
        size_class="small",
        notes="Tetrahedral Td covalent benchmark",
    ),
    "c2h4": MoleculeSpec(
        "c2h4",
        "D2h",
        _fmt_atoms(
            [
                ("C", 0.0, 0.0, -1.2600),
                ("C", 0.0, 0.0, 1.2600),
                ("H", 0.0, 1.7500, -2.3300),
                ("H", 0.0, -1.7500, -2.3300),
                ("H", 0.0, 1.7500, 2.3300),
                ("H", 0.0, -1.7500, 2.3300),
            ]
        ),
        cas_space=(2, 2),
        size_class="medium",
        notes="Planar D2h double bond with two banana pi ELF basins",
    ),
    "oh_radical": MoleculeSpec(
        "oh_radical",
        "Cinfv",
        _fmt_atoms([("O", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 1.8324)]),
        spin=1,
        size_class="small",
        notes="Open-shell doublet radical (UHF/UKS)",
    ),
    "o2_triplet": MoleculeSpec(
        "o2_triplet",
        "Dinfh",
        _fmt_atoms([("O", 0.0, 0.0, -1.1409), ("O", 0.0, 0.0, 1.1409)]),
        spin=2,
        size_class="small",
        notes="Open-shell ground-state triplet (UHF/UKS)",
    ),
    "chfclbr": MoleculeSpec(
        "chfclbr",
        "C1",
        _fmt_atoms(
            [
                ("C", 0.0, 0.0, 0.0),
                ("H", 1.18, 1.18, 1.18),
                ("F", 1.48, -1.48, -1.48),
                ("Cl", -1.92, 1.92, -1.92),
                ("Br", -2.10, -2.10, 2.10),
            ]
        ),
        size_class="medium",
        notes="Chiral C1 asymmetric control (heavy elements, no symmetry reduction)",
    ),
    "pyridine": MoleculeSpec(
        "pyridine",
        "C2v",
        _build_pyridine_c2v(),
        size_class="large",
        notes="Heteroaromatic C2v ring (N lone pair + 3 C orbits + 3 H orbits)",
    ),
    "benzene": MoleculeSpec(
        "benzene",
        "D6h",
        _build_benzene_d6h(),
        size_class="large",
        notes="Aromatic D6h ring (6x AIM / 8x ELF orbit reduction)",
    ),
    "sf6": MoleculeSpec(
        "sf6",
        "Oh",
        _build_sf6_oh(),
        size_class="large",
        notes="Hypervalent octahedral Oh (48 ops, 2 atom orbits)",
    ),
}

DFT_XC_MAP: dict[str, tuple[str, str]] = {
    "lda": ("1,7", "svwn"),
    "pbe": ("101,130", "pbe"),
    "pbe0": ("406", "pbe0"),
    "b3lyp": ("402", "b3lyp"),
}

TIER_PLANS: dict[str, dict[str, Any]] = {
    "fast": {
        "bases_by_size": {
            "small": ["sto-3g", "6-31g", "def2-svp"],
            "medium": ["sto-3g", "6-31g"],
            "large": ["sto-3g", "6-31g"],
        },
        "methods": ["hf", "pbe", "pbe0", "b3lyp", "casscf", "mp2"],
    },
    "standard": {
        "bases_by_size": {
            "small": ["6-31g", "def2-svp", "def2-tzvp"],
            "medium": ["6-31g", "def2-svp"],
            "large": ["6-31g", "def2-svp"],
        },
        "methods": ["hf", "lda", "pbe", "pbe0", "b3lyp", "casscf", "mp2"],
    },
    "full": {
        "bases_by_size": {
            "small": ["sto-3g", "6-31g", "def2-svp", "def2-tzvp"],
            "medium": ["sto-3g", "6-31g", "def2-svp", "def2-tzvp"],
            "large": ["sto-3g", "6-31g", "def2-svp"],
        },
        "methods": ["hf", "lda", "pbe", "pbe0", "b3lyp", "casscf", "mp2"],
    },
}


@dataclass(frozen=True)
class CaseSpec:
    molecule: MoleculeSpec
    method: str
    basis: str

    @property
    def case_id(self) -> str:
        b_clean = self.basis.lower().replace("-", "").replace("*", "p").replace("+", "d")
        return f"{self.molecule.name}__{self.method}__{b_clean}"


def _build_case_list(
    tier: str,
    systems_filter: list[str] | None,
    methods_filter: list[str] | None,
    bases_filter: list[str] | None,
) -> list[CaseSpec]:
    plan = TIER_PLANS[tier]
    mols = [MOLECULES[k] for k in (systems_filter or list(MOLECULES))]
    methods = methods_filter or list(plan["methods"])
    cases: list[CaseSpec] = []
    for mol in mols:
        bases = bases_filter or list(plan["bases_by_size"][mol.size_class])
        for basis in bases:
            for method in methods:
                if method == "casscf" and (mol.cas_space is None or mol.spin > 0):
                    continue
                if method == "mp2" and (mol.spin > 0 or mol.size_class == "large"):
                    continue
                if (
                    method in ("casscf", "mp2")
                    and basis == "def2-tzvp"
                    and mol.size_class != "small"
                ):
                    continue
                cases.append(CaseSpec(mol, method, basis))
    return cases


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_point_group_molsymm(mol: Any, fallback: str) -> str:
    try:
        import molsymm

        z_list = [int(mol.atom_charge(i)) for i in range(mol.natm)]
        coords_ang = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=np.float64)
        return str(molsymm.analyze(z_list, coords_ang, primary=1e-3).point_group)
    except Exception:
        return fallback


def _compute_mean_field_components(mol: Any, mf: Any) -> dict[str, float | None]:
    dm = mf.make_rdm1()
    if dm.ndim == 3:
        da, db = dm[0], dm[1]
        d_tot = da + db
        j_ao, k_ao = mf.get_jk(mol, (da, db))
        eh = float(0.5 * np.einsum("ij,ij->", d_tot, j_ao[0] + j_ao[1]))
        ex = float(-0.5 * (np.einsum("ij,ij->", da, k_ao[0]) + np.einsum("ij,ij->", db, k_ao[1])))
    else:
        d_tot = dm
        j_ao, k_ao = mf.get_jk(mol, dm)
        eh = float(0.5 * np.einsum("ij,ij->", dm, j_ao))
        ex = float(-0.25 * np.einsum("ij,ij->", dm, k_ao))

    t_val = float(np.einsum("ij,ij->", d_tot, mol.intor("int1e_kin")))
    ven_val = float(np.einsum("ij,ij->", d_tot, mol.intor("int1e_nuc")))
    vnn_val = float(mol.energy_nuc())
    exc_val = (
        float(mf.scf_summary["exc"])
        if hasattr(mf, "scf_summary") and "exc" in mf.scf_summary
        else None
    )
    e_tot = float(mf.e_tot)
    e_ee = eh + ex if exc_val is None else None
    s2 = float(mf.spin_square()[0]) if dm.ndim == 3 else 0.0
    return {
        "n_alpha": float(mol.nelec[0]),
        "n_beta": float(mol.nelec[1]),
        "n_elec": float(sum(mol.nelec)),
        "T": t_val,
        "V_en": ven_val,
        "E_H": eh,
        "E_x": ex,
        "E_xc": exc_val,
        "E_ee": e_ee,
        "V_nn": vnn_val,
        "E_tot": e_tot,
        "virial_ratio": -(e_tot - t_val) / t_val if abs(t_val) > 0 else float("nan"),
        "s_squared": s2,
    }


def _compute_rdm_components(
    mol: Any, data: dict[str, Any], e_tot: float
) -> dict[str, float | None]:
    c_mo = np.asarray(data["electronic"]["mo_coeff_alpha"], dtype=np.float64)
    dm1_mo = np.asarray(data["pairdensity"]["dm1_mo"], dtype=np.float64)
    dm2_mo = np.asarray(data["pairdensity"]["dm2_mo"], dtype=np.float64)
    dm1_ao = c_mo @ dm1_mo @ c_mo.T

    t_val = float(np.einsum("ij,ij->", dm1_ao, mol.intor("int1e_kin")))
    ven_val = float(np.einsum("ij,ij->", dm1_ao, mol.intor("int1e_nuc")))
    vnn_val = float(mol.energy_nuc())
    eri_ao = mol.intor("int2e")
    j_ao = np.einsum("pqrs,rs->pq", eri_ao, dm1_ao)
    eh = float(0.5 * np.einsum("pq,pq->", dm1_ao, j_ao))
    eri_mo = np.einsum("pqrs,pi,qj,rk,sl->ijkl", eri_ao, c_mo, c_mo, c_mo, c_mo, optimize=True)
    e_ee = float(0.5 * np.einsum("ijkl,ijkl->", dm2_mo, eri_mo))
    return {
        "n_alpha": float(mol.nelec[0]),
        "n_beta": float(mol.nelec[1]),
        "n_elec": float(sum(mol.nelec)),
        "T": t_val,
        "V_en": ven_val,
        "E_H": eh,
        "E_x": e_ee - eh,
        "E_xc": None,
        "E_ee": e_ee,
        "V_nn": vnn_val,
        "E_tot": float(e_tot),
        "virial_ratio": -(float(e_tot) - t_val) / t_val if abs(t_val) > 0 else float("nan"),
        "s_squared": 0.0,
    }


def _maybe_run_iqa(
    h5_path: Path,
    case: CaseSpec,
    components: dict[str, float | None],
    *,
    grid_quality: str,
    partition_kind: str,
    max_memory_mb: int = 4096,
) -> dict[str, Any]:
    import librsbint as lr

    t0 = time.perf_counter()
    ng_axis = 13 if partition_kind == "elf" else 11
    with lr.load(h5_path) as wf, wf.partition(partition_kind, ngrid_axis=ng_axis) as part:
        bsym = part.symmetry(wf)
        kwargs: dict[str, Any] = {
            "quality": grid_quality,
            "max_memory_mb": min(int(max_memory_mb), 32768),
        }
        if partition_kind == "elf":
            kwargs["nuclear_policy"] = "separate"
        if case.method in DFT_XC_MAP:
            kwargs.update({"method": "dft_pendas2016", "functional": DFT_XC_MAP[case.method][1]})
            if partition_kind == "elf":
                kwargs["allow_experimental_non_atomic"] = True
        elif case.method in ("casscf", "mp2"):
            kwargs.update(
                {
                    "method": "rdm",
                    "tol_invariant": 1e-8 if case.method == "casscf" else -1.0,
                }
            )
        else:
            kwargs["method"] = "hf"
        res = wf.run_iqa(part, **kwargs)
        aud = res.audit(
            expected_electrons=float(components["n_elec"] or 0.0),
            reference_e_total=float(components["E_tot"] or 0.0),
            symmetry=bsym,
        )
        syn_types: list[str] | None = None
        if partition_kind == "elf":
            attr = part.attractors()
            attr_ids = np.asarray(attr["basin_ids"], dtype=np.int64)
            _, all_syn = lr.classify_elf_basins(wf.system, attr)
            syn_map = {int(b): s for b, s in zip(attr_ids, all_syn, strict=True)}
            syn_types = [syn_map.get(int(b), "unknown") for b in res.basin_ids]

    nb = int(res.basin_ids.size)
    out: dict[str, Any] = {
        "partition": partition_kind,
        "grid_quality": grid_quality,
        "backend": str(res.backend),
        "wall_time_s": time.perf_counter() - t0,
        "nq": int(res.diagnostics.get("nq", 0)),
        "ncells": int(res.diagnostics.get("ncells", 0)),
        "nbasins": nb,
        "basin_labels": list(res.basin_labels),
        "populations": [float(x) for x in res.populations],
        "pop_alpha": [float(x) for x in res.pop_alpha],
        "pop_beta": [float(x) for x in res.pop_beta],
        "kinetic_tau": [float(x) for x in res.kinetic_tau],
        "loc_idx": [float(x) for x in res.loc_idx],
        "totals": {k: float(v) for k, v in res.totals.items()},
        "audit": {k: float(v) for k, v in aud.items()},
        "symmetry_used": bool(res.metadata.get("symmetry_used", False)),
        "symmetrized_posthoc": bool(res.metadata.get("symmetrized_posthoc", False)),
    }
    if partition_kind == "elf":
        var = res.populations - res.loc_idx
        lam_f = np.where(res.populations > 1e-12, var / np.maximum(res.populations, 1e-12), 0.0)
        out.update(
            {
                "synaptic_types": syn_types or [],
                "variance": [float(x) for x in var],
                "relative_fluctuation": [float(x) for x in lam_f],
                "j_diag": [float(x) for x in np.diag(res.j_matrix)],
                "x_diag": [float(x) for x in np.diag(res.x_matrix)],
                "deloc_upper": [
                    [int(i), int(j), float(res.deloc_matrix[i, j])]
                    for i in range(nb)
                    for j in range(i + 1, nb)
                ],
            }
        )
    else:
        out.update(
            {
                "e_self": [float(x) for x in res.e_self],
                "e_inter_upper": [
                    [
                        int(i),
                        int(j),
                        float(res.e_inter[i, j]),
                        float(res.v_cl[i, j]),
                        float(res.v_xc[i, j]),
                        float(res.deloc_matrix[i, j]),
                    ]
                    for i in range(nb)
                    for j in range(i + 1, nb)
                ],
            }
        )
    return out


def _write_canonical_hdf5_standalone(path: Path, data: dict[str, Any]) -> None:
    """Write canonical librsbint HDF5 v0.1 without requiring compiled librsbint/cffi."""
    import h5py

    s, b, e = data["system"], data["basis"], data["electronic"]
    pd = data.get("pairdensity")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with h5py.File(tmp, "w") as f:
        f.attrs["schema_name"] = "librsbint"
        f.attrs["schema_version"] = "0.1"
        gsys = f.create_group("system")
        gsys.create_dataset(
            "atomic_numbers", data=np.ascontiguousarray(s["atomic_numbers"], np.int32)
        )
        gsys.create_dataset(
            "nuclear_charges", data=np.ascontiguousarray(s["nuclear_charges"], np.float64)
        )
        gsys.create_dataset("coords", data=np.ascontiguousarray(s["coords_bohr"], np.float64))
        gsys.attrs["net_charge"] = float(s["net_charge"])
        gsys.attrs["spin_mult"] = int(s["spin_mult"])
        gsys.attrs["nuclear_repulsion"] = float(s["nuclear_repulsion"])
        gsys.attrs["method"] = str(s.get("method", "unknown"))
        gsys.attrs["reference_e_total"] = float(s.get("reference_e_total", float("nan")))
        gsys.attrs["reference_e_xc"] = float(s.get("reference_e_xc", float("nan")))

        gbas = f.create_group("basis")
        for key, dtype in (
            ("shell_centers", np.int32),
            ("shell_ang_mom", np.int32),
            ("shell_is_spherical", np.int8),
            ("shell_prim_offsets", np.int32),
            ("prim_exponents", np.float64),
            ("prim_coeffs", np.float64),
        ):
            gbas.create_dataset(key, data=np.ascontiguousarray(b[key], dtype=dtype))
        gbas.attrs["ao_ordering"] = str(b.get("ao_ordering", "pyscf_cart"))
        gbas.attrs["spherical_convention"] = str(b.get("spherical_convention", "pyscf_sph"))
        gbas.attrs["normalization_convention"] = str(
            b.get("normalization_convention", "pyscf_radial")
        )
        gbas.attrs["nao"] = int(b["nao"])

        gel = f.create_group("electronic")
        for key in (
            "overlap",
            "dm_alpha",
            "dm_beta",
            "mo_coeff_alpha",
            "mo_coeff_beta",
            "mo_occ_alpha",
            "mo_occ_beta",
        ):
            if key in e and e[key] is not None:
                gel.create_dataset(key, data=np.ascontiguousarray(e[key], dtype=np.float64))
        gel.attrs["is_complex"] = False
        gel.attrs["n_alpha"] = float(e["n_alpha"])
        gel.attrs["n_beta"] = float(e["n_beta"])
        gel.attrs["is_restricted"] = bool(e.get("is_restricted", False))
        gel.attrs["method"] = str(e.get("method", s.get("method", "unknown")))
        gel.attrs["functional_id"] = str(e.get("functional_id", ""))

        for grp in ("partition", "quadrature", "pairdensity", "results", "errors"):
            f.require_group(grp)
        if pd is not None:
            gpd = f["pairdensity"]
            for key in ("dm1_mo", "dm2_mo"):
                if key in pd and pd[key] is not None:
                    gpd.create_dataset(key, data=np.ascontiguousarray(pd[key], dtype=np.float64))
            gpd.attrs["tensor_ordering"] = "chemist"
            gpd.attrs["normalization"] = "N(N-1)"
            gpd.attrs["spin_convention"] = "spin_summed"
            gpd.attrs["method"] = str(pd.get("method", s.get("method", "unknown")))

        gprov = f.create_group("provenance")
        gprov.attrs["library_version"] = "0.1.0"
        gprov.attrs["build_summary"] = "pyscf-standalone"
        gprov.attrs["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    tmp.replace(path)


def _extract_pyscf_standalone(mol: Any, obj: Any, kind: str) -> dict[str, Any]:
    """Extract canonical librsbint wavefunction dicts directly from PySCF (no cffi required)."""
    try:
        from librsbint.io import (
            extract_pyscf_casscf_data,
            extract_pyscf_data,
            extract_pyscf_mp2_data,
        )

        if kind == "casscf":
            return extract_pyscf_casscf_data(mol, obj)
        if kind == "mp2":
            return extract_pyscf_mp2_data(mol, obj)
        return extract_pyscf_data(mol, obj)
    except ImportError:
        pass

    # Pure-PySCF fallback matching librsbint.io._extract_pyscf_mol_and_basis exact schema
    from pyscf import gto

    coords = np.ascontiguousarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    z_arr = np.array([gto.charge(mol.atom_pure_symbol(i)) for i in range(mol.natm)], dtype=np.int32)
    q_arr = np.array([float(mol.atom_charge(i)) for i in range(mol.natm)], dtype=np.float64)
    ovlp = np.ascontiguousarray(mol.intor("int1e_ovlp"), dtype=np.float64)
    is_sph = 0 if mol.cart else 1
    centers: list[int] = []
    angs: list[int] = []
    sphs: list[int] = []
    offs: list[int] = [0]
    exps_l: list[float] = []
    coefs_l: list[float] = []
    for sh in range(int(mol.nbas)):
        atom_id = int(mol.bas_atom(sh))
        ang_l = int(mol.bas_angular(sh))
        e_sh = np.asarray(mol.bas_exp(sh), dtype=np.float64)
        nprim = int(mol.bas_nprim(sh))
        nctr = int(mol.bas_nctr(sh))
        ptr_c = int(mol._bas[sh, gto.PTR_COEFF])
        c_env = np.asarray(mol._env[ptr_c : ptr_c + nprim * nctr], dtype=np.float64).reshape(
            nctr, nprim
        )
        for ic in range(nctr):
            centers.append(atom_id)
            angs.append(ang_l)
            sphs.append(is_sph)
            exps_l.extend(e_sh.tolist())
            coefs_l.extend(c_env[ic].tolist())
            offs.append(len(exps_l))

    sys_d: dict[str, Any] = {
        "atomic_numbers": z_arr,
        "nuclear_charges": q_arr,
        "coords_bohr": coords,
        "net_charge": float(mol.charge),
        "spin_mult": int(mol.spin) + 1,
        "nuclear_repulsion": float(mol.energy_nuc()),
    }
    bas_d: dict[str, Any] = {
        "shell_centers": np.asarray(centers, dtype=np.int32),
        "shell_ang_mom": np.asarray(angs, dtype=np.int32),
        "shell_is_spherical": np.asarray(sphs, dtype=np.int8),
        "shell_prim_offsets": np.asarray(offs, dtype=np.int32),
        "prim_exponents": np.asarray(exps_l, dtype=np.float64),
        "prim_coeffs": np.asarray(coefs_l, dtype=np.float64),
        "ao_ordering": "pyscf_cart",
        "spherical_convention": "pyscf_sph",
        "normalization_convention": "pyscf_radial",
        "nao": int(mol.nao),
    }

    if kind == "mf":
        dm_mf = obj.make_rdm1()
        if dm_mf.ndim == 3:
            da, db, is_res = dm_mf[0], dm_mf[1], False
            ca, cb = (
                np.asarray(obj.mo_coeff[0], np.float64),
                np.asarray(obj.mo_coeff[1], np.float64),
            )
            oa, ob = np.asarray(obj.mo_occ[0], np.float64), np.asarray(obj.mo_occ[1], np.float64)
        else:
            da = db = 0.5 * dm_mf
            is_res = True
            ca = cb = np.asarray(obj.mo_coeff, np.float64)
            oa = ob = 0.5 * np.asarray(obj.mo_occ, np.float64)
        sys_d["method"] = type(obj).__name__.lower()
        sys_d["reference_e_total"] = float(obj.e_tot)
        if hasattr(obj, "scf_summary") and "exc" in obj.scf_summary:
            sys_d["reference_e_xc"] = float(obj.scf_summary["exc"])
        el_d = {
            "overlap": ovlp,
            "dm_alpha": da,
            "dm_beta": db,
            "mo_coeff_alpha": ca,
            "mo_coeff_beta": cb,
            "mo_occ_alpha": oa,
            "mo_occ_beta": ob,
            "n_alpha": float(mol.nelec[0]),
            "n_beta": float(mol.nelec[1]),
            "is_restricted": is_res,
            "method": sys_d["method"],
            "functional_id": str(getattr(obj, "xc", "")),
        }
        return {"system": sys_d, "basis": bas_d, "electronic": el_d}

    if kind == "casscf":
        ncore, ncas = int(obj.ncore), int(obj.ncas)
        nocc = ncore + ncas
        mo_c = np.ascontiguousarray(obj.mo_coeff[:, :nocc], dtype=np.float64)
        dm1_c, dm2_c = obj.fcisolver.make_rdm12(obj.ci, ncas, obj.nelecas)
        dm1_mo = np.zeros((nocc, nocc), dtype=np.float64)
        dm2_mo = np.zeros((nocc, nocc, nocc, nocc), dtype=np.float64)
        act = slice(ncore, nocc)
        if ncore > 0:
            ci = np.arange(ncore)
            dm1_mo[ci, ci] = 2.0
            dm2_mo[ci[:, None], ci[:, None], ci[None, :], ci[None, :]] += 4.0
            dm2_mo[ci[:, None], ci[None, :], ci[None, :], ci[:, None]] -= 2.0
            dm2_mo[ci, ci, act, act] += 2.0 * dm1_c[None, :, :]
            dm2_mo[act, act, ci, ci] += 2.0 * dm1_c[:, :, None]
            dm2_mo[ci, act, act, ci] -= dm1_c[None, :, :]
            dm2_mo[act, ci, ci, act] -= dm1_c[:, None, :]
        dm1_mo[act, act] = dm1_c
        dm2_mo[act, act, act, act] = dm2_c
        dm_a = 0.5 * (mo_c @ dm1_mo @ mo_c.T)
        occ_h = 0.5 * np.diag(dm1_mo)
        sys_d["method"] = "casscf"
        sys_d["reference_e_total"] = float(obj.e_tot)
    else:
        mo_c = np.ascontiguousarray(obj.mo_coeff, dtype=np.float64)
        dm1_mo = np.ascontiguousarray(obj.make_rdm1(), dtype=np.float64)
        dm2_mo = np.ascontiguousarray(obj.make_rdm2(), dtype=np.float64)
        dm_a = 0.5 * (mo_c @ dm1_mo @ mo_c.T)
        occ_h = 0.5 * np.diag(dm1_mo)
        sys_d["method"] = "mp2"
        sys_d["reference_e_total"] = float(obj.e_tot)

    el_d = {
        "overlap": ovlp,
        "dm_alpha": dm_a,
        "dm_beta": dm_a.copy(),
        "mo_coeff_alpha": mo_c,
        "mo_coeff_beta": mo_c.copy(),
        "mo_occ_alpha": occ_h,
        "mo_occ_beta": occ_h.copy(),
        "n_alpha": float(mol.nelec[0]),
        "n_beta": float(mol.nelec[1]),
        "is_restricted": True,
        "method": sys_d["method"],
    }
    pd_d = {"dm1_mo": dm1_mo, "dm2_mo": dm2_mo, "method": sys_d["method"]}
    return {"system": sys_d, "basis": bas_d, "electronic": el_d, "pairdensity": pd_d}


def _save_hdf5(path: Path, data: dict[str, Any]) -> None:
    try:
        from librsbint.io import write_data_hdf5

        write_data_hdf5(path, data)
    except ImportError:
        _write_canonical_hdf5_standalone(path, data)


def _iqa_key_for(partition_kind: str, iqa_tag: str | None) -> str:
    base = f"iqa_{partition_kind}"
    return f"{base}_{iqa_tag}" if iqa_tag else base


def _attach_iqa_blocks(
    record: dict[str, Any],
    h5_path: Path,
    case: CaseSpec,
    *,
    partitions: list[str],
    grid_quality: str,
    max_memory_mb: int,
    iqa_tag: str | None,
) -> None:
    comps = record["components_eh"]
    for pkind in partitions:
        blk = _maybe_run_iqa(
            h5_path,
            case,
            comps,
            grid_quality=grid_quality,
            partition_kind=pkind,
            max_memory_mb=max_memory_mb,
        )
        key = _iqa_key_for(pkind, iqa_tag)
        record[key] = blk
        if pkind == "aim" and not iqa_tag:
            record["iqa"] = blk


def _run_case(
    case: CaseSpec,
    wfn_dir: Path,
    *,
    dft_grid_level: int,
    conv_tol: float,
    max_memory_mb: int,
    run_iqa: bool,
    grid_quality: str,
    partitions: list[str],
    iqa_tag: str | None = None,
) -> dict[str, Any]:
    from pyscf import dft, gto, mcscf, mp, scf

    t0 = time.perf_counter()
    mol = gto.M(
        atom=case.molecule.atom_bohr,
        basis=case.basis,
        charge=case.molecule.charge,
        spin=case.molecule.spin,
        unit="Bohr",
        max_memory=max_memory_mb,
        verbose=0,
    )
    detected_pg = _detect_point_group_molsymm(mol, case.molecule.point_group)
    is_open = case.molecule.spin > 0
    h5_path = wfn_dir / f"{case.case_id}.h5"

    if case.method == "hf":
        mf = scf.UHF(mol) if is_open else scf.RHF(mol)
        mf.conv_tol = conv_tol
        mf.kernel()
        if not mf.converged:
            mf = mf.newton().run()
        converged = bool(mf.converged)
        data = _extract_pyscf_standalone(mol, mf, "mf")
        comps = _compute_mean_field_components(mol, mf)
        extra: dict[str, Any] = {}
    elif case.method in DFT_XC_MAP:
        xc_code, preset = DFT_XC_MAP[case.method]
        mf = dft.UKS(mol) if is_open else dft.RKS(mol)
        mf.xc = xc_code
        mf.grids.level = dft_grid_level
        mf.conv_tol = conv_tol
        mf.kernel()
        if not mf.converged:
            mf = mf.newton().run()
        converged = bool(mf.converged)
        data = _extract_pyscf_standalone(mol, mf, "mf")
        comps = _compute_mean_field_components(mol, mf)
        extra = {"functional": preset, "libxc_code": xc_code, "dft_grid_level": dft_grid_level}
    elif case.method == "casscf":
        assert case.molecule.cas_space is not None
        ncas, nelecas = case.molecule.cas_space
        mf = scf.RHF(mol)
        mf.conv_tol = conv_tol
        mf.kernel()
        mc = mcscf.CASSCF(mf, ncas, nelecas)
        mc.conv_tol = conv_tol
        mc.kernel()
        converged = bool(mf.converged and mc.converged)
        data = _extract_pyscf_standalone(mol, mc, "casscf")
        comps = _compute_rdm_components(mol, data, float(mc.e_tot))
        extra = {"ncore": int(mc.ncore), "ncas": ncas, "nelecas": nelecas}
    elif case.method == "mp2":
        mf = scf.RHF(mol)
        mf.conv_tol = conv_tol
        mf.kernel()
        pt = mp.MP2(mf).run()
        converged = bool(mf.converged)
        data = _extract_pyscf_standalone(mol, pt, "mp2")
        comps = _compute_rdm_components(mol, data, float(pt.e_tot))
        extra = {"e_corr_mp2": float(pt.e_corr)}
    else:
        raise ValueError(f"Unsupported method {case.method!r}")

    if not converged:
        raise RuntimeError(f"SCF/MCSCF did not converge for {case.case_id}")

    _save_hdf5(h5_path, data)
    elapsed_pyscf = time.perf_counter() - t0

    record: dict[str, Any] = {
        "case_id": case.case_id,
        "system": case.molecule.name,
        "point_group": detected_pg,
        "expected_point_group": case.molecule.point_group,
        "notes": case.molecule.notes,
        "charge": case.molecule.charge,
        "spin": case.molecule.spin,
        "natom": int(mol.natm),
        "nao": int(mol.nao),
        "method": case.method,
        "basis": case.basis,
        "converged": converged,
        "components_eh": comps,
        "pyscf_wall_time_s": elapsed_pyscf,
        "hdf5_file": f"wavefunctions/{h5_path.name}",
        "hdf5_sha256": _sha256_file(h5_path),
        **extra,
    }
    if run_iqa:
        _attach_iqa_blocks(
            record,
            h5_path,
            case,
            partitions=partitions,
            grid_quality=grid_quality,
            max_memory_mb=max_memory_mb,
            iqa_tag=iqa_tag,
        )
    return record


def _write_summary_tsv(records: list[dict[str, Any]], dest: Path) -> None:
    cols = [
        "case_id",
        "system",
        "point_group",
        "method",
        "basis",
        "natom",
        "nao",
        "n_elec",
        "T",
        "V_en",
        "E_H",
        "E_x",
        "E_xc",
        "E_ee",
        "V_nn",
        "E_tot",
        "pyscf_s",
    ]

    def _fmt(comp: dict[str, Any], key: str) -> str:
        v = comp.get(key)
        return "" if v is None else f"{float(v):.12f}"

    lines = ["\t".join(cols)]
    for r in sorted(records, key=lambda x: x["case_id"]):
        c = r["components_eh"]
        lines.append(
            "\t".join(
                [
                    r["case_id"],
                    r["system"],
                    r["point_group"],
                    r["method"],
                    r["basis"],
                    str(r["natom"]),
                    str(r["nao"]),
                    f"{float(c['n_elec']):.4f}",
                    _fmt(c, "T"),
                    _fmt(c, "V_en"),
                    _fmt(c, "E_H"),
                    _fmt(c, "E_x"),
                    _fmt(c, "E_xc"),
                    _fmt(c, "E_ee"),
                    _fmt(c, "V_nn"),
                    _fmt(c, "E_tot"),
                    f"{float(r['pyscf_wall_time_s']):.2f}",
                ]
            )
        )
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_shard(spec: str | None) -> tuple[int, int]:
    if not spec:
        return 1, 1
    idx_s, tot_s = spec.split("/", 1)
    idx, tot = int(idx_s), int(tot_s)
    if not (1 <= idx <= tot):
        raise ValueError(f"Invalid --shard {spec!r}; expected 1 <= k <= N")
    return idx, tot


def _merge_manifests(out_dir: Path) -> None:
    merged: dict[str, dict[str, Any]] = {}
    # Load base manifest.json first, then overlay shard/recompute manifests chronologically
    files = sorted(
        out_dir.glob("manifest*.json"),
        key=lambda p: (p.name != "manifest.json", p.stat().st_mtime, p.name),
    )
    for p in files:
        payload = json.loads(p.read_text(encoding="utf-8"))
        for rec in payload.get("cases", []):
            cid = rec["case_id"]
            if cid not in merged:
                merged[cid] = dict(rec)
            else:
                base = merged[cid]
                for k, v in rec.items():
                    if k.startswith("iqa") or k not in base:
                        base[k] = v
                if "iqa_aim" in base:
                    base["iqa"] = base["iqa_aim"]
    records = [merged[k] for k in sorted(merged)]
    (out_dir / "manifest.json").write_text(
        json.dumps({"schema": "librsbint-reference-manifest-v1", "cases": records}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    _write_summary_tsv(records, out_dir / "summary.tsv")
    n_aim = sum(1 for r in records if "iqa_aim" in r or "iqa" in r)
    n_elf = sum(1 for r in records if "iqa_elf" in r)
    print(
        f"Merged {len(records)} reference cases (iqa_aim={n_aim}, iqa_elf={n_elf}) "
        f"into {out_dir / 'manifest.json'}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--out-dir", type=Path, default=Path("reference_wavefunctions"))
    ap.add_argument("--tier", choices=sorted(TIER_PLANS), default="fast")
    ap.add_argument("--systems", help=f"Comma-separated subset of {sorted(MOLECULES)}")
    ap.add_argument("--methods", help="Comma-separated subset of hf,lda,pbe,pbe0,b3lyp,casscf,mp2")
    ap.add_argument("--bases", help="Comma-separated basis list (e.g. sto-3g,6-31g,def2-svp)")
    ap.add_argument("--cases", help="Optional comma-separated exact case_id filter")
    ap.add_argument(
        "--dft-grid-level", type=int, default=5, help="PySCF DFT grid level (default: 5)"
    )
    ap.add_argument(
        "--conv-tol", type=float, default=1e-11, help="PySCF SCF conv_tol (default: 1e-11)"
    )
    ap.add_argument("--max-memory-mb", type=int, default=8000, help="PySCF max_memory in MB")
    ap.add_argument("--shard", help="Optional 1-based Slurm array shard k/N (e.g. 1/4)")
    ap.add_argument("--resume", action="store_true", help="Skip cases already in manifest")
    ap.add_argument(
        "--merge", action="store_true", help="Merge shard manifest*.json files and exit"
    )
    ap.add_argument(
        "--run-iqa", action="store_true", help="Also run librsbint.run_iqa and log audits"
    )
    ap.add_argument(
        "--recompute-iqa",
        action="store_true",
        help="Recompute IQA directly from existing .h5 wavefunctions and manifest.json (no PySCF)",
    )
    ap.add_argument("--grid-quality", choices=["coarse", "standard", "tight"], default="standard")
    ap.add_argument("--partition", choices=["aim", "elf"], default="aim")
    ap.add_argument(
        "--partitions",
        help="Comma-separated IQA partitions (aim, elf, or aim,elf; overrides --partition)",
    )
    ap.add_argument(
        "--iqa-tag",
        default="",
        help="Optional suffix for IQA manifest keys (e.g. 'tight' -> iqa_aim_tight, iqa_elf_tight)",
    )
    ap.add_argument("--manifest-prefix", default="manifest", help="Prefix for shard manifest files")
    ap.add_argument("--dry-run", action="store_true", help="List planned cases and exit")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge:
        _merge_manifests(out_dir)
        return 0

    partitions = (
        [p.strip().lower() for p in args.partitions.split(",") if p.strip()]
        if args.partitions
        else [args.partition]
    )
    for pkind in partitions:
        if pkind not in ("aim", "elf"):
            raise ValueError(f"Unknown partition {pkind!r}; expected 'aim' or 'elf'")
    iqa_tag = args.iqa_tag.strip() or None

    sys_list = [s.strip() for s in args.systems.split(",") if s.strip()] if args.systems else None
    meth_list = [s.strip() for s in args.methods.split(",") if s.strip()] if args.methods else None
    bas_list = [s.strip() for s in args.bases.split(",") if s.strip()] if args.bases else None
    if sys_list:
        unknown = [s for s in sys_list if s not in MOLECULES]
        if unknown:
            raise ValueError(f"Unknown systems {unknown}; choose from {sorted(MOLECULES)}")

    all_cases = _build_case_list(args.tier, sys_list, meth_list, bas_list)
    if args.cases:
        want = {c.strip() for c in args.cases.split(",") if c.strip()}
        all_cases = [c for c in all_cases if c.case_id in want]
    shard_idx, shard_tot = _parse_shard(args.shard)
    cases = [c for i, c in enumerate(all_cases) if (i % shard_tot) == (shard_idx - 1)]

    if args.dry_run:
        print(
            f"Planned {len(cases)} cases (tier={args.tier}, shard={shard_idx}/{shard_tot}, "
            f"partitions={','.join(partitions)}, recompute={args.recompute_iqa}):"
        )
        for c in cases:
            print(f"  {c.case_id:34s} pg={c.molecule.point_group:6s} spin={c.molecule.spin}")
        return 0

    wfn_dir = out_dir / "wavefunctions"
    wfn_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.manifest_prefix.strip() or "manifest"
    manifest_name = (
        f"{prefix}_shard{shard_idx}of{shard_tot}.json" if shard_tot > 1 else f"{prefix}.json"
    )
    manifest_path = out_dir / manifest_name

    base_records: dict[str, dict[str, Any]] = {}
    base_manifest = out_dir / "manifest.json"
    if args.recompute_iqa and base_manifest.exists():
        for rec in json.loads(base_manifest.read_text(encoding="utf-8")).get("cases", []):
            base_records[rec["case_id"]] = rec

    existing: dict[str, dict[str, Any]] = {}
    if args.resume and manifest_path.exists():
        for rec in json.loads(manifest_path.read_text(encoding="utf-8")).get("cases", []):
            existing[rec["case_id"]] = rec

    records = dict(existing)
    failures: list[dict[str, str]] = []
    req_keys = [_iqa_key_for(p, iqa_tag) for p in partitions]

    for idx, case in enumerate(cases, start=1):
        if args.recompute_iqa:
            h5_path = wfn_dir / f"{case.case_id}.h5"
            if not h5_path.exists():
                print(f"[{idx}/{len(cases)}] SKIP (no .h5) {case.case_id}", flush=True)
                continue
            if case.case_id in records and all(k in records[case.case_id] for k in req_keys):
                print(f"[{idx}/{len(cases)}] SKIP (cached IQA) {case.case_id}", flush=True)
                continue
            print(
                f"[{idx}/{len(cases)}] IQA({','.join(partitions)}, {args.grid_quality}) "
                f"{case.case_id} ...",
                end=" ",
                flush=True,
            )
            try:
                base_rec = dict(records.get(case.case_id) or base_records.get(case.case_id) or {})
                if not base_rec:
                    raise RuntimeError(f"Missing base manifest metadata for {case.case_id}")
                missing_parts = [
                    p
                    for p in partitions
                    if _iqa_key_for(p, iqa_tag) not in base_rec or not args.resume
                ]
                _attach_iqa_blocks(
                    base_rec,
                    h5_path,
                    case,
                    partitions=missing_parts or partitions,
                    grid_quality=args.grid_quality,
                    max_memory_mb=args.max_memory_mb,
                    iqa_tag=iqa_tag,
                )
                records[case.case_id] = base_rec
                summary_bits = []
                for p in partitions:
                    blk = base_rec[_iqa_key_for(p, iqa_tag)]
                    aud = blk["audit"]
                    summary_bits.append(
                        f"{p}:nb={blk['nbasins']},e_err={aud.get('electrons_err', 0.0):.2e},"
                        f"dE={aud.get('ref_energy_diff', 0.0):.2e}({blk['wall_time_s']:.1f}s)"
                    )
                print("OK  " + " | ".join(summary_bits), flush=True)
            except Exception as exc:
                failures.append({"case_id": case.case_id, "error": f"{type(exc).__name__}: {exc}"})
                print(f"FAIL ({type(exc).__name__}: {exc})", flush=True)
                continue
        else:
            if case.case_id in records and (out_dir / records[case.case_id]["hdf5_file"]).exists():
                print(f"[{idx}/{len(cases)}] SKIP (cached) {case.case_id}", flush=True)
                continue
            print(f"[{idx}/{len(cases)}] RUN  {case.case_id} ...", end=" ", flush=True)
            try:
                rec = _run_case(
                    case,
                    wfn_dir,
                    dft_grid_level=args.dft_grid_level,
                    conv_tol=args.conv_tol,
                    max_memory_mb=args.max_memory_mb,
                    run_iqa=args.run_iqa,
                    grid_quality=args.grid_quality,
                    partitions=partitions,
                    iqa_tag=iqa_tag,
                )
                records[case.case_id] = rec
                e_tot = rec["components_eh"]["E_tot"]
                pg_s = rec["point_group"]
                dt_s = rec["pyscf_wall_time_s"]
                print(f"OK  E_tot={e_tot:.10f} Eh  pg={pg_s}  ({dt_s:.2f}s)", flush=True)
            except Exception as exc:
                failures.append({"case_id": case.case_id, "error": f"{type(exc).__name__}: {exc}"})
                print(f"FAIL ({type(exc).__name__}: {exc})", flush=True)
                continue

        # Checkpoint manifest incrementally after every case for HPC preemption safety
        ordered = [records[k] for k in sorted(records)]
        manifest_path.write_text(
            json.dumps(
                {
                    "schema": "librsbint-reference-manifest-v1",
                    "pyscf_omp_threads": os.environ.get("OMP_NUM_THREADS", ""),
                    "cases": ordered,
                    "failures": failures,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    ordered = [records[k] for k in sorted(records)]
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "librsbint-reference-manifest-v1",
                "cases": ordered,
                "failures": failures,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if shard_tot == 1 and prefix == "manifest":
        _write_summary_tsv(ordered, out_dir / "summary.tsv")
    print(f"Done: {len(ordered)} succeeded, {len(failures)} failed -> {manifest_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
