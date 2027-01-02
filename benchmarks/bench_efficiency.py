#!/usr/bin/env python3
"""Efficiency and accuracy benchmark harness for librsbint vs PySCF analytic & Becke-Lebedev grids.

Run on an idle node:
    PYTHONPATH=python OMP_NUM_THREADS=4 python3 benchmarks/bench_efficiency.py --suite standard
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from pyscf import dft, gto, scf

import librsbint as rsb


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    atom: str
    basis: str = "def2-svp"
    method: str = "rhf"  # "rhf" or "pbe0"
    partition: str = "qtaim"  # "qtaim" or "elf"
    max_points: int = 80_000


STANDARD_SUITE: list[BenchmarkCase] = [
    BenchmarkCase("H2", "H 0 0 0; H 0 0 0.74", max_points=40_000),
    BenchmarkCase("LiH", "Li 0 0 0; H 0 0 1.595", max_points=50_000),
    BenchmarkCase("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", max_points=60_000),
    BenchmarkCase(
        "H2O_ELF",
        "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        partition="elf",
        max_points=80_000,
    ),
    BenchmarkCase(
        "H2O_PBE0",
        "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        method="pbe0",
        max_points=60_000,
    ),
    BenchmarkCase(
        "CH4",
        "C 0 0 0; H 0.629 0.629 0.629; H -0.629 -0.629 0.629; "
        "H -0.629 0.629 -0.629; H 0.629 -0.629 -0.629",
        max_points=90_000,
    ),
]

LARGE_SUITE: list[BenchmarkCase] = [
    *STANDARD_SUITE,
    BenchmarkCase(
        "C6H6",
        "; ".join(
            [
                f"C {1.395 * np.cos(k * np.pi / 3):.6f} {1.395 * np.sin(k * np.pi / 3):.6f} 0"
                for k in range(6)
            ]
            + [
                f"H {2.480 * np.cos(k * np.pi / 3):.6f} {2.480 * np.sin(k * np.pi / 3):.6f} 0"
                for k in range(6)
            ]
        ),
        max_points=160_000,
    ),
    BenchmarkCase(
        "Pyridine",
        "N 0.0000 1.3400 0.0000; "
        "C 1.1420 0.6940 0.0000; C 1.1960 -0.6980 0.0000; "
        "C 0.0000 -1.3940 0.0000; C -1.1960 -0.6980 0.0000; C -1.1420 0.6940 0.0000; "
        "H 2.0600 1.2750 0.0000; H 2.1550 -1.2060 0.0000; "
        "H 0.0000 -2.4780 0.0000; H -2.1550 -1.2060 0.0000; H -2.0600 1.2750 0.0000",
        max_points=180_000,
    ),
]


def _pyscf_becke_lebedev_1e(mol: gto.Mole, mf: Any, level: int = 3) -> tuple[int, float, float]:
    """Baseline PySCF Becke-Lebedev molecular grid 1e density integration."""
    t0 = time.perf_counter()
    grids = dft.gen_grid.Grids(mol)
    grids.level = level
    grids.build()
    dm = mf.make_rdm1()
    ao = dft.numint.eval_ao(mol, grids.coords, deriv=0)
    rho = dft.numint.eval_rho(mol, ao, dm)
    n_int = float(np.dot(grids.weights, rho))
    dt = time.perf_counter() - t0
    return int(grids.weights.size), dt, abs(n_int - mol.nelectron)


def run_case(
    case: BenchmarkCase,
    *,
    backend: str = "octree_fmm",
    eps_fmm: float = 5e-6,
    cutcell_mode: str = "implicit",
    max_memory_mb: int = 1024,
) -> dict[str, float | int | str]:
    mol = gto.M(atom=case.atom, basis=case.basis, unit="Angstrom", verbose=0)
    if case.method == "rhf":
        mf = scf.RHF(mol).run()
        e_ref = float(mf.e_tot)
    else:
        mf = dft.RKS(mol, xc="pbe0").run()
        e_ref = float(mf.e_tot)

    wf = rsb.from_pyscf(mol, mf)
    t_p0 = time.perf_counter()
    part = rsb.Partition.qtaim(wf) if case.partition == "qtaim" else rsb.Partition.elf(wf)
    t_part = time.perf_counter() - t_p0

    t_g0 = time.perf_counter()
    grid = rsb.Grid.build(
        wf,
        part,
        max_points=case.max_points,
        atol=1e-5,
        rtol=1e-6,
        cutcell_mode=cutcell_mode,
    )
    t_grid = time.perf_counter() - t_g0
    ginfo = grid.info()

    t_i0 = time.perf_counter()
    res = rsb.run_iqa(
        wf,
        part,
        grid=grid,
        method="hf" if case.method == "rhf" else "dft",
        functional="pbe0" if case.method == "pbe0" else None,
        allow_experimental_non_atomic=(case.partition != "qtaim"),
        backend=backend,
        eps_fmm=eps_fmm,
        max_memory_mb=max_memory_mb,
    )
    t_iqa = time.perf_counter() - t_i0

    n_int = float(np.sum(res.populations))
    dN = abs(n_int - mol.nelectron)
    dT = abs(float(np.sum(res.kinetic_lap) - np.sum(res.kinetic_tau)))
    dE = abs(float(res.totals["e_total_assembled"]) - e_ref)
    diag = res.diagnostics

    nq_bl, t_bl, dN_bl = _pyscf_becke_lebedev_1e(mol, mf, level=3)
    grid.close()
    part.close()
    wf.close()

    return {
        "name": case.name,
        "backend": backend,
        "nq": int(ginfo["nq"]),
        "ncells": int(ginfo["ncells"]),
        "t_part": t_part,
        "t_grid": t_grid,
        "t_1e": float(diag.get("t_1e_s", 0.0)),
        "t_coul": float(diag.get("t_coulomb_s", 0.0)),
        "t_exch": float(diag.get("t_exchange_s", 0.0)),
        "t_iqa": t_iqa,
        "dN": dN,
        "dT": dT,
        "dE": dE,
        "nq_bl": nq_bl,
        "t_bl": t_bl,
        "dN_bl": dN_bl,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", choices=("standard", "large"), default="standard")
    ap.add_argument("--backend", choices=("octree_fmm", "direct"), default="octree_fmm")
    ap.add_argument("--eps-fmm", type=float, default=5e-6)
    ap.add_argument("--cutcell-mode", choices=("off", "implicit", "all"), default="implicit")
    ap.add_argument("--max-memory-mb", type=int, default=1024)
    args = ap.parse_args()

    cases = STANDARD_SUITE if args.suite == "standard" else LARGE_SUITE
    header = (
        f"{'Case':10s} {'nq':>8s} {'t_grid':>7s} {'t_1e':>7s} {'t_coul':>7s} "
        f"{'t_exch':>7s} {'t_iqa':>7s} {'dN':>9s} {'dT':>9s} {'dE(Eh)':>9s} | "
        f"{'BL_nq':>7s} {'BL_dN':>9s}"
    )
    print(header)
    print("-" * len(header))
    for case in cases:
        r = run_case(
            case,
            backend=args.backend,
            eps_fmm=args.eps_fmm,
            cutcell_mode=args.cutcell_mode,
            max_memory_mb=args.max_memory_mb,
        )
        print(
            f"{r['name']:10s} {r['nq']:8d} {r['t_grid']:6.3f}s {r['t_1e']:6.3f}s "
            f"{r['t_coul']:6.3f}s {r['t_exch']:6.3f}s {r['t_iqa']:6.3f}s "
            f"{r['dN']:9.2e} {r['dT']:9.2e} {r['dE']:9.2e} | "
            f"{r['nq_bl']:7d} {r['dN_bl']:9.2e}"
        )


if __name__ == "__main__":
    main()
