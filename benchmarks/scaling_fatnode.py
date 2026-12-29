#!/usr/bin/env python3
"""Fat-node strong-scaling benchmark for librsbint (Pure OpenMP & Hybrid MPI+OpenMP).

Workflow
--------
1. Prepare frozen canonical HDF5 v0.1 wavefunctions once (single process):
       python benchmarks/scaling_fatnode.py --prepare -o scaling_results

2. Run individual (MPI ranks x OpenMP threads) scaling points:
       OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
         python benchmarks/scaling_fatnode.py --run-point --case h2o -o scaling_results
       OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
         mpiexec.hydra -n 12 python benchmarks/scaling_fatnode.py \\
         --run-point --case pyridine -o scaling_results

3. Aggregate results, compute speedups/efficiencies, and check numerical invariance:
       python benchmarks/scaling_fatnode.py --analyze -o scaling_results
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.append(str(REPO_ROOT / "python"))

ANG_TO_BOHR = 1.0 / 0.529177210903


def _fmt_atoms(entries: list[tuple[str, float, float, float]]) -> str:
    return "; ".join(f"{el} {x:.12f} {y:.12f} {z:.12f}" for el, x, y, z in entries)


def _pyridine_bohr() -> str:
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


CASE_SPECS: dict[str, dict[str, Any]] = {
    "h2o": {
        "label": "H2O / def2-SVP / RHF (C2v, fixed grid)",
        "atom_bohr": _fmt_atoms(
            [("O", 0.0, 0.0, 0.0), ("H", 0.0, 1.4300, 1.1100), ("H", 0.0, -1.4300, 1.1100)]
        ),
        "basis": "def2-svp",
        "method": "hf",
        "iqa_method": "hf",
        "functional": None,
        "xc_code": None,
        "ngrid_axis": 11,
        # Fixed benchmark grid so P=1 finishes cleanly while still stressing FMM/nearfield
        "grid_kwargs": {
            "atol": 5e-5,
            "rtol": 1e-6,
            "init_level": 2,
            "max_depth": 7,
            "max_points": 120_000,
            "rule_order": 4,
        },
    },
    "pyridine": {
        "label": "Pyridine / def2-SVP / PBE0 (C2v, standard grid)",
        "atom_bohr": _pyridine_bohr(),
        "basis": "def2-svp",
        "method": "pbe0",
        "iqa_method": "dft_pendas2016",
        "functional": "pbe0",
        "xc_code": "406",
        "ngrid_axis": 11,
        "grid_kwargs": {
            "quality": "standard",
        },
    },
}


def _prepare(out_dir: Path, cases: list[str]) -> int:
    from pyscf import dft, gto, scf

    import librsbint as lr

    wfn_dir = out_dir / "wavefunctions"
    wfn_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "cases_meta.json"
    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )

    for name in cases:
        spec = CASE_SPECS[name]
        h5_path = wfn_dir / f"{name}.h5"
        print(f"[prepare] Running PySCF for {name}: {spec['label']} ...", flush=True)
        t0 = time.perf_counter()
        mol = gto.M(
            atom=spec["atom_bohr"], basis=spec["basis"], unit="Bohr", max_memory=32000, verbose=0
        )
        if spec["method"] == "hf":
            mf = scf.RHF(mol)
            mf.conv_tol = 1e-11
            mf.kernel()
        else:
            mf = dft.RKS(mol)
            mf.xc = spec["xc_code"]
            mf.grids.level = 5
            mf.conv_tol = 1e-11
            mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"PySCF SCF did not converge for {name}")
        lr.export_pyscf_state(mol, mf, h5_path)
        dt_s = time.perf_counter() - t0
        meta[name] = {
            "label": spec["label"],
            "hdf5_file": f"wavefunctions/{h5_path.name}",
            "natom": int(mol.natm),
            "nao": int(mol.nao),
            "n_elec": float(sum(mol.nelec)),
            "e_tot": float(mf.e_tot),
            "pyscf_wall_time_s": dt_s,
            "iqa_method": spec["iqa_method"],
            "functional": spec["functional"],
            "ngrid_axis": spec["ngrid_axis"],
            "grid_kwargs": spec["grid_kwargs"],
        }
        print(
            f"[prepare] {name}: nao={mol.nao}, nelec={sum(mol.nelec)}, "
            f"E_tot={mf.e_tot:.10f} Eh ({dt_s:.2f}s) -> {h5_path}",
            flush=True,
        )

    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return 0


def _run_point(
    out_dir: Path,
    case_name: str,
    *,
    max_memory_mb: int,
    fmm_batch_cap: int,
    resume: bool,
) -> int:
    import librsbint as lr

    rank, nprocs = lr.mpi_rank_size()
    omp_threads = lr.omp_max_threads()
    total_cores = nprocs * omp_threads

    points_dir = out_dir / "points"
    if rank == 0:
        points_dir.mkdir(parents=True, exist_ok=True)
    out_file = points_dir / f"{case_name}__r{nprocs}_t{omp_threads}.json"
    if resume and out_file.exists():
        if rank == 0:
            print(
                f"[skip] {case_name} R={nprocs} x T={omp_threads} ({total_cores}c) already cached",
                flush=True,
            )
        return 0

    meta = json.loads((out_dir / "cases_meta.json").read_text(encoding="utf-8"))[case_name]
    h5_path = out_dir / meta["hdf5_file"]

    if rank == 0:
        print(
            f"[run] {case_name} | MPI={nprocs} x OMP={omp_threads} = {total_cores} cores "
            f"| host={socket.gethostname()} | max_mem={max_memory_mb} MB",
            flush=True,
        )

    t_start = time.perf_counter()
    with lr.load(h5_path) as wf:
        t0 = time.perf_counter()
        with wf.partition("aim", ngrid_axis=int(meta["ngrid_axis"])) as part:
            t_partition = time.perf_counter() - t0
            if rank == 0:
                print(
                    f"  [stage] partition={t_partition:.2f}s (nbasins={part.nbasins})",
                    flush=True,
                )

            t1 = time.perf_counter()
            bsym = part.symmetry(wf)
            t_symmetry = time.perf_counter() - t1
            if rank == 0:
                n_orb = len(bsym.basin_orbits) if bsym else 0
                print(
                    f"  [stage] symmetry={t_symmetry:.2f}s (orbits={n_orb})",
                    flush=True,
                )

            t2 = time.perf_counter()
            with wf.grid(part, **meta["grid_kwargs"]) as grid:
                t_grid_build = time.perf_counter() - t2
                if rank == 0:
                    gi = grid.info() if hasattr(grid, "info") else {}
                    nq_s, nc_s = gi.get("nq", "?"), gi.get("ncells", "?")
                    print(
                        f"  [stage] grid_build={t_grid_build:.2f}s "
                        f"(nq={nq_s}, ncells={nc_s}) -> starting run_iqa...",
                        flush=True,
                    )

                t3 = time.perf_counter()
                iqa_kwargs: dict[str, Any] = {
                    "grid": grid,
                    "method": meta["iqa_method"],
                    "max_memory_mb": int(max_memory_mb),
                    "fmm_batch_cap": int(fmm_batch_cap),
                    "symmetry": bsym,
                }
                if meta["functional"] is not None:
                    iqa_kwargs["functional"] = meta["functional"]
                res = wf.run_iqa(part, **iqa_kwargs)
                t_iqa_wall = time.perf_counter() - t3

    t_total = time.perf_counter() - t_start

    if rank == 0:
        aud = res.audit(
            expected_electrons=float(meta["n_elec"]),
            reference_e_total=float(meta["e_tot"]),
            symmetry=bsym,
        )
        diag = {k: float(v) for k, v in res.diagnostics.items()}
        rec = {
            "case": case_name,
            "label": meta["label"],
            "host": socket.gethostname(),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "build_summary": lr.build_summary(),
            "features": lr.features(),
            "mpi_ranks": int(nprocs),
            "omp_threads": int(omp_threads),
            "total_cores": int(total_cores),
            "mode": "OpenMP" if nprocs == 1 else "Hybrid",
            "env": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
                "OMP_PROC_BIND": os.environ.get("OMP_PROC_BIND", ""),
                "OMP_PLACES": os.environ.get("OMP_PLACES", ""),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", ""),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", ""),
            },
            "timings_s": {
                "partition": t_partition,
                "symmetry": t_symmetry,
                "grid_build": t_grid_build,
                "iqa_wall": t_iqa_wall,
                "total": t_total,
                "t_1e": diag.get("t_1e_s", 0.0),
                "t_coulomb": diag.get("t_coulomb_s", 0.0),
                "t_fmm_solve": diag.get("t_fmm_solve_s", 0.0),
                "t_nearfield": diag.get("t_nearfield_s", 0.0),
                "t_localize": diag.get("t_localize_s", 0.0),
                "t_exchange": diag.get("t_exchange_s", 0.0),
                "t_xc": diag.get("t_xc_s", 0.0),
            },
            "diagnostics": diag,
            "nbasins": int(res.basin_ids.size),
            "basin_labels": list(res.basin_labels),
            "symmetry_used": bool(res.metadata.get("symmetry_used", False)),
            "e_total_reference": float(meta["e_tot"]),
            "e_total_assembled": float(res.totals["e_total_assembled"]),
            "e_total_components": float(res.totals["e_total_components"]),
            "populations": [float(x) for x in res.populations],
            "e_self": [float(x) for x in res.e_self],
            "e_inter_upper": [
                [
                    int(i),
                    int(j),
                    float(res.e_inter[i, j]),
                    float(res.v_cl[i, j]),
                    float(res.v_xc[i, j]),
                ]
                for i in range(res.basin_ids.size)
                for j in range(i + 1, res.basin_ids.size)
            ],
            "audit": {k: float(v) for k, v in aud.items()},
        }
        tmp = out_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_file)
        t = rec["timings_s"]
        print(
            f"[ok] {case_name} R={nprocs:2d}xT={omp_threads:2d} ({total_cores:2d}c) | "
            f"total={t['total']:7.2f}s (grid={t['grid_build']:6.2f}s, iqa={t['iqa_wall']:7.2f}s: "
            f"1e={t['t_1e']:5.2f}s, coul={t['t_coulomb']:6.2f}s, fmm={t['t_fmm_solve']:6.2f}s, "
            f"nf={t['t_nearfield']:6.2f}s, exch={t['t_exchange']:6.2f}s, xc={t['t_xc']:5.2f}s) | "
            f"RSS={diag.get('peak_rss_mb', 0.0):6.1f}MB | dE={aud.get('ref_energy_diff', 0.0):.2e}",
            flush=True,
        )
    return 0


def _max_abs_diff(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return float("inf")
    return float(max((abs(x - y) for x, y in zip(a, b, strict=True)), default=0.0))


def _max_inter_diff(a: list[list[Any]], b: list[list[Any]]) -> float:
    if len(a) != len(b):
        return float("inf")
    return float(
        max((abs(float(x[2]) - float(y[2])) for x, y in zip(a, b, strict=True)), default=0.0)
    )


def _analyze(out_dir: Path) -> int:
    points_dir = out_dir / "points"
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(points_dir.glob("*.json"))]
    if not records:
        print(f"No scaling point JSON files found in {points_dir}", file=sys.stderr)
        return 1

    by_case: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_case.setdefault(r["case"], []).append(r)

    tsv_cols = [
        "case",
        "mode",
        "mpi_ranks",
        "omp_threads",
        "total_cores",
        "p_base",
        "t_total_s",
        "t_grid_s",
        "t_iqa_s",
        "t_1e_s",
        "t_coulomb_s",
        "t_fmm_s",
        "t_nearfield_s",
        "t_exchange_s",
        "t_xc_s",
        "s_total_rel",
        "eff_total_rel",
        "s_iqa_rel",
        "eff_iqa_rel",
        "rss_per_rank_mb",
        "dE_tot_vs_base",
        "max_dE_self",
        "max_dE_inter",
        "max_dN",
        "invariance_ok",
    ]
    tsv_lines = ["\t".join(tsv_cols)]
    md_lines: list[str] = [
        "# librsbint Fat-Node Strong-Scaling Report (Drago CSIC)",
        "",
        f"Generated: `{dt.datetime.now(dt.timezone.utc).isoformat()}`",
        "",
    ]
    all_invariant = True

    for case_name, recs in sorted(by_case.items()):
        recs.sort(key=lambda r: (0 if r["mpi_ranks"] == 1 else 1, r["total_cores"], r["mpi_ranks"]))
        # Baseline: smallest total_cores with mpi_ranks == 1 if present, else smallest total_cores
        omp_recs = [r for r in recs if r["mpi_ranks"] == 1]
        base = min(omp_recs or recs, key=lambda r: (r["total_cores"], r["mpi_ranks"]))
        p_base = int(base["total_cores"])
        tb_tot = float(base["timings_s"]["total"])
        tb_iqa = float(base["timings_s"]["iqa_wall"])

        md_lines.append(f"## {case_name}: {base['label']}")
        md_lines.append("")
        md_lines.append(
            f"- **Host**: `{base['host']}` | **Build**: `{base['build_summary']}` | "
            f"**nq**: `{int(base['diagnostics'].get('nq', 0))}` | "
            f"**Basins**: `{base['nbasins']}` | **Symmetry**: `{base['symmetry_used']}`"
        )
        md_lines.append(
            f"- **Baseline**: `R={base['mpi_ranks']} x T={base['omp_threads']}` "
            f"(`P_base={p_base}`, `t_total={tb_tot:.2f}s`, `t_iqa={tb_iqa:.2f}s`)"
        )
        md_lines.append("")
        md_lines.append(
            "| Mode | RxT | Cores | Total (s) | Grid (s) | IQA (s) | 1e (s) | Coul (s) "
            "| FMM (s) | NF (s) | Exch (s) | XC (s) | S_tot | Eff_tot | S_iqa | Eff_iqa "
            "| RSS/rk (MB) | max|dE_self| |"
        )
        md_lines.append(
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )

        for r in recs:
            p = int(r["total_cores"])
            t = r["timings_s"]
            s_tot = tb_tot / t["total"] if t["total"] > 0 else float("nan")
            eff_tot = s_tot / (p / p_base)
            s_iqa = tb_iqa / t["iqa_wall"] if t["iqa_wall"] > 0 else float("nan")
            eff_iqa = s_iqa / (p / p_base)
            de_tot = abs(float(r["e_total_assembled"]) - float(base["e_total_assembled"]))
            de_self = _max_abs_diff(r["e_self"], base["e_self"])
            de_inter = _max_inter_diff(r["e_inter_upper"], base["e_inter_upper"])
            dn = _max_abs_diff(r["populations"], base["populations"])
            inv_ok = (de_tot < 1e-8) and (de_self < 1e-7) and (de_inter < 1e-7) and (dn < 1e-8)
            if not inv_ok:
                all_invariant = False
            rss = float(r["diagnostics"].get("peak_rss_mb", 0.0))

            md_lines.append(
                f"| {r['mode']} | {r['mpi_ranks']}x{r['omp_threads']} | {p} | "
                f"{t['total']:.2f} | {t['grid_build']:.2f} | {t['iqa_wall']:.2f} | "
                f"{t['t_1e']:.2f} | {t['t_coulomb']:.2f} | {t['t_fmm_solve']:.2f} | "
                f"{t['t_nearfield']:.2f} | {t['t_exchange']:.2f} | {t['t_xc']:.2f} | "
                f"{s_tot:.2f}x | {100.0 * eff_tot:.1f}% | {s_iqa:.2f}x | {100.0 * eff_iqa:.1f}% | "
                f"{rss:.0f} | {de_self:.2e} |"
            )
            tsv_lines.append(
                "\t".join(
                    [
                        case_name,
                        r["mode"],
                        str(r["mpi_ranks"]),
                        str(r["omp_threads"]),
                        str(p),
                        str(p_base),
                        f"{t['total']:.4f}",
                        f"{t['grid_build']:.4f}",
                        f"{t['iqa_wall']:.4f}",
                        f"{t['t_1e']:.4f}",
                        f"{t['t_coulomb']:.4f}",
                        f"{t['t_fmm_solve']:.4f}",
                        f"{t['t_nearfield']:.4f}",
                        f"{t['t_exchange']:.4f}",
                        f"{t['t_xc']:.4f}",
                        f"{s_tot:.4f}",
                        f"{eff_tot:.4f}",
                        f"{s_iqa:.4f}",
                        f"{eff_iqa:.4f}",
                        f"{rss:.2f}",
                        f"{de_tot:.3e}",
                        f"{de_self:.3e}",
                        f"{de_inter:.3e}",
                        f"{dn:.3e}",
                        "PASS" if inv_ok else "FAIL",
                    ]
                )
            )
        md_lines.append("")
        best = min(recs, key=lambda r: r["timings_s"]["total"])
        best_iqa = min(recs, key=lambda r: r["timings_s"]["iqa_wall"])
        best_tot_s = best["timings_s"]["total"]
        best_iqa_s = best_iqa["timings_s"]["iqa_wall"]
        md_lines.append(
            f"- **Fastest end-to-end**: `{best['mode']} {best['mpi_ranks']}x{best['omp_threads']} "
            f"({best['total_cores']}c)` in `{best_tot_s:.2f}s` "
            f"(`{tb_tot / best_tot_s:.2f}x` vs `P={p_base}`)"
        )
        md_lines.append(
            f"- **Fastest IQA core**: `{best_iqa['mode']} "
            f"{best_iqa['mpi_ranks']}x{best_iqa['omp_threads']} ({best_iqa['total_cores']}c)` "
            f"in `{best_iqa_s:.2f}s` (`{tb_iqa / best_iqa_s:.2f}x` vs `P={p_base}`)"
        )
        md_lines.append("")

    inv_status = "PASS" if all_invariant else "FAIL"
    md_lines.append(f"**Numerical invariance across all (R, T) points**: `{inv_status}`")
    md_lines.append("")

    report_md = out_dir / "scaling_report.md"
    summary_tsv = out_dir / "scaling_summary.tsv"
    report_md.write_text("\n".join(md_lines), encoding="utf-8")
    summary_tsv.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    print(report_md.read_text(encoding="utf-8"))
    return 0 if all_invariant else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--out-dir", type=Path, default=Path("scaling_results"))
    ap.add_argument(
        "--prepare", action="store_true", help="Generate frozen .h5 wavefunctions via PySCF"
    )
    ap.add_argument("--run-point", action="store_true", help="Run one (MPI x OMP) benchmark point")
    ap.add_argument(
        "--analyze", action="store_true", help="Aggregate JSON points into Markdown + TSV report"
    )
    ap.add_argument("--case", choices=sorted(CASE_SPECS), default="h2o")
    ap.add_argument("--cases", default="h2o,pyridine", help="Comma-separated cases for --prepare")
    ap.add_argument("--max-memory-mb", type=int, default=32768)
    ap.add_argument("--fmm-batch-cap", type=int, default=32)
    ap.add_argument(
        "--resume", action="store_true", help="Skip already completed (case, R, T) points"
    )
    args = ap.parse_args()

    if args.prepare:
        case_list = [c.strip() for c in args.cases.split(",") if c.strip()]
        return _prepare(args.out_dir, case_list)
    if args.run_point:
        return _run_point(
            args.out_dir,
            args.case,
            max_memory_mb=args.max_memory_mb,
            fmm_batch_cap=args.fmm_batch_cap,
            resume=args.resume,
        )
    if args.analyze:
        return _analyze(args.out_dir)

    ap.error("Specify one of --prepare, --run-point, or --analyze")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
