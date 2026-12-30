#!/usr/bin/env python3
"""Drago HPC benchmark harness for librsbint integration accelerators.

Evaluates:
  1. Cell-FMM M2L optimization (before vs after BLAS-3 stacked M2L) & octree_fmm vs FMM3D
  2. Algoim gradient-flow cut-cells (cutcell_mode='all' vs 'implicit')
  3. ISDF accuracy & speedup across medium/large molecules (CH4, C2H4, pyridine, benzene)
  4. Fat-node OpenMP + Hybrid MPIxOpenMP scaling of the accelerated stack
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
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


def _h2o_bohr() -> str:
    return _fmt_atoms(
        [("O", 0.0, 0.0, 0.0), ("H", 0.0, 1.4300, 1.1100), ("H", 0.0, -1.4300, 1.1100)]
    )


def _ch4_bohr() -> str:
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


def _c2h4_bohr() -> str:
    return _fmt_atoms(
        [
            ("C", 0.0, 0.0, -1.2600),
            ("C", 0.0, 0.0, 1.2600),
            ("H", 0.0, 1.7500, -2.3300),
            ("H", 0.0, -1.7500, -2.3300),
            ("H", 0.0, 1.7500, 2.3300),
            ("H", 0.0, -1.7500, 2.3300),
        ]
    )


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


def _benzene_bohr() -> str:
    r_cc, r_ch = 2.6330, 2.0520
    atoms: list[tuple[str, float, float, float]] = []
    for k in range(6):
        th = k * math.pi / 3.0
        atoms.append(("C", r_cc * math.cos(th), r_cc * math.sin(th), 0.0))
        atoms.append(("H", (r_cc + r_ch) * math.cos(th), (r_cc + r_ch) * math.sin(th), 0.0))
    return _fmt_atoms(atoms)


MOLECULE_SPECS: dict[str, dict[str, Any]] = {
    "h2o": {"label": "H2O / def2-SVP (C2v)", "atom_bohr": _h2o_bohr(), "default_method": "hf"},
    "ch4": {"label": "CH4 / def2-SVP (Td)", "atom_bohr": _ch4_bohr(), "default_method": "pbe0"},
    "c2h4": {"label": "C2H4 / def2-SVP (D2h)", "atom_bohr": _c2h4_bohr(), "default_method": "pbe0"},
    "pyridine": {
        "label": "Pyridine / def2-SVP (C2v)",
        "atom_bohr": _pyridine_bohr(),
        "default_method": "pbe0",
    },
    "benzene": {
        "label": "Benzene / def2-SVP (D6h)",
        "atom_bohr": _benzene_bohr(),
        "default_method": "pbe0",
    },
}


def _prepare(out_dir: Path, mols: list[str], method_override: str | None = None) -> int:
    from pyscf import dft, gto, scf

    import librsbint as lr

    wfn_dir = out_dir / "wavefunctions"
    wfn_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "cases_meta.json"
    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )

    for name in mols:
        spec = MOLECULE_SPECS[name]
        method = method_override or str(spec["default_method"])
        h5_path = wfn_dir / f"{name}.h5"
        if h5_path.exists() and name in meta:
            print(f"[prepare] skip cached {name}", flush=True)
            continue
        print(f"[prepare] PySCF {spec['label']} [{method}] ...", flush=True)
        t0 = time.perf_counter()
        mol = gto.M(
            atom=spec["atom_bohr"], basis="def2-svp", unit="Bohr", max_memory=32000, verbose=0
        )
        if method == "hf":
            mf: Any = scf.RHF(mol)
        else:
            mf = dft.RKS(mol)
            mf.xc = "406"
            mf.grids.level = 5
        mf.conv_tol = 1e-11
        mf.kernel()
        if not mf.converged:
            mf = mf.newton().run()
        if not mf.converged:
            raise RuntimeError(f"SCF failed for {name}")
        lr.export_pyscf_state(mol, mf, h5_path)
        dt_s = time.perf_counter() - t0
        n_occ = int(mol.nelec[0])
        meta[name] = {
            "label": spec["label"],
            "method": method,
            "hdf5_file": f"wavefunctions/{h5_path.name}",
            "natom": int(mol.natm),
            "nao": int(mol.nao),
            "n_elec": float(sum(mol.nelec)),
            "n_occ": n_occ,
            "n_pairs": n_occ * (n_occ + 1) // 2,
            "e_tot": float(mf.e_tot),
            "pyscf_wall_time_s": dt_s,
        }
        print(
            f"[prepare] {name}: nao={mol.nao}, n_occ={n_occ}, n_pairs={meta[name]['n_pairs']}, "
            f"E_tot={mf.e_tot:.10f} Eh ({dt_s:.2f}s)",
            flush=True,
        )

    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return 0


def _run_case(
    out_dir: Path,
    *,
    tag: str,
    mol_name: str,
    backend: str,
    cutcell_mode: str,
    isdf_mode: str,
    isdf_rank_factor: float,
    quality: str,
    max_points: int | None,
    max_depth: int | None,
    atol: float | None,
    max_memory_mb: int,
    resume: bool,
) -> int:
    import librsbint as lr

    rank, nprocs = lr.mpi_rank_size()
    omp_threads = lr.omp_max_threads()
    total_cores = nprocs * omp_threads

    runs_dir = out_dir / "runs"
    if rank == 0:
        runs_dir.mkdir(parents=True, exist_ok=True)

    rf_str = f"{isdf_rank_factor:g}".replace(".", "p")
    run_id = (
        f"{tag}__{mol_name}__{backend}__cc_{cutcell_mode}"
        f"__isdf_{isdf_mode}_r{rf_str}__r{nprocs}_t{omp_threads}"
    )
    out_file = runs_dir / f"{run_id}.json"
    if resume and out_file.exists():
        if rank == 0:
            print(f"[skip] {run_id}", flush=True)
        return 0

    meta = json.loads((out_dir / "cases_meta.json").read_text(encoding="utf-8"))[mol_name]
    h5_path = out_dir / meta["hdf5_file"]

    if rank == 0:
        print(f"[run] {run_id} ({total_cores}c on {socket.gethostname()}) ...", flush=True)

    t_start = time.perf_counter()
    with lr.load(h5_path) as wf:
        t0 = time.perf_counter()
        with wf.partition("aim", ngrid_axis=11) as part:
            t_partition = time.perf_counter() - t0
            t1 = time.perf_counter()
            bsym = part.symmetry(wf)
            t_symmetry = time.perf_counter() - t1
            grid_kw: dict[str, Any] = {"quality": quality, "cutcell_mode": cutcell_mode}
            if max_points is not None:
                grid_kw["max_points"] = max_points
            if max_depth is not None:
                grid_kw["max_depth"] = max_depth
            if atol is not None:
                grid_kw["atol"] = atol
            t2 = time.perf_counter()
            with wf.grid(part, **grid_kw) as grid:
                t_grid_build = time.perf_counter() - t2
                ginfo = grid.info()
                t3 = time.perf_counter()
                method_key = str(meta.get("method", "pbe0"))
                iqa_kw: dict[str, Any] = {
                    "grid": grid,
                    "method": "hf" if method_key == "hf" else "dft_pendas2016",
                    "backend": backend,
                    "isdf_mode": isdf_mode,
                    "isdf_rank_factor": isdf_rank_factor,
                    "max_memory_mb": max_memory_mb,
                    "symmetry": bsym,
                }
                if method_key != "hf":
                    iqa_kw["functional"] = "pbe0"
                res = wf.run_iqa(part, **iqa_kw)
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
            "run_id": run_id,
            "tag": tag,
            "molecule": mol_name,
            "n_occ": int(meta["n_occ"]),
            "n_pairs": int(meta["n_pairs"]),
            "backend": backend,
            "resolved_backend": res.backend,
            "cutcell_mode": cutcell_mode,
            "isdf_mode": isdf_mode,
            "isdf_rank_factor": float(isdf_rank_factor),
            "quality": quality,
            "mpi_ranks": int(nprocs),
            "omp_threads": int(omp_threads),
            "total_cores": int(total_cores),
            "host": socket.gethostname(),
            "build_summary": lr.build_summary(),
            "lib_path": os.environ.get("LIBRSBINT_LIB", ""),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "grid_info": {k: float(v) for k, v in ginfo.items()},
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
            "e_total_reference": float(meta["e_tot"]),
            "e_total_assembled": float(res.totals["e_total_assembled"]),
            "populations": [float(x) for x in res.populations],
            "e_self": [float(x) for x in res.e_self],
            "e_inter_upper": [
                [int(i), int(j), float(res.e_inter[i, j])]
                for i in range(res.basin_ids.size)
                for j in range(i + 1, res.basin_ids.size)
            ],
            "audit": {k: float(v) for k, v in aud.items()},
        }
        tmp = out_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_file)
        t = rec["timings_s"]
        nq_i, nc_i = int(ginfo.get("nq", 0)), int(ginfo.get("ncells", 0))
        print(
            f"[ok] {run_id} | nq={nq_i:6d} nc={nc_i:4d} | "
            f"tot={t['total']:6.2f}s (grid={t['grid_build']:5.2f}s fmm={t['t_fmm_solve']:6.2f}s "
            f"nf={t['t_nearfield']:5.2f}s exch={t['t_exchange']:6.2f}s) | "
            f"e_err={aud.get('electrons_err', 0):.2e} dE={aud.get('ref_energy_diff', 0):.2e}",
            flush=True,
        )
    return 0


def _max_diff(a: list[float], b: list[float]) -> float:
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
    runs_dir = out_dir / "runs"
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(runs_dir.glob("*.json"))]
    if not recs:
        print(f"No benchmark JSON files found in {runs_dir}", file=sys.stderr)
        return 1

    tsv_cols = [
        "run_id",
        "tag",
        "molecule",
        "backend",
        "cutcell_mode",
        "isdf_mode",
        "isdf_rank_factor",
        "mpi_ranks",
        "omp_threads",
        "total_cores",
        "nq",
        "ncells",
        "t_total_s",
        "t_grid_s",
        "t_iqa_s",
        "t_fmm_s",
        "t_nf_s",
        "t_exch_s",
        "rss_mb",
        "electrons_err",
        "ref_energy_diff",
        "sym_spread",
        "max_dE_self_vs_ref",
        "max_dE_inter_vs_ref",
    ]
    tsv_lines = ["\t".join(tsv_cols)]

    # Reference map per molecule: after + octree_fmm + cc_implicit + isdf_off
    ref_by_mol: dict[str, dict[str, Any]] = {}
    for r in recs:
        if (
            r["tag"] == "after"
            and r["backend"] == "octree_fmm"
            and r["cutcell_mode"] == "implicit"
            and r["isdf_mode"] == "off"
        ):
            ref_by_mol.setdefault(r["molecule"], r)

    md: list[str] = [
        "# librsbint Accelerator Benchmark Report (Drago CSIC)",
        "",
        f"Generated: `{dt.datetime.now(dt.timezone.utc).isoformat()}`",
        "",
        "| Tag | Mol | Backend | CutCell | ISDF | RxT | nq | ncells | Total (s) | Grid (s) "
        "| FMM (s) | NF (s) | Exch (s) | e_err | dE_ref (Eh) | max|dE_self| | max|dE_inter| |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in sorted(
        recs,
        key=lambda x: (
            x["molecule"],
            x["tag"],
            x["backend"],
            x["cutcell_mode"],
            x["isdf_mode"],
            x["isdf_rank_factor"],
            x["total_cores"],
            x["mpi_ranks"],
        ),
    ):
        t = r["timings_s"]
        g = r["grid_info"]
        a = r["audit"]
        ref = ref_by_mol.get(r["molecule"])
        d_self = _max_diff(r["e_self"], ref["e_self"]) if ref else float("nan")
        d_inter = _max_inter_diff(r["e_inter_upper"], ref["e_inter_upper"]) if ref else float("nan")
        isdf_lbl = (
            f"{r['isdf_mode']}({r['isdf_rank_factor']:g})" if r["isdf_mode"] != "off" else "off"
        )
        md.append(
            f"| {r['tag']} | {r['molecule']} | {r['backend']} | {r['cutcell_mode']} | {isdf_lbl} | "
            f"{r['mpi_ranks']}x{r['omp_threads']} | {int(g.get('nq', 0))} | "
            f"{int(g.get('ncells', 0))} | {t['total']:.2f} | {t['grid_build']:.2f} | "
            f"{t['t_fmm_solve']:.2f} | {t['t_nearfield']:.2f} | {t['t_exchange']:.2f} | "
            f"{a.get('electrons_err', 0.0):.2e} | {a.get('ref_energy_diff', 0.0):.2e} | "
            f"{d_self:.2e} | {d_inter:.2e} |"
        )
        tsv_lines.append(
            "\t".join(
                [
                    r["run_id"],
                    r["tag"],
                    r["molecule"],
                    r["backend"],
                    r["cutcell_mode"],
                    r["isdf_mode"],
                    f"{r['isdf_rank_factor']:g}",
                    str(r["mpi_ranks"]),
                    str(r["omp_threads"]),
                    str(r["total_cores"]),
                    str(int(g.get("nq", 0))),
                    str(int(g.get("ncells", 0))),
                    f"{t['total']:.4f}",
                    f"{t['grid_build']:.4f}",
                    f"{t['iqa_wall']:.4f}",
                    f"{t['t_fmm_solve']:.4f}",
                    f"{t['t_nearfield']:.4f}",
                    f"{t['t_exchange']:.4f}",
                    f"{r['diagnostics'].get('peak_rss_mb', 0.0):.2f}",
                    f"{a.get('electrons_err', 0.0):.3e}",
                    f"{a.get('ref_energy_diff', 0.0):.3e}",
                    f"{a.get('max_e_self_orbit_spread', 0.0):.3e}",
                    f"{d_self:.3e}",
                    f"{d_inter:.3e}",
                ]
            )
        )

    # Strong-scaling summary for any (tag, mol, backend, cutcell, isdf) group with >=2 core counts
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in recs:
        key = (
            r["tag"],
            r["molecule"],
            r["backend"],
            r["cutcell_mode"],
            r["isdf_mode"],
            r["isdf_rank_factor"],
        )
        groups.setdefault(key, []).append(r)

    scale_groups = {k: v for k, v in groups.items() if len(v) >= 2}
    if scale_groups:
        md.extend(["", "## Strong-Scaling & Numerical Invariance Summary", ""])
        for key, grecs in sorted(scale_groups.items()):
            grecs.sort(
                key=lambda x: (0 if x["mpi_ranks"] == 1 else 1, x["total_cores"], x["mpi_ranks"])
            )
            omp_g = [x for x in grecs if x["mpi_ranks"] == 1]
            base = min(omp_g or grecs, key=lambda x: (x["total_cores"], x["mpi_ranks"]))
            p_base = int(base["total_cores"])
            tb_tot = float(base["timings_s"]["total"])
            tb_iqa = float(base["timings_s"]["iqa_wall"])
            md.append(
                f"### {key[0]} | {key[1]} | {key[2]} | cc={key[3]} | isdf={key[4]}({key[5]:g}) "
                f"(base: {base['mpi_ranks']}x{base['omp_threads']} = {p_base}c)"
            )
            md.append("")
            md.append(
                "| RxT | Cores | Total (s) | IQA (s) | FMM (s) | NF (s) "
                "| S_tot | Eff_tot | S_iqa | Eff_iqa | max|dE_self| | Inv |"
            )
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for r in grecs:
                p = int(r["total_cores"])
                t = r["timings_s"]
                s_tot = tb_tot / t["total"] if t["total"] > 0 else float("nan")
                s_iqa = tb_iqa / t["iqa_wall"] if t["iqa_wall"] > 0 else float("nan")
                eff_tot = s_tot / (p / p_base)
                eff_iqa = s_iqa / (p / p_base)
                ds = _max_diff(r["e_self"], base["e_self"])
                di = _max_inter_diff(r["e_inter_upper"], base["e_inter_upper"])
                inv = "PASS" if (ds < 1e-7 and di < 1e-7) else "FAIL"
                md.append(
                    f"| {r['mpi_ranks']}x{r['omp_threads']} | {p} | {t['total']:.2f} | "
                    f"{t['iqa_wall']:.2f} | {t['t_fmm_solve']:.2f} | {t['t_nearfield']:.2f} | "
                    f"{s_tot:.2f}x | {100.0 * eff_tot:.1f}% | {s_iqa:.2f}x | "
                    f"{100.0 * eff_iqa:.1f}% | {ds:.2e} | {inv} |"
                )
            md.append("")

    report_md = out_dir / "accel_report.md"
    summary_tsv = out_dir / "accel_summary.tsv"
    report_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    summary_tsv.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    print(report_md.read_text(encoding="utf-8"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--out-dir", type=Path, default=Path("accel_results"))
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--mols", default="ch4,c2h4,pyridine,benzene")
    ap.add_argument("--method", choices=["hf", "pbe0"], default=None)
    ap.add_argument("--tag", default="after")
    ap.add_argument("--mol", choices=sorted(MOLECULE_SPECS), default="pyridine")
    ap.add_argument("--backend", choices=["octree_fmm", "fmm", "direct"], default="octree_fmm")
    ap.add_argument("--cutcell-mode", choices=["off", "implicit", "all"], default="implicit")
    ap.add_argument("--isdf-mode", choices=["off", "auto", "on"], default="off")
    ap.add_argument("--isdf-rank-factor", type=float, default=6.0)
    ap.add_argument("--quality", choices=["coarse", "standard", "tight"], default="standard")
    ap.add_argument("--max-points", type=int, default=None)
    ap.add_argument("--max-depth", type=int, default=None)
    ap.add_argument("--atol", type=float, default=None)
    ap.add_argument("--max-memory-mb", type=int, default=32768)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.prepare:
        return _prepare(
            args.out_dir, [m.strip() for m in args.mols.split(",") if m.strip()], args.method
        )
    if args.run:
        return _run_case(
            args.out_dir,
            tag=args.tag,
            mol_name=args.mol,
            backend=args.backend,
            cutcell_mode=args.cutcell_mode,
            isdf_mode=args.isdf_mode,
            isdf_rank_factor=args.isdf_rank_factor,
            quality=args.quality,
            max_points=args.max_points,
            max_depth=args.max_depth,
            atol=args.atol,
            max_memory_mb=args.max_memory_mb,
            resume=args.resume,
        )
    if args.analyze:
        return _analyze(args.out_dir)

    ap.error("Specify one of --prepare, --run, or --analyze")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
