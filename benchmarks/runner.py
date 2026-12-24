"""Fixed-accuracy lightweight benchmark harness (Direct vs FMM3D, HF / DFT / CASSCF)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from pyscf import dft, gto, mcscf, scf

import librsbint as lr


def _bench_case(name: str, method: str, backend: str, res: lr.Results, ref_e: float) -> dict:
    return {
        "name": name,
        "method": method,
        "backend": backend,
        "nq": int(res.diagnostics["nq"]),
        "nbasins": int(res.basin_ids.size),
        "wall_time_s": round(float(res.diagnostics["wall_time_s"]), 4),
        "peak_rss_mb": round(float(res.diagnostics["peak_rss_mb"]), 2),
        "e_total_assembled": float(res.totals["e_total_assembled"]),
        "e_total_reference": float(ref_e),
        "abs_energy_error": abs(float(res.totals["e_total_assembled"]) - float(ref_e)),
        "assembly_residual": float(res.diagnostics["assembly_residual"]),
    }


def run_benchmarks() -> dict:
    feats = lr.features()
    cases: list[dict] = []

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        # 1. H2 STO-3G HF: Direct vs FMM3D at fixed quadrature grid
        mol_h2 = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", basis="sto-3g", unit="Bohr", verbose=0)
        mf_h2 = scf.RHF(mol_h2).run()
        h5_h2 = td_path / "h2_hf.h5"
        lr.export_pyscf_state(mol_h2, mf_h2, h5_h2)
        with (
            lr.System.from_hdf5(h5_h2) as s,
            lr.GaussianBasis.from_hdf5(h5_h2) as b,
            lr.ElectronicState.from_hdf5(h5_h2) as st,
            lr.Partition.qtaim(s, b, st, ngrid_axis=9) as p,
            lr.Grid.build(
                s, b, st, p, atol=4e-4, init_level=2, max_depth=4, max_points=20000, rule_order=4
            ) as g,
        ):
            for be in ["direct", "fmm"] if feats["fmm3d"] else ["direct"]:
                res = lr.run_iqa(s, b, st, p, grid=g, method="hf", backend=be, eps_fmm=1e-7)
                cases.append(_bench_case("H2/STO-3G", "hf", be, res, mf_h2.e_tot))

        # 2. H2 STO-3G PBE0 DFT-IQA (Francisco 2016)
        if feats["libxc"]:
            mf_pbe0 = dft.RKS(mol_h2)
            mf_pbe0.xc = "406"
            mf_pbe0.grids.level = 4
            mf_pbe0.kernel()
            h5_pbe0 = td_path / "h2_pbe0.h5"
            lr.export_pyscf_state(mol_h2, mf_pbe0, h5_pbe0)
            be = "fmm" if feats["fmm3d"] else "direct"
            with (
                lr.System.from_hdf5(h5_pbe0) as s,
                lr.GaussianBasis.from_hdf5(h5_pbe0) as b,
                lr.ElectronicState.from_hdf5(h5_pbe0) as st,
                lr.Partition.qtaim(s, b, st, ngrid_axis=9) as p,
                lr.Grid.build(
                    s,
                    b,
                    st,
                    p,
                    atol=4e-4,
                    init_level=2,
                    max_depth=4,
                    max_points=20000,
                    rule_order=4,
                ) as g,
            ):
                res = lr.run_iqa(
                    s, b, st, p, grid=g, method="dft_pendas2016", functional="pbe0", backend=be
                )
                cases.append(
                    _bench_case("H2/STO-3G/PBE0", "dft_pendas2016", be, res, mf_pbe0.e_tot)
                )

        # 3. Stretched H2 (R=2.5 bohr, 6-31G) CASSCF(2,2) correlated 2-RDM IQA
        mol_cas = gto.M(atom="H 0 0 -1.25; H 0 0 1.25", basis="6-31g", unit="Bohr", verbose=0)
        mf_cas = scf.RHF(mol_cas).run()
        mc = mcscf.CASSCF(mf_cas, 2, 2).run()
        h5_cas = td_path / "h2_cas.h5"
        lr.export_pyscf_casscf(mol_cas, mc, h5_cas)
        raw_cas = lr.read_state_hdf5(h5_cas)
        be = "fmm" if feats["fmm3d"] else "direct"
        with (
            lr.System.from_hdf5(h5_cas) as s,
            lr.GaussianBasis.from_hdf5(h5_cas) as b,
            lr.ElectronicState.from_hdf5(h5_cas) as st,
            lr.Partition.qtaim(s, b, st, ngrid_axis=9) as p,
            lr.Grid.build(
                s, b, st, p, atol=5e-4, init_level=2, max_depth=4, max_points=20000, rule_order=4
            ) as g,
        ):
            res = lr.run_iqa(
                s,
                b,
                st,
                p,
                grid=g,
                method="rdm",
                dm1_mo=raw_cas["pairdensity"]["dm1_mo"],
                dm2_mo=raw_cas["pairdensity"]["dm2_mo"],
                tol_invariant=1e-10,
                backend=be,
            )
            cases.append(_bench_case("H2(2.5)/6-31G/CAS(2,2)", "rdm", be, res, mc.e_tot))

    return {
        "library_version": ".".join(str(x) for x in lr.version()),
        "build_summary": lr.build_summary(),
        "features": feats,
        "cases": cases,
    }


def main() -> None:
    report = run_benchmarks()
    if "--json" in sys.argv:
        print(json.dumps(report, indent=2))
        return
    print(f"librsbint {report['library_version']} | {report['build_summary']}")
    print(
        f"{'Case':<24} {'Method':<15} {'Backend':<7} {'nq':>7} "
        f"{'Time(s)':>8} {'RSS(MB)':>8} {'|dE|(Eh)':>10}"
    )
    print("-" * 85)
    for c in report["cases"]:
        print(
            f"{c['name']:<24} {c['method']:<15} {c['backend']:<7} {c['nq']:>7d} "
            f"{c['wall_time_s']:>8.3f} {c['peak_rss_mb']:>8.1f} {c['abs_energy_error']:>10.2e}"
        )


if __name__ == "__main__":
    main()
