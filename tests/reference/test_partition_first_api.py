"""Tests for the unified partition-first API (AIM, ELF, AIM+ELF, scalar fields, booleans)."""

from __future__ import annotations

import numpy as np
from pyscf import mcscf

import librsbint as lr


def test_uniform_iqa_workflow_across_aim_elf_and_aim_plus_elf(lih_sto3g_rhf):
    """The exact same wf.partition(kind) -> wf.run_iqa(part) loop works for AIM, ELF, & AIM+ELF."""
    mol, mf = lih_sto3g_rhf

    with lr.from_pyscf(mol, mf) as wf:
        totals: dict[str, float] = {}
        for field in ("aim", "elf", "aim+elf"):
            with wf.partition(field, ngrid_axis=9) as part:
                assert part.kind == field
                res = wf.run_iqa(
                    part,
                    method="hf",
                    eps_fmm=1e-7,
                    atol=3e-4,
                    max_depth=7,
                    max_points=26000,
                    rule_order=4,
                    duffy_order=6,
                )
                assert res.partition_kind == field
                assert len(res.basin_labels) == res.basin_ids.size
                assert res.all_nuclei_assigned is True
                assert res.diagnostics["assembly_residual"] < 1e-12
                assert abs(float(np.sum(res.populations)) - 4.0) < 3e-3
                assert abs(res.totals["e_total_assembled"] - float(mf.e_tot)) < 6e-3
                totals[field] = res.totals["e_total_assembled"]

                assert f"Partition: {field}" in res.summary_table()

                if field == "aim":
                    assert set(res.basin_labels) == {"Li1", "H2"}
                elif field == "elf":
                    assert any(lbl.startswith("C(Li") for lbl in res.basin_labels)
                    assert any(lbl.startswith("V(") for lbl in res.basin_labels)
                elif field == "aim+elf":
                    assert res.basin_ids.size >= 3
                    assert all("∩" in lbl for lbl in res.basin_labels)
                    for axis in ("aim", "elf"):
                        c = res.coarsen(axis)
                        assert c["basin_ids"].size == 2
                        assert (
                            abs(float(np.sum(c["populations"])) - float(np.sum(res.populations)))
                            < 1e-12
                        )
                        assert (
                            abs(0.5 * float(np.sum(c["j_matrix"])) - res.totals["e_hartree"])
                            < 1e-12
                        )
                        assert (
                            abs(0.5 * float(np.sum(c["x_matrix"])) - res.totals["e_exchange"])
                            < 1e-12
                        )

        assert abs(totals["aim"] - totals["elf"]) < 5e-3
        assert abs(totals["aim"] - totals["aim+elf"]) < 5e-3


def test_boolean_operator_partition_and_generic_scalar_fields(h2_sto3g_rhf, lih_sto3g_rhf):
    """Verify `aim & elf` operator and generic scalar-field partitions (rho_a, tau, -lap_rho)."""
    mol, mf = h2_sto3g_rhf

    with lr.from_pyscf(mol, mf) as wf:
        for field_name, mp in (("rho_alpha", 10000), ("rho_beta", 10000), ("tau", 7000)):
            with wf.partition(field_name, ngrid_axis=7) as part:
                assert part.kind == field_name
                assert part.nbasins >= 1
                res = wf.run_iqa(
                    part,
                    method="hf",
                    nuclear_policy="auto",
                    atol=5e-4,
                    max_depth=4,
                    max_points=mp,
                    rule_order=4,
                    duffy_order=6,
                )
                assert res.partition_kind == field_name
                assert res.diagnostics["assembly_residual"] < 1e-12
                assert abs(float(np.sum(res.populations)) - 2.0) < 5e-3
                assert abs(res.totals["e_total_components"] - float(mf.e_tot)) < 8e-3

        with wf.partition("neg_lap_rho", ngrid_axis=7) as vscc_part:
            assert vscc_part.kind == "neg_lap_rho"
            assert vscc_part.nbasins == 2
            res_vscc = wf.run_iqa(
                vscc_part,
                method="hf",
                nuclear_policy="auto",
                atol=1e-3,
                max_depth=4,
                max_points=4000,
                rule_order=4,
                duffy_order=6,
            )
            assert res_vscc.partition_kind == "neg_lap_rho"
            assert res_vscc.diagnostics["assembly_residual"] < 1e-12
            assert abs(res_vscc.populations[0] - res_vscc.populations[1]) < 5e-3
            assert 0.5 < float(np.sum(res_vscc.populations)) < 1.5

        mc = mcscf.CASCI(mf, 2, 2).run()
        with lr.from_pyscf(mol, mc) as wf_cas, wf_cas.partition("aim", ngrid_axis=7) as part:
            res_cas = wf_cas.run_iqa(
                part,
                method="rdm",
                atol=5e-4,
                max_depth=4,
                max_points=10000,
                rule_order=4,
                duffy_order=6,
            )
            assert res_cas.diagnostics["assembly_residual"] < 1e-12
            assert abs(res_cas.totals["e_total_assembled"] - float(mc.e_tot)) < 4e-3

    mol_lih, mf_lih = lih_sto3g_rhf
    with (
        lr.from_pyscf(mol_lih, mf_lih) as wf_lih,
        wf_lih.partition("aim", ngrid_axis=7) as p_aim,
        wf_lih.partition("elf", ngrid_axis=9) as p_elf,
        p_aim & p_elf as p_comb,
    ):
        assert p_comb.kind == "aim+elf"
        pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5], [0.0, 0.0, 3.0]])
        out = p_comb.classify(pts)
        assert np.all(out["basin_ids"] > 0)
        lbls = p_comb.basin_labels(wf_lih.system, out["basin_ids"])
        assert all("∩" in s for s in lbls)
