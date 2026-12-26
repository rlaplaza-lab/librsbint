"""PySCF integration tests for two-stage partition inspection and targeted fragment IQA.

Covers:
  1. AIM inspection (with & without 1e grid) -> group_by_atoms / JSON round-trip ->
     upfront named fragment HF-IQA vs post-hoc Results.group(...) parity.
  2. Non-atomic ELF inspection (core, protonated, monosynaptic lone pairs) ->
     targeted HF-IQA on selected valence/lone-pair basins with unmapped="rest".
  3. AIM ∩ ELF (aim+elf) composite basin enumeration via part.describe(wf, grid=grid).
  4. Post-hoc Results.group(...) on atomic-scaled Francisco (2016) DFT-IQA.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pyscf import dft, gto, scf

import librsbint as lr


def _backend() -> str:
    return "fmm" if lr.features()["fmm3d"] else "direct"


def test_aim_inspect_target_and_posthoc_group_parity(tmp_path: Path) -> None:
    """AIM describe -> group_by_atoms / named basin_groups matches post-hoc Results.group."""
    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        basis="sto-3g",
        unit="Bohr",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    be = _backend()

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, atol=3e-3, max_depth=4, max_points=8000, rule_order=3) as grid,
    ):
        rep_fast = wf.describe_partition(part)
        assert len(rep_fast.basins) == 3
        assert rep_fast.unmatched_atoms == []
        assert rep_fast.non_nuclear_basins == []
        assert "O1" in rep_fast.summary_table()

        rep_1e = part.describe(wf, grid=grid)
        assert all(b.population is not None for b in rep_1e.basins)
        assert "Total N =" in rep_1e.summary_table(units="angstrom")

        # Group by 0-based atom indices & verify JSON round-trip (two-job HPC workflow)
        groups = rep_1e.group_by_atoms({"O_frag": [0], "H2_frag": [1, 2]})
        g_path = groups.to_json(tmp_path / "aim_groups.json")
        groups_loaded = lr.BasinGroups.from_json(g_path)

        res_atom = wf.run_iqa(
            part,
            grid=grid,
            method="hf",
            backend=be,
            localize_mos=False,
            eps_screen=0.0,
            eps_fmm=1e-7,
        )
        # Fast partition-agnostic 1e + delocalization/covariance on AIM (no 2e IQA)
        aim_basins = wf.integrate_basins(part, grid=grid)
        assert aim_basins.partition_kind == "aim"
        assert np.allclose(aim_basins.loc_idx, res_atom.loc_idx, atol=1e-12)
        assert np.allclose(aim_basins.deloc_matrix, res_atom.deloc_matrix, atol=1e-12)
        assert np.allclose(aim_basins.covariance_matrix, res_atom.covariance_matrix, atol=1e-12)
        assert "O1" in aim_basins.summary_table()
        assert "Cov(A,B)" in aim_basins.delocalization_table()
        aim_basins.to_hdf5(tmp_path / "aim_basins.h5")
        res_upfront = wf.run_iqa(
            part,
            grid=grid,
            method="hf",
            backend=be,
            localize_mos=False,
            eps_screen=0.0,
            eps_fmm=1e-7,
            basin_groups=groups_loaded,
        )
        res_named = wf.run_iqa(
            part,
            grid=grid,
            method="hf",
            backend=be,
            localize_mos=False,
            eps_screen=0.0,
            eps_fmm=1e-7,
            basin_groups={"O_frag": ["O1"]},
            unmapped_basins="rest",
        )
        # Missing basin fails fast when unmapped_basins="error" (default)
        with pytest.raises(ValueError, match="Unmapped basins"):
            wf.run_iqa(part, grid=grid, method="hf", backend=be, basin_groups={"O_frag": ["O1"]})

    res_post = res_atom.group({"O_frag": ["O1"], "H2_frag": ["H*"]})
    assert res_upfront.basin_labels == ["O_frag", "H2_frag"]
    assert res_named.basin_labels == ["O_frag", "rest"]
    assert np.allclose(res_upfront.e_self, res_post.e_self, atol=5e-7)
    assert np.allclose(res_upfront.e_inter, res_post.e_inter, atol=5e-7)
    assert np.allclose(res_named.e_self, res_upfront.e_self, atol=1e-12)
    assert res_upfront.diagnostics["assembly_residual"] < 1e-12
    assert np.allclose(res_post.loc_idx, res_upfront.loc_idx, atol=1e-10)
    assert np.allclose(res_post.deloc_matrix, res_upfront.deloc_matrix, atol=1e-10)
    assert (
        res_post.audit(expected_electrons=10.0)["max_deloc_sum_err"]
        <= res_atom.audit(expected_electrons=10.0)["max_deloc_sum_err"] + 1e-10
    )

    inter_u = res_upfront.interaction("O_frag", "H2_frag")
    inter_p = res_post.interaction("O_frag", "H2_frag")
    assert abs(inter_u["e_inter"] - inter_p["e_inter"]) < 5e-7
    assert "O_frag -- H2_frag" in res_upfront.interaction_table()

    # HDF5 export with fragment_groups metadata
    res_upfront.to_hdf5(tmp_path / "aim_frag_results.h5")


def test_elf_non_atomic_inspect_and_targeted_iqa() -> None:
    """ELF partition has non-nuclear valence basins; inspect and target them cleanly."""
    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        basis="sto-3g",
        unit="Bohr",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    be = _backend()

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("elf", ngrid_axis=11) as elf_part,
        wf.grid(elf_part, atol=4e-3, max_depth=4, max_points=8000, rule_order=3) as grid,
    ):
        rep = elf_part.describe(wf, grid=grid)
        assert len(rep.basins) >= 4
        assert len(rep.non_nuclear_basins) >= 1
        assert "Non-nuclear basins" in rep.summary_table()

        valence_bids = rep.select(category=["monosynaptic", "protonated"])
        assert len(valence_bids) >= 2
        groups = rep.make_groups({"Valence": valence_bids}, unmapped="rest")
        res = wf.run_iqa(
            elf_part,
            grid=grid,
            method="hf",
            backend=be,
            localize_mos=False,
            eps_screen=0.0,
            eps_fmm=1e-7,
            nuclear_policy="separate",
            basin_groups=groups,
        )

    assert res.basin_labels == ["Valence", "rest"]
    assert res.diagnostics["unassigned_electrons"] < 1e-4
    rep_tot_n = sum(b.population for b in rep.basins if b.population is not None)
    assert abs(float(np.sum(res.populations)) - rep_tot_n) < 1e-10
    assert "Valence -- rest" in res.interaction_table()


def test_aim_elf_describe_and_posthoc_dft_group() -> None:
    """aim+elf describe requires grid/include_1e and enumerates composite intersection basins."""
    mol = gto.M(atom="Li 0 0 0; H 0 0 3.0", basis="sto-3g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run()

    with lr.from_pyscf(mol, mf) as wf, wf.partition("aim+elf", ngrid_axis=9) as comb:
        with pytest.raises(ValueError, match="no standalone attractors"):
            comb.describe(wf)
        rep = comb.describe(wf, include_1e=True, atol=4e-3, max_depth=4, max_points=6000)
        assert len(rep.basins) >= 3
        assert any("∩" in b.label for b in rep.basins)
        assert all(b.category == "intersection" for b in rep.basins)
        assert "∩" in rep.summary_table()

    if lr.features()["libxc"]:
        mf_ks = dft.RKS(mol)
        mf_ks.xc = "pbe0"
        mf_ks.kernel()
        with (
            lr.from_pyscf(mol, mf_ks) as wf_ks,
            wf_ks.partition("aim", ngrid_axis=9) as aim,
        ):
            # Test method="dft" alias, backend="auto", quality="coarse" preset, max_basins guard
            with pytest.raises(ValueError, match="exceeding max_basins=1"):
                wf_ks.run_iqa(
                    aim,
                    method="dft",
                    functional="pbe0",
                    quality="coarse",
                    max_points=4000,
                    max_basins=1,
                )
            res_dft = wf_ks.run_iqa(
                aim,
                method="dft",
                functional="pbe0",
                quality="coarse",
                max_points=4000,
            )
            assert res_dft.backend == _backend()
            grouped = res_dft.group({"LiH_all": ["Li1", "H2"]})
            assert grouped.basin_labels == ["LiH_all"]
            assert grouped.diagnostics["assembly_residual"] < 1e-12
            assert abs(grouped.e_self[0] - res_dft.totals["e_total_assembled"]) < 1e-12
