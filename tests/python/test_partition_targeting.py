"""Fast unit tests for BasinInfo, BasinGroups, PartitionReport, and Results.group/interaction."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

import librsbint as lr
from librsbint import BasinGroups, BasinInfo, PartitionReport, Results


def _sample_report() -> PartitionReport:
    basins = [
        BasinInfo(
            basin_id=1,
            label="C(Fe1)",
            category="core",
            coords_bohr=np.array([0.0, 0.0, 0.0]),
            field_value=0.99,
            nearest_atoms=((0, "Fe1", 0.0), (1, "C2", 3.4)),
            nucleus_index=0,
            population=18.0,
            pop_alpha=9.0,
            pop_beta=9.0,
            kinetic_tau=1200.0,
        ),
        BasinInfo(
            basin_id=2,
            label="V(Fe1,C2)",
            category="disynaptic",
            coords_bohr=np.array([0.0, 0.0, 1.7]),
            field_value=0.85,
            nearest_atoms=((0, "Fe1", 1.7), (1, "C2", 1.7)),
            nucleus_index=None,
            population=2.1,
            pop_alpha=1.05,
            pop_beta=1.05,
            kinetic_tau=1.5,
        ),
        BasinInfo(
            basin_id=3,
            label="C(C2)",
            category="core",
            coords_bohr=np.array([0.0, 0.0, 3.4]),
            field_value=0.98,
            nearest_atoms=((1, "C2", 0.0), (0, "Fe1", 3.4)),
            nucleus_index=1,
            population=2.0,
            pop_alpha=1.0,
            pop_beta=1.0,
            kinetic_tau=32.0,
        ),
        BasinInfo(
            basin_id=4,
            label="V(C2)_1",
            category="monosynaptic",
            coords_bohr=np.array([0.0, 0.5, 4.1]),
            field_value=0.92,
            nearest_atoms=((1, "C2", 0.86),),
            nucleus_index=None,
            population=1.9,
            pop_alpha=0.95,
            pop_beta=0.95,
            kinetic_tau=1.2,
        ),
    ]
    return PartitionReport(
        partition_kind="elf",
        basins=basins,
        atom_to_basin={0: 1, 1: 3},
        unmatched_atoms=[],
        non_nuclear_basins=[2, 4],
        diagnostics={"unassigned_electrons": 1e-7, "tail_electrons": 0.0},
    )


def test_partition_report_selection_tables_and_json(tmp_path: Path) -> None:
    rep = _sample_report()
    assert list(rep.basin_ids) == [1, 2, 3, 4]
    assert rep.basin("V(Fe1,C2)").basin_id == 2
    assert rep.basin(3).label == "C(C2)"
    assert rep.basin(1).coords_angstrom is not None
    c2_ang = rep.basin(2).coords_angstrom
    assert c2_ang is not None
    assert np.allclose(c2_ang, np.array([0.0, 0.0, 1.7 * 0.529177210903]))

    # Multi-criteria selection
    assert rep.select(category="core") == [1, 3]
    assert rep.select(pattern="V(*") == [2, 4]
    assert rep.select(atoms=[0]) == [1]
    assert rep.select(near_atoms=[0]) == [1, 2]
    assert rep.select(ids=[2, 3, 4], labels=["V(Fe1,C2)", "V(C2)_1"]) == [2, 4]
    assert rep.select(predicate=lambda b: (b.population or 0.0) > 2.05) == [1, 2]

    # Table formatting (bohr + angstrom) and JSON serialization
    tbl_bohr = str(rep)
    tbl_ang = rep.summary_table(units="angstrom")
    assert "V(Fe1,C2)" in tbl_bohr and "Non-nuclear basins (2)" in tbl_bohr
    assert "x(A)" in tbl_ang
    rep_path = rep.to_json(tmp_path / "report.json")
    loaded = json.loads(rep_path.read_text(encoding="utf-8"))
    assert loaded["partition_kind"] == "elf"
    assert len(loaded["basins"]) == 4
    rep_reloaded = PartitionReport.from_json(rep_path)
    assert rep_reloaded.partition_kind == rep.partition_kind
    assert rep_reloaded.labels == rep.labels
    assert rep_reloaded.atom_to_basin == rep.atom_to_basin
    assert rep_reloaded.non_nuclear_basins == rep.non_nuclear_basins
    c_orig = rep.basin(2).coords_bohr
    c_reloaded = rep_reloaded.basin(2).coords_bohr
    assert c_orig is not None and c_reloaded is not None
    assert np.allclose(c_reloaded, c_orig)

    # Error handling
    with pytest.raises(KeyError):
        rep.basin("Missing")
    with pytest.raises(KeyError):
        rep.basin(999)
    with pytest.raises(ValueError):
        rep.summary_table(units="pm")
    with pytest.raises(ValueError):
        rep.select(atoms=[9])


def test_basin_groups_make_groups_policies_and_json(tmp_path: Path) -> None:
    rep = _sample_report()

    # Exact named grouping with glob pattern + BasinInfo + explicit int ID
    bg = rep.make_groups(
        {
            "Cores": [rep.basin(1), 3],
            "Valence": ["V(*"],
        }
    )
    assert bg.labels == ["Cores", "Valence"]
    assert bg.n_groups == 2
    assert bg.groups == {"Cores": [1, 3], "Valence": [2, 4]}

    # JSON round-trip
    jpath = bg.to_json(tmp_path / "groups.json")
    bg2 = BasinGroups.from_json(jpath)
    assert bg2.groups == bg.groups
    assert bg2.labels == bg.labels
    assert np.array_equal(bg2.raw_basin_ids, bg.raw_basin_ids)
    assert np.array_equal(bg2.raw_to_group, bg.raw_to_group)

    # Unmapped policies: error vs rest vs individual
    with pytest.raises(ValueError, match="Unmapped basins"):
        rep.make_groups({"MetalCore": ["C(Fe1)"]}, unmapped="error")

    bg_rest = rep.make_groups({"MetalCore": ["C(Fe1)"]}, unmapped="rest", rest_label="Other")
    assert bg_rest.labels == ["MetalCore", "Other"]
    assert bg_rest.groups["Other"] == [2, 3, 4]

    bg_ind = rep.make_groups({"Valence": ["V(*"]}, unmapped="individual")
    assert bg_ind.labels == ["Valence", "C(Fe1)", "C(C2)"]

    # group_by_atoms surfaces non-nuclear basins via unmapped
    with pytest.raises(ValueError, match="Unmapped basins"):
        rep.group_by_atoms({"Fe": [0], "C": [1]}, unmapped="error")
    bg_atoms = rep.group_by_atoms({"Fe": [0], "C": [1]}, unmapped="rest")
    assert bg_atoms.groups == {"Fe": [1], "C": [3], "rest": [2, 4]}

    # Duplicate cross-group assignment & bad inputs rejected
    with pytest.raises(ValueError, match="multiple groups"):
        rep.make_groups({"A": [1, 2], "B": [2, 3, 4]})
    with pytest.raises(ValueError, match="matched no basins"):
        rep.make_groups({"A": ["NO_MATCH*"]})
    with pytest.raises(ValueError, match="Unknown unmapped policy"):
        rep.make_groups({"A": [1]}, unmapped="drop")
    with pytest.raises(ValueError, match="collides"):
        rep.make_groups({"rest": [1]}, unmapped="rest", rest_label="rest")


def test_results_group_interaction_and_hdf5(tmp_path: Path) -> None:
    # Synthetic 3-basin IQA Results obeying exact sum rules
    j_mat = np.array([[10.0, 2.0, 1.0], [2.0, 4.0, 0.5], [1.0, 0.5, 4.0]])
    x_mat = np.array([[-3.0, -0.6, -0.4], [-0.6, -1.2, -0.1], [-0.4, -0.1, -1.2]])
    deloc = np.array([[0.0, 0.8, 0.8], [0.8, 0.0, 0.2], [0.8, 0.2, 0.0]])
    pops = np.array([8.8, 0.6, 0.6])
    loc = pops - 0.5 * np.sum(deloc, axis=1)
    e_self = np.array([-74.5, -0.4, -0.4])
    v_cl = np.array([[0.0, -0.2, -0.2], [-0.2, 0.0, 0.05], [-0.2, 0.05, 0.0]])
    v_xc = x_mat.copy()
    np.fill_diagonal(v_xc, 0.0)
    e_inter = v_cl + v_xc
    e_tot = float(np.sum(e_self) + 0.5 * np.sum(e_inter))

    res = Results(
        method="hf",
        backend="direct",
        nuclear_policy="by_basin",
        all_nuclei_assigned=True,
        basin_ids=np.array([10, 20, 30], dtype=np.int64),
        nucleus_to_basin=np.array([1, 2, 3], dtype=np.int32),
        pop_alpha=0.5 * pops,
        pop_beta=0.5 * pops,
        kinetic_tau=np.array([74.0, 0.5, 0.5]),
        kinetic_lap=np.array([74.0, 0.5, 0.5]),
        v_en=np.zeros((3, 3)),
        v_nn=np.zeros((3, 3)),
        j_matrix=j_mat,
        x_matrix=x_mat,
        loc_idx=loc,
        deloc_matrix=deloc,
        e_self=e_self,
        v_cl=v_cl,
        v_xc=v_xc,
        e_inter=e_inter,
        totals={"e_total_components": e_tot, "e_total_assembled": e_tot},
        diagnostics={
            "assembly_residual": 0.0,
            "unassigned_electrons": 0.0,
            "tail_electrons": 0.0,
        },
        partition_kind="aim",
        basin_labels=["O1", "H2", "H3"],
    )

    frag = res.group({"O": ["O1"], "H_pair": ["H*"]})
    assert frag.basin_labels == ["O", "H_pair"]
    assert np.allclose(frag.populations, [8.8, 1.2])
    assert np.isclose(frag.e_self[0], e_self[0])
    assert np.isclose(frag.e_self[1], e_self[1] + e_self[2] + e_inter[1, 2])
    assert list(frag.nucleus_to_basin) == [1, 2, 2]

    inter = frag.interaction("O", "H_pair")
    assert np.isclose(inter["e_inter"], e_inter[0, 1] + e_inter[0, 2])
    assert np.isclose(inter["v_cl"], v_cl[0, 1] + v_cl[0, 2])
    assert np.isclose(inter["v_xc"], v_xc[0, 1] + v_xc[0, 2])
    assert np.isclose(inter["deloc"], deloc[0, 1] + deloc[0, 2])
    inter_kcal = frag.interaction("O", "H_pair", units="kcal/mol")
    assert np.isclose(inter_kcal["e_inter"], inter["e_inter"] * 627.5094740631)
    assert np.isclose(inter_kcal["deloc"], inter["deloc"])
    inter_kj = frag.interaction("O", "H_pair", units="kj/mol")
    assert np.isclose(inter_kj["e_inter"], inter["e_inter"] * 2625.4996394799)
    inter_ev = frag.interaction("O", "H_pair", units="ev")
    assert np.isclose(inter_ev["e_inter"], inter["e_inter"] * 27.211386245988)
    with pytest.raises(ValueError, match="Unknown energy units"):
        frag.interaction("O", "H_pair", units="erg")

    aud = frag.audit(expected_electrons=10.0)
    assert aud["assembly_residual"] < 1e-12
    assert aud["max_deloc_sum_err"] < 1e-12

    itbl = frag.interaction_table(units="kcal/mol")
    assert "O -- H_pair" in itbl and "kcal/mol" in itbl
    stbl = frag.summary_table(units="kcal/mol")
    assert "kcal/mol" in stbl

    # Partition-agnostic variance, relative_fluctuation, covariance_matrix, delocalization_table
    cov_atom = res.covariance_matrix
    assert np.allclose(np.sum(cov_atom, axis=1), 0.0, atol=1e-12)
    assert np.allclose(res.energy_matrix("covariance"), cov_atom)
    cov_frag = frag.covariance_matrix
    assert np.allclose(np.sum(cov_frag, axis=1), 0.0, atol=1e-12)
    assert np.allclose(frag.variance, frag.populations - frag.loc_idx)
    assert np.allclose(frag.relative_fluctuation, frag.variance / frag.populations)
    dtbl = frag.delocalization_table()
    assert "O -- H_pair" in dtbl and "Cov(A,B)" in dtbl
    dtbl_nocov = frag.delocalization_table(show_covariance=False)
    assert "Cov(A,B)" not in dtbl_nocov

    # HDF5 round-trip (to_hdf5 -> from_hdf5) preserving arrays, labels, diagnostics, metadata
    h5_path = frag.to_hdf5(tmp_path / "frag.h5")
    with h5py.File(h5_path, "r") as f:
        fg_json = f["provenance"].attrs["fragment_groups"]
        assert json.loads(fg_json) == {"O": [10], "H_pair": [20, 30]}

    reloaded = Results.from_hdf5(h5_path)
    assert reloaded.method == frag.method
    assert reloaded.basin_labels == frag.basin_labels
    assert np.allclose(reloaded.e_self, frag.e_self)
    assert np.allclose(reloaded.e_inter, frag.e_inter)
    assert np.allclose(reloaded.j_matrix, frag.j_matrix)
    assert reloaded.metadata["fragment_groups"] == {"O": [10], "H_pair": [20, 30]}
    assert np.isclose(
        reloaded.interaction("O", "H_pair", units="kcal/mol")["e_inter"],
        inter_kcal["e_inter"],
    )
    reloaded_all = reloaded.group({"All": ["O", "H_pair"]})
    assert np.isclose(reloaded_all.e_self[0], e_tot)

    bad_h5 = tmp_path / "empty.h5"
    with h5py.File(bad_h5, "w"):
        pass
    with pytest.raises(ValueError, match="/results"):
        Results.from_hdf5(bad_h5)

    # Also test BasinGroups, int-map, and list-of-lists inputs + error paths
    frag_int = res.group({10: 1, 20: 2, 30: 2})
    assert np.allclose(frag_int.e_self, frag.e_self)
    frag_list = res.group([[10], [20, 30]])
    assert np.allclose(frag_list.e_self, frag.e_self)
    frag_rest = res.group({"O": ["O1"]}, unmapped="rest")
    assert frag_rest.basin_labels == ["O", "rest"]
    frag_ind = res.group({"O": ["O1"]}, unmapped="individual")
    assert frag_ind.basin_labels == ["O", "H2", "H3"]

    with pytest.raises(ValueError):
        frag.interaction("O", "O")
    with pytest.raises(KeyError):
        frag.basin_index("NoSuch")
    with pytest.raises(IndexError):
        frag.basin_index(99)
    with pytest.raises(ValueError, match="Unmapped basins"):
        res.group({"O": ["O1"]}, unmapped="error")
    assert hasattr(lr, "PartitionReport") and hasattr(lr, "BasinGroups")
