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
    with pytest.raises(ValueError, match="at least one group"):
        res.group([])
    assert hasattr(lr, "PartitionReport") and hasattr(lr, "BasinGroups")


def test_results_utf8_hdf5_coarsen_rdm_audit_and_ven_vnn_grouping(tmp_path: Path) -> None:
    # Composite aim+elf IDs: (q << 31) | e for (1,1), (1,2), (2,2)
    cids = np.array([(1 << 31) | 1, (1 << 31) | 2, (2 << 31) | 2], dtype=np.int64)
    v_en = np.array([[-10.0, -2.0], [-5.0, -3.0], [-1.0, -4.0]])
    v_nn = np.array([[0.0, 1.5], [1.5, 0.0]])
    j_mat = np.array([[6.0, 1.0, 0.5], [1.0, 4.0, 0.4], [0.5, 0.4, 3.0]])
    x_mat = np.array([[-2.0, -0.3, -0.1], [-0.3, -1.5, -0.2], [-0.1, -0.2, -1.0]])
    pops = np.array([2.0, 3.0, 1.0])
    e_self = np.array([-8.0, -4.0, -3.5])
    v_cl = np.array([[0.0, 0.2, -0.4], [0.2, 0.0, -0.1], [-0.4, -0.1, 0.0]])
    v_xc = x_mat.copy()
    np.fill_diagonal(v_xc, 0.0)
    e_inter = v_cl + v_xc
    e_tot = float(np.sum(e_self) + 0.5 * np.sum(e_inter))
    utf8_labels = ["O1 ∩ C(O1)", "O1 ∩ V(O1,H2)", "H2 ∩ V(O1,H2)"]

    res = Results(
        method="hf",
        backend="direct",
        nuclear_policy="by_basin",
        all_nuclei_assigned=True,
        basin_ids=cids,
        nucleus_to_basin=np.array([1, 3], dtype=np.int32),
        pop_alpha=0.5 * pops,
        pop_beta=0.5 * pops,
        kinetic_tau=np.array([4.0, 2.0, 1.0]),
        kinetic_lap=np.array([4.0, 2.0, 1.0]),
        v_en=v_en,
        v_nn=v_nn,
        j_matrix=j_mat,
        x_matrix=x_mat,
        loc_idx=np.array([1.8, 2.5, 0.8]),
        deloc_matrix=np.array([[0.0, 0.3, 0.1], [0.3, 0.0, 0.3], [0.1, 0.3, 0.0]]),
        e_self=e_self,
        v_cl=v_cl,
        v_xc=v_xc,
        e_inter=e_inter,
        totals={"e_total_components": e_tot, "e_total_assembled": e_tot},
        diagnostics={
            "assembly_residual": 0.0,
            "unassigned_electrons": 0.0,
            "tail_electrons": 0.0,
            "nq": 100.0,
        },
        partition_kind="aim+elf",
        basin_labels=utf8_labels,
    )

    # UTF-8 round-trip preserves ∩ labels and exact diagnostics keys (no leaked audit keys)
    h5 = res.to_hdf5(tmp_path / "utf8_res.h5")
    reloaded = Results.from_hdf5(h5)
    assert reloaded.basin_labels == utf8_labels
    assert set(reloaded.diagnostics) == {
        "assembly_residual",
        "unassigned_electrons",
        "tail_electrons",
        "nq",
    }

    # Vectorized coarsen onto aim & elf axes
    c_aim = res.coarsen("aim")
    c_elf = res.coarsen("elf")
    assert list(c_aim["basin_ids"]) == [1, 2]
    assert list(c_elf["basin_ids"]) == [1, 2]
    assert np.allclose(c_aim["populations"], [5.0, 1.0])
    assert np.allclose(c_elf["populations"], [2.0, 4.0])
    assert np.isclose(np.sum(c_aim["j_matrix"]), np.sum(j_mat))
    assert np.isclose(np.sum(c_elf["x_matrix"]), np.sum(x_mat))

    # Grouping preserves non-zero v_en and v_nn sums
    grp = res.group({"G1": [int(cids[0]), int(cids[1])], "G2": [int(cids[2])]})
    assert np.allclose(grp.v_en, np.array([[-15.0, -5.0], [-1.0, -4.0]]))
    assert np.allclose(grp.v_nn, v_nn)

    # RDM audit enforces the exact correlated localization/delocalization sum rule
    res_rdm = Results(
        method="rdm",
        backend="direct",
        nuclear_policy="by_basin",
        all_nuclei_assigned=True,
        basin_ids=np.array([1, 2], dtype=np.int64),
        nucleus_to_basin=np.array([1, 2], dtype=np.int32),
        pop_alpha=np.array([0.5, 0.5]),
        pop_beta=np.array([0.5, 0.5]),
        kinetic_tau=np.array([0.5, 0.5]),
        kinetic_lap=np.array([0.5, 0.5]),
        v_en=np.zeros((2, 2)),
        v_nn=np.zeros((2, 2)),
        j_matrix=np.eye(2),
        x_matrix=np.zeros((2, 2)),
        loc_idx=np.array([0.6, 0.6]),
        deloc_matrix=np.array([[0.0, 0.8], [0.8, 0.0]]),
        e_self=np.array([-0.5, -0.5]),
        v_cl=np.zeros((2, 2)),
        v_xc=np.zeros((2, 2)),
        e_inter=np.zeros((2, 2)),
        totals={"e_total_components": -1.0, "e_total_assembled": -1.0},
        diagnostics={
            "assembly_residual": 0.0,
            "unassigned_electrons": 0.0,
            "tail_electrons": 0.0,
        },
    )
    assert res_rdm.audit(expected_electrons=2.0)["max_deloc_sum_err"] < 1e-12

    # BasinResults and ELFResults UTF-8 HDF5 round-trip
    br = lr.BasinResults(
        partition_kind="aim+elf",
        basin_ids=cids[:2],
        labels=utf8_labels[:2],
        pop_alpha=np.array([1.0, 1.5]),
        pop_beta=np.array([1.0, 1.5]),
        volumes=np.array([1.0, 2.0]),
        kinetic_tau=np.array([1.0, 2.0]),
        kinetic_lap=np.array([1.0, 2.0]),
        v_en=np.zeros((2, 2)),
        dipoles=np.zeros((2, 3)),
        loc_idx=np.array([1.8, 2.8]),
        deloc_matrix=np.array([[0.0, 0.4], [0.4, 0.0]]),
        diagnostics={"unassigned_electrons": 0.0, "tail_electrons": 0.0, "nq": 10.0},
    )
    br_h5 = br.to_hdf5(tmp_path / "br_utf8.h5")
    with h5py.File(br_h5, "r") as f:
        assert [
            s.decode() if isinstance(s, bytes) else s for s in f["basin_results/labels"][:]
        ] == (utf8_labels[:2])

    er = lr.ELFResults(
        basin_ids=np.array([1, 2], dtype=np.int64),
        labels=["C(O1)", "V(O1,H2) ∩ O1"],
        synaptic_types=["core", "protonated"],
        attractor_coords=np.zeros((2, 3)),
        attractor_values=np.array([0.99, 0.85]),
        pop_alpha=np.array([1.0, 1.0]),
        pop_beta=np.array([1.0, 1.0]),
        volumes=np.array([1.0, 2.0]),
        kinetic_tau=np.array([1.0, 1.0]),
        kinetic_lap=np.array([1.0, 1.0]),
        v_en=np.zeros((2, 2)),
        dipoles=np.zeros((2, 3)),
        loc_idx=np.array([1.9, 1.9]),
        deloc_matrix=np.array([[0.0, 0.2], [0.2, 0.0]]),
        diagnostics={"unassigned_electrons": 0.0, "tail_electrons": 0.0, "nq": 10.0},
    )
    er_h5 = er.to_hdf5(tmp_path / "er_utf8.h5")
    with h5py.File(er_h5, "r") as f:
        assert [s.decode() if isinstance(s, bytes) else s for s in f["elf_results/labels"][:]] == (
            er.labels
        )


def test_pure_numpy_adapter_and_elf_regressions(tmp_path: Path) -> None:
    from librsbint.adapters._conventions import shell_ao_transform_to_pyscf
    from librsbint.adapters._overlap import recover_natural_orbitals
    from librsbint.elf import classify_elf_basins

    # 1. Rank-deficient overlap matrix in recover_natural_orbitals -> exact C^T S C == I
    s_mat = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    c_true = np.array([[0.5], [0.5], [0.0]])
    dm = c_true @ c_true.T
    c_rec, occ, is_idemp, max_err = recover_natural_orbitals(s_mat, dm)
    assert is_idemp and max_err < 1e-12
    assert c_rec.shape == (3, 2)
    assert np.allclose(c_rec.T @ s_mat @ c_rec, np.eye(2), atol=1e-12)
    assert np.allclose(c_rec @ np.diag(occ) @ c_rec.T, dm, atol=1e-12)

    # 2. Convention and angular momentum validation
    with pytest.raises(ValueError, match="Unknown"):
        shell_ao_transform_to_pyscf(1, is_spherical=True, convention="unknown_code")
    with pytest.raises(ValueError, match="Unsupported"):
        shell_ao_transform_to_pyscf(5, is_spherical=True, convention="gaussian")

    # 3. WFN parser: coords <= -10.0 bohr, ROHF occupations, footer ENERGY not overwriting TOTAL
    s12 = float(np.exp(-0.5 * 1.4**2))  # overlap of two alpha=1.0 s-GTOs separated by 1.4 bohr
    c_sym = 1.0 / np.sqrt(2.0 * (1.0 + s12))
    c_anti = 1.0 / np.sqrt(2.0 * (1.0 - s12))
    n0 = (2.0 / np.pi) ** 0.75
    w_sym, w_anti = c_sym * n0, c_anti * n0
    wfn_text = "\n".join(
        [
            "H2+ ROHF negative coords",
            "GAUSSIAN             2 MOL ORBITALS      2 PRIMITIVES        2 NUCLEI",
            "  H    1    (CENTRE  1) -12.34567890-10.12345678 -0.70000000  CHARGE =  1.0",
            "  H    2    (CENTRE  2) -12.34567890-10.12345678  0.70000000  CHARGE =  1.0",
            "CENTRE ASSIGNMENTS    1  2",
            "TYPE ASSIGNMENTS      1  1",
            "EXPONENTS  1.0000000D+00 1.0000000D+00",
            "MO    1     MO 0.0        OCC NO =  2.0000000  ORB. ENERGY = -0.5000000",
            f" {w_sym:15.8E} {w_sym:15.8E}".replace("E", "D"),
            "MO    2     MO 0.0        OCC NO =  1.0000000  ORB. ENERGY = -0.1000000",
            f" {w_anti:15.8E}{-w_anti:15.8E}".replace("E", "D"),
            "END DATA",
            "TOTAL ENERGY = -1.234567890000 THE VIRIAL(-V/T)= 2.00000000",
            "CORRELATION ENERGY = -0.050000000000",
        ]
    )
    wfn_path = tmp_path / "neg_rohf.wfn"
    wfn_path.write_text(wfn_text + "\n", encoding="utf-8")
    wfn_data = lr.read_wfn(wfn_path)
    assert np.allclose(wfn_data["system"]["coords_bohr"][0], [-12.3456789, -10.12345678, -0.7])
    assert wfn_data["electronic"]["is_restricted"] is False
    assert np.isclose(wfn_data["electronic"]["n_alpha"], 2.0)
    assert np.isclose(wfn_data["electronic"]["n_beta"], 1.0)
    assert np.isclose(wfn_data["system"]["reference_e_total"], -1.23456789)

    # 4. write_fchk + read_fchk round-trip from norm_mode=1 (uncontracted raw_unit) basis
    fchk_path = lr.write_fchk(tmp_path / "raw_unit.fchk", wfn_data)
    pts = np.array([[-12.3456789, -10.12345678, 0.0], [-12.0, -10.0, 0.3]])
    with lr.from_wfn(wfn_path) as wf_wfn, lr.from_fchk(fchk_path) as wf_fchk:
        f_wfn = wf_wfn.state.eval_fields(wf_wfn.basis, pts)
        f_fchk = wf_fchk.state.eval_fields(wf_fchk.basis, pts)
        assert np.allclose(f_fchk["rho"], f_wfn["rho"], atol=1e-7)
        assert np.allclose(f_fchk["rho_alpha"], f_wfn["rho_alpha"], atol=1e-7)
        assert np.allclose(f_fchk["rho_beta"], f_wfn["rho_beta"], atol=1e-7)

    # 5. Molden parser: ROHF, spaces around '=', [5d7f9g], and unsupported h-shell rejection
    molden_text = "\n".join(
        [
            "[Molden Format]",
            "[Atoms] AU",
            "H 1 1 0.0 0.0 -0.7",
            "H 2 1 0.0 0.0  0.7",
            "[GTO]",
            "1 0",
            "s 1 1.0",
            "1.0 1.0",
            "",
            "2 0",
            "s 1 1.0",
            "1.0 1.0",
            "",
            "[5d7f9g]",
            "[MO]",
            "Ene = -0.5",
            "Spin = Alpha",
            "Occup = 2.0",
            f"1 {c_sym:.12f}",
            f"2 {c_sym:.12f}",
            "Ene = -0.1",
            "Spin = Alpha",
            "Occup = 1.0",
            f"1 {c_anti:.12f}",
            f"2 {-c_anti:.12f}",
        ]
    )
    mld_path = tmp_path / "rohf.molden"
    mld_path.write_text(molden_text + "\n", encoding="utf-8")
    mld_data = lr.read_molden(mld_path)
    assert mld_data["electronic"]["is_restricted"] is False
    assert np.isclose(mld_data["electronic"]["n_alpha"], 2.0)
    assert np.isclose(mld_data["electronic"]["n_beta"], 1.0)

    bad_mld = tmp_path / "hshell.molden"
    bad_mld.write_text(molden_text.replace("s 1 1.0", "h 1 1.0", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported Molden shell"):
        lr.read_molden(bad_mld)

    # 6. ELF basin classification: canonical V(H1,H2) and distant-H V(H1)
    with lr.System(np.array([1, 1], dtype=np.int32), np.array([[0, 0, 0], [0, 0, 1.4]])) as sys_h2:
        lbls, types = classify_elf_basins(
            sys_h2, {"coords": np.array([[0.0, 0.0, 0.72], [0.0, 0.0, 10.0]])}
        )
        assert lbls[0] == "V(H1,H2)" and types[0] == "protonated"
    with lr.System(
        np.array([1, 1], dtype=np.int32), np.array([[0, 0, 0], [0, 0, 20.0]])
    ) as sys_far:
        lbls_far, types_far = classify_elf_basins(sys_far, {"coords": np.array([[0.0, 0.0, 0.1]])})
        assert lbls_far == ["V(H1)"] and types_far == ["protonated"]
