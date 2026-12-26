"""M2 molecular topology tests: H2 QTAIM, H2O QTAIM + ELF + QTAIM-ELF intersection."""

from __future__ import annotations

import numpy as np

import librsbint as lr


def test_h2_qtaim_topology(h2_sto3g_rhf):
    mol, mf = h2_sto3g_rhf

    with lr.from_pyscf(mol, mf) as wf, wf.partition("aim", ngrid_axis=9) as qtaim:
        assert qtaim.nbasins == 2
        attr = qtaim.attractors()
        assert np.allclose(attr["coords"][0, :2], [0.0, 0.0], atol=1e-6)
        assert np.allclose(attr["coords"][1, :2], [0.0, 0.0], atol=1e-6)
        assert np.isclose(attr["coords"][0, 2], -attr["coords"][1, 2], atol=1e-6)
        assert abs(attr["coords"][0, 2] - (-0.7)) < 0.1
        fld_at = wf.state.eval_fields(wf.basis, attr["coords"], grad=True)
        assert np.max(np.abs(fld_at["grad_rho"])) < 1e-6

        pts = np.array([[0.2, 0.1, -0.5], [-0.2, 0.3, 0.5], [0.0, 0.0, 0.0]], dtype=np.float64)
        res = qtaim.classify(pts)
        assert res["statuses"][0] == 0 and res["basin_ids"][0] == 1
        assert res["statuses"][1] == 0 and res["basin_ids"][1] == 2
        assert res["statuses"][2] == 2


def test_h2o_qtaim_and_elf_intersection(h2o_sto3g_rhf):
    mol, mf = h2o_sto3g_rhf

    with (
        lr.from_pyscf(mol, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as qtaim,
        wf.partition("elf", ngrid_axis=11) as elf,
        lr.Partition.intersection(qtaim, elf, common_refinement=True) as inter,
    ):
        assert qtaim.nbasins == 3
        assert elf.nbasins >= 3

        pts = np.array(
            [[0.0, 0.0, 0.05], [0.0, 1.35, 1.05], [0.0, -1.35, 1.05]],
            dtype=np.float64,
        )
        q_res = qtaim.classify(pts)
        assert np.all(q_res["statuses"] == 0)
        assert len(set(q_res["basin_ids"].tolist())) == 3

        i_res = inter.classify(pts)
        assert np.all(i_res["statuses"] == 0)
        assert np.all(i_res["basin_ids"] > 0)
