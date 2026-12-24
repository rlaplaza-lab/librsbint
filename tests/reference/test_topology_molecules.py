"""M2 molecular topology tests: H2 QTAIM, H2O QTAIM + ELF + QTAIM-ELF intersection."""

import numpy as np
from pyscf import gto, scf

import librsbint


def test_h2_qtaim_topology(tmp_path):
    mol = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", unit="Bohr", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    h5 = tmp_path / "h2.h5"
    librsbint.export_pyscf_state(mol, mf, h5)

    with (
        librsbint.System.from_hdf5(h5) as sys,
        librsbint.GaussianBasis.from_hdf5(h5) as bas,
        librsbint.ElectronicState.from_hdf5(h5) as st,
        librsbint.Partition.qtaim(sys, bas, st, ngrid_axis=9) as qtaim,
    ):
        assert qtaim.nbasins == 2
        attr = qtaim.attractors()
        # In STO-3G H2, smooth Gaussian overlap pulls density maxima slightly inward (~0.08 bohr)
        assert np.allclose(attr["coords"][0, :2], [0.0, 0.0], atol=1e-6)
        assert np.allclose(attr["coords"][1, :2], [0.0, 0.0], atol=1e-6)
        assert np.isclose(attr["coords"][0, 2], -attr["coords"][1, 2], atol=1e-6)
        assert abs(attr["coords"][0, 2] - (-0.7)) < 0.1
        # Verify exact stationary point grad(rho) == 0 at discovered attractors
        fld_at = st.eval_fields(bas, attr["coords"], grad=True)
        assert np.max(np.abs(fld_at["grad_rho"])) < 1e-6

        pts = np.array([[0.2, 0.1, -0.5], [-0.2, 0.3, 0.5], [0.0, 0.0, 0.0]], dtype=np.float64)
        res = qtaim.classify(pts)
        assert res["statuses"][0] == 0 and res["basin_ids"][0] == 1
        assert res["statuses"][1] == 0 and res["basin_ids"][1] == 2
        # Exact bond critical point at origin must be flagged AMBIGUOUS (status == 2)
        assert res["statuses"][2] == 2


def test_h2o_qtaim_and_elf_intersection(tmp_path):
    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        unit="Bohr",
        basis="sto-3g",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    h5 = tmp_path / "h2o.h5"
    librsbint.export_pyscf_state(mol, mf, h5)

    with (
        librsbint.System.from_hdf5(h5) as sys,
        librsbint.GaussianBasis.from_hdf5(h5) as bas,
        librsbint.ElectronicState.from_hdf5(h5) as st,
        librsbint.Partition.qtaim(sys, bas, st, ngrid_axis=9) as qtaim,
        librsbint.Partition.elf(sys, bas, st, ngrid_axis=11) as elf,
        librsbint.Partition.intersection(qtaim, elf, common_refinement=True) as inter,
    ):
        assert qtaim.nbasins == 3
        # ELF on H2O discovers O core + protonated O-H bonds + lone pairs (>= 3 basins)
        assert elf.nbasins >= 3

        # Query points near O nucleus and both H atoms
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
