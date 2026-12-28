"""Reference validation of ELF basin integration, Silvi variance/covariance, and QTAIM∩ELF."""

from __future__ import annotations

import numpy as np
from pyscf import gto, scf

import librsbint as lr


def test_h2o_elf_basin_integration_silvi_and_qtaim_intersection(tmp_path, h2o_631g_rhf):
    """Validate H2O (6-31G) 5 ELF basins: populations, symmetry, Silvi variance, and QTAIM∩ELF."""
    mol, mf = h2o_631g_rhf

    with lr.from_pyscf(mol, mf) as wf:
        elf = lr.integrate_elf(
            wf,
            ngrid_axis=13,
            atol=3e-3,
            max_depth=5,
            max_points=15000,
            rule_order=4,
            duffy_order=4,
            include_iqa=False,
            include_qtaim_intersection=True,
        )

        assert elf.basin_ids.size == 5
        assert elf.synaptic_types.count("core") == 1
        assert elf.synaptic_types.count("protonated") == 2
        assert elf.synaptic_types.count("monosynaptic") == 2

        assert abs(float(np.sum(elf.populations)) - 10.0) < 0.25
        assert elf.diagnostics["unassigned_electrons"] < 2e-2

        oh_pops = [
            elf.populations[i] for i, t in enumerate(elf.synaptic_types) if t == "protonated"
        ]
        lp_pops = [
            elf.populations[i] for i, t in enumerate(elf.synaptic_types) if t == "monosynaptic"
        ]
        core_pop = next(elf.populations[i] for i, t in enumerate(elf.synaptic_types) if t == "core")
        assert elf.metadata["symmetry_used"] is True
        assert abs(oh_pops[0] - oh_pops[1]) < 1e-13
        assert abs(lp_pops[0] - lp_pops[1]) < 1e-13
        assert 1.90 < core_pop < 2.50
        assert 1.2 < oh_pops[0] < 1.9
        assert 2.1 < lp_pops[0] < 2.8

        cov = elf.covariance_matrix
        assert np.max(np.abs(np.sum(cov, axis=1))) < 0.1
        assert np.all(elf.variance > 0.0)
        assert np.all((elf.relative_fluctuation > 0.0) & (elf.relative_fluctuation < 1.0))
        assert np.all(elf.volumes > 0.0)

        assert elf.qtaim_elf_populations is not None
        assert "C(O1)" in elf.qtaim_elf_populations
        tot_inter = sum(sum(d.values()) for d in elf.qtaim_elf_populations.values())
        assert abs(tot_inter - 10.0) < 0.6
        assert elf.to_hdf5(tmp_path / "h2o_elf_results.h5").exists()
        assert "Total N =" in elf.summary_table()


def test_ethylene_elf_eight_basins_and_double_bond():
    """Validate C2H4 (STO-3G) 8 ELF basins including the two banana V(C,C) pi-bond attractors."""
    mol = gto.M(
        atom=(
            "C 0 0 -1.26; C 0 0 1.26; "
            "H 0 1.75 -2.33; H 0 -1.75 -2.33; "
            "H 0 1.75 2.33; H 0 -1.75 2.33"
        ),
        basis="sto-3g",
        unit="Bohr",
        verbose=0,
    )
    mf = scf.RHF(mol).run()

    with lr.from_pyscf(mol, mf) as wf:
        elf = lr.integrate_elf(
            wf,
            ngrid_axis=13,
            atol=4e-3,
            max_depth=5,
            max_points=14500,
            rule_order=4,
            duffy_order=4,
            include_iqa=False,
        )

        assert elf.basin_ids.size == 8
        assert elf.synaptic_types.count("core") == 2
        assert elf.synaptic_types.count("protonated") == 4
        assert elf.synaptic_types.count("disynaptic") == 2
        assert any(lbl.startswith("V(C1,C2)") for lbl in elf.labels)

        cc_pops = [
            elf.populations[i] for i, t in enumerate(elf.synaptic_types) if t == "disynaptic"
        ]
        assert elf.metadata["symmetry_used"] is True
        assert abs(cc_pops[0] - cc_pops[1]) < 1e-13
        assert 3.0 < sum(cc_pops) < 4.3
        assert abs(float(np.sum(elf.populations)) - 16.0) < 0.6
