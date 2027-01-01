"""PySCF-PBC reference oracle tests: 3D solids, skewed cells, 2D slabs, k-meshes, and Bloch DI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf.pbc import dft as pbc_dft  # noqa: E402
from pyscf.pbc import gto as pbc_gto  # noqa: E402
from pyscf.pbc import scf as pbc_scf  # noqa: E402

import librsbint  # noqa: E402


def _pyscf_eval_density_fields(cell, mf, coords: np.ndarray) -> dict[str, np.ndarray]:
    """Evaluate exact periodic rho, grad_rho, lap_rho, tau via PySCF-PBC numint."""
    is_kscf = hasattr(mf, "kpts") and type(mf).__name__.upper().startswith("K")
    ni = pbc_dft.numint.KNumInt() if is_kscf else pbc_dft.numint.NumInt()
    dm = mf.make_rdm1()
    if is_kscf:
        kpts = np.asarray(mf.kpts, dtype=np.float64)
        ao_k = ni.eval_ao(cell, coords, kpts=kpts, deriv=2)
        out = ni.eval_rho(cell, ao_k, dm, xctype="MGGA", hermi=1)
    else:
        kpt = np.asarray(mf.kpt, dtype=np.float64)
        ao = ni.eval_ao(cell, coords, kpt=kpt, deriv=2)
        out = ni.eval_rho(cell, ao, dm, xctype="MGGA", hermi=1)
    return {
        "rho": np.asarray(out[0], dtype=np.float64),
        "grad_rho": np.asarray(out[1:4].T, dtype=np.float64),
        "lap_rho": np.asarray(out[4], dtype=np.float64),
        "tau": np.asarray(out[5], dtype=np.float64),
    }


def test_pbc_3d_h2_kmesh_fields_topology_1e_and_bloch_di(tmp_path: Path) -> None:
    """3D H2 crystal (2x1x1 k-mesh): fields, Morse audit, 1e conservation, Bloch DI, and HDF5."""
    cell = pbc_gto.M(
        atom="H 2.3 3.0 3.0; H 3.7 3.0 3.0",
        a=np.diag([6.0, 6.0, 6.0]),
        unit="B",
        basis="sto-3g",
        verbose=0,
    )
    kpts = cell.make_kpts([2, 1, 1])
    mf = pbc_scf.KRHF(cell, kpts).run()
    assert mf.converged

    rng = np.random.default_rng(42)
    pts = rng.uniform(0.0, 6.0, size=(32, 3))
    ref = _pyscf_eval_density_fields(cell, mf, pts)

    with librsbint.load(cell, mf) as wf:
        got = wf.eval_fields(pts, grad=True, tau=True, lap=True, elf=True)
        np.testing.assert_allclose(got["rho"], ref["rho"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(got["grad_rho"], ref["grad_rho"], atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(got["tau"], ref["tau"], atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(got["lap_rho"], ref["lap_rho"], atol=1e-7, rtol=1e-7)

        # Periodic QTAIM topology & Morse audit (chi = 0)
        with wf.partition("aim", ngrid_axis=9) as part:
            assert part.nbasins == 2
            cpr = part.critical_points()
            assert cpr.n_attractors == 2
            assert cpr.poincare_hopf_satisfied, cpr.summary()

            with wf.grid(part, quality="coarse", max_depth=4, max_points=15_000) as qgrid:
                r1 = wf.integrate_1e(qgrid, part)
                pops = r1["populations"]
                assert pops.shape == (2,)
                assert float(np.sum(pops)) == pytest.approx(2.0, abs=2e-3)
                assert float(pops[0]) == pytest.approx(1.0, abs=2e-3)
                assert float(pops[1]) == pytest.approx(1.0, abs=2e-3)

                # Kinetic energy vs PySCF-PBC T = sum_k w_k Tr(D_k T_k)
                t_k = cell.pbc_intor("int1e_kin", kpts=kpts)
                dm_k = mf.make_rdm1()
                t_ref = float(
                    np.mean(
                        [np.real(np.einsum("ij,ji->", dm_k[i], t_k[i])) for i in range(len(kpts))]
                    )
                )
                assert float(np.sum(r1["kinetic_tau"])) == pytest.approx(t_ref, abs=5e-3)
                assert float(np.sum(r1["kinetic_lap"])) == pytest.approx(t_ref, abs=5e-3)

                # Complex Bloch localization/delocalization sum rule
                bdi = wf.bloch_delocalization(qgrid, part, r_max=14.0)
                res = bdi.sum_rule_residuals(pops)
                assert np.max(np.abs(res)) < 2e-3, f"Bloch DI sum rule residual: {res}"
                # H2 covalent bond has lambda ~ 0.5, delta(H1, H2) ~ 1.0
                assert float(bdi.loc_idx[0]) == pytest.approx(0.5, abs=0.05)

        # HDF5 v0.2 round-trip check
        h5_path = tmp_path / "h2_pbc.h5"
        wf.to_hdf5(h5_path)
        with librsbint.load(h5_path) as wf2:
            got2 = wf2.eval_fields(pts[:8])
            np.testing.assert_allclose(got2["rho"], got["rho"][:8], atol=1e-12)


def test_pbc_bloch_kmesh_equals_supercell_gamma() -> None:
    """Exact Bloch-Supercell equivalence: 1x1x1 cell [2,1,1] k-mesh == 2x1x1 supercell at Gamma."""
    L = 5.5
    cell_uc = pbc_gto.M(
        atom="H 2.05 2.75 2.75; H 3.45 2.75 2.75",
        a=np.diag([L, L, L]),
        unit="B",
        basis="sto-3g",
        verbose=0,
    )
    kpts = cell_uc.make_kpts([2, 1, 1])
    mf_uc = pbc_scf.KRHF(cell_uc, kpts).run()
    assert mf_uc.converged

    cell_sc = pbc_gto.M(
        atom=f"H 2.05 2.75 2.75; H 3.45 2.75 2.75; H {2.05 + L} 2.75 2.75; H {3.45 + L} 2.75 2.75",
        a=np.diag([2.0 * L, L, L]),
        unit="B",
        basis="sto-3g",
        verbose=0,
    )
    mf_sc = pbc_scf.RHF(cell_sc).run()
    assert mf_sc.converged

    with (
        librsbint.from_pyscf_pbc(cell_uc, mf_uc) as wf_uc,
        librsbint.from_pyscf_pbc(cell_sc, mf_sc) as wf_sc,
        wf_uc.partition("aim", ngrid_axis=9) as p_uc,
        wf_sc.partition("aim", ngrid_axis=11) as p_sc,
        wf_uc.grid(p_uc, quality="coarse", max_depth=4, max_points=12_000) as g_uc,
        wf_sc.grid(p_sc, quality="coarse", max_depth=4, max_points=20_000) as g_sc,
    ):
        di_uc = wf_uc.bloch_delocalization(g_uc, p_uc, r_max=12.0)
        di_sc = wf_sc.bloch_delocalization(g_sc, p_sc, r_max=12.0)

        assert float(np.mean(di_uc.loc_idx)) == pytest.approx(
            float(np.mean(di_sc.loc_idx)), abs=5e-3
        )
        # Nearest intramolecular H-H delocalization matches supercell H-H delocalization
        t0_idx = int(np.where(np.all(di_uc.t_int == 0, axis=1))[0][0])
        d_intra_uc = float(di_uc.deloc_t[t0_idx, 0, 1])
        t0_sc = int(np.where(np.all(di_sc.t_int == 0, axis=1))[0][0])
        d_intra_sc = float(np.max(di_sc.deloc_t[t0_sc] - np.diag(np.diag(di_sc.deloc_t[t0_sc]))))
        assert d_intra_uc == pytest.approx(d_intra_sc, abs=5e-3)


def test_pbc_skewed_hexagonal_cell_fields_and_conservation() -> None:
    """Skewed 120-deg hexagonal cell: pointwise density vs PySCF-PBC and electron conservation."""
    a_hex = np.array(
        [
            [6.0, 0.0, 0.0],
            [-3.0, 3.0 * np.sqrt(3.0), 0.0],
            [0.0, 0.0, 6.0],
        ],
        dtype=np.float64,
    )
    cell = pbc_gto.M(
        atom="He 1.5 1.5 3.0",
        a=a_hex,
        unit="B",
        basis="sto-3g",
        verbose=0,
    )
    mf = pbc_scf.RHF(cell).run()
    assert mf.converged

    frac = np.random.default_rng(7).uniform(0.0, 1.0, size=(24, 3))
    pts = frac @ a_hex
    ref = _pyscf_eval_density_fields(cell, mf, pts)

    with librsbint.from_pyscf_pbc(cell, mf) as wf:
        got = wf.eval_fields(pts, grad=True, tau=True)
        np.testing.assert_allclose(got["rho"], ref["rho"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(got["tau"], ref["tau"], atol=1e-8, rtol=1e-8)

        with wf.partition("aim", ngrid_axis=9) as part:
            assert part.nbasins == 1
            with wf.grid(part, quality="coarse", max_depth=4, max_points=12_000) as qgrid:
                r1 = wf.integrate_1e(qgrid, part)
                assert float(np.sum(r1["populations"])) == pytest.approx(2.0, abs=1e-3)


def test_pbc_2d_slab_fields_and_integration() -> None:
    """2D periodic slab (dimension=2, pbc=[T,T,F]): fields, vacuum culling, 1e conservation."""
    cell = pbc_gto.M(
        atom="H 2.3 3.0 10.0; H 3.7 3.0 10.0",
        a=np.diag([6.0, 6.0, 20.0]),
        unit="B",
        basis="sto-3g",
        dimension=2,
        precision=1e-12,
        verbose=0,
    )
    mf = pbc_scf.RHF(cell).run()
    assert mf.converged

    rng = np.random.default_rng(19)
    pts = np.column_stack(
        [
            rng.uniform(0.0, 6.0, size=24),
            rng.uniform(0.0, 6.0, size=24),
            rng.uniform(7.0, 13.0, size=24),
        ]
    )
    ref = _pyscf_eval_density_fields(cell, mf, pts)

    with librsbint.from_pyscf_pbc(cell, mf) as wf:
        assert wf.system.pbc == (True, True, False)
        got = wf.eval_fields(pts, grad=True, tau=True)
        np.testing.assert_allclose(got["rho"], ref["rho"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(got["tau"], ref["tau"], atol=1e-8, rtol=1e-8)

        with wf.partition("aim", ngrid_axis=9) as part:
            assert part.nbasins == 2
            with wf.grid(part, quality="coarse", max_depth=5, max_points=25_000) as qgrid:
                r1 = wf.integrate_1e(qgrid, part)
                assert float(np.sum(r1["populations"])) == pytest.approx(2.0, abs=2e-3)
                bdi = wf.bloch_delocalization(qgrid, part, r_max=12.0)
                assert np.max(np.abs(bdi.sum_rule_residuals(r1["populations"]))) < 2e-3
