"""Phase 2 Periodic IQA oracle tests vs PySCF-PBC: 3D HF, 3D DFT (PBE/PBE0), and 2D slab."""

from __future__ import annotations

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf.pbc import dft as pbc_dft  # noqa: E402
from pyscf.pbc import gto as pbc_gto  # noqa: E402
from pyscf.pbc import scf as pbc_scf  # noqa: E402

import librsbint  # noqa: E402


def test_pbc_3d_hf_iqa_ewald_and_none_vs_pyscf() -> None:
    """3D H2 crystal (2x1x1 k-mesh): Ewald Coulomb + HF exchange (ewald & none) vs PySCF-PBC."""
    cell = pbc_gto.M(
        atom="H 2.3 3.0 3.0; H 3.7 3.0 3.0",
        a=np.diag([6.0, 6.0, 6.0]),
        unit="B",
        basis="sto-3g",
        verbose=0,
    )
    kpts = cell.make_kpts([2, 1, 1])

    mf_ew = pbc_scf.KRHF(cell, kpts, exxdiv="ewald").run()
    assert mf_ew.converged
    dm_k = mf_ew.make_rdm1()

    # Exact PySCF-PBC reference energy components
    j_k, k_ew_k = mf_ew.get_jk(cell, dm_k, kpts=kpts)
    e_j_ref = 0.5 * float(
        np.mean([np.real(np.einsum("ij,ji->", dm_k[i], j_k[i])) for i in range(len(kpts))])
    )
    e_x_ew_ref = -0.25 * float(
        np.mean([np.real(np.einsum("ij,ji->", dm_k[i], k_ew_k[i])) for i in range(len(kpts))])
    )

    mf_none = pbc_scf.KRHF(cell, kpts, exxdiv=None)
    _, k_none_k = mf_none.get_jk(cell, dm_k, kpts=kpts)
    e_x_none_ref = -0.25 * float(
        np.mean([np.real(np.einsum("ij,ji->", dm_k[i], k_none_k[i])) for i in range(len(kpts))])
    )

    with (
        librsbint.from_pyscf_pbc(cell, mf_ew) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, quality="coarse", max_depth=3, max_points=6_000) as qgrid,
    ):
        res_ew = wf.run_pbc_iqa(part, grid=qgrid, method="hf", exxdiv="ewald")
        res_no = wf.run_pbc_iqa(part, grid=qgrid, method="hf", exxdiv="none")

        # Exact unit-cell assembly conservation to machine precision
        assert res_ew.assembly_residual < 1e-12
        assert res_no.assembly_residual < 1e-12

        # Total HF energy and Ewald Coulomb + exchange match PySCF-PBC
        assert res_ew.e_total == pytest.approx(float(mf_ew.e_tot), abs=1.5e-2)
        assert res_ew.e_hartree == pytest.approx(e_j_ref, abs=1.5e-2)
        assert res_ew.e_exchange == pytest.approx(e_x_ew_ref, abs=1.5e-2)
        assert res_no.e_exchange == pytest.approx(e_x_none_ref, abs=1.5e-2)

        # Madelung shift between exxdiv='ewald' and 'none' matches PySCF-PBC to high precision
        assert (res_ew.e_exchange - res_no.e_exchange) == pytest.approx(
            e_x_ew_ref - e_x_none_ref, abs=2e-3
        )

        # Verify Ewald eta-invariance on total classical energy
        res_eta = wf.run_pbc_iqa(part, grid=qgrid, method="hf", exxdiv="ewald", eta=0.65)
        assert (res_eta.e_hartree + res_eta.e_ven + res_eta.e_vnn) == pytest.approx(
            res_ew.e_hartree + res_ew.e_ven + res_ew.e_vnn, abs=2e-3
        )


@pytest.mark.parametrize("xc_name", ["pbe", "pbe0"])
def test_pbc_3d_dft_iqa_vs_pyscf(xc_name: str) -> None:
    """3D H2 crystal Periodic Francisco (2016) DFT-IQA (PBE & PBE0) vs PySCF-PBC."""
    cell = pbc_gto.M(
        atom="H 2.3 3.0 3.0; H 3.7 3.0 3.0",
        a=np.diag([6.0, 6.0, 6.0]),
        unit="B",
        basis="sto-3g",
        verbose=0,
    )
    kpts = cell.make_kpts([2, 1, 1])
    mf = pbc_dft.KRKS(cell, kpts, xc=xc_name).run()
    assert mf.converged

    with (
        librsbint.from_pyscf_pbc(cell, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, quality="coarse", max_depth=3, max_points=6_000) as qgrid,
    ):
        res = wf.run_pbc_iqa(part, grid=qgrid, method="dft", functional=xc_name, exxdiv="ewald")
        assert res.assembly_residual < 1e-12
        assert res.dft_additivity_residual < 1e-12
        assert res.e_total == pytest.approx(float(mf.e_tot), abs=2e-2)
        assert res.exc_semi_basin is not None
        assert res.lambda_scale is not None
        # Symmetric H2 crystal => identical self-energies on both H basins
        assert float(res.e_self[0]) == pytest.approx(float(res.e_self[1]), abs=2e-3)


def test_pbc_2d_slab_hf_iqa_vs_pyscf() -> None:
    """2D slab (dimension=2): truncated 2D Ewald Coulomb + exchange + exact IQA assembly."""
    cell = pbc_gto.M(
        atom="H 2.3 3.0 6.0; H 3.7 3.0 6.0",
        a=np.diag([6.0, 6.0, 12.0]),
        unit="B",
        basis="sto-3g",
        dimension=2,
        verbose=0,
    )
    mf = pbc_scf.RHF(cell, exxdiv="ewald").run()
    assert mf.converged

    with (
        librsbint.from_pyscf_pbc(cell, mf) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, quality="coarse", max_depth=3, max_points=6_000) as qgrid,
    ):
        res = wf.run_pbc_iqa(part, grid=qgrid, method="hf", exxdiv="ewald")
        assert res.assembly_residual < 1e-12
        assert res.e_total == pytest.approx(float(mf.e_tot), abs=2e-2)
        assert float(res.e_self[0]) == pytest.approx(float(res.e_self[1]), abs=2e-3)
