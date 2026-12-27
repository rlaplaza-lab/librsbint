"""Shared session-scoped PySCF SCF fixtures and helpers for reference tests."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import librsbint as lr

pyscf = pytest.importorskip("pyscf")
from pyscf import dft, gto, scf  # noqa: E402


def _rhf(atom: str, basis: str = "sto-3g") -> tuple[Any, Any]:
    mol = gto.M(atom=atom, basis=basis, unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run()
    assert mf.converged
    return mol, mf


def _rks(atom: str, xc: str, basis: str = "sto-3g", grid_level: int = 4) -> tuple[Any, Any]:
    mol = gto.M(atom=atom, basis=basis, unit="Bohr", verbose=0)
    mf = dft.RKS(mol)
    mf.xc = xc
    mf.grids.level = grid_level
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    return mol, mf


def _pyscf_components(mol: Any, mf: Any) -> dict[str, float]:
    """Compute exact PySCF 1e/2e energy components (works for both RHF and UHF)."""
    dm = mf.make_rdm1()
    if dm.ndim == 3:
        da, db = dm[0], dm[1]
        d_tot = da + db
        j_ao, k_ao = mf.get_jk(mol, (da, db))
        eh = float(0.5 * np.einsum("ij,ij->", d_tot, j_ao[0] + j_ao[1]))
        ex = float(-0.5 * (np.einsum("ij,ij->", da, k_ao[0]) + np.einsum("ij,ij->", db, k_ao[1])))
    else:
        d_tot = dm
        j_ao, k_ao = mf.get_jk(mol, dm)
        eh = float(0.5 * np.einsum("ij,ij->", dm, j_ao))
        ex = float(-0.25 * np.einsum("ij,ij->", dm, k_ao))
    out = {
        "n_elec": float(sum(mol.nelec)),
        "T": float(np.einsum("ij,ij->", d_tot, mol.intor("int1e_kin"))),
        "V_en": float(np.einsum("ij,ij->", d_tot, mol.intor("int1e_nuc"))),
        "E_H": eh,
        "E_x": ex,
        "V_nn": float(mol.energy_nuc()),
        "E_tot": float(mf.e_tot),
    }
    if hasattr(mf, "scf_summary") and "exc" in mf.scf_summary:
        out["E_xc"] = float(mf.scf_summary["exc"])
    return out


@pytest.fixture(scope="session")
def pyscf_components() -> Callable[[Any, Any], dict[str, float]]:
    return _pyscf_components


@pytest.fixture
def require_libxc() -> None:
    if not lr.features()["libxc"]:
        pytest.skip("librsbint built without Libxc")


@pytest.fixture
def require_fmm3d() -> None:
    if not lr.features()["fmm3d"]:
        pytest.skip("librsbint built without FMM3D")


@pytest.fixture(scope="session")
def he_sto3g_rhf() -> tuple[Any, Any]:
    return _rhf("He 0 0 0")


@pytest.fixture(scope="session")
def h2_sto3g_rhf() -> tuple[Any, Any]:
    return _rhf("H 0 0 -0.7; H 0 0 0.7")


@pytest.fixture(scope="session")
def h2_631g_rhf() -> tuple[Any, Any]:
    return _rhf("H 0 0 -0.7; H 0 0 0.7", basis="6-31g")


@pytest.fixture(scope="session")
def lih_sto3g_rhf() -> tuple[Any, Any]:
    return _rhf("Li 0 0 0; H 0 0 3.0")


@pytest.fixture(scope="session")
def h2o_sto3g_rhf() -> tuple[Any, Any]:
    return _rhf("O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11")


@pytest.fixture(scope="session")
def h2o_631g_rhf() -> tuple[Any, Any]:
    return _rhf("O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11", basis="6-31g")


@pytest.fixture(scope="session")
def h2o_pbe0_rks() -> tuple[Any, Any]:
    return _rks("O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11", xc="pbe0", grid_level=5)


@pytest.fixture(scope="session")
def lih_pbe0_rks() -> tuple[Any, Any]:
    return _rks("Li 0 0 0; H 0 0 3.0", xc="406", grid_level=5)
