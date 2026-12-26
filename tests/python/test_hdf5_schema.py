"""M0 canonical HDF5 v0.1 schema round-trip and atomic-write tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import librsbint
from librsbint._common import atomic_hdf5_write


def test_hdf5_schema_roundtrip(tmp_path: Path) -> None:
    h5_path = tmp_path / "h2_state.h5"
    coords = np.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]], dtype=np.float64)
    z = np.array([1, 1], dtype=np.int32)
    q = np.array([1.0, 1.0], dtype=np.float64)
    vnn = 1.0 / 1.4

    s_mat = np.array([[1.0, 0.659], [0.659, 1.0]], dtype=np.float64)
    dm_a = np.full((2, 2), 1.0 / (2.0 * (1.0 + 0.659)), dtype=np.float64)

    librsbint.write_state_hdf5(
        h5_path,
        atomic_numbers=z,
        nuclear_charges=q,
        coords_bohr=coords,
        net_charge=0.0,
        spin_mult=1,
        nuclear_repulsion=vnn,
        method="rhf",
        reference_e_total=-1.1167,
        basis={
            "shell_centers": np.array([0, 1], dtype=np.int32),
            "shell_ang_mom": np.array([0, 0], dtype=np.int32),
            "shell_is_spherical": np.array([1, 1], dtype=np.int8),
            "shell_prim_offsets": np.array([0, 3, 6], dtype=np.int32),
            "prim_exponents": np.array([3.42525, 0.62391, 0.16885] * 2, dtype=np.float64),
            "prim_coeffs": np.array([0.15433, 0.53533, 0.44463] * 2, dtype=np.float64),
            "nao": 2,
        },
        electronic={
            "overlap": s_mat,
            "dm_alpha": dm_a,
            "dm_beta": dm_a,
            "n_alpha": 1.0,
            "n_beta": 1.0,
            "is_restricted": True,
            "is_complex": False,
        },
    )

    loaded = librsbint.read_state_hdf5(h5_path)
    assert loaded["schema_version"] == "0.1"
    assert loaded["basis"]["normalization_convention"] == "pyscf_radial"
    assert np.allclose(loaded["system"]["coords_bohr"], coords)
    assert np.isclose(loaded["system"]["nuclear_repulsion"], vnn)
    assert loaded["basis"]["nao"] == 2
    assert np.allclose(loaded["electronic"]["overlap"], s_mat)
    assert "sha256_inputs" in loaded["provenance"]

    # Round-trip directly into Fortran System, GaussianBasis, and ElectronicState handles
    with (
        librsbint.System.from_hdf5(h5_path) as sys,
        librsbint.GaussianBasis.from_hdf5(h5_path) as bas,
        librsbint.ElectronicState.from_hdf5(h5_path) as st,
    ):
        assert sys.natom == 2
        assert bas.nao == 2
        assert np.isclose(sys.nuclear_repulsion, vnn, atol=1e-14)
        fld = st.eval_fields(bas, np.array([[0.0, 0.0, 0.0]]))
        assert float(fld["rho"][0]) > 0.0


def test_atomic_hdf5_write_cleans_up_tmp_on_error(tmp_path: Path) -> None:
    dest = tmp_path / "broken.h5"
    with pytest.raises(RuntimeError, match="boom"), atomic_hdf5_write(dest) as f:
        f.attrs["partial"] = True
        raise RuntimeError("boom")
    assert not dest.exists()
    assert not dest.with_suffix(".h5.tmp").exists()
