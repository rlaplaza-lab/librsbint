"""M0 Python CFFI smoke tests and handle/input validation."""

from __future__ import annotations

import numpy as np
import pytest

import librsbint
from librsbint._common import resolve_norm_mode


def test_version_and_features() -> None:
    ver = librsbint.version()
    assert ver == (0, 1, 0)
    feats = librsbint.features()
    assert isinstance(feats["openmp"], bool)
    assert isinstance(feats["mpi"], bool)
    summary = librsbint.build_summary()
    assert "librsbint 0.1.0" in summary
    rank, nprocs = librsbint.mpi_rank_size()
    assert 0 <= rank < nprocs
    assert librsbint.omp_max_threads() >= 1
    assert set(librsbint.GRID_QUALITY_PRESETS) == {"coarse", "standard", "tight"}


def test_system_handle_lifecycle_and_errors() -> None:
    before = librsbint.active_handles()
    with librsbint.System(
        atomic_numbers=np.array([1, 1], dtype=np.int32),
        coords_bohr=np.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]], dtype=np.float64),
    ) as sys:
        assert sys.natom == 2
        assert np.isclose(sys.nuclear_repulsion, 1.0 / 1.4, atol=1e-14)
        assert librsbint.active_handles() == before + 1
    assert librsbint.active_handles() == before

    # Double close is safe; using a closed handle raises RuntimeError
    sys.close()
    with pytest.raises(RuntimeError, match="closed"):
        _ = sys.handle

    # Coincident nuclei must raise LibRsbIntError
    with pytest.raises(librsbint.LibRsbIntError):
        librsbint.System(
            atomic_numbers=np.array([1, 1], dtype=np.int32),
            coords_bohr=np.zeros((2, 3), dtype=np.float64),
        )


def test_input_validation_and_helpers() -> None:
    # System shape validation
    with pytest.raises(ValueError, match="coords_bohr"):
        librsbint.System(np.array([1, 1]), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="nuclear_charges"):
        librsbint.System(
            np.array([1, 1]),
            np.array([[0, 0, -1], [0, 0, 1]]),
            nuclear_charges=np.array([1.0]),
        )

    # GaussianBasis & ElectronicState validation
    with pytest.raises(ValueError, match="shell_prim_offsets"):
        librsbint.GaussianBasis(
            coords_bohr=np.array([[0.0, 0.0, 0.0]]),
            shell_centers=np.array([0]),
            shell_ang_mom=np.array([0]),
            shell_is_spherical=np.array([1]),
            shell_prim_offsets=np.array([0]),
            prim_exponents=np.array([1.0]),
            prim_coeffs=np.array([1.0]),
        )

    with pytest.raises(ValueError, match="square"):
        librsbint.ElectronicState(np.ones((2, 3)), np.ones((2, 2)), np.ones((2, 2)), 1.0, 1.0)
    with pytest.raises(ValueError, match="square"):
        librsbint.ElectronicState(np.eye(2), np.eye(3), np.eye(3), 1.0, 1.0)
    before_err = librsbint.active_handles()
    dm1 = np.diag([1.0, 0.0])
    with pytest.raises(ValueError, match="mo_coeff_beta and mo_occ_beta"):
        librsbint.ElectronicState(
            np.eye(2),
            dm1,
            dm1,
            1.0,
            1.0,
            mo_coeff_alpha=np.eye(2),
            mo_occ_alpha=np.array([1.0, 0.0]),
            mo_coeff_beta=np.eye(2),
        )
    assert librsbint.active_handles() == before_err

    # Partition shape validation
    z3 = np.zeros(3)
    o3 = np.ones(3)
    with pytest.raises(ValueError, match="shape \\(3,\\)"):
        librsbint.Partition.implicit(librsbint.IMPLICIT_SPHERE, np.zeros(2), o3, z3, o3)
    with (
        librsbint.Partition.implicit(librsbint.IMPLICIT_SPHERE, -2 * o3, 2 * o3, z3, o3) as part,
        pytest.raises(ValueError, match="pts_bohr must have shape"),
    ):
        part.classify(np.zeros((2, 2)))

    # Norm mode resolution and load() extra-arg guard
    assert resolve_norm_mode({"normalization_convention": "pyscf_radial"}) == 0
    assert resolve_norm_mode({"normalization_convention": "pyscf_gto"}) == 0
    assert resolve_norm_mode({"normalization_convention": "raw_unit"}) == 1
    with pytest.raises(ValueError, match="Unknown normalization_convention"):
        resolve_norm_mode({"normalization_convention": "gaussian_magic"})
    with pytest.raises(TypeError, match="no extra positional arguments"):
        librsbint.load("a.h5", "extra")


def test_compensated_sum() -> None:
    vals = np.array([1e12] + [1e-3] * 100 + [-1e12], dtype=np.float64)
    assert np.isclose(librsbint.compensated_sum(vals), 0.1, atol=1e-13)
