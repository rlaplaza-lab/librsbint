"""M0 Python CFFI smoke tests."""

import numpy as np
import pytest

import librsbint


def test_version_and_features():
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


def test_system_handle_lifecycle_and_errors():
    before = librsbint.active_handles()
    with librsbint.System(
        atomic_numbers=np.array([1, 1], dtype=np.int32),
        coords_bohr=np.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]], dtype=np.float64),
    ) as sys:
        assert sys.natom == 2
        assert np.isclose(sys.nuclear_repulsion, 1.0 / 1.4, atol=1e-14)
        assert librsbint.active_handles() == before + 1
    assert librsbint.active_handles() == before

    # Coincident nuclei must raise LibRsbIntError
    with pytest.raises(librsbint.LibRsbIntError):
        librsbint.System(
            atomic_numbers=np.array([1, 1], dtype=np.int32),
            coords_bohr=np.zeros((2, 3), dtype=np.float64),
        )


def test_compensated_sum():
    vals = np.array([1e12] + [1e-3] * 100 + [-1e12], dtype=np.float64)
    assert np.isclose(librsbint.compensated_sum(vals), 0.1, atol=1e-13)
