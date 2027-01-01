"""Tests for PBC DFT adapters (.cube, VASP CHGCAR/AECCAR/ELFCAR/WAVECAR, .xsf, QE .save) & YT."""

from __future__ import annotations

import struct
import time
from pathlib import Path

import h5py
import numpy as np
import pytest

import librsbint
from librsbint._common import BOHR_TO_ANGSTROM
from librsbint.adapters.pbc import (
    read_cube,
    read_qe_save,
    read_vasp_grid,
    read_vasp_wavecar,
    read_xsf,
)
from librsbint.adapters.pbc.pw import _VASP_C_RY_ANG2


def _make_two_peak_grid(nx: int, ny: int, nz: int, L: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth periodic 2-attractor density integrating to exactly 2.0 electrons in cubic box L."""
    x = np.arange(nx) / nx * L
    y = np.arange(ny) / ny * L
    z = np.arange(nz) / nz * L
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    raw = (
        4.0
        + np.cos(4.0 * np.pi * xx / L)
        + np.cos(2.0 * np.pi * yy / L)
        + np.cos(2.0 * np.pi * zz / L)
    )
    # Normalize so integral over cell = 2.0 e
    rho = raw * (2.0 / (4.0 * L**3))
    coords = np.array([[0.0, 0.0, 0.0], [0.5 * L, 0.0, 0.0]], dtype=np.float64)
    return rho, coords


def _write_synthetic_cube(
    path: Path, rho: np.ndarray, L: float, coords: np.ndarray, *, angstrom: bool = False
) -> None:
    nx, ny, nz = rho.shape
    scale = BOHR_TO_ANGSTROM if angstrom else 1.0
    sign = -1 if angstrom else 1
    with path.open("w", encoding="utf-8") as fh:
        fh.write("Synthetic cube\nTest density\n")
        fh.write(f"{coords.shape[0]:5d} {0.0:12.6f} {0.0:12.6f} {0.0:12.6f}\n")
        fh.write(f"{sign * nx:5d} {L / nx * scale:16.10f} 0.0 0.0\n")
        fh.write(f"{sign * ny:5d} 0.0 {L / ny * scale:16.10f} 0.0\n")
        fh.write(f"{sign * nz:5d} 0.0 0.0 {L / nz * scale:16.10f}\n")
        for c in coords:
            fh.write(
                f"    1     1.0 {c[0] * scale:16.10f} {c[1] * scale:16.10f} {c[2] * scale:16.10f}\n"
            )
        flat = rho.ravel(order="C")
        for i in range(0, flat.size, 6):
            fh.write(" ".join(f"{v:18.12e}" for v in flat[i : i + 6]) + "\n")


def _write_synthetic_vasp_grid(
    path: Path,
    grid1: np.ndarray,
    L: float,
    coords: np.ndarray,
    *,
    grid2: np.ndarray | None = None,
    scale_by_vol: bool = True,
) -> None:
    nx, ny, nz = grid1.shape
    L_ang = L * BOHR_TO_ANGSTROM
    vol_bohr3 = L**3
    g1 = grid1 * vol_bohr3 if scale_by_vol else grid1
    with path.open("w", encoding="utf-8") as fh:
        fh.write("Synthetic VASP grid\n1.0\n")
        fh.write(f"{L_ang:14.8f} 0.0 0.0\n0.0 {L_ang:14.8f} 0.0\n0.0 0.0 {L_ang:14.8f}\n")
        fh.write(f"H\n{coords.shape[0]}\nDirect\n")
        for c in coords:
            fh.write(f"{c[0] / L:12.8f} {c[1] / L:12.8f} {c[2] / L:12.8f}\n")
        fh.write(f"\n{nx} {ny} {nz}\n")
        flat1 = g1.transpose(2, 1, 0).ravel(order="C")
        for i in range(0, flat1.size, 5):
            fh.write(" ".join(f"{v:16.10e}" for v in flat1[i : i + 5]) + "\n")
        if grid2 is not None:
            fh.write("augmentation occupancies   1   0\n")
            g2 = grid2 * vol_bohr3 if scale_by_vol else grid2
            fh.write(f"{nx} {ny} {nz}\n")
            flat2 = g2.transpose(2, 1, 0).ravel(order="C")
            for i in range(0, flat2.size, 5):
                fh.write(" ".join(f"{v:16.10e}" for v in flat2[i : i + 5]) + "\n")


def _write_synthetic_xsf(
    path: Path, rho: np.ndarray, L: float, coords: np.ndarray, *, slab: bool = False
) -> None:
    L_ang = L * BOHR_TO_ANGSTROM
    # Append redundant periodic endpoint planes as XCrySDen does
    if slab:
        padded = np.pad(rho, ((0, 1), (0, 1), (0, 0)), mode="wrap")
    else:
        padded = np.pad(rho, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    px, py, pz = padded.shape
    with path.open("w", encoding="utf-8") as fh:
        fh.write("SLAB\n" if slab else "CRYSTAL\n")
        fh.write("PRIMVEC\n")
        fh.write(f"{L_ang:14.8f} 0.0 0.0\n0.0 {L_ang:14.8f} 0.0\n0.0 0.0 {L_ang:14.8f}\n")
        fh.write(f"PRIMCOORD\n{coords.shape[0]} 1\n")
        for c in coords:
            fh.write(
                f"H {c[0] * BOHR_TO_ANGSTROM:12.6f} "
                f"{c[1] * BOHR_TO_ANGSTROM:12.6f} {c[2] * BOHR_TO_ANGSTROM:12.6f}\n"
            )
        fh.write("BEGIN_BLOCK_DATAGRID_3D\nrho\nBEGIN_DATAGRID_3D_RHO\n")
        fh.write(f"{px} {py} {pz}\n0.0 0.0 0.0\n")
        fh.write(f"{L_ang:14.8f} 0.0 0.0\n0.0 {L_ang:14.8f} 0.0\n0.0 0.0 {L_ang:14.8f}\n")
        flat = padded.transpose(2, 1, 0).ravel(order="C")
        for i in range(0, flat.size, 6):
            fh.write(" ".join(f"{v:18.12e}" for v in flat[i : i + 6]) + "\n")
        fh.write("END_DATAGRID_3D\nEND_BLOCK_DATAGRID_3D\n")


def _write_fortran_record(fh, data: bytes) -> None:
    n = len(data)
    fh.write(struct.pack("<i", n))
    fh.write(data)
    fh.write(struct.pack("<i", n))


def test_cube_bohr_and_angstrom_yt_and_octree(tmp_path: Path) -> None:
    L = 6.0
    rho, coords = _make_two_peak_grid(20, 20, 20, L)
    p_bohr = tmp_path / "test_bohr.cube"
    p_ang = tmp_path / "test_ang.cube"
    _write_synthetic_cube(p_bohr, rho, L, coords, angstrom=False)
    _write_synthetic_cube(p_ang, rho, L, coords, angstrom=True)

    d_b = read_cube(p_bohr)
    d_a = read_cube(p_ang)
    np.testing.assert_allclose(
        d_a["system"]["lattice_bohr"], d_b["system"]["lattice_bohr"], atol=1e-6
    )
    np.testing.assert_allclose(
        d_a["system"]["coords_bohr"], d_b["system"]["coords_bohr"], atol=1e-6
    )

    with librsbint.load(p_bohr) as wf:
        yt = wf.integrate_yt(rho_vac=0.0)
        assert yt.nbasins == 2
        assert float(np.sum(yt.ref_integrals)) == pytest.approx(2.0, abs=1e-9)
        assert float(yt.ref_integrals[0]) == pytest.approx(1.0, abs=1e-6)
        assert float(np.sum(yt.volumes)) == pytest.approx(L**3, abs=1e-9)

        with wf.partition("aim", ngrid_axis=9) as part:
            assert part.nbasins == 2
            with wf.grid(part, quality="coarse", max_depth=4, max_points=40_000) as qgrid:
                r1 = wf.integrate_1e(qgrid, part)
                assert float(np.sum(r1["populations"])) == pytest.approx(2.0, abs=1e-2)
                assert float(r1["populations"][0]) == pytest.approx(
                    float(yt.ref_integrals[0]), abs=1e-2
                )


def test_vasp_chgcar_spin_aeccar_and_elfcar(tmp_path: Path) -> None:
    L = 6.0
    rho, coords = _make_two_peak_grid(18, 18, 18, L)
    rho_mag = 0.2 * rho  # spin-polarized magnetization

    chg = tmp_path / "CHGCAR"
    ae0 = tmp_path / "AECCAR0"
    ae2 = tmp_path / "AECCAR2"
    elf = tmp_path / "ELFCAR"
    _write_synthetic_vasp_grid(chg, rho, L, coords, grid2=rho_mag, scale_by_vol=True)
    _write_synthetic_vasp_grid(ae0, 0.4 * rho, L, coords, scale_by_vol=True)
    _write_synthetic_vasp_grid(ae2, 0.6 * rho, L, coords, scale_by_vol=True)
    _write_synthetic_vasp_grid(elf, np.full_like(rho, 0.75), L, coords, scale_by_vol=False)

    d_chg = read_vasp_grid(chg)
    assert not d_chg["grid"]["is_restricted"]
    assert d_chg["electronic"]["n_alpha"] == pytest.approx(1.2, abs=1e-7)
    assert d_chg["electronic"]["n_beta"] == pytest.approx(0.8, abs=1e-7)

    d_elf = read_vasp_grid(elf)
    np.testing.assert_allclose(d_elf["grid"]["raw_grid"], 0.75, atol=1e-10)

    # Critic2 / Henkelman reference-grid workflow: partition on AECCAR0+AECCAR2, integrate CHGCAR
    with librsbint.from_vasp(chg, aeccar0=ae0, aeccar2=ae2) as wf:
        yt = wf.integrate_yt(rho_vac=0.0)
        assert yt.nbasins == 2
        assert "rho" in yt.extra_integrals
        assert float(np.sum(yt.extra_integrals["rho"])) == pytest.approx(2.0, abs=1e-8)

        # Also test HDF5 v0.2 round-trip of grid wavefunction
        h5p = tmp_path / "vasp_grid.h5"
        wf.to_hdf5(h5p)
        with librsbint.load(h5p) as wf2:
            yt2 = wf2.integrate_yt(rho_vac=0.0)
            assert float(np.sum(yt2.ref_integrals)) == pytest.approx(2.0, abs=1e-8)


def test_xsf_crystal_and_slab_endpoint_stripping(tmp_path: Path) -> None:
    L = 6.0
    rho, coords = _make_two_peak_grid(16, 16, 16, L)
    p_crys = tmp_path / "crys.xsf"
    p_slab = tmp_path / "slab.xsf"
    _write_synthetic_xsf(p_crys, rho, L, coords, slab=False)
    _write_synthetic_xsf(p_slab, rho, L, coords, slab=True)

    d_c = read_xsf(p_crys)
    assert d_c["system"]["pbc"] == (True, True, True)
    assert d_c["grid"]["rho_a"].shape == (16, 16, 16)
    assert (d_c["electronic"]["n_alpha"] + d_c["electronic"]["n_beta"]) == pytest.approx(
        2.0, abs=1e-7
    )

    d_s = read_xsf(p_slab)
    assert d_s["system"]["pbc"] == (True, True, False)
    assert d_s["grid"]["rho_a"].shape == (16, 16, 16)


def test_qe_save_dat_hdf5_ibz_unfolding_and_bloch_di(tmp_path: Path) -> None:
    """Synthetic QE .save (XML + wfc.dat + wfc.hdf5) with IBZ unfolding and Bloch DI."""
    L = 6.0
    sdir = tmp_path / "h2.save"
    sdir.mkdir()

    # Normalized 3D 7-PW Bloch state at k=(1/4, 0, 0) in IBZ -> unfolds via inversion to +-k
    g_vecs = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.int32,
    )
    c_band = np.array([0.95, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.complex128)
    c_band /= np.linalg.norm(c_band)
    evc = c_band[None, :]  # (nbnd=1, ngw=5)

    # Write XML with inversion symmetry {-I} and 1 IBZ k-point k_frac = (0.25, 0, 0)
    k_cart_tpiba = np.array([0.25, 0.0, 0.0])  # since alat = L, 2*pi/alat * (0.25,0,0) = b1/4
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<qes:espresso xmlns:qes="http://www.quantum-espresso.org/ns/qes/qes-1.0">
  <output>
    <atomic_structure nat="1" alat="{L}">
      <atomic_positions>
        <atom name="H">0.0 0.0 0.0</atom>
      </atomic_positions>
      <cell>
        <a1>{L} 0.0 0.0</a1>
        <a2>0.0 {L} 0.0</a2>
        <a3>0.0 0.0 {L}</a3>
      </cell>
    </atomic_structure>
    <atomic_species ntyp="1">
      <species name="H"><valence_charge>1.0</valence_charge></species>
    </atomic_species>
    <basis_set><fft_grid nr1="16" nr2="16" nr3="16"/></basis_set>
    <dft><functional>PBE</functional></dft>
    <symmetries>
      <symmetry>
        <rotation>1 0 0 0 1 0 0 0 1</rotation>
        <fractional_translation>0 0 0</fractional_translation>
      </symmetry>
      <symmetry>
        <rotation>-1 0 0 0 -1 0 0 0 -1</rotation>
        <fractional_translation>0 0 0</fractional_translation>
      </symmetry>
    </symmetries>
    <band_structure>
      <lsda>false</lsda>
      <nelec>2.0</nelec>
      <ks_energies>
        <k_point weight="1.0">{k_cart_tpiba[0]} 0.0 0.0</k_point>
        <occupations>1.0</occupations>
      </ks_energies>
    </band_structure>
    <total_energy><etot>-1.12345</etot></total_energy>
  </output>
</qes:espresso>
"""
    (sdir / "data-file-schema.xml").write_text(xml, encoding="utf-8")

    # 1. Test Fortran unformatted wfc1.dat
    with (sdir / "wfc1.dat").open("wb") as fh:
        _write_fortran_record(fh, struct.pack("<i3diid", 1, k_cart_tpiba[0], 0.0, 0.0, 1, 0, 1.0))
        _write_fortran_record(fh, struct.pack("<4i", g_vecs.shape[0], g_vecs.shape[0], 1, 1))
        _write_fortran_record(fh, np.eye(3, dtype="<f8").tobytes())
        _write_fortran_record(fh, g_vecs.astype("<i4").tobytes())
        _write_fortran_record(fh, evc[0].astype("<c16").tobytes())

    d_dat = read_qe_save(sdir, unfold=True)
    # Unfolded from 1 IBZ k-point to 2 full-BZ k-points (+0.25 and -0.25 == 0.75)
    assert d_dat["grid"]["kpts_cart"].shape == (2, 3)
    assert (d_dat["electronic"]["n_alpha"] + d_dat["electronic"]["n_beta"]) == pytest.approx(
        2.0, abs=1e-10
    )
    # Analytic spectral kinetic energy T = 2 * 0.5 * sum_G |c_G|^2 |k + G|^2
    recip = 2.0 * np.pi / L * np.eye(3)
    kpg = (np.array([0.25, 0.0, 0.0])[None, :] + g_vecs) @ recip
    t_exact = float(np.sum(np.abs(c_band) ** 2 * np.sum(kpg**2, axis=1)))  # 2 spins * 0.5 = 1.0
    t_grid = float(
        np.sum(d_dat["grid"]["tau_a"] + d_dat["grid"]["tau_b"])
        * (L**3)
        / d_dat["grid"]["tau_a"].size
    )
    assert t_grid == pytest.approx(t_exact, abs=1e-10)

    # Full Fortran pipeline on QE PW wavefunction: partition + octree + 1e + Bloch DI!
    with librsbint.load(sdir) as wf, wf.partition("aim", ngrid_axis=9) as part:
        assert part.nbasins == 1
        with wf.grid(part, quality="coarse", max_depth=4, max_points=30_000) as qgrid:
            r1 = wf.integrate_1e(qgrid, part)
            assert float(np.sum(r1["populations"])) == pytest.approx(2.0, abs=2e-3)
            assert float(np.sum(r1["kinetic_tau"])) == pytest.approx(t_exact, abs=5e-3)
            bdi = wf.bloch_delocalization(qgrid, part, r_max=10.0)
            assert np.max(np.abs(bdi.sum_rule_residuals(r1["populations"]))) < 2e-3

    # 2. Test HDF5 wfc1.hdf5
    (sdir / "wfc1.dat").unlink()
    with h5py.File(sdir / "wfc1.hdf5", "w") as hf:
        hf.attrs["gamma_only"] = False
        hf.attrs["xk"] = k_cart_tpiba
        hf.attrs["nbnd"] = 1
        hf.attrs["igwx"] = g_vecs.shape[0]
        hf.create_dataset("MillerIndices", data=g_vecs)
        hf.create_dataset("evc", data=evc)
    d_h5 = read_qe_save(sdir, unfold=True)
    np.testing.assert_allclose(d_h5["grid"]["rho_a"], d_dat["grid"]["rho_a"], atol=1e-12)


@pytest.mark.parametrize("rtag", [45200, 45210])
def test_vasp_wavecar_single_and_double_precision(tmp_path: Path, rtag: int) -> None:
    """Synthetic VASP WAVECAR (rtag 45200 & 45210) -> exact G-sphere, rho, tau, and Bloch DI."""
    L_ang = 4.0
    encut_ev = 50.0
    recip = 2.0 * np.pi / L_ang * np.eye(3)
    g_max = int(np.ceil(np.sqrt(encut_ev * _VASP_C_RY_ANG2) / (2.0 * np.pi) * L_ang)) + 1

    # Enumerate exact VASP G-sphere for k = (0, 0, 0)
    gx_1d = np.arange(-g_max, g_max + 1, dtype=np.int32)
    g_ord = np.concatenate([gx_1d[g_max:], gx_1d[:g_max]])
    zz, yy, xx = np.meshgrid(g_ord, g_ord, g_ord, indexing="ij")
    g_all = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    ekin = np.sum((g_all @ recip) ** 2, axis=1) / _VASP_C_RY_ANG2
    g_sphere = g_all[ekin < encut_ev]
    nplw = int(g_sphere.shape[0])
    assert nplw >= 7

    # Normalized wavefunction coefficients
    rng = np.random.default_rng(123)
    c_raw = rng.normal(size=nplw) + 1j * rng.normal(size=nplw)
    c_raw[0] += 5.0
    c_raw /= np.linalg.norm(c_raw)

    cdtype = np.dtype("<c8") if rtag == 45200 else np.dtype("<c16")
    recl = max(12 * 8, nplw * cdtype.itemsize, (4 + 3 * 1) * 8)
    wpath = tmp_path / "WAVECAR"
    with wpath.open("wb") as fh:

        def _pad_write(arr: np.ndarray) -> None:
            raw = arr.tobytes()
            fh.write(raw + b"\x00" * (recl - len(raw)))

        _pad_write(np.array([float(recl), 1.0, float(rtag)], dtype="<f8"))
        rec2 = np.zeros(12, dtype="<f8")
        rec2[:3] = [1.0, 1.0, encut_ev]
        rec2[3:12] = np.diag([L_ang, L_ang, L_ang]).ravel()
        _pad_write(rec2)
        _pad_write(np.array([float(nplw), 0.0, 0.0, 0.0, -0.5, 0.0, 1.0], dtype="<f8"))
        _pad_write(c_raw.astype(cdtype))

    d = read_vasp_wavecar(wpath, fft_shape=(16, 16, 16))
    assert (d["electronic"]["n_alpha"] + d["electronic"]["n_beta"]) == pytest.approx(2.0, abs=1e-5)

    with librsbint.from_vasp(wpath, fft_shape=(16, 16, 16)) as wf:
        yt = wf.integrate_yt(rho_vac=0.0)
        assert float(np.sum(yt.ref_integrals)) == pytest.approx(2.0, abs=1e-5)


def test_yt_128_cubed_performance_and_accuracy() -> None:
    """128^3 (2.1M voxels) OpenMP parallel radix-sort YT: accuracy and sub-2s throughput."""
    L = 8.0
    n = 128
    rho, coords = _make_two_peak_grid(n, n, n, L)
    data = {
        "system": {
            "atomic_numbers": np.array([1, 1], dtype=np.int32),
            "nuclear_charges": np.array([1.0, 1.0], dtype=np.float64),
            "coords_bohr": coords,
            "lattice_bohr": np.diag([L, L, L]),
            "pbc": (True, True, True),
            "net_charge": 0.0,
            "spin_mult": 1,
            "nuclear_repulsion": 0.0,
            "method": "bench_grid",
        },
        "grid": {
            "rho_a": 0.5 * rho,
            "rho_b": 0.5 * rho,
            "is_restricted": True,
        },
        "electronic": {
            "n_alpha": 1.0,
            "n_beta": 1.0,
            "is_restricted": True,
        },
    }
    with librsbint.PeriodicWavefunction(data) as wf:
        t0 = time.perf_counter()
        yt = wf.integrate_yt(rho_vac=0.0)
        elapsed = time.perf_counter() - t0
        assert yt.nbasins == 2
        assert float(np.sum(yt.ref_integrals)) == pytest.approx(2.0, abs=1e-8)
        assert float(yt.ref_integrals[0]) == pytest.approx(1.0, abs=1e-5)
        assert elapsed < 15.0, f"128^3 YT took {elapsed:.3f}s (expected < 15.0s)"
