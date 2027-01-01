"""Fast pure-NumPy tests for libmolsymm-powered point-group symmetry & reduction."""

from __future__ import annotations

import molsymm
import numpy as np
import pytest

import librsbint as lr
from librsbint._ffi import check_status, get_ffi_and_lib


def _random_rigid_transform(angle_deg: float = 37.0) -> tuple[np.ndarray, np.ndarray]:
    axis = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    axis /= np.linalg.norm(axis)
    th = np.deg2rad(angle_deg)
    kmat = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    rmat = np.eye(3) + np.sin(th) * kmat + (1.0 - np.cos(th)) * (kmat @ kmat)
    shift = np.array([1.7, -2.3, 0.85], dtype=np.float64)
    return rmat, shift


def _make_h2_sto3g(*, broken_symmetry: bool = False) -> lr.Wavefunction:
    z = np.array([1, 1], dtype=np.int32)
    coords = np.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]], dtype=np.float64)
    exps = np.array([3.425250914, 0.6239137298, 0.168855404], dtype=np.float64)
    coeffs = np.array([0.1543289673, 0.5353281423, 0.4446345422], dtype=np.float64)
    basis = {
        "shell_centers": np.array([0, 1], dtype=np.int32),
        "shell_ang_mom": np.array([0, 0], dtype=np.int32),
        "shell_is_spherical": np.array([1, 1], dtype=np.int8),
        "shell_prim_offsets": np.array([0, 3, 6], dtype=np.int32),
        "prim_exponents": np.concatenate([exps, exps]),
        "prim_coeffs": np.concatenate([coeffs, coeffs]),
        "normalization_convention": "raw_unit",
    }
    ovlp = lr.compute_ao_overlap(coords, basis)
    if broken_symmetry:
        # Localized alpha on H1, beta on H2 => breaks inversion symmetry in spin densities
        ca = np.array([1.0, 0.0], dtype=np.float64)
        ca /= np.sqrt(float(ca @ ovlp @ ca))
        cb = np.array([0.0, 1.0], dtype=np.float64)
        cb /= np.sqrt(float(cb @ ovlp @ cb))
        da = np.outer(ca, ca)
        db = np.outer(cb, cb)
        return lr.from_density_matrix(z, coords, basis, dm_alpha=da, dm_beta=db, overlap=ovlp)

    v0 = np.array([1.0, 1.0], dtype=np.float64)
    c0 = v0 / np.sqrt(float(v0 @ ovlp @ v0))
    dm_tot = 2.0 * np.outer(c0, c0)
    return lr.from_density_matrix(z, coords, basis, dm_tot, overlap=ovlp)


def test_point_group_detection_and_frame_recovery():
    """Verify libmolsymm detection and machine-precision input-frame lift across point groups."""
    rmat, shift = _random_rigid_transform(41.0)
    a = 2.06 / np.sqrt(3.0)
    rcc, rch = 2.63, 2.05
    c6h6_xyz = np.array(
        [[rcc * np.cos(k * np.pi / 3.0), rcc * np.sin(k * np.pi / 3.0), 0.0] for k in range(6)]
        + [
            [(rcc + rch) * np.cos(k * np.pi / 3.0), (rcc + rch) * np.sin(k * np.pi / 3.0), 0.0]
            for k in range(6)
        ],
        dtype=np.float64,
    )

    cases = [
        ("H2", [1, 1], np.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]]), "Dinfh", 1),
        (
            "H2O",
            [8, 1, 1],
            np.array([[0.0, 0.0, 0.22], [0.0, 1.43, -0.89], [0.0, -1.43, -0.89]]),
            "C2v",
            2,
        ),
        (
            "CH4",
            [6, 1, 1, 1, 1],
            np.array([[0, 0, 0], [a, a, a], [a, -a, -a], [-a, a, -a], [-a, -a, a]], dtype=float),
            "Td",
            2,
        ),
        ("C6H6", [6] * 6 + [1] * 6, c6h6_xyz, "D6h", 2),
        (
            "CHFClBr",
            [6, 1, 9, 17, 35],
            np.array(
                [[0, 0, 0], [1, 1, 1], [1.2, -1.2, -1.2], [-1.5, 1.5, -1.5], [-1.9, -1.9, 1.9]],
                dtype=float,
            ),
            "C1",
            5,
        ),
    ]

    for name, z_list, xyz_base, expected_pg, expected_orbits in cases:
        xyz_rot = xyz_base @ rmat.T + shift[None, :]
        with lr.System(np.array(z_list, dtype=np.int32), xyz_rot) as sys:
            assert sys.point_group == expected_pg, name
            info = sys.symmetry()
            assert info.point_group == expected_pg
            assert len(info.atom_orbits) == expected_orbits
            assert info.molsymm_analysis is not None
            assert expected_pg in info.summary()
            # Every input-frame operation maps xyz_rot onto itself to machine precision
            for g in range(info.n_ops):
                mapped = info.apply_operation(g, xyz_rot)
                perm = info.atom_permutations[g]
                assert np.allclose(mapped, xyz_rot[perm], atol=1e-11), f"{name} op {g}"


def test_ecp_distinct_nuclear_charges_not_equivalenced():
    """Atoms with identical Z but distinct nuclear_charges must not be mapped onto each other."""
    coords = np.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]], dtype=np.float64)
    with lr.System(
        np.array([6, 6], dtype=np.int32),
        coords,
        nuclear_charges=np.array([6.0, 4.0], dtype=np.float64),
    ) as sys:
        info = sys.symmetry()
        assert len(info.atom_orbits) == 2
        for g in range(info.n_ops):
            assert list(info.atom_permutations[g]) == [0, 1]


def test_symmetrize_geometry_and_csm():
    """Verify coordinate symmetrization and optional CSM delegation to libmolsymm."""
    coords = np.array([[0.0, 0.0, 0.22], [0.0, 1.432, -0.89], [0.0, -1.43, -0.89]], dtype=float)
    with lr.System(np.array([8, 1, 1], dtype=np.int32), coords) as sys:
        rmsd_bohr, sym_coords = lr.symmetrize_geometry(sys, point_group="C2v", tol_bohr=1e-2)
        assert 0.0 < rmsd_bohr < 5e-3
        d01 = float(np.linalg.norm(sym_coords[1] - sym_coords[0]))
        d02 = float(np.linalg.norm(sym_coords[2] - sym_coords[0]))
        assert abs(d01 - d02) < 1e-12
        with lr.System(np.array([8, 1, 1], dtype=np.int32), sym_coords) as sym_sys:
            assert sym_sys.symmetry(tol_bohr=1e-10).point_group == "C2v"

        if hasattr(molsymm, "csm"):
            csm_res = lr.continuous_symmetry_measure(sys, "C2v")
            assert csm_res["point_group"] == "C2v"
            assert csm_res["value"] < 1e-3
        else:
            with pytest.raises(NotImplementedError, match=r"libmolsymm>=3\.3"):
                lr.continuous_symmetry_measure(sys, "C2v")

        with pytest.raises(ValueError, match="tol_bohr"):
            lr.symmetrize_geometry(sys, tol_bohr=0.0)


def test_rdm2_symmetry_verification_via_raw_state_and_missing_mos():
    """Verify 2-RDM symmetry probing works with (System, Basis, State) and guards missing MOs."""
    with _make_h2_sto3g(broken_symmetry=False) as wf:
        assert wf.state.mo_coeff_alpha is not None
        dm1 = np.diag([2.0, 0.0])
        dm2_sym = np.zeros((2, 2, 2, 2), dtype=np.float64)
        dm2_sym[0, 0, 0, 0] = 2.0
        el_ok, _, _ = lr.verify_electronic_symmetry(
            wf.system, wf.basis, wf.state, dm1_mo=dm1, dm2_mo=dm2_sym
        )
        assert el_ok.n_ops == 2

        # Construct an intentionally inversion-breaking 2-RDM coupling sigma_g (0) and sigma_u (1)
        dm2_broken = dm2_sym.copy()
        dm2_broken[0, 1, 0, 0] = 0.5
        dm2_broken[1, 0, 0, 0] = 0.5
        dm2_broken[0, 0, 0, 1] = 0.5
        dm2_broken[0, 0, 1, 0] = 0.5

        el_sym, _, _ = lr.verify_electronic_symmetry(
            wf.system, wf.basis, wf.state, dm1_mo=dm1, dm2_mo=dm2_broken
        )
        assert el_sym.electronic_point_group == "C1"
        assert el_sym.n_ops == 1

        # Without MO coefficients, 2-RDM symmetry cannot be verified => safe downgrade to C1
        e = wf._data["electronic"]
        with lr.ElectronicState(
            e["overlap"],
            e["dm_alpha"],
            e["dm_beta"],
            e["n_alpha"],
            e["n_beta"],
            is_restricted=True,
        ) as st_no_mo:
            el_nomo, _, _ = lr.verify_electronic_symmetry(
                wf.system, wf.basis, st_no_mo, dm1_mo=dm1, dm2_mo=dm2_sym
            )
            assert el_nomo.electronic_point_group == "C1"
            assert el_nomo.n_ops == 1


def test_h2_symmetry_on_off_and_broken_symmetry():
    """Verify symmetry ON (default) vs OFF parity, audit, symmetrize, and broken-symmetry guard."""
    # 1. Symmetric RHF H2: symmetry active by default, exact Ci invariance, matches OFF
    with (
        _make_h2_sto3g(broken_symmetry=False) as wf,
        wf.partition("aim", ngrid_axis=9) as part,
        wf.grid(part, quality="coarse", max_points=4000) as grid,
    ):
        el_info = wf.symmetry()
        assert el_info.point_group == "Dinfh"
        assert el_info.n_ops == 2

        bsym = part.symmetry(wf)
        assert bsym is not None
        assert bsym.n_ops == 2
        assert bsym.n_orbits == 1
        assert bsym.speedup_factor == pytest.approx(2.0)

        res_on = wf.run_iqa(part, grid=grid, method="hf", backend="direct")
        res_off = wf.run_iqa(part, grid=grid, method="hf", backend="direct", use_symmetry=False)
        assert res_on.metadata["symmetry_used"] is True
        assert res_off.metadata["symmetry_used"] is False

        audit_on = res_on.audit(symmetry=bsym)
        for key in (
            "max_pop_orbit_spread",
            "max_kinetic_orbit_spread",
            "max_e_self_orbit_spread",
            "max_e_inter_orbit_spread",
            "max_deloc_orbit_spread",
            "max_j_orbit_spread",
            "max_x_orbit_spread",
            "max_ven_orbit_spread",
        ):
            assert audit_on[key] < 1e-13, f"{key}={audit_on[key]}"
        assert audit_on["assembly_residual"] < 1e-13

        # Exact representative-basin parity + full ON vs OFF parity
        rep = bsym.basin_representatives[0]
        assert abs(float(res_on.populations[rep] - res_off.populations[rep])) < 1e-13
        assert abs(float(res_on.e_self[rep] - res_off.e_self[rep])) < 1e-11
        assert np.allclose(res_on.populations, res_off.populations, atol=5e-3)
        assert np.allclose(res_on.e_self, res_off.e_self, atol=5e-3)
        assert np.allclose(res_on.e_inter, res_off.e_inter, atol=5e-3)

        # Post-hoc symmetrize() on unreduced results produces exact invariance & conservation
        res_post = res_off.symmetrize(bsym)
        audit_post = res_post.audit(symmetry=bsym)
        assert audit_post["max_pop_orbit_spread"] < 1e-13
        assert audit_post["max_e_self_orbit_spread"] < 1e-13
        assert audit_post["max_j_orbit_spread"] < 1e-13
        assert audit_post["max_x_orbit_spread"] < 1e-13
        assert audit_post["assembly_residual"] < 1e-13

        # integrate_basins ON vs OFF
        b_on = wf.integrate_basins(part, grid=grid)
        b_off = wf.integrate_basins(part, grid=grid, use_symmetry=False)
        assert b_on.metadata["symmetry_used"] is True
        assert abs(float(b_on.populations[0] - b_on.populations[1])) < 1e-13
        assert np.allclose(b_on.populations, b_off.populations, atol=5e-3)

    # 2. Broken-symmetry UHF H2: inversion broken => automatically downgrades to C1
    with (
        _make_h2_sto3g(broken_symmetry=True) as wf_bs,
        wf_bs.partition("aim", ngrid_axis=9) as part_bs,
        wf_bs.grid(part_bs, quality="coarse", max_points=4000) as grid_bs,
    ):
        el_bs = wf_bs.symmetry()
        assert el_bs.electronic_point_group == "C1"
        assert el_bs.n_ops == 1

        res_on = wf_bs.run_iqa(part_bs, grid=grid_bs, method="hf", backend="direct")
        res_off = wf_bs.run_iqa(
            part_bs, grid=grid_bs, method="hf", backend="direct", use_symmetry=False
        )
        assert res_on.metadata["symmetry_used"] is False
        assert np.allclose(res_on.pop_alpha, res_off.pop_alpha, atol=1e-12)
        assert np.allclose(res_on.pop_beta, res_off.pop_beta, atol=1e-12)
        assert abs(float(res_on.pop_alpha[0] - res_on.pop_alpha[1])) > 0.5


def test_native_c_abi_system_symmetry_when_built():
    """Exercise librsbint_system_symmetry C ABI when native libmolsymm is linked."""
    feats = lr.features()
    assert "molsymm" in feats
    if not feats["molsymm"]:
        pytest.skip("Native libmolsymm not linked into this librsbint shared library")

    ffi, lib = get_ffi_and_lib()
    coords = np.array([[0.0, 0.0, 0.22], [0.0, 1.43, -0.89], [0.0, -1.43, -0.89]], dtype=float)
    with lr.System(np.array([8, 1, 1], dtype=np.int32), coords) as sys:
        pg = ffi.new("char[32]")
        order = ffi.new("int32_t *")
        sigma = ffi.new("int32_t *")
        nops = ffi.new("int32_t *")
        norb = ffi.new("int32_t *")
        is_rep = np.zeros(3, dtype=np.int32)
        check_status(
            lib.librsbint_system_symmetry(
                sys.handle,
                2e-3,
                pg,
                32,
                order,
                sigma,
                nops,
                norb,
                ffi.from_buffer("int32_t *", is_rep),
            )
        )
        assert ffi.string(pg).decode("utf-8") == "C2v"
        assert int(order[0]) == 4
        assert int(sigma[0]) == 2
        assert int(norb[0]) == 2
        assert int(np.sum(is_rep)) == 2


def test_octree_compatible_basin_symmetry_filters_non_cubic_ops():
    """Verify non-cubic ops (D6h, C3v, off-axis Td) restrict to exact octree automorphisms."""
    from librsbint.symmetry import (
        BasinSymmetry,
        needs_post_symmetrization,
        octree_compatible_basin_symmetry,
    )

    def _mock_bsym(z_list: list[int], coords: np.ndarray) -> BasinSymmetry:
        with lr.System(np.array(z_list, dtype=np.int32), coords) as sys:
            info = sys.symmetry()
        nb = len(z_list)
        return BasinSymmetry(
            symmetry=info,
            basin_ids=np.arange(1, nb + 1, dtype=np.int64),
            basin_labels=tuple(f"B{i}" for i in range(nb)),
            operations_bohr=info.operations_bohr,
            basin_permutations=info.atom_permutations,
            atom_permutations=info.atom_permutations,
            basin_orbits=info.atom_orbits,
            basin_representatives=info.atom_representatives,
            pair_orbits=(),
            verified_electronic=True,
            max_density_asymmetry=0.0,
        )

    # 1. Axis-aligned C2v H2O: 100% diagonal flips (no post-averaging needed)
    h2o = np.array([[0.0, 0.0, 0.22], [0.0, 1.43, -0.89], [0.0, -1.43, -0.89]])
    bs_h2o = _mock_bsym([8, 1, 1], h2o)
    assert octree_compatible_basin_symmetry(bs_h2o) is bs_h2o
    assert not needs_post_symmetrization(bs_h2o)

    # Axis-aligned Td CH4: diagonal flips give D2 (4 ops, still 2 orbits!) + Td post-averaging
    a = 2.06 / np.sqrt(3.0)
    ch4 = np.array([[0, 0, 0], [a, a, a], [a, -a, -a], [-a, a, -a], [-a, -a, a]], dtype=float)
    bs_ch4 = _mock_bsym([6, 1, 1, 1, 1], ch4)
    grid_ch4 = octree_compatible_basin_symmetry(bs_ch4)
    assert grid_ch4 is not None
    assert grid_ch4.n_ops == 4
    assert grid_ch4.n_orbits == 2
    assert needs_post_symmetrization(bs_ch4)

    # 2. Off-axis rotated Td CH4: no non-trivial axis flips => full post-averaging
    rmat, shift = _random_rigid_transform(17.0)
    bs_ch4_rot = _mock_bsym([6, 1, 1, 1, 1], ch4 @ rmat.T + shift[None, :])
    assert octree_compatible_basin_symmetry(bs_ch4_rot) is None
    assert needs_post_symmetrization(bs_ch4_rot)

    # 3. Planar D6h benzene: restricts 24 -> 8 ops (D2h, 4 orbits) + post-averaging
    rcc, rch = 2.63, 2.05
    c6h6 = np.array(
        [[rcc * np.cos(k * np.pi / 3.0), rcc * np.sin(k * np.pi / 3.0), 0.0] for k in range(6)]
        + [
            [(rcc + rch) * np.cos(k * np.pi / 3.0), (rcc + rch) * np.sin(k * np.pi / 3.0), 0.0]
            for k in range(6)
        ]
    )
    bs_c6h6 = _mock_bsym([6] * 6 + [1] * 6, c6h6)
    grid_c6h6 = octree_compatible_basin_symmetry(bs_c6h6)
    assert grid_c6h6 is not None
    assert grid_c6h6.n_ops == 8
    assert grid_c6h6.n_orbits == 4
    assert needs_post_symmetrization(bs_c6h6)

    # 3b. +15 deg rotated D6h benzene: diagonal x <-> y swaps filtered out -> C2h (4 ops, 6 orbits)
    th = np.deg2rad(15.0)
    r15 = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
    bs_c6h6_r15 = _mock_bsym([6] * 6 + [1] * 6, c6h6 @ r15.T)
    grid_c6h6_r15 = octree_compatible_basin_symmetry(bs_c6h6_r15)
    assert grid_c6h6_r15 is not None
    assert grid_c6h6_r15.n_ops == 4
    assert grid_c6h6_r15.n_orbits == 6
    assert needs_post_symmetrization(bs_c6h6_r15)

    # 4. C3v NH3: restricts 6 -> 2 ops (Cs, 3 orbits) + post-averaging
    r_nh, z_h = 1.77, -0.72
    nh3 = np.array(
        [[0.0, 0.0, 0.12]]
        + [
            [r_nh * np.cos(k * 2.0 * np.pi / 3.0), r_nh * np.sin(k * 2.0 * np.pi / 3.0), z_h]
            for k in range(3)
        ]
    )
    bs_nh3 = _mock_bsym([7, 1, 1, 1], nh3)
    grid_nh3 = octree_compatible_basin_symmetry(bs_nh3)
    assert grid_nh3 is not None
    assert grid_nh3.n_ops == 2
    assert grid_nh3.n_orbits == 3
    assert needs_post_symmetrization(bs_nh3)
