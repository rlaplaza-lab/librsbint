program test_symmetry
  use, intrinsic :: iso_c_binding
  use librsbint_adaptive,        only: build_adaptive_quadrature, quadrature_t
  use librsbint_attractors,      only: partition_from_field
  use librsbint_basis,           only: basis_build, gaussian_basis_t, NORM_RAW_UNIT
  use librsbint_build_info,      only: LIBRSBINT_HAS_FMM3D
  use librsbint_c_api,           only: c_system_symmetry, librsbint_create_system, &
                                       librsbint_destroy_handle, librsbint_finalize, librsbint_init
  use librsbint_coulomb_direct,  only: compute_direct_coulomb_matrix
  use librsbint_density,         only: eval_density_batch
  use librsbint_errors,          only: error_t, LIBRSBINT_ERR_NOT_BUILT, LIBRSBINT_OK
  use librsbint_exchange_hf,     only: compute_hf_exchange_matrix, COULOMB_BACKEND_DIRECT, &
                                       COULOMB_BACKEND_FMM
  use librsbint_field_api,       only: field_make_electronic, FIELD_RHO, field_t
  use librsbint_fmm_adapter,     only: compute_fmm_coulomb_matrix
  use librsbint_kinds,           only: dp, i32, i64
  use librsbint_molsymm_adapter, only: molsymm_analyze_system, molsymm_info_clear, molsymm_info_t, &
                                       molsymm_is_available, molsymm_symmetrize_system
  use librsbint_one_electron,    only: integrate_one_electron, one_electron_results_t
  use librsbint_orbitals,        only: electronic_state_t, state_build
  use librsbint_partition,       only: PART_KIND_QTAIM, partition_t
  use librsbint_symmetry,        only: basin_symmetry_t, symmetry_clear, symmetry_expand_1e, &
                                       symmetry_expand_basin_matrix, symmetry_init, &
                                       symmetry_matches_basins
  use librsbint_test_utils,      only: assert_close, assert_ok
  implicit none

  call test_group_action_expansion()
  call test_h2_symmetry_on_off_parity()
  call test_molsymm_native_adapter()

  write(*, '(A)') "PASS: test_symmetry"

contains

  subroutine test_group_action_expansion()
    type(basin_symmetry_t) :: sym
    type(error_t) :: err
    integer(i64) :: bids(4)
    integer(i32) :: bperm(4, 4), aperm(4, 4)
    real(dp) :: rots(3, 3, 4), origin(3)
    real(dp) :: pa(4), pb(4), kt(4), kl(4), dip(3, 4), ven(4, 4), mat(4, 4)
    integer(i32) :: a, b

    ! C4 around z centered at origin = (1, -2, 0.5)
    bids   = [10_i64, 20_i64, 30_i64, 40_i64]
    origin = [1.0_dp, -2.0_dp, 0.5_dp]
    bperm(:, 1) = [1_i32, 2_i32, 3_i32, 4_i32]
    bperm(:, 2) = [2_i32, 3_i32, 4_i32, 1_i32]
    bperm(:, 3) = [3_i32, 4_i32, 1_i32, 2_i32]
    bperm(:, 4) = [4_i32, 1_i32, 2_i32, 3_i32]
    aperm = bperm

    rots = 0.0_dp
    ! E
    rots(1, 1, 1) = 1.0_dp;  rots(2, 2, 1) = 1.0_dp;  rots(3, 3, 1) = 1.0_dp
    ! C4 (+90 deg)
    rots(1, 2, 2) = -1.0_dp; rots(2, 1, 2) = 1.0_dp;  rots(3, 3, 2) = 1.0_dp
    ! C2 (180 deg)
    rots(1, 1, 3) = -1.0_dp; rots(2, 2, 3) = -1.0_dp; rots(3, 3, 3) = 1.0_dp
    ! C4^3 (270 deg)
    rots(1, 2, 4) = 1.0_dp;  rots(2, 1, 4) = -1.0_dp; rots(3, 3, 4) = 1.0_dp

    call symmetry_init(4_i32, 4_i32, 4_i32, bids, bperm, aperm, rots, origin, sym, err)
    call assert_ok(err, "symmetry_init C4")
    if (.not. sym%active .or. sym%n_orbits /= 1_i32 .or. sym%rep_basins(1) /= 1_i32) then
      error stop "Expected single C4 orbit with representative 1"
    end if
    if (.not. symmetry_matches_basins(sym, 4_i32, bids)) error stop "symmetry_matches_basins failed"

    ! Populate ONLY representative basin 1
    pa = 0.0_dp; pb = 0.0_dp; kt = 0.0_dp; kl = 0.0_dp; dip = 0.0_dp; ven = 0.0_dp
    pa(1) = 1.25_dp; pb(1) = 1.25_dp; kt(1) = 3.5_dp; kl(1) = 3.4_dp
    ! Dipole for basin 1 at origin + (2, 0, 0): mu_1 = pop * (origin + (2,0,0))
    dip(:, 1) = 2.5_dp * (origin + [2.0_dp, 0.0_dp, 0.0_dp])
    ven(1, :) = [-10.0_dp, -2.0_dp, -1.0_dp, -2.0_dp]

    call symmetry_expand_1e(sym, pa, pb, kt, kl, dip, ven)
    do a = 1_i32, 4_i32
      call assert_close(pa(a), 1.25_dp, 1.0e-14_dp, "C4 pa orbit")
      call assert_close(kt(a), 3.5_dp,  1.0e-14_dp, "C4 kt orbit")
      call assert_close(ven(a, a), -10.0_dp, 1.0e-14_dp, "C4 ven diag")
    end do
    ! Basin 2 sits at origin + (0, 2, 0), basin 3 at origin + (-2, 0, 0)
    call assert_close(dip(1, 2), 2.5_dp * origin(1),           1.0e-13_dp, "C4 dip2 x")
    call assert_close(dip(2, 2), 2.5_dp * (origin(2) + 2.0_dp), 1.0e-13_dp, "C4 dip2 y")
    call assert_close(dip(1, 3), 2.5_dp * (origin(1) - 2.0_dp), 1.0e-13_dp, "C4 dip3 x")
    call assert_close(ven(2, 4), -1.0_dp, 1.0e-14_dp, "C4 ven opposite")

    ! Populate ONLY representative column 1 of 4x4 matrix
    mat = 0.0_dp
    mat(:, 1) = [5.0_dp, 1.2_dp, 0.4_dp, 1.2_dp]
    call symmetry_expand_basin_matrix(sym, mat)
    do a = 1_i32, 4_i32
      call assert_close(mat(a, a), 5.0_dp, 1.0e-14_dp, "C4 mat diag")
      do b = 1_i32, 4_i32
        call assert_close(mat(a, b), mat(b, a), 1.0e-14_dp, "C4 mat sym")
      end do
    end do
    call assert_close(mat(2, 3), 1.2_dp, 1.0e-14_dp, "C4 mat neighbor")
    call assert_close(mat(2, 4), 0.4_dp, 1.0e-14_dp, "C4 mat opposite")

    call symmetry_clear(sym)
  end subroutine test_group_action_expansion

  subroutine test_h2_symmetry_on_off_parity()
    type(gaussian_basis_t), target   :: bas
    type(electronic_state_t), target :: st
    type(field_t), target            :: fld
    type(partition_t)                :: part
    type(quadrature_t)               :: quad
    type(one_electron_results_t)     :: r1_off, r1_on
    type(basin_symmetry_t)           :: sym
    type(error_t)                    :: err
    real(dp) :: coords(3, 2), charges(2), s_mat(2, 2), da(2, 2), c_mo(2, 2), occ(2)
    real(dp) :: alpha, r_ab, s12, c_norm, bmin(3), bmax(3)
    real(dp) :: rots(3, 3, 2), origin(3)
    integer(i32) :: bperm(2, 2), aperm(2, 2)
    real(dp), allocatable :: rho_tot(:), ra(:), rb(:)
    real(dp) :: j_off(2, 2), j_on(2, 2), x_off(2, 2), x_on(2, 2)
    real(dp) :: loc_off(2), loc_on(2), del_off(2, 2), del_on(2, 2)

    alpha = 2.0_dp
    r_ab  = 1.6_dp
    coords(:, 1) = [0.0_dp, 0.0_dp, -0.5_dp * r_ab]
    coords(:, 2) = [0.0_dp, 0.0_dp,  0.5_dp * r_ab]
    charges = [1.0_dp, 1.0_dp]

    call basis_build(2_i32, coords, 2_i32, [0_i32, 1_i32], [0_i32, 0_i32], [1_i32, 1_i32], &
                     [0_i32, 1_i32, 2_i32], [alpha, alpha], [1.0_dp, 1.0_dp], &
                     NORM_RAW_UNIT, bas, err)
    call assert_ok(err, "H2 basis_build")

    s12 = exp(-0.5_dp * alpha * r_ab * r_ab)
    s_mat = reshape([1.0_dp, s12, s12, 1.0_dp], [2, 2])
    c_norm = 1.0_dp / sqrt(2.0_dp * (1.0_dp + s12))
    c_mo(:, 1) = [c_norm, c_norm]
    c_mo(:, 2) = [1.0_dp / sqrt(2.0_dp * (1.0_dp - s12)), -1.0_dp / sqrt(2.0_dp * (1.0_dp - s12))]
    occ = [1.0_dp, 0.0_dp]
    da  = reshape([c_norm*c_norm, c_norm*c_norm, c_norm*c_norm, c_norm*c_norm], [2, 2])

    call state_build(2_i32, s_mat, da, da, 1.0_dp, 1.0_dp, .true., .false., st, err, &
                     mo_coeff_alpha=c_mo, mo_occ_alpha=occ)
    call assert_ok(err, "H2 state_build")

    call field_make_electronic(FIELD_RHO, bas, st, fld, err, nuc_coords=coords, nuc_charges=charges)
    call assert_ok(err, "H2 field_make_electronic")

    bmin = [-5.0_dp, -5.0_dp, -6.0_dp]
    bmax = [ 5.0_dp,  5.0_dp,  6.0_dp]
    call partition_from_field(PART_KIND_QTAIM, fld, bmin, bmax, part, err, &
                              nuc_coords=coords, ngrid_axis=9_i32)
    call assert_ok(err, "H2 partition_from_field")

    call build_adaptive_quadrature(part, bmin, bmax, quad, err, fld=fld, nuc_coords=coords, &
                                   atol=1.0e-4_dp, init_level=2_i32, max_depth=5_i32, &
                                   max_points=12000_i64, rule_order=3_i32)
    call assert_ok(err, "H2 build_adaptive_quadrature")

    ! 1e OFF
    call integrate_one_electron(quad, part, bas, st, 2_i32, charges, coords, r1_off, err, duffy_order=4_i32)
    call assert_ok(err, "H2 1e OFF")
    if (r1_off%nbasins /= 2_i32) error stop "Expected 2 basins for H2"

    ! Build Ci inversion symmetry table for the 2 basins
    bperm(:, 1) = [1_i32, 2_i32]
    bperm(:, 2) = [2_i32, 1_i32]
    aperm = bperm
    rots = 0.0_dp
    rots(1, 1, 1) = 1.0_dp;  rots(2, 2, 1) = 1.0_dp;  rots(3, 3, 1) = 1.0_dp
    rots(1, 1, 2) = -1.0_dp; rots(2, 2, 2) = -1.0_dp; rots(3, 3, 2) = -1.0_dp
    origin = 0.0_dp
    call symmetry_init(2_i32, 2_i32, 2_i32, r1_off%basin_ids(1:2), bperm, aperm, rots, origin, sym, err)
    call assert_ok(err, "H2 symmetry_init Ci")

    ! 1e ON
    call integrate_one_electron(quad, part, bas, st, 2_i32, charges, coords, r1_on, err, &
                                duffy_order=4_i32, sym_in=sym)
    call assert_ok(err, "H2 1e ON")
    call assert_close(r1_on%populations(1), r1_on%populations(2), 1.0e-14_dp, "H2 1e ON exact pop sym")
    call assert_close(r1_on%populations(1), r1_off%populations(1), 1.0e-13_dp, "H2 1e ON vs OFF pop")
    call assert_close(r1_on%kinetic_tau(1), r1_off%kinetic_tau(1), 1.0e-13_dp, "H2 1e ON vs OFF tau")
    call assert_close(r1_on%v_en(1, 1),     r1_off%v_en(1, 1),     1.0e-13_dp, "H2 1e ON vs OFF ven11")
    call assert_close(r1_on%v_en(2, 2),     r1_on%v_en(1, 1),      1.0e-14_dp, "H2 1e ON exact ven sym")
    call assert_close(r1_on%dipoles(3, 2), -r1_on%dipoles(3, 1),   1.0e-14_dp, "H2 1e ON exact dip sym")

    ! Direct Coulomb ON vs OFF
    allocate(rho_tot(quad%nq), ra(quad%nq), rb(quad%nq))
    call eval_density_batch(bas, st, quad%x(:, 1:quad%nq), ra, rb)
    rho_tot = ra + rb
    deallocate(ra, rb)

    call compute_direct_coulomb_matrix(quad, rho_tot, rho_tot, r1_off%basin_ids(1:2), 2_i32, j_off, err)
    call assert_ok(err, "H2 direct J OFF")
    call compute_direct_coulomb_matrix(quad, rho_tot, rho_tot, r1_off%basin_ids(1:2), 2_i32, j_on, err, &
                                       src_basin_mask=sym%is_rep_basin)
    call assert_ok(err, "H2 direct J ON")
    call symmetry_expand_basin_matrix(sym, j_on)
    call assert_close(j_on(1, 1), j_on(2, 2),  1.0e-14_dp, "H2 direct J ON diag sym")
    call assert_close(j_on(1, 1), j_off(1, 1), 1.0e-12_dp, "H2 direct J ON vs OFF diag")
    call assert_close(j_on(1, 2), j_off(1, 2), 1.0e-12_dp, "H2 direct J ON vs OFF offdiag")

    ! FMM Coulomb ON vs OFF (when FMM3D built)
    if (LIBRSBINT_HAS_FMM3D) then
      call compute_fmm_coulomb_matrix(quad, rho_tot, rho_tot, r1_off%basin_ids(1:2), 2_i32, j_off, err, &
                                      eps_fmm=1.0e-7_dp)
      call assert_ok(err, "H2 FMM J OFF")
      call compute_fmm_coulomb_matrix(quad, rho_tot, rho_tot, r1_off%basin_ids(1:2), 2_i32, j_on, err, &
                                      eps_fmm=1.0e-7_dp, src_basin_mask=sym%is_rep_basin)
      call assert_ok(err, "H2 FMM J ON")
      call symmetry_expand_basin_matrix(sym, j_on)
      call assert_close(j_on(1, 1), j_on(2, 2),  1.0e-14_dp, "H2 FMM J ON diag sym")
      call assert_close(j_on(1, 1), j_off(1, 1), 1.0e-7_dp,  "H2 FMM J ON vs OFF diag")
      call assert_close(j_on(1, 2), j_off(1, 2), 1.0e-7_dp,  "H2 FMM J ON vs OFF offdiag")
    end if
    deallocate(rho_tot)

    ! HF Exchange ON vs OFF (Direct + FMM when built)
    call compute_hf_exchange_matrix(quad, bas, st, r1_off%basin_ids(1:2), 2_i32, x_off, err, &
                                    backend=COULOMB_BACKEND_DIRECT, loc_idx_out=loc_off, deloc_mat_out=del_off)
    call assert_ok(err, "H2 HF X OFF")
    call compute_hf_exchange_matrix(quad, bas, st, r1_off%basin_ids(1:2), 2_i32, x_on, err, &
                                    backend=COULOMB_BACKEND_DIRECT, loc_idx_out=loc_on, deloc_mat_out=del_on, &
                                    sym_in=sym)
    call assert_ok(err, "H2 HF X ON")
    call assert_close(x_on(1, 1), x_on(2, 2),  1.0e-14_dp, "H2 HF X ON diag sym")
    call assert_close(x_on(1, 1), x_off(1, 1), 1.0e-12_dp, "H2 HF X ON vs OFF diag")
    call assert_close(x_on(1, 2), x_off(1, 2), 1.0e-12_dp, "H2 HF X ON vs OFF offdiag")
    call assert_close(loc_on(1),  loc_on(2),   1.0e-14_dp, "H2 HF loc ON sym")

    if (LIBRSBINT_HAS_FMM3D) then
      call compute_hf_exchange_matrix(quad, bas, st, r1_off%basin_ids(1:2), 2_i32, x_off, err, &
                                      backend=COULOMB_BACKEND_FMM, eps_fmm=1.0e-7_dp)
      call assert_ok(err, "H2 FMM X OFF")
      call compute_hf_exchange_matrix(quad, bas, st, r1_off%basin_ids(1:2), 2_i32, x_on, err, &
                                      backend=COULOMB_BACKEND_FMM, eps_fmm=1.0e-7_dp, sym_in=sym)
      call assert_ok(err, "H2 FMM X ON")
      call assert_close(x_on(1, 1), x_on(2, 2),  1.0e-14_dp, "H2 FMM X ON diag sym")
      call assert_close(x_on(1, 1), x_off(1, 1), 1.0e-7_dp,  "H2 FMM X ON vs OFF diag")
      call assert_close(x_on(1, 2), x_off(1, 2), 1.0e-7_dp,  "H2 FMM X ON vs OFF offdiag")
    end if

    call symmetry_clear(sym)
  end subroutine test_h2_symmetry_on_off_parity

  subroutine test_molsymm_native_adapter()
    type(molsymm_info_t) :: info
    type(error_t) :: err
    integer(i32) :: z_h2o(3), z_ch4(5)
    real(dp) :: xyz_h2o(3, 3), xyz_sym(3, 3), xyz_ch4(3, 5), a, rmsd
    integer(c_int32_t) :: rc, ord_c, sig_c, nops_c, norb_c
    integer(c_int32_t), target :: z_c(3), is_rep_c(3)
    real(c_double) :: q_c(3), xyz_c(9)
    integer(c_int64_t) :: sys_h
    character(kind=c_char) :: pg_c(32)

    z_h2o = [8_i32, 1_i32, 1_i32]
    xyz_h2o(:, 1) = [0.0_dp,  0.0_dp,  0.22_dp]
    xyz_h2o(:, 2) = [0.0_dp,  1.43_dp, -0.89_dp]
    xyz_h2o(:, 3) = [0.0_dp, -1.43_dp, -0.89_dp]

    if (.not. molsymm_is_available()) then
      call molsymm_analyze_system(3_i32, z_h2o, xyz_h2o, 1.0e-3_dp, info, err)
      if (err%code /= LIBRSBINT_ERR_NOT_BUILT) error stop "Expected NOT_BUILT without libmolsymm"
      return
    end if

    call molsymm_analyze_system(3_i32, z_h2o, xyz_h2o, 2.0e-3_dp, info, err)
    call assert_ok(err, "molsymm_analyze_system H2O")
    if (trim(info%point_group) /= "C2v" .or. info%order /= 4_i32 .or. info%n_atom_orbits /= 2_i32) then
      error stop "Expected H2O C2v (order 4, 2 atom orbits)"
    end if
    call molsymm_info_clear(info)

    ! Td CH4
    a = 2.06_dp / sqrt(3.0_dp)
    z_ch4 = [6_i32, 1_i32, 1_i32, 1_i32, 1_i32]
    xyz_ch4(:, 1) = [ 0.0_dp,  0.0_dp,  0.0_dp]
    xyz_ch4(:, 2) = [ a,       a,       a]
    xyz_ch4(:, 3) = [ a,      -a,      -a]
    xyz_ch4(:, 4) = [-a,       a,      -a]
    xyz_ch4(:, 5) = [-a,      -a,       a]
    call molsymm_analyze_system(5_i32, z_ch4, xyz_ch4, 2.0e-3_dp, info, err)
    call assert_ok(err, "molsymm_analyze_system CH4")
    if (trim(info%point_group) /= "Td" .or. info%order /= 24_i32 .or. info%n_atom_orbits /= 2_i32) then
      error stop "Expected CH4 Td (order 24, 2 atom orbits)"
    end if
    call molsymm_info_clear(info)

    ! Symmetrize slightly perturbed H2O
    xyz_h2o(2, 2) = xyz_h2o(2, 2) + 1.0e-3_dp
    call molsymm_symmetrize_system(3_i32, z_h2o, xyz_h2o, 1.0e-2_dp, xyz_sym, rmsd, err)
    call assert_ok(err, "molsymm_symmetrize_system H2O")
    if (rmsd <= 0.0_dp .or. rmsd > 2.0e-3_dp) error stop "Unexpected symmetrization RMSD"

    ! Exercise C ABI librsbint_system_symmetry
    rc = librsbint_init()
    if (rc /= LIBRSBINT_OK) error stop "librsbint_init failed"
    z_c = [8_c_int32_t, 1_c_int32_t, 1_c_int32_t]
    q_c = [8.0_c_double, 1.0_c_double, 1.0_c_double]
    xyz_c = [0.0_c_double, 0.0_c_double, 0.22_c_double, &
             0.0_c_double, 1.43_c_double, -0.89_c_double, &
             0.0_c_double, -1.43_c_double, -0.89_c_double]
    rc = librsbint_create_system(3_c_int32_t, z_c, q_c, xyz_c, 0.0_c_double, 1_c_int32_t, sys_h)
    if (rc /= LIBRSBINT_OK) error stop "librsbint_create_system failed"
    rc = c_system_symmetry(sys_h, 2.0e-3_c_double, pg_c, 32_c_int32_t, ord_c, sig_c, &
                           nops_c, norb_c, c_loc(is_rep_c(1)))
    if (rc /= LIBRSBINT_OK) error stop "librsbint_system_symmetry failed"
    if (ord_c /= 4_c_int32_t .or. sig_c /= 2_c_int32_t .or. norb_c /= 2_c_int32_t) then
      error stop "Unexpected C ABI H2O symmetry metadata"
    end if
    rc = librsbint_destroy_handle(sys_h)
    rc = librsbint_finalize()
  end subroutine test_molsymm_native_adapter

end program test_symmetry
