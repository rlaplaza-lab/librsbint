program test_localization
  use librsbint_kinds,        only: dp, i32, i64
  use librsbint_errors,       only: error_t
  use librsbint_basis,        only: gaussian_basis_t, basis_build, NORM_RAW_UNIT
  use librsbint_orbitals,     only: electronic_state_t, state_build
  use librsbint_field_api,    only: field_t, FIELD_RHO, field_make_electronic
  use librsbint_attractors,   only: partition_from_field
  use librsbint_partition,    only: partition_t, PART_KIND_QTAIM
  use librsbint_adaptive,     only: quadrature_t, build_adaptive_quadrature
  use librsbint_localization, only: localize_occupied_mos_pm
  use librsbint_exchange_hf,  only: compute_hf_exchange_matrix, COULOMB_BACKEND_FMM, COULOMB_BACKEND_DIRECT
  use librsbint_fmm_adapter,  only: fmm3d_is_available
  use librsbint_screening,    only: screening_report_t
  implicit none

  ! 4-atom well-separated H2...H2 chain: two identical H2 dimers separated by 6 bohr.
  ! Deliberately mix the two dimer MOs 50/50 into delocalized canonical-like combinations;
  ! Löwdin Pipek-Mezey must cleanly recover localized dimer MOs, keep X_AB invariant,
  ! and enable pair screening to discard the cross-dimer pair!
  integer(i32), parameter :: NATOM = 4_i32, NSHELL = 4_i32, NMO = 2_i32
  real(dp) :: coords(3, NATOM), exps(4), coeffs(4), s_mat(4, 4), c_deloc(4, NMO), c_loc(4, NMO)
  real(dp) :: occ(NMO), dm(4, 4), r2, alpha, s12, norm_b, inv_s2, oerr
  integer(i32) :: sh_c(NSHELL), sh_l(NSHELL), sh_sph(NSHELL), sh_off(NSHELL + 1)
  integer(i32) :: i, j, nsweeps, bk
  type(gaussian_basis_t)   :: bas
  type(electronic_state_t) :: st
  type(field_t)            :: fld
  type(partition_t)        :: part
  type(quadrature_t)       :: quad
  type(screening_report_t) :: srep_canon, srep_loc
  type(error_t)            :: err
  integer(i64) :: bids(4)
  real(dp) :: x_canon(4, 4), x_loc(4, 4), x_screen(4, 4)
  real(dp) :: loc_c(4), deloc_c(4, 4), loc_l(4), deloc_l(4, 4)
  real(dp) :: diff_x, diff_deloc, diff_scr

  alpha = 0.8_dp
  coords(:, 1) = [-3.7_dp, 0.0_dp, 0.0_dp]
  coords(:, 2) = [-2.3_dp, 0.0_dp, 0.0_dp]
  coords(:, 3) = [ 2.3_dp, 0.0_dp, 0.0_dp]
  coords(:, 4) = [ 3.7_dp, 0.0_dp, 0.0_dp]

  sh_c   = [0_i32, 1_i32, 2_i32, 3_i32]
  sh_l   = [0_i32, 0_i32, 0_i32, 0_i32]
  sh_sph = [1_i32, 1_i32, 1_i32, 1_i32]
  sh_off = [0_i32, 1_i32, 2_i32, 3_i32, 4_i32]
  exps   = [alpha, alpha, alpha, alpha]
  coeffs = [1.0_dp, 1.0_dp, 1.0_dp, 1.0_dp]

  call basis_build(NATOM, coords, NSHELL, sh_c, sh_l, sh_sph, sh_off, exps, coeffs, &
                   NORM_RAW_UNIT, bas, err)
  if (.not. err%is_ok()) error stop "basis_build failed"

  ! Exact analytic s-orbital overlap S_ij = exp(-0.5 * alpha * R_ij^2)
  do j = 1_i32, 4_i32
    do i = 1_i32, 4_i32
      r2 = sum((coords(:, i) - coords(:, j))**2)
      s_mat(i, j) = exp(-0.5_dp * alpha * r2)
    end do
  end do

  ! Build two orthonormal dimer bonding orbitals, then delocalize them +/- 45 deg
  s12    = s_mat(1, 2)
  norm_b = 1.0_dp / sqrt(2.0_dp * (1.0_dp + s12))
  ! Orthogonalize dimer2 against dimer1 via Gram-Schmidt (tiny tail overlap ~ exp(-10))
  c_loc = 0.0_dp
  c_loc(1:2, 1) = norm_b
  c_loc(3:4, 2) = norm_b
  c_loc(:, 2)   = c_loc(:, 2) - dot_product(c_loc(:, 1), matmul(s_mat, c_loc(:, 2))) * c_loc(:, 1)
  c_loc(:, 2)   = c_loc(:, 2) / sqrt(dot_product(c_loc(:, 2), matmul(s_mat, c_loc(:, 2))))

  inv_s2 = 1.0_dp / sqrt(2.0_dp)
  c_deloc(:, 1) = inv_s2 * (c_loc(:, 1) + c_loc(:, 2))
  c_deloc(:, 2) = inv_s2 * (c_loc(:, 1) - c_loc(:, 2))

  occ = [1.0_dp, 1.0_dp]
  dm  = matmul(c_deloc, transpose(c_deloc))

  call state_build(4_i32, s_mat, dm, dm, 2.0_dp, 2.0_dp, .true., .false., st, err, &
                   mo_coeff_alpha=c_deloc, mo_occ_alpha=occ)
  if (.not. err%is_ok()) error stop "state_build failed"

  ! 1. Verify PM localization recovers localized orbitals and exact orthogonality
  call localize_occupied_mos_pm(bas, s_mat, NMO, c_deloc, c_loc, err, &
                                n_sweeps_out=nsweeps, max_ortho_err=oerr)
  if (.not. err%is_ok()) error stop "localize_occupied_mos_pm failed"
  if (oerr > 1.0e-12_dp) error stop "Localization transformation not orthogonal"

  ! Each localized MO should have almost zero amplitude on the opposite dimer
  if (min(maxval(abs(c_loc(3:4, 1))), maxval(abs(c_loc(1:2, 1)))) > 1.0e-3_dp) then
    error stop "PM localization failed to separate the two distant dimers"
  end if

  ! 2. Build small QTAIM quadrature and verify X_AB & deloc invariance + screening speedup
  call field_make_electronic(FIELD_RHO, bas, st, fld, err)
  if (.not. err%is_ok()) error stop "field_make_electronic failed"
  call partition_from_field(PART_KIND_QTAIM, fld, [-6.5_dp, -3.0_dp, -3.0_dp], [6.5_dp, 3.0_dp, 3.0_dp], &
                            part, err, nuc_coords=coords, ngrid_axis=9_i32)
  if (.not. err%is_ok()) error stop "partition_from_field failed"
  call build_adaptive_quadrature(part, [-6.5_dp, -3.0_dp, -3.0_dp], [6.5_dp, 3.0_dp, 3.0_dp], &
                                 quad, err, fld=fld, nuc_coords=coords, atol=5.0e-3_dp, &
                                 init_level=2_i32, max_depth=4_i32, max_points=12000_i64, rule_order=3_i32)
  if (.not. err%is_ok()) error stop "build_adaptive_quadrature failed"

  bids = [1_i64, 2_i64, 3_i64, 4_i64]
  bk = merge(COULOMB_BACKEND_FMM, COULOMB_BACKEND_DIRECT, fmm3d_is_available())

  call compute_hf_exchange_matrix(quad, bas, st, bids, 4_i32, x_canon, err, &
                                  backend=bk, eps_fmm=1.0e-7_dp, eps_screen=0.0_dp, &
                                  localize_mos=.false., screen_report=srep_canon, &
                                  loc_idx_out=loc_c, deloc_mat_out=deloc_c)
  if (.not. err%is_ok()) error stop "Canonical exchange failed"

  call compute_hf_exchange_matrix(quad, bas, st, bids, 4_i32, x_loc, err, &
                                  backend=bk, eps_fmm=1.0e-7_dp, eps_screen=0.0_dp, &
                                  localize_mos=.true., &
                                  loc_idx_out=loc_l, deloc_mat_out=deloc_l)
  if (.not. err%is_ok()) error stop "Localized unscreened exchange failed"

  call compute_hf_exchange_matrix(quad, bas, st, bids, 4_i32, x_screen, err, &
                                  backend=bk, eps_fmm=1.0e-7_dp, eps_screen=1.0e-5_dp, &
                                  localize_mos=.true., screen_report=srep_loc)
  if (.not. err%is_ok()) error stop "Localized screened exchange failed"

  diff_x     = maxval(abs(x_canon - x_loc))
  diff_deloc = max(maxval(abs(loc_c - loc_l)), maxval(abs(deloc_c - deloc_l)))
  diff_scr   = maxval(abs(x_canon - x_screen))

  if (diff_x > 1.0e-6_dp) then
    write(*, '(A,ES12.4)') "Localized vs canonical X_AB mismatch: ", diff_x
    error stop "Unitary invariance of X_AB failed"
  end if
  if (diff_deloc > 1.0e-11_dp) then
    write(*, '(A,ES12.4)') "Localized vs canonical deloc mismatch: ", diff_deloc
    error stop "Unitary invariance of deloc failed"
  end if
  if (srep_loc%n_screened < 1_i32) then
    error stop "Expected at least 1 cross-dimer pair screened after PM localization"
  end if
  if (diff_scr > 1.0e-5_dp) then
    write(*, '(A,ES12.4)') "Screened localized X_AB exceeded budget: ", diff_scr
    error stop "Screened exchange accuracy check failed"
  end if

  write(*, '(A,I3,A,I2,A,I2,A,ES10.2,A,ES10.2,A)') "test_localization PASSED (sweeps=", nsweeps, &
    ", kept=", srep_loc%n_kept, "/", srep_loc%n_total, ", inv_err=", diff_x, ", scr_err=", diff_scr, ")"
end program test_localization
