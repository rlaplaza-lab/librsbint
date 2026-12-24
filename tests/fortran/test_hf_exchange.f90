program test_hf_exchange
  use librsbint_kinds,            only: dp, i32, i64
  use librsbint_errors,           only: error_t, LIBRSBINT_ERR_UNSUPPORTED
  use librsbint_basis,            only: gaussian_basis_t, basis_build, NORM_RAW_UNIT
  use librsbint_orbitals,         only: electronic_state_t, state_build
  use librsbint_density,          only: eval_density_batch
  use librsbint_partition,        only: partition_t, IMPLICIT_CUBE, partition_make_implicit
  use librsbint_adaptive,         only: quadrature_t, build_adaptive_quadrature
  use librsbint_coulomb_direct,   only: compute_direct_coulomb_matrix
  use librsbint_fmm_adapter,      only: fmm3d_is_available
  use librsbint_orbital_products, only: compute_basin_overlaps_and_deloc
  use librsbint_exchange_hf,      only: compute_hf_exchange_matrix, &
                                        COULOMB_BACKEND_DIRECT, COULOMB_BACKEND_FMM
  implicit none

  type(error_t) :: err
  type(gaussian_basis_t) :: bas
  type(electronic_state_t) :: st_h, st_he, st_frac
  type(partition_t) :: p_cube
  type(quadrature_t) :: quad
  real(dp) :: s1(1, 1), d1(1, 1), d0(1, 1), c1(1, 1), o1(1), o0(1), ofrac(1)
  real(dp) :: j1(1, 1), x1(1, 1), x1_fmm(1, 1), loc1(1), deloc1(1, 1)
  real(dp) :: bmin(3), bmax(3)
  real(dp), allocatable :: ra(:), rb(:), rtot(:)
  integer(i64) :: bid1(1)

  ! Single normalized 1s Gaussian at origin (alpha = 0.8)
  call basis_build(1_i32, reshape([0.0_dp, 0.0_dp, 0.0_dp], [3, 1]), 1_i32, &
                   [0_i32], [0_i32], [1_i32], [0_i32, 1_i32], [0.8_dp], [1.0_dp], &
                   NORM_RAW_UNIT, bas, err)
  if (.not. err%is_ok()) error stop "basis_build failed"

  bmin = [-5.0_dp, -5.0_dp, -5.0_dp]
  bmax = [ 5.0_dp,  5.0_dp,  5.0_dp]
  bid1 = [1_i64]
  call partition_make_implicit(IMPLICIT_CUBE, bmin, bmax, [0.0_dp, 0.0_dp, 0.0_dp], &
                               [5.0_dp, 5.0_dp, 5.0_dp], p_cube, err, basin_id=1_i64)
  call build_adaptive_quadrature(p_cube, bmin, bmax, quad, err, atol=1.0e-3_dp, &
                                 init_level=3_i32, max_depth=3_i32, max_points=40000_i64, rule_order=4_i32)

  s1(1, 1) = 1.0_dp; d1(1, 1) = 1.0_dp; d0(1, 1) = 0.0_dp
  c1(1, 1) = 1.0_dp; o1(1) = 1.0_dp; o0(1) = 0.0_dp; ofrac(1) = 0.5_dp

  ! 1. Single-electron H-like state: exact self-interaction cancellation J_AA + X_AA == 0!
  call state_build(1_i32, s1, d1, d0, 1.0_dp, 0.0_dp, .false., .false., st_h, err, &
                   mo_coeff_alpha=c1, mo_coeff_beta=c1, mo_occ_alpha=o1, mo_occ_beta=o0)
  if (.not. err%is_ok()) error stop "state_build H failed"

  allocate(ra(quad%nq), rb(quad%nq), rtot(quad%nq))
  call eval_density_batch(bas, st_h, quad%x, ra, rb)
  rtot = ra + rb
  call compute_direct_coulomb_matrix(quad, rtot, rtot, bid1, 1_i32, j1, err)
  call compute_hf_exchange_matrix(quad, bas, st_h, bid1, 1_i32, x1, err, backend=COULOMB_BACKEND_DIRECT)
  if (.not. err%is_ok()) error stop "compute_hf_exchange_matrix H failed"

  if (abs(j1(1, 1) + x1(1, 1)) > 1.0e-10_dp) then
    write(*, '(A,2ES18.10)') "1e self-interaction J + X /= 0: ", j1(1, 1), x1(1, 1)
    error stop "1-electron self-interaction cancellation failed"
  end if

  ! 2. Closed-shell 2-electron He-like state: exact X_AA == -0.5 * J_AA!
  call state_build(1_i32, s1, d1, d1, 1.0_dp, 1.0_dp, .true., .false., st_he, err, &
                   mo_coeff_alpha=c1, mo_occ_alpha=o1)
  if (.not. err%is_ok()) error stop "state_build He failed"

  call eval_density_batch(bas, st_he, quad%x, ra, rb)
  rtot = ra + rb
  call compute_direct_coulomb_matrix(quad, rtot, rtot, bid1, 1_i32, j1, err)
  call compute_hf_exchange_matrix(quad, bas, st_he, bid1, 1_i32, x1, err, backend=COULOMB_BACKEND_DIRECT)
  if (abs(x1(1, 1) + 0.5_dp * j1(1, 1)) > 1.0e-10_dp) then
    write(*, '(A,2ES18.10)') "2e He X vs -0.5 J: ", x1(1, 1), -0.5_dp * j1(1, 1)
    error stop "2-electron single-orbital X == -0.5 * J identity failed"
  end if

  call compute_basin_overlaps_and_deloc(quad, bas, st_he, bid1, 1_i32, loc1, deloc1, err)
  if (abs(loc1(1) - 2.0_dp) > 1.0e-3_dp .or. abs(loc1(1) - 0.5_dp * (sum(quad%w * rtot))**2) > 1.0e-12_dp) then
    write(*, '(A,2ES18.10)') "He loc1 vs N_num: ", loc1(1), sum(quad%w * rtot)
    error stop "He localization index /= 2"
  end if

  ! 3. FMM3D exchange agrees with Direct exchange
  if (fmm3d_is_available()) then
    call compute_hf_exchange_matrix(quad, bas, st_he, bid1, 1_i32, x1_fmm, err, &
                                    backend=COULOMB_BACKEND_FMM, eps_fmm=1.0e-8_dp)
    if (.not. err%is_ok()) error stop "FMM exchange failed"
    if (abs(x1_fmm(1, 1) - x1(1, 1)) > 1.0e-6_dp) error stop "FMM vs Direct exchange mismatch"
  end if

  ! 4. Fractional occupation rejected explicitly by default
  call state_build(1_i32, s1, 0.5_dp * d1, d0, 0.5_dp, 0.0_dp, .false., .false., st_frac, err, &
                   mo_coeff_alpha=c1, mo_coeff_beta=c1, mo_occ_alpha=ofrac, mo_occ_beta=o0)
  call compute_hf_exchange_matrix(quad, bas, st_frac, bid1, 1_i32, x1, err, backend=COULOMB_BACKEND_DIRECT)
  if (err%code /= LIBRSBINT_ERR_UNSUPPORTED) error stop "fractional occupation not rejected by default"

  deallocate(ra, rb, rtot)
  write(*, '(A)') "test_hf_exchange PASSED"
end program test_hf_exchange
