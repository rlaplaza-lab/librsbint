program test_hf_exchange
  use librsbint_kinds,            only: dp, i32, i64
  use librsbint_errors,           only: error_t, LIBRSBINT_ERR_UNSUPPORTED
  use librsbint_basis,            only: gaussian_basis_t
  use librsbint_orbitals,         only: electronic_state_t
  use librsbint_density,          only: eval_density_batch
  use librsbint_partition,        only: partition_t, IMPLICIT_CUBE, partition_make_implicit
  use librsbint_adaptive,         only: quadrature_t, build_adaptive_quadrature
  use librsbint_coulomb_direct,   only: compute_direct_coulomb_matrix
  use librsbint_fmm_adapter,      only: fmm3d_is_available
  use librsbint_orbital_products, only: compute_basin_overlaps_and_deloc
  use librsbint_exchange_hf,      only: compute_hf_exchange_matrix, &
                                        COULOMB_BACKEND_DIRECT, COULOMB_BACKEND_FMM
  use librsbint_test_utils,       only: assert_ok, make_1s_atom_state
  implicit none

  type(error_t) :: err
  type(gaussian_basis_t) :: bas
  type(electronic_state_t) :: st_h, st_he, st_frac
  type(partition_t) :: p_cube
  type(quadrature_t) :: quad
  real(dp) :: j1(1, 1), x1(1, 1), x1_fmm(1, 1), loc1(1), deloc1(1, 1)
  real(dp) :: bmin(3), bmax(3)
  real(dp), allocatable :: ra(:), rb(:), rtot(:)
  integer(i64) :: bid1(1)

  bmin = [-5.0_dp, -5.0_dp, -5.0_dp]
  bmax = [ 5.0_dp,  5.0_dp,  5.0_dp]
  bid1 = [1_i64]
  call partition_make_implicit(IMPLICIT_CUBE, bmin, bmax, [0.0_dp, 0.0_dp, 0.0_dp], &
                               [5.0_dp, 5.0_dp, 5.0_dp], p_cube, err, basin_id=1_i64)
  call assert_ok(err, "cube partition")
  call build_adaptive_quadrature(p_cube, bmin, bmax, quad, err, atol=1.0e-3_dp, &
                                 init_level=3_i32, max_depth=3_i32, max_points=40000_i64, rule_order=4_i32)
  call assert_ok(err, "cube quad")

  ! 1. Single-electron H-like state: exact self-interaction cancellation J_AA + X_AA == 0!
  call make_1s_atom_state(0.8_dp, 1.0_dp, 0.0_dp, .false., bas, st_h, err)
  call assert_ok(err, "make_1s_atom_state H")

  allocate(ra(quad%nq), rb(quad%nq), rtot(quad%nq))
  call eval_density_batch(bas, st_h, quad%x, ra, rb)
  rtot = ra + rb
  call compute_direct_coulomb_matrix(quad, rtot, rtot, bid1, 1_i32, j1, err)
  call assert_ok(err, "direct coulomb H")
  call compute_hf_exchange_matrix(quad, bas, st_h, bid1, 1_i32, x1, err, backend=COULOMB_BACKEND_DIRECT)
  call assert_ok(err, "compute_hf_exchange_matrix H")

  if (abs(j1(1, 1) + x1(1, 1)) > 1.0e-10_dp) then
    write(*, '(A,2ES18.10)') "1e self-interaction J + X /= 0: ", j1(1, 1), x1(1, 1)
    error stop "1-electron self-interaction cancellation failed"
  end if

  ! 2. Closed-shell 2-electron He-like state: exact X_AA == -0.5 * J_AA!
  call make_1s_atom_state(0.8_dp, 1.0_dp, 1.0_dp, .true., bas, st_he, err)
  call assert_ok(err, "make_1s_atom_state He")

  call eval_density_batch(bas, st_he, quad%x, ra, rb)
  rtot = ra + rb
  call compute_direct_coulomb_matrix(quad, rtot, rtot, bid1, 1_i32, j1, err)
  call assert_ok(err, "direct coulomb He")
  call compute_hf_exchange_matrix(quad, bas, st_he, bid1, 1_i32, x1, err, backend=COULOMB_BACKEND_DIRECT)
  call assert_ok(err, "exchange He")
  if (abs(x1(1, 1) + 0.5_dp * j1(1, 1)) > 1.0e-10_dp) then
    write(*, '(A,2ES18.10)') "2e He X vs -0.5 J: ", x1(1, 1), -0.5_dp * j1(1, 1)
    error stop "2-electron single-orbital X == -0.5 * J identity failed"
  end if

  call compute_basin_overlaps_and_deloc(quad, bas, st_he, bid1, 1_i32, loc1, deloc1, err)
  call assert_ok(err, "basin overlaps He")
  if (abs(loc1(1) - 2.0_dp) > 1.0e-3_dp .or. abs(loc1(1) - 0.5_dp * (sum(quad%w * rtot))**2) > 1.0e-12_dp) then
    write(*, '(A,2ES18.10)') "He loc1 vs N_num: ", loc1(1), sum(quad%w * rtot)
    error stop "He localization index /= 2"
  end if

  ! 3. FMM3D exchange agrees with Direct exchange
  if (fmm3d_is_available()) then
    call compute_hf_exchange_matrix(quad, bas, st_he, bid1, 1_i32, x1_fmm, err, &
                                    backend=COULOMB_BACKEND_FMM, eps_fmm=1.0e-8_dp)
    call assert_ok(err, "FMM exchange")
    if (abs(x1_fmm(1, 1) - x1(1, 1)) > 1.0e-6_dp) error stop "FMM vs Direct exchange mismatch"
  end if

  ! 4. Fractional occupation rejected explicitly by default
  call make_1s_atom_state(0.8_dp, 0.5_dp, 0.0_dp, .false., bas, st_frac, err)
  call assert_ok(err, "make_1s_atom_state frac")
  call compute_hf_exchange_matrix(quad, bas, st_frac, bid1, 1_i32, x1, err, backend=COULOMB_BACKEND_DIRECT)
  if (err%code /= LIBRSBINT_ERR_UNSUPPORTED) error stop "fractional occupation not rejected by default"

  deallocate(ra, rb, rtot)
  write(*, '(A)') "test_hf_exchange PASSED"
end program test_hf_exchange
