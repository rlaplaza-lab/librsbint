program test_screening_lowrank
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_constants,   only: PI
  use librsbint_errors,      only: error_t
  use librsbint_basis,       only: gaussian_basis_t, basis_build, NORM_RAW_UNIT
  use librsbint_orbitals,    only: electronic_state_t, state_build
  use librsbint_partition,   only: partition_t, IMPLICIT_CUBE, partition_make_implicit
  use librsbint_adaptive,    only: quadrature_t, build_adaptive_quadrature
  use librsbint_exchange_hf, only: compute_hf_exchange_matrix, COULOMB_BACKEND_DIRECT
  use librsbint_screening,   only: screening_report_t, pair_coulomb_energy_bound, &
                                   pair_product_energy_bound
  use librsbint_test_utils,  only: assert_ok, assert_close
  implicit none

  type(error_t) :: err
  type(gaussian_basis_t) :: bas
  type(electronic_state_t) :: st
  type(partition_t) :: part
  type(quadrature_t) :: quad
  type(screening_report_t) :: srep

  ! Two well-separated He atoms (R = 8.0 bohr): cross-orbital overlap pair (1,2) is exponentially tiny
  real(dp) :: coords(3, 2), exps(2), coeffs(2), s_mat(2, 2), dm_a(2, 2), mo_c(2, 2), mo_o(2)
  real(dp) :: bmin(3), bmax(3), x_exact(1, 1), x_screened(1, 1), actual_err
  real(dp) :: e_bound_g, e_bound_prod, e_exact_g
  real(dp), allocatable :: g_vals(:), orb_vals(:)
  integer(i64) :: bids(1), q
  real(dp) :: alpha, r_sep, s12

  alpha = 1.2_dp
  r_sep = 8.0_dp
  coords(:, 1) = [0.0_dp, 0.0_dp, -0.5_dp * r_sep]
  coords(:, 2) = [0.0_dp, 0.0_dp,  0.5_dp * r_sep]
  exps   = [alpha, alpha]
  coeffs = [1.0_dp, 1.0_dp]

  call basis_build(2_i32, coords, 2_i32, [0_i32, 1_i32], [0_i32, 0_i32], [1_i32, 1_i32], &
                   [0_i32, 1_i32, 2_i32], exps, coeffs, NORM_RAW_UNIT, bas, err)
  call assert_ok(err, "basis_build")

  s12 = exp(-0.5_dp * alpha * r_sep * r_sep)
  s_mat = reshape([1.0_dp, s12, s12, 1.0_dp], [2, 2])
  mo_c  = reshape([1.0_dp, 0.0_dp, 0.0_dp, 1.0_dp], [2, 2])
  mo_o  = [1.0_dp, 1.0_dp]
  dm_a  = matmul(mo_c, transpose(mo_c))

  call state_build(2_i32, s_mat, dm_a, dm_a, 2.0_dp, 2.0_dp, .true., .false., st, err, &
                   mo_coeff_alpha=mo_c, mo_occ_alpha=mo_o)
  call assert_ok(err, "state_build")

  bmin = [-4.0_dp, -4.0_dp, -8.0_dp]
  bmax = [ 4.0_dp,  4.0_dp,  8.0_dp]
  bids = [1_i64]
  call partition_make_implicit(IMPLICIT_CUBE, bmin, bmax, [0.0_dp, 0.0_dp, 0.0_dp], &
                               [4.0_dp, 4.0_dp, 8.0_dp], part, err, basin_id=1_i64)
  call assert_ok(err, "cube partition")
  call build_adaptive_quadrature(part, bmin, bmax, quad, err, atol=5.0e-3_dp, &
                                 init_level=2_i32, max_depth=2_i32, max_points=6000_i64, rule_order=4_i32)
  call assert_ok(err, "quad build")

  ! 1. Verify rigorous L1-L2 Coulomb energy bound >= exact analytic Gaussian self-energy
  allocate(g_vals(quad%nq), orb_vals(quad%nq))
  do q = 1_i64, quad%nq
    orb_vals(q) = (2.0_dp * alpha / PI)**0.75_dp * exp(-alpha * sum((quad%x(:, q) - coords(:, 1))**2))
    g_vals(q)   = orb_vals(q) * orb_vals(q)
  end do
  e_exact_g    = sqrt(alpha / PI)
  e_bound_g    = pair_coulomb_energy_bound(quad%nq, quad%w(1:quad%nq), g_vals, 1.0_dp)
  e_bound_prod = pair_product_energy_bound(quad%nq, quad%w(1:quad%nq), orb_vals, orb_vals, 1.0_dp, 1.0_dp)
  if (e_bound_g < e_exact_g) error stop "L1-L2 Coulomb upper bound must exceed exact self-energy"
  call assert_close(e_bound_prod, e_bound_g, 1.0e-13_dp, "pair_product_energy_bound matches pair_coulomb_energy_bound")
  print '(A,F10.6,A,F10.6)', "  Rigorous Coulomb bound=", e_bound_g, " >= exact=", e_exact_g
  deallocate(g_vals, orb_vals)

  ! 2. Verify screened HF exchange drops the distant (1,2) pair while certifying exact energy error <= budget
  call compute_hf_exchange_matrix(quad, bas, st, bids, 1_i32, x_exact, err, &
                                  backend=COULOMB_BACKEND_DIRECT, eps_screen=0.0_dp)
  call assert_ok(err, "unscreened HF exchange")
  call compute_hf_exchange_matrix(quad, bas, st, bids, 1_i32, x_screened, err, &
                                  backend=COULOMB_BACKEND_DIRECT, eps_screen=1.0e-6_dp, screen_report=srep)
  call assert_ok(err, "screened HF exchange")
  actual_err = 0.5_dp * abs(x_exact(1, 1) - x_screened(1, 1))
  if (srep%n_screened /= 1_i32) error stop "Expected distant cross-pair (1,2) to be screened"
  if (actual_err > srep%discarded_energy_bound + 1.0e-12_dp) error stop "Actual error exceeded certified bound"
  if (actual_err > 1.0e-6_dp) error stop "Actual screened error exceeded budget"
  print '(A,I0,A,I0,A,ES10.2,A,ES10.2)', "  HF screening: kept=", srep%n_kept, "/", srep%n_total, &
        ", actual_dE=", actual_err, " <= bound=", srep%discarded_energy_bound

  print '(A)', "test_screening_lowrank: ALL PASSED"
end program test_screening_lowrank
