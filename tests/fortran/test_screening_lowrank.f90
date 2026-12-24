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
                                   screen_pairs_by_energy_bound
  use librsbint_rdm,         only: RDM_ORDER_CHEMIST, rdm2_factors_t, rdm2_validate_and_factorize, &
                                   compute_rdm2_basin_matrix
  use librsbint_lowrank,     only: lowrank_report_t, compress_rdm2_factors_energy_audited, &
                                   pivoted_cholesky_psd
  implicit none

  type(error_t) :: err
  type(gaussian_basis_t) :: bas
  type(electronic_state_t) :: st
  type(partition_t) :: part
  type(quadrature_t) :: quad
  type(screening_report_t) :: srep
  type(rdm2_factors_t) :: fac_full, fac_comp
  type(lowrank_report_t) :: lrep

  ! Two well-separated He atoms (R = 8.0 bohr): cross-orbital overlap pair (1,2) is exponentially tiny!
  real(dp) :: coords(3, 2), exps(2), coeffs(2), s_mat(2, 2), dm_a(2, 2), mo_c(2, 2), mo_o(2)
  real(dp) :: bmin(3), bmax(3), x_exact(1, 1), x_screened(1, 1), actual_err
  real(dp) :: dm1(2, 2), dm2(2, 2, 2, 2), w_full(1, 1), w_comp(1, 1), e_bound_g, e_exact_g
  real(dp), allocatable :: g_vals(:), mo_grid(:,:), l_chol(:,:)
  real(dp) :: a_psd(4, 4), a_rec(4, 4), max_res
  integer(i64) :: bids(1), q
  integer(i32) :: rank_c
  real(dp) :: alpha, r_sep, s12

  alpha = 1.2_dp
  r_sep = 8.0_dp
  coords(:, 1) = [0.0_dp, 0.0_dp, -0.5_dp * r_sep]
  coords(:, 2) = [0.0_dp, 0.0_dp,  0.5_dp * r_sep]
  exps   = [alpha, alpha]
  coeffs = [1.0_dp, 1.0_dp]

  call basis_build(2_i32, coords, 2_i32, [0_i32, 1_i32], [0_i32, 0_i32], [1_i32, 1_i32], &
                   [0_i32, 1_i32, 2_i32], exps, coeffs, NORM_RAW_UNIT, bas, err)
  if (.not. err%is_ok()) error stop "basis_build failed"

  ! Exact overlap of two normalized 1s Gaussians separated by R: S12 = exp(-0.5 * alpha * R^2)
  s12 = exp(-0.5_dp * alpha * r_sep * r_sep)
  s_mat = reshape([1.0_dp, s12, s12, 1.0_dp], [2, 2])
  ! Localized orthogonalized orbitals (virtually identical to AO 1 and AO 2 since s12 ~ 2e-17)
  mo_c = reshape([1.0_dp, 0.0_dp, 0.0_dp, 1.0_dp], [2, 2])
  mo_o = [1.0_dp, 1.0_dp]
  dm_a = matmul(mo_c, transpose(mo_c))

  call state_build(2_i32, s_mat, dm_a, dm_a, 2.0_dp, 2.0_dp, .true., .false., st, err, &
                   mo_coeff_alpha=mo_c, mo_occ_alpha=mo_o)
  if (.not. err%is_ok()) error stop "state_build failed"

  bmin = [-4.0_dp, -4.0_dp, -8.0_dp]
  bmax = [ 4.0_dp,  4.0_dp,  8.0_dp]
  bids = [1_i64]
  call partition_make_implicit(IMPLICIT_CUBE, bmin, bmax, [0.0_dp, 0.0_dp, 0.0_dp], &
                               [4.0_dp, 4.0_dp, 8.0_dp], part, err, basin_id=1_i64)
  call build_adaptive_quadrature(part, bmin, bmax, quad, err, atol=5.0e-3_dp, &
                                 init_level=2_i32, max_depth=2_i32, max_points=6000_i64, rule_order=4_i32)
  if (.not. err%is_ok()) error stop "quad build failed"

  ! 1. Verify rigorous L1-L2 Coulomb energy bound >= exact analytic Gaussian self-energy
  ! For rho(r) = (2*alpha/pi)^(3/2) exp(-2*alpha*r^2), 0.5*int int rho(1)rho(2)/r12 = sqrt(alpha / pi)
  allocate(g_vals(quad%nq))
  do q = 1_i64, quad%nq
    g_vals(q) = (2.0_dp * alpha / PI)**1.5_dp * exp(-2.0_dp * alpha * sum((quad%x(:, q) - coords(:, 1))**2))
  end do
  e_exact_g = sqrt(alpha / PI)
  e_bound_g = pair_coulomb_energy_bound(quad%nq, quad%w(1:quad%nq), g_vals, 1.0_dp)
  if (e_bound_g < e_exact_g) then
    print *, "Bound violation:", e_bound_g, e_exact_g
    error stop "L1-L2 Coulomb upper bound must exceed exact self-energy"
  end if
  print '(A,F10.6,A,F10.6)', "  Rigorous Coulomb bound=", e_bound_g, " >= exact=", e_exact_g
  deallocate(g_vals)

  ! 2. Verify screened HF exchange drops the distant (1,2) pair while certifying exact energy error <= budget
  call compute_hf_exchange_matrix(quad, bas, st, bids, 1_i32, x_exact, err, &
                                  backend=COULOMB_BACKEND_DIRECT, eps_screen=0.0_dp)
  call compute_hf_exchange_matrix(quad, bas, st, bids, 1_i32, x_screened, err, &
                                  backend=COULOMB_BACKEND_DIRECT, eps_screen=1.0e-6_dp, screen_report=srep)
  if (.not. err%is_ok()) error stop "Screened HF exchange failed"
  actual_err = 0.5_dp * abs(x_exact(1, 1) - x_screened(1, 1))
  if (srep%n_screened /= 1_i32) error stop "Expected distant cross-pair (1,2) to be screened"
  if (actual_err > srep%discarded_energy_bound + 1.0e-12_dp) error stop "Actual error exceeded certified bound"
  if (actual_err > 1.0e-6_dp) error stop "Actual screened error exceeded budget"
  print '(A,I0,A,I0,A,ES10.2,A,ES10.2)', "  HF screening: kept=", srep%n_kept, "/", srep%n_total, &
        ", actual_dE=", actual_err, " <= bound=", srep%discarded_energy_bound

  ! 3. Energy-audited low-rank compression of 2-RDM factors on the separated dimer
  dm1 = 0.0_dp; dm1(1, 1) = 2.0_dp; dm1(2, 2) = 2.0_dp
  dm2 = 0.0_dp
  ! Exact closed-shell HF 2-RDM for 2 doubly occupied orbitals (N=4):
  ! D2(p,q,r,s) = D1(p,q)D1(r,s) - 0.5*D1(p,s)D1(r,q)
  dm2(1, 1, 1, 1) = 2.0_dp; dm2(2, 2, 2, 2) = 2.0_dp
  dm2(1, 1, 2, 2) = 4.0_dp; dm2(2, 2, 1, 1) = 4.0_dp
  dm2(1, 2, 2, 1) = -2.0_dp; dm2(2, 1, 1, 2) = -2.0_dp

  call rdm2_validate_and_factorize(2_i32, 4.0_dp, dm1, dm2, RDM_ORDER_CHEMIST, &
                                   .true., 1.0e-12_dp, 1.0e-10_dp, fac_full, err)
  if (.not. err%is_ok()) error stop "Dimer 2-RDM factorization failed"

  allocate(mo_grid(quad%nq, 2))
  do q = 1_i64, quad%nq
    mo_grid(q, 1) = (2.0_dp * alpha / PI)**0.75_dp * exp(-alpha * sum((quad%x(:, q) - coords(:, 1))**2))
    mo_grid(q, 2) = (2.0_dp * alpha / PI)**0.75_dp * exp(-alpha * sum((quad%x(:, q) - coords(:, 2))**2))
  end do

  call compress_rdm2_factors_energy_audited(quad%nq, quad%w(1:quad%nq), mo_grid, fac_full, &
                                            1.0e-6_dp, fac_comp, lrep, err)
  if (.not. err%is_ok()) error stop "Energy-audited compression failed"
  if (lrep%compressed_rank >= lrep%original_rank) error stop "Expected rank reduction on separated dimer"

  call compute_rdm2_basin_matrix(quad, bas, st, fac_full, bids, 1_i32, w_full, err, backend=0_i32)
  call compute_rdm2_basin_matrix(quad, bas, st, fac_comp, bids, 1_i32, w_comp, err, backend=0_i32)
  actual_err = 0.5_dp * abs(w_full(1, 1) - w_comp(1, 1))
  if (actual_err > 1.0e-6_dp) error stop "Compressed 2-RDM energy error exceeded budget"
  print '(A,I0,A,I0,A,ES10.2)', "  Low-rank 2-RDM compression: rank ", lrep%original_rank, &
        " -> ", lrep%compressed_rank, ", actual_dE=", actual_err
  deallocate(mo_grid)

  ! 4. Pivoted Cholesky on rank-2 4x4 PSD Gram matrix
  a_psd = 0.0_dp
  a_psd(:, 1) = [1.0_dp, 0.5_dp, 0.2_dp, 0.1_dp]
  a_psd = matmul(reshape([1.0_dp, 0.5_dp, 0.2_dp, 0.1_dp, 0.0_dp, 0.8_dp, -0.3_dp, 0.4_dp], [4, 2]), &
                 transpose(reshape([1.0_dp, 0.5_dp, 0.2_dp, 0.1_dp, 0.0_dp, 0.8_dp, -0.3_dp, 0.4_dp], [4, 2])))
  call pivoted_cholesky_psd(4_i32, a_psd, 1.0e-12_dp, 4_i32, l_chol, rank_c, max_res, err)
  if (.not. err%is_ok() .or. rank_c /= 2_i32) error stop "Pivoted Cholesky failed to detect exact rank 2"
  a_rec = matmul(l_chol(:, 1:rank_c), transpose(l_chol(:, 1:rank_c)))
  if (maxval(abs(a_rec - a_psd)) > 1.0e-12_dp) error stop "Pivoted Cholesky reconstruction error too large"
  deallocate(l_chol)

  print '(A)', "test_screening_lowrank: ALL PASSED"
end program test_screening_lowrank
