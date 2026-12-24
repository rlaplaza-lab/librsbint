program test_fmm_adapter
  use librsbint_kinds,          only: dp, i32, i64
  use librsbint_constants,      only: PI
  use librsbint_errors,         only: error_t
  use librsbint_timers,         only: perf_counters_t, peak_rss_mb, estimate_coulomb_memory_mb
  use librsbint_field_api,      only: field_t, field_make_analytic_gauss, field_eval_batch
  use librsbint_partition,      only: partition_t, PART_KIND_GRADIENT_FIELD
  use librsbint_attractors,     only: partition_from_field
  use librsbint_adaptive,       only: quadrature_t, build_adaptive_quadrature
  use librsbint_nearfield,      only: nearfield_kernel_t, nearfield_kernel_init
  use librsbint_coulomb_direct, only: compute_direct_coulomb_matrix
  use librsbint_fmm_adapter,    only: fmm3d_is_available, fmm_eval_potentials_vec, &
                                      compute_fmm_coulomb_matrix
  implicit none

  type(error_t) :: err
  type(perf_counters_t) :: perf
  type(nearfield_kernel_t) :: kern
  type(field_t), target :: f_g2
  type(partition_t) :: p_g2
  type(quadrature_t) :: quad

  real(dp) :: pts2(3, 2), chg2(2, 2), pot2(2, 2), r12
  real(dp) :: pts64(3, 64), chg64(3, 64), pot64(3, 64), ref64(3, 64), dvec(3), dist
  real(dp) :: centers(3, 2), alphas(2), amps(2), bmin(3), bmax(3)
  real(dp) :: j_dir(2, 2), j_fmm(2, 2), max_diff, mem_est
  real(dp), allocatable :: rho(:)
  integer(i64) :: bid2(2)
  integer(i32) :: i, j, d

  if (.not. fmm3d_is_available()) then
    write(*, '(A)') "test_fmm_adapter SKIPPED (FMM3D not built)"
    stop 0
  end if

  ! 1. Exact 2-point analytic check of 4*pi Laplace kernel normalization
  pts2(:, 1) = [0.0_dp, 0.0_dp, 0.0_dp]
  pts2(:, 2) = [1.5_dp, -2.0_dp, 0.0_dp] ! distance = 2.5
  r12 = 2.5_dp
  chg2(:, 1) = [1.0_dp, -2.0_dp]
  chg2(:, 2) = [3.0_dp,  0.5_dp]
  call fmm_eval_potentials_vec(2_i64, pts2, 2_i32, chg2, 1.0e-12_dp, pot2, err)
  if (.not. err%is_ok()) error stop "fmm_eval_potentials_vec 2-pt failed"

  if (abs(pot2(1, 1) - 3.0_dp / r12) > 1.0e-11_dp .or. &
      abs(pot2(1, 2) - 1.0_dp / r12) > 1.0e-11_dp .or. &
      abs(pot2(2, 1) - 0.5_dp / r12) > 1.0e-11_dp .or. &
      abs(pot2(2, 2) - (-2.0_dp / r12)) > 1.0e-11_dp) then
    write(*, '(A,4ES16.8)') "2-point FMM normalization mismatch: ", pot2
    error stop "FMM 4*pi normalization check failed"
  end if

  ! 2. 64-point multi-density (nd=3) vector potential check vs direct O(N^2) sum
  do i = 1_i32, 64_i32
    pts64(1, i) = sin(real(i, dp) * 1.1_dp) * 2.0_dp
    pts64(2, i) = cos(real(i, dp) * 0.7_dp) * 2.0_dp
    pts64(3, i) = sin(real(i, dp) * 0.3_dp) * 1.5_dp
    chg64(1, i) = real(i, dp) * 0.01_dp
    chg64(2, i) = -cos(real(i, dp))
    chg64(3, i) = sin(real(i, dp) * 2.0_dp)
  end do

  call fmm_eval_potentials_vec(64_i64, pts64, 3_i32, chg64, 1.0e-10_dp, pot64, err)
  if (.not. err%is_ok()) error stop "fmm_eval_potentials_vec 64-pt failed"

  ref64 = 0.0_dp
  do i = 1_i32, 64_i32
    do j = 1_i32, 64_i32
      if (i == j) cycle
      dvec = pts64(:, i) - pts64(:, j)
      dist = sqrt(sum(dvec * dvec))
      do d = 1_i32, 3_i32
        ref64(d, i) = ref64(d, i) + chg64(d, j) / dist
      end do
    end do
  end do
  max_diff = maxval(abs(pot64 - ref64))
  if (max_diff > 1.0e-8_dp) then
    write(*, '(A,ES14.6)') "64-pt multi-density FMM max diff: ", max_diff
    error stop "64-pt FMM accuracy check failed"
  end if

  ! 3. Full continuous-cell Coulomb matrix J_AB: FMM3D + near-field vs M4 Direct reference
  centers(:, 1) = [0.0_dp, 0.0_dp, -1.5_dp]
  centers(:, 2) = [0.0_dp, 0.0_dp,  1.5_dp]
  alphas = [2.0_dp, 2.0_dp]
  amps   = [(2.0_dp / PI)**1.5_dp, (2.0_dp / PI)**1.5_dp]
  bmin   = [-4.0_dp, -4.0_dp, -5.0_dp]
  bmax   = [ 4.0_dp,  4.0_dp,  5.0_dp]
  bid2   = [1_i64, 2_i64]

  call field_make_analytic_gauss(centers, alphas, amps, f_g2, err)
  call partition_from_field(PART_KIND_GRADIENT_FIELD, f_g2, bmin, bmax, p_g2, err, ngrid_axis=9_i32)
  call build_adaptive_quadrature(p_g2, bmin, bmax, quad, err, fld=f_g2, atol=5.0e-4_dp, &
                                 init_level=2_i32, max_depth=3_i32, max_points=40000_i64, rule_order=4_i32)
  call nearfield_kernel_init(4_i32, kern, err)
  allocate(rho(quad%nq))
  call field_eval_batch(f_g2, quad%x, rho, err=err)

  call compute_direct_coulomb_matrix(quad, rho, rho, bid2, 2_i32, j_dir, err, kern_in=kern)
  call compute_fmm_coulomb_matrix(quad, rho, rho, bid2, 2_i32, j_fmm, err, &
                                  eps_fmm=1.0e-8_dp, kern_in=kern, perf=perf)
  deallocate(rho)
  if (.not. err%is_ok()) error stop "compute_fmm_coulomb_matrix failed"

  max_diff = maxval(abs(j_fmm - j_dir))
  mem_est  = estimate_coulomb_memory_mb(quad%nq, 2_i32, .true.)
  write(*, '(A,ES12.4,A,I0,A,F7.2,A,F7.2,A)') "FMM vs Direct max|dJ|=", max_diff, &
    " n_fmm_calls=", perf%n_fmm_calls, " est_MB=", mem_est, " peak_RSS_MB=", peak_rss_mb(), ""
  if (max_diff > 1.0e-6_dp) error stop "FMM continuous-cell J_AB disagrees with M4 direct reference"
  if (abs(j_fmm(1, 2) - j_fmm(2, 1)) > 1.0e-7_dp) error stop "FMM J_AB asymmetry exceeded budget"

  write(*, '(A)') "test_fmm_adapter PASSED"
end program test_fmm_adapter
