program test_cell_fmm
  use librsbint_kinds,          only: dp, i32, i64
  use librsbint_errors,         only: error_t
  use librsbint_config,         only: CUTCELL_MODE_ALL
  use librsbint_field_api,      only: field_t, field_eval_batch
  use librsbint_partition,      only: partition_t, partition_make_implicit, IMPLICIT_SPHERE
  use librsbint_adaptive,       only: quadrature_t, build_adaptive_quadrature
  use librsbint_nearfield,      only: nearfield_kernel_t, nearfield_kernel_init
  use librsbint_coulomb_direct, only: compute_direct_coulomb_matrix
  use librsbint_fmm_adapter,    only: fmm3d_is_available, compute_fmm_coulomb_matrix
  use librsbint_cell_fmm,       only: cell_fmm_tree_t, cell_fmm_tree_build, cell_fmm_tree_destroy, &
                                      compute_cell_fmm_coulomb_matrix, &
                                      compute_cell_fmm_pair_batch_coulomb
  use librsbint_timers,         only: perf_counters_t, wall_time_sec
  use librsbint_test_utils,     only: assert_ok, assert_close, make_double_gauss_quad
  implicit none

  type(error_t)            :: err
  type(field_t), target    :: f_g2
  type(partition_t)        :: part
  type(quadrature_t)       :: quad
  type(nearfield_kernel_t) :: kern
  type(cell_fmm_tree_t)    :: tree
  type(perf_counters_t)    :: perf1, perfb
  real(dp)                 :: bmin(3), bmax(3), c1(3), rad(3)
  integer(i64)             :: bids(2)
  real(dp), allocatable    :: rho(:), f_vals(:), g_vals(:), p_vals(:,:)
  real(dp)                 :: p_w(4), j_dir(2, 2), j_fmm(2, 2), j_fmm3d(2, 2), j_tight(2, 2), j_sym(2, 2)
  real(dp)                 :: x_dir(2, 2), x_fmm(2, 2), j_tmp(2, 2)
  real(dp)                 :: r1(3), r2(3), d1, d2, diff_std, diff_tgh, diff_batch, t0, t1, t_dir, t_fmm, t_tree, t_bdir, t_bfmm
  integer(i64)             :: q
  integer(i32)             :: k
  logical                  :: sym_mask(2)

  ! 1. Real 2-basin gradient-flow adaptive octree WITH nuclear beta-spheres + PoU
  call make_double_gauss_quad(1.0_dp, 1.8_dp, 1.0e-3_dp, 4_i32, 40000_i64, f_g2, part, quad, err)
  call assert_ok(err, "make_double_gauss_quad")

  bids = [part%basins(1)%id, part%basins(2)%id]
  allocate(rho(quad%nq), f_vals(quad%nq), g_vals(quad%nq), p_vals(quad%nq, 4))
  call field_eval_batch(f_g2, quad%x(:, 1:quad%nq), rho, err=err)
  call assert_ok(err, "field_eval_batch")

  r1 = [-0.90_dp,  0.0_dp, 0.0_dp]
  r2 = [ 0.90_dp,  0.0_dp, 0.0_dp]
  do q = 1_i64, quad%nq
    d1 = sum((quad%x(:, q) - r1)**2)
    d2 = sum((quad%x(:, q) - r2)**2)
    f_vals(q)   = rho(q)
    g_vals(q)   = 0.7_dp * exp(-0.9_dp * d1) + 1.4_dp * exp(-1.3_dp * d2)
    p_vals(q,1) = exp(-1.0_dp * d1)
    p_vals(q,2) = exp(-1.2_dp * d2)
    p_vals(q,3) = exp(-0.7_dp * d1) * exp(-0.7_dp * d2) * (1.0_dp + 0.3_dp * quad%x(2, q))
    p_vals(q,4) = (quad%x(1, q) - 0.1_dp) * exp(-0.6_dp * (d1 + 0.5_dp * d2))
  end do
  p_w = [-1.0_dp, -1.5_dp, -2.0_dp, 0.75_dp]

  call nearfield_kernel_init(quad%rule_order, kern, err)
  call assert_ok(err, "nearfield_kernel_init")

  ! Reference direct Coulomb
  t0 = wall_time_sec()
  call compute_direct_coulomb_matrix(quad, f_vals, g_vals, bids, 2_i32, j_dir, err, kern_in=kern)
  t_dir = wall_time_sec() - t0
  call assert_ok(err, "compute_direct_coulomb_matrix")

  ! Standard Cell-FMM (eps = 5e-6 -> L=8, Lsum=11, theta=0.58)
  t0 = wall_time_sec()
  call cell_fmm_tree_build(quad, 5.0e-6_dp, tree, err)
  t_tree = wall_time_sec() - t0
  call assert_ok(err, "cell_fmm_tree_build std")
  if (.not. tree%ready .or. tree%n_far_dir <= 0_i32) error stop "cell_fmm_tree_build empty far_list"

  t0 = wall_time_sec()
  call compute_cell_fmm_coulomb_matrix(quad, f_vals, g_vals, bids, 2_i32, j_fmm, err, &
                                       eps_fmm=5.0e-6_dp, kern_in=kern, tree_in=tree, perf=perf1)
  t_fmm = wall_time_sec() - t0
  call assert_ok(err, "compute_cell_fmm_coulomb_matrix std")
  diff_std = maxval(abs(j_fmm - j_dir))
  write(*,'(A,ES10.3,A,F7.4,A,F7.4,A,F7.4,A,F7.4,A,F7.4,A,I0)') "Cell-FMM std max|dJ|=", diff_std, &
    " t_tree=", t_tree, "s t_fmm=", t_fmm, "s (far=", perf1%t_fmm_solve, "s near+mid=", perf1%t_nearfield, &
    "s) t_dir=", t_dir, "s nc=", quad%ncells
  if (diff_std >= 5.0e-7_dp) error stop "Cell-FMM std parity vs direct exceeded 5e-7"

  ! Symmetry src_basin_mask check: column 1 must match j_fmm(:, 1) to ~1e-12
  sym_mask = [.true., .false.]
  call compute_cell_fmm_coulomb_matrix(quad, f_vals, g_vals, bids, 2_i32, j_sym, err, &
                                       eps_fmm=5.0e-6_dp, kern_in=kern, tree_in=tree, &
                                       src_basin_mask=sym_mask)
  call assert_ok(err, "compute_cell_fmm_coulomb_matrix sym")
  call assert_close(j_sym(1, 1), j_fmm(1, 1), 1.0e-11_dp, "Cell-FMM sym J(1,1) mismatch")
  call assert_close(j_sym(2, 1), j_fmm(2, 1), 1.0e-11_dp, "Cell-FMM sym J(2,1) mismatch")

  ! Multi-pair batch check vs sum of direct solves
  t0 = wall_time_sec()
  x_dir = 0.0_dp
  do k = 1_i32, 4_i32
    call compute_direct_coulomb_matrix(quad, p_vals(:, k), p_vals(:, k), bids, 2_i32, j_tmp, err, kern_in=kern)
    call assert_ok(err, "direct pair solve")
    x_dir = x_dir + p_w(k) * j_tmp
  end do
  t_bdir = wall_time_sec() - t0
  t0 = wall_time_sec()
  x_fmm = 0.0_dp
  call compute_cell_fmm_pair_batch_coulomb(quad, 4_i32, p_vals, p_w, bids, 2_i32, x_fmm, err, &
                                           eps_fmm=5.0e-6_dp, kern_in=kern, tree_in=tree, perf=perfb)
  t_bfmm = wall_time_sec() - t0
  call assert_ok(err, "compute_cell_fmm_pair_batch_coulomb")
  diff_batch = maxval(abs(x_fmm - x_dir))
  write(*,'(A,ES10.3,A,F7.4,A,F7.4,A,F7.4,A,F7.4,A)') "Cell-FMM batch max|dX|=", diff_batch, &
    " t_bfmm=", t_bfmm, "s (far=", perfb%t_fmm_solve, "s near+mid=", perfb%t_nearfield, "s) t_bdir=", t_bdir, "s"
  if (diff_batch >= 5.0e-7_dp) error stop "Cell-FMM pair batch parity vs direct exceeded 5e-7"
  call cell_fmm_tree_destroy(tree)

  ! Tight Cell-FMM (eps = 1e-9 -> L=13, Lsum=17, theta=0.55)
  t0 = wall_time_sec()
  call compute_cell_fmm_coulomb_matrix(quad, f_vals, g_vals, bids, 2_i32, j_tight, err, &
                                       eps_fmm=1.0e-9_dp, kern_in=kern)
  t1 = wall_time_sec() - t0
  call assert_ok(err, "compute_cell_fmm_coulomb_matrix tight")
  diff_tgh = maxval(abs(j_tight - j_dir))
  write(*,'(A,ES10.3,A,F7.4,A)') "Cell-FMM tight max|dJ|=", diff_tgh, " t_tight=", t1, "s"
  if (diff_tgh >= 1.0e-8_dp) error stop "Cell-FMM tight parity vs direct exceeded 1e-8"

  deallocate(rho, f_vals, g_vals, p_vals)

  ! 2. Excised Algoim cut-cell sphere test (verifies erf-regularized cut-cell parity across direct, cell_fmm, fmm3d)
  bmin = [-3.0_dp, -3.0_dp, -3.0_dp]
  bmax = [ 3.0_dp,  3.0_dp,  3.0_dp]
  c1   = [ 0.0_dp,  0.0_dp,  0.0_dp]
  rad  = [ 1.6_dp,  1.6_dp,  1.6_dp]
  call partition_make_implicit(IMPLICIT_SPHERE, bmin, bmax, c1, rad, part, err, basin_id=1_i64)
  call assert_ok(err, "sphere partition_make_implicit")
  call build_adaptive_quadrature(part, bmin, bmax, quad, err, atol=1.0e-3_dp, rtol=1.0e-4_dp, &
                                 init_level=2_i32, max_depth=3_i32, max_points=40000_i64, &
                                 rule_order=4_i32, cutcell_mode=CUTCELL_MODE_ALL)
  call assert_ok(err, "sphere cutcell quad")
  allocate(f_vals(quad%nq))
  do q = 1_i64, quad%nq
    f_vals(q) = exp(-0.8_dp * sum(quad%x(:, q)**2))
  end do
  call compute_direct_coulomb_matrix(quad, f_vals, f_vals, [1_i64], 1_i32, j_dir(1:1, 1:1), err, kern_in=kern)
  call assert_ok(err, "sphere direct")
  call compute_cell_fmm_coulomb_matrix(quad, f_vals, f_vals, [1_i64], 1_i32, j_fmm(1:1, 1:1), err, &
                                       eps_fmm=5.0e-6_dp, kern_in=kern)
  call assert_ok(err, "sphere cell_fmm")
  write(*,'(A,ES12.4)') "Cell-FMM cut-cell sphere |J_fmm - J_dir| = ", abs(j_fmm(1, 1) - j_dir(1, 1))
  call assert_close(j_fmm(1, 1), j_dir(1, 1), 1.0e-6_dp, "Cell-FMM cut-cell sphere parity failed")
  if (fmm3d_is_available()) then
    call compute_fmm_coulomb_matrix(quad, f_vals, f_vals, [1_i64], 1_i32, j_fmm3d(1:1, 1:1), err, &
                                    eps_fmm=1.0e-7_dp, kern_in=kern)
    call assert_ok(err, "sphere fmm3d")
    write(*,'(A,ES12.4)') "FMM3D    cut-cell sphere |J_f3d - J_dir| = ", abs(j_fmm3d(1, 1) - j_dir(1, 1))
    call assert_close(j_fmm3d(1, 1), j_dir(1, 1), 1.0e-6_dp, "FMM3D cut-cell sphere parity failed")
  end if
  deallocate(f_vals)

  write(*,'(A)') "PASS: test_cell_fmm"
end program test_cell_fmm
