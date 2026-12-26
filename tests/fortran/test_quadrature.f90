program test_quadrature
  use librsbint_kinds,        only: dp, i32, i64
  use librsbint_constants,    only: PI
  use librsbint_errors,       only: error_t
  use librsbint_gauss_rules,  only: gauss_legendre_01, box_duffy_point_rule
  use librsbint_partition,    only: partition_t, IMPLICIT_SPHERE, IMPLICIT_ELLIPSOID, &
                                    IMPLICIT_TORUS, IMPLICIT_TWO_SPHERES, IMPLICIT_HALFSPACE, &
                                    IMPLICIT_DUMBBELL, BOOL_INTERSECTION, &
                                    partition_make_implicit, partition_make_boolean, &
                                    implicit_signed_distance
  use librsbint_adaptive,     only: quadrature_t, build_adaptive_quadrature
  use librsbint_one_electron, only: integrate_scalar_over_quad
  use librsbint_test_utils,   only: assert_ok, assert_close
  implicit none

  type(error_t) :: err
  type(partition_t), target :: p_sph, p_ell, p_tor, p_two, p_hs, p_hemi, p_db
  type(quadrature_t) :: quad
  integer(i64), allocatable :: bids(:)
  real(dp), allocatable :: bvals(:), dpts(:,:), dwts(:)
  real(dp) :: x1(6), w1(6), mono_sum, exact_val, unass, err_coarse, err_fine, sdf_a, sdf_b
  real(dp) :: alpha, r_dist, duffy_int, exact_duffy, bmin(3), bmax(3), r0(3)
  integer(i32) :: deg, i, npts, nb

  ! 1. Gauss-Legendre order-6 exactness on monomials x^deg over [0,1] for deg = 0..11
  call gauss_legendre_01(6_i32, x1, w1)
  do deg = 0_i32, 11_i32
    mono_sum  = sum(w1 * (x1**deg))
    exact_val = 1.0_dp / real(deg + 1_i32, dp)
    if (abs(mono_sum - exact_val) > 1.0e-14_dp) error stop "Gauss-Legendre monomial exactness failed"
  end do

  ! 2. 6-pyramid Duffy nuclear singularity test:
  ! (a) Pure 1/|r| over [-1, 1]^3: exact closed form = 12*ln(2 + sqrt(3)) - 2*pi
  exact_duffy = 12.0_dp * log(2.0_dp + sqrt(3.0_dp)) - 2.0_dp * PI
  r0 = [0.0_dp, 0.0_dp, 0.0_dp]
  call box_duffy_point_rule([-1.0_dp, -1.0_dp, -1.0_dp], [1.0_dp, 1.0_dp, 1.0_dp], &
                            r0, 14_i32, npts, dpts, dwts)
  duffy_int = 0.0_dp
  do i = 1_i32, npts
    r_dist = sqrt(sum((dpts(:, i) - r0)**2))
    duffy_int = duffy_int + dwts(i) / r_dist
  end do
  deallocate(dpts, dwts)
  if (abs(duffy_int - exact_duffy) > 1.0e-10_dp) then
    write(*, '(A,2ES22.14)') "Duffy pure 1/r mismatch: ", duffy_int, exact_duffy
    error stop "Duffy pure 1/r test failed"
  end if

  ! (b) Gaussian-weighted 1/|r - r0| with interior apex AND face apex
  alpha = 0.5_dp
  exact_duffy = 2.0_dp * sqrt(alpha / PI)
  r0 = [0.25_dp, -0.15_dp, 0.1_dp]
  call box_duffy_point_rule([-6.5_dp, -6.5_dp, -6.5_dp], [6.5_dp, 6.5_dp, 6.5_dp], &
                            r0, 14_i32, npts, dpts, dwts)
  duffy_int = 0.0_dp
  do i = 1_i32, npts
    r_dist = sqrt(sum((dpts(:, i) - r0)**2))
    duffy_int = duffy_int + dwts(i) * (alpha / PI)**1.5_dp * exp(-alpha * r_dist * r_dist) / r_dist
  end do
  deallocate(dpts, dwts)
  if (abs(duffy_int - exact_duffy) > 1.0e-7_dp) then
    write(*, '(A,2ES22.14)') "Duffy interior mismatch: ", duffy_int, exact_duffy
    error stop "Duffy nuclear singularity interior test failed"
  end if

  ! (c) Nucleus right on a box face (x = 0) of [0, 6.5] x [-6.5, 6.5]^2 => exactly half integral!
  r0 = [0.0_dp, 0.0_dp, 0.0_dp]
  call box_duffy_point_rule([0.0_dp, -6.5_dp, -6.5_dp], [6.5_dp, 6.5_dp, 6.5_dp], &
                            r0, 14_i32, npts, dpts, dwts)
  duffy_int = 0.0_dp
  do i = 1_i32, npts
    r_dist = sqrt(sum((dpts(:, i) - r0)**2))
    duffy_int = duffy_int + dwts(i) * (alpha / PI)**1.5_dp * exp(-alpha * r_dist * r_dist) / r_dist
  end do
  deallocate(dpts, dwts)
  if (abs(duffy_int - 0.5_dp * exact_duffy) > 1.0e-7_dp) then
    write(*, '(A,2ES22.14)') "Duffy face mismatch: ", duffy_int, 0.5_dp * exact_duffy
    error stop "Duffy nuclear singularity face test failed"
  end if

  ! 3. Analytic 3D domains & adaptive refinement convergence
  bmin = [-2.0_dp, -2.0_dp, -2.0_dp]
  bmax = [ 2.0_dp,  2.0_dp,  2.0_dp]

  ! (a) Unit sphere volume = 4*pi/3; verify refinement improves accuracy
  call partition_make_implicit(IMPLICIT_SPHERE, bmin, bmax, [0.0_dp, 0.0_dp, 0.0_dp], &
                               [1.0_dp, 0.0_dp, 0.0_dp], p_sph, err, basin_id=1_i64)
  call assert_ok(err, "sphere partition")
  exact_val = (4.0_dp / 3.0_dp) * PI

  call build_adaptive_quadrature(p_sph, bmin, bmax, quad, err, atol=5.0e-2_dp, &
                                 init_level=2_i32, max_depth=3_i32, max_points=60000_i64, rule_order=4_i32)
  call assert_ok(err, "sphere coarse quad")
  call integrate_scalar_over_quad(quad, bids, nb, bvals, unass, err)
  call assert_ok(err, "sphere coarse integrate")
  err_coarse = abs(bvals(1) - exact_val)
  deallocate(bids, bvals)

  call build_adaptive_quadrature(p_sph, bmin, bmax, quad, err, atol=1.0e-3_dp, &
                                 init_level=2_i32, max_depth=5_i32, max_points=250000_i64, rule_order=4_i32)
  call assert_ok(err, "sphere fine quad")
  call integrate_scalar_over_quad(quad, bids, nb, bvals, unass, err)
  call assert_ok(err, "sphere fine integrate")
  call assert_close(unass, 0.0_dp, 1.0e-12_dp, "sphere unassigned")
  err_fine = abs(bvals(1) - exact_val)
  deallocate(bids, bvals)
  if (err_fine >= err_coarse .or. err_fine > 5.0e-3_dp) then
    write(*, '(A,2ES14.6)') "Sphere convergence failed: ", err_coarse, err_fine
    error stop "Sphere adaptive volume convergence failed"
  end if

  ! (b) Shifted ellipsoid (a=1.0, b=0.7, c=0.5): exact V = 4/3 * pi * 0.35
  call partition_make_implicit(IMPLICIT_ELLIPSOID, bmin, bmax, [0.2_dp, -0.1_dp, 0.15_dp], &
                               [1.0_dp, 0.7_dp, 0.5_dp], p_ell, err, basin_id=1_i64)
  call assert_ok(err, "ellipsoid partition")
  call build_adaptive_quadrature(p_ell, bmin, bmax, quad, err, atol=1.0e-3_dp, &
                                 init_level=2_i32, max_depth=4_i32, max_points=150000_i64, rule_order=4_i32)
  call assert_ok(err, "ellipsoid quad")
  call integrate_scalar_over_quad(quad, bids, nb, bvals, unass, err)
  call assert_ok(err, "ellipsoid integrate")
  if (abs(bvals(1) - (4.0_dp / 3.0_dp) * PI * 0.35_dp) > 8.0e-3_dp) error stop "Ellipsoid volume failed"
  deallocate(bids, bvals)

  ! (c) Torus (R=1.0, r=0.35): exact V = 2 * pi^2 * R * r^2
  call partition_make_implicit(IMPLICIT_TORUS, bmin, bmax, [0.0_dp, 0.0_dp, 0.0_dp], &
                               [1.0_dp, 0.35_dp, 0.0_dp], p_tor, err, basin_id=1_i64)
  call assert_ok(err, "torus partition")
  call build_adaptive_quadrature(p_tor, bmin, bmax, quad, err, atol=1.0e-3_dp, &
                                 init_level=2_i32, max_depth=5_i32, max_points=250000_i64, rule_order=4_i32)
  call assert_ok(err, "torus quad")
  call integrate_scalar_over_quad(quad, bids, nb, bvals, unass, err)
  call assert_ok(err, "torus integrate")
  if (abs(bvals(1) - 2.0_dp * PI * PI * 1.0_dp * 0.35_dp**2) > 1.0e-2_dp) then
    write(*, '(A,2ES16.8)') "Torus volume: ", bvals(1), 2.0_dp * PI * PI * 1.0_dp * 0.35_dp**2
    error stop "Torus volume failed"
  end if
  deallocate(bids, bvals)

  ! (d) Two disconnected spheres (R=0.55 each): exact V = 2 * 4/3 * pi * 0.55^3
  call partition_make_implicit(IMPLICIT_TWO_SPHERES, bmin, bmax, [-1.0_dp, 0.0_dp, 0.0_dp], &
                               [0.55_dp, 0.55_dp, 0.0_dp], p_two, err, &
                               center2=[1.0_dp, 0.0_dp, 0.0_dp], basin_id=1_i64)
  call assert_ok(err, "two spheres partition")
  call build_adaptive_quadrature(p_two, bmin, bmax, quad, err, atol=1.0e-3_dp, &
                                 init_level=2_i32, max_depth=5_i32, max_points=250000_i64, rule_order=6_i32)
  call assert_ok(err, "two spheres quad")
  call integrate_scalar_over_quad(quad, bids, nb, bvals, unass, err)
  call assert_ok(err, "two spheres integrate")
  if (abs(bvals(1) - 2.0_dp * (4.0_dp / 3.0_dp) * PI * 0.55_dp**3) > 8.0e-3_dp) then
    write(*, '(A,2ES16.8)') "Two-sphere volume: ", bvals(1), 2.0_dp * (4.0_dp / 3.0_dp) * PI * 0.55_dp**3
    error stop "Two-sphere volume failed"
  end if
  deallocate(bids, bvals)

  ! (e) Intersecting domain: sphere intersect halfspace (hemisphere V = 2*pi/3)
  call partition_make_implicit(IMPLICIT_HALFSPACE, bmin, bmax, [0.0_dp, 0.0_dp, 0.0_dp], &
                               [1.0_dp, 0.0_dp, 0.0_dp], p_hs, err, &
                               normal=[0.0_dp, 0.0_dp, 1.0_dp], plane_offset=0.0_dp, basin_id=1_i64)
  call assert_ok(err, "halfspace partition")
  call partition_make_boolean(BOOL_INTERSECTION, p_sph, p_hs, p_hemi, err)
  call assert_ok(err, "hemisphere boolean")
  call build_adaptive_quadrature(p_hemi, bmin, bmax, quad, err, atol=1.0e-3_dp, &
                                 init_level=2_i32, max_depth=5_i32, max_points=250000_i64, rule_order=4_i32)
  call assert_ok(err, "hemisphere quad")
  call integrate_scalar_over_quad(quad, bids, nb, bvals, unass, err)
  call assert_ok(err, "hemisphere integrate")
  if (abs(bvals(1) - (2.0_dp / 3.0_dp) * PI) > 8.0e-3_dp) error stop "Hemisphere intersection volume failed"
  deallocate(bids, bvals)

  ! (f) Regression: IMPLICIT_DUMBBELL neck SDF must be strictly positive beyond endcaps
  call partition_make_implicit(IMPLICIT_DUMBBELL, bmin, bmax, [0.0_dp, 0.0_dp, -1.0_dp], &
                               [0.5_dp, 0.5_dp, 0.0_dp], p_db, err, &
                               center2=[0.0_dp, 0.0_dp, 1.0_dp], neck_radius=0.2_dp, basin_id=1_i64)
  call assert_ok(err, "dumbbell partition")
  sdf_a = implicit_signed_distance(p_db, [0.0_dp, 0.0_dp, -2.0_dp])
  sdf_b = implicit_signed_distance(p_db, [0.0_dp, 0.0_dp,  2.0_dp])
  call assert_close(sdf_a, 0.5_dp, 1.0e-13_dp, "dumbbell -z endcap SDF")
  call assert_close(sdf_b, 0.5_dp, 1.0e-13_dp, "dumbbell +z endcap SDF")

  write(*, '(A)') "test_quadrature PASSED"
end program test_quadrature
