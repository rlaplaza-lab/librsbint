program test_cutcell_algoim
  use librsbint_kinds,        only: dp, i32, i64
  use librsbint_constants,    only: PI
  use librsbint_config,       only: CUTCELL_MODE_OFF, CUTCELL_MODE_IMPLICIT, CUTCELL_MODE_ALL
  use librsbint_errors,       only: error_t
  use librsbint_field_api,    only: field_t, field_make_analytic_gauss
  use librsbint_partition,    only: partition_t, PART_KIND_GRADIENT_FIELD, &
                                    IMPLICIT_SPHERE, IMPLICIT_ELLIPSOID, IMPLICIT_TORUS, &
                                    partition_make_implicit
  use librsbint_attractors,   only: partition_from_field
  use librsbint_adaptive,     only: quadrature_t, build_adaptive_quadrature
  use librsbint_one_electron, only: integrate_scalar_over_quad
  use librsbint_beta_sphere,  only: build_beta_sphere_rule
  use librsbint_cutcell_algoim, only: algoim_sphere_excision_rule
  use librsbint_tail_frusta,  only: build_exterior_frusta_rule
  use librsbint_test_utils,   only: assert_ok, assert_close
  implicit none

  type(error_t) :: err
  type(partition_t), target :: p_sph, p_ell, p_tor, p_g2
  type(field_t), target     :: f_g2
  type(quadrature_t) :: q_off, q_alg, q_fine
  integer(i64), allocatable :: bids(:), exc_bids(:)
  real(dp),     allocatable :: bvals(:), pts(:,:), wts(:)
  real(dp) :: bmin(3), bmax(3), exact_v, err_off, err_alg, err_fine, unass
  real(dp) :: centers(3, 2), alphas(2), amps(2), r2, r, ven_num, ven_exact, tail_num, tail_exact, L
  integer(i32) :: nb, npts, i, sx, sy, sz
  real(dp) :: oct_min(3), oct_max(3), vol_exc, norm_g

  bmin = [-2.0_dp, -2.0_dp, -2.0_dp]
  bmax = [ 2.0_dp,  2.0_dp,  2.0_dp]

  ! 1. Unit sphere: compare Algoim vs standard discontinuous GL at the SAME coarse octree depth=3
  call partition_make_implicit(IMPLICIT_SPHERE, bmin, bmax, [0.0_dp, 0.0_dp, 0.0_dp], &
                               [1.0_dp, 0.0_dp, 0.0_dp], p_sph, err, basin_id=1_i64)
  call assert_ok(err, "sphere part")
  exact_v = (4.0_dp / 3.0_dp) * PI

  call build_adaptive_quadrature(p_sph, bmin, bmax, q_off, err, atol=1.0e-3_dp, &
                                 init_level=2_i32, max_depth=3_i32, max_points=100000_i64, &
                                 rule_order=4_i32, cutcell_mode=CUTCELL_MODE_OFF)
  call assert_ok(err, "sphere off")
  call integrate_scalar_over_quad(q_off, bids, nb, bvals, unass, err)
  err_off = abs(bvals(1) - exact_v)
  deallocate(bids, bvals)

  call build_adaptive_quadrature(p_sph, bmin, bmax, q_alg, err, atol=1.0e-3_dp, &
                                 init_level=2_i32, max_depth=3_i32, max_points=100000_i64, &
                                 rule_order=4_i32, cutcell_mode=CUTCELL_MODE_IMPLICIT)
  call assert_ok(err, "sphere algoim")
  call integrate_scalar_over_quad(q_alg, bids, nb, bvals, unass, err)
  err_alg = abs(bvals(1) - exact_v)
  deallocate(bids, bvals)

  call build_adaptive_quadrature(p_sph, bmin, bmax, q_fine, err, atol=1.0e-5_dp, &
                                 init_level=2_i32, max_depth=4_i32, max_points=200000_i64, &
                                 rule_order=4_i32, cutcell_mode=CUTCELL_MODE_IMPLICIT)
  call assert_ok(err, "sphere algoim fine")
  call integrate_scalar_over_quad(q_fine, bids, nb, bvals, unass, err)
  err_fine = abs(bvals(1) - exact_v)
  deallocate(bids, bvals)

  write(*, '(A,3ES13.5)') "Sphere vol error (GL-off d=3, Algoim d=3, Algoim d=4): ", err_off, err_alg, err_fine
  if (err_alg >= 0.05_dp * err_off .or. err_alg > 1.0e-4_dp) error stop "Algoim sphere failed high-order improvement"
  if (err_fine > 1.0e-5_dp) error stop "Algoim sphere fine accuracy failed"

  ! 2. Ellipsoid & Torus high-order Algoim volume check
  call partition_make_implicit(IMPLICIT_ELLIPSOID, bmin, bmax, [0.15_dp, -0.1_dp, 0.08_dp], &
                               [1.0_dp, 0.7_dp, 0.5_dp], p_ell, err, basin_id=1_i64)
  call build_adaptive_quadrature(p_ell, bmin, bmax, q_alg, err, atol=1.0e-3_dp, &
                                 init_level=2_i32, max_depth=3_i32, max_points=120000_i64, &
                                 rule_order=4_i32, cutcell_mode=CUTCELL_MODE_IMPLICIT)
  call integrate_scalar_over_quad(q_alg, bids, nb, bvals, unass, err)
  call assert_close(bvals(1), (4.0_dp / 3.0_dp) * PI * 0.35_dp, 1.0e-4_dp, "Algoim ellipsoid vol")
  deallocate(bids, bvals)

  call partition_make_implicit(IMPLICIT_TORUS, bmin, bmax, [0.0_dp, 0.0_dp, 0.0_dp], &
                               [1.0_dp, 0.35_dp, 0.0_dp], p_tor, err, basin_id=1_i64)
  call build_adaptive_quadrature(p_tor, bmin, bmax, q_alg, err, atol=1.0e-3_dp, &
                                 init_level=2_i32, max_depth=4_i32, max_points=150000_i64, &
                                 rule_order=4_i32, cutcell_mode=CUTCELL_MODE_IMPLICIT)
  call integrate_scalar_over_quad(q_alg, bids, nb, bvals, unass, err)
  call assert_close(bvals(1), 2.0_dp * PI * PI * 1.0_dp * 0.35_dp * 0.35_dp, 5.0e-4_dp, "Algoim torus vol")
  deallocate(bids, bvals)

  ! 3. Gradient-flow zero-flux boundary Algoim (asymmetric 2-Gaussian -> curved separatrix!)
  centers(:, 1) = [0.0_dp, 0.0_dp, -0.9_dp]
  centers(:, 2) = [0.0_dp, 0.0_dp,  0.9_dp]
  alphas = [1.5_dp, 1.2_dp]
  amps   = [1.2_dp, 0.9_dp]
  call field_make_analytic_gauss(centers, alphas, amps, f_g2, err)
  call partition_from_field(PART_KIND_GRADIENT_FIELD, f_g2, [-3.0_dp, -3.0_dp, -3.0_dp], &
                            [3.0_dp, 3.0_dp, 3.0_dp], p_g2, err, ngrid_axis=9_i32)
  call build_adaptive_quadrature(p_g2, [-3.0_dp, -3.0_dp, -3.0_dp], [3.0_dp, 3.0_dp, 3.0_dp], &
                                 q_alg, err, fld=f_g2, atol=5.0e-3_dp, init_level=2_i32, max_depth=3_i32, &
                                 max_points=80000_i64, rule_order=3_i32, cutcell_mode=CUTCELL_MODE_ALL)
  call assert_ok(err, "gradient-flow algoim")
  call integrate_scalar_over_quad(q_alg, bids, nb, bvals, unass, err, fld=f_g2)
  call assert_ok(err, "gradient-flow algoim integrate")
  if (nb /= 2_i32) error stop "Expected 2 basins in gradient-flow algoim"
  exact_v = amps(1) * (PI / alphas(1))**1.5_dp + amps(2) * (PI / alphas(2))**1.5_dp
  call assert_close(sum(bvals(1:2)), exact_v, 5.0e-3_dp, "Gradient-flow Algoim total mass conservation")
  deallocate(bids, bvals)

  ! 4. Certified beta-sphere nuclear cusp V_en test:
  !    int_{r <= R} exp(-alpha r^2) / r d^3r = (2*pi / alpha) * (1 - exp(-alpha R^2))
  call build_beta_sphere_rule([0.1_dp, -0.2_dp, 0.3_dp], 0.6_dp, 24_i32, npts, pts, wts)
  ven_num = 0.0_dp
  do i = 1_i32, npts
    r2 = sum((pts(:, i) - [0.1_dp, -0.2_dp, 0.3_dp])**2)
    r  = sqrt(r2)
    ven_num = ven_num + wts(i) * exp(-25.0_dp * r2) / r
  end do
  ven_exact = (2.0_dp * PI / 25.0_dp) * (1.0_dp - exp(-25.0_dp * 0.36_dp))
  call assert_close(ven_num, ven_exact, 1.0e-11_dp, "Beta-sphere steep nuclear cusp 1/r integral")
  deallocate(pts, wts)

  ! 5. Inverted-coordinate exterior frusta exact R^3 tail test:
  !    int_{R^3 \ [-L,L]^3} exp(-alpha r^2) d^3r = (pi/alpha)^(3/2) * (1 - erf(sqrt(alpha)*L)^3)
  L = 2.0_dp
  call build_exterior_frusta_rule([-L, -L, -L], 2.0_dp * L, 16_i32, 14_i32, npts, pts, wts)
  tail_num = 0.0_dp
  do i = 1_i32, npts
    r2 = sum(pts(:, i)**2)
    tail_num = tail_num + wts(i) * exp(-0.5_dp * r2)
  end do
  tail_exact = (PI / 0.5_dp)**1.5_dp * (1.0_dp - erf(sqrt(0.5_dp) * L)**3)
  call assert_close(tail_num, tail_exact, 1.0e-8_dp, "Inverted-coordinate R^3 exterior frusta tail")
  deallocate(pts, wts)

  ! 6. Analytic trig-mapped sphere excision volume + combined beta-sphere/excised-cube V_en test
  !    (guards against sphere-excision volume loss and Duffy nuclear V_en double-counting!)
  vol_exc = 0.0_dp
  ven_num = 0.0_dp
  norm_g  = (40.0_dp / PI)**1.5_dp  ! normalized steep nuclear density exp(-40 r^2), decays to < 1e-17 at r=1.0
  do sz = 0_i32, 1_i32
    do sy = 0_i32, 1_i32
      do sx = 0_i32, 1_i32
        oct_min = [merge(0.0_dp, -0.75_dp, sx == 1_i32), merge(0.0_dp, -0.75_dp, sy == 1_i32), &
                   merge(0.0_dp, -0.75_dp, sz == 1_i32)]
        oct_max = oct_min + 0.75_dp
        call algoim_sphere_excision_rule(oct_min, oct_max, [0.0_dp, 0.0_dp, 0.0_dp], 0.45_dp, &
                                         1_i64, 4_i32, npts, pts, wts, exc_bids, err)
        call assert_ok(err, "algoim_sphere_excision_rule")
        vol_exc = vol_exc + sum(wts(1:npts))
        do i = 1_i32, npts
          r2 = sum(pts(:, i)**2); r = sqrt(r2)
          ven_num = ven_num - 8.0_dp * wts(i) * norm_g * exp(-40.0_dp * r2) / r
        end do
        deallocate(pts, wts, exc_bids)
      end do
    end do
  end do
  call assert_close(vol_exc, 1.5_dp**3 - (4.0_dp / 3.0_dp) * PI * 0.45_dp**3, 5.0e-5_dp, &
                    "8-octant sphere excision exact volume conservation")

  call build_beta_sphere_rule([0.0_dp, 0.0_dp, 0.0_dp], 0.45_dp, 60_i32, npts, pts, wts)
  do i = 1_i32, npts
    r2 = sum(pts(:, i)**2); r = sqrt(r2)
    ven_num = ven_num - 8.0_dp * wts(i) * norm_g * exp(-40.0_dp * r2) / r
  end do
  deallocate(pts, wts)
  ! Exact V_en = -Z * 2 * sqrt(alpha_dens / pi) = -8 * 2 * sqrt(40 / pi)
  ven_exact = -8.0_dp * 2.0_dp * sqrt(40.0_dp / PI)
  call assert_close(ven_num, ven_exact, 1.0e-4_dp, "Combined beta-sphere + excised-cube V_en exact")

  write(*, '(A)') "PASS test_cutcell_algoim"
end program test_cutcell_algoim
