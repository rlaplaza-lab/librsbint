program test_coulomb_analytic
  use librsbint_kinds,          only: dp, i32, i64
  use librsbint_constants,      only: PI
  use librsbint_errors,         only: error_t
  use librsbint_field_api,      only: field_t, field_make_analytic_gauss, field_eval_batch
  use librsbint_partition,      only: partition_t, IMPLICIT_SPHERE, IMPLICIT_CUBE, &
                                      PART_KIND_GRADIENT_FIELD, partition_make_implicit
  use librsbint_attractors,     only: partition_from_field
  use librsbint_adaptive,       only: quadrature_t, build_adaptive_quadrature
  use librsbint_nearfield,      only: nearfield_kernel_t, nearfield_kernel_init, &
                                      eval_canonical_cube_pair, UNIT_CUBE_COULOMB_CONST
  use librsbint_coulomb_direct, only: compute_direct_coulomb_matrix
  implicit none

  type(error_t) :: err
  type(nearfield_kernel_t) :: kern
  type(partition_t) :: p_cube, p_sph, p_g2
  type(field_t), target :: f_g1, f_g2
  type(quadrature_t) :: quad
  real(dp) :: ones(64), c_self, f_p, f_m, e_p, e_m, v_p, v_m
  real(dp) :: bmin(3), bmax(3), alpha, exact_eh, eh_coarse, eh_fine, exact_jab, sep, q_dens
  real(dp) :: j1(1, 1), j2(2, 2), centers(3, 2), alphas(2), amps(2)
  real(dp), allocatable :: rho(:)
  integer(i64) :: bid1(1), bid2(2)

  ! 1. Precomputed canonical cubic near-field kernel checks (Robbins constant + cubic symmetry)
  call nearfield_kernel_init(4_i32, kern, err)
  if (.not. err%is_ok()) error stop "nearfield_kernel_init failed"

  ones = 1.0_dp
  c_self = eval_canonical_cube_pair(kern, 0_i32, 0_i32, 0_i32, ones, ones, 1.0_dp)
  if (abs(c_self - UNIT_CUBE_COULOMB_CONST) > 2.0e-4_dp) then
    write(*, '(A,2ES18.10)') "Unit-cube self-Coulomb mismatch: ", c_self, UNIT_CUBE_COULOMB_CONST
    error stop "Unit-cube Robbins self-Coulomb check failed"
  end if

  ! Exact directional symmetry across face, edge, and vertex neighbors
  f_p = eval_canonical_cube_pair(kern,  1_i32,  0_i32,  0_i32, ones, ones, 1.0_dp)
  f_m = eval_canonical_cube_pair(kern,  0_i32, -1_i32,  0_i32, ones, ones, 1.0_dp)
  e_p = eval_canonical_cube_pair(kern,  1_i32,  1_i32,  0_i32, ones, ones, 1.0_dp)
  e_m = eval_canonical_cube_pair(kern,  0_i32, -1_i32,  1_i32, ones, ones, 1.0_dp)
  v_p = eval_canonical_cube_pair(kern,  1_i32,  1_i32,  1_i32, ones, ones, 1.0_dp)
  v_m = eval_canonical_cube_pair(kern, -1_i32,  1_i32, -1_i32, ones, ones, 1.0_dp)
  if (abs(f_p - f_m) > 1.0e-12_dp .or. abs(e_p - e_m) > 1.0e-12_dp .or. abs(v_p - v_m) > 1.0e-12_dp) then
    error stop "Cubic neighbor symmetry violated"
  end if

  ! 2. Single 3D Gaussian charge: rho(r) = (alpha/pi)^(3/2) exp(-alpha r^2)
  !    Exact self-Hartree energy: E_H = (1/2) J_AA = sqrt(alpha / (2*pi))
  alpha    = 1.0_dp
  exact_eh = sqrt(alpha / (2.0_dp * PI))
  bmin     = [-4.5_dp, -4.5_dp, -4.5_dp]
  bmax     = [ 4.5_dp,  4.5_dp,  4.5_dp]
  bid1(1)  = 1_i64

  call field_make_analytic_gauss(reshape([0.0_dp, 0.0_dp, 0.0_dp], [3, 1]), &
                                 [alpha], [(alpha / PI)**1.5_dp], f_g1, err)
  call partition_make_implicit(IMPLICIT_CUBE, bmin, bmax, [0.0_dp, 0.0_dp, 0.0_dp], &
                               [4.5_dp, 4.5_dp, 4.5_dp], p_cube, err, basin_id=1_i64)

  ! Coarse grid (level 1 -> 8 cubes) vs refined grid (level 2 -> 64 cubes)
  call build_adaptive_quadrature(p_cube, bmin, bmax, quad, err, fld=f_g1, atol=1.0e-1_dp, &
                                 init_level=1_i32, max_depth=1_i32, max_points=50000_i64, rule_order=4_i32)
  allocate(rho(quad%nq))
  call field_eval_batch(f_g1, quad%x, rho, err=err)
  call compute_direct_coulomb_matrix(quad, rho, rho, bid1, 1_i32, j1, err, kern_in=kern)
  eh_coarse = 0.5_dp * j1(1, 1)
  deallocate(rho)

  call build_adaptive_quadrature(p_cube, bmin, bmax, quad, err, fld=f_g1, atol=1.0e-4_dp, &
                                 init_level=2_i32, max_depth=4_i32, max_points=60000_i64, rule_order=4_i32)
  allocate(rho(quad%nq))
  call field_eval_batch(f_g1, quad%x, rho, err=err)
  call compute_direct_coulomb_matrix(quad, rho, rho, bid1, 1_i32, j1, err, kern_in=kern)
  eh_fine = 0.5_dp * j1(1, 1)
  deallocate(rho)

  if (abs(eh_fine - exact_eh) >= abs(eh_coarse - exact_eh) .or. abs(eh_fine - exact_eh) > 1.0e-4_dp) then
    write(*, '(A,3ES16.8)') "Gaussian E_H convergence: ", eh_coarse, eh_fine, exact_eh
    error stop "Single Gaussian Coulomb energy convergence failed"
  end if

  ! 3. Uniformly charged sphere (R = 1.0, Q = 1.0): exact E_H = 3/5 * Q^2 / R = 0.6
  bmin = [-1.5_dp, -1.5_dp, -1.5_dp]
  bmax = [ 1.5_dp,  1.5_dp,  1.5_dp]
  call partition_make_implicit(IMPLICIT_SPHERE, bmin, bmax, [0.0_dp, 0.0_dp, 0.0_dp], &
                               [1.0_dp, 0.0_dp, 0.0_dp], p_sph, err, basin_id=1_i64)
  call build_adaptive_quadrature(p_sph, bmin, bmax, quad, err, atol=2.0e-2_dp, &
                                 init_level=2_i32, max_depth=3_i32, max_points=25000_i64, rule_order=4_i32)
  q_dens = 1.0_dp / ((4.0_dp / 3.0_dp) * PI)
  allocate(rho(quad%nq))
  rho = q_dens
  call compute_direct_coulomb_matrix(quad, rho, rho, bid1, 1_i32, j1, err, kern_in=kern)
  eh_coarse = 0.5_dp * j1(1, 1)
  deallocate(rho)

  call build_adaptive_quadrature(p_sph, bmin, bmax, quad, err, atol=5.0e-3_dp, &
                                 init_level=2_i32, max_depth=4_i32, max_points=45000_i64, rule_order=4_i32)
  allocate(rho(quad%nq))
  rho = q_dens
  call compute_direct_coulomb_matrix(quad, rho, rho, bid1, 1_i32, j1, err, kern_in=kern)
  eh_fine = 0.5_dp * j1(1, 1)
  deallocate(rho)
  write(*, '(A,3ES15.7)') "Uniform sphere E_H (coarse, fine, exact): ", eh_coarse, eh_fine, 0.6_dp
  if (abs(eh_fine - 0.6_dp) >= abs(eh_coarse - 0.6_dp) .or. abs(eh_fine - 0.6_dp) > 2.0e-2_dp) then
    error stop "Uniform sphere self-Coulomb convergence failed"
  end if

  ! 4. Two separated 3D Gaussians at (0,0,-1.5) and (0,0,+1.5), alpha=2.0:
  !    Exact J_AB = erf(sqrt(alpha/2) * R) / R, J_AA = J_BB = 2 * sqrt(alpha / (2*pi))
  alpha = 2.0_dp
  sep   = 3.0_dp
  centers(:, 1) = [0.0_dp, 0.0_dp, -0.5_dp * sep]
  centers(:, 2) = [0.0_dp, 0.0_dp,  0.5_dp * sep]
  alphas = [alpha, alpha]
  amps   = [(alpha / PI)**1.5_dp, (alpha / PI)**1.5_dp]
  bmin   = [-4.0_dp, -4.0_dp, -5.0_dp]
  bmax   = [ 4.0_dp,  4.0_dp,  5.0_dp]
  bid2   = [1_i64, 2_i64]

  call field_make_analytic_gauss(centers, alphas, amps, f_g2, err)
  call partition_from_field(PART_KIND_GRADIENT_FIELD, f_g2, bmin, bmax, p_g2, err, ngrid_axis=9_i32)
  call build_adaptive_quadrature(p_g2, bmin, bmax, quad, err, fld=f_g2, atol=2.0e-4_dp, &
                                 init_level=2_i32, max_depth=3_i32, max_points=60000_i64, rule_order=4_i32)
  allocate(rho(quad%nq))
  call field_eval_batch(f_g2, quad%x, rho, err=err)
  call compute_direct_coulomb_matrix(quad, rho, rho, bid2, 2_i32, j2, err, kern_in=kern)
  deallocate(rho)

  exact_eh  = sqrt(alpha / (2.0_dp * PI))
  exact_jab = erf(sqrt(0.5_dp * alpha) * sep) / sep
  if (abs(j2(1, 2) - j2(2, 1)) > 1.0e-12_dp) error stop "J_AB not symmetric"
  if (abs(0.5_dp * j2(1, 1) - exact_eh) > 1.0e-3_dp .or. &
      abs(0.5_dp * j2(2, 2) - exact_eh) > 1.0e-3_dp .or. &
      abs(j2(1, 2) - exact_jab) > 1.0e-3_dp) then
    write(*, '(A,4ES15.7)') "Two-Gaussian J_AB: ", 0.5_dp*j2(1,1), exact_eh, j2(1,2), exact_jab
    error stop "Two-Gaussian basin Coulomb test failed"
  end if

  write(*, '(A)') "test_coulomb_analytic PASSED"
end program test_coulomb_analytic
