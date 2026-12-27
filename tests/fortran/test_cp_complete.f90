program test_cp_complete
  use librsbint_kinds,           only: dp, i32
  use librsbint_errors,          only: error_t
  use librsbint_field_api,       only: field_t, field_make_analytic_gauss
  use librsbint_partition,       only: partition_t, PART_KIND_GRADIENT_FIELD
  use librsbint_attractors,      only: partition_from_field
  use librsbint_critical_points, only: find_critical_point, CP_MODE_BOND, CP_MODE_RING, CP_MODE_CAGE, &
                                       CP_TYPE_BOND, CP_TYPE_RING, CP_TYPE_CAGE
  use librsbint_topo_degree,     only: box_topological_degree, find_cps_by_degree
  use librsbint_discrete_morse,  only: discrete_morse_3d_maxima_persistence
  use librsbint_saddle_dynamics, only: cp_network_t, discover_all_critical_points
  use librsbint_test_utils,      only: assert_ok
  implicit none

  type(error_t)      :: err
  type(field_t), target :: f_tri, f_tet
  type(partition_t)  :: part_tri, part_tet
  type(cp_network_t) :: net_tri, net_tet

  real(dp) :: c_tri(3, 3), a_tri(3), w_tri(3), bmin(3), bmax(3)
  real(dp) :: c_tet(3, 4), a_tet(4), w_tet(4)
  real(dp) :: attr_pos(3, 4), attr_val(4), attr_eigs(3, 4)
  real(dp) :: pos(3), val, eigs(3), deg_pos(3, 32), deg_val(32), deg_eigs(3, 32)
  integer(i32) :: ctype, deg, n_deg, deg_type(32), k, n_dm, dm_ijk(3, 16)
  real(dp) :: g3(9, 9, 9), dm_val(16), dm_pers(16)
  integer(i32) :: ix, iy, iz
  logical :: conv, near_b

  bmin = [-3.0_dp, -3.0_dp, -3.0_dp]
  bmax = [ 3.0_dp,  3.0_dp,  3.0_dp]

  ! 1. Equilateral triangle of 3 Gaussians in z=0 plane:
  !    Exact Morse topology: 3 attractors (3,-3), 3 bonds (3,-1), 1 ring (3,+1), 0 cages => 3 - 3 + 1 - 0 = 1!
  c_tri(:, 1) = [ 1.0_dp,  0.0_dp, 0.0_dp]
  c_tri(:, 2) = [-0.5_dp,  0.5_dp * sqrt(3.0_dp), 0.0_dp]
  c_tri(:, 3) = [-0.5_dp, -0.5_dp * sqrt(3.0_dp), 0.0_dp]
  a_tri = [1.4_dp, 1.4_dp, 1.4_dp]
  w_tri = [1.0_dp, 1.0_dp, 1.0_dp]
  call field_make_analytic_gauss(c_tri, a_tri, w_tri, f_tri, err)
  call assert_ok(err, "make triangle field")

  call partition_from_field(PART_KIND_GRADIENT_FIELD, f_tri, bmin, bmax, part_tri, err, ngrid_axis=9_i32)
  call assert_ok(err, "triangle partition")
  if (part_tri%nbasins /= 3_i32) error stop "Expected 3 attractors in triangle"

  do k = 1_i32, 3_i32
    attr_pos(:, k)  = part_tri%basins(k)%attractor_pos
    attr_val(k)     = part_tri%basins(k)%attractor_val
    attr_eigs(:, k) = part_tri%basins(k)%hess_eigs
  end do

  ! Verify Partitioned RFO directly targets (3,-1) bond CP and (3,+1) ring CP from perturbed seeds
  call find_critical_point(f_tri, [0.32_dp, 0.38_dp, 0.06_dp], CP_MODE_BOND, bmin, bmax, &
                           pos, val, eigs, ctype, conv, err)
  call assert_ok(err, "RFO bond")
  if (.not. conv .or. ctype /= CP_TYPE_BOND) then
    error stop "Partitioned RFO failed to converge to triangle (3,-1) bond CP"
  end if

  call find_critical_point(f_tri, [0.12_dp, -0.09_dp, 0.08_dp], CP_MODE_RING, bmin, bmax, &
                           pos, val, eigs, ctype, conv, err)
  call assert_ok(err, "RFO ring")
  if (.not. conv .or. ctype /= CP_TYPE_RING .or. sqrt(sum(pos**2)) > 1.0e-5_dp) then
    error stop "Partitioned RFO failed to converge to triangle (3,+1) ring CP"
  end if

  ! Verify exact Brouwer-Kronecker topological degree around:
  !   - ring CP at (0,0,0): det(H) < 0 => deg = -1
  !   - bond CP at (0.25, 0.433, 0): det(H) > 0 => deg = +1
  !   - whole triangle [-2.5, 2.5]^3: 3*(-1) + 3*(+1) + 1*(-1) = -1
  call box_topological_degree(f_tri, [-0.25_dp, -0.25_dp, -0.25_dp], [0.25_dp, 0.25_dp, 0.25_dp], deg, near_b, err)
  call assert_ok(err, "degree ring")
  if (near_b .or. deg /= -1_i32) error stop "Topological degree around (3,+1) ring CP must be -1"

  call box_topological_degree(f_tri, [0.05_dp, 0.25_dp, -0.25_dp], [0.45_dp, 0.65_dp, 0.25_dp], deg, near_b, err)
  call assert_ok(err, "degree bond")
  if (near_b .or. deg /= 1_i32) error stop "Topological degree around (3,-1) bond CP must be +1"

  call box_topological_degree(f_tri, [-2.5_dp, -2.5_dp, -2.5_dp], [2.5_dp, 2.5_dp, 2.5_dp], deg, near_b, err)
  call assert_ok(err, "degree global")
  if (near_b .or. deg /= -1_i32) error stop "Global topological degree must equal -1 (Poincare-Hopf)"

  ! Verify complete HiSD + Poincare-Hopf discovery on triangle
  call discover_all_critical_points(f_tri, 3_i32, attr_pos(:, 1:3), attr_val(1:3), attr_eigs(:, 1:3), &
                                    bmin, bmax, net_tri, err)
  call assert_ok(err, "discover triangle network")
  if (net_tri%n_attractors /= 3_i32 .or. net_tri%n_bonds /= 3_i32 .or. &
      net_tri%n_rings /= 1_i32 .or. net_tri%n_cages /= 0_i32 .or. &
      net_tri%poincare_hopf_residual /= 0_i32) then
    write(*, '(A,5I4)') "Triangle CP counts (a,b,r,c,res): ", net_tri%n_attractors, net_tri%n_bonds, &
                        net_tri%n_rings, net_tri%n_cages, net_tri%poincare_hopf_residual
    error stop "Triangle Poincare-Hopf topology mismatch"
  end if
  ! Check every BCP has two distinct bonded attractors
  do k = 1_i32, net_tri%n_cps
    if (net_tri%cps(k)%cp_type == CP_TYPE_BOND) then
      if (net_tri%cps(k)%bond_attr(1) <= 0_i32 .or. &
          net_tri%cps(k)%bond_attr(1) == net_tri%cps(k)%bond_attr(2)) then
        error stop "Bond path endpoints not properly certified on triangle"
      end if
    end if
  end do

  ! 2. Regular tetrahedron of 4 Gaussians:
  !    Exact Morse topology: 4 attractors (3,-3), 6 bonds (3,-1), 4 rings (3,+1), 1 cage (3,+3)
  !    Poincare-Hopf: 4 - 6 + 4 - 1 = 1!
  c_tet(:, 1) = [ 0.7_dp,  0.7_dp,  0.7_dp]
  c_tet(:, 2) = [ 0.7_dp, -0.7_dp, -0.7_dp]
  c_tet(:, 3) = [-0.7_dp,  0.7_dp, -0.7_dp]
  c_tet(:, 4) = [-0.7_dp, -0.7_dp,  0.7_dp]
  a_tet = [1.3_dp, 1.3_dp, 1.3_dp, 1.3_dp]
  w_tet = [1.0_dp, 1.0_dp, 1.0_dp, 1.0_dp]
  call field_make_analytic_gauss(c_tet, a_tet, w_tet, f_tet, err)
  call assert_ok(err, "make tetrahedron field")

  call partition_from_field(PART_KIND_GRADIENT_FIELD, f_tet, bmin, bmax, part_tet, err, ngrid_axis=9_i32)
  call assert_ok(err, "tetrahedron partition")
  if (part_tet%nbasins /= 4_i32) error stop "Expected 4 attractors in tetrahedron"

  do k = 1_i32, 4_i32
    attr_pos(:, k)  = part_tet%basins(k)%attractor_pos
    attr_val(k)     = part_tet%basins(k)%attractor_val
    attr_eigs(:, k) = part_tet%basins(k)%hess_eigs
  end do

  ! Verify Partitioned RFO directly targets (3,+3) cage CP at origin
  call find_critical_point(f_tet, [0.10_dp, -0.08_dp, 0.06_dp], CP_MODE_CAGE, bmin, bmax, &
                           pos, val, eigs, ctype, conv, err)
  call assert_ok(err, "RFO cage")
  if (.not. conv .or. ctype /= CP_TYPE_CAGE .or. sqrt(sum(pos**2)) > 1.0e-5_dp) then
    error stop "Partitioned RFO failed to converge to tetrahedral (3,+3) cage CP"
  end if

  ! Verify complete HiSD + Poincare-Hopf discovery on tetrahedron
  call discover_all_critical_points(f_tet, 4_i32, attr_pos, attr_val, attr_eigs, &
                                    bmin, bmax, net_tet, err)
  call assert_ok(err, "discover tetrahedron network")
  if (net_tet%n_attractors /= 4_i32 .or. net_tet%n_bonds /= 6_i32 .or. &
      net_tet%n_rings /= 4_i32 .or. net_tet%n_cages /= 1_i32 .or. &
      net_tet%poincare_hopf_residual /= 0_i32) then
    write(*, '(A,5I4)') "Tetrahedron CP counts (a,b,r,c,res): ", net_tet%n_attractors, net_tet%n_bonds, &
                        net_tet%n_rings, net_tet%n_cages, net_tet%poincare_hopf_residual
    error stop "Tetrahedron Poincare-Hopf topology mismatch"
  end if

  ! Verify degree-guided octree search finds CPs autonomously on a sub-box around a bond CP
  call find_cps_by_degree(f_tri, [0.0_dp, 0.1_dp, -0.5_dp], [0.6_dp, 0.7_dp, 0.5_dp], &
                          3_i32, 0.08_dp, 32_i32, n_deg, deg_pos, deg_val, deg_eigs, deg_type, err)
  call assert_ok(err, "find_cps_by_degree")
  if (n_deg < 1_i32 .or. deg_type(1) /= CP_TYPE_BOND) error stop "Degree octree search missed BCP"

  ! 3. Discrete Morse + 0D persistence filtering test: 2 tall peaks + 1 tiny noise bump
  do iz = 1_i32, 9_i32
    do iy = 1_i32, 9_i32
      do ix = 1_i32, 9_i32
        g3(ix, iy, iz) = exp(-0.4_dp * (real(ix - 3, dp)**2 + real(iy - 5, dp)**2 + real(iz - 5, dp)**2)) + &
                         exp(-0.4_dp * (real(ix - 7, dp)**2 + real(iy - 5, dp)**2 + real(iz - 5, dp)**2))
      end do
    end do
  end do
  g3(5, 3, 5) = g3(5, 3, 5) + 0.002_dp  ! tiny spurious bump
  call discrete_morse_3d_maxima_persistence(9_i32, 9_i32, 9_i32, g3, 0.05_dp, 0.05_dp, &
                                            16_i32, n_dm, dm_ijk, dm_val, dm_pers)
  if (n_dm /= 2_i32) then
    write(*, '(A,I0)') "Expected 2 persistent maxima, got ", n_dm
    error stop "Discrete Morse persistence filter failed"
  end if

  write(*, '(A)') "PASS test_cp_complete"
end program test_cp_complete
