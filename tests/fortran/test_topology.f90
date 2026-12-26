program test_topology
  use librsbint_kinds,           only: dp, i32, i64
  use librsbint_errors,          only: error_t
  use librsbint_labels,          only: CLASS_OK, CLASS_OUTSIDE, CLASS_AMBIGUOUS, &
                                       split_combined_basin_id
  use librsbint_cell,            only: octree_cell_t, CELL_STATE_BOUNDARY
  use librsbint_boundary,        only: classify_octree_cell
  use librsbint_field_api,       only: field_t, field_make_analytic_gauss
  use librsbint_test_utils,      only: assert_ok
  use librsbint_partition,       only: partition_t, PART_KIND_GRADIENT_FIELD, &
                                       IMPLICIT_SPHERE, IMPLICIT_ELLIPSOID, &
                                       IMPLICIT_TWO_SPHERES, IMPLICIT_HALFSPACE, &
                                       BOOL_INTERSECTION, BOOL_COMMON_REFINEMENT, &
                                       partition_make_implicit, partition_make_boolean
  use librsbint_critical_points, only: find_critical_point, CP_MODE_ANY, CP_TYPE_BOND
  use librsbint_attractors,      only: partition_from_field
  use librsbint_classifier,      only: classify_point
  use librsbint_octree,          only: octree_t, octree_init_uniform, octree_classify_all, &
                                       octree_refine_boundaries, octree_total_volume
  use librsbint_connectivity,    only: octree_label_components
  implicit none

  type(field_t), target :: fld
  type(partition_t), target :: part_g, part_s1, part_s2, part_hs, part_bool, part_cr, part_tiny
  type(octree_t) :: tree
  type(octree_cell_t) :: probe_cell
  type(error_t) :: err
  real(dp) :: centers(3, 2), alphas(2), amps(2), bmin(3), bmax(3)
  real(dp) :: cp_pos(3), cp_val, eigs(3), conf, vol_tot, expected_vol
  integer(i32) :: cp_type, st, ncomp, i
  integer(i64) :: bid, id1, id2
  logical :: conv

  ! 1. Analytic symmetric two-Gaussian field: maxima near (0,0,-1) and (0,0,+1), bond saddle at (0,0,0)
  centers(:, 1) = [0.0_dp, 0.0_dp, -1.0_dp]
  centers(:, 2) = [0.0_dp, 0.0_dp,  1.0_dp]
  alphas = [1.5_dp, 1.5_dp]
  amps   = [1.0_dp, 1.0_dp]
  call field_make_analytic_gauss(centers, alphas, amps, fld, err)
  if (.not. err%is_ok()) error stop "field_make_analytic_gauss failed"

  bmin = [-3.0_dp, -3.0_dp, -3.0_dp]
  bmax = [ 3.0_dp,  3.0_dp,  3.0_dp]

  ! Verify (3,-1) saddle CP at origin
  call find_critical_point(fld, [0.02_dp, -0.01_dp, 0.01_dp], CP_MODE_ANY, bmin, bmax, &
                           cp_pos, cp_val, eigs, cp_type, conv, err)
  if (.not. conv .or. cp_type /= CP_TYPE_BOND) error stop "failed to classify (3,-1) bond saddle"
  if (sqrt(sum(cp_pos**2)) > 1.0e-6_dp) error stop "saddle location inaccurate"

  ! Discover attractors and test separatrix classification
  call partition_from_field(PART_KIND_GRADIENT_FIELD, fld, bmin, bmax, part_g, err, ngrid_axis=9_i32)
  if (.not. err%is_ok() .or. part_g%nbasins /= 2_i32) error stop "expected 2 attractors in double-Gaussian"

  call classify_point(part_g, [0.4_dp, -0.3_dp, -0.6_dp], bid, conf, st, err)
  if (st /= CLASS_OK .or. bid /= 1_i64) error stop "negative-z point misclassified"

  call classify_point(part_g, [-0.3_dp, 0.5_dp, 0.7_dp], bid, conf, st, err)
  if (st /= CLASS_OK .or. bid /= 2_i64) error stop "positive-z point misclassified"

  ! Exact saddle on separatrix must be flagged AMBIGUOUS (never falsely captured!)
  call classify_point(part_g, [0.0_dp, 0.0_dp, 0.0_dp], bid, conf, st, err)
  if (st /= CLASS_AMBIGUOUS) error stop "exact saddle point not flagged AMBIGUOUS"

  ! 2. Disconnected domain (two separated spheres sharing basin_id = 1)
  call partition_make_implicit(IMPLICIT_TWO_SPHERES, bmin, bmax, &
                               [-1.2_dp, 0.0_dp, 0.0_dp], [0.6_dp, 0.6_dp, 0.0_dp], &
                               part_s2, err, center2=[1.2_dp, 0.0_dp, 0.0_dp], basin_id=1_i64)
  if (.not. err%is_ok()) error stop "two_spheres partition failed"

  call octree_init_uniform(bmin, bmax, 2_i32, tree, err)
  call octree_classify_all(tree, part_s2, err)
  call octree_refine_boundaries(tree, part_s2, 3_i32, 6_i32, err)
  if (.not. err%is_ok()) error stop "octree boundary refinement failed"

  ! Verify exact volume conservation and monotonic Morton ordering across mixed levels
  vol_tot = octree_total_volume(tree)
  expected_vol = tree%root_side**3
  if (abs(vol_tot - expected_vol) > 1.0e-11_dp * expected_vol) error stop "octree volume not conserved"

  do i = 1_i32, tree%ncells - 1_i32
    if (tree%cells(i)%morton_id > tree%cells(i + 1)%morton_id) error stop "Morton order violated"
  end do

  call octree_label_components(tree, ncomp, err)
  if (.not. err%is_ok() .or. ncomp /= 2_i32) then
    write(*, '(A,I0)') "Expected 2 disconnected components, got ", ncomp
    error stop "disconnected component detection failed"
  end if

  ! 3. Boolean operations: sphere intersect halfspace & common refinement
  call partition_make_implicit(IMPLICIT_SPHERE, bmin, bmax, [0.0_dp, 0.0_dp, 0.0_dp], &
                               [1.0_dp, 0.0_dp, 0.0_dp], part_s1, err, basin_id=1_i64)
  call partition_make_implicit(IMPLICIT_HALFSPACE, bmin, bmax, [0.0_dp, 0.0_dp, 0.0_dp], &
                               [1.0_dp, 0.0_dp, 0.0_dp], part_hs, err, &
                               normal=[0.0_dp, 0.0_dp, 1.0_dp], plane_offset=0.0_dp, basin_id=1_i64)

  call partition_make_boolean(BOOL_INTERSECTION, part_s1, part_hs, part_bool, err)
  call classify_point(part_bool, [0.0_dp, 0.0_dp, -0.5_dp], bid, conf, st, err)
  if (st /= CLASS_OK .or. bid /= 1_i64) error stop "hemisphere interior misclassified"
  call classify_point(part_bool, [0.0_dp, 0.0_dp, 0.5_dp], bid, conf, st, err)
  if (st /= CLASS_OUTSIDE) error stop "hemisphere exterior misclassified"

  ! Common refinement of sphere (basin 1) and double-Gaussian (basins 1, 2)
  call partition_make_boolean(BOOL_COMMON_REFINEMENT, part_g, part_s1, part_cr, err)
  call assert_ok(err, "common refinement")
  call classify_point(part_cr, [0.0_dp, 0.0_dp, 0.5_dp], bid, conf, st, err)
  call assert_ok(err, "classify common refinement")
  call split_combined_basin_id(bid, id1, id2)
  if (st /= CLASS_OK .or. id1 /= 2_i64 .or. id2 /= 1_i64) error stop "common refinement ID failed"

  ! 4. Regression: coarse cell containing a small ellipsoid whose 27 stencil points are all OUTSIDE must be BOUNDARY
  call partition_make_implicit(IMPLICIT_ELLIPSOID, bmin, bmax, [0.35_dp, 0.35_dp, 0.35_dp], &
                               [0.10_dp, 0.08_dp, 0.06_dp], part_tiny, err, basin_id=1_i64)
  call assert_ok(err, "tiny ellipsoid")
  probe_cell%xmin = [-2.0_dp, -2.0_dp, -2.0_dp]
  probe_cell%xmax = [ 2.0_dp,  2.0_dp,  2.0_dp]
  probe_cell%side = 4.0_dp
  probe_cell%level = 0_i32
  call classify_octree_cell(part_tiny, probe_cell, err)
  call assert_ok(err, "classify_octree_cell")
  if (probe_cell%state /= CELL_STATE_BOUNDARY) then
    error stop "Coarse cell enclosing an attractor with exterior stencil must be CELL_STATE_BOUNDARY"
  end if

  write(*, '(A)') "test_topology PASSED"
end program test_topology
