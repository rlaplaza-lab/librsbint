module librsbint_adaptive
  use librsbint_kinds,          only: dp, i32, i64
  use librsbint_config,         only: DEFAULT_QUAD_ATOL, DEFAULT_QUAD_RTOL, DEFAULT_QUAD_INIT_LEVEL, &
                                      DEFAULT_QUAD_MAX_DEPTH, DEFAULT_QUAD_MAX_POINTS, DEFAULT_QUAD_RULE_ORDER, &
                                      RULE_FAMILY_TENSOR_GL, RULE_FAMILY_MINIMAL, &
                                      CUTCELL_MODE_OFF, CUTCELL_MODE_IMPLICIT, CUTCELL_MODE_ALL
  use librsbint_errors,         only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_labels,         only: CLASS_OK, BASIN_AMBIGUOUS
  use librsbint_utils,          only: sort_indices_by_dp
  use librsbint_lattice,        only: lattice_t, lattice_cart_to_tile, lattice_tile_to_cart, &
                                      lattice_mic_vec, lattice_wrap_cart
  use librsbint_orbitals,       only: REPR_GRID
  use librsbint_cell,           only: octree_cell_t, octree_lookup_t, &
                                      CELL_STATE_INTERIOR, CELL_STATE_EXTERIOR, CELL_STATE_BOUNDARY, &
                                      CELL_KIND_CUBE, CELL_KIND_BETA_SPHERE, CELL_KIND_TAIL_FRUSTUM, &
                                      CELL_KIND_CUBE_EXCISED
  use librsbint_partition,      only: partition_t, PART_KIND_IMPLICIT, PART_KIND_QTAIM, &
                                      PART_KIND_ELF, PART_KIND_GRADIENT_FIELD
  use librsbint_octree,         only: octree_t, octree_init_uniform, octree_classify_all, &
                                      octree_refine_mask, octree_build_lookup
  use librsbint_field_api,      only: field_t, FIELD_PERIODIC_GRID, field_eval_batch
  use librsbint_gauss_rules,    only: box_minimal_cube_npts
  use librsbint_cutcell_algoim, only: algoim_implicit_cell_rule, algoim_gradient_flow_cutcell_rule
  use librsbint_beta_sphere,    only: build_beta_sphere_rule, BETA_N_RAD, &
                                      beta_pou_chi, BETA_POU_S0, beta_tier_for_atom, BETA_TIER_STANDARD
  use librsbint_tail_frusta,    only: build_exterior_frusta_rule
  use librsbint_classifier,     only: classify_points_batch
  use librsbint_cell_rules,     only: eval_cell_points_classified, eval_cell_error_pair
  use librsbint_omp_utils,      only: compensated_sum_dp
  use librsbint_mpi_context,    only: mpi_context_t, mpi_allreduce_sum_1d_dp, mpi_allreduce_max_i32
  implicit none
  private

  real(dp), parameter :: GEOM_ERR_FLOOR_COEF = 0.05_dp
  real(dp), parameter :: NUC_TIER_REL_BAND   = 0.75_dp
  real(dp), parameter :: NUC_TIER_STEP_FRAC  = 0.40_dp
  real(dp), parameter :: DORFLER_THETA       = 0.55_dp

  type :: cell_cloud_t
    integer(i32) :: npts = 0_i32
    real(dp),     allocatable :: x(:,:)
    real(dp),     allocatable :: w(:)
    integer(i64), allocatable :: bid(:)
    integer(i32), allocatable :: st(:)
  end type cell_cloud_t

  type, public :: quadrature_t
    type(lattice_t) :: lattice
    integer(i64) :: nq                    = 0_i64
    integer(i32) :: ncells                = 0_i32
    integer(i32) :: rule_order            = DEFAULT_QUAD_RULE_ORDER
    integer(i32) :: rule_family           = RULE_FAMILY_TENSOR_GL
    integer(i32) :: cutcell_mode          = CUTCELL_MODE_IMPLICIT
    integer(i32) :: max_level             = 0_i32
    integer(i64) :: source_partition_hash = 0_i64
    integer(i64) :: field_hash            = 0_i64
    real(dp)     :: root_min(3)           = 0.0_dp
    real(dp)     :: root_side             = 1.0_dp
    real(dp)     :: est_err_smooth        = 0.0_dp
    real(dp)     :: est_err_geometry      = 0.0_dp
    real(dp)     :: est_err_total         = 0.0_dp
    integer(i64) :: n_ambiguous_pts       = 0_i64
    real(dp)     :: target_atol           = DEFAULT_QUAD_ATOL

    type(octree_cell_t), allocatable :: cells(:)
    integer(i64), allocatable :: cell_offsets(:)  ! (ncells + 1), 1-based CSR offsets
    real(dp),     allocatable :: x(:,:)           ! (3, nq)
    real(dp),     allocatable :: w(:)             ! (nq)
    real(dp),     allocatable :: pou_w(:)         ! (nq): smooth PoU factor (1-sum chi on octree, chi on beta)
    integer(i64), allocatable :: basin_id(:)      ! (nq)
    integer(i32), allocatable :: cell_id(:)       ! (nq)
    integer(i32), allocatable :: status(:)        ! (nq)
  end type quadrature_t

  public :: build_adaptive_quadrature

contains

  ! Basin-resolved local integration error estimator on an octree leaf.
  subroutine estimate_cell_error(cell, part, order_lo, order_hi, integral_hi, &
                                 err_smooth, err_geom, err, fld, lut, &
                                 n_beta, beta_centers, beta_radii, cutcell_mode)
    type(octree_cell_t),   intent(in)    :: cell
    type(partition_t),     intent(in)    :: part
    integer(i32),          intent(in)    :: order_lo, order_hi
    real(dp),              intent(out)   :: integral_hi, err_smooth, err_geom
    type(error_t),         intent(inout) :: err
    type(field_t),         intent(in), optional :: fld
    type(octree_lookup_t), intent(in), optional :: lut
    integer(i32),          intent(in), optional :: n_beta, cutcell_mode
    real(dp),              intent(in), optional :: beta_centers(:,:), beta_radii(:)

    real(dp) :: abs_hi, sdiff, bdiff, amb_hi, floor_coef
    logical  :: used_cc

    integral_hi = 0.0_dp
    err_smooth  = 0.0_dp
    err_geom    = 0.0_dp
    if (cell%state == CELL_STATE_EXTERIOR) then
      call err%clear(); return
    end if

    used_cc = .false.
    if (present(n_beta) .and. present(beta_centers) .and. present(beta_radii)) then
      call eval_cell_error_pair(cell, part, order_lo, order_hi, integral_hi, abs_hi, &
                                sdiff, bdiff, amb_hi, err, fld=fld, lut=lut, &
                                n_beta=n_beta, beta_centers=beta_centers, beta_radii=beta_radii, &
                                cutcell_mode=cutcell_mode, used_cutcell=used_cc)
    else
      call eval_cell_error_pair(cell, part, order_lo, order_hi, integral_hi, abs_hi, &
                                sdiff, bdiff, amb_hi, err, fld=fld, lut=lut, &
                                cutcell_mode=cutcell_mode, used_cutcell=used_cc)
    end if
    if (.not. err%is_ok()) return

    if (cell%state == CELL_STATE_INTERIOR) then
      err_smooth = sdiff
    else
      err_smooth = merge(sdiff, 0.0_dp, part%exhaustive)
      ! Algoim quadratic cut-cells achieve O(h^4) geometric accuracy (no staircase O(h) floor!)
      floor_coef = merge(0.002_dp * cell%side * cell%side, GEOM_ERR_FLOOR_COEF, used_cc)
      err_geom   = max(max(0.0_dp, bdiff - err_smooth), &
                       floor_coef * abs_hi / real(order_hi, dp)) + amb_hi
    end if
    call err%clear()
  end subroutine estimate_cell_error

  subroutine assign_cloud_ok(cloud, n_in, pts, wts, bids)
    type(cell_cloud_t),        intent(out)   :: cloud
    integer(i32),              intent(in)    :: n_in
    real(dp),     allocatable, intent(inout) :: pts(:,:), wts(:)
    integer(i64), allocatable, intent(inout) :: bids(:)
    if (n_in > 0_i32) then
      cloud%npts = n_in
      allocate(cloud%x(3, n_in), cloud%w(n_in), cloud%bid(n_in), cloud%st(n_in))
      cloud%x   = pts(:, 1:n_in)
      cloud%w   = wts(1:n_in)
      cloud%bid = bids(1:n_in)
      cloud%st  = CLASS_OK
    else
      cloud%npts = 0_i32
    end if
    if (allocated(pts))  deallocate(pts)
    if (allocated(wts))  deallocate(wts)
    if (allocated(bids)) deallocate(bids)
  end subroutine assign_cloud_ok

  ! Check whether box [xmin, xmax] is completely inside, intersecting, or outside sphere B(ctr, rad)
  pure integer(i32) function box_sphere_relation(xmin, xmax, ctr, rad) result(rel)
    ! rel = -1: completely inside sphere; 0: intersecting boundary; +1: completely outside sphere
    real(dp), intent(in) :: xmin(3), xmax(3), ctr(3), rad
    real(dp) :: dmin2, dmax2, d1, d2, dc
    integer(i32) :: ax

    dmin2 = 0.0_dp; dmax2 = 0.0_dp
    do ax = 1_i32, 3_i32
      if (ctr(ax) < xmin(ax)) then
        dc = xmin(ax) - ctr(ax); dmin2 = dmin2 + dc * dc
      else if (ctr(ax) > xmax(ax)) then
        dc = ctr(ax) - xmax(ax); dmin2 = dmin2 + dc * dc
      end if
      d1 = abs(ctr(ax) - xmin(ax))
      d2 = abs(ctr(ax) - xmax(ax))
      dc = max(d1, d2)
      dmax2 = dmax2 + dc * dc
    end do

    if (dmax2 <= rad * rad) then
      rel = -1_i32
    else if (dmin2 >= rad * rad) then
      rel = 1_i32
    else
      rel = 0_i32
    end if
  end function box_sphere_relation

  ! Unified box-vs-sphere relation handling both Cartesian (0D) and tiled fractional (PBC) boxes.
  pure integer(i32) function cell_beta_relation(is_per, lat, cmin, cmax, ctr, rad) result(rel)
    logical,         intent(in) :: is_per
    type(lattice_t), intent(in) :: lat
    real(dp),        intent(in) :: cmin(3), cmax(3), ctr(3), rad
    real(dp) :: cmid(3), c_cart(3), corner(3), dr_m(3), dr_c(3), r_box, d_ctr, d2_max, d2_min
    integer(i32) :: ix, iy, iz

    if (.not. is_per) then
      rel = box_sphere_relation(cmin, cmax, ctr, rad)
      return
    end if
    cmid   = 0.5_dp * (cmin + cmax)
    c_cart = lattice_tile_to_cart(lat, cmid)
    call lattice_mic_vec(lat, ctr, c_cart, dr_m)
    d_ctr  = sqrt(dot_product(dr_m, dr_m))
    r_box  = 0.0_dp
    d2_max = 0.0_dp
    d2_min = huge(1.0_dp)
    do iz = 0_i32, 1_i32
      do iy = 0_i32, 1_i32
        do ix = 0_i32, 1_i32
          corner = lattice_tile_to_cart(lat, [merge(cmin(1), cmax(1), ix == 0_i32), &
                                              merge(cmin(2), cmax(2), iy == 0_i32), &
                                              merge(cmin(3), cmax(3), iz == 0_i32)])
          dr_c   = corner - c_cart
          r_box  = max(r_box, sqrt(dot_product(dr_c, dr_c)))
          d2_max = max(d2_max, dot_product(dr_m + dr_c, dr_m + dr_c))
          d2_min = min(d2_min, dot_product(dr_m + dr_c, dr_m + dr_c))
        end do
      end do
    end do
    if (d2_max <= rad * rad) then
      rel = -1_i32
    else if (d_ctr - r_box >= rad) then
      rel = 1_i32
    else
      rel = 0_i32
    end if
  end function cell_beta_relation

  ! Refinement ratio for any nucleus inside cell c that is NOT covered by a PoU beta-sphere.
  pure real(dp) function uncovered_nuc_ratio(c, natom_in, rord_scale, &
                                             nuc_coords, nuc_covered, nuc_h_targets) result(ratio)
    type(octree_cell_t), intent(in) :: c
    integer(i32),        intent(in) :: natom_in
    real(dp),            intent(in) :: rord_scale
    real(dp),            intent(in) :: nuc_coords(:,:)
    logical,             intent(in) :: nuc_covered(:)
    real(dp),            intent(in), optional :: nuc_h_targets(:)
    integer(i32) :: k

    ratio = 0.0_dp
    if (.not. c%has_nucleus .or. c%nuc_h_target <= 0.0_dp) return
    do k = 1_i32, natom_in
      if (nuc_covered(k)) cycle
      if (all(nuc_coords(:, k) >= c%xmin - 1.0e-9_dp .and. &
              nuc_coords(:, k) <= c%xmax + 1.0e-9_dp)) then
        if (present(nuc_h_targets)) then
          ratio = max(ratio, c%side / (nuc_h_targets(k) * rord_scale))
        else
          ratio = max(ratio, c%side / (c%nuc_h_target * rord_scale))
        end if
      end if
    end do
  end function uncovered_nuc_ratio

  ! Build an error-controlled adaptive quadrature point cloud on an octree over [bbox_min, bbox_max].
  ! Supports Saye (Algoim) cut-cell high-order quadrature, certified nuclear beta-spheres,
  ! inverted-coordinate R^3 exterior frusta, minimal interior cubatures, and Morton LUT short-circuiting.
  subroutine build_adaptive_quadrature(part, bbox_min, bbox_max, quad, err, &
                                       fld, nuc_coords, nuc_h_targets, atol, rtol, &
                                       init_level, max_depth, max_points, rule_order, &
                                       field_hash, rule_family, cutcell_mode, &
                                       use_beta_spheres, use_tail_frusta, nuc_charges, mpi_ctx)
    type(partition_t),  intent(in)  :: part
    real(dp),           intent(in)  :: bbox_min(3), bbox_max(3)
    type(quadrature_t), intent(out) :: quad
    type(error_t),      intent(inout) :: err
    type(field_t),      intent(in), optional :: fld
    real(dp),           intent(in), optional :: nuc_coords(:,:)
    real(dp),           intent(in), optional :: nuc_h_targets(:)
    real(dp),           intent(in), optional :: nuc_charges(:)
    real(dp),           intent(in), optional :: atol, rtol
    integer(i32),       intent(in), optional :: init_level, max_depth, rule_order, rule_family, cutcell_mode
    integer(i64),       intent(in), optional :: max_points, field_hash
    logical,            intent(in), optional :: use_beta_spheres, use_tail_frusta
    type(mpi_context_t), intent(in), optional :: mpi_ctx

    type(octree_t)        :: tree
    type(octree_lookup_t) :: lut
    real(dp) :: tol_a, tol_r, tot_int, tot_es, tot_eg, tot_err, budget, split_err_tot, mark_err_acc, mark_err_tgt
    real(dp) :: err_i, last_mark_err, h_min_grid, r_beta_min_res
    real(dp) :: rord_scale, max_ratio, ratio_i, beta_c(3), beta_r, shift_nuc, d_nuc, r_hi, r_lo, r_mid, r_cert
    real(dp) :: sh_dirs(3, 26), sh_pts(3, 26), sh_confs(26), nuc_pt(3, 1), nuc_conf(1), inv_n, dx_b, dy_b, dz_b, r_b, pw
    integer(i32) :: lvl0, dmax, rord, rfam, cmode, ord_lo, ord_hi, i, k, j, iter, max_iter, n_active
    integer(i32) :: n_mark, k_cap, n_pts_int, n_pts_bnd, npts_out, n_to_split, istat, nuc_k, natom_in, sh_id
    integer(i32) :: n_beta, n_tail_cells, rel, n_tot_cells, n_alg, n_tail_pts, ix_d, iy_d, iz_d, it_b, q_loc
    integer(i32) :: nuc_st(1), sh_st(26), rank, nprocs, n_inv, inv_pos, err_loc, err_glob
    integer(i64) :: pmax, nq_est, offset, n_amb, step_pts, q_tot, p_end, nuc_bid(1), sh_bid(26)
    real(dp),     allocatable :: cell_int(:), cell_es(:), cell_eg(:), cell_etot(:)
    real(dp),     allocatable :: inv_int(:), inv_es(:), inv_eg(:)
    real(dp),     allocatable :: beta_centers(:,:), beta_radii(:), tmp_pts(:,:), tmp_wts(:), tail_confs(:)
    real(dp),     allocatable :: tree_nuc_coords(:,:), tree_nuc_h(:)
    real(dp) :: eff_bmin(3), eff_bmax(3), dr_m(3)
    logical  :: is_per
    integer(i64), allocatable :: beta_bids(:), tmp_bids(:), tail_bids(:)
    integer(i32), allocatable :: beta_tiers(:), order_idx(:), active_tree_idx(:), tail_sts(:), inv_cells(:)
    real(dp) :: z_nuc_k
    logical,      allocatable :: mask(:), is_excised(:), inside_beta(:), nuc_covered(:)
    type(cell_cloud_t), allocatable :: clouds(:)
    type(error_t) :: local_err, sync_err
    logical :: any_err, drop_ext, has_fld, do_beta, do_tail, used_alg, is_grad_part, cell_in_beta, ok_sh, smooth_phase, use_mpi

    tol_a   = DEFAULT_QUAD_ATOL;       if (present(atol))             tol_a   = atol
    tol_r   = DEFAULT_QUAD_RTOL;       if (present(rtol))             tol_r   = rtol
    lvl0    = DEFAULT_QUAD_INIT_LEVEL; if (present(init_level))       lvl0    = init_level
    dmax    = DEFAULT_QUAD_MAX_DEPTH;  if (present(max_depth))        dmax    = max_depth
    pmax    = DEFAULT_QUAD_MAX_POINTS; if (present(max_points))       pmax    = max_points
    rord    = DEFAULT_QUAD_RULE_ORDER; if (present(rule_order))       rord    = rule_order
    rfam    = RULE_FAMILY_TENSOR_GL;   if (present(rule_family))      rfam    = rule_family
    cmode   = CUTCELL_MODE_IMPLICIT;   if (present(cutcell_mode))     cmode   = cutcell_mode
    do_beta = .false.;                 if (present(use_beta_spheres)) do_beta = use_beta_spheres
    do_tail = .false.;                 if (present(use_tail_frusta))  do_tail = use_tail_frusta

    is_per = part%lattice%is_periodic
    if (is_per) then
      do_tail  = .false.
      eff_bmin = 0.0_dp
      eff_bmax = real(part%lattice%tile, dp)
      lvl0     = max(lvl0, part%lattice%tile_min_level)
      dmax     = max(dmax, lvl0 + 2_i32)
      ! Smooth volumetric grids and pseudopotential FFT grids have no nuclear 1/r cusp -> skip beta-spheres
      if (present(fld)) then
        if (fld%kind == FIELD_PERIODIC_GRID) do_beta = .false.
        if (associated(fld%state)) then
          if (fld%state%repr_kind == REPR_GRID) do_beta = .false.
        end if
      end if
    else
      eff_bmin = bbox_min
      eff_bmax = bbox_max
    end if

    if (rord < 2_i32 .or. rord > 12_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "rule_order must be in [2, 12]")
      return
    end if
    ord_lo = max(2_i32, rord - 1_i32)
    ord_hi = rord
    if (ord_lo == ord_hi) ord_hi = rord + 1_i32
    has_fld = present(fld)
    is_grad_part = (part%kind == PART_KIND_QTAIM .or. part%kind == PART_KIND_ELF .or. &
                    part%kind == PART_KIND_GRADIENT_FIELD)
    rank = 0_i32; nprocs = 1_i32; use_mpi = .false.
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank = mpi_ctx%rank; nprocs = mpi_ctx%nprocs; use_mpi = .true.
      end if
    end if

    n_pts_bnd = rord * rord * rord
    if (rfam == RULE_FAMILY_MINIMAL) then
      n_pts_int = box_minimal_cube_npts(rord)
    else
      n_pts_int = n_pts_bnd
    end if

    ! Collect certified nuclear PoU beta-spheres centered at exact nuclei (1/|r - R_K| == 1/r cancels analytically!)
    ! Works universally on both QTAIM (via certified trapping balls) and ELF/general fields (via shell classification).
    ! Require the octree finest possible cell h_min = L_root / 2^dmax to resolve the PoU transition (1 - chi(r/R_beta)).
    if (is_per) then
      h_min_grid = (real(maxval(part%lattice%tile), dp) * part%lattice%tile_h_scale) / real(ishft(1_i64, dmax), dp)
    else
      h_min_grid = maxval(bbox_max - bbox_min) / real(ishft(1_i64, dmax), dp)
    end if
    r_beta_min_res = h_min_grid / (0.48_dp * (1.0_dp - BETA_POU_S0) * (real(rord, dp) / 4.0_dp))
    n_beta = 0_i32
    natom_in = 0_i32
    if (present(nuc_coords)) natom_in = size(nuc_coords, 2, kind=i32)
    if (do_beta .and. part%nbasins > 0_i32 .and. allocated(part%basins)) then
      allocate(beta_centers(3, part%nbasins + natom_in), &
               beta_radii(part%nbasins + natom_in), &
               beta_bids(part%nbasins + natom_in), &
               beta_tiers(part%nbasins + natom_in), &
               nuc_covered(max(1_i32, natom_in)))
      nuc_covered = .false.
      do k = 1_i32, part%nbasins
        if (part%basins(k)%is_nuclear .and. part%basins(k)%beta_radius >= 0.05_dp) then
          beta_c = part%basins(k)%attractor_pos
          beta_r = part%basins(k)%beta_radius
          nuc_k  = part%basins(k)%nucleus_idx
          if (present(nuc_coords) .and. nuc_k >= 1_i32 .and. nuc_k <= natom_in) then
            if (is_per) then
              call lattice_mic_vec(part%lattice, nuc_coords(:, nuc_k), part%basins(k)%attractor_pos, dr_m)
              shift_nuc = sqrt(dot_product(dr_m, dr_m))
            else
              shift_nuc = sqrt(sum((part%basins(k)%attractor_pos - nuc_coords(:, nuc_k))**2))
            end if
            beta_c    = nuc_coords(:, nuc_k)
            beta_r    = part%basins(k)%beta_radius - shift_nuc
          end if
          if (beta_r >= max(0.05_dp, r_beta_min_res)) then
            n_beta = n_beta + 1_i32
            beta_centers(:, n_beta) = beta_c
            beta_radii(n_beta)      = beta_r
            beta_bids(n_beta)       = part%basins(k)%id
            z_nuc_k = 6.0_dp
            if (present(nuc_charges)) then
              if (nuc_k >= 1_i32 .and. nuc_k <= size(nuc_charges, kind=i32)) z_nuc_k = nuc_charges(nuc_k)
            end if
            beta_tiers(n_beta) = beta_tier_for_atom(z_nuc_k, rord)
            if (nuc_k >= 1_i32 .and. nuc_k <= natom_in) nuc_covered(nuc_k) = .true.
          end if
        end if
      end do

      ! For any remaining nucleus (e.g., ELF core C(Li)/C(C)/C(O) or protonated valence V(H)),
      ! certify a nuclear beta-sphere strictly inside its host basin via 26-direction shell checks.
      if (is_grad_part .and. natom_in > 0_i32 .and. any(.not. nuc_covered(1:natom_in))) then
        sh_id = 0_i32
        do iz_d = -1_i32, 1_i32
          do iy_d = -1_i32, 1_i32
            do ix_d = -1_i32, 1_i32
              if (ix_d == 0_i32 .and. iy_d == 0_i32 .and. iz_d == 0_i32) cycle
              sh_id = sh_id + 1_i32
              inv_n = 1.0_dp / sqrt(real(ix_d*ix_d + iy_d*iy_d + iz_d*iz_d, dp))
              sh_dirs(:, sh_id) = [real(ix_d, dp), real(iy_d, dp), real(iz_d, dp)] * inv_n
            end do
          end do
        end do
        do k = 1_i32, natom_in
          if (nuc_covered(k)) cycle
          nuc_pt(:, 1) = nuc_coords(:, k)
          call classify_points_batch(part, nuc_pt, nuc_bid, nuc_conf, nuc_st, err)
          if (.not. err%is_ok()) then
            call err%clear(); cycle
          end if
          if (nuc_st(1) /= CLASS_OK .or. nuc_bid(1) <= 0_i64) cycle

          r_hi = 0.70_dp
          do j = 1_i32, natom_in
            if (j == k) cycle
            if (is_per) then
              call lattice_mic_vec(part%lattice, nuc_coords(:, k), nuc_coords(:, j), dr_m)
              d_nuc = sqrt(dot_product(dr_m, dr_m))
            else
              d_nuc = sqrt(sum((nuc_coords(:, k) - nuc_coords(:, j))**2))
            end if
            if (0.75_dp * d_nuc < r_hi) r_hi = 0.75_dp * d_nuc
          end do
          do j = 1_i32, n_beta
            if (is_per) then
              call lattice_mic_vec(part%lattice, nuc_coords(:, k), beta_centers(:, j), dr_m)
              d_nuc = sqrt(dot_product(dr_m, dr_m)) - beta_radii(j)
            else
              d_nuc = sqrt(sum((nuc_coords(:, k) - beta_centers(:, j))**2)) - beta_radii(j)
            end if
            if (0.85_dp * d_nuc < r_hi) r_hi = 0.85_dp * d_nuc
          end do
          if (r_hi < 0.08_dp) cycle

          r_lo = 0.0_dp; r_cert = 0.0_dp
          do it_b = 1_i32, 6_i32
            r_mid = merge(r_hi, 0.5_dp * (r_lo + r_hi), it_b == 1_i32)
            if (r_mid < 0.08_dp) exit
            do sh_id = 1_i32, 26_i32
              sh_pts(:, sh_id) = nuc_coords(:, k) + r_mid * sh_dirs(:, sh_id)
            end do
            call classify_points_batch(part, sh_pts, sh_bid, sh_confs, sh_st, err)
            if (.not. err%is_ok()) then; call err%clear(); exit; end if
            ok_sh = all(sh_st == CLASS_OK .and. sh_bid == nuc_bid(1))
            if (ok_sh) then
              do sh_id = 1_i32, 26_i32
                sh_pts(:, sh_id) = nuc_coords(:, k) + (0.5_dp * r_mid) * sh_dirs(:, sh_id)
              end do
              call classify_points_batch(part, sh_pts, sh_bid, sh_confs, sh_st, err)
              if (.not. err%is_ok()) then; call err%clear(); exit; end if
              ok_sh = all(sh_st == CLASS_OK .and. sh_bid == nuc_bid(1))
            end if
            if (ok_sh) then
              r_cert = r_mid; r_lo = r_mid
              if (it_b == 1_i32) exit
            else
              r_hi = r_mid
            end if
          end do
          beta_r = 0.75_dp * r_cert
          if (beta_r >= max(0.08_dp, r_beta_min_res)) then
            n_beta = n_beta + 1_i32
            beta_centers(:, n_beta) = nuc_coords(:, k)
            beta_radii(n_beta)      = beta_r
            beta_bids(n_beta)       = nuc_bid(1)
            z_nuc_k = 6.0_dp
            if (present(nuc_charges)) then
              if (k <= size(nuc_charges, kind=i32)) z_nuc_k = nuc_charges(k)
            end if
            beta_tiers(n_beta) = beta_tier_for_atom(z_nuc_k, rord)
            nuc_covered(k)          = .true.
          end if
        end do
      end if
    end if

    if (is_per .and. present(nuc_coords) .and. natom_in > 0_i32) then
      allocate(tree_nuc_coords(3, natom_in), tree_nuc_h(natom_in))
      do k = 1_i32, natom_in
        tree_nuc_coords(:, k) = lattice_cart_to_tile(part%lattice, lattice_wrap_cart(part%lattice, nuc_coords(:, k)))
        if (present(nuc_h_targets)) then
          tree_nuc_h(k) = nuc_h_targets(k) / max(part%lattice%tile_h_scale, 1.0e-12_dp)
        else
          tree_nuc_h(k) = 0.35_dp / max(part%lattice%tile_h_scale, 1.0e-12_dp)
        end if
      end do
    end if

    call octree_init_uniform(eff_bmin, eff_bmax, lvl0, tree, err, &
                             prune_outside=(has_fld .or. is_per), origin_at_bbox_min=is_per)
    if (.not. err%is_ok()) then
      if (allocated(tree_nuc_coords)) deallocate(tree_nuc_coords, tree_nuc_h)
      if (allocated(nuc_covered)) deallocate(nuc_covered)
      if (allocated(beta_centers)) deallocate(beta_centers, beta_radii, beta_bids, beta_tiers)
      return
    end if

    if (is_per .and. allocated(tree_nuc_coords)) then
      call octree_classify_all(tree, part, err, nuc_coords=tree_nuc_coords, nuc_h_targets=tree_nuc_h)
    else if (present(nuc_coords) .and. present(nuc_h_targets)) then
      call octree_classify_all(tree, part, err, nuc_coords=nuc_coords, nuc_h_targets=nuc_h_targets)
    else if (present(nuc_coords)) then
      call octree_classify_all(tree, part, err, nuc_coords=nuc_coords)
    else
      call octree_classify_all(tree, part, err)
    end if
    if (.not. err%is_ok()) then
      if (allocated(tree_nuc_coords)) deallocate(tree_nuc_coords, tree_nuc_h)
      if (allocated(nuc_covered)) deallocate(nuc_covered)
      if (allocated(beta_centers)) deallocate(beta_centers, beta_radii, beta_bids, beta_tiers)
      return
    end if

    ! Slab vacuum culling: drop empty vacuum cells (max rho < 1e-11) on open-axis slabs before refinement!
    if (is_per .and. part%lattice%pbc_dim < 3_i32 .and. has_fld) then
      block
        real(dp) :: cpts(3, 9), cvals(9), cmin_t(3), cmax_t(3)
        integer(i32) :: ci
        type(error_t) :: v_err
        do ci = 1_i32, tree%ncells
          if (tree%cells(ci)%has_nucleus .or. tree%cells(ci)%state == CELL_STATE_EXTERIOR) cycle
          cmin_t = tree%cells(ci)%xmin; cmax_t = tree%cells(ci)%xmax
          cpts(:, 1) = lattice_tile_to_cart(part%lattice, [cmin_t(1), cmin_t(2), cmin_t(3)])
          cpts(:, 2) = lattice_tile_to_cart(part%lattice, [cmax_t(1), cmin_t(2), cmin_t(3)])
          cpts(:, 3) = lattice_tile_to_cart(part%lattice, [cmin_t(1), cmax_t(2), cmin_t(3)])
          cpts(:, 4) = lattice_tile_to_cart(part%lattice, [cmax_t(1), cmax_t(2), cmin_t(3)])
          cpts(:, 5) = lattice_tile_to_cart(part%lattice, [cmin_t(1), cmin_t(2), cmax_t(3)])
          cpts(:, 6) = lattice_tile_to_cart(part%lattice, [cmax_t(1), cmin_t(2), cmax_t(3)])
          cpts(:, 7) = lattice_tile_to_cart(part%lattice, [cmin_t(1), cmax_t(2), cmax_t(3)])
          cpts(:, 8) = lattice_tile_to_cart(part%lattice, [cmax_t(1), cmax_t(2), cmax_t(3)])
          cpts(:, 9) = lattice_tile_to_cart(part%lattice, 0.5_dp * (cmin_t + cmax_t))
          call field_eval_batch(fld, cpts, cvals, err=v_err)
          if (v_err%is_ok() .and. maxval(abs(cvals)) < 1.0e-11_dp) then
            tree%cells(ci)%state = CELL_STATE_EXTERIOR
          end if
        end do
      end block
    end if

    drop_ext = (.not. part%exhaustive) .or. (is_per .and. part%lattice%pbc_dim < 3_i32)
    max_iter = max(24_i32, 12_i32 * (dmax - lvl0 + 1_i32))

    tot_es  = 0.0_dp
    tot_eg  = 0.0_dp
    tot_err = 0.0_dp

    do iter = 1_i32, max_iter
      allocate(inside_beta(tree%ncells))
      inside_beta = .false.
      n_active = 0_i32
      nq_est   = 0_i64
      do i = 1_i32, tree%ncells
        if (tree%cells(i)%state == CELL_STATE_EXTERIOR) cycle
        if (n_beta > 0_i32) then
          cell_in_beta = .false.
          do k = 1_i32, n_beta
            ! Octree weight (1 - chi_k) vanishes identically inside inner core ball r <= BETA_POU_S0 * R_k
            if (cell_beta_relation(is_per, part%lattice, tree%cells(i)%xmin, tree%cells(i)%xmax, &
                                   beta_centers(:, k), BETA_POU_S0 * beta_radii(k)) == -1_i32) then
              cell_in_beta = .true.; exit
            end if
          end do
          if (cell_in_beta) then
            inside_beta(i) = .true.
            cycle
          end if
        end if
        n_active = n_active + 1_i32
        if (tree%cells(i)%state == CELL_STATE_INTERIOR) then
          nq_est = nq_est + int(n_pts_int, i64)
        else
          nq_est = nq_est + int(n_pts_bnd, i64)
        end if
      end do
      k_cap = int(max(1_i64, (pmax - nq_est) / (7_i64 * int(n_pts_int, i64))), i32)

      ! Priority 0a: resolve under-resolved nuclear-cusp tier for any nucleus NOT covered by a
      ! beta-sphere (must precede PoU shell refinement so uncovered heavy-atom cusps such as ELF
      ! C(O)/C(C) are never starved by light-atom beta-sphere shells).
      if (iter < max_iter .and. nq_est < pmax) then
        rord_scale = real(rord, dp) / 4.0_dp
        max_ratio = 0.0_dp
        do i = 1_i32, tree%ncells
          if (tree%cells(i)%state == CELL_STATE_EXTERIOR .or. inside_beta(i)) cycle
          if (tree%cells(i)%level >= dmax) cycle
          if (.not. tree%cells(i)%has_nucleus .or. tree%cells(i)%nuc_h_target <= 0.0_dp) cycle
          if (n_beta > 0_i32 .and. present(nuc_coords) .and. allocated(nuc_covered)) then
            if (is_per .and. allocated(tree_nuc_coords)) then
              ratio_i = uncovered_nuc_ratio(tree%cells(i), natom_in, rord_scale, &
                                            tree_nuc_coords, nuc_covered, tree_nuc_h)
            else if (present(nuc_h_targets)) then
              ratio_i = uncovered_nuc_ratio(tree%cells(i), natom_in, rord_scale, &
                                            nuc_coords, nuc_covered, nuc_h_targets)
            else
              ratio_i = uncovered_nuc_ratio(tree%cells(i), natom_in, rord_scale, &
                                            nuc_coords, nuc_covered)
            end if
          else
            ratio_i = tree%cells(i)%side / (tree%cells(i)%nuc_h_target * rord_scale)
          end if
          if (ratio_i > 1.0_dp .and. ratio_i > max_ratio) max_ratio = ratio_i
        end do
        if (max_ratio > 1.0_dp) then
          allocate(mask(tree%ncells))
          mask = .false.
          n_to_split = 0_i32
          do i = 1_i32, tree%ncells
            if (tree%cells(i)%state == CELL_STATE_EXTERIOR .or. inside_beta(i)) cycle
            if (tree%cells(i)%level >= dmax) cycle
            if (.not. tree%cells(i)%has_nucleus .or. tree%cells(i)%nuc_h_target <= 0.0_dp) cycle
            if (n_beta > 0_i32 .and. present(nuc_coords) .and. allocated(nuc_covered)) then
              if (present(nuc_h_targets)) then
                ratio_i = uncovered_nuc_ratio(tree%cells(i), natom_in, rord_scale, &
                                              nuc_coords, nuc_covered, nuc_h_targets)
              else
                ratio_i = uncovered_nuc_ratio(tree%cells(i), natom_in, rord_scale, &
                                              nuc_coords, nuc_covered)
              end if
            else
              ratio_i = tree%cells(i)%side / (tree%cells(i)%nuc_h_target * rord_scale)
            end if
            if (ratio_i >= NUC_TIER_REL_BAND * max_ratio .and. ratio_i > 1.0_dp) then
              mask(i) = .true.
              n_to_split = n_to_split + 1_i32
            end if
          end do
          step_pts = 7_i64 * int(n_to_split, i64) * int(n_pts_int, i64)
          if (n_to_split > 0_i32 .and. n_to_split <= k_cap .and. &
              step_pts <= int(0.55_dp * real(pmax, dp), i64)) then
            call refine_tree_masked(mask)
            deallocate(mask, inside_beta)
            if (.not. err%is_ok()) then
              if (allocated(nuc_covered)) deallocate(nuc_covered)
              if (allocated(beta_centers)) deallocate(beta_centers, beta_radii, beta_bids, beta_tiers)
              return
            end if
            cycle
          end if
          deallocate(mask)
        end if
      end if

      ! Priority 0b: ensure octree cubes overlapping the active core (0.75 * R_beta) of any PoU
      ! beta-sphere resolve chi(r^2 / R_beta^2) before boundary refinement can starve them.
      if (iter < max_iter .and. nq_est < pmax .and. n_beta > 0_i32) then
        rord_scale = 0.42_dp * (real(rord, dp) / 4.0_dp)
        max_ratio  = 0.0_dp
        do i = 1_i32, tree%ncells
          if (tree%cells(i)%state == CELL_STATE_EXTERIOR .or. inside_beta(i)) cycle
          if (tree%cells(i)%level >= dmax) cycle
          do k = 1_i32, n_beta
            if (cell_beta_relation(is_per, part%lattice, tree%cells(i)%xmin, tree%cells(i)%xmax, &
                                   beta_centers(:, k), 0.75_dp * beta_radii(k)) <= 0_i32) then
              ratio_i = (tree%cells(i)%side * merge(part%lattice%tile_h_scale, 1.0_dp, is_per)) / &
                        (rord_scale * beta_radii(k))
              if (ratio_i > 1.0_dp .and. ratio_i > max_ratio) max_ratio = ratio_i
            end if
          end do
        end do
        if (max_ratio > 1.0_dp) then
          allocate(mask(tree%ncells))
          mask = .false.
          n_to_split = 0_i32
          do i = 1_i32, tree%ncells
            if (tree%cells(i)%state == CELL_STATE_EXTERIOR .or. inside_beta(i)) cycle
            if (tree%cells(i)%level >= dmax) cycle
            do k = 1_i32, n_beta
              if (cell_beta_relation(is_per, part%lattice, tree%cells(i)%xmin, tree%cells(i)%xmax, &
                                     beta_centers(:, k), 0.75_dp * beta_radii(k)) <= 0_i32) then
                ratio_i = (tree%cells(i)%side * merge(part%lattice%tile_h_scale, 1.0_dp, is_per)) / &
                          (rord_scale * beta_radii(k))
                if (ratio_i >= NUC_TIER_REL_BAND * max_ratio .and. ratio_i > 1.0_dp) then
                  mask(i) = .true.
                  n_to_split = n_to_split + 1_i32
                  exit
                end if
              end if
            end do
          end do
          step_pts = 7_i64 * int(n_to_split, i64) * int(n_pts_int, i64)
          if (n_to_split > 0_i32 .and. n_to_split <= k_cap .and. &
              step_pts <= int(0.55_dp * real(pmax, dp), i64)) then
            call refine_tree_masked(mask)
            deallocate(mask, inside_beta)
            if (.not. err%is_ok()) then
              if (allocated(nuc_covered)) deallocate(nuc_covered)
              if (allocated(beta_centers)) deallocate(beta_centers, beta_radii, beta_bids, beta_tiers)
              return
            end if
            cycle
          end if
          deallocate(mask)
        end if
      end if

      call octree_build_lookup(tree, lut)
      allocate(cell_int(tree%ncells), cell_es(tree%ncells), cell_eg(tree%ncells), &
               cell_etot(tree%ncells), order_idx(tree%ncells), mask(tree%ncells), &
               inv_cells(tree%ncells))
      any_err = .false.

      n_inv = 0_i32
      do i = 1_i32, tree%ncells
        if (.not. inside_beta(i) .and. .not. tree%cells(i)%err_valid) then
          n_inv = n_inv + 1_i32
          inv_cells(n_inv) = i
        end if
      end do

      if (n_inv > 0_i32) then
        allocate(inv_int(n_inv), inv_es(n_inv), inv_eg(n_inv))
        inv_int = 0.0_dp; inv_es = 0.0_dp; inv_eg = 0.0_dp

        !$omp parallel default(none) &
        !$omp shared(tree, part, fld, has_fld, lut, ord_lo, ord_hi, cmode, &
        !$omp        n_beta, beta_centers, beta_radii, n_inv, inv_cells, &
        !$omp        inv_int, inv_es, inv_eg, rank, nprocs, any_err) &
        !$omp private(inv_pos, i, local_err)
        call local_err%clear()
        !$omp do schedule(dynamic, 4)
        do inv_pos = rank + 1_i32, n_inv, nprocs
          i = inv_cells(inv_pos)
          if (has_fld .and. n_beta > 0_i32) then
            call estimate_cell_error(tree%cells(i), part, ord_lo, ord_hi, &
                                     inv_int(inv_pos), inv_es(inv_pos), inv_eg(inv_pos), &
                                     local_err, fld=fld, lut=lut, n_beta=n_beta, &
                                     beta_centers=beta_centers, beta_radii=beta_radii, &
                                     cutcell_mode=cmode)
          else if (has_fld) then
            call estimate_cell_error(tree%cells(i), part, ord_lo, ord_hi, &
                                     inv_int(inv_pos), inv_es(inv_pos), inv_eg(inv_pos), &
                                     local_err, fld=fld, lut=lut, cutcell_mode=cmode)
          else if (n_beta > 0_i32) then
            call estimate_cell_error(tree%cells(i), part, ord_lo, ord_hi, &
                                     inv_int(inv_pos), inv_es(inv_pos), inv_eg(inv_pos), &
                                     local_err, lut=lut, n_beta=n_beta, &
                                     beta_centers=beta_centers, beta_radii=beta_radii, &
                                     cutcell_mode=cmode)
          else
            call estimate_cell_error(tree%cells(i), part, ord_lo, ord_hi, &
                                     inv_int(inv_pos), inv_es(inv_pos), inv_eg(inv_pos), &
                                     local_err, lut=lut, cutcell_mode=cmode)
          end if
          if (.not. local_err%is_ok()) then
            !$omp atomic write
            any_err = .true.
          end if
        end do
        !$omp end do
        !$omp end parallel

        if (use_mpi) then
          err_loc = merge(1_i32, 0_i32, any_err)
          call mpi_allreduce_max_i32(mpi_ctx, err_loc, err_glob, sync_err)
          if (err_glob /= 0_i32 .or. .not. sync_err%is_ok()) any_err = .true.
          if (.not. any_err) then
            call mpi_allreduce_sum_1d_dp(mpi_ctx, inv_int, sync_err)
            if (sync_err%is_ok()) call mpi_allreduce_sum_1d_dp(mpi_ctx, inv_es, sync_err)
            if (sync_err%is_ok()) call mpi_allreduce_sum_1d_dp(mpi_ctx, inv_eg, sync_err)
            if (.not. sync_err%is_ok()) any_err = .true.
          end if
        end if

        if (.not. any_err) then
          do inv_pos = 1_i32, n_inv
            i = inv_cells(inv_pos)
            tree%cells(i)%int_est    = inv_int(inv_pos)
            tree%cells(i)%err_smooth = inv_es(inv_pos)
            tree%cells(i)%err_geom   = inv_eg(inv_pos)
            tree%cells(i)%err_est    = inv_es(inv_pos) + inv_eg(inv_pos)
            tree%cells(i)%err_valid  = .true.
          end do
        end if
        deallocate(inv_int, inv_es, inv_eg)
      end if
      deallocate(inv_cells)

      if (any_err) then
        deallocate(cell_int, cell_es, cell_eg, cell_etot, order_idx, mask, inside_beta)
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Error during adaptive cell error estimation")
        return
      end if

      do i = 1_i32, tree%ncells
        if (inside_beta(i)) then
          cell_int(i) = 0.0_dp; cell_es(i) = 0.0_dp; cell_eg(i) = 0.0_dp; cell_etot(i) = 0.0_dp
        else
          cell_int(i)  = tree%cells(i)%int_est
          cell_es(i)   = tree%cells(i)%err_smooth
          cell_eg(i)   = tree%cells(i)%err_geom
          cell_etot(i) = tree%cells(i)%err_est
        end if
      end do

      tot_int = compensated_sum_dp(cell_int)
      tot_es  = compensated_sum_dp(cell_es)
      tot_eg  = compensated_sum_dp(cell_eg)
      tot_err = tot_es + tot_eg
      budget  = max(tol_a, tol_r * abs(tot_int))

      if (tot_err <= budget .or. nq_est >= pmax .or. iter == max_iter) then
        deallocate(cell_int, cell_es, cell_eg, cell_etot, order_idx, mask, inside_beta)
        exit
      end if

      ! Two-phase Dorfler marking:
      !   Phase A (smooth-first): while total smooth integrand error exceeds budget (and < 65% of pmax),
      !           refine smooth error (O(h^{2p}) convergence) so total molecular observables converge first.
      !   Phase B (boundary polish): once smooth error is below budget (or smooth cap reached),
      !           spend remaining budget refining inter-basin boundaries (err_geom) for sharp per-basin values.
      split_err_tot = 0.0_dp
      do i = 1_i32, tree%ncells
        if (tree%cells(i)%state == CELL_STATE_EXTERIOR .or. inside_beta(i)) cycle
        if (tree%cells(i)%level >= dmax) cycle
        split_err_tot = split_err_tot + cell_es(i)
      end do
      smooth_phase = (has_fld .and. part%exhaustive .and. split_err_tot > budget .and. &
                      nq_est < int(merge(0.85_dp, 0.70_dp, split_err_tot > 5.0_dp * budget) * real(pmax, dp), i64))

      do i = 1_i32, tree%ncells
        order_idx(i) = i
      end do
      if (smooth_phase) then
        call sort_indices_by_dp(order_idx, cell_es, descending=.true.)
        mark_err_tgt = DORFLER_THETA * split_err_tot
      else
        call sort_indices_by_dp(order_idx, cell_etot, descending=.true.)
        split_err_tot = 0.0_dp
        do i = 1_i32, tree%ncells
          if (tree%cells(order_idx(i))%state == CELL_STATE_EXTERIOR .or. inside_beta(order_idx(i))) cycle
          if (tree%cells(order_idx(i))%level >= dmax) cycle
          split_err_tot = split_err_tot + cell_etot(order_idx(i))
        end do
        mark_err_tgt = DORFLER_THETA * split_err_tot
      end if

      mask = .false.
      mark_err_acc  = 0.0_dp
      last_mark_err = 0.0_dp
      k_cap = min(k_cap, max(8_i32, n_active / 3_i32))

      n_mark     = 0_i32
      n_to_split = 0_i32
      do i = 1_i32, tree%ncells
        if (tree%cells(order_idx(i))%state == CELL_STATE_EXTERIOR .or. inside_beta(order_idx(i))) cycle
        if (tree%cells(order_idx(i))%level >= dmax) cycle
        err_i = merge(cell_es(order_idx(i)), cell_etot(order_idx(i)), smooth_phase)
        if (err_i <= 0.0_dp .and. n_mark > 0_i32) exit
        if ((n_mark >= k_cap .or. mark_err_acc >= mark_err_tgt) .and. n_mark > 0_i32) then
          ! Preserve exact point-group symmetry by keeping all remaining cells tied with last_mark_err
          if (err_i < (1.0_dp - 1.0e-9_dp) * last_mark_err .or. n_mark >= k_cap + 12_i32) exit
        end if
        mark_err_acc  = mark_err_acc + err_i
        last_mark_err = err_i
        mask(order_idx(i)) = .true.
        n_mark     = n_mark + 1_i32
        n_to_split = n_to_split + 1_i32
      end do

      if (n_to_split == 0_i32) then
        deallocate(cell_int, cell_es, cell_eg, cell_etot, order_idx, mask, inside_beta)
        exit
      end if

      call refine_tree_masked(mask)
      deallocate(cell_int, cell_es, cell_eg, cell_etot, order_idx, mask, inside_beta)
      if (.not. err%is_ok()) return
    end do

    ! Assemble per-cell point clouds (supporting variable-count Algoim cut-cells, beta-spheres, and R^3 tails)
    call octree_build_lookup(tree, lut)
    allocate(active_tree_idx(tree%ncells))
    n_active = 0_i32
    do i = 1_i32, tree%ncells
      if (tree%cells(i)%state == CELL_STATE_EXTERIOR) cycle
      ! Drop octree cells completely inside an inner PoU beta-core ball (where 1 - chi_k == 0 identically)
      if (n_beta > 0_i32) then
        rel = 1_i32
        do k = 1_i32, n_beta
          if (cell_beta_relation(is_per, part%lattice, tree%cells(i)%xmin, tree%cells(i)%xmax, &
                                 beta_centers(:, k), BETA_POU_S0 * beta_radii(k)) == -1_i32) then
            rel = -1_i32; exit
          end if
        end do
        if (rel == -1_i32) cycle
      end if
      n_active = n_active + 1_i32
      active_tree_idx(n_active) = i
    end do

    n_tail_cells = merge(1_i32, 0_i32, do_tail)
    n_tot_cells  = n_active + n_beta + n_tail_cells
    allocate(clouds(max(1_i32, n_tot_cells)), is_excised(max(1_i32, n_active)), stat=istat)
    if (istat /= 0) then
      deallocate(active_tree_idx)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate cell cloud buffers")
      return
    end if
    is_excised = .false.

    any_err = .false.
    !$omp parallel default(none) &
    !$omp shared(tree, active_tree_idx, n_active, part, lut, rord, rfam, cmode, is_grad_part, &
    !$omp        n_pts_int, n_pts_bnd, clouds, is_excised, any_err) &
    !$omp private(i, used_alg, n_alg, npts_out, tmp_pts, tmp_wts, tmp_bids, local_err)
    call local_err%clear()
    !$omp do schedule(dynamic, 4)
    do i = 1_i32, n_active
      associate (c => tree%cells(active_tree_idx(i)))
        if (c%state == CELL_STATE_BOUNDARY .and. part%kind == PART_KIND_IMPLICIT .and. &
            cmode >= CUTCELL_MODE_IMPLICIT) then
          is_excised(i) = .true.
          call algoim_implicit_cell_rule(c, part, rord, n_alg, tmp_pts, tmp_wts, tmp_bids, local_err)
          call assign_cloud_ok(clouds(i), merge(n_alg, 0_i32, local_err%is_ok()), tmp_pts, tmp_wts, tmp_bids)
        else if (c%state == CELL_STATE_BOUNDARY .and. is_grad_part .and. cmode == CUTCELL_MODE_ALL) then
          call algoim_gradient_flow_cutcell_rule(c, part, rord, n_alg, tmp_pts, tmp_wts, tmp_bids, &
                                                 used_alg, local_err, lut=lut)
          if (local_err%is_ok() .and. used_alg .and. n_alg > 0_i32) then
            is_excised(i) = .true.
            call assign_cloud_ok(clouds(i), n_alg, tmp_pts, tmp_wts, tmp_bids)
          else
            if (allocated(tmp_pts))  deallocate(tmp_pts)
            if (allocated(tmp_wts))  deallocate(tmp_wts)
            if (allocated(tmp_bids)) deallocate(tmp_bids)
            clouds(i)%npts = n_pts_bnd
            allocate(clouds(i)%x(3, n_pts_bnd), clouds(i)%w(n_pts_bnd), &
                     clouds(i)%bid(n_pts_bnd), clouds(i)%st(n_pts_bnd))
            call eval_cell_points_classified(c, part, rord, npts_out, clouds(i)%x, clouds(i)%w, &
                                             clouds(i)%bid, clouds(i)%st, local_err, lut=lut, rule_family=rfam)
          end if
        else
          npts_out = merge(n_pts_int, n_pts_bnd, c%state == CELL_STATE_INTERIOR)
          clouds(i)%npts = npts_out
          allocate(clouds(i)%x(3, npts_out), clouds(i)%w(npts_out), &
                   clouds(i)%bid(npts_out), clouds(i)%st(npts_out))
          call eval_cell_points_classified(c, part, rord, npts_out, clouds(i)%x, clouds(i)%w, &
                                           clouds(i)%bid, clouds(i)%st, local_err, lut=lut, rule_family=rfam)
          clouds(i)%npts = npts_out
        end if
      end associate

      if (.not. local_err%is_ok()) then
        !$omp atomic write
        any_err = .true.
      end if
    end do
    !$omp end do
    !$omp end parallel

    if (any_err) then
      deallocate(active_tree_idx, clouds, is_excised)
      if (allocated(beta_centers)) deallocate(beta_centers, beta_radii, beta_bids, beta_tiers)
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Error populating quadrature cell clouds")
      return
    end if

    ! Populate certified beta-sphere cells (Z- and quality-tiered)
    do k = 1_i32, n_beta
      i = n_active + k
      call build_beta_sphere_rule(beta_centers(:, k), beta_radii(k), BETA_N_RAD, n_alg, tmp_pts, tmp_wts, &
                                  tier_in=beta_tiers(k))
      clouds(i)%npts = n_alg
      allocate(clouds(i)%x(3, n_alg), clouds(i)%w(n_alg), clouds(i)%bid(n_alg), clouds(i)%st(n_alg))
      clouds(i)%x   = tmp_pts
      clouds(i)%w   = tmp_wts
      clouds(i)%bid = beta_bids(k)
      clouds(i)%st  = CLASS_OK
      deallocate(tmp_pts, tmp_wts)
    end do

    ! Populate inverted-coordinate exterior frusta cell for exact R^3 tails if enabled
    if (do_tail) then
      i = n_active + n_beta + 1_i32
      call build_exterior_frusta_rule(tree%root_min, tree%root_side, 8_i32, 4_i32, n_tail_pts, tmp_pts, tmp_wts)
      allocate(tail_bids(n_tail_pts), tail_confs(n_tail_pts), tail_sts(n_tail_pts))
      call classify_points_batch(part, tmp_pts, tail_bids, tail_confs, tail_sts, err, lut=lut)
      if (.not. err%is_ok()) then
        deallocate(active_tree_idx, clouds, is_excised, tmp_pts, tmp_wts, tail_bids, tail_confs, tail_sts)
        if (allocated(beta_centers)) deallocate(beta_centers, beta_radii, beta_bids, beta_tiers)
        return
      end if
      clouds(i)%npts = n_tail_pts
      allocate(clouds(i)%x(3, n_tail_pts), clouds(i)%w(n_tail_pts), &
               clouds(i)%bid(n_tail_pts), clouds(i)%st(n_tail_pts))
      clouds(i)%x   = tmp_pts
      clouds(i)%w   = tmp_wts
      clouds(i)%bid = tail_bids
      clouds(i)%st  = tail_sts
      deallocate(tmp_pts, tmp_wts, tail_bids, tail_confs, tail_sts)
    end if

    ! Pack non-empty clouds into flat CSR quadrature_t
    q_tot = 0_i64
    n_tot_cells = 0_i32
    do i = 1_i32, n_active + n_beta + n_tail_cells
      if (clouds(i)%npts > 0_i32) then
        n_tot_cells = n_tot_cells + 1_i32
        q_tot = q_tot + int(clouds(i)%npts, i64)
      end if
    end do

    quad%lattice      = part%lattice
    quad%ncells       = n_tot_cells
    quad%rule_order   = rord
    quad%rule_family  = rfam
    quad%cutcell_mode = cmode
    quad%max_level    = tree%max_level
    quad%nq           = q_tot
    quad%root_min     = tree%root_min
    quad%root_side    = tree%root_side
    quad%source_partition_hash = part%partition_hash
    quad%field_hash            = 0_i64
    if (present(field_hash)) quad%field_hash = field_hash
    quad%est_err_smooth   = tot_es
    quad%est_err_geometry = tot_eg
    quad%est_err_total    = tot_err
    quad%target_atol      = tol_a

    allocate(quad%cells(max(1_i32, n_tot_cells)), &
             quad%cell_offsets(n_tot_cells + 1_i32), &
             quad%x(3, max(1_i64, quad%nq)), &
             quad%w(max(1_i64, quad%nq)), &
             quad%pou_w(max(1_i64, quad%nq)), &
             quad%basin_id(max(1_i64, quad%nq)), &
             quad%cell_id(max(1_i64, quad%nq)), &
             quad%status(max(1_i64, quad%nq)), stat=istat)
    if (istat /= 0) then
      deallocate(active_tree_idx, clouds, is_excised)
      if (allocated(beta_centers)) deallocate(beta_centers, beta_radii, beta_bids, beta_tiers)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate final quadrature_t arrays")
      return
    end if
    quad%pou_w = 1.0_dp

    offset = 1_i64
    n_amb  = 0_i64
    n_tot_cells = 0_i32
    do i = 1_i32, n_active + n_beta + n_tail_cells
      if (clouds(i)%npts <= 0_i32) cycle
      n_tot_cells = n_tot_cells + 1_i32
      p_end = offset + int(clouds(i)%npts, i64) - 1_i64
      quad%cell_offsets(n_tot_cells) = offset
      quad%x(:, offset:p_end)        = clouds(i)%x(:, 1:clouds(i)%npts)
      quad%w(offset:p_end)           = clouds(i)%w(1:clouds(i)%npts)
      quad%basin_id(offset:p_end)    = clouds(i)%bid(1:clouds(i)%npts)
      quad%status(offset:p_end)      = clouds(i)%st(1:clouds(i)%npts)
      quad%cell_id(offset:p_end)     = n_tot_cells

      if (i <= n_active) then
        quad%cells(n_tot_cells) = tree%cells(active_tree_idx(i))
        if (is_excised(i)) quad%cells(n_tot_cells)%cell_kind = CELL_KIND_CUBE_EXCISED
        if (n_beta > 0_i32) then
          do q_loc = 1_i32, clouds(i)%npts
            pw = 1.0_dp
            do k = 1_i32, n_beta
              if (is_per) then
                call lattice_mic_vec(part%lattice, beta_centers(:, k), clouds(i)%x(:, q_loc), dr_m)
                r_b = sqrt(dot_product(dr_m, dr_m))
              else
                dx_b = clouds(i)%x(1, q_loc) - beta_centers(1, k)
                dy_b = clouds(i)%x(2, q_loc) - beta_centers(2, k)
                dz_b = clouds(i)%x(3, q_loc) - beta_centers(3, k)
                r_b  = sqrt(dx_b*dx_b + dy_b*dy_b + dz_b*dz_b)
              end if
              if (r_b < beta_radii(k)) pw = pw - beta_pou_chi(r_b / beta_radii(k))
            end do
            pw = max(0.0_dp, pw)
            quad%pou_w(offset + int(q_loc - 1_i32, i64)) = pw
            quad%w(offset + int(q_loc - 1_i32, i64))     = clouds(i)%w(q_loc) * pw
          end do
        end if
      else if (i <= n_active + n_beta) then
        k = i - n_active
        quad%cells(n_tot_cells)%cell_kind   = CELL_KIND_BETA_SPHERE
        quad%cells(n_tot_cells)%level       = beta_tiers(k)
        quad%cells(n_tot_cells)%xmin        = beta_centers(:, k) - beta_radii(k)
        quad%cells(n_tot_cells)%xmax        = beta_centers(:, k) + beta_radii(k)
        quad%cells(n_tot_cells)%side        = 2.0_dp * beta_radii(k)
        quad%cells(n_tot_cells)%volume      = (4.0_dp / 3.0_dp) * 3.14159265358979323846_dp * (beta_radii(k)**3)
        quad%cells(n_tot_cells)%state       = CELL_STATE_INTERIOR
        quad%cells(n_tot_cells)%basin_id    = beta_bids(k)
        quad%cells(n_tot_cells)%has_nucleus = .true.
        do q_loc = 1_i32, clouds(i)%npts
          dx_b = clouds(i)%x(1, q_loc) - beta_centers(1, k)
          dy_b = clouds(i)%x(2, q_loc) - beta_centers(2, k)
          dz_b = clouds(i)%x(3, q_loc) - beta_centers(3, k)
          r_b  = sqrt(dx_b*dx_b + dy_b*dy_b + dz_b*dz_b)
          pw   = beta_pou_chi(r_b / beta_radii(k))
          quad%pou_w(offset + int(q_loc - 1_i32, i64)) = pw
          quad%w(offset + int(q_loc - 1_i32, i64))     = clouds(i)%w(q_loc) * pw
          if (is_per) then
            quad%x(:, offset + int(q_loc - 1_i32, i64)) = lattice_wrap_cart(part%lattice, clouds(i)%x(:, q_loc))
          end if
        end do
      else
        quad%cells(n_tot_cells)%cell_kind   = CELL_KIND_TAIL_FRUSTUM
        quad%cells(n_tot_cells)%level       = 0_i32
        quad%cells(n_tot_cells)%xmin        = tree%root_min
        quad%cells(n_tot_cells)%xmax        = tree%root_min + tree%root_side
        quad%cells(n_tot_cells)%side        = tree%root_side
        quad%cells(n_tot_cells)%state       = CELL_STATE_BOUNDARY
        quad%cells(n_tot_cells)%has_nucleus = .false.
      end if

      n_amb  = n_amb + count(clouds(i)%bid(1:clouds(i)%npts) == BASIN_AMBIGUOUS, kind=i64)
      offset = p_end + 1_i64
    end do
    quad%cell_offsets(n_tot_cells + 1_i32) = offset
    quad%n_ambiguous_pts = n_amb

    deallocate(active_tree_idx, clouds, is_excised)
    if (allocated(tree_nuc_coords)) deallocate(tree_nuc_coords, tree_nuc_h)
    if (allocated(nuc_covered)) deallocate(nuc_covered)
    if (allocated(beta_centers)) deallocate(beta_centers, beta_radii, beta_bids, beta_tiers)
    call err%clear()

  contains

    subroutine refine_tree_masked(rmask)
      logical, intent(in) :: rmask(:)
      if (is_per .and. allocated(tree_nuc_coords)) then
        call octree_refine_mask(tree, rmask, part, err, nuc_coords=tree_nuc_coords, &
                                nuc_h_targets=tree_nuc_h, &
                                max_level_cap=dmax, drop_exterior=drop_ext)
      else if (present(nuc_coords) .and. present(nuc_h_targets)) then
        call octree_refine_mask(tree, rmask, part, err, nuc_coords=nuc_coords, &
                                nuc_h_targets=nuc_h_targets, &
                                max_level_cap=dmax, drop_exterior=drop_ext)
      else if (present(nuc_coords)) then
        call octree_refine_mask(tree, rmask, part, err, nuc_coords=nuc_coords, &
                                max_level_cap=dmax, drop_exterior=drop_ext)
      else
        call octree_refine_mask(tree, rmask, part, err, &
                                max_level_cap=dmax, drop_exterior=drop_ext)
      end if
    end subroutine refine_tree_masked

  end subroutine build_adaptive_quadrature

end module librsbint_adaptive
