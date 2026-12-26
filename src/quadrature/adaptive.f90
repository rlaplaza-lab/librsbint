module librsbint_adaptive
  use librsbint_kinds,      only: dp, i32, i64
  use librsbint_config,     only: DEFAULT_QUAD_ATOL, DEFAULT_QUAD_RTOL, DEFAULT_QUAD_INIT_LEVEL, &
                                  DEFAULT_QUAD_MAX_DEPTH, DEFAULT_QUAD_MAX_POINTS, DEFAULT_QUAD_RULE_ORDER
  use librsbint_errors,     only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_labels,     only: BASIN_AMBIGUOUS
  use librsbint_utils,      only: sort_indices_by_dp
  use librsbint_cell,       only: octree_cell_t, CELL_STATE_INTERIOR, CELL_STATE_EXTERIOR
  use librsbint_partition,  only: partition_t
  use librsbint_octree,     only: octree_t, octree_init_uniform, octree_classify_all, &
                                  octree_refine_mask
  use librsbint_field_api,  only: field_t
  use librsbint_cell_rules, only: eval_cell_points_classified, eval_cell_rule_scalar
  use librsbint_omp_utils,  only: compensated_sum_dp
  implicit none
  private

  real(dp), parameter :: GEOM_ERR_FLOOR_COEF = 0.05_dp
  real(dp), parameter :: NUC_TIER_REL_BAND   = 0.75_dp
  real(dp), parameter :: NUC_TIER_STEP_FRAC  = 0.40_dp
  real(dp), parameter :: ERR_MARK_REL_FLOOR  = 0.05_dp

  type, public :: quadrature_t
    integer(i64) :: nq                    = 0_i64
    integer(i32) :: ncells                = 0_i32
    integer(i32) :: rule_order            = DEFAULT_QUAD_RULE_ORDER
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
    integer(i64), allocatable :: basin_id(:)      ! (nq)
    integer(i32), allocatable :: cell_id(:)       ! (nq)
    integer(i32), allocatable :: status(:)        ! (nq)
  end type quadrature_t

  public :: build_adaptive_quadrature

contains

  ! Estimate local integration error on an octree leaf comparing order_lo vs order_hi rules.
  subroutine estimate_cell_error(cell, part, order_lo, order_hi, integral_hi, &
                                 err_smooth, err_geom, err, fld)
    type(octree_cell_t), intent(in) :: cell
    type(partition_t),   intent(in) :: part
    integer(i32),        intent(in) :: order_lo, order_hi
    real(dp),            intent(out) :: integral_hi, err_smooth, err_geom
    type(error_t),       intent(inout) :: err
    type(field_t),       intent(in), optional :: fld

    real(dp) :: i_lo, abs_lo, amb_lo, i_hi, abs_hi, amb_hi, diff

    integral_hi = 0.0_dp
    err_smooth  = 0.0_dp
    err_geom    = 0.0_dp
    if (cell%state == CELL_STATE_EXTERIOR) then
      call err%clear(); return
    end if

    call eval_cell_rule_scalar(cell, part, order_lo, i_lo, abs_lo, amb_lo, err, fld=fld)
    if (.not. err%is_ok()) return
    call eval_cell_rule_scalar(cell, part, order_hi, i_hi, abs_hi, amb_hi, err, fld=fld)
    if (.not. err%is_ok()) return

    integral_hi = i_hi
    diff = abs(i_hi - i_lo)
    if (cell%state == CELL_STATE_INTERIOR) then
      err_smooth = diff
    else
      err_geom = max(diff, GEOM_ERR_FLOOR_COEF * max(abs_hi, abs_lo) / real(order_hi, dp)) + amb_hi
    end if
    call err%clear()
  end subroutine estimate_cell_error

  ! Build an error-controlled adaptive quadrature point cloud on an octree over [bbox_min, bbox_max].
  ! Caches per-cell error estimates across iterations so only newly split children are re-evaluated.
  subroutine build_adaptive_quadrature(part, bbox_min, bbox_max, quad, err, &
                                       fld, nuc_coords, nuc_h_targets, atol, rtol, &
                                       init_level, max_depth, max_points, rule_order, &
                                       field_hash)
    type(partition_t),  intent(in)  :: part
    real(dp),           intent(in)  :: bbox_min(3), bbox_max(3)
    type(quadrature_t), intent(out) :: quad
    type(error_t),      intent(inout) :: err
    type(field_t),      intent(in), optional :: fld
    real(dp),           intent(in), optional :: nuc_coords(:,:)
    real(dp),           intent(in), optional :: nuc_h_targets(:)
    real(dp),           intent(in), optional :: atol, rtol
    integer(i32),       intent(in), optional :: init_level, max_depth, rule_order
    integer(i64),       intent(in), optional :: max_points, field_hash

    type(octree_t) :: tree
    real(dp) :: tol_a, tol_r, tot_int, tot_es, tot_eg, tot_err, budget, thresh
    real(dp) :: rord_scale, max_ratio, ratio_i
    integer(i32) :: lvl0, dmax, rord, ord_lo, ord_hi, i, iter, max_iter, n_active
    integer(i32) :: n_mark, k_cap, n_pts_cell, npts_out, n_to_split, istat
    integer(i64) :: pmax, nq_est, offset, n_amb, step_pts
    real(dp), allocatable :: cell_int(:), cell_es(:), cell_eg(:), cell_etot(:)
    integer(i32), allocatable :: order_idx(:)
    logical, allocatable :: mask(:)
    type(error_t) :: local_err
    logical :: any_err, drop_ext, has_fld

    tol_a = DEFAULT_QUAD_ATOL;       if (present(atol))       tol_a = atol
    tol_r = DEFAULT_QUAD_RTOL;       if (present(rtol))       tol_r = rtol
    lvl0  = DEFAULT_QUAD_INIT_LEVEL; if (present(init_level)) lvl0  = init_level
    dmax  = DEFAULT_QUAD_MAX_DEPTH;  if (present(max_depth))  dmax  = max_depth
    pmax  = DEFAULT_QUAD_MAX_POINTS; if (present(max_points)) pmax  = max_points
    rord  = DEFAULT_QUAD_RULE_ORDER; if (present(rule_order)) rord  = rule_order

    if (rord < 2_i32 .or. rord > 12_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "rule_order must be in [2, 12]")
      return
    end if
    ord_lo = max(2_i32, rord - 2_i32)
    ord_hi = rord
    if (ord_lo == ord_hi) ord_hi = rord + 2_i32
    has_fld = present(fld)

    call octree_init_uniform(bbox_min, bbox_max, lvl0, tree, err)
    if (.not. err%is_ok()) return

    call octree_classify_all(tree, part, err, nuc_coords=nuc_coords, nuc_h_targets=nuc_h_targets)
    if (.not. err%is_ok()) return

    drop_ext = (.not. part%exhaustive)
    max_iter = max(1_i32, 3_i32 * (dmax - lvl0 + 1_i32))

    tot_es  = 0.0_dp
    tot_eg  = 0.0_dp
    tot_err = 0.0_dp

    do iter = 1_i32, max_iter
      n_active = 0_i32
      do i = 1_i32, tree%ncells
        if (tree%cells(i)%state /= CELL_STATE_EXTERIOR) n_active = n_active + 1_i32
      end do
      nq_est = int(n_active, i64) * int(rord * rord * rord, i64)
      k_cap  = int(max(1_i64, (pmax - nq_est) / (7_i64 * int(rord * rord * rord, i64))), i32)

      ! Priority 0: resolve most under-resolved nuclear-cusp tier first
      if (iter < max_iter .and. nq_est < pmax) then
        rord_scale = real(rord, dp) / 4.0_dp
        max_ratio = 0.0_dp
        do i = 1_i32, tree%ncells
          if (tree%cells(i)%state == CELL_STATE_EXTERIOR) cycle
          if (tree%cells(i)%has_nucleus .and. tree%cells(i)%nuc_h_target > 0.0_dp .and. &
              tree%cells(i)%level < dmax) then
            ratio_i = tree%cells(i)%side / (tree%cells(i)%nuc_h_target * rord_scale)
            if (ratio_i > 1.0_dp .and. ratio_i > max_ratio) max_ratio = ratio_i
          end if
        end do
        if (max_ratio > 1.0_dp) then
          allocate(mask(tree%ncells))
          mask = .false.
          n_to_split = 0_i32
          do i = 1_i32, tree%ncells
            if (tree%cells(i)%state == CELL_STATE_EXTERIOR) cycle
            if (tree%cells(i)%has_nucleus .and. tree%cells(i)%nuc_h_target > 0.0_dp .and. &
                tree%cells(i)%level < dmax) then
              ratio_i = tree%cells(i)%side / (tree%cells(i)%nuc_h_target * rord_scale)
              if (ratio_i >= NUC_TIER_REL_BAND * max_ratio .and. ratio_i > 1.0_dp) then
                mask(i) = .true.
                n_to_split = n_to_split + 1_i32
              end if
            end if
          end do
          step_pts = 7_i64 * int(n_to_split, i64) * int(rord * rord * rord, i64)
          if (n_to_split > 0_i32 .and. n_to_split <= k_cap .and. &
              step_pts <= int(NUC_TIER_STEP_FRAC * real(pmax, dp), i64)) then
            call octree_refine_mask(tree, mask, part, err, nuc_coords=nuc_coords, &
                                    nuc_h_targets=nuc_h_targets, &
                                    max_level_cap=dmax, drop_exterior=drop_ext)
            deallocate(mask)
            if (.not. err%is_ok()) return
            cycle
          end if
          deallocate(mask)
        end if
      end if

      allocate(cell_int(tree%ncells), cell_es(tree%ncells), cell_eg(tree%ncells), &
               cell_etot(tree%ncells), order_idx(tree%ncells), mask(tree%ncells))
      any_err = .false.

      !$omp parallel default(none) &
      !$omp shared(tree, part, fld, has_fld, ord_lo, ord_hi, cell_int, cell_es, cell_eg, cell_etot, any_err) &
      !$omp private(i, local_err)
      call local_err%clear()
      !$omp do schedule(dynamic, 4)
      do i = 1_i32, tree%ncells
        if (.not. tree%cells(i)%err_valid) then
          if (has_fld) then
            call estimate_cell_error(tree%cells(i), part, ord_lo, ord_hi, &
                                     tree%cells(i)%int_est, tree%cells(i)%err_smooth, &
                                     tree%cells(i)%err_geom, local_err, fld=fld)
          else
            call estimate_cell_error(tree%cells(i), part, ord_lo, ord_hi, &
                                     tree%cells(i)%int_est, tree%cells(i)%err_smooth, &
                                     tree%cells(i)%err_geom, local_err)
          end if
          tree%cells(i)%err_est   = tree%cells(i)%err_smooth + tree%cells(i)%err_geom
          tree%cells(i)%err_valid = local_err%is_ok()
          if (.not. local_err%is_ok()) then
            !$omp atomic write
            any_err = .true.
          end if
        end if
        cell_int(i)  = tree%cells(i)%int_est
        cell_es(i)   = tree%cells(i)%err_smooth
        cell_eg(i)   = tree%cells(i)%err_geom
        cell_etot(i) = tree%cells(i)%err_est
      end do
      !$omp end do
      !$omp end parallel

      if (any_err) then
        deallocate(cell_int, cell_es, cell_eg, cell_etot, order_idx, mask)
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Error during adaptive cell error estimation")
        return
      end if

      tot_int = compensated_sum_dp(cell_int)
      tot_es  = compensated_sum_dp(cell_es)
      tot_eg  = compensated_sum_dp(cell_eg)
      tot_err = tot_es + tot_eg
      budget  = max(tol_a, tol_r * abs(tot_int))

      if (tot_err <= budget .or. nq_est >= pmax .or. iter == max_iter) then
        deallocate(cell_int, cell_es, cell_eg, cell_etot, order_idx, mask)
        exit
      end if

      do i = 1_i32, tree%ncells
        order_idx(i) = i
      end do
      call sort_indices_by_dp(order_idx, cell_etot, descending=.true.)

      mask   = .false.
      thresh = max(ERR_MARK_REL_FLOOR * cell_etot(order_idx(1)), budget / real(max(1_i32, n_active * 4_i32), dp))

      n_mark     = 0_i32
      n_to_split = 0_i32
      do i = 1_i32, tree%ncells
        if (n_mark >= k_cap) exit
        if (cell_etot(order_idx(i)) < thresh .and. n_mark > 0_i32) exit
        if (tree%cells(order_idx(i))%state == CELL_STATE_EXTERIOR) cycle
        if (tree%cells(order_idx(i))%level >= dmax) cycle
        mask(order_idx(i)) = .true.
        n_mark     = n_mark + 1_i32
        n_to_split = n_to_split + 1_i32
      end do

      if (n_to_split == 0_i32) then
        deallocate(cell_int, cell_es, cell_eg, cell_etot, order_idx, mask)
        exit
      end if

      call octree_refine_mask(tree, mask, part, err, nuc_coords=nuc_coords, &
                              nuc_h_targets=nuc_h_targets, &
                              max_level_cap=dmax, drop_exterior=drop_ext)
      deallocate(cell_int, cell_es, cell_eg, cell_etot, order_idx, mask)
      if (.not. err%is_ok()) return
    end do

    ! Assemble final compact Morton-sorted quadrature point cloud (excluding EXTERIOR cells)
    n_active = 0_i32
    do i = 1_i32, tree%ncells
      if (tree%cells(i)%state /= CELL_STATE_EXTERIOR) n_active = n_active + 1_i32
    end do

    n_pts_cell = rord * rord * rord
    quad%ncells     = n_active
    quad%rule_order = rord
    quad%max_level  = tree%max_level
    quad%nq         = int(n_active, i64) * int(n_pts_cell, i64)
    quad%root_min   = tree%root_min
    quad%root_side  = tree%root_side
    quad%source_partition_hash = part%partition_hash
    quad%field_hash            = 0_i64
    if (present(field_hash)) quad%field_hash = field_hash
    quad%est_err_smooth   = tot_es
    quad%est_err_geometry = tot_eg
    quad%est_err_total    = tot_err
    quad%target_atol      = tol_a

    allocate(quad%cells(max(1_i32, n_active)), &
             quad%cell_offsets(n_active + 1_i32), &
             quad%x(3, max(1_i64, quad%nq)), &
             quad%w(max(1_i64, quad%nq)), &
             quad%basin_id(max(1_i64, quad%nq)), &
             quad%cell_id(max(1_i64, quad%nq)), &
             quad%status(max(1_i64, quad%nq)), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate final quadrature_t arrays")
      return
    end if

    n_active = 0_i32
    do i = 1_i32, tree%ncells
      if (tree%cells(i)%state /= CELL_STATE_EXTERIOR) then
        n_active = n_active + 1_i32
        quad%cells(n_active) = tree%cells(i)
        quad%cell_offsets(n_active) = int(n_active - 1_i32, i64) * int(n_pts_cell, i64) + 1_i64
      end if
    end do
    quad%cell_offsets(n_active + 1_i32) = quad%nq + 1_i64

    any_err = .false.
    n_amb   = 0_i64

    !$omp parallel default(none) shared(quad, part, rord, n_pts_cell, any_err) &
    !$omp private(i, offset, npts_out, local_err) reduction(+:n_amb)
    call local_err%clear()
    !$omp do schedule(dynamic, 4)
    do i = 1_i32, quad%ncells
      offset = quad%cell_offsets(i)
      call eval_cell_points_classified( &
        quad%cells(i), part, rord, npts_out, &
        quad%x(:, offset:offset + n_pts_cell - 1_i64), &
        quad%w(offset:offset + n_pts_cell - 1_i64), &
        quad%basin_id(offset:offset + n_pts_cell - 1_i64), &
        quad%status(offset:offset + n_pts_cell - 1_i64), local_err)
      quad%cell_id(offset:offset + n_pts_cell - 1_i64) = i
      n_amb = n_amb + count(quad%basin_id(offset:offset + n_pts_cell - 1_i64) == BASIN_AMBIGUOUS, kind=i64)
      if (.not. local_err%is_ok()) then
        !$omp atomic write
        any_err = .true.
      end if
    end do
    !$omp end do
    !$omp end parallel

    quad%n_ambiguous_pts = n_amb
    if (any_err) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Error populating final quadrature point cloud")
      return
    end if
    call err%clear()
  end subroutine build_adaptive_quadrature

end module librsbint_adaptive
