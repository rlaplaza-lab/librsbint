module librsbint_adaptive
  use librsbint_kinds,           only: dp, i32, i64
  use librsbint_errors,          only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_labels,          only: CLASS_OK, BASIN_AMBIGUOUS
  use librsbint_cell,            only: octree_cell_t, CELL_STATE_EXTERIOR
  use librsbint_partition,       only: partition_t
  use librsbint_octree,          only: octree_t, octree_init_uniform, octree_classify_all, &
                                       octree_refine_mask
  use librsbint_field_api,       only: field_t
  use librsbint_cell_rules,      only: eval_cell_points_classified
  use librsbint_error_estimator, only: estimate_cell_error
  use librsbint_omp_utils,       only: compensated_sum_dp
  implicit none
  private

  type, public :: quadrature_t
    integer(i64) :: nq                    = 0_i64
    integer(i32) :: ncells                = 0_i32
    integer(i32) :: rule_order            = 4_i32
    integer(i32) :: max_level             = 0_i32
    integer(i64) :: source_partition_hash = 0_i64
    integer(i64) :: field_hash            = 0_i64
    real(dp)     :: root_min(3)           = 0.0_dp
    real(dp)     :: root_side             = 1.0_dp
    real(dp)     :: est_err_smooth        = 0.0_dp
    real(dp)     :: est_err_geometry      = 0.0_dp
    real(dp)     :: est_err_total         = 0.0_dp
    integer(i64) :: n_ambiguous_pts       = 0_i64
    real(dp)     :: target_atol           = 1.0e-5_dp

    ! Morton-sorted active leaves and contiguous point cloud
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

  ! Build an error-controlled adaptive quadrature point cloud on an octree over [bbox_min, bbox_max].
  ! Uses a global worst-error refinement priority strategy (separating geometric vs smooth error).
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
    integer(i32) :: n_mark, k_cap, n_pts_cell, n_to_split, istat
    integer(i64) :: pmax, nq_est, offset, n_amb
    real(dp), allocatable :: cell_int(:), cell_es(:), cell_eg(:), cell_etot(:)
    integer(i32), allocatable :: order_idx(:)
    logical, allocatable :: mask(:)
    type(error_t) :: local_err
    logical :: any_err, drop_ext

    tol_a = 1.0e-5_dp;    if (present(atol))       tol_a = atol
    tol_r = 1.0e-6_dp;    if (present(rtol))       tol_r = rtol
    lvl0  = 2_i32;        if (present(init_level)) lvl0  = init_level
    dmax  = 7_i32;        if (present(max_depth))  dmax  = max_depth
    pmax  = 500000_i64;   if (present(max_points)) pmax  = max_points
    rord  = 4_i32;        if (present(rule_order)) rord  = rule_order

    if (rord < 2_i32 .or. rord > 12_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "rule_order must be in [2, 12]")
      return
    end if
    ord_lo = max(2_i32, rord - 2_i32)
    ord_hi = rord
    if (ord_lo == ord_hi) ord_hi = rord + 2_i32

    call octree_init_uniform(bbox_min, bbox_max, lvl0, tree, err)
    if (.not. err%is_ok()) return

    if (present(nuc_coords)) then
      call octree_classify_all(tree, part, err, nuc_coords=nuc_coords, &
                               nuc_h_targets=nuc_h_targets)
    else
      call octree_classify_all(tree, part, err)
    end if
    if (.not. err%is_ok()) return

    ! Drop exterior cells only for non-exhaustive (bounded implicit) partitions
    drop_ext = (.not. part%exhaustive)
    max_iter = max(1_i32, 3_i32 * (dmax - lvl0 + 1_i32))

    tot_es  = 0.0_dp
    tot_eg  = 0.0_dp
    tot_err = 0.0_dp

    do iter = 1_i32, max_iter
      ! Count current active non-exterior points
      n_active = 0_i32
      do i = 1_i32, tree%ncells
        if (tree%cells(i)%state /= CELL_STATE_EXTERIOR) n_active = n_active + 1_i32
      end do
      nq_est = int(n_active, i64) * int(rord * rord * rord, i64)
      k_cap  = int(max(1_i64, (pmax - nq_est) / (7_i64 * int(rord * rord * rord, i64))), i32)

      ! Priority 0: resolve most under-resolved nuclear-cusp tier first (ratio = side / h_target)
      ! so heavy-atom 1s cores refine before light atoms and symmetry-equivalent tiers split together.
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
              if (ratio_i >= 0.75_dp * max_ratio .and. ratio_i > 1.0_dp) then
                mask(i) = .true.
                n_to_split = n_to_split + 1_i32
              end if
            end if
          end do
          ! Only split the full symmetry tier when it fits within k_cap and <= 40% of max_points
          if (n_to_split > 0_i32 .and. n_to_split <= k_cap .and. &
              nq_est + int(7_i64 * int(n_to_split, i64) * int(rord * rord * rord, i64), i64) <= &
              max(nq_est, int(0.40_dp * real(pmax, dp), i64) + int(n_active, i64) * int(rord * rord * rord, i64))) then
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
      cell_int  = 0.0_dp
      cell_es   = 0.0_dp
      cell_eg   = 0.0_dp
      cell_etot = 0.0_dp
      any_err   = .false.

      if (present(fld)) then
        !$omp parallel default(none) &
        !$omp shared(tree, part, fld, ord_lo, ord_hi, cell_int, cell_es, cell_eg, cell_etot, any_err) &
        !$omp private(i, local_err)
        call local_err%clear()
        !$omp do schedule(dynamic, 4)
        do i = 1_i32, tree%ncells
          call estimate_cell_error(tree%cells(i), part, ord_lo, ord_hi, &
                                   cell_int(i), cell_es(i), cell_eg(i), local_err, fld=fld)
          cell_etot(i) = cell_es(i) + cell_eg(i)
          tree%cells(i)%err_est = cell_etot(i)
          if (.not. local_err%is_ok()) then
            !$omp atomic write
            any_err = .true.
          end if
        end do
        !$omp end do
        !$omp end parallel
      else
        !$omp parallel default(none) &
        !$omp shared(tree, part, ord_lo, ord_hi, cell_int, cell_es, cell_eg, cell_etot, any_err) &
        !$omp private(i, local_err)
        call local_err%clear()
        !$omp do schedule(dynamic, 4)
        do i = 1_i32, tree%ncells
          call estimate_cell_error(tree%cells(i), part, ord_lo, ord_hi, &
                                   cell_int(i), cell_es(i), cell_eg(i), local_err)
          cell_etot(i) = cell_es(i) + cell_eg(i)
          tree%cells(i)%err_est = cell_etot(i)
          if (.not. local_err%is_ok()) then
            !$omp atomic write
            any_err = .true.
          end if
        end do
        !$omp end do
        !$omp end parallel
      end if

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

      ! Sort cells descending by cell_etot (global error priority queue)
      do i = 1_i32, tree%ncells
        order_idx(i) = i
      end do
      call sort_indices_desc(order_idx, cell_etot)

      ! Mark worst refinable cells accounting for the error excess, respecting max_points cap
      mask = .false.
      thresh = max(0.05_dp * cell_etot(order_idx(1)), budget / real(max(1_i32, n_active * 4_i32), dp))

      n_mark = 0_i32
      n_to_split = 0_i32
      do i = 1_i32, tree%ncells
        if (n_mark >= k_cap) exit
        if (cell_etot(order_idx(i)) < thresh .and. n_mark > 0_i32) exit
        if (tree%cells(order_idx(i))%state == CELL_STATE_EXTERIOR) cycle
        if (tree%cells(order_idx(i))%level >= dmax) cycle
        mask(order_idx(i)) = .true.
        n_mark = n_mark + 1_i32
        n_to_split = n_to_split + 1_i32
      end do

      if (n_to_split == 0_i32) then
        deallocate(cell_int, cell_es, cell_eg, cell_etot, order_idx, mask)
        exit
      end if

      if (present(nuc_coords)) then
        call octree_refine_mask(tree, mask, part, err, nuc_coords=nuc_coords, &
                                nuc_h_targets=nuc_h_targets, &
                                max_level_cap=dmax, drop_exterior=drop_ext)
      else
        call octree_refine_mask(tree, mask, part, err, max_level_cap=dmax, drop_exterior=drop_ext)
      end if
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
    !$omp private(i, offset, local_err) reduction(+:n_amb)
    call local_err%clear()
    !$omp do schedule(dynamic, 4)
    do i = 1_i32, quad%ncells
      offset = quad%cell_offsets(i)
      call eval_cell_points_classified( &
        quad%cells(i), part, rord, n_pts_cell, &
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

  subroutine sort_indices_desc(idx, vals)
    integer(i32), intent(inout) :: idx(:)
    real(dp),     intent(in)    :: vals(:)
    integer(i32) :: n, i, tmp

    n = size(idx, kind=i32)
    if (n <= 1_i32) return
    do i = n / 2_i32, 1_i32, -1_i32
      call sift_desc(idx, vals, i, n)
    end do
    do i = n, 2_i32, -1_i32
      tmp = idx(1); idx(1) = idx(i); idx(i) = tmp
      call sift_desc(idx, vals, 1_i32, i - 1_i32)
    end do
  end subroutine sort_indices_desc

  subroutine sift_desc(idx, vals, s, e)
    integer(i32), intent(inout) :: idx(:)
    real(dp),     intent(in)    :: vals(:)
    integer(i32), intent(in)    :: s, e
    integer(i32) :: root, child, sw, tmp

    root = s
    do while (2_i32 * root <= e)
      child = 2_i32 * root
      sw    = root
      ! Min-heap on vals so heapsort produces descending order
      if (vals(idx(sw)) > vals(idx(child))) sw = child
      if (child + 1_i32 <= e) then
        if (vals(idx(sw)) > vals(idx(child + 1_i32))) sw = child + 1_i32
      end if
      if (sw == root) exit
      tmp = idx(root); idx(root) = idx(sw); idx(sw) = tmp
      root = sw
    end do
  end subroutine sift_desc

end module librsbint_adaptive
