module librsbint_octree
  use librsbint_kinds,      only: dp, i32, i64
  use librsbint_constants,  only: DEFAULT_NUC_H_TARGET
  use librsbint_errors,     only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_labels,     only: CLASS_OK, CLASS_OUTSIDE, BASIN_NONE
  use librsbint_lattice,    only: lattice_tile_to_cart
  use librsbint_cell,       only: octree_cell_t, octree_lookup_t, cell_make, OCTREE_MAX_LEVEL, &
                                  CELL_STATE_BOUNDARY, CELL_STATE_AMBIGUOUS, CELL_STATE_EXTERIOR, &
                                  octree_lookup_build_from_cells
  use librsbint_partition,  only: partition_t, PART_KIND_IMPLICIT
  use librsbint_classifier, only: classify_points_batch
  use librsbint_boundary,   only: classify_octree_cell, finalize_cell_from_stencil, mark_cell_nuclei
  implicit none
  private

  type, public :: octree_t
    real(dp)     :: root_min(3) = 0.0_dp
    real(dp)     :: root_side   = 1.0_dp
    integer(i32) :: ncells      = 0_i32
    integer(i32) :: max_level   = 0_i32
    type(octree_cell_t), allocatable :: cells(:)
  end type octree_t

  public :: octree_init_uniform, octree_classify_all, octree_refine_mask
  public :: octree_refine_boundaries, octree_total_volume, octree_build_lookup

contains

  subroutine octree_build_lookup(tree, lut)
    type(octree_t),        intent(in)  :: tree
    type(octree_lookup_t), intent(out) :: lut
    call octree_lookup_build_from_cells(tree%root_min, tree%root_side, tree%ncells, tree%cells, lut)
  end subroutine octree_build_lookup

  ! Initialize a cubic octree uniformly at init_level (2^init_level cells per axis).
  ! When prune_outside=.true., drops empty level-init_level cubes completely outside [bbox_min, bbox_max]
  ! (saves memory/work on elongated molecules and orthorhombic cells while preserving exact Morton codes).
  subroutine octree_init_uniform(bbox_min, bbox_max, init_level, tree, err, &
                                 prune_outside, origin_at_bbox_min)
    real(dp),     intent(in)  :: bbox_min(3), bbox_max(3)
    integer(i32), intent(in)  :: init_level
    type(octree_t), intent(out) :: tree
    type(error_t),  intent(inout) :: err
    logical,      intent(in), optional :: prune_outside, origin_at_bbox_min

    real(dp) :: center(3), spans(3), side, h_init, cmin(3), cmax(3)
    integer(i32) :: naxis, ix, iy, iz, idx, istat
    logical :: do_prune, pin_origin

    if (init_level < 0_i32 .or. init_level > 6_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "init_level must be in [0, 6]")
      return
    end if
    spans = bbox_max - bbox_min
    if (any(spans <= 0.0_dp)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid bounding box with non-positive span")
      return
    end if

    do_prune   = .false.; if (present(prune_outside))      do_prune   = prune_outside
    pin_origin = .false.; if (present(origin_at_bbox_min)) pin_origin = origin_at_bbox_min

    side   = maxval(spans)
    center = 0.5_dp * (bbox_min + bbox_max)
    tree%root_side = side
    if (pin_origin) then
      tree%root_min = bbox_min
    else
      tree%root_min = center - 0.5_dp * side
    end if
    tree%max_level = init_level

    naxis  = ishft(1_i32, init_level)
    h_init = side / real(naxis, dp)

    idx = 0_i32
    do iz = 0_i32, naxis - 1_i32
      do iy = 0_i32, naxis - 1_i32
        do ix = 0_i32, naxis - 1_i32
          if (do_prune) then
            cmin = tree%root_min + [real(ix, dp), real(iy, dp), real(iz, dp)] * h_init
            cmax = cmin + h_init
            if (pin_origin) then
              if (any(cmax <= bbox_min + 1.0e-12_dp) .or. any(cmin >= bbox_max - 1.0e-12_dp)) cycle
            else
              if (any(cmax < bbox_min - 1.0e-12_dp) .or. any(cmin > bbox_max + 1.0e-12_dp)) cycle
            end if
          end if
          idx = idx + 1_i32
        end do
      end do
    end do

    tree%ncells = idx
    allocate(tree%cells(max(1_i32, tree%ncells)), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate initial octree cells")
      return
    end if

    idx = 0_i32
    do iz = 0_i32, naxis - 1_i32
      do iy = 0_i32, naxis - 1_i32
        do ix = 0_i32, naxis - 1_i32
          if (do_prune) then
            cmin = tree%root_min + [real(ix, dp), real(iy, dp), real(iz, dp)] * h_init
            cmax = cmin + h_init
            if (pin_origin) then
              if (any(cmax <= bbox_min + 1.0e-12_dp) .or. any(cmin >= bbox_max - 1.0e-12_dp)) cycle
            else
              if (any(cmax < bbox_min - 1.0e-12_dp) .or. any(cmin > bbox_max + 1.0e-12_dp)) cycle
            end if
          end if
          idx = idx + 1_i32
          tree%cells(idx) = cell_make(tree%root_min, tree%root_side, init_level, ix, iy, iz)
        end do
      end do
    end do

    call octree_sort_morton(tree)
    call err%clear()
  end subroutine octree_init_uniform

  pure integer(i64) function pack_vertex_key(gx, gy, gz) result(key)
    integer(i32), intent(in) :: gx, gy, gz
    ! Each axis has up to 2^(OCTREE_MAX_LEVEL+1) <= 2^21 fits comfortably in 21 bits
    key = int(gx, i64) + ishft(int(gy, i64), 21) + ishft(int(gz, i64), 42)
  end function pack_vertex_key

  pure subroutine sort_keys_idx(keys, perm, n)
    integer(i32), intent(in)    :: n
    integer(i64), intent(inout) :: keys(n)
    integer(i32), intent(inout) :: perm(n)
    integer(i32) :: i, tp
    integer(i64) :: tk
    if (n <= 1_i32) return
    do i = n / 2_i32, 1_i32, -1_i32
      call sift_kv(keys, perm, i, n)
    end do
    do i = n, 2_i32, -1_i32
      tk = keys(1); keys(1) = keys(i); keys(i) = tk
      tp = perm(1); perm(1) = perm(i); perm(i) = tp
      call sift_kv(keys, perm, 1_i32, i - 1_i32)
    end do
  end subroutine sort_keys_idx

  pure subroutine sift_kv(keys, perm, s, e)
    integer(i64), intent(inout) :: keys(:)
    integer(i32), intent(inout) :: perm(:)
    integer(i32), intent(in)    :: s, e
    integer(i32) :: root, child, sw, tp
    integer(i64) :: tk
    root = s
    do while (2_i32 * root <= e)
      child = 2_i32 * root
      sw = root
      if (keys(sw) < keys(child)) sw = child
      if (child + 1_i32 <= e) then
        if (keys(sw) < keys(child + 1_i32)) sw = child + 1_i32
      end if
      if (sw == root) exit
      tk = keys(root); keys(root) = keys(sw); keys(sw) = tk
      tp = perm(root); perm(root) = perm(sw); perm(sw) = tp
      root = sw
    end do
  end subroutine sift_kv

  ! Shared OpenMP classifier for either all cells (if indices absent) or a subset of indices.
  ! For gradient-flow / boolean partitions, deduplicates shared stencil vertices across all
  ! cells being classified (saving 3x-6x redundant RK45 traces) and uses optional interior LUT.
  subroutine classify_cells_parallel(cells, n_work, root_min, root_side, part, err, &
                                     indices, nuc_coords, nuc_h_targets, lut)
    type(octree_cell_t),   intent(inout) :: cells(:)
    integer(i32),          intent(in)    :: n_work
    real(dp),              intent(in)    :: root_min(3), root_side
    type(partition_t),     intent(in)    :: part
    type(error_t),         intent(inout) :: err
    integer(i32),          intent(in), optional :: indices(:)
    real(dp),              intent(in), optional :: nuc_coords(:,:)
    real(dp),              intent(in), optional :: nuc_h_targets(:)
    type(octree_lookup_t), intent(in), optional :: lut

    integer(i32) :: i, cid, n_nuc, max_lvl, ntot, pos, sh, gx, gy, gz, n_uniq, istat
    integer(i32) :: st_sts(27)
    integer(i64) :: st_bids(27)
    real(dp)     :: h_fine
    real(dp),     allocatable :: h_loc(:), uniq_pts(:,:), uniq_confs(:)
    integer(i64), allocatable :: keys(:), uniq_bids(:)
    integer(i32), allocatable :: perm(:), slot_to_uniq(:), uniq_sts(:)
    type(error_t) :: local_err
    logical :: any_err, has_nuc, has_idx

    any_err = .false.
    has_nuc = present(nuc_coords)
    has_idx = present(indices)
    call err%clear()
    if (n_work <= 0_i32) return

    if (has_nuc) then
      n_nuc = size(nuc_coords, 2, kind=i32)
      allocate(h_loc(max(1_i32, n_nuc)))
      h_loc = DEFAULT_NUC_H_TARGET
      if (present(nuc_h_targets)) then
        if (size(nuc_h_targets, kind=i32) >= n_nuc .and. n_nuc > 0_i32) then
          h_loc(1:n_nuc) = nuc_h_targets(1:n_nuc)
        end if
      end if
    else
      allocate(h_loc(1))
      h_loc = DEFAULT_NUC_H_TARGET
    end if

    ! Fast O(1) per-cell path for analytic implicit partitions (no stencil needed)
    if (part%kind == PART_KIND_IMPLICIT .or. n_work == 1_i32) then
      !$omp parallel default(none) &
      !$omp shared(cells, n_work, part, indices, nuc_coords, h_loc, has_nuc, has_idx, any_err, lut) &
      !$omp private(i, cid, local_err)
      call local_err%clear()
      !$omp do schedule(dynamic, 4)
      do i = 1_i32, n_work
        if (has_idx) then
          cid = indices(i)
        else
          cid = i
        end if
        if (has_nuc) then
          call classify_octree_cell(part, cells(cid), local_err, &
                                    nuc_coords=nuc_coords, nuc_h_targets=h_loc, lut=lut)
        else
          call classify_octree_cell(part, cells(cid), local_err, lut=lut)
        end if
        if (.not. local_err%is_ok()) then
          !$omp atomic write
          any_err = .true.
        end if
      end do
      !$omp end do
      !$omp end parallel

      deallocate(h_loc)
      if (any_err) call err%set(LIBRSBINT_ERR_INVALID_ARG, "Error while classifying octree cells")
      return
    end if

    ! Two-stage stencil vertex deduplication across all n_work cells on common half-cell lattice:
    !   Stage 1: deduplicate & classify ONLY the 9 corner+center vertices per cell. Any cell whose
    !            9 vertices already disagree is immediately BOUNDARY/AMBIGUOUS (skips 18 edge/face pts!).
    !   Stage 2: only candidate uniform cells evaluate their remaining 18 edge/face midpoints to
    !            certify CELL_STATE_INTERIOR / CELL_STATE_EXTERIOR.
    block
      integer(i32), parameter :: C9_OFF(3, 9) = reshape([ &
        0,0,0,  2,0,0,  0,2,0,  2,2,0,  0,0,2,  2,0,2,  0,2,2,  2,2,2,  1,1,1 ], [3, 9])
      integer(i32), parameter :: C9_ST_IDX(9) = [1, 3, 7, 9, 19, 21, 25, 27, 14]
      integer(i32), parameter :: E18_OFF(3, 18) = reshape([ &
        1,0,0,  0,1,0,  1,1,0,  2,1,0,  1,2,0, &
        0,0,1,  1,0,1,  2,0,1,  0,1,1,  2,1,1,  0,2,1,  1,2,1,  2,2,1, &
        1,0,2,  0,1,2,  1,1,2,  2,1,2,  1,2,2 ], [3, 18])
      integer(i32), parameter :: E18_ST_IDX(18) = [ &
        2, 4, 5, 6, 8,  10, 11, 12, 13, 15, 16, 17, 18,  20, 22, 23, 24, 26 ]

      integer(i32) :: k9, n_cand, icand, st_s
      integer(i64) :: b_first, b_cur
      integer(i32), allocatable :: work_cids(:), cand_list(:), c9_sts(:,:)
      integer(i64), allocatable :: c9_bids(:,:)
      logical :: mixed_9, amb_9, any_ok_9, any_out_9

      allocate(work_cids(n_work), stat=istat)
      if (istat /= 0) then
        deallocate(h_loc)
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate work_cids")
        return
      end if
      if (has_idx) then
        work_cids(1:n_work) = indices(1:n_work)
      else
        do i = 1_i32, n_work
          work_cids(i) = i
        end do
      end if

      max_lvl = 0_i32
      do i = 1_i32, n_work
        cid = work_cids(i)
        if (cells(cid)%level > max_lvl) max_lvl = cells(cid)%level
        if (has_nuc) then
          call mark_cell_nuclei(cells(cid), nuc_coords=nuc_coords, nuc_h_targets=h_loc)
        else
          call mark_cell_nuclei(cells(cid))
        end if
      end do
      h_fine = root_side / real(ishft(1_i64, max_lvl + 1_i32), dp)

      ! Stage 1: 9 corner + center points per cell
      ntot = 9_i32 * n_work
      allocate(keys(ntot), perm(ntot), slot_to_uniq(ntot), &
               c9_bids(9, n_work), c9_sts(9, n_work), cand_list(n_work), stat=istat)
      if (istat /= 0) then
        deallocate(h_loc, work_cids)
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate stage-1 stencil deduplication arrays")
        return
      end if

      pos = 0_i32
      do i = 1_i32, n_work
        cid = work_cids(i)
        sh  = max_lvl - cells(cid)%level
        do k9 = 1_i32, 9_i32
          gx = ishft(2_i32 * cells(cid)%ix + C9_OFF(1, k9), sh)
          gy = ishft(2_i32 * cells(cid)%iy + C9_OFF(2, k9), sh)
          gz = ishft(2_i32 * cells(cid)%iz + C9_OFF(3, k9), sh)
          pos = pos + 1_i32
          keys(pos) = pack_vertex_key(gx, gy, gz)
          perm(pos) = pos
        end do
      end do

      call sort_keys_idx(keys, perm, ntot)
      n_uniq = 0_i32
      do i = 1_i32, ntot
        if (i == 1_i32) then
          n_uniq = 1_i32
        else if (keys(i) /= keys(i - 1_i32)) then
          n_uniq = n_uniq + 1_i32
        end if
        slot_to_uniq(perm(i)) = n_uniq
      end do

      allocate(uniq_pts(3, n_uniq), uniq_bids(n_uniq), uniq_confs(n_uniq), uniq_sts(n_uniq), stat=istat)
      if (istat /= 0) then
        deallocate(h_loc, work_cids, keys, perm, slot_to_uniq, c9_bids, c9_sts, cand_list)
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate stage-1 unique stencil buffers")
        return
      end if

      n_uniq = 0_i32
      do i = 1_i32, ntot
        if (i == 1_i32 .or. keys(i) /= keys(max(1_i32, i - 1_i32))) then
          n_uniq = n_uniq + 1_i32
          gx = int(iand(keys(i), int(z'1FFFFF', i64)), i32)
          gy = int(iand(ishft(keys(i), -21), int(z'1FFFFF', i64)), i32)
          gz = int(iand(ishft(keys(i), -42), int(z'1FFFFF', i64)), i32)
          uniq_pts(1, n_uniq) = root_min(1) + real(gx, dp) * h_fine
          uniq_pts(2, n_uniq) = root_min(2) + real(gy, dp) * h_fine
          uniq_pts(3, n_uniq) = root_min(3) + real(gz, dp) * h_fine
          if (part%lattice%is_periodic) then
            uniq_pts(:, n_uniq) = lattice_tile_to_cart(part%lattice, uniq_pts(:, n_uniq))
          end if
        end if
      end do

      call classify_points_batch(part, uniq_pts, uniq_bids, uniq_confs, uniq_sts, err, lut=lut)
      if (.not. err%is_ok()) then
        deallocate(h_loc, work_cids, keys, perm, slot_to_uniq, c9_bids, c9_sts, cand_list, &
                   uniq_pts, uniq_bids, uniq_confs, uniq_sts)
        return
      end if

      n_cand = 0_i32
      do i = 1_i32, n_work
        cid = work_cids(i)
        pos = 9_i32 * (i - 1_i32)
        b_first   = -99_i64
        mixed_9   = .false.
        amb_9     = .false.
        any_ok_9  = .false.
        any_out_9 = .false.
        do k9 = 1_i32, 9_i32
          b_cur = uniq_bids(slot_to_uniq(pos + k9))
          st_s  = uniq_sts(slot_to_uniq(pos + k9))
          c9_bids(k9, i) = b_cur
          c9_sts(k9, i)  = st_s
          if (st_s == CLASS_OK .and. b_cur > 0_i64) then
            any_ok_9 = .true.
            if (b_first == -99_i64) then
              b_first = b_cur
            else if (b_cur /= b_first) then
              mixed_9 = .true.
            end if
          else if (st_s == CLASS_OUTSIDE) then
            any_out_9 = .true.
          else
            amb_9 = .true.
          end if
        end do

        if (amb_9) then
          cells(cid)%state    = CELL_STATE_AMBIGUOUS
          cells(cid)%basin_id = BASIN_NONE
        else if (mixed_9 .or. (any_ok_9 .and. any_out_9)) then
          cells(cid)%state    = CELL_STATE_BOUNDARY
          cells(cid)%basin_id = BASIN_NONE
        else
          n_cand = n_cand + 1_i32
          cand_list(n_cand) = i
        end if
      end do
      deallocate(keys, perm, slot_to_uniq, uniq_pts, uniq_bids, uniq_confs, uniq_sts)

      ! Stage 2: only candidate uniform cells evaluate their 18 edge/face midpoints
      if (n_cand > 0_i32) then
        ntot = 18_i32 * n_cand
        allocate(keys(ntot), perm(ntot), slot_to_uniq(ntot), stat=istat)
        if (istat /= 0) then
          deallocate(h_loc, work_cids, c9_bids, c9_sts, cand_list)
          call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate stage-2 stencil arrays")
          return
        end if

        pos = 0_i32
        do icand = 1_i32, n_cand
          i   = cand_list(icand)
          cid = work_cids(i)
          sh  = max_lvl - cells(cid)%level
          do k9 = 1_i32, 18_i32
            gx = ishft(2_i32 * cells(cid)%ix + E18_OFF(1, k9), sh)
            gy = ishft(2_i32 * cells(cid)%iy + E18_OFF(2, k9), sh)
            gz = ishft(2_i32 * cells(cid)%iz + E18_OFF(3, k9), sh)
            pos = pos + 1_i32
            keys(pos) = pack_vertex_key(gx, gy, gz)
            perm(pos) = pos
          end do
        end do

        call sort_keys_idx(keys, perm, ntot)
        n_uniq = 0_i32
        do i = 1_i32, ntot
          if (i == 1_i32) then
            n_uniq = 1_i32
          else if (keys(i) /= keys(i - 1_i32)) then
            n_uniq = n_uniq + 1_i32
          end if
          slot_to_uniq(perm(i)) = n_uniq
        end do

        allocate(uniq_pts(3, n_uniq), uniq_bids(n_uniq), uniq_confs(n_uniq), uniq_sts(n_uniq), stat=istat)
        if (istat /= 0) then
          deallocate(h_loc, work_cids, c9_bids, c9_sts, cand_list, keys, perm, slot_to_uniq)
          call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate stage-2 unique stencil buffers")
          return
        end if

        n_uniq = 0_i32
        do i = 1_i32, ntot
          if (i == 1_i32 .or. keys(i) /= keys(max(1_i32, i - 1_i32))) then
            n_uniq = n_uniq + 1_i32
            gx = int(iand(keys(i), int(z'1FFFFF', i64)), i32)
            gy = int(iand(ishft(keys(i), -21), int(z'1FFFFF', i64)), i32)
            gz = int(iand(ishft(keys(i), -42), int(z'1FFFFF', i64)), i32)
            uniq_pts(1, n_uniq) = root_min(1) + real(gx, dp) * h_fine
            uniq_pts(2, n_uniq) = root_min(2) + real(gy, dp) * h_fine
            uniq_pts(3, n_uniq) = root_min(3) + real(gz, dp) * h_fine
            if (part%lattice%is_periodic) then
              uniq_pts(:, n_uniq) = lattice_tile_to_cart(part%lattice, uniq_pts(:, n_uniq))
            end if
          end if
        end do

        call classify_points_batch(part, uniq_pts, uniq_bids, uniq_confs, uniq_sts, err, lut=lut)
        if (.not. err%is_ok()) then
          deallocate(h_loc, work_cids, c9_bids, c9_sts, cand_list, keys, perm, slot_to_uniq, &
                     uniq_pts, uniq_bids, uniq_confs, uniq_sts)
          return
        end if

        do icand = 1_i32, n_cand
          i   = cand_list(icand)
          cid = work_cids(i)
          do k9 = 1_i32, 9_i32
            st_bids(C9_ST_IDX(k9)) = c9_bids(k9, i)
            st_sts(C9_ST_IDX(k9))  = c9_sts(k9, i)
          end do
          pos = 18_i32 * (icand - 1_i32)
          do k9 = 1_i32, 18_i32
            st_bids(E18_ST_IDX(k9)) = uniq_bids(slot_to_uniq(pos + k9))
            st_sts(E18_ST_IDX(k9))  = uniq_sts(slot_to_uniq(pos + k9))
          end do
          call finalize_cell_from_stencil(part, cells(cid), st_bids, st_sts)
        end do

        deallocate(keys, perm, slot_to_uniq, uniq_pts, uniq_bids, uniq_confs, uniq_sts)
      end if

      deallocate(h_loc, work_cids, c9_bids, c9_sts, cand_list)
    end block
    call err%clear()
  end subroutine classify_cells_parallel

  subroutine octree_classify_all(tree, part, err, nuc_coords, nuc_h_targets)
    type(octree_t),    intent(inout) :: tree
    type(partition_t), intent(in)    :: part
    type(error_t),     intent(inout) :: err
    real(dp),          intent(in), optional :: nuc_coords(:,:)
    real(dp),          intent(in), optional :: nuc_h_targets(:)

    if (present(nuc_coords) .and. present(nuc_h_targets)) then
      call classify_cells_parallel(tree%cells, tree%ncells, tree%root_min, tree%root_side, &
                                   part, err, nuc_coords=nuc_coords, nuc_h_targets=nuc_h_targets)
    else if (present(nuc_coords)) then
      call classify_cells_parallel(tree%cells, tree%ncells, tree%root_min, tree%root_side, &
                                   part, err, nuc_coords=nuc_coords)
    else
      call classify_cells_parallel(tree%cells, tree%ncells, tree%root_min, tree%root_side, &
                                   part, err)
    end if
  end subroutine octree_classify_all

  ! Split every leaf with mask(i) == .true. into 8 child cubes in strict Morton order
  subroutine octree_refine_mask(tree, mask, part, err, nuc_coords, nuc_h_targets, &
                                max_level_cap, drop_exterior)
    type(octree_t),    intent(inout) :: tree
    logical,           intent(in)    :: mask(:)
    type(partition_t), intent(in)    :: part
    type(error_t),     intent(inout) :: err
    real(dp),          intent(in), optional :: nuc_coords(:,:)
    real(dp),          intent(in), optional :: nuc_h_targets(:)
    integer(i32),      intent(in), optional :: max_level_cap
    logical,           intent(in), optional :: drop_exterior

    integer(i32) :: cap, i, n_keep, n_split, new_n, pos, ox, oy, oz, clvl, istat, cstart
    logical :: do_drop
    type(octree_cell_t), allocatable :: next_cells(:)
    integer(i32), allocatable :: new_indices(:)
    type(octree_lookup_t) :: parent_lut

    cap = OCTREE_MAX_LEVEL
    if (present(max_level_cap)) cap = min(cap, max_level_cap)
    do_drop = .false.
    if (present(drop_exterior)) do_drop = drop_exterior

    n_keep  = 0_i32
    n_split = 0_i32
    do i = 1_i32, tree%ncells
      if (do_drop .and. tree%cells(i)%state == CELL_STATE_EXTERIOR) cycle
      if (mask(i) .and. tree%cells(i)%level < cap) then
        n_split = n_split + 1_i32
      else
        n_keep = n_keep + 1_i32
      end if
    end do

    if (n_split == 0_i32 .and. .not. do_drop) then
      call err%clear(); return
    end if

    ! Snapshot current tree certified INTERIOR cells for O(log N) flow short-circuiting
    call octree_build_lookup(tree, parent_lut)

    new_n = n_keep + 8_i32 * n_split
    allocate(next_cells(new_n), new_indices(max(1_i32, 8_i32 * n_split)), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate refined octree cells")
      return
    end if

    pos    = 0_i32
    cstart = 0_i32
    do i = 1_i32, tree%ncells
      if (do_drop .and. tree%cells(i)%state == CELL_STATE_EXTERIOR) cycle
      if (mask(i) .and. tree%cells(i)%level < cap) then
        clvl = tree%cells(i)%level + 1_i32
        if (clvl > tree%max_level) tree%max_level = clvl
        ! Child emission order (oz, oy, ox) strictly preserves parent Morton Z-order
        do oz = 0_i32, 1_i32
          do oy = 0_i32, 1_i32
            do ox = 0_i32, 1_i32
              pos    = pos + 1_i32
              cstart = cstart + 1_i32
              next_cells(pos) = cell_make(tree%root_min, tree%root_side, clvl, &
                                          2_i32 * tree%cells(i)%ix + ox, &
                                          2_i32 * tree%cells(i)%iy + oy, &
                                          2_i32 * tree%cells(i)%iz + oz)
              new_indices(cstart) = pos
            end do
          end do
        end do
      else
        pos = pos + 1_i32
        next_cells(pos) = tree%cells(i)
      end if
    end do

    if (present(nuc_coords) .and. present(nuc_h_targets)) then
      call classify_cells_parallel(next_cells, cstart, tree%root_min, tree%root_side, part, err, &
                                   indices=new_indices, nuc_coords=nuc_coords, &
                                   nuc_h_targets=nuc_h_targets, lut=parent_lut)
    else if (present(nuc_coords)) then
      call classify_cells_parallel(next_cells, cstart, tree%root_min, tree%root_side, part, err, &
                                   indices=new_indices, nuc_coords=nuc_coords, lut=parent_lut)
    else
      call classify_cells_parallel(next_cells, cstart, tree%root_min, tree%root_side, part, err, &
                                   indices=new_indices, lut=parent_lut)
    end if
    deallocate(new_indices)
    if (.not. err%is_ok()) then
      deallocate(next_cells)
      return
    end if

    call move_alloc(next_cells, tree%cells)
    tree%ncells = new_n
    call err%clear()
  end subroutine octree_refine_mask

  subroutine octree_refine_boundaries(tree, part, n_passes, max_level_cap, err, nuc_coords)
    type(octree_t),    intent(inout) :: tree
    type(partition_t), intent(in)    :: part
    integer(i32),      intent(in)    :: n_passes, max_level_cap
    type(error_t),     intent(inout) :: err
    real(dp),          intent(in), optional :: nuc_coords(:,:)

    integer(i32) :: p, i
    logical, allocatable :: mask(:)

    do p = 1_i32, n_passes
      allocate(mask(tree%ncells))
      do i = 1_i32, tree%ncells
        mask(i) = (tree%cells(i)%state == CELL_STATE_BOUNDARY .or. &
                   tree%cells(i)%state == CELL_STATE_AMBIGUOUS)
      end do
      if (.not. any(mask)) then
        deallocate(mask)
        exit
      end if
      call octree_refine_mask(tree, mask, part, err, nuc_coords=nuc_coords, &
                              max_level_cap=max_level_cap)
      deallocate(mask)
      if (.not. err%is_ok()) return
    end do
    call err%clear()
  end subroutine octree_refine_boundaries

  subroutine octree_sort_morton(tree)
    type(octree_t), intent(inout) :: tree
    integer(i32) :: n, i
    type(octree_cell_t) :: tmp

    n = tree%ncells
    if (n <= 1_i32) return
    do i = n / 2_i32, 1_i32, -1_i32
      call sift_down(tree%cells, i, n)
    end do
    do i = n, 2_i32, -1_i32
      tmp = tree%cells(1); tree%cells(1) = tree%cells(i); tree%cells(i) = tmp
      call sift_down(tree%cells, 1_i32, i - 1_i32)
    end do
  end subroutine octree_sort_morton

  pure logical function cell_less(a, b)
    type(octree_cell_t), intent(in) :: a, b
    if (a%morton_id /= b%morton_id) then
      cell_less = (a%morton_id < b%morton_id)
    else
      cell_less = (a%level < b%level)
    end if
  end function cell_less

  pure subroutine sift_down(arr, start_i, end_i)
    type(octree_cell_t), intent(inout) :: arr(:)
    integer(i32), intent(in) :: start_i, end_i
    integer(i32) :: root, child, swap_i
    type(octree_cell_t) :: tmp

    root = start_i
    do while (2_i32 * root <= end_i)
      child  = 2_i32 * root
      swap_i = root
      if (cell_less(arr(swap_i), arr(child))) swap_i = child
      if (child + 1_i32 <= end_i) then
        if (cell_less(arr(swap_i), arr(child + 1_i32))) swap_i = child + 1_i32
      end if
      if (swap_i == root) exit
      tmp = arr(root); arr(root) = arr(swap_i); arr(swap_i) = tmp
      root = swap_i
    end do
  end subroutine sift_down

  pure real(dp) function octree_total_volume(tree) result(vol)
    type(octree_t), intent(in) :: tree
    integer(i32) :: i
    vol = 0.0_dp
    do i = 1_i32, tree%ncells
      vol = vol + tree%cells(i)%volume
    end do
  end function octree_total_volume

end module librsbint_octree
