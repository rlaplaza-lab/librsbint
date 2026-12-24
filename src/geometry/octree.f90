module librsbint_octree
  use librsbint_kinds,    only: dp, i32, i64
  use librsbint_errors,   only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_cell,     only: octree_cell_t, cell_make, OCTREE_MAX_LEVEL, &
                                CELL_STATE_BOUNDARY, CELL_STATE_AMBIGUOUS, CELL_STATE_EXTERIOR
  use librsbint_partition,only: partition_t
  use librsbint_boundary, only: classify_octree_cell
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
  public :: octree_refine_boundaries, octree_sort_morton, octree_total_volume

contains

  ! Initialize a cubic octree uniformly at init_level (2^init_level cells per axis)
  subroutine octree_init_uniform(bbox_min, bbox_max, init_level, tree, err)
    real(dp),     intent(in)  :: bbox_min(3), bbox_max(3)
    integer(i32), intent(in)  :: init_level
    type(octree_t), intent(out) :: tree
    type(error_t),  intent(inout) :: err

    real(dp) :: center(3), spans(3), side
    integer(i32) :: naxis, ix, iy, iz, idx, istat

    if (init_level < 0_i32 .or. init_level > 6_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "init_level must be in [0, 6]")
      return
    end if
    spans = bbox_max - bbox_min
    if (any(spans <= 0.0_dp)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid bounding box with non-positive span")
      return
    end if

    ! Cubic root domain enclosing [bbox_min, bbox_max] so every octree leaf is an exact cube
    side   = maxval(spans)
    center = 0.5_dp * (bbox_min + bbox_max)
    tree%root_side = side
    tree%root_min  = center - 0.5_dp * side
    tree%max_level = init_level

    naxis = ishft(1_i32, init_level)
    tree%ncells = naxis * naxis * naxis
    allocate(tree%cells(tree%ncells), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate initial octree cells")
      return
    end if

    idx = 0_i32
    do iz = 0_i32, naxis - 1_i32
      do iy = 0_i32, naxis - 1_i32
        do ix = 0_i32, naxis - 1_i32
          idx = idx + 1_i32
          tree%cells(idx) = cell_make(tree%root_min, tree%root_side, init_level, ix, iy, iz)
        end do
      end do
    end do

    call octree_sort_morton(tree)
    call err%clear()
  end subroutine octree_init_uniform

  subroutine octree_classify_all(tree, part, err, nuc_coords, nuc_h_targets)
    type(octree_t),    intent(inout) :: tree
    type(partition_t), intent(in)    :: part
    type(error_t),     intent(inout) :: err
    real(dp),          intent(in), optional :: nuc_coords(:,:)
    real(dp),          intent(in), optional :: nuc_h_targets(:)
    integer(i32) :: i, n_nuc
    real(dp), allocatable :: h_loc(:)
    type(error_t) :: local_err
    logical :: any_err

    any_err = .false.
    call err%clear()

    if (present(nuc_coords)) then
      n_nuc = size(nuc_coords, 2, kind=i32)
      allocate(h_loc(max(1_i32, n_nuc)))
      h_loc = 0.35_dp
      if (present(nuc_h_targets)) then
        if (size(nuc_h_targets, kind=i32) >= n_nuc .and. n_nuc > 0_i32) then
          h_loc(1:n_nuc) = nuc_h_targets(1:n_nuc)
        end if
      end if
      !$omp parallel default(none) shared(tree, part, nuc_coords, h_loc, any_err) private(i, local_err)
      call local_err%clear()
      !$omp do schedule(dynamic, 4)
      do i = 1_i32, tree%ncells
        call classify_octree_cell(part, tree%cells(i), local_err, &
                                  nuc_coords=nuc_coords, nuc_h_targets=h_loc)
        if (.not. local_err%is_ok()) then
          !$omp atomic write
          any_err = .true.
        end if
      end do
      !$omp end do
      !$omp end parallel
      deallocate(h_loc)
    else
      !$omp parallel default(none) shared(tree, part, any_err) private(i, local_err)
      call local_err%clear()
      !$omp do schedule(dynamic, 4)
      do i = 1_i32, tree%ncells
        call classify_octree_cell(part, tree%cells(i), local_err)
        if (.not. local_err%is_ok()) then
          !$omp atomic write
          any_err = .true.
        end if
      end do
      !$omp end do
      !$omp end parallel
    end if

    if (any_err) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Error while classifying octree cells")
    end if
  end subroutine octree_classify_all

  ! Split every leaf with mask(i) == .true. into 8 child cubes and re-sort by Morton code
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

    integer(i32) :: cap, i, n_keep, n_split, new_n, pos, ox, oy, oz, clvl, istat, cstart, n_nuc
    logical :: do_drop, any_err
    type(octree_cell_t), allocatable :: next_cells(:)
    integer(i32), allocatable :: new_indices(:)
    real(dp), allocatable :: h_loc(:)
    type(error_t) :: local_err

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

    new_n = n_keep + 8_i32 * n_split
    allocate(next_cells(new_n), new_indices(8_i32 * n_split), stat=istat)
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
        do oz = 0_i32, 1_i32
          do oy = 0_i32, 1_i32
            do ox = 0_i32, 1_i32
              pos = pos + 1_i32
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

    ! Classify newly created child cells in parallel
    any_err = .false.
    if (present(nuc_coords)) then
      n_nuc = size(nuc_coords, 2, kind=i32)
      allocate(h_loc(max(1_i32, n_nuc)))
      h_loc = 0.35_dp
      if (present(nuc_h_targets)) then
        if (size(nuc_h_targets, kind=i32) >= n_nuc .and. n_nuc > 0_i32) then
          h_loc(1:n_nuc) = nuc_h_targets(1:n_nuc)
        end if
      end if
      !$omp parallel default(none) &
      !$omp shared(next_cells, new_indices, cstart, part, nuc_coords, h_loc, any_err) &
      !$omp private(i, local_err)
      call local_err%clear()
      !$omp do schedule(dynamic, 4)
      do i = 1_i32, cstart
        call classify_octree_cell(part, next_cells(new_indices(i)), local_err, &
                                  nuc_coords=nuc_coords, nuc_h_targets=h_loc)
        if (.not. local_err%is_ok()) then
          !$omp atomic write
          any_err = .true.
        end if
      end do
      !$omp end do
      !$omp end parallel
      deallocate(h_loc)
    else
      !$omp parallel default(none) shared(next_cells, new_indices, cstart, part, any_err) &
      !$omp private(i, local_err)
      call local_err%clear()
      !$omp do schedule(dynamic, 4)
      do i = 1_i32, cstart
        call classify_octree_cell(part, next_cells(new_indices(i)), local_err)
        if (.not. local_err%is_ok()) then
          !$omp atomic write
          any_err = .true.
        end if
      end do
      !$omp end do
      !$omp end parallel
    end if

    deallocate(new_indices)
    if (any_err) then
      deallocate(next_cells)
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Error while classifying refined octree children")
      return
    end if

    call move_alloc(next_cells, tree%cells)
    tree%ncells = new_n
    call octree_sort_morton(tree)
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
      if (present(nuc_coords)) then
        call octree_refine_mask(tree, mask, part, err, nuc_coords=nuc_coords, max_level_cap=max_level_cap)
      else
        call octree_refine_mask(tree, mask, part, err, max_level_cap=max_level_cap)
      end if
      deallocate(mask)
      if (.not. err%is_ok()) return
    end do
    call err%clear()
  end subroutine octree_refine_boundaries

  ! Deterministic in-place heapsort by (morton_id, level) - O(N log N) worst-case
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
      tmp = tree%cells(1)
      tree%cells(1) = tree%cells(i)
      tree%cells(i) = tmp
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
      tmp = arr(root)
      arr(root) = arr(swap_i)
      arr(swap_i) = tmp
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
