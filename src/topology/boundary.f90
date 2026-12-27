module librsbint_boundary
  use librsbint_kinds,      only: dp, i32, i64
  use librsbint_constants,  only: DEFAULT_NUC_H_TARGET
  use librsbint_errors,     only: error_t
  use librsbint_labels,     only: CLASS_OK, CLASS_OUTSIDE, BASIN_NONE, BASIN_OUTSIDE
  use librsbint_cell,       only: octree_cell_t, octree_lookup_t, cell_center, CELL_STATE_INTERIOR, &
                                  CELL_STATE_EXTERIOR, CELL_STATE_BOUNDARY, CELL_STATE_AMBIGUOUS
  use librsbint_partition,  only: partition_t, PART_KIND_IMPLICIT, implicit_signed_distance
  use librsbint_classifier, only: classify_points_cell_batch
  implicit none
  private

  public :: classify_octree_cell, finalize_cell_from_stencil, mark_cell_nuclei

contains

  pure subroutine mark_cell_nuclei(cell, nuc_coords, nuc_h_targets)
    type(octree_cell_t), intent(inout) :: cell
    real(dp),            intent(in), optional :: nuc_coords(:,:)
    real(dp),            intent(in), optional :: nuc_h_targets(:)
    integer(i32) :: k
    real(dp) :: hk, halo

    cell%has_nucleus  = .false.
    cell%nuc_h_target = 0.0_dp
    if (.not. present(nuc_coords)) return
    do k = 1_i32, size(nuc_coords, 2, kind=i32)
      hk = DEFAULT_NUC_H_TARGET
      if (present(nuc_h_targets)) then
        if (k <= size(nuc_h_targets, kind=i32)) hk = nuc_h_targets(k)
      end if
      halo = max(1.0e-12_dp, min(0.15_dp * cell%side, 0.75_dp * hk))
      if (all(nuc_coords(:, k) >= cell%xmin - halo) .and. &
          all(nuc_coords(:, k) <= cell%xmax + halo)) then
        if (.not. cell%has_nucleus) then
          cell%has_nucleus  = .true.
          cell%nuc_h_target = hk
        else
          cell%nuc_h_target = min(cell%nuc_h_target, hk)
        end if
      end if
    end do
  end subroutine mark_cell_nuclei

  ! Derive cell state & basin_id from pre-classified 27-point stencil results (with attractor safeguards).
  pure subroutine finalize_cell_from_stencil(part, cell, st_bids, st_sts)
    type(partition_t),   intent(in)    :: part
    type(octree_cell_t), intent(inout) :: cell
    integer(i64),        intent(in)    :: st_bids(27)
    integer(i32),        intent(in)    :: st_sts(27)

    integer(i32) :: idx, k, n_ok, n_out, n_amb, n_attr_in
    integer(i64) :: first_bid
    logical :: mixed_basins, attr_inside

    n_ok = 0_i32; n_out = 0_i32; n_amb = 0_i32
    first_bid    = BASIN_NONE
    mixed_basins = .false.
    do idx = 1_i32, 27_i32
      if (st_sts(idx) == CLASS_OK .and. st_bids(idx) > 0_i64) then
        n_ok = n_ok + 1_i32
        if (first_bid == BASIN_NONE) then
          first_bid = st_bids(idx)
        else if (st_bids(idx) /= first_bid) then
          mixed_basins = .true.
        end if
      else if (st_sts(idx) == CLASS_OUTSIDE) then
        n_out = n_out + 1_i32
      else
        n_amb = n_amb + 1_i32
      end if
    end do

    n_attr_in   = 0_i32
    attr_inside = .false.
    if (part%nbasins > 0_i32 .and. allocated(part%basins)) then
      do k = 1_i32, part%nbasins
        if (all(part%basins(k)%attractor_pos >= cell%xmin - 0.1_dp * cell%side) .and. &
            all(part%basins(k)%attractor_pos <= cell%xmax + 0.1_dp * cell%side)) then
          n_attr_in = n_attr_in + 1_i32
          if (first_bid > 0_i64 .and. part%basins(k)%id /= first_bid) attr_inside = .true.
        end if
      end do
    end if

    if (n_amb > 0_i32) then
      cell%state    = CELL_STATE_AMBIGUOUS
      cell%basin_id = BASIN_NONE
    else if (mixed_basins .or. (n_ok > 0_i32 .and. n_out > 0_i32) .or. &
             attr_inside .or. n_attr_in > 1_i32 .or. (n_attr_in > 0_i32 .and. n_out > 0_i32)) then
      cell%state    = CELL_STATE_BOUNDARY
      cell%basin_id = BASIN_NONE
    else if (n_ok == 27_i32) then
      cell%state    = CELL_STATE_INTERIOR
      cell%basin_id = first_bid
    else
      cell%state    = CELL_STATE_EXTERIOR
      cell%basin_id = BASIN_OUTSIDE
    end if
  end subroutine finalize_cell_from_stencil

  ! Classify an octree cube cell using:
  !   1. Exact 1-Lipschitz signed-distance certification for analytic implicit domains
  !   2. 27-point stencil (8 corners + 1 center + 6 face centers + 12 edge midpoints)
  subroutine classify_octree_cell(part, cell, err, nuc_coords, nuc_h_targets, lut)
    type(partition_t),     intent(in)    :: part
    type(octree_cell_t),   intent(inout) :: cell
    type(error_t),         intent(inout) :: err
    real(dp),              intent(in), optional :: nuc_coords(:,:)
    real(dp),              intent(in), optional :: nuc_h_targets(:)
    type(octree_lookup_t), intent(in), optional :: lut

    real(dp) :: ctr(3), half_diag, sdf_c
    real(dp) :: st_pts(3, 27), st_confs(27)
    integer(i32) :: ix, iy, iz, idx, st_sts(27)
    integer(i64) :: st_bids(27)

    ctr = cell_center(cell)
    half_diag = 0.5_dp * sqrt(3.0_dp) * cell%side

    if (present(nuc_coords) .and. present(nuc_h_targets)) then
      call mark_cell_nuclei(cell, nuc_coords=nuc_coords, nuc_h_targets=nuc_h_targets)
    else if (present(nuc_coords)) then
      call mark_cell_nuclei(cell, nuc_coords=nuc_coords)
    else
      cell%has_nucleus  = .false.
      cell%nuc_h_target = 0.0_dp
    end if

    ! 1. Exact 1-Lipschitz certification for all valid analytic implicit domains
    if (part%kind == PART_KIND_IMPLICIT) then
      sdf_c = implicit_signed_distance(part, ctr)
      if (sdf_c < -half_diag - 1.0e-14_dp) then
        cell%state    = CELL_STATE_INTERIOR
        cell%basin_id = part%implicit_basin_id
      else if (sdf_c > half_diag + 1.0e-14_dp) then
        cell%state    = CELL_STATE_EXTERIOR
        cell%basin_id = BASIN_OUTSIDE
      else
        cell%state    = CELL_STATE_BOUNDARY
        cell%basin_id = BASIN_NONE
      end if
      call err%clear(); return
    end if

    ! 2. 27-point stencil classification (batched vectorized RK45 with optional interior short-circuit)
    idx = 0_i32
    do iz = 0_i32, 2_i32
      do iy = 0_i32, 2_i32
        do ix = 0_i32, 2_i32
          idx = idx + 1_i32
          st_pts(1, idx) = cell%xmin(1) + 0.5_dp * real(ix, dp) * cell%side
          st_pts(2, idx) = cell%xmin(2) + 0.5_dp * real(iy, dp) * cell%side
          st_pts(3, idx) = cell%xmin(3) + 0.5_dp * real(iz, dp) * cell%side
        end do
      end do
    end do

    if (present(lut)) then
      call classify_points_cell_batch(part, st_pts, st_bids, st_confs, st_sts, err, lut=lut)
    else
      call classify_points_cell_batch(part, st_pts, st_bids, st_confs, st_sts, err)
    end if
    if (.not. err%is_ok()) return

    call finalize_cell_from_stencil(part, cell, st_bids, st_sts)
    call err%clear()
  end subroutine classify_octree_cell

end module librsbint_boundary
