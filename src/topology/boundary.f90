module librsbint_boundary
  use librsbint_kinds,      only: dp, i32, i64
  use librsbint_errors,     only: error_t
  use librsbint_labels,     only: CLASS_OK, CLASS_OUTSIDE, CLASS_AMBIGUOUS, BASIN_NONE, BASIN_OUTSIDE
  use librsbint_cell,       only: octree_cell_t, cell_center, CELL_STATE_INTERIOR, &
                                  CELL_STATE_EXTERIOR, CELL_STATE_BOUNDARY, CELL_STATE_AMBIGUOUS
  use librsbint_partition,  only: partition_t, PART_KIND_IMPLICIT, implicit_signed_distance, &
                                  implicit_is_lipschitz_unit
  use librsbint_classifier, only: classify_point
  implicit none
  private

  public :: classify_octree_cell

contains

  ! Classify an octree cube cell using:
  !   1. Exact 1-Lipschitz signed-distance certification for analytic implicit domains
  !   2. 27-point stencil (8 corners + 1 center + 6 face centers + 12 edge midpoints)
  !      NEVER certifies a cell from 8 corners alone!
  subroutine classify_octree_cell(part, cell, err, nuc_coords, nuc_h_targets)
    type(partition_t),   intent(in)    :: part
    type(octree_cell_t), intent(inout) :: cell
    type(error_t),       intent(inout) :: err
    real(dp),            intent(in), optional :: nuc_coords(:,:)
    real(dp),            intent(in), optional :: nuc_h_targets(:)

    real(dp) :: ctr(3), half_diag, sdf_c, pt(3), conf, halo, hk
    integer(i32) :: ix, iy, iz, st, k, n_ok, n_out, n_amb, n_attr_in
    integer(i64) :: bid, first_bid
    logical :: mixed_basins, attr_inside

    ctr = cell_center(cell)
    half_diag = 0.5_dp * sqrt(3.0_dp) * cell%side

    ! Check if any nucleus lies inside or within core-scale halo of a face of this cell
    cell%has_nucleus  = .false.
    cell%nuc_h_target = 0.0_dp
    if (present(nuc_coords)) then
      do k = 1_i32, size(nuc_coords, 2, kind=i32)
        hk = 0.35_dp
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
    end if

    ! 1. Exact Lipschitz certification for analytic implicit domains
    if (part%kind == PART_KIND_IMPLICIT .and. implicit_is_lipschitz_unit(part%implicit_kind)) then
      sdf_c = implicit_signed_distance(part, ctr)
      if (sdf_c < -half_diag - 1.0e-14_dp) then
        cell%state     = CELL_STATE_INTERIOR
        cell%basin_id  = part%implicit_basin_id
        cell%certified = .true.
        call err%clear(); return
      else if (sdf_c > half_diag + 1.0e-14_dp) then
        cell%state     = CELL_STATE_EXTERIOR
        cell%basin_id  = BASIN_OUTSIDE
        cell%certified = .true.
        call err%clear(); return
      else
        ! Sphere/surface may intersect this cell -> conservatively mark BOUNDARY
        cell%state     = CELL_STATE_BOUNDARY
        cell%basin_id  = BASIN_NONE
        cell%certified = .false.
        call err%clear(); return
      end if
    end if

    ! 2. 27-point stencil classification (corners + center + face centers + edge midpoints)
    n_ok  = 0_i32
    n_out = 0_i32
    n_amb = 0_i32
    first_bid    = BASIN_NONE
    mixed_basins = .false.

    do iz = 0_i32, 2_i32
      pt(3) = cell%xmin(3) + 0.5_dp * real(iz, dp) * cell%side
      do iy = 0_i32, 2_i32
        pt(2) = cell%xmin(2) + 0.5_dp * real(iy, dp) * cell%side
        do ix = 0_i32, 2_i32
          pt(1) = cell%xmin(1) + 0.5_dp * real(ix, dp) * cell%side
          call classify_point(part, pt, bid, conf, st, err)
          if (.not. err%is_ok()) return
          if (st == CLASS_OK .and. bid > 0_i64) then
            n_ok = n_ok + 1_i32
            if (first_bid == BASIN_NONE) then
              first_bid = bid
            else if (bid /= first_bid) then
              mixed_basins = .true.
            end if
          else if (st == CLASS_OUTSIDE) then
            n_out = n_out + 1_i32
          else
            n_amb = n_amb + 1_i32
          end if
        end do
      end do
    end do

    ! Safeguard: if multiple attractors (or a foreign attractor) sit inside this cell, force BOUNDARY
    n_attr_in = 0_i32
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
      cell%state     = CELL_STATE_AMBIGUOUS
      cell%basin_id  = BASIN_NONE
      cell%certified = .false.
    else if (mixed_basins .or. (n_ok > 0_i32 .and. n_out > 0_i32) .or. attr_inside .or. n_attr_in > 1_i32) then
      cell%state     = CELL_STATE_BOUNDARY
      cell%basin_id  = BASIN_NONE
      cell%certified = .false.
    else if (n_ok == 27_i32) then
      cell%state     = CELL_STATE_INTERIOR
      cell%basin_id  = first_bid
      cell%certified = .true.
    else
      cell%state     = CELL_STATE_EXTERIOR
      cell%basin_id  = BASIN_OUTSIDE
      cell%certified = .true.
    end if

    call err%clear()
  end subroutine classify_octree_cell

end module librsbint_boundary
