module librsbint_cell_rules
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_errors,      only: error_t
  use librsbint_labels,      only: CLASS_OK, BASIN_OUTSIDE, BASIN_AMBIGUOUS
  use librsbint_cell,        only: octree_cell_t, CELL_STATE_INTERIOR, CELL_STATE_EXTERIOR, &
                                   CELL_STATE_BOUNDARY, CELL_STATE_AMBIGUOUS
  use librsbint_partition,   only: partition_t
  use librsbint_classifier,  only: classify_points_cell_batch
  use librsbint_field_api,   only: field_t, field_eval_batch
  use librsbint_gauss_rules, only: box_tensor_rule
  implicit none
  private

  public :: eval_cell_rule_scalar, eval_cell_points_classified

contains

  ! Generate classified quadrature points on a single octree leaf cell.
  ! On INTERIOR cells, zero classifier calls are made!
  subroutine eval_cell_points_classified(cell, part, order, npts, pts, wts, bids, statuses, err)
    type(octree_cell_t), intent(in) :: cell
    type(partition_t),   intent(in) :: part
    integer(i32),        intent(in) :: order
    integer(i32),        intent(out) :: npts
    real(dp),            intent(out) :: pts(3, order*order*order), wts(order*order*order)
    integer(i64),        intent(out) :: bids(order*order*order)
    integer(i32),        intent(out) :: statuses(order*order*order)
    type(error_t),       intent(inout) :: err

    real(dp) :: confs(order*order*order)

    if (cell%state == CELL_STATE_EXTERIOR) then
      npts = 0_i32
      call err%clear()
      return
    end if

    npts = order * order * order
    call box_tensor_rule(cell%xmin, cell%xmax, order, pts, wts)

    if (cell%state == CELL_STATE_INTERIOR .and. cell%basin_id > 0_i64) then
      bids(1:npts)     = cell%basin_id
      statuses(1:npts) = CLASS_OK
      call err%clear()
      return
    end if

    ! BOUNDARY or AMBIGUOUS cell: classify all quadrature points in a single vectorized batch
    call classify_points_cell_batch(part, pts(:, 1:npts), bids(1:npts), confs(1:npts), statuses(1:npts), err)
    if (.not. err%is_ok()) return
    call err%clear()
  end subroutine eval_cell_points_classified

  ! Integrate a scalar integrand (or constant 1.0 if fld is absent) over a single cell
  ! returning total positive-basin mass, absolute integrand norm, and unassigned/ambiguous mass.
  subroutine eval_cell_rule_scalar(cell, part, order, integral_val, abs_integral, &
                                   ambiguous_val, err, fld)
    type(octree_cell_t), intent(in) :: cell
    type(partition_t),   intent(in) :: part
    integer(i32),        intent(in) :: order
    real(dp),            intent(out) :: integral_val, abs_integral, ambiguous_val
    type(error_t),       intent(inout) :: err
    type(field_t),       intent(in), optional :: fld

    integer(i32) :: npts, q
    real(dp) :: pts(3, order*order*order), wts(order*order*order), fvals(order*order*order)
    integer(i64) :: bids(order*order*order)
    integer(i32) :: sts(order*order*order)

    integral_val  = 0.0_dp
    abs_integral  = 0.0_dp
    ambiguous_val = 0.0_dp

    call eval_cell_points_classified(cell, part, order, npts, pts, wts, bids, sts, err)
    if (.not. err%is_ok() .or. npts == 0_i32) return

    if (present(fld)) then
      call field_eval_batch(fld, pts(:, 1:npts), fvals(1:npts), err=err)
      if (.not. err%is_ok()) return
    else
      fvals(1:npts) = 1.0_dp
    end if

    do q = 1_i32, npts
      if (sts(q) == CLASS_OK .and. bids(q) > 0_i64) then
        integral_val = integral_val + wts(q) * fvals(q)
        abs_integral = abs_integral + wts(q) * abs(fvals(q))
      else if (bids(q) == BASIN_AMBIGUOUS) then
        ambiguous_val = ambiguous_val + wts(q) * abs(fvals(q))
      end if
    end do
    call err%clear()
  end subroutine eval_cell_rule_scalar

end module librsbint_cell_rules
