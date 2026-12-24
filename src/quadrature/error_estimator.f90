module librsbint_error_estimator
  use librsbint_kinds,      only: dp, i32
  use librsbint_errors,     only: error_t
  use librsbint_cell,       only: octree_cell_t, CELL_STATE_INTERIOR, CELL_STATE_EXTERIOR, &
                                  CELL_STATE_BOUNDARY, CELL_STATE_AMBIGUOUS
  use librsbint_partition,  only: partition_t
  use librsbint_field_api,  only: field_t
  use librsbint_cell_rules, only: eval_cell_rule_scalar
  implicit none
  private

  public :: estimate_cell_error

contains

  ! Estimate local integration error on an octree leaf by comparing order-2/4 vs order-4/6 rules
  ! and separating geometric boundary uncertainty from smooth integrand quadrature error.
  subroutine estimate_cell_error(cell, part, order_lo, order_hi, integral_hi, &
                                 err_smooth, err_geom, err, fld)
    type(octree_cell_t), intent(in) :: cell
    type(partition_t),   intent(in) :: part
    integer(i32),        intent(in) :: order_lo, order_hi
    real(dp),            intent(out) :: integral_hi, err_smooth, err_geom
    type(error_t),       intent(inout) :: err
    type(field_t),       intent(in), optional :: fld

    real(dp) :: i_lo, abs_lo, amb_lo, i_hi, abs_hi, amb_hi, diff, nuc_boost

    integral_hi = 0.0_dp
    err_smooth  = 0.0_dp
    err_geom    = 0.0_dp

    if (cell%state == CELL_STATE_EXTERIOR) then
      call err%clear(); return
    end if

    if (present(fld)) then
      call eval_cell_rule_scalar(cell, part, order_lo, i_lo, abs_lo, amb_lo, err, fld=fld)
      if (.not. err%is_ok()) return
      call eval_cell_rule_scalar(cell, part, order_hi, i_hi, abs_hi, amb_hi, err, fld=fld)
    else
      call eval_cell_rule_scalar(cell, part, order_lo, i_lo, abs_lo, amb_lo, err)
      if (.not. err%is_ok()) return
      call eval_cell_rule_scalar(cell, part, order_hi, i_hi, abs_hi, amb_hi, err)
    end if
    if (.not. err%is_ok()) return

    integral_hi = i_hi
    diff = abs(i_hi - i_lo)

    ! Encourage refining nucleus-containing cells until small enough to resolve sharp cusps
    nuc_boost = 1.0_dp
    if (cell%has_nucleus .and. cell%side > 0.35_dp) nuc_boost = 10.0_dp

    if (cell%state == CELL_STATE_INTERIOR) then
      err_smooth = diff * nuc_boost
      err_geom   = 0.0_dp
    else
      ! Boundary/ambiguous cell: separate geometric uncertainty (order-difference + ambiguous weight)
      err_smooth = 0.0_dp
      err_geom   = max(diff, 0.05_dp * max(abs_hi, abs_lo) / real(order_hi, dp)) + amb_hi
      if (cell%has_nucleus .and. cell%side > 0.35_dp) err_geom = err_geom * 5.0_dp
    end if

    call err%clear()
  end subroutine estimate_cell_error

end module librsbint_error_estimator
