module librsbint_cutcell
  use librsbint_errors, only: error_t, LIBRSBINT_ERR_UNSUPPORTED
  implicit none
  private

  public :: cutcell_not_implemented

contains

  subroutine cutcell_not_implemented(err)
    type(error_t), intent(inout) :: err
    call err%set(LIBRSBINT_ERR_UNSUPPORTED, &
      "Optional cut-cell moment-fitting backend is scheduled for Milestone M9")
  end subroutine cutcell_not_implemented

end module librsbint_cutcell
