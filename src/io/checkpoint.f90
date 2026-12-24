module librsbint_checkpoint
  use librsbint_kinds, only: i32, i64
  use librsbint_errors, only: error_t, LIBRSBINT_ERR_INVARIANT
  implicit none
  private

  type, public :: checkpoint_header_t
    integer(i32) :: format_version = 1_i32
    integer(i64) :: input_hash     = 0_i64
    integer(i64) :: partition_hash = 0_i64
    character(len=32) :: solver_version = ""
  end type checkpoint_header_t

  public :: checkpoint_validate_header

contains

  subroutine checkpoint_validate_header(saved, expected, err)
    type(checkpoint_header_t), intent(in) :: saved, expected
    type(error_t), intent(inout) :: err

    if (saved%format_version /= expected%format_version) then
      call err%set(LIBRSBINT_ERR_INVARIANT, "Checkpoint format version mismatch")
      return
    end if
    if (saved%input_hash /= expected%input_hash) then
      call err%set(LIBRSBINT_ERR_INVARIANT, "Checkpoint input hash mismatch")
      return
    end if
    if (saved%partition_hash /= expected%partition_hash) then
      call err%set(LIBRSBINT_ERR_INVARIANT, "Checkpoint partition hash mismatch")
      return
    end if
    if (trim(saved%solver_version) /= trim(expected%solver_version)) then
      call err%set(LIBRSBINT_ERR_INVARIANT, "Checkpoint solver version mismatch")
      return
    end if
    call err%clear()
  end subroutine checkpoint_validate_header

end module librsbint_checkpoint
