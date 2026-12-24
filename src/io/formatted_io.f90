module librsbint_formatted_io
  use librsbint_kinds, only: dp, i32
  use librsbint_errors, only: error_t, LIBRSBINT_ERR_IO, LIBRSBINT_ERR_INVALID_ARG
  implicit none
  private

  public :: write_text_atomic

contains

  ! Atomic write helper (write temp file then rename) used by formatted outputs & checkpoints
  subroutine write_text_atomic(path, content, err)
    character(len=*), intent(in) :: path, content
    type(error_t), intent(inout) :: err
    character(len=len_trim(path) + 4) :: tmp_path
    integer :: u, ios

    if (len_trim(path) == 0) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Empty output path")
      return
    end if

    tmp_path = trim(path) // ".tmp"
    open(newunit=u, file=tmp_path, status="replace", action="write", iostat=ios)
    if (ios /= 0) then
      call err%set(LIBRSBINT_ERR_IO, "Failed to open temporary file: " // tmp_path)
      return
    end if

    write(u, '(A)', iostat=ios) content
    close(u)
    if (ios /= 0) then
      call err%set(LIBRSBINT_ERR_IO, "Failed to write temporary file: " // tmp_path)
      return
    end if

    call rename_file_c(tmp_path, trim(path), ios)
    if (ios /= 0) then
      call err%set(LIBRSBINT_ERR_IO, "Atomic rename failed for: " // trim(path))
      return
    end if

    call err%clear()
  end subroutine write_text_atomic

  subroutine rename_file_c(old_path, new_path, status)
    use, intrinsic :: iso_c_binding, only: c_char, c_int, c_null_char
    character(len=*), intent(in) :: old_path, new_path
    integer, intent(out) :: status
    interface
      function c_rename(oldp, newp) bind(C, name="rename") result(rc)
        import :: c_char, c_int
        character(kind=c_char), intent(in) :: oldp(*)
        character(kind=c_char), intent(in) :: newp(*)
        integer(c_int) :: rc
      end function c_rename
    end interface
    status = int(c_rename(trim(old_path) // c_null_char, trim(new_path) // c_null_char))
  end subroutine rename_file_c

end module librsbint_formatted_io
