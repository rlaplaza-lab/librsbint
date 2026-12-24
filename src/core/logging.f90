module librsbint_logging
  use, intrinsic :: iso_fortran_env, only: error_unit, output_unit
  use librsbint_kinds, only: i32
  implicit none
  private

  integer(i32), parameter, public :: LOG_ERROR = 0_i32
  integer(i32), parameter, public :: LOG_WARN  = 1_i32
  integer(i32), parameter, public :: LOG_INFO  = 2_i32
  integer(i32), parameter, public :: LOG_DEBUG = 3_i32

  integer(i32), save :: current_level = LOG_WARN
  integer(i32), save :: log_rank      = 0_i32

  public :: log_set_level, log_get_level, log_set_rank, log_msg

contains

  subroutine log_set_level(level)
    integer(i32), intent(in) :: level
    current_level = max(LOG_ERROR, min(LOG_DEBUG, level))
  end subroutine log_set_level

  pure integer(i32) function log_get_level()
    log_get_level = current_level
  end function log_get_level

  subroutine log_set_rank(rank)
    integer(i32), intent(in) :: rank
    log_rank = rank
  end subroutine log_set_rank

  subroutine log_msg(level, component, text)
    integer(i32), intent(in) :: level
    character(len=*), intent(in) :: component, text
    character(len=5) :: tag
    integer :: unit_id

    if (level > current_level) return
    if (log_rank /= 0_i32 .and. level > LOG_ERROR) return

    select case (level)
    case (LOG_ERROR)
      tag = "ERROR"
      unit_id = error_unit
    case (LOG_WARN)
      tag = "WARN "
      unit_id = error_unit
    case (LOG_INFO)
      tag = "INFO "
      unit_id = output_unit
    case default
      tag = "DEBUG"
      unit_id = output_unit
    end select

    write(unit_id, '(A,A,A,A,A,A)') "[librsbint ", trim(tag), "][", trim(component), "] ", trim(text)
  end subroutine log_msg

end module librsbint_logging
