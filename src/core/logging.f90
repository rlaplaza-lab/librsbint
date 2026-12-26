module librsbint_logging
  use librsbint_kinds, only: i32
  implicit none
  private

  integer(i32), parameter :: LOG_ERROR = 0_i32
  integer(i32), parameter :: LOG_WARN  = 1_i32
  integer(i32), parameter :: LOG_DEBUG = 3_i32

  integer(i32) :: current_level = LOG_WARN
  integer(i32) :: log_rank      = 0_i32

  public :: log_set_level, log_set_rank

contains

  subroutine log_set_level(level)
    integer(i32), intent(in) :: level
    current_level = max(LOG_ERROR, min(LOG_DEBUG, level))
  end subroutine log_set_level

  subroutine log_set_rank(rank)
    integer(i32), intent(in) :: rank
    log_rank = rank
  end subroutine log_set_rank

end module librsbint_logging
