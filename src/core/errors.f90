module librsbint_errors
  use librsbint_kinds, only: i32
  implicit none
  private

  integer(i32), parameter, public :: LIBRSBINT_OK              = 0_i32
  integer(i32), parameter, public :: LIBRSBINT_ERR_INVALID_ARG = 1_i32
  integer(i32), parameter, public :: LIBRSBINT_ERR_ALLOC       = 2_i32
  integer(i32), parameter, public :: LIBRSBINT_ERR_CONVERGENCE = 3_i32
  integer(i32), parameter, public :: LIBRSBINT_ERR_IO          = 4_i32
  integer(i32), parameter, public :: LIBRSBINT_ERR_NOT_BUILT   = 5_i32
  integer(i32), parameter, public :: LIBRSBINT_ERR_UNSUPPORTED = 6_i32
  integer(i32), parameter, public :: LIBRSBINT_ERR_HANDLE      = 7_i32
  integer(i32), parameter, public :: LIBRSBINT_ERR_INVARIANT   = 8_i32
  integer(i32), parameter, public :: LIBRSBINT_ERR_INTERNAL    = 9_i32

  integer, parameter, public :: LIBRSBINT_ERR_MSG_LEN = 512

  type, public :: error_t
    integer(i32) :: code = LIBRSBINT_OK
    character(len=LIBRSBINT_ERR_MSG_LEN) :: message = ""
  contains
    procedure :: is_ok => error_is_ok
    procedure :: clear => error_clear
    procedure :: set   => error_set
  end type error_t

  ! Thread-local last error for C ABI retrieval (no STOP across ABI)
  integer(i32), save :: tls_last_code = LIBRSBINT_OK
  character(len=LIBRSBINT_ERR_MSG_LEN), save :: tls_last_msg = ""
#ifdef HAVE_OPENMP
  !$omp threadprivate(tls_last_code, tls_last_msg)
#endif

  public :: set_last_error, clear_last_error, get_last_error, record_error

contains

  pure logical function error_is_ok(this)
    class(error_t), intent(in) :: this
    error_is_ok = (this%code == LIBRSBINT_OK)
  end function error_is_ok

  subroutine error_clear(this)
    class(error_t), intent(inout) :: this
    this%code = LIBRSBINT_OK
    this%message = ""
  end subroutine error_clear

  subroutine error_set(this, code, msg)
    class(error_t), intent(inout) :: this
    integer(i32), intent(in) :: code
    character(len=*), intent(in) :: msg
    this%code = code
    this%message = ""
    if (len_trim(msg) > 0) then
      this%message = msg(1:min(len_trim(msg), LIBRSBINT_ERR_MSG_LEN))
    end if
  end subroutine error_set

  subroutine set_last_error(code, msg)
    integer(i32), intent(in) :: code
    character(len=*), intent(in) :: msg
    tls_last_code = code
    tls_last_msg = ""
    if (len_trim(msg) > 0) then
      tls_last_msg = msg(1:min(len_trim(msg), LIBRSBINT_ERR_MSG_LEN))
    end if
  end subroutine set_last_error

  subroutine record_error(err)
    type(error_t), intent(in) :: err
    tls_last_code = err%code
    tls_last_msg  = err%message
  end subroutine record_error

  subroutine clear_last_error()
    tls_last_code = LIBRSBINT_OK
    tls_last_msg  = ""
  end subroutine clear_last_error

  subroutine get_last_error(code, msg)
    integer(i32), intent(out) :: code
    character(len=*), intent(out) :: msg
    code = tls_last_code
    msg  = ""
    if (len_trim(tls_last_msg) > 0) then
      msg = tls_last_msg(1:min(len_trim(tls_last_msg), len(msg)))
    end if
  end subroutine get_last_error

end module librsbint_errors
