module librsbint_kinds
  use, intrinsic :: iso_fortran_env, only: real64, int32, int64
  use, intrinsic :: iso_c_binding,   only: c_double, c_int32_t, c_int64_t, c_int, c_char, c_ptr, c_null_ptr
  implicit none
  private

  integer, parameter, public :: dp  = real64
  integer, parameter, public :: i32 = int32
  integer, parameter, public :: i64 = int64

  public :: c_double, c_int32_t, c_int64_t, c_int, c_char, c_ptr, c_null_ptr
end module librsbint_kinds
