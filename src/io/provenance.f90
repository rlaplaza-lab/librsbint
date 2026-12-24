module librsbint_provenance
  use librsbint_kinds, only: dp, i32, i64
  use librsbint_build_info
  implicit none
  private

  public :: fnv1a_hash_bytes, fnv1a_hash_dp, fnv1a_hash_i64, build_provenance_summary

contains

  ! Overflow-free 64-bit bitwise mixing step (standard Fortran 2018, zero signed-overflow UB)
  pure integer(i64) function mix64_byte(h_in, byte_val) result(h)
    integer(i64), intent(in) :: h_in, byte_val
    integer(i64) :: x
    x = ieor(h_in, iand(byte_val, 255_i64))
    x = ieor(x, ishftc(x, 13))
    x = ieor(x, ishftc(x, -7))
    h = ieor(x, ishftc(x, 17))
  end function mix64_byte

  ! 64-bit deterministic hash over raw byte-equivalent integers for cache keys
  pure integer(i64) function fnv1a_hash_bytes(bytes, seed) result(h)
    integer(i32), intent(in) :: bytes(:)
    integer(i64), intent(in), optional :: seed
    integer(i64), parameter :: HASH_OFFSET = -3750763034362895579_i64 ! 0xcbf29ce484222325
    integer(i64) :: i, n

    if (present(seed)) then
      h = seed
    else
      h = HASH_OFFSET
    end if

    n = size(bytes, kind=i64)
    do i = 1_i64, n
      h = mix64_byte(h, int(bytes(i), i64))
    end do
  end function fnv1a_hash_bytes

  pure integer(i64) function fnv1a_hash_i64(vals, seed) result(h)
    integer(i64), intent(in) :: vals(:)
    integer(i64), intent(in), optional :: seed
    integer(i64), parameter :: HASH_OFFSET = -3750763034362895579_i64
    integer(i64) :: i, n, v
    integer :: b

    if (present(seed)) then
      h = seed
    else
      h = HASH_OFFSET
    end if

    n = size(vals, kind=i64)
    do i = 1_i64, n
      v = vals(i)
      do b = 0, 7
        h = mix64_byte(h, ishft(v, -8 * b))
      end do
    end do
  end function fnv1a_hash_i64

  pure integer(i64) function fnv1a_hash_dp(vals, seed) result(h)
    real(dp), intent(in) :: vals(:)
    integer(i64), intent(in), optional :: seed
    integer(i64) :: bits(size(vals))
    integer(i64) :: i, n

    n = size(vals, kind=i64)
    do i = 1_i64, n
      bits(i) = transfer(vals(i), 0_i64)
    end do
    if (present(seed)) then
      h = fnv1a_hash_i64(bits, seed)
    else
      h = fnv1a_hash_i64(bits)
    end if
  end function fnv1a_hash_dp

  subroutine build_provenance_summary(buf)
    character(len=*), intent(out) :: buf
    write(buf, '(A)') "librsbint " // LIBRSBINT_VERSION_STR // &
                      " (" // LIBRSBINT_BUILD_TYPE // ", " // &
                      LIBRSBINT_COMPILER_ID // " " // LIBRSBINT_COMPILER_VER // &
                      ", git=" // LIBRSBINT_GIT_HASH // ")"
  end subroutine build_provenance_summary

end module librsbint_provenance
