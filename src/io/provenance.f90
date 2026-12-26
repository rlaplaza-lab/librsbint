module librsbint_provenance
  use librsbint_kinds, only: dp, i64
  use librsbint_build_info
  implicit none
  private

  integer(i64), parameter :: HASH_OFFSET = -3750763034362895579_i64 ! 0xcbf29ce484222325

  public :: fnv1a_hash_dp, fnv1a_hash_i64, build_provenance_summary

contains

  pure integer(i64) function mix64_byte(h_in, byte_val) result(h)
    integer(i64), intent(in) :: h_in, byte_val
    integer(i64) :: x
    x = ieor(h_in, iand(byte_val, 255_i64))
    x = ieor(x, ishftc(x, 13))
    x = ieor(x, ishftc(x, -7))
    h = ieor(x, ishftc(x, 17))
  end function mix64_byte

  pure integer(i64) function fnv1a_hash_i64(vals, seed) result(h)
    integer(i64), intent(in) :: vals(:)
    integer(i64), intent(in), optional :: seed
    integer(i64) :: i, n, v
    integer :: b

    h = HASH_OFFSET
    if (present(seed)) h = seed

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
    h = fnv1a_hash_i64(bits, seed)
  end function fnv1a_hash_dp

  subroutine build_provenance_summary(buf)
    character(len=*), intent(out) :: buf
    write(buf, '(A)') "librsbint " // LIBRSBINT_VERSION_STR // &
                      " (" // LIBRSBINT_BUILD_TYPE // ", " // &
                      LIBRSBINT_COMPILER_ID // " " // LIBRSBINT_COMPILER_VER // &
                      ", git=" // LIBRSBINT_GIT_HASH // ")"
  end subroutine build_provenance_summary

end module librsbint_provenance
