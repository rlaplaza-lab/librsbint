module librsbint_provenance
  use librsbint_kinds, only: dp, i32, i64
  use librsbint_build_info
  implicit none
  private

  public :: fnv1a_hash_bytes, fnv1a_hash_dp, fnv1a_hash_i64, build_provenance_summary

contains

  ! 64-bit FNV-1a hash over raw byte-equivalent integers for deterministic cache keys
  pure integer(i64) function fnv1a_hash_bytes(bytes, seed) result(h)
    integer(i32), intent(in) :: bytes(:)
    integer(i64), intent(in), optional :: seed
    integer(i64), parameter :: FNV_OFFSET = -3750763034362895579_i64 ! 0xcbf29ce484222325
    integer(i64), parameter :: FNV_PRIME  = 1099511628211_i64        ! 0x100000001b3
    integer(i64) :: i, n

    if (present(seed)) then
      h = seed
    else
      h = FNV_OFFSET
    end if

    n = size(bytes, kind=i64)
    do i = 1_i64, n
      h = ieor(h, iand(int(bytes(i), i64), 255_i64))
      h = h * FNV_PRIME
    end do
  end function fnv1a_hash_bytes

  pure integer(i64) function fnv1a_hash_i64(vals, seed) result(h)
    integer(i64), intent(in) :: vals(:)
    integer(i64), intent(in), optional :: seed
    integer(i64), parameter :: FNV_OFFSET = -3750763034362895579_i64
    integer(i64), parameter :: FNV_PRIME  = 1099511628211_i64
    integer(i64) :: i, n, v
    integer :: b

    if (present(seed)) then
      h = seed
    else
      h = FNV_OFFSET
    end if

    n = size(vals, kind=i64)
    do i = 1_i64, n
      v = vals(i)
      do b = 0, 7
        h = ieor(h, iand(ishft(v, -8 * b), 255_i64))
        h = h * FNV_PRIME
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
