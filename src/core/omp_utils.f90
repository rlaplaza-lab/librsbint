module librsbint_omp_utils
  use librsbint_kinds, only: dp, i32, i64
#ifdef HAVE_OPENMP
  use omp_lib
#endif
  implicit none
  private

  public :: omp_is_enabled, omp_max_threads_safe, omp_thread_num_safe
  public :: compensated_sum_dp, pairwise_sum_dp

contains

  pure logical function omp_is_enabled()
#ifdef HAVE_OPENMP
    omp_is_enabled = .true.
#else
    omp_is_enabled = .false.
#endif
  end function omp_is_enabled

  integer(i32) function omp_max_threads_safe()
#ifdef HAVE_OPENMP
    omp_max_threads_safe = int(omp_get_max_threads(), i32)
#else
    omp_max_threads_safe = 1_i32
#endif
  end function omp_max_threads_safe

  integer(i32) function omp_thread_num_safe()
#ifdef HAVE_OPENMP
    omp_thread_num_safe = int(omp_get_thread_num(), i32)
#else
    omp_thread_num_safe = 0_i32
#endif
  end function omp_thread_num_safe

  ! Neumaier compensated summation for deterministic low-roundoff reductions
  pure real(dp) function compensated_sum_dp(arr) result(total)
    real(dp), intent(in) :: arr(:)
    real(dp) :: s, c, t, x
    integer(i64) :: i, n

    n = size(arr, kind=i64)
    if (n <= 0_i64) then
      total = 0.0_dp
      return
    end if

    s = 0.0_dp
    c = 0.0_dp
    do i = 1_i64, n
      x = arr(i)
      t = s + x
      if (abs(s) >= abs(x)) then
        c = c + ((s - t) + x)
      else
        c = c + ((x - t) + s)
      end if
      s = t
    end do
    total = s + c
  end function compensated_sum_dp

  ! Recursive compensated pairwise summation (O(log N) depth, deterministic, cancellation-safe)
  pure real(dp) function pairwise_sum_dp(arr) result(total)
    real(dp), intent(in) :: arr(:)
    real(dp) :: s, c
    call pairwise_sum_rec(arr, s, c)
    total = s + c
  end function pairwise_sum_dp

  pure recursive subroutine pairwise_sum_rec(arr, s, c)
    real(dp), intent(in) :: arr(:)
    real(dp), intent(out) :: s, c
    integer(i64) :: n, mid, i
    integer(i64), parameter :: LEAF_N = 64_i64
    real(dp) :: s1, c1, s2, c2, t, x

    n = size(arr, kind=i64)
    if (n <= 0_i64) then
      s = 0.0_dp
      c = 0.0_dp
    else if (n <= LEAF_N) then
      s = 0.0_dp
      c = 0.0_dp
      do i = 1_i64, n
        x = arr(i)
        t = s + x
        if (abs(s) >= abs(x)) then
          c = c + ((s - t) + x)
        else
          c = c + ((x - t) + s)
        end if
        s = t
      end do
    else
      mid = n / 2_i64
      call pairwise_sum_rec(arr(1_i64:mid), s1, c1)
      call pairwise_sum_rec(arr(mid + 1_i64:n), s2, c2)
      t = s1 + s2
      if (abs(s1) >= abs(s2)) then
        c = c1 + c2 + ((s1 - t) + s2)
      else
        c = c1 + c2 + ((s2 - t) + s1)
      end if
      s = t
    end if
  end subroutine pairwise_sum_rec

end module librsbint_omp_utils
