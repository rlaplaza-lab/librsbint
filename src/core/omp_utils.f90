module librsbint_omp_utils
  use, intrinsic :: iso_c_binding, only: c_int
  use librsbint_kinds, only: dp, i32, i64
#ifdef HAVE_OPENMP
  use omp_lib
#endif
  implicit none
  private

  interface
    subroutine librsbint_clamp_blas_threads_c(nthreads) bind(C, name="librsbint_clamp_blas_threads_c")
      import :: c_int
      integer(c_int), value, intent(in) :: nthreads
    end subroutine librsbint_clamp_blas_threads_c
  end interface

  public :: omp_max_threads_safe, omp_thread_num_safe, omp_in_parallel_safe
  public :: clamp_blas_threads_if_omp
  public :: compensated_sum_dp, pairwise_sum_dp

contains

  ! Prevent OpenBLAS/BLIS/MKL nested thread oversubscription inside OpenMP loops.
  subroutine clamp_blas_threads_if_omp()
    if (omp_max_threads_safe() > 1_i32) then
      call librsbint_clamp_blas_threads_c(1_c_int)
    end if
  end subroutine clamp_blas_threads_if_omp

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

  logical function omp_in_parallel_safe()
#ifdef HAVE_OPENMP
    omp_in_parallel_safe = omp_in_parallel()
#else
    omp_in_parallel_safe = .false.
#endif
  end function omp_in_parallel_safe

  ! Neumaier compensated summation returning (s, c) pair
  pure subroutine neumaier_sum_pair(arr, s, c)
    real(dp), intent(in)  :: arr(:)
    real(dp), intent(out) :: s, c
    real(dp) :: t, x
    integer(i64) :: i, n

    n = size(arr, kind=i64)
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
  end subroutine neumaier_sum_pair

  ! Neumaier compensated summation for deterministic low-roundoff reductions
  pure real(dp) function compensated_sum_dp(arr) result(total)
    real(dp), intent(in) :: arr(:)
    real(dp) :: s, c
    call neumaier_sum_pair(arr, s, c)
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
    real(dp), intent(in)  :: arr(:)
    real(dp), intent(out) :: s, c
    integer(i64), parameter :: LEAF_N = 64_i64
    integer(i64) :: n, mid
    real(dp) :: s1, c1, s2, c2, t

    n = size(arr, kind=i64)
    if (n <= LEAF_N) then
      call neumaier_sum_pair(arr, s, c)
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
