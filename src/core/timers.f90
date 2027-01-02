module librsbint_timers
  use librsbint_kinds, only: dp, i32, i64
#ifdef HAVE_OPENMP
  use omp_lib
#endif
  implicit none
  private

  type, public :: perf_counters_t
    real(dp)     :: t_1e        = 0.0_dp
    real(dp)     :: t_coulomb   = 0.0_dp
    real(dp)     :: t_fmm_solve = 0.0_dp
    real(dp)     :: t_nearfield = 0.0_dp
    real(dp)     :: t_localize  = 0.0_dp
    real(dp)     :: t_exchange  = 0.0_dp
    real(dp)     :: t_xc        = 0.0_dp
    real(dp)     :: t_total     = 0.0_dp
    integer(i64) :: n_fmm_calls = 0_i64
    integer(i64) :: n_pairs     = 0_i64
    integer(i64) :: n_pairs_kept = 0_i64
    real(dp)     :: peak_rss_mb = 0.0_dp
  end type perf_counters_t

  public :: wall_time_sec, peak_rss_mb

contains

  real(dp) function wall_time_sec() result(t)
#ifdef HAVE_OPENMP
    t = real(omp_get_wtime(), dp)
#else
    integer(i64) :: count_now, count_rate
    call system_clock(count_now, count_rate)
    if (count_rate > 0_i64) then
      t = real(count_now, dp) / real(count_rate, dp)
    else
      t = 0.0_dp
    end if
#endif
  end function wall_time_sec

  ! Read Linux peak resident set size (VmHWM) in MiB from /proc/self/status
  real(dp) function peak_rss_mb() result(mb)
    integer :: u, ios, idx
    character(len=256) :: line
    integer(i64) :: kb

    mb = 0.0_dp
    open(newunit=u, file="/proc/self/status", status="old", action="read", iostat=ios)
    if (ios /= 0) return
    do
      read(u, '(A)', iostat=ios) line
      if (ios /= 0) exit
      if (index(line, "VmHWM:") == 1) then
        idx = index(line, ":")
        read(line(idx + 1:), *, iostat=ios) kb
        if (ios == 0) mb = real(kb, dp) / 1024.0_dp
        exit
      end if
    end do
    close(u)
  end function peak_rss_mb

end module librsbint_timers
