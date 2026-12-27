module librsbint_timers
  use librsbint_kinds, only: dp, i32, i64
#ifdef HAVE_OPENMP
  use omp_lib
#endif
  implicit none
  private

  type, public :: perf_counters_t
    real(dp)     :: t_quad      = 0.0_dp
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

  public :: wall_time_sec, peak_rss_mb, estimate_coulomb_memory_mb, choose_fmm_batch_nd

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

  ! Pre-allocation memory estimate (MiB) for Coulomb/FMM workspace
  pure real(dp) function estimate_coulomb_memory_mb(nq, batch_nd, use_fmm) result(mb)
    integer(i64), intent(in) :: nq
    integer(i32), intent(in) :: batch_nd
    logical,      intent(in) :: use_fmm
    real(dp) :: bytes

    ! Base point cloud: 3*8 (coords) + 8 (weights) + 8 (basin_id) + 8 (densities)
    bytes = real(nq, dp) * 48.0_dp
    if (use_fmm) then
      ! charge(nd, nq) + pot(nd, nq) + FMM internal tree/multipole workspace (~160 B/pt)
      bytes = bytes + real(nq, dp) * (16.0_dp * real(max(1_i32, batch_nd), dp) + 160.0_dp)
    end if
    mb = bytes / (1024.0_dp * 1024.0_dp)
  end function estimate_coulomb_memory_mb

  ! Select safe FMM multi-density batch size nd respecting memory budget.
  ! Accounts for FMM3D internal multipole/local/plane-wave expansions (~4 KiB/pt/vec at eps~1e-7).
  pure integer(i32) function choose_fmm_batch_nd(nq, total_vecs, max_mem_mb, user_cap) result(nd)
    integer(i64), intent(in) :: nq
    integer(i32), intent(in) :: total_vecs
    integer(i64), intent(in) :: max_mem_mb
    integer(i32), intent(in), optional :: user_cap
    real(dp) :: avail_bytes, bytes_per_vec
    integer(i32) :: cap

    cap = 32_i32
    if (present(user_cap)) cap = max(1_i32, user_cap)
    avail_bytes   = max(64.0_dp, real(max_mem_mb, dp) * 0.50_dp) * 1024.0_dp * 1024.0_dp
    bytes_per_vec = max(1.0_dp, 4096.0_dp * real(max(1_i64, nq), dp))
    nd = int(min(real(cap, dp), max(1.0_dp, avail_bytes / bytes_per_vec)), i32)
    nd = max(1_i32, min(nd, max(1_i32, total_vecs)))
  end function choose_fmm_batch_nd

end module librsbint_timers
