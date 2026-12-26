program test_mpi_omp
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_errors,      only: error_t
  use librsbint_omp_utils,   only: omp_max_threads_safe, omp_thread_num_safe, compensated_sum_dp
  use librsbint_mpi_context, only: mpi_context_t, mpi_ctx_init, mpi_ctx_finalize, &
                                   mpi_allreduce_sum_scalar_dp, mpi_allreduce_sum_2d_dp
  implicit none

  type(mpi_context_t) :: ctx
  type(error_t) :: err
  integer(i32) :: nt, tid, rank_saved, nprocs_saved
  integer(i64), parameter :: N = 4096_i64
  real(dp), allocatable :: thread_sums(:)
  real(dp) :: local_sum, global_sum, expected_sum
  real(dp) :: mat(2, 2), expected_mat(2, 2)
  integer(i64) :: k, k_start, k_end

  call mpi_ctx_init(ctx, err)
  if (.not. err%is_ok()) error stop "mpi_ctx_init failed"

  ! Split [1..N] across MPI ranks, then across OpenMP threads using thread-local accumulators
  k_start = (int(ctx%rank, i64) * N) / int(ctx%nprocs, i64) + 1_i64
  k_end   = (int(ctx%rank + 1_i32, i64) * N) / int(ctx%nprocs, i64)

  nt = omp_max_threads_safe()
  allocate(thread_sums(nt))
  thread_sums = 0.0_dp

  !$omp parallel default(none) shared(k_start, k_end, thread_sums) private(k, tid)
  tid = omp_thread_num_safe() + 1_i32
  !$omp do schedule(static)
  do k = k_start, k_end
    thread_sums(tid) = thread_sums(tid) + 1.0_dp / real(k * k, dp)
  end do
  !$omp end do
  !$omp end parallel

  local_sum = compensated_sum_dp(thread_sums)
  call mpi_allreduce_sum_scalar_dp(ctx, local_sum, global_sum, err)
  if (.not. err%is_ok()) error stop "mpi_allreduce_sum_scalar_dp failed"

  ! Compute exact serial reference
  expected_sum = 0.0_dp
  do k = N, 1_i64, -1_i64
    expected_sum = expected_sum + 1.0_dp / real(k * k, dp)
  end do

  if (abs(global_sum - expected_sum) > 1.0e-13_dp) then
    write(*, '(A,2ES22.14)') "Sum mismatch: ", global_sum, expected_sum
    error stop "MPI+OpenMP reduction mismatch"
  end if

  ! Verify 2D matrix allreduce
  mat = real(ctx%rank + 1_i32, dp) * reshape([1.0_dp, 2.0_dp, 3.0_dp, 4.0_dp], [2, 2])
  call mpi_allreduce_sum_2d_dp(ctx, mat, err)
  if (.not. err%is_ok()) error stop "mpi_allreduce_sum_2d_dp failed"

  expected_mat = real(ctx%nprocs * (ctx%nprocs + 1_i32) / 2_i32, dp) * &
                 reshape([1.0_dp, 2.0_dp, 3.0_dp, 4.0_dp], [2, 2])
  if (maxval(abs(mat - expected_mat)) > 1.0e-13_dp) error stop "2D allreduce mismatch"

  deallocate(thread_sums)
  rank_saved   = ctx%rank
  nprocs_saved = ctx%nprocs
  call mpi_ctx_finalize(ctx, err)
  if (.not. err%is_ok()) error stop "mpi_ctx_finalize failed"

  if (rank_saved == 0_i32) then
    write(*, '(A,I0,A,I0,A)') "test_mpi_omp PASSED (nprocs=", nprocs_saved, ", omp=", nt, ")"
  end if
end program test_mpi_omp
