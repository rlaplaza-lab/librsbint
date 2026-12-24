module librsbint_mpi_context
  use librsbint_kinds, only: dp, i32, i64
  use librsbint_errors, only: error_t, LIBRSBINT_OK, LIBRSBINT_ERR_INTERNAL
#ifdef HAVE_MPI
  use mpi
#endif
  implicit none
  private

  type, public :: mpi_context_t
    logical      :: enabled       = .false.
    logical      :: owns_mpi_init = .false.
    integer(i32) :: comm          = 0_i32
    integer(i32) :: rank          = 0_i32
    integer(i32) :: nprocs        = 1_i32
  end type mpi_context_t

  public :: mpi_ctx_init, mpi_ctx_finalize, mpi_ctx_barrier
  public :: mpi_allreduce_sum_scalar_dp, mpi_allreduce_sum_1d_dp, mpi_allreduce_sum_2d_dp
  public :: mpi_allreduce_sum_scalar_i64

contains

  subroutine mpi_ctx_init(ctx, err)
    type(mpi_context_t), intent(out) :: ctx
    type(error_t), intent(inout) :: err
#ifdef HAVE_MPI
    logical :: is_init
    integer :: ierr, r, np

    ctx%enabled = .true.
    ctx%owns_mpi_init = .false.
    call MPI_Initialized(is_init, ierr)
    if (ierr /= MPI_SUCCESS) then
      call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Initialized failed")
      return
    end if

    if (.not. is_init) then
      call MPI_Init(ierr)
      if (ierr /= MPI_SUCCESS) then
        call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Init failed")
        return
      end if
      ctx%owns_mpi_init = .true.
    end if

    ctx%comm = int(MPI_COMM_WORLD, i32)
    call MPI_Comm_rank(MPI_COMM_WORLD, r, ierr)
    call MPI_Comm_size(MPI_COMM_WORLD, np, ierr)
    if (ierr /= MPI_SUCCESS) then
      call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Comm_rank/size failed")
      return
    end if
    ctx%rank   = int(r, i32)
    ctx%nprocs = int(np, i32)
#else
    ctx%enabled       = .false.
    ctx%owns_mpi_init = .false.
    ctx%comm          = 0_i32
    ctx%rank          = 0_i32
    ctx%nprocs        = 1_i32
#endif
    call err%clear()
  end subroutine mpi_ctx_init

  subroutine mpi_ctx_finalize(ctx, err)
    type(mpi_context_t), intent(inout) :: ctx
    type(error_t), intent(inout) :: err
#ifdef HAVE_MPI
    logical :: is_fin
    integer :: ierr
    if (ctx%enabled .and. ctx%owns_mpi_init) then
      call MPI_Finalized(is_fin, ierr)
      if (.not. is_fin) then
        call MPI_Finalize(ierr)
        if (ierr /= MPI_SUCCESS) then
          call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Finalize failed")
          return
        end if
      end if
      ctx%owns_mpi_init = .false.
    end if
#endif
    ctx%enabled = .false.
    ctx%rank    = 0_i32
    ctx%nprocs  = 1_i32
    call err%clear()
  end subroutine mpi_ctx_finalize

  subroutine mpi_ctx_barrier(ctx, err)
    type(mpi_context_t), intent(in) :: ctx
    type(error_t), intent(inout) :: err
#ifdef HAVE_MPI
    integer :: ierr
    if (ctx%enabled .and. ctx%nprocs > 1_i32) then
      call MPI_Barrier(int(ctx%comm), ierr)
      if (ierr /= MPI_SUCCESS) then
        call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Barrier failed")
        return
      end if
    end if
#endif
    call err%clear()
  end subroutine mpi_ctx_barrier

  subroutine mpi_allreduce_sum_scalar_dp(ctx, local_val, global_val, err)
    type(mpi_context_t), intent(in) :: ctx
    real(dp), intent(in)  :: local_val
    real(dp), intent(out) :: global_val
    type(error_t), intent(inout) :: err
#ifdef HAVE_MPI
    integer :: ierr
    if (ctx%enabled .and. ctx%nprocs > 1_i32) then
      call MPI_Allreduce(local_val, global_val, 1, MPI_DOUBLE_PRECISION, MPI_SUM, int(ctx%comm), ierr)
      if (ierr /= MPI_SUCCESS) then
        call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Allreduce(scalar dp) failed")
        return
      end if
    else
      global_val = local_val
    end if
#else
    global_val = local_val
#endif
    call err%clear()
  end subroutine mpi_allreduce_sum_scalar_dp

  subroutine mpi_allreduce_sum_scalar_i64(ctx, local_val, global_val, err)
    type(mpi_context_t), intent(in) :: ctx
    integer(i64), intent(in)  :: local_val
    integer(i64), intent(out) :: global_val
    type(error_t), intent(inout) :: err
#ifdef HAVE_MPI
    integer :: ierr
    if (ctx%enabled .and. ctx%nprocs > 1_i32) then
      call MPI_Allreduce(local_val, global_val, 1, MPI_INTEGER8, MPI_SUM, int(ctx%comm), ierr)
      if (ierr /= MPI_SUCCESS) then
        call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Allreduce(scalar i64) failed")
        return
      end if
    else
      global_val = local_val
    end if
#else
    global_val = local_val
#endif
    call err%clear()
  end subroutine mpi_allreduce_sum_scalar_i64

  subroutine mpi_allreduce_sum_1d_dp(ctx, buf, err)
    type(mpi_context_t), intent(in) :: ctx
    real(dp), intent(inout) :: buf(:)
    type(error_t), intent(inout) :: err
#ifdef HAVE_MPI
    integer :: ierr, nchunk
    integer(i64) :: n, offset, chunk_end
    integer(i64), parameter :: MAX_CHUNK = 16777216_i64 ! 128 MB chunk guard
    real(dp), allocatable :: recv_chunk(:)

    n = size(buf, kind=i64)
    if (ctx%enabled .and. ctx%nprocs > 1_i32 .and. n > 0_i64) then
      allocate(recv_chunk(min(n, MAX_CHUNK)))
      offset = 1_i64
      do while (offset <= n)
        chunk_end = min(n, offset + MAX_CHUNK - 1_i64)
        nchunk = int(chunk_end - offset + 1_i64)
        call MPI_Allreduce(buf(offset:chunk_end), recv_chunk(1:nchunk), nchunk, &
                           MPI_DOUBLE_PRECISION, MPI_SUM, int(ctx%comm), ierr)
        if (ierr /= MPI_SUCCESS) then
          deallocate(recv_chunk)
          call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Allreduce(1d dp) failed")
          return
        end if
        buf(offset:chunk_end) = recv_chunk(1:nchunk)
        offset = chunk_end + 1_i64
      end do
      deallocate(recv_chunk)
    end if
#endif
    call err%clear()
  end subroutine mpi_allreduce_sum_1d_dp

  subroutine mpi_allreduce_sum_2d_dp(ctx, mat, err)
    type(mpi_context_t), intent(in) :: ctx
    real(dp), intent(inout), target :: mat(:,:)
    type(error_t), intent(inout) :: err
#ifdef HAVE_MPI
    integer :: ierr
    integer(i64) :: n
    real(dp), allocatable :: recv(:,:)

    n = size(mat, kind=i64)
    if (ctx%enabled .and. ctx%nprocs > 1_i32 .and. n > 0_i64) then
      allocate(recv(size(mat, 1), size(mat, 2)))
      call MPI_Allreduce(mat, recv, int(n), MPI_DOUBLE_PRECISION, MPI_SUM, int(ctx%comm), ierr)
      if (ierr /= MPI_SUCCESS) then
        deallocate(recv)
        call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Allreduce(2d dp) failed")
        return
      end if
      mat = recv
      deallocate(recv)
    end if
#endif
    call err%clear()
  end subroutine mpi_allreduce_sum_2d_dp

end module librsbint_mpi_context
