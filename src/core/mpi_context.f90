module librsbint_mpi_context
  use librsbint_kinds,  only: dp, i32, i64
  use librsbint_errors, only: error_t, LIBRSBINT_ERR_ALLOC, LIBRSBINT_ERR_INTERNAL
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

  public :: mpi_ctx_init, mpi_ctx_finalize
  public :: mpi_allreduce_sum_scalar_dp, mpi_allreduce_sum_1d_dp, mpi_allreduce_sum_2d_dp
  public :: mpi_allreduce_sum_1d_z, mpi_allreduce_sum_2d_z, mpi_allreduce_sum_1d_i64
  public :: mpi_allreduce_max_i32
  public :: mpi_bcast_1d_dp, mpi_bcast_2d_dp, mpi_bcast_1d_i64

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
    if (ierr /= MPI_SUCCESS) then
      call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Comm_rank failed")
      return
    end if
    call MPI_Comm_size(MPI_COMM_WORLD, np, ierr)
    if (ierr /= MPI_SUCCESS) then
      call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Comm_size failed")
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
      if (ierr /= MPI_SUCCESS) then
        call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Finalized failed")
        return
      end if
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

  subroutine mpi_allreduce_max_i32(ctx, local_val, global_val, err)
    type(mpi_context_t), intent(in) :: ctx
    integer(i32), intent(in)  :: local_val
    integer(i32), intent(out) :: global_val
    type(error_t), intent(inout) :: err
#ifdef HAVE_MPI
    integer :: ierr, lv, gv
    if (ctx%enabled .and. ctx%nprocs > 1_i32) then
      lv = int(local_val)
      call MPI_Allreduce(lv, gv, 1, MPI_INTEGER, MPI_MAX, int(ctx%comm), ierr)
      if (ierr /= MPI_SUCCESS) then
        call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Allreduce(max i32) failed")
        return
      end if
      global_val = int(gv, i32)
    else
      global_val = local_val
    end if
#else
    global_val = local_val
#endif
    call err%clear()
  end subroutine mpi_allreduce_max_i32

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

  subroutine mpi_allreduce_sum_1d_dp(ctx, buf, err)
    type(mpi_context_t), intent(in) :: ctx
    real(dp), intent(inout) :: buf(:)
    type(error_t), intent(inout) :: err
#ifdef HAVE_MPI
    integer :: ierr, nchunk, istat
    integer(i64) :: n, offset, chunk_end
    integer(i64), parameter :: MAX_CHUNK = 16777216_i64 ! 128 MB chunk guard
    real(dp), allocatable :: recv_chunk(:)

    n = size(buf, kind=i64)
    if (ctx%enabled .and. ctx%nprocs > 1_i32 .and. n > 0_i64) then
      allocate(recv_chunk(min(n, MAX_CHUNK)), stat=istat)
      if (istat /= 0) then
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MPI allreduce receive buffer")
        return
      end if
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
    real(dp), intent(inout) :: mat(:,:)
    type(error_t), intent(inout) :: err
#ifdef HAVE_MPI
    integer :: ierr, istat
    integer(i64) :: n, nrows, ncols, j, cols_per_chunk, j1
    integer(i64), parameter :: MAX_CHUNK = 16777216_i64
    real(dp), allocatable :: recv(:,:)

    n = size(mat, kind=i64)
    if (ctx%enabled .and. ctx%nprocs > 1_i32 .and. n > 0_i64) then
      nrows = size(mat, 1, kind=i64)
      ncols = size(mat, 2, kind=i64)
      if (n <= MAX_CHUNK) then
        allocate(recv(nrows, ncols), stat=istat)
        if (istat /= 0) then
          call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MPI allreduce 2D buffer")
          return
        end if
        call MPI_Allreduce(mat, recv, int(n), MPI_DOUBLE_PRECISION, MPI_SUM, int(ctx%comm), ierr)
        if (ierr /= MPI_SUCCESS) then
          deallocate(recv)
          call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Allreduce(2d dp) failed")
          return
        end if
        mat = recv
        deallocate(recv)
      else
        cols_per_chunk = max(1_i64, MAX_CHUNK / max(1_i64, nrows))
        j = 1_i64
        do while (j <= ncols)
          j1 = min(ncols, j + cols_per_chunk - 1_i64)
          allocate(recv(nrows, j1 - j + 1_i64), stat=istat)
          if (istat /= 0) then
            call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MPI allreduce 2D chunk")
            return
          end if
          call MPI_Allreduce(mat(:, j:j1), recv, int(nrows * (j1 - j + 1_i64)), &
                             MPI_DOUBLE_PRECISION, MPI_SUM, int(ctx%comm), ierr)
          if (ierr /= MPI_SUCCESS) then
            deallocate(recv)
            call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Allreduce(2d dp chunk) failed")
            return
          end if
          mat(:, j:j1) = recv
          deallocate(recv)
          j = j1 + 1_i64
        end do
      end if
    end if
#endif
    call err%clear()
  end subroutine mpi_allreduce_sum_2d_dp

  subroutine mpi_bcast_1d_dp(ctx, buf, err)
    type(mpi_context_t), intent(in)    :: ctx
    real(dp),            intent(inout) :: buf(:)
    type(error_t),       intent(inout) :: err
#ifdef HAVE_MPI
    integer :: ierr, nchunk
    integer(i64) :: n, offset, chunk_end
    integer(i64), parameter :: MAX_CHUNK = 16777216_i64

    n = size(buf, kind=i64)
    if (ctx%enabled .and. ctx%nprocs > 1_i32 .and. n > 0_i64) then
      offset = 1_i64
      do while (offset <= n)
        chunk_end = min(n, offset + MAX_CHUNK - 1_i64)
        nchunk = int(chunk_end - offset + 1_i64)
        call MPI_Bcast(buf(offset:chunk_end), nchunk, MPI_DOUBLE_PRECISION, 0, int(ctx%comm), ierr)
        if (ierr /= MPI_SUCCESS) then
          call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Bcast(1d dp) failed")
          return
        end if
        offset = chunk_end + 1_i64
      end do
    end if
#endif
    call err%clear()
  end subroutine mpi_bcast_1d_dp

  subroutine mpi_bcast_2d_dp(ctx, mat, err)
    type(mpi_context_t), intent(in)    :: ctx
    real(dp),            intent(inout) :: mat(:,:)
    type(error_t),       intent(inout) :: err
#ifdef HAVE_MPI
    integer :: ierr
    integer(i64) :: n, nrows, ncols, j, cols_per_chunk, j1
    integer(i64), parameter :: MAX_CHUNK = 16777216_i64

    n = size(mat, kind=i64)
    if (ctx%enabled .and. ctx%nprocs > 1_i32 .and. n > 0_i64) then
      nrows = size(mat, 1, kind=i64)
      ncols = size(mat, 2, kind=i64)
      if (n <= MAX_CHUNK) then
        call MPI_Bcast(mat, int(n), MPI_DOUBLE_PRECISION, 0, int(ctx%comm), ierr)
        if (ierr /= MPI_SUCCESS) then
          call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Bcast(2d dp) failed")
          return
        end if
      else
        cols_per_chunk = max(1_i64, MAX_CHUNK / max(1_i64, nrows))
        j = 1_i64
        do while (j <= ncols)
          j1 = min(ncols, j + cols_per_chunk - 1_i64)
          call MPI_Bcast(mat(:, j:j1), int(nrows * (j1 - j + 1_i64)), &
                         MPI_DOUBLE_PRECISION, 0, int(ctx%comm), ierr)
          if (ierr /= MPI_SUCCESS) then
            call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Bcast(2d dp chunk) failed")
            return
          end if
          j = j1 + 1_i64
        end do
      end if
    end if
#endif
    call err%clear()
  end subroutine mpi_bcast_2d_dp

  subroutine mpi_bcast_1d_i64(ctx, buf, err)
    type(mpi_context_t), intent(in)    :: ctx
    integer(i64),        intent(inout) :: buf(:)
    type(error_t),       intent(inout) :: err
#ifdef HAVE_MPI
    integer :: ierr, nchunk
    integer(i64) :: n, offset, chunk_end
    integer(i64), parameter :: MAX_CHUNK = 16777216_i64

    n = size(buf, kind=i64)
    if (ctx%enabled .and. ctx%nprocs > 1_i32 .and. n > 0_i64) then
      offset = 1_i64
      do while (offset <= n)
        chunk_end = min(n, offset + MAX_CHUNK - 1_i64)
        nchunk = int(chunk_end - offset + 1_i64)
        call MPI_Bcast(buf(offset:chunk_end), nchunk, MPI_INTEGER8, 0, int(ctx%comm), ierr)
        if (ierr /= MPI_SUCCESS) then
          call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Bcast(1d i64) failed")
          return
        end if
        offset = chunk_end + 1_i64
      end do
    end if
#endif
    call err%clear()
  end subroutine mpi_bcast_1d_i64

  subroutine mpi_allreduce_sum_1d_z(ctx, buf, err)
    type(mpi_context_t), intent(in)    :: ctx
    complex(dp),         intent(inout) :: buf(:)
    type(error_t),       intent(inout) :: err
#ifdef HAVE_MPI
    integer :: ierr, nchunk, istat
    integer(i64) :: n, offset, chunk_end
    integer(i64), parameter :: MAX_CHUNK = 8388608_i64
    complex(dp), allocatable :: recv_chunk(:)

    n = size(buf, kind=i64)
    if (ctx%enabled .and. ctx%nprocs > 1_i32 .and. n > 0_i64) then
      allocate(recv_chunk(min(n, MAX_CHUNK)), stat=istat)
      if (istat /= 0) then
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MPI allreduce complex buffer")
        return
      end if
      offset = 1_i64
      do while (offset <= n)
        chunk_end = min(n, offset + MAX_CHUNK - 1_i64)
        nchunk = int(chunk_end - offset + 1_i64)
        call MPI_Allreduce(buf(offset:chunk_end), recv_chunk(1:nchunk), nchunk, &
                           MPI_DOUBLE_COMPLEX, MPI_SUM, int(ctx%comm), ierr)
        if (ierr /= MPI_SUCCESS) then
          deallocate(recv_chunk)
          call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Allreduce(1d z) failed")
          return
        end if
        buf(offset:chunk_end) = recv_chunk(1:nchunk)
        offset = chunk_end + 1_i64
      end do
      deallocate(recv_chunk)
    end if
#endif
    call err%clear()
  end subroutine mpi_allreduce_sum_1d_z

  subroutine mpi_allreduce_sum_2d_z(ctx, mat, err)
    type(mpi_context_t), intent(in)    :: ctx
    complex(dp),         intent(inout) :: mat(:,:)
    type(error_t),       intent(inout) :: err
#ifdef HAVE_MPI
    integer :: ierr, istat
    integer(i64) :: n, nrows, ncols, j, cols_per_chunk, j1
    integer(i64), parameter :: MAX_CHUNK = 8388608_i64
    complex(dp), allocatable :: recv(:,:)

    n = size(mat, kind=i64)
    if (ctx%enabled .and. ctx%nprocs > 1_i32 .and. n > 0_i64) then
      nrows = size(mat, 1, kind=i64)
      ncols = size(mat, 2, kind=i64)
      cols_per_chunk = max(1_i64, MAX_CHUNK / max(1_i64, nrows))
      j = 1_i64
      do while (j <= ncols)
        j1 = min(ncols, j + cols_per_chunk - 1_i64)
        allocate(recv(nrows, j1 - j + 1_i64), stat=istat)
        if (istat /= 0) then
          call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MPI allreduce 2D complex buffer")
          return
        end if
        call MPI_Allreduce(mat(:, j:j1), recv, int(nrows * (j1 - j + 1_i64)), &
                           MPI_DOUBLE_COMPLEX, MPI_SUM, int(ctx%comm), ierr)
        if (ierr /= MPI_SUCCESS) then
          deallocate(recv)
          call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Allreduce(2d z) failed")
          return
        end if
        mat(:, j:j1) = recv
        deallocate(recv)
        j = j1 + 1_i64
      end do
    end if
#endif
    call err%clear()
  end subroutine mpi_allreduce_sum_2d_z

  subroutine mpi_allreduce_sum_1d_i64(ctx, buf, err)
    type(mpi_context_t), intent(in)    :: ctx
    integer(i64),        intent(inout) :: buf(:)
    type(error_t),       intent(inout) :: err
#ifdef HAVE_MPI
    integer :: ierr, nchunk, istat
    integer(i64) :: n, offset, chunk_end
    integer(i64), parameter :: MAX_CHUNK = 16777216_i64
    integer(i64), allocatable :: recv_chunk(:)

    n = size(buf, kind=i64)
    if (ctx%enabled .and. ctx%nprocs > 1_i32 .and. n > 0_i64) then
      allocate(recv_chunk(min(n, MAX_CHUNK)), stat=istat)
      if (istat /= 0) then
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MPI allreduce i64 buffer")
        return
      end if
      offset = 1_i64
      do while (offset <= n)
        chunk_end = min(n, offset + MAX_CHUNK - 1_i64)
        nchunk = int(chunk_end - offset + 1_i64)
        call MPI_Allreduce(buf(offset:chunk_end), recv_chunk(1:nchunk), nchunk, &
                           MPI_INTEGER8, MPI_SUM, int(ctx%comm), ierr)
        if (ierr /= MPI_SUCCESS) then
          deallocate(recv_chunk)
          call err%set(LIBRSBINT_ERR_INTERNAL, "MPI_Allreduce(1d i64) failed")
          return
        end if
        buf(offset:chunk_end) = recv_chunk(1:nchunk)
        offset = chunk_end + 1_i64
      end do
      deallocate(recv_chunk)
    end if
#endif
    call err%clear()
  end subroutine mpi_allreduce_sum_1d_i64

end module librsbint_mpi_context
