module librsbint_utils
  use librsbint_kinds,  only: dp, i32, i64
  use librsbint_labels, only: CLASS_OK
  implicit none
  private

  interface
    subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
      import :: dp
      character(len=1), intent(in) :: transa, transb
      integer, intent(in) :: m, n, k, lda, ldb, ldc
      real(dp), intent(in) :: alpha, beta
      real(dp), intent(in) :: a(lda, *), b(ldb, *)
      real(dp), intent(inout) :: c(ldc, *)
    end subroutine dgemm

    subroutine dsyrk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc)
      import :: dp
      character(len=1), intent(in) :: uplo, trans
      integer, intent(in) :: n, k, lda, ldc
      real(dp), intent(in) :: alpha, beta
      real(dp), intent(in) :: a(lda, *)
      real(dp), intent(inout) :: c(ldc, *)
    end subroutine dsyrk

    subroutine dsyev(jobz, uplo, n, a, lda, w, work, lwork, info)
      import :: dp
      character(len=1), intent(in) :: jobz, uplo
      integer, intent(in) :: n, lda, lwork
      integer, intent(out) :: info
      real(dp), intent(inout) :: a(lda, *)
      real(dp), intent(out) :: w(*), work(*)
    end subroutine dsyev

    subroutine dgemv(trans, m, n, alpha, a, lda, x, incx, beta, y, incy)
      import :: dp
      character(len=1), intent(in) :: trans
      integer, intent(in) :: m, n, lda, incx, incy
      real(dp), intent(in) :: alpha, beta
      real(dp), intent(in) :: a(lda, *), x(*)
      real(dp), intent(inout) :: y(*)
    end subroutine dgemv

    subroutine dgeqp3(m, n, a, lda, jpvt, tau, work, lwork, info)
      import :: dp
      integer, intent(in) :: m, n, lda, lwork
      integer, intent(inout) :: jpvt(*)
      integer, intent(out) :: info
      real(dp), intent(inout) :: a(lda, *)
      real(dp), intent(out) :: tau(*), work(*)
    end subroutine dgeqp3

    subroutine dorgqr(m, n, k, a, lda, tau, work, lwork, info)
      import :: dp
      integer, intent(in) :: m, n, k, lda, lwork
      integer, intent(out) :: info
      real(dp), intent(inout) :: a(lda, *)
      real(dp), intent(in) :: tau(*)
      real(dp), intent(out) :: work(*)
    end subroutine dorgqr

    subroutine dgesvd(jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, info)
      import :: dp
      character(len=1), intent(in) :: jobu, jobvt
      integer, intent(in) :: m, n, lda, ldu, ldvt, lwork
      integer, intent(out) :: info
      real(dp), intent(inout) :: a(lda, *)
      real(dp), intent(out) :: s(*), u(ldu, *), vt(ldvt, *), work(*)
    end subroutine dgesvd

    subroutine dgels(trans, m, n, nrhs, a, lda, b, ldb, work, lwork, info)
      import :: dp
      character(len=1), intent(in) :: trans
      integer, intent(in) :: m, n, nrhs, lda, ldb, lwork
      integer, intent(out) :: info
      real(dp), intent(inout) :: a(lda, *), b(ldb, *)
      real(dp), intent(out) :: work(*)
    end subroutine dgels

    subroutine dpotrf(uplo, n, a, lda, info)
      import :: dp
      character(len=1), intent(in) :: uplo
      integer, intent(in) :: n, lda
      integer, intent(out) :: info
      real(dp), intent(inout) :: a(lda, *)
    end subroutine dpotrf

    subroutine dpotrs(uplo, n, nrhs, a, lda, b, ldb, info)
      import :: dp
      character(len=1), intent(in) :: uplo
      integer, intent(in) :: n, nrhs, lda, ldb
      integer, intent(out) :: info
      real(dp), intent(in) :: a(lda, *)
      real(dp), intent(inout) :: b(ldb, *)
    end subroutine dpotrs

    subroutine zgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
      import :: dp
      character(len=1), intent(in) :: transa, transb
      integer, intent(in) :: m, n, k, lda, ldb, ldc
      complex(dp), intent(in) :: alpha, beta
      complex(dp), intent(in) :: a(lda, *), b(ldb, *)
      complex(dp), intent(inout) :: c(ldc, *)
    end subroutine zgemm

    subroutine zherk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc)
      import :: dp
      character(len=1), intent(in) :: uplo, trans
      integer, intent(in) :: n, k, lda, ldc
      real(dp), intent(in) :: alpha, beta
      complex(dp), intent(in) :: a(lda, *)
      complex(dp), intent(inout) :: c(ldc, *)
    end subroutine zherk
  end interface

  public :: dgemm, dsyrk, dsyev, dgemv, dgeqp3, dorgqr, dgesvd, dgels, dpotrf, dpotrs, zgemm, zherk
  public :: find_basin_slot, build_point_slot_map, collect_unique_basins
  public :: sort_indices_by_dp, sort_i64_asc, grow_i32

contains

  ! Binary search for bid in sorted ascending uniq_ids(1:nb); returns 0 if absent.
  pure integer(i32) function find_basin_slot(nb, uniq_ids, bid) result(slot)
    integer(i32), intent(in) :: nb
    integer(i64), intent(in) :: uniq_ids(:), bid
    integer(i32) :: lo, hi, mid

    slot = 0_i32
    lo = 1_i32
    hi = nb
    do while (lo <= hi)
      mid = (lo + hi) / 2_i32
      if (uniq_ids(mid) == bid) then
        slot = mid
        return
      else if (uniq_ids(mid) < bid) then
        lo = mid + 1_i32
      else
        hi = mid - 1_i32
      end if
    end do
  end function find_basin_slot

  ! Build point-to-basin slot lookup table slot_of_pt(1:nq) in parallel.
  subroutine build_point_slot_map(nq, basin_id, status, nb, uniq_ids, slot_of_pt)
    integer(i64), intent(in)  :: nq
    integer(i64), intent(in)  :: basin_id(:)
    integer(i32), intent(in)  :: status(:)
    integer(i32), intent(in)  :: nb
    integer(i64), intent(in)  :: uniq_ids(:)
    integer(i32), intent(out) :: slot_of_pt(:)
    integer(i64) :: q

    !$omp parallel do default(none) shared(nq, basin_id, status, nb, uniq_ids, slot_of_pt) private(q)
    do q = 1_i64, nq
      if (status(q) == CLASS_OK .and. basin_id(q) > 0_i64) then
        slot_of_pt(q) = find_basin_slot(nb, uniq_ids, basin_id(q))
      else
        slot_of_pt(q) = 0_i32
      end if
    end do
    !$omp end parallel do
  end subroutine build_point_slot_map

  ! In-place O(N log N) heapsort of index array idx(:) ordered by vals(idx(:)).
  pure subroutine sort_indices_by_dp(idx, vals, descending)
    integer(i32), intent(inout) :: idx(:)
    real(dp),     intent(in)    :: vals(:)
    logical,      intent(in), optional :: descending
    integer(i32) :: n, i, tmp
    logical :: desc

    desc = .false.
    if (present(descending)) desc = descending
    n = size(idx, kind=i32)
    if (n <= 1_i32) return

    do i = n / 2_i32, 1_i32, -1_i32
      call sift_idx_dp(idx, vals, i, n, desc)
    end do
    do i = n, 2_i32, -1_i32
      tmp = idx(1); idx(1) = idx(i); idx(i) = tmp
      call sift_idx_dp(idx, vals, 1_i32, i - 1_i32, desc)
    end do
  end subroutine sort_indices_by_dp

  pure subroutine sift_idx_dp(idx, vals, s, e, desc)
    integer(i32), intent(inout) :: idx(:)
    real(dp),     intent(in)    :: vals(:)
    integer(i32), intent(in)    :: s, e
    logical,      intent(in)    :: desc
    integer(i32) :: root, child, sw, tmp

    root = s
    do while (2_i32 * root <= e)
      child = 2_i32 * root
      sw    = root
      if (desc) then
        if (vals(idx(sw)) > vals(idx(child))) sw = child
        if (child + 1_i32 <= e) then
          if (vals(idx(sw)) > vals(idx(child + 1_i32))) sw = child + 1_i32
        end if
      else
        if (vals(idx(sw)) < vals(idx(child))) sw = child
        if (child + 1_i32 <= e) then
          if (vals(idx(sw)) < vals(idx(child + 1_i32))) sw = child + 1_i32
        end if
      end if
      if (sw == root) exit
      tmp = idx(root); idx(root) = idx(sw); idx(sw) = tmp
      root = sw
    end do
  end subroutine sift_idx_dp

  ! In-place O(N log N) heapsort of integer(i64) array arr(1:n) ascending.
  pure subroutine sort_i64_asc(arr, n)
    integer(i64), intent(inout) :: arr(:)
    integer(i32), intent(in)    :: n
    integer(i32) :: i
    integer(i64) :: tmp

    if (n <= 1_i32) return
    do i = n / 2_i32, 1_i32, -1_i32
      call sift_i64(arr, i, n)
    end do
    do i = n, 2_i32, -1_i32
      tmp = arr(1); arr(1) = arr(i); arr(i) = tmp
      call sift_i64(arr, 1_i32, i - 1_i32)
    end do
  end subroutine sort_i64_asc

  pure subroutine sift_i64(arr, s, e)
    integer(i64), intent(inout) :: arr(:)
    integer(i32), intent(in)    :: s, e
    integer(i32) :: root, child, sw
    integer(i64) :: tmp

    root = s
    do while (2_i32 * root <= e)
      child = 2_i32 * root
      sw    = root
      if (arr(sw) < arr(child)) sw = child
      if (child + 1_i32 <= e) then
        if (arr(sw) < arr(child + 1_i32)) sw = child + 1_i32
      end if
      if (sw == root) exit
      tmp = arr(root); arr(root) = arr(sw); arr(sw) = tmp
      root = sw
    end do
  end subroutine sift_i64

  subroutine grow_i32(arr, old_n, new_n)
    integer(i32), allocatable, intent(inout) :: arr(:)
    integer(i32), intent(in) :: old_n, new_n
    integer(i32), allocatable :: tmp(:)
    allocate(tmp(new_n))
    tmp(1:old_n) = arr(1:old_n)
    call move_alloc(tmp, arr)
  end subroutine grow_i32

  ! Collect sorted unique positive basin IDs from (basin_id, status) arrays.
  subroutine collect_unique_basins(nq, basin_id, status, nb, uniq_ids)
    integer(i64), intent(in) :: nq
    integer(i64), intent(in) :: basin_id(:)
    integer(i32), intent(in) :: status(:)
    integer(i32), intent(out) :: nb
    integer(i64), allocatable, intent(out) :: uniq_ids(:)

    integer(i64), allocatable :: buf(:), tmp(:)
    integer(i64) :: q, bid, last_id
    integer(i32) :: cap, n_seen, lo, hi, mid, j

    nb = 0_i32
    cap = 64_i32
    allocate(buf(cap))
    n_seen = 0_i32
    last_id = -1_i64

    do q = 1_i64, nq
      if (status(q) /= CLASS_OK) cycle
      bid = basin_id(q)
      if (bid <= 0_i64 .or. bid == last_id) cycle
      last_id = bid

      ! Binary search in sorted buf(1:n_seen)
      lo = 1_i32; hi = n_seen
      do while (lo <= hi)
        mid = (lo + hi) / 2_i32
        if (buf(mid) == bid) then
          lo = -1_i32; exit
        else if (buf(mid) < bid) then
          lo = mid + 1_i32
        else
          hi = mid - 1_i32
        end if
      end do
      if (lo < 0_i32) cycle

      if (n_seen == cap) then
        allocate(tmp(2_i32 * cap))
        tmp(1:n_seen) = buf(1:n_seen)
        call move_alloc(tmp, buf)
        cap = 2_i32 * cap
      end if
      do j = n_seen, lo, -1_i32
        buf(j + 1_i32) = buf(j)
      end do
      buf(lo) = bid
      n_seen = n_seen + 1_i32
    end do

    nb = n_seen
    allocate(uniq_ids(max(1_i32, nb)))
    if (nb > 0_i32) uniq_ids(1:nb) = buf(1:nb)
    deallocate(buf)
  end subroutine collect_unique_basins

end module librsbint_utils
