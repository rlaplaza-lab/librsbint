module librsbint_classifier
  use librsbint_kinds,         only: dp, i32, i64
  use librsbint_errors,        only: error_t, LIBRSBINT_ERR_INVALID_ARG
  use librsbint_labels,        only: CLASS_OK, CLASS_OUTSIDE, CLASS_AMBIGUOUS, CLASS_INVALID, &
                                     BASIN_OUTSIDE, BASIN_AMBIGUOUS, BASIN_INVALID, combine_basin_ids
  use librsbint_partition,     only: partition_t, PART_KIND_QTAIM, PART_KIND_ELF, &
                                     PART_KIND_GRADIENT_FIELD, PART_KIND_IMPLICIT, PART_KIND_BOOLEAN, &
                                     BOOL_INTERSECTION, BOOL_UNION, BOOL_DIFFERENCE, &
                                     BOOL_COMMON_REFINEMENT, implicit_signed_distance
  use librsbint_cell,          only: octree_lookup_t
  use librsbint_gradient_flow, only: trace_gradient_ascent_batch
  implicit none
  private

  public :: classify_point, classify_points_batch, classify_points_cell_batch

contains

  subroutine classify_point(part, r, basin_id, confidence, status, err)
    type(partition_t), intent(in)  :: part
    real(dp),          intent(in)  :: r(3)
    integer(i64),      intent(out) :: basin_id
    real(dp),          intent(out) :: confidence
    integer(i32),      intent(out) :: status
    type(error_t),     intent(inout) :: err

    real(dp)     :: pts(3, 1), confs(1)
    integer(i64) :: bids(1)
    integer(i32) :: sts(1)

    pts(:, 1) = r
    call classify_points_cell_batch(part, pts, bids, confs, sts, err)
    basin_id   = bids(1)
    confidence = confs(1)
    status     = sts(1)
  end subroutine classify_point

  ! Single-thread vectorized point-batch classifier (safe to call from inside OpenMP cell loops).
  recursive subroutine classify_points_cell_batch(part, pts, basin_ids, confidences, statuses, err, lut)
    type(partition_t),     intent(in)    :: part
    real(dp),              intent(in)    :: pts(:,:)
    integer(i64),          intent(out)   :: basin_ids(:)
    real(dp),              intent(out)   :: confidences(:)
    integer(i32),          intent(out)   :: statuses(:)
    type(error_t),         intent(inout) :: err
    type(octree_lookup_t), intent(in), optional :: lut

    integer(i32) :: npts, q
    real(dp) :: sdf
    integer(i64), allocatable :: b1(:), b2(:)
    real(dp),     allocatable :: c1(:), c2(:)
    integer(i32), allocatable :: s1(:), s2(:)

    npts = size(pts, 2, kind=i32)
    if (npts <= 0_i32) then
      call err%clear(); return
    end if
    basin_ids(1:npts)   = BASIN_INVALID
    confidences(1:npts) = 0.0_dp
    statuses(1:npts)    = CLASS_INVALID

    select case (part%kind)
    case (PART_KIND_IMPLICIT)
      do q = 1_i32, npts
        sdf = implicit_signed_distance(part, pts(:, q))
        if (sdf <= 0.0_dp) then
          basin_ids(q) = part%implicit_basin_id; statuses(q) = CLASS_OK; confidences(q) = 1.0_dp
        else
          basin_ids(q) = BASIN_OUTSIDE; statuses(q) = CLASS_OUTSIDE; confidences(q) = 1.0_dp
        end if
      end do
      call err%clear()

    case (PART_KIND_QTAIM, PART_KIND_ELF, PART_KIND_GRADIENT_FIELD)
      call trace_gradient_ascent_batch(part, pts, npts, basin_ids, confidences, statuses, err, lut=lut)

    case (PART_KIND_BOOLEAN)
      if (.not. associated(part%parent1) .or. .not. associated(part%parent2)) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Boolean partition missing parent pointers")
        return
      end if
      allocate(b1(npts), b2(npts), c1(npts), c2(npts), s1(npts), s2(npts))
      call classify_points_cell_batch(part%parent1, pts, b1, c1, s1, err)
      if (.not. err%is_ok()) then; deallocate(b1, b2, c1, c2, s1, s2); return; end if
      call classify_points_cell_batch(part%parent2, pts, b2, c2, s2, err)
      if (.not. err%is_ok()) then; deallocate(b1, b2, c1, c2, s1, s2); return; end if

      do q = 1_i32, npts
        if (s1(q) == CLASS_INVALID .or. s2(q) == CLASS_INVALID) then
          basin_ids(q) = BASIN_INVALID; statuses(q) = CLASS_INVALID; confidences(q) = 0.0_dp
        else if (s1(q) == CLASS_AMBIGUOUS .or. s2(q) == CLASS_AMBIGUOUS) then
          basin_ids(q) = BASIN_AMBIGUOUS; statuses(q) = CLASS_AMBIGUOUS; confidences(q) = 0.0_dp
        else
          select case (part%bool_op)
          case (BOOL_INTERSECTION)
            if (s1(q) == CLASS_OK .and. s2(q) == CLASS_OK .and. b1(q) > 0_i64 .and. b2(q) > 0_i64) then
              basin_ids(q) = 1_i64; statuses(q) = CLASS_OK; confidences(q) = min(c1(q), c2(q))
            else
              basin_ids(q) = BASIN_OUTSIDE; statuses(q) = CLASS_OUTSIDE; confidences(q) = 1.0_dp
            end if
          case (BOOL_UNION)
            if (s1(q) == CLASS_OK .and. b1(q) > 0_i64) then
              basin_ids(q) = 1_i64; statuses(q) = CLASS_OK; confidences(q) = c1(q)
            else if (s2(q) == CLASS_OK .and. b2(q) > 0_i64) then
              basin_ids(q) = 1_i64; statuses(q) = CLASS_OK; confidences(q) = c2(q)
            else
              basin_ids(q) = BASIN_OUTSIDE; statuses(q) = CLASS_OUTSIDE; confidences(q) = 1.0_dp
            end if
          case (BOOL_DIFFERENCE)
            if (s1(q) == CLASS_OK .and. b1(q) > 0_i64 .and. .not. (s2(q) == CLASS_OK .and. b2(q) > 0_i64)) then
              basin_ids(q) = b1(q); statuses(q) = CLASS_OK; confidences(q) = min(c1(q), c2(q))
            else
              basin_ids(q) = BASIN_OUTSIDE; statuses(q) = CLASS_OUTSIDE; confidences(q) = 1.0_dp
            end if
          case (BOOL_COMMON_REFINEMENT)
            if (s1(q) == CLASS_OK .and. s2(q) == CLASS_OK .and. b1(q) > 0_i64 .and. b2(q) > 0_i64) then
              basin_ids(q) = combine_basin_ids(b1(q), b2(q))
              statuses(q) = CLASS_OK; confidences(q) = min(c1(q), c2(q))
            else
              basin_ids(q) = BASIN_OUTSIDE; statuses(q) = CLASS_OUTSIDE; confidences(q) = 1.0_dp
            end if
          case default
            basin_ids(q) = BASIN_INVALID; statuses(q) = CLASS_INVALID; confidences(q) = 0.0_dp
          end select
        end if
      end do
      deallocate(b1, b2, c1, c2, s1, s2)
      call err%clear()

    case default
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unsupported partition kind in classify_points_cell_batch")
    end select
  end subroutine classify_points_cell_batch

  subroutine classify_points_batch(part, pts, basin_ids, confidences, statuses, err, lut)
    type(partition_t),     intent(in)    :: part
    real(dp),              intent(in)    :: pts(:,:)
    integer(i64),          intent(out)   :: basin_ids(:)
    real(dp),              intent(out)   :: confidences(:)
    integer(i32),          intent(out)   :: statuses(:)
    type(error_t),         intent(inout) :: err
    type(octree_lookup_t), intent(in), optional :: lut

    integer(i32), parameter :: CHUNK = 32_i32
    integer(i32) :: npts, nchunks, ic, q0, q1
    type(error_t) :: local_err
    logical :: any_err, has_lut

    npts = size(pts, 2, kind=i32)
    any_err = .false.
    has_lut = present(lut)
    call err%clear()
    if (npts <= 0_i32) return

    nchunks = (npts + CHUNK - 1_i32) / CHUNK

    !$omp parallel default(none) &
    !$omp shared(part, pts, basin_ids, confidences, statuses, npts, nchunks, any_err, lut, has_lut) &
    !$omp private(ic, q0, q1, local_err)
    call local_err%clear()
    !$omp do schedule(dynamic, 1)
    do ic = 1_i32, nchunks
      q0 = (ic - 1_i32) * CHUNK + 1_i32
      q1 = min(npts, q0 + CHUNK - 1_i32)
      if (has_lut) then
        call classify_points_cell_batch(part, pts(:, q0:q1), basin_ids(q0:q1), &
                                        confidences(q0:q1), statuses(q0:q1), local_err, lut=lut)
      else
        call classify_points_cell_batch(part, pts(:, q0:q1), basin_ids(q0:q1), &
                                        confidences(q0:q1), statuses(q0:q1), local_err)
      end if
      if (.not. local_err%is_ok()) then
        !$omp atomic write
        any_err = .true.
      end if
    end do
    !$omp end do
    !$omp end parallel

    if (any_err) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Error encountered during parallel point classification")
    end if
  end subroutine classify_points_batch

end module librsbint_classifier
