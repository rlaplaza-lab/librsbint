module librsbint_classifier
  use librsbint_kinds,         only: dp, i32, i64
  use librsbint_errors,        only: error_t, LIBRSBINT_ERR_INVALID_ARG
  use librsbint_labels,        only: CLASS_OK, CLASS_OUTSIDE, CLASS_AMBIGUOUS, CLASS_INVALID, &
                                     BASIN_OUTSIDE, BASIN_AMBIGUOUS, BASIN_INVALID, combine_basin_ids
  use librsbint_partition,     only: partition_t, PART_KIND_QTAIM, PART_KIND_ELF, &
                                     PART_KIND_GRADIENT_FIELD, PART_KIND_IMPLICIT, PART_KIND_BOOLEAN, &
                                     BOOL_INTERSECTION, BOOL_UNION, BOOL_DIFFERENCE, &
                                     BOOL_COMMON_REFINEMENT, implicit_signed_distance
  use librsbint_gradient_flow, only: trace_gradient_ascent
  implicit none
  private

  public :: classify_point, classify_points_batch

contains

  recursive subroutine classify_point(part, r, basin_id, confidence, status, err)
    type(partition_t), intent(in)  :: part
    real(dp),          intent(in)  :: r(3)
    integer(i64),      intent(out) :: basin_id
    real(dp),          intent(out) :: confidence
    integer(i32),      intent(out) :: status
    type(error_t),     intent(inout) :: err

    real(dp) :: sdf, c1, c2
    integer(i64) :: b1, b2
    integer(i32) :: s1, s2

    basin_id   = BASIN_INVALID
    confidence = 0.0_dp
    status     = CLASS_INVALID

    select case (part%kind)
    case (PART_KIND_IMPLICIT)
      sdf = implicit_signed_distance(part, r)
      if (sdf <= 0.0_dp) then
        basin_id   = part%implicit_basin_id
        status     = CLASS_OK
        confidence = 1.0_dp
      else
        basin_id   = BASIN_OUTSIDE
        status     = CLASS_OUTSIDE
        confidence = 1.0_dp
      end if
      call err%clear()

    case (PART_KIND_QTAIM, PART_KIND_ELF, PART_KIND_GRADIENT_FIELD)
      call trace_gradient_ascent(part, r, basin_id, confidence, status, err)

    case (PART_KIND_BOOLEAN)
      if (.not. associated(part%parent1) .or. .not. associated(part%parent2)) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Boolean partition missing parent pointers")
        return
      end if
      call classify_point(part%parent1, r, b1, c1, s1, err)
      if (.not. err%is_ok()) return
      call classify_point(part%parent2, r, b2, c2, s2, err)
      if (.not. err%is_ok()) return

      if (s1 == CLASS_INVALID .or. s2 == CLASS_INVALID) then
        basin_id = BASIN_INVALID; status = CLASS_INVALID; confidence = 0.0_dp
        return
      end if
      if (s1 == CLASS_AMBIGUOUS .or. s2 == CLASS_AMBIGUOUS) then
        basin_id = BASIN_AMBIGUOUS; status = CLASS_AMBIGUOUS; confidence = 0.0_dp
        return
      end if

      select case (part%bool_op)
      case (BOOL_INTERSECTION)
        if (s1 == CLASS_OK .and. s2 == CLASS_OK .and. b1 > 0_i64 .and. b2 > 0_i64) then
          basin_id   = 1_i64
          status     = CLASS_OK
          confidence = min(c1, c2)
        else
          basin_id   = BASIN_OUTSIDE
          status     = CLASS_OUTSIDE
          confidence = 1.0_dp
        end if

      case (BOOL_UNION)
        if (s1 == CLASS_OK .and. b1 > 0_i64) then
          basin_id = 1_i64; status = CLASS_OK; confidence = c1
        else if (s2 == CLASS_OK .and. b2 > 0_i64) then
          basin_id = 1_i64; status = CLASS_OK; confidence = c2
        else
          basin_id = BASIN_OUTSIDE; status = CLASS_OUTSIDE; confidence = 1.0_dp
        end if

      case (BOOL_DIFFERENCE)
        if (s1 == CLASS_OK .and. b1 > 0_i64 .and. .not. (s2 == CLASS_OK .and. b2 > 0_i64)) then
          basin_id = b1; status = CLASS_OK; confidence = min(c1, c2)
        else
          basin_id = BASIN_OUTSIDE; status = CLASS_OUTSIDE; confidence = 1.0_dp
        end if

      case (BOOL_COMMON_REFINEMENT)
        if (s1 == CLASS_OK .and. s2 == CLASS_OK .and. b1 > 0_i64 .and. b2 > 0_i64) then
          basin_id   = combine_basin_ids(b1, b2)
          status     = CLASS_OK
          confidence = min(c1, c2)
        else
          basin_id   = BASIN_OUTSIDE
          status     = CLASS_OUTSIDE
          confidence = 1.0_dp
        end if

      case default
        basin_id   = BASIN_INVALID
        status     = CLASS_INVALID
        confidence = 0.0_dp
      end select

    case default
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unsupported partition kind in classify_point")
    end select
  end subroutine classify_point

  subroutine classify_points_batch(part, pts, basin_ids, confidences, statuses, err)
    type(partition_t), intent(in)  :: part
    real(dp),          intent(in)  :: pts(:,:)
    integer(i64),      intent(out) :: basin_ids(:)
    real(dp),          intent(out) :: confidences(:)
    integer(i32),      intent(out) :: statuses(:)
    type(error_t),     intent(inout) :: err

    integer(i32) :: npts, q
    type(error_t) :: local_err
    logical :: any_err

    npts = size(pts, 2, kind=i32)
    any_err = .false.
    call err%clear()

    !$omp parallel default(none) shared(part, pts, basin_ids, confidences, statuses, npts, any_err) &
    !$omp private(q, local_err)
    call local_err%clear()
    !$omp do schedule(dynamic, 16)
    do q = 1_i32, npts
      call classify_point(part, pts(:, q), basin_ids(q), confidences(q), statuses(q), local_err)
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
