module librsbint_labels
  use librsbint_kinds, only: i32, i64
  implicit none
  private

  ! Point classification statuses
  integer(i32), parameter, public :: CLASS_OK        = 0_i32
  integer(i32), parameter, public :: CLASS_OUTSIDE   = 1_i32
  integer(i32), parameter, public :: CLASS_AMBIGUOUS = 2_i32
  integer(i32), parameter, public :: CLASS_INVALID   = 3_i32

  ! Reserved non-positive basin IDs
  integer(i64), parameter, public :: BASIN_NONE      =  0_i64
  integer(i64), parameter, public :: BASIN_OUTSIDE   = -1_i64
  integer(i64), parameter, public :: BASIN_AMBIGUOUS = -2_i64
  integer(i64), parameter, public :: BASIN_INVALID   = -3_i64

  public :: combine_basin_ids, split_combined_basin_id

contains

  ! Deterministic bijective 64-bit pairing for common-refinement intersection of two partitions
  ! Assumes positive 31-bit parent IDs (up to ~2 billion basins per partition)
  pure integer(i64) function combine_basin_ids(id1, id2) result(cid)
    integer(i64), intent(in) :: id1, id2
    if (id1 <= 0_i64 .or. id2 <= 0_i64) then
      cid = BASIN_OUTSIDE
    else
      cid = ior(ishft(id1, 31), id2)
    end if
  end function combine_basin_ids

  pure subroutine split_combined_basin_id(cid, id1, id2)
    integer(i64), intent(in)  :: cid
    integer(i64), intent(out) :: id1, id2
    if (cid <= 0_i64) then
      id1 = BASIN_OUTSIDE
      id2 = BASIN_OUTSIDE
    else
      id1 = ishft(cid, -31)
      id2 = iand(cid, int(z'7FFFFFFF', i64))
    end if
  end subroutine split_combined_basin_id

end module librsbint_labels
