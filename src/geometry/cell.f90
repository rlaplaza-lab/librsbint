module librsbint_cell
  use librsbint_kinds,  only: dp, i32, i64
  use librsbint_labels, only: BASIN_NONE
  implicit none
  private

  integer(i32), parameter, public :: OCTREE_MAX_LEVEL = 20_i32

  integer(i32), parameter, public :: CELL_STATE_UNKNOWN   = 0_i32
  integer(i32), parameter, public :: CELL_STATE_INTERIOR  = 1_i32
  integer(i32), parameter, public :: CELL_STATE_EXTERIOR  = 2_i32
  integer(i32), parameter, public :: CELL_STATE_BOUNDARY  = 3_i32
  integer(i32), parameter, public :: CELL_STATE_AMBIGUOUS = 4_i32

  integer(i32), parameter, public :: CELL_KIND_CUBE         = 0_i32
  integer(i32), parameter, public :: CELL_KIND_BETA_SPHERE  = 1_i32
  integer(i32), parameter, public :: CELL_KIND_TAIL_FRUSTUM = 2_i32
  integer(i32), parameter, public :: CELL_KIND_CUBE_EXCISED = 3_i32

  type, public :: octree_cell_t
    integer(i32) :: cell_kind    = CELL_KIND_CUBE
    integer(i32) :: level        = 0_i32
    integer(i32) :: ix           = 0_i32
    integer(i32) :: iy           = 0_i32
    integer(i32) :: iz           = 0_i32
    integer(i64) :: morton_id    = 0_i64
    real(dp)     :: xmin(3)      = 0.0_dp
    real(dp)     :: xmax(3)      = 0.0_dp
    real(dp)     :: side         = 0.0_dp
    real(dp)     :: volume       = 0.0_dp
    integer(i32) :: state        = CELL_STATE_UNKNOWN
    integer(i64) :: basin_id     = BASIN_NONE
    integer(i64) :: component_id = 0_i64
    real(dp)     :: int_est      = 0.0_dp
    real(dp)     :: err_smooth   = 0.0_dp
    real(dp)     :: err_geom     = 0.0_dp
    real(dp)     :: err_est      = 0.0_dp
    logical      :: err_valid    = .false.
    logical      :: has_nucleus  = .false.
    real(dp)     :: nuc_h_target = 0.0_dp
  end type octree_cell_t

  ! Read-only Morton-sorted spatial index of octree leaves for O(log N) interior short-circuiting.
  type, public :: octree_lookup_t
    logical      :: ready       = .false.
    integer(i32) :: ncells      = 0_i32
    real(dp)     :: root_min(3) = 0.0_dp
    real(dp)     :: root_side   = 1.0_dp
    integer(i64), allocatable :: morton_ids(:)
    integer(i32), allocatable :: states(:)
    integer(i64), allocatable :: basin_ids(:)
    real(dp),     allocatable :: xmin(:,:)
    real(dp),     allocatable :: xmax(:,:)
  end type octree_lookup_t

  public :: cell_make, cell_center, morton_encode_level, morton_encode_point
  public :: octree_lookup_build_from_cells, octree_lookup_interior_basin

contains

  pure integer(i64) function split_bits_20(v) result(x)
    integer(i32), intent(in) :: v
    integer(i64) :: n
    integer :: b
    n = iand(int(v, i64), int(z'FFFFF', i64))
    x = 0_i64
    do b = 0, 19
      if (btest(n, b)) x = ibset(x, 3 * b)
    end do
  end function split_bits_20

  ! Normalize (ix, iy, iz) at given level onto the 20-bit finest lattice so Morton codes
  ! sort mixed-level leaves in strict 3D Z-order.
  pure integer(i64) function morton_encode_level(ix, iy, iz, level) result(code)
    integer(i32), intent(in) :: ix, iy, iz, level
    integer(i32) :: shift, fx, fy, fz
    shift = max(0_i32, OCTREE_MAX_LEVEL - level)
    fx = ishft(ix, shift)
    fy = ishft(iy, shift)
    fz = ishft(iz, shift)
    code = ior(ior(split_bits_20(fx), ishft(split_bits_20(fy), 1)), ishft(split_bits_20(fz), 2))
  end function morton_encode_level

  ! Encode a physical point r inside [root_min, root_min + root_side]^3 onto the 20-bit Morton lattice.
  pure integer(i64) function morton_encode_point(r, root_min, root_side) result(code)
    real(dp), intent(in) :: r(3), root_min(3), root_side
    integer(i32), parameter :: MAX_COORD = 1048575_i32  ! 2^20 - 1
    real(dp) :: scale
    integer(i32) :: fx, fy, fz

    scale = real(ishft(1_i64, OCTREE_MAX_LEVEL), dp) / root_side
    fx = min(MAX_COORD, max(0_i32, int(floor((r(1) - root_min(1)) * scale), i32)))
    fy = min(MAX_COORD, max(0_i32, int(floor((r(2) - root_min(2)) * scale), i32)))
    fz = min(MAX_COORD, max(0_i32, int(floor((r(3) - root_min(3)) * scale), i32)))
    code = ior(ior(split_bits_20(fx), ishft(split_bits_20(fy), 1)), ishft(split_bits_20(fz), 2))
  end function morton_encode_point

  pure function cell_make(root_min, root_side, level, ix, iy, iz) result(c)
    real(dp),     intent(in) :: root_min(3), root_side
    integer(i32), intent(in) :: level, ix, iy, iz
    type(octree_cell_t) :: c
    real(dp) :: h

    h = root_side / real(ishft(1_i64, level), dp)
    c%level        = level
    c%ix           = ix
    c%iy           = iy
    c%iz           = iz
    c%morton_id    = morton_encode_level(ix, iy, iz, level)
    c%xmin(1)      = root_min(1) + real(ix, dp) * h
    c%xmin(2)      = root_min(2) + real(iy, dp) * h
    c%xmin(3)      = root_min(3) + real(iz, dp) * h
    c%xmax         = c%xmin + h
    c%side         = h
    c%volume       = h * h * h
    c%state        = CELL_STATE_UNKNOWN
    c%basin_id     = BASIN_NONE
    c%component_id = 0_i64
    c%int_est      = 0.0_dp
    c%err_smooth   = 0.0_dp
    c%err_geom     = 0.0_dp
    c%err_est      = 0.0_dp
    c%err_valid    = .false.
    c%has_nucleus  = .false.
    c%nuc_h_target = 0.0_dp
  end function cell_make

  pure function cell_center(c) result(ctr)
    type(octree_cell_t), intent(in) :: c
    real(dp) :: ctr(3)
    ctr = 0.5_dp * (c%xmin + c%xmax)
  end function cell_center

  ! Build a compact Morton lookup snapshot from a Morton-sorted octree cell array.
  subroutine octree_lookup_build_from_cells(root_min, root_side, ncells, cells, lut)
    real(dp),            intent(in)  :: root_min(3), root_side
    integer(i32),        intent(in)  :: ncells
    type(octree_cell_t), intent(in)  :: cells(:)
    type(octree_lookup_t), intent(out) :: lut
    integer(i32) :: i

    lut%ready     = .false.
    lut%ncells    = ncells
    lut%root_min  = root_min
    lut%root_side = root_side
    if (ncells <= 0_i32 .or. root_side <= 0.0_dp) return

    allocate(lut%morton_ids(ncells), lut%states(ncells), lut%basin_ids(ncells), &
             lut%xmin(3, ncells), lut%xmax(3, ncells))
    do i = 1_i32, ncells
      lut%morton_ids(i) = cells(i)%morton_id
      lut%states(i)     = cells(i)%state
      lut%basin_ids(i)  = cells(i)%basin_id
      lut%xmin(:, i)    = cells(i)%xmin
      lut%xmax(:, i)    = cells(i)%xmax
    end do
    lut%ready = .true.
  end subroutine octree_lookup_build_from_cells

  ! O(log N) query: if r lies strictly inside a certified CELL_STATE_INTERIOR leaf,
  ! returns found = .true. and basin_id = leaf%basin_id. Safe to call from OpenMP threads.
  pure subroutine octree_lookup_interior_basin(lut, r, found, basin_id)
    type(octree_lookup_t), intent(in)  :: lut
    real(dp),              intent(in)  :: r(3)
    logical,               intent(out) :: found
    integer(i64),          intent(out) :: basin_id
    integer(i64) :: m_pt
    integer(i32) :: lo, hi, mid, idx
    real(dp) :: rmax(3)

    found    = .false.
    basin_id = BASIN_NONE
    if (.not. lut%ready .or. lut%ncells <= 0_i32) return

    rmax = lut%root_min + lut%root_side
    if (any(r < lut%root_min) .or. any(r > rmax)) return

    m_pt = morton_encode_point(r, lut%root_min, lut%root_side)

    ! Find largest index idx with morton_ids(idx) <= m_pt
    lo = 1_i32
    hi = lut%ncells
    idx = 0_i32
    do while (lo <= hi)
      mid = (lo + hi) / 2_i32
      if (lut%morton_ids(mid) <= m_pt) then
        idx = mid
        lo  = mid + 1_i32
      else
        hi  = mid - 1_i32
      end if
    end do

    if (idx <= 0_i32) return
    if (lut%states(idx) == CELL_STATE_INTERIOR .and. lut%basin_ids(idx) > 0_i64) then
      if (all(r >= lut%xmin(:, idx)) .and. all(r <= lut%xmax(:, idx))) then
        found    = .true.
        basin_id = lut%basin_ids(idx)
      end if
    end if
  end subroutine octree_lookup_interior_basin

end module librsbint_cell
