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

  type, public :: octree_cell_t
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

  public :: cell_make, cell_center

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

end module librsbint_cell
