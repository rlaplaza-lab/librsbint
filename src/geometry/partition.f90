module librsbint_partition
  use librsbint_kinds,      only: dp, i32, i64
  use librsbint_errors,     only: error_t, LIBRSBINT_ERR_INVALID_ARG
  use librsbint_field_api,  only: field_t
  use librsbint_provenance, only: fnv1a_hash_dp, fnv1a_hash_i64
  implicit none
  private

  integer(i32), parameter, public :: PART_KIND_NONE           = 0_i32
  integer(i32), parameter, public :: PART_KIND_QTAIM          = 1_i32
  integer(i32), parameter, public :: PART_KIND_ELF            = 2_i32
  integer(i32), parameter, public :: PART_KIND_IMPLICIT       = 3_i32
  integer(i32), parameter, public :: PART_KIND_BOOLEAN        = 4_i32
  integer(i32), parameter, public :: PART_KIND_GRADIENT_FIELD = 5_i32

  ! Analytic implicit domain kinds (Section 13.2)
  integer(i32), parameter, public :: IMPLICIT_SPHERE      = 1_i32
  integer(i32), parameter, public :: IMPLICIT_ELLIPSOID   = 2_i32
  integer(i32), parameter, public :: IMPLICIT_CUBE        = 3_i32
  integer(i32), parameter, public :: IMPLICIT_TORUS       = 4_i32
  integer(i32), parameter, public :: IMPLICIT_TWO_SPHERES = 5_i32
  integer(i32), parameter, public :: IMPLICIT_DUMBBELL    = 6_i32
  integer(i32), parameter, public :: IMPLICIT_HALFSPACE   = 7_i32

  ! Boolean combination operations
  integer(i32), parameter, public :: BOOL_INTERSECTION      = 1_i32
  integer(i32), parameter, public :: BOOL_UNION             = 2_i32
  integer(i32), parameter, public :: BOOL_DIFFERENCE        = 3_i32
  integer(i32), parameter, public :: BOOL_COMMON_REFINEMENT = 4_i32

  type, public :: basin_t
    integer(i64) :: id              = 0_i64
    integer(i32) :: attractor_id    = 0_i32
    integer(i64) :: component_id    = 0_i64
    real(dp)     :: attractor_pos(3)= 0.0_dp
    real(dp)     :: attractor_val   = 0.0_dp
    real(dp)     :: hess_eigs(3)    = 0.0_dp
    real(dp)     :: bbox_min(3)     = 0.0_dp
    real(dp)     :: bbox_max(3)     = 0.0_dp
    logical      :: is_nuclear      = .false.
    integer(i32) :: nucleus_idx     = 0_i32
  end type basin_t

  type, public :: partition_t
    integer(i32) :: kind            = PART_KIND_NONE
    integer(i32) :: implicit_kind   = 0_i32
    integer(i32) :: bool_op         = 0_i32
    logical      :: exhaustive      = .false.
    logical      :: disjoint        = .true.
    logical      :: periodic        = .false.
    real(dp)     :: bbox_min(3)     = -10.0_dp
    real(dp)     :: bbox_max(3)     =  10.0_dp
    integer(i64) :: partition_hash  = 0_i64

    ! Gradient-flow controls & discovered basins/attractors
    type(field_t), pointer :: field => null()
    integer(i32) :: nbasins = 0_i32
    type(basin_t), allocatable :: basins(:)
    real(dp)     :: capture_radius  = 0.08_dp
    real(dp)     :: grad_tol        = 1.0e-10_dp
    real(dp)     :: step_max        = 0.20_dp
    real(dp)     :: step_min        = 1.0e-5_dp
    integer(i32) :: max_steps       = 2500_i32
    real(dp)     :: min_field_val   = 1.0e-12_dp

    ! Analytic implicit domain parameters
    real(dp) :: center1(3)   = 0.0_dp
    real(dp) :: center2(3)   = 0.0_dp
    real(dp) :: radii(3)     = 1.0_dp   ! sphere: (R,0,0); ellipsoid: (a,b,c); cube: half-widths; torus: (R_maj, r_min, 0)
    real(dp) :: normal(3)    = [0.0_dp, 0.0_dp, 1.0_dp]
    real(dp) :: plane_offset = 0.0_dp
    real(dp) :: neck_radius  = 0.2_dp
    integer(i64) :: implicit_basin_id = 1_i64

    ! Boolean parent partitions (non-owning pointers)
    type(partition_t), pointer :: parent1 => null()
    type(partition_t), pointer :: parent2 => null()
  end type partition_t

  public :: partition_make_implicit, partition_make_boolean, partition_update_hash
  public :: implicit_signed_distance, implicit_is_lipschitz_unit

contains

  subroutine partition_update_hash(part)
    type(partition_t), intent(inout) :: part
    integer(i64) :: h
    h = fnv1a_hash_i64([int(part%kind, i64), int(part%implicit_kind, i64), &
                        int(part%bool_op, i64), int(part%nbasins, i64)])
    h = fnv1a_hash_dp([part%bbox_min, part%bbox_max, part%center1, part%center2, part%radii], h)
    part%partition_hash = h
  end subroutine partition_update_hash

  subroutine partition_make_implicit(implicit_kind, bbox_min, bbox_max, center1, radii, &
                                     part, err, center2, normal, plane_offset, neck_radius, basin_id)
    integer(i32), intent(in) :: implicit_kind
    real(dp),     intent(in) :: bbox_min(3), bbox_max(3), center1(3), radii(3)
    type(partition_t), intent(out) :: part
    type(error_t), intent(inout) :: err
    real(dp),     intent(in), optional :: center2(3), normal(3), plane_offset, neck_radius
    integer(i64), intent(in), optional :: basin_id
    real(dp) :: nrm

    if (implicit_kind < IMPLICIT_SPHERE .or. implicit_kind > IMPLICIT_HALFSPACE) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid implicit domain kind")
      return
    end if

    part%kind          = PART_KIND_IMPLICIT
    part%implicit_kind = implicit_kind
    part%exhaustive    = .false.
    part%disjoint      = .true.
    part%periodic      = .false.
    part%bbox_min      = bbox_min
    part%bbox_max      = bbox_max
    part%center1       = center1
    part%radii         = radii
    if (present(center2))      part%center2      = center2
    if (present(plane_offset)) part%plane_offset = plane_offset
    if (present(neck_radius))  part%neck_radius  = neck_radius
    if (present(basin_id))     part%implicit_basin_id = basin_id
    if (present(normal)) then
      nrm = sqrt(sum(normal * normal))
      if (nrm <= 0.0_dp) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Zero normal vector for halfspace")
        return
      end if
      part%normal = normal / nrm
    end if

    part%nbasins = 1_i32
    allocate(part%basins(1))
    part%basins(1)%id            = part%implicit_basin_id
    part%basins(1)%attractor_id  = 1_i32
    part%basins(1)%attractor_pos = center1
    part%basins(1)%bbox_min      = bbox_min
    part%basins(1)%bbox_max      = bbox_max

    call partition_update_hash(part)
    call err%clear()
  end subroutine partition_make_implicit

  subroutine partition_make_boolean(bool_op, p1, p2, part, err)
    integer(i32), intent(in) :: bool_op
    type(partition_t), target, intent(in) :: p1, p2
    type(partition_t), intent(out) :: part
    type(error_t), intent(inout) :: err

    if (bool_op < BOOL_INTERSECTION .or. bool_op > BOOL_COMMON_REFINEMENT) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid boolean operation")
      return
    end if

    part%kind       = PART_KIND_BOOLEAN
    part%bool_op    = bool_op
    part%parent1    => p1
    part%parent2    => p2
    part%bbox_min   = min(p1%bbox_min, p2%bbox_min)
    part%bbox_max   = max(p1%bbox_max, p2%bbox_max)
    part%disjoint   = .true.
    part%exhaustive = (bool_op == BOOL_COMMON_REFINEMENT .and. p1%exhaustive .and. p2%exhaustive)
    part%periodic   = .false.
    part%nbasins    = 0_i32

    call partition_update_hash(part)
    part%partition_hash = fnv1a_hash_i64([part%partition_hash, p1%partition_hash, p2%partition_hash])
    call err%clear()
  end subroutine partition_make_boolean

  ! Exact signed distance (or negative-inside level set) for analytic implicit domains.
  ! Convention: sdf <= 0 => INSIDE domain; sdf > 0 => OUTSIDE.
  pure real(dp) function implicit_signed_distance(part, r) result(sdf)
    type(partition_t), intent(in) :: part
    real(dp), intent(in) :: r(3)
    real(dp) :: d1(3), d2(3), q(3), rho_xy, r1, r2, s_cyl, z_min, z_max, u, v, d_axis

    select case (part%implicit_kind)
    case (IMPLICIT_SPHERE)
      d1 = r - part%center1
      sdf = sqrt(d1(1)**2 + d1(2)**2 + d1(3)**2) - part%radii(1)

    case (IMPLICIT_ELLIPSOID)
      ! Conservative lower bound on Euclidean distance scaled by min semi-axis
      d1 = (r - part%center1) / part%radii
      r1 = sqrt(d1(1)**2 + d1(2)**2 + d1(3)**2)
      sdf = (r1 - 1.0_dp) * minval(part%radii)

    case (IMPLICIT_CUBE)
      d1 = abs(r - part%center1) - part%radii
      q  = max(d1, 0.0_dp)
      sdf = sqrt(q(1)**2 + q(2)**2 + q(3)**2) + min(maxval(d1), 0.0_dp)

    case (IMPLICIT_TORUS)
      ! Torus in xy-plane centered at center1, major radius radii(1), minor radius radii(2)
      d1 = r - part%center1
      rho_xy = sqrt(d1(1)**2 + d1(2)**2) - part%radii(1)
      sdf = sqrt(rho_xy*rho_xy + d1(3)**2) - part%radii(2)

    case (IMPLICIT_TWO_SPHERES)
      d1 = r - part%center1
      d2 = r - part%center2
      r1 = sqrt(d1(1)**2 + d1(2)**2 + d1(3)**2) - part%radii(1)
      r2 = sqrt(d2(1)**2 + d2(2)**2 + d2(3)**2) - part%radii(2)
      sdf = min(r1, r2)

    case (IMPLICIT_DUMBBELL)
      ! Union of two spheres (center1, R1) and (center2, R2) connected by cylindrical neck along axis
      d1 = r - part%center1
      d2 = r - part%center2
      r1 = sqrt(d1(1)**2 + d1(2)**2 + d1(3)**2) - part%radii(1)
      r2 = sqrt(d2(1)**2 + d2(2)**2 + d2(3)**2) - part%radii(2)
      ! Project onto segment [center1, center2]
      q = part%center2 - part%center1
      v = dot_product(q, q)
      if (v > 0.0_dp) then
        u = max(0.0_dp, min(1.0_dp, dot_product(d1, q) / v))
        d_axis = sqrt(sum((d1 - u * q)**2))
        z_min = -u * sqrt(v)
        z_max = (u - 1.0_dp) * sqrt(v)
        s_cyl = max(d_axis - part%neck_radius, max(z_min, z_max))
      else
        s_cyl = r1
      end if
      sdf = min(min(r1, r2), s_cyl)

    case (IMPLICIT_HALFSPACE)
      ! Inside where dot(normal, r) <= plane_offset
      sdf = dot_product(part%normal, r) - part%plane_offset

    case default
      sdf = 1.0_dp
    end select
  end function implicit_signed_distance

  ! True when |sdf(x) - sdf(y)| <= |x - y| holds globally (exact 1-Lipschitz certification bound)
  pure logical function implicit_is_lipschitz_unit(implicit_kind)
    integer(i32), intent(in) :: implicit_kind
    select case (implicit_kind)
    case (IMPLICIT_SPHERE, IMPLICIT_CUBE, IMPLICIT_TORUS, IMPLICIT_TWO_SPHERES, &
          IMPLICIT_DUMBBELL, IMPLICIT_HALFSPACE, IMPLICIT_ELLIPSOID)
      implicit_is_lipschitz_unit = .true.
    case default
      implicit_is_lipschitz_unit = .false.
    end select
  end function implicit_is_lipschitz_unit

end module librsbint_partition
