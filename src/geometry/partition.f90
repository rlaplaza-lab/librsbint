module librsbint_partition
  use librsbint_kinds,      only: dp, i32, i64
  use librsbint_errors,     only: error_t, LIBRSBINT_ERR_INVALID_ARG
  use librsbint_lattice,    only: lattice_t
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

  integer(i32), parameter, public :: IMPLICIT_SPHERE      = 1_i32
  integer(i32), parameter, public :: IMPLICIT_ELLIPSOID   = 2_i32
  integer(i32), parameter, public :: IMPLICIT_CUBE        = 3_i32
  integer(i32), parameter, public :: IMPLICIT_TORUS       = 4_i32
  integer(i32), parameter, public :: IMPLICIT_TWO_SPHERES = 5_i32
  integer(i32), parameter, public :: IMPLICIT_DUMBBELL    = 6_i32
  integer(i32), parameter, public :: IMPLICIT_HALFSPACE   = 7_i32

  integer(i32), parameter, public :: BOOL_INTERSECTION      = 1_i32
  integer(i32), parameter, public :: BOOL_UNION             = 2_i32
  integer(i32), parameter, public :: BOOL_DIFFERENCE        = 3_i32
  integer(i32), parameter, public :: BOOL_COMMON_REFINEMENT = 4_i32

  integer(i32), parameter, public :: MANIFOLD_POINT         = 0_i32
  integer(i32), parameter, public :: MANIFOLD_RING          = 1_i32
  integer(i32), parameter, public :: MANIFOLD_SPHERE        = 2_i32

  type, public :: basin_t
    integer(i64) :: id                 = 0_i64
    integer(i64) :: component_id       = 0_i64
    real(dp)     :: attractor_pos(3)   = 0.0_dp
    real(dp)     :: attractor_val      = 0.0_dp
    real(dp)     :: hess_eigs(3)       = 0.0_dp
    real(dp)     :: bbox_min(3)        = 0.0_dp
    real(dp)     :: bbox_max(3)        = 0.0_dp
    real(dp)     :: trap_radius        = 0.0_dp   ! Certified positively-invariant trapping radius
    real(dp)     :: beta_radius        = 0.0_dp   ! Optional certified nuclear beta-sphere radius
    logical      :: is_nuclear         = .false.
    integer(i32) :: nucleus_idx        = 0_i32
    integer(i32) :: manifold_kind      = MANIFOLD_POINT
    real(dp)     :: manifold_center(3) = 0.0_dp
    real(dp)     :: manifold_axis(3)   = [0.0_dp, 0.0_dp, 1.0_dp]
    real(dp)     :: manifold_radius    = 0.0_dp
  end type basin_t

  type, public :: partition_t
    integer(i32) :: kind            = PART_KIND_NONE
    integer(i32) :: implicit_kind   = 0_i32
    integer(i32) :: bool_op         = 0_i32
    logical      :: exhaustive      = .false.
    type(lattice_t) :: lattice
    real(dp)     :: bbox_min(3)     = -10.0_dp
    real(dp)     :: bbox_max(3)     =  10.0_dp
    integer(i64) :: partition_hash  = 0_i64

    type(field_t), pointer :: field => null()
    integer(i32) :: nbasins = 0_i32
    type(basin_t), allocatable :: basins(:)
    integer(i32) :: n_reps = 0_i32
    real(dp),     allocatable :: rep_pos(:,:)
    integer(i32), allocatable :: rep_basin_idx(:)
    real(dp),     allocatable :: rep_trap_rad(:)
    real(dp)     :: capture_radius  = 0.08_dp
    real(dp)     :: grad_tol        = 1.0e-10_dp
    real(dp)     :: step_max        = 0.20_dp
    real(dp)     :: step_min        = 1.0e-5_dp
    integer(i32) :: max_steps       = 2500_i32
    real(dp)     :: min_field_val   = 1.0e-12_dp

    real(dp) :: center1(3)   = 0.0_dp
    real(dp) :: center2(3)   = 0.0_dp
    real(dp) :: radii(3)     = 1.0_dp
    real(dp) :: normal(3)    = [0.0_dp, 0.0_dp, 1.0_dp]
    real(dp) :: plane_offset = 0.0_dp
    real(dp) :: neck_radius  = 0.2_dp
    integer(i64) :: implicit_basin_id = 1_i64

    type(partition_t), pointer :: parent1 => null()
    type(partition_t), pointer :: parent2 => null()
  end type partition_t

  public :: partition_make_implicit, partition_make_boolean, partition_update_hash
  public :: implicit_signed_distance, basin_manifold_distance

contains

  subroutine partition_update_hash(part)
    type(partition_t), intent(inout) :: part
    integer(i64) :: h
    integer(i32) :: k

    h = fnv1a_hash_i64([int(part%kind, i64), int(part%implicit_kind, i64), &
                        int(part%bool_op, i64), int(part%nbasins, i64), &
                        part%implicit_basin_id])
    h = fnv1a_hash_dp([part%bbox_min, part%bbox_max, part%center1, part%center2, &
                       part%radii, part%normal, part%plane_offset, part%neck_radius], h)
    if (part%lattice%is_periodic) then
      h = fnv1a_hash_i64([int(part%lattice%pbc_dim, i64)], h)
      h = fnv1a_hash_dp(reshape(part%lattice%a, [9]), h)
    end if
    if (part%nbasins > 0_i32 .and. allocated(part%basins)) then
      do k = 1_i32, part%nbasins
        h = fnv1a_hash_i64([part%basins(k)%id, int(part%basins(k)%manifold_kind, i64)], h)
        h = fnv1a_hash_dp([part%basins(k)%attractor_pos, part%basins(k)%manifold_center, &
                           part%basins(k)%manifold_axis, part%basins(k)%manifold_radius], h)
      end do
    end if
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
    if (any(bbox_max <= bbox_min)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Bounding box must satisfy bbox_max > bbox_min")
      return
    end if
    select case (implicit_kind)
    case (IMPLICIT_SPHERE)
      if (radii(1) <= 0.0_dp) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Sphere radius must be positive")
        return
      end if
    case (IMPLICIT_ELLIPSOID, IMPLICIT_CUBE)
      if (any(radii <= 0.0_dp)) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Ellipsoid/cube radii must be strictly positive")
        return
      end if
    case (IMPLICIT_TORUS, IMPLICIT_TWO_SPHERES, IMPLICIT_DUMBBELL)
      if (radii(1) <= 0.0_dp .or. radii(2) <= 0.0_dp) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Primary and secondary radii must be positive")
        return
      end if
    case (IMPLICIT_HALFSPACE)
      continue
    case default
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unknown implicit geometry kind")
      return
    end select

    part%kind          = PART_KIND_IMPLICIT
    part%implicit_kind = implicit_kind
    part%exhaustive    = .false.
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
    part%lattice    = p1%lattice
    part%bbox_min   = min(p1%bbox_min, p2%bbox_min)
    part%bbox_max   = max(p1%bbox_max, p2%bbox_max)
    part%exhaustive = (bool_op == BOOL_COMMON_REFINEMENT .and. p1%exhaustive .and. p2%exhaustive)
    part%nbasins    = 0_i32

    call partition_update_hash(part)
    part%partition_hash = fnv1a_hash_i64([part%partition_hash, p1%partition_hash, p2%partition_hash])
    call err%clear()
  end subroutine partition_make_boolean

  ! Exact signed distance (or 1-Lipschitz negative-inside level set) for analytic implicit domains.
  ! Convention: sdf <= 0 => INSIDE domain; sdf > 0 => OUTSIDE.
  pure real(dp) function implicit_signed_distance(part, r) result(sdf)
    type(partition_t), intent(in) :: part
    real(dp), intent(in) :: r(3)
    real(dp) :: d1(3), d2(3), q(3), rho_xy, r1, r2, s_cyl, z_min, z_max, u_raw, v, len_q, d_axis

    select case (part%implicit_kind)
    case (IMPLICIT_SPHERE)
      d1  = r - part%center1
      sdf = sqrt(d1(1)**2 + d1(2)**2 + d1(3)**2) - part%radii(1)

    case (IMPLICIT_ELLIPSOID)
      d1  = (r - part%center1) / part%radii
      r1  = sqrt(d1(1)**2 + d1(2)**2 + d1(3)**2)
      sdf = (r1 - 1.0_dp) * minval(part%radii)

    case (IMPLICIT_CUBE)
      d1  = abs(r - part%center1) - part%radii
      q   = max(d1, 0.0_dp)
      sdf = sqrt(q(1)**2 + q(2)**2 + q(3)**2) + min(maxval(d1), 0.0_dp)

    case (IMPLICIT_TORUS)
      d1     = r - part%center1
      rho_xy = sqrt(d1(1)**2 + d1(2)**2) - part%radii(1)
      sdf    = sqrt(rho_xy*rho_xy + d1(3)**2) - part%radii(2)

    case (IMPLICIT_TWO_SPHERES)
      d1  = r - part%center1
      d2  = r - part%center2
      r1  = sqrt(d1(1)**2 + d1(2)**2 + d1(3)**2) - part%radii(1)
      r2  = sqrt(d2(1)**2 + d2(2)**2 + d2(3)**2) - part%radii(2)
      sdf = min(r1, r2)

    case (IMPLICIT_DUMBBELL)
      ! Union of two spheres (center1, R1) and (center2, R2) connected by finite cylindrical neck
      d1 = r - part%center1
      d2 = r - part%center2
      r1 = sqrt(d1(1)**2 + d1(2)**2 + d1(3)**2) - part%radii(1)
      r2 = sqrt(d2(1)**2 + d2(2)**2 + d2(3)**2) - part%radii(2)
      q  = part%center2 - part%center1
      v  = dot_product(q, q)
      if (v > 0.0_dp) then
        len_q  = sqrt(v)
        u_raw  = dot_product(d1, q) / v
        d_axis = sqrt(sum((d1 - u_raw * q)**2))
        z_min  = -u_raw * len_q
        z_max  = (u_raw - 1.0_dp) * len_q
        s_cyl  = max(d_axis - part%neck_radius, max(z_min, z_max))
      else
        s_cyl = r1
      end if
      sdf = min(min(r1, r2), s_cyl)

    case (IMPLICIT_HALFSPACE)
      sdf = dot_product(part%normal, r) - part%plane_offset

    case default
      sdf = 1.0_dp
    end select
  end function implicit_signed_distance

  ! Exact Euclidean distance from point r to a basin attractor manifold (point, ring, or sphere),
  ! plus the nearest point on the manifold (in the same periodic image as r when periodic).
  pure subroutine basin_manifold_distance(lat, b, r, dist, nearest_pt)
    use librsbint_lattice, only: lattice_mic_vec
    type(lattice_t), intent(in)  :: lat
    type(basin_t),   intent(in)  :: b
    real(dp),        intent(in)  :: r(3)
    real(dp),        intent(out) :: dist, nearest_pt(3)
    real(dp) :: dr(3), rad, z, v_perp(3), rho

    select case (b%manifold_kind)
    case (MANIFOLD_SPHERE)
      if (lat%is_periodic) then
        call lattice_mic_vec(lat, b%manifold_center, r, dr)
      else
        dr = r - b%manifold_center
      end if
      rad  = sqrt(dr(1)*dr(1) + dr(2)*dr(2) + dr(3)*dr(3))
      dist = abs(rad - b%manifold_radius)
      if (rad > 1.0e-12_dp) then
        nearest_pt = r + ((b%manifold_radius - rad) / rad) * dr
      else
        nearest_pt = b%attractor_pos
      end if

    case (MANIFOLD_RING)
      if (lat%is_periodic) then
        call lattice_mic_vec(lat, b%manifold_center, r, dr)
      else
        dr = r - b%manifold_center
      end if
      z      = dot_product(dr, b%manifold_axis)
      v_perp = dr - z * b%manifold_axis
      rho    = sqrt(v_perp(1)*v_perp(1) + v_perp(2)*v_perp(2) + v_perp(3)*v_perp(3))
      dist   = sqrt((rho - b%manifold_radius)**2 + z * z)
      if (rho > 1.0e-12_dp) then
        nearest_pt = r - z * b%manifold_axis + ((b%manifold_radius - rho) / rho) * v_perp
      else
        nearest_pt = b%attractor_pos
      end if

    case default
      if (lat%is_periodic) then
        call lattice_mic_vec(lat, r, b%attractor_pos, dr)
        dist       = sqrt(dr(1)*dr(1) + dr(2)*dr(2) + dr(3)*dr(3))
        nearest_pt = r + dr
      else
        dr         = b%attractor_pos - r
        dist       = sqrt(dr(1)*dr(1) + dr(2)*dr(2) + dr(3)*dr(3))
        nearest_pt = b%attractor_pos
      end if
    end select
  end subroutine basin_manifold_distance

end module librsbint_partition
