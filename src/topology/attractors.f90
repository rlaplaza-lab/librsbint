module librsbint_attractors
  use librsbint_kinds,           only: dp, i32, i64
  use librsbint_errors,          only: error_t, LIBRSBINT_ERR_ALLOC
  use librsbint_field_api,       only: field_t, field_eval_batch
  use librsbint_partition,       only: partition_t, basin_t, PART_KIND_QTAIM, PART_KIND_ELF, &
                                       PART_KIND_GRADIENT_FIELD, partition_update_hash
  use librsbint_critical_points, only: find_critical_point, CP_MODE_MAXIMUM, CP_TYPE_ATTRACTOR
  implicit none
  private

  public :: discover_attractors, partition_from_field

contains

  ! Discover (3,-3) local maxima of a scalar field using nuclear/midpoint + unconstrained 3D grid seeds
  subroutine discover_attractors(fld, bbox_min, bbox_max, nuc_coords, is_elf, &
                                 basins, nbasins, err, ngrid_axis, merge_tol, min_val)
    type(field_t), intent(in) :: fld
    real(dp),      intent(in) :: bbox_min(3), bbox_max(3)
    real(dp),      intent(in), optional :: nuc_coords(:,:)  ! (3, natom)
    logical,       intent(in) :: is_elf
    type(basin_t), allocatable, intent(out) :: basins(:)
    integer(i32),  intent(out) :: nbasins
    type(error_t), intent(inout) :: err
    integer(i32),  intent(in), optional :: ngrid_axis
    real(dp),      intent(in), optional :: merge_tol, min_val

    integer(i32) :: ng, ix, iy, iz, i, j, k, natom, nseeds, max_seeds, idx, dx, dy, dz
    real(dp) :: mtol, fmin, h(3), r_cp(3), v_cp, eigs(3), d2, rad
    integer(i32) :: cp_type, nfound, istat
    logical :: conv, is_local_max, is_dup
    real(dp), allocatable :: gpts(:,:), gvals(:), grid3d(:,:,:), seeds(:,:)
    type(basin_t), allocatable :: cand(:)
    type(basin_t) :: tmp
    real(dp), parameter :: SHELL_DIRS(3, 6) = reshape([ &
       1.0_dp, 0.0_dp, 0.0_dp,  -1.0_dp, 0.0_dp, 0.0_dp, &
       0.0_dp, 1.0_dp, 0.0_dp,   0.0_dp,-1.0_dp, 0.0_dp, &
       0.0_dp, 0.0_dp, 1.0_dp,   0.0_dp, 0.0_dp,-1.0_dp ], [3, 6])

    ng   = 11_i32;    if (present(ngrid_axis)) ng   = max(5_i32, ngrid_axis)
    mtol = 0.08_dp;   if (present(merge_tol))  mtol = merge_tol
    if (is_elf .and. .not. present(merge_tol)) mtol = 0.22_dp
    fmin = 1.0e-5_dp; if (present(min_val))    fmin = min_val
    if (is_elf .and. .not. present(min_val)) fmin = 0.25_dp

    natom = 0_i32
    if (present(nuc_coords)) natom = size(nuc_coords, 2, kind=i32)

    ! 1. Evaluate field on a coarse 3D grid inside [bbox_min, bbox_max] to find unconstrained maxima
    allocate(gpts(3, ng*ng*ng), gvals(ng*ng*ng), grid3d(ng, ng, ng), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate attractor discovery grid")
      return
    end if

    h = (bbox_max - bbox_min) / real(ng - 1_i32, dp)
    idx = 0_i32
    do iz = 1_i32, ng
      do iy = 1_i32, ng
        do ix = 1_i32, ng
          idx = idx + 1_i32
          gpts(1, idx) = bbox_min(1) + real(ix - 1_i32, dp) * h(1)
          gpts(2, idx) = bbox_min(2) + real(iy - 1_i32, dp) * h(2)
          gpts(3, idx) = bbox_min(3) + real(iz - 1_i32, dp) * h(3)
        end do
      end do
    end do

    call field_eval_batch(fld, gpts, gvals, err=err)
    if (.not. err%is_ok()) then
      deallocate(gpts, gvals, grid3d)
      return
    end if

    idx = 0_i32
    do iz = 1_i32, ng
      do iy = 1_i32, ng
        do ix = 1_i32, ng
          idx = idx + 1_i32
          grid3d(ix, iy, iz) = gvals(idx)
        end do
      end do
    end do

    max_seeds = natom + natom * natom + 12_i32 * natom + ng * ng * ng / 4_i32 + 64_i32
    allocate(seeds(3, max_seeds), cand(max_seeds), stat=istat)
    if (istat /= 0) then
      deallocate(gpts, gvals, grid3d)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate attractor seed buffer")
      return
    end if
    nseeds = 0_i32

    ! Add nuclear seeds (for QTAIM) and nuclear shells + bond midpoints (for ELF / non-nuclear attractors)
    if (present(nuc_coords)) then
      do i = 1_i32, natom
        if (.not. is_elf .and. nseeds < max_seeds) then
          nseeds = nseeds + 1_i32
          seeds(:, nseeds) = nuc_coords(:, i)
        else if (is_elf) then
          ! Also seed core + valence shells around nuclei without assuming nuclei are maxima
          if (nseeds < max_seeds) then
            nseeds = nseeds + 1_i32
            seeds(:, nseeds) = nuc_coords(:, i)
          end if
          do k = 1_i32, 6_i32
            rad = 0.7_dp
            if (nseeds < max_seeds) then
              nseeds = nseeds + 1_i32
              seeds(:, nseeds) = nuc_coords(:, i) + rad * SHELL_DIRS(:, k)
            end if
          end do
        end if
        do j = i + 1_i32, natom
          if (sum((nuc_coords(:, i) - nuc_coords(:, j))**2) <= 64.0_dp) then
            if (nseeds < max_seeds) then
              nseeds = nseeds + 1_i32
              seeds(:, nseeds) = 0.5_dp * (nuc_coords(:, i) + nuc_coords(:, j))
            end if
          end if
        end do
      end do
    end if

    ! Add 26-neighbor discrete local maxima from the 3D coarse grid
    do iz = 2_i32, ng - 1_i32
      do iy = 2_i32, ng - 1_i32
        do ix = 2_i32, ng - 1_i32
          if (grid3d(ix, iy, iz) < fmin) cycle
          is_local_max = .true.
          outer_nb: do dz = -1_i32, 1_i32
            do dy = -1_i32, 1_i32
              do dx = -1_i32, 1_i32
                if (dx == 0_i32 .and. dy == 0_i32 .and. dz == 0_i32) cycle
                if (grid3d(ix + dx, iy + dy, iz + dz) > grid3d(ix, iy, iz)) then
                  is_local_max = .false.
                  exit outer_nb
                end if
              end do
            end do
          end do outer_nb
          if (is_local_max .and. nseeds < max_seeds) then
            nseeds = nseeds + 1_i32
            seeds(1, nseeds) = bbox_min(1) + real(ix - 1_i32, dp) * h(1)
            seeds(2, nseeds) = bbox_min(2) + real(iy - 1_i32, dp) * h(2)
            seeds(3, nseeds) = bbox_min(3) + real(iz - 1_i32, dp) * h(3)
          end if
        end do
      end do
    end do

    ! 2. Converge seeds via damped Newton and merge duplicates
    nfound = 0_i32
    do i = 1_i32, nseeds
      call find_critical_point(fld, seeds(:, i), CP_MODE_MAXIMUM, bbox_min, bbox_max, &
                               r_cp, v_cp, eigs, cp_type, conv, err)
      if (.not. err%is_ok()) then
        deallocate(gpts, gvals, grid3d, seeds, cand)
        return
      end if
      if (.not. conv .or. cp_type /= CP_TYPE_ATTRACTOR .or. v_cp < fmin) cycle

      is_dup = .false.
      do j = 1_i32, nfound
        d2 = sum((r_cp - cand(j)%attractor_pos)**2)
        if (d2 < mtol * mtol) then
          is_dup = .true.
          if (v_cp > cand(j)%attractor_val) then
            cand(j)%attractor_pos = r_cp
            cand(j)%attractor_val = v_cp
            cand(j)%hess_eigs     = eigs
          end if
          exit
        end if
      end do

      if (.not. is_dup) then
        nfound = nfound + 1_i32
        cand(nfound)%attractor_pos = r_cp
        cand(nfound)%attractor_val = v_cp
        cand(nfound)%hess_eigs     = eigs
        cand(nfound)%is_nuclear    = .false.
        cand(nfound)%nucleus_idx   = 0_i32
        if (present(nuc_coords)) then
          do k = 1_i32, natom
            if (sum((r_cp - nuc_coords(:, k))**2) < 0.15_dp * 0.15_dp) then
              cand(nfound)%is_nuclear  = .true.
              cand(nfound)%nucleus_idx = k
              exit
            end if
          end do
        end if
      end if
    end do

    ! 3. Deterministic ordering: nuclear index first (when QTAIM), else lexicographic (z, y, x)
    do i = 1_i32, nfound - 1_i32
      do j = i + 1_i32, nfound
        if (attractor_comes_before(cand(j), cand(i))) then
          tmp     = cand(i)
          cand(i) = cand(j)
          cand(j) = tmp
        end if
      end do
    end do

    nbasins = nfound
    allocate(basins(max(1_i32, nbasins)))
    do i = 1_i32, nbasins
      basins(i)              = cand(i)
      basins(i)%id           = int(i, i64)
      basins(i)%attractor_id = i
      basins(i)%component_id = int(i, i64)
      basins(i)%bbox_min     = bbox_min
      basins(i)%bbox_max     = bbox_max
    end do

    deallocate(gpts, gvals, grid3d, seeds, cand)
    call err%clear()
  end subroutine discover_attractors

  pure logical function attractor_comes_before(a, b) result(res)
    type(basin_t), intent(in) :: a, b
    real(dp), parameter :: EPS = 1.0e-3_dp
    if (a%is_nuclear .and. b%is_nuclear) then
      res = (a%nucleus_idx < b%nucleus_idx)
      return
    else if (a%is_nuclear .and. .not. b%is_nuclear) then
      res = .true.
      return
    else if (.not. a%is_nuclear .and. b%is_nuclear) then
      res = .false.
      return
    end if
    if (abs(a%attractor_pos(3) - b%attractor_pos(3)) > EPS) then
      res = (a%attractor_pos(3) < b%attractor_pos(3))
    else if (abs(a%attractor_pos(2) - b%attractor_pos(2)) > EPS) then
      res = (a%attractor_pos(2) < b%attractor_pos(2))
    else
      res = (a%attractor_pos(1) < b%attractor_pos(1))
    end if
  end function attractor_comes_before

  subroutine partition_from_field(kind_id, fld, bbox_min, bbox_max, part, err, &
                                  nuc_coords, ngrid_axis, capture_radius)
    integer(i32),  intent(in) :: kind_id
    type(field_t), target, intent(in) :: fld
    real(dp),      intent(in) :: bbox_min(3), bbox_max(3)
    type(partition_t), intent(out) :: part
    type(error_t), intent(inout) :: err
    real(dp),      intent(in), optional :: nuc_coords(:,:), capture_radius
    integer(i32),  intent(in), optional :: ngrid_axis

    logical :: is_elf
    integer(i32) :: ng

    is_elf = (kind_id == PART_KIND_ELF)
    ng = 11_i32
    if (present(ngrid_axis)) ng = ngrid_axis

    part%kind       = kind_id
    part%field      => fld
    part%bbox_min   = bbox_min
    part%bbox_max   = bbox_max
    part%exhaustive = .true.
    part%disjoint   = .true.
    part%periodic   = .false.
    if (is_elf) then
      ! Analytic ELF gradient is exact to machine precision; keep grad_tol tighter than
      ! generic FD while avoiding excessive wandering in flat asymptotic tails
      part%grad_tol       = 1.0e-9_dp
      part%max_steps      = 200_i32
      part%capture_radius = 0.08_dp
    end if
    if (present(capture_radius)) part%capture_radius = capture_radius

    if (present(nuc_coords)) then
      call discover_attractors(fld, bbox_min, bbox_max, nuc_coords=nuc_coords, &
                               is_elf=is_elf, basins=part%basins, nbasins=part%nbasins, &
                               err=err, ngrid_axis=ng)
    else
      call discover_attractors(fld, bbox_min, bbox_max, &
                               is_elf=is_elf, basins=part%basins, nbasins=part%nbasins, &
                               err=err, ngrid_axis=ng)
    end if
    if (.not. err%is_ok()) return

    call partition_update_hash(part)
    call err%clear()
  end subroutine partition_from_field

end module librsbint_attractors
