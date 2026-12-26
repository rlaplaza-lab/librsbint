module librsbint_attractors
  use librsbint_kinds,           only: dp, i32, i64
  use librsbint_errors,          only: error_t, LIBRSBINT_ERR_ALLOC, LIBRSBINT_ERR_INTERNAL
  use librsbint_field_api,       only: field_t, field_eval_batch
  use librsbint_partition,       only: partition_t, basin_t, PART_KIND_ELF, partition_update_hash
  use librsbint_critical_points, only: find_critical_point, CP_MODE_MAXIMUM, CP_TYPE_ATTRACTOR
  implicit none
  private

  integer(i32), parameter :: DEFAULT_NGRID_AXIS    = 11_i32
  real(dp),     parameter :: QTAIM_MERGE_TOL       = 0.08_dp
  real(dp),     parameter :: ELF_MERGE_TOL         = 0.22_dp
  real(dp),     parameter :: QTAIM_MIN_FIELD_VAL   = 1.0e-5_dp
  real(dp),     parameter :: ELF_MIN_FIELD_VAL     = 0.25_dp
  real(dp),     parameter :: ELF_SHELL_SEED_RAD    = 0.7_dp
  real(dp),     parameter :: BOND_SEED_MAX_DIST2   = 64.0_dp
  real(dp),     parameter :: NUCLEAR_MATCH_DIST2   = 0.15_dp * 0.15_dp
  real(dp),     parameter :: COORD_QUANT_SCALE     = 1.0e3_dp

  public :: partition_from_field

contains

  ! Discover (3,-3) local maxima of a scalar field using nuclear/midpoint + unconstrained 3D grid seeds
  subroutine discover_attractors(fld, bbox_min, bbox_max, nuc_coords, is_elf, &
                                 basins, nbasins, err, ngrid_axis, merge_tol, min_val)
    type(field_t), intent(in) :: fld
    real(dp),      intent(in) :: bbox_min(3), bbox_max(3)
    real(dp),      intent(in), optional :: nuc_coords(:,:)
    logical,       intent(in) :: is_elf
    type(basin_t), allocatable, intent(out) :: basins(:)
    integer(i32),  intent(out) :: nbasins
    type(error_t), intent(inout) :: err
    integer(i32),  intent(in), optional :: ngrid_axis
    real(dp),      intent(in), optional :: merge_tol, min_val

    integer(i32) :: ng, ix, iy, iz, i, j, k, natom, nseeds, max_seeds, idx, dx, dy, dz
    real(dp) :: mtol, fmin, h(3), d2
    integer(i32) :: nfound, istat
    logical :: is_local_max, is_dup, any_err
    real(dp), allocatable :: gpts(:,:), gvals(:), grid3d(:,:,:), seeds(:,:)
    real(dp), allocatable :: seed_pos(:,:), seed_val(:), seed_eigs(:,:)
    integer(i32), allocatable :: seed_type(:)
    logical, allocatable :: seed_conv(:)
    type(basin_t), allocatable :: cand(:)
    type(basin_t) :: tmp
    type(error_t) :: local_err
    real(dp), parameter :: SHELL_DIRS(3, 6) = reshape([ &
       1.0_dp, 0.0_dp, 0.0_dp,  -1.0_dp, 0.0_dp, 0.0_dp, &
       0.0_dp, 1.0_dp, 0.0_dp,   0.0_dp,-1.0_dp, 0.0_dp, &
       0.0_dp, 0.0_dp, 1.0_dp,   0.0_dp, 0.0_dp,-1.0_dp ], [3, 6])

    ng   = DEFAULT_NGRID_AXIS; if (present(ngrid_axis)) ng = max(5_i32, ngrid_axis)
    mtol = merge(ELF_MERGE_TOL, QTAIM_MERGE_TOL, is_elf)
    if (present(merge_tol)) mtol = merge_tol
    fmin = merge(ELF_MIN_FIELD_VAL, QTAIM_MIN_FIELD_VAL, is_elf)
    if (present(min_val)) fmin = min_val

    natom = 0_i32
    if (present(nuc_coords)) natom = size(nuc_coords, 2, kind=i32)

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

    if (present(nuc_coords)) then
      do i = 1_i32, natom
        if (nseeds < max_seeds) then
          nseeds = nseeds + 1_i32
          seeds(:, nseeds) = nuc_coords(:, i)
        end if
        if (is_elf) then
          do k = 1_i32, 6_i32
            if (nseeds < max_seeds) then
              nseeds = nseeds + 1_i32
              seeds(:, nseeds) = nuc_coords(:, i) + ELF_SHELL_SEED_RAD * SHELL_DIRS(:, k)
            end if
          end do
        end if
        do j = i + 1_i32, natom
          if (sum((nuc_coords(:, i) - nuc_coords(:, j))**2) <= BOND_SEED_MAX_DIST2) then
            if (nseeds < max_seeds) then
              nseeds = nseeds + 1_i32
              seeds(:, nseeds) = 0.5_dp * (nuc_coords(:, i) + nuc_coords(:, j))
            end if
          end if
        end do
      end do
    end if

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

    ! 2. Converge independent seeds in parallel, then deduplicate deterministically
    allocate(seed_pos(3, max(1_i32, nseeds)), seed_val(max(1_i32, nseeds)), &
             seed_eigs(3, max(1_i32, nseeds)), seed_type(max(1_i32, nseeds)), &
             seed_conv(max(1_i32, nseeds)), stat=istat)
    if (istat /= 0) then
      deallocate(gpts, gvals, grid3d, seeds, cand)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate seed result buffers")
      return
    end if
    seed_conv = .false.
    any_err   = .false.

    !$omp parallel default(none) &
    !$omp shared(fld, seeds, nseeds, bbox_min, bbox_max, seed_pos, seed_val, seed_eigs, &
    !$omp        seed_type, seed_conv, any_err) private(i, local_err)
    call local_err%clear()
    !$omp do schedule(dynamic, 1)
    do i = 1_i32, nseeds
      call find_critical_point(fld, seeds(:, i), CP_MODE_MAXIMUM, bbox_min, bbox_max, &
                               seed_pos(:, i), seed_val(i), seed_eigs(:, i), &
                               seed_type(i), seed_conv(i), local_err)
      if (.not. local_err%is_ok()) then
        !$omp atomic write
        any_err = .true.
      end if
    end do
    !$omp end do
    !$omp end parallel

    if (any_err) then
      deallocate(gpts, gvals, grid3d, seeds, cand, seed_pos, seed_val, seed_eigs, seed_type, seed_conv)
      call err%set(LIBRSBINT_ERR_INTERNAL, "Error during attractor critical-point search")
      return
    end if

    nfound = 0_i32
    do i = 1_i32, nseeds
      if (.not. seed_conv(i) .or. seed_type(i) /= CP_TYPE_ATTRACTOR .or. seed_val(i) < fmin) cycle
      is_dup = .false.
      do j = 1_i32, nfound
        d2 = sum((seed_pos(:, i) - cand(j)%attractor_pos)**2)
        if (d2 < mtol * mtol) then
          is_dup = .true.
          if (seed_val(i) > cand(j)%attractor_val) then
            cand(j)%attractor_pos = seed_pos(:, i)
            cand(j)%attractor_val = seed_val(i)
            cand(j)%hess_eigs     = seed_eigs(:, i)
          end if
          exit
        end if
      end do

      if (.not. is_dup) then
        nfound = nfound + 1_i32
        cand(nfound)%attractor_pos = seed_pos(:, i)
        cand(nfound)%attractor_val = seed_val(i)
        cand(nfound)%hess_eigs     = seed_eigs(:, i)
        cand(nfound)%is_nuclear    = .false.
        cand(nfound)%nucleus_idx   = 0_i32
        if (present(nuc_coords)) then
          do k = 1_i32, natom
            if (sum((seed_pos(:, i) - nuc_coords(:, k))**2) < NUCLEAR_MATCH_DIST2) then
              cand(nfound)%is_nuclear  = .true.
              cand(nfound)%nucleus_idx = k
              exit
            end if
          end do
        end if
      end if
    end do

    ! 3. Deterministic strict weak ordering: nuclear index first, else quantized (z, y, x)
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
      basins(i)%component_id = int(i, i64)
      basins(i)%bbox_min     = bbox_min
      basins(i)%bbox_max     = bbox_max
    end do

    deallocate(gpts, gvals, grid3d, seeds, cand, seed_pos, seed_val, seed_eigs, seed_type, seed_conv)
    call err%clear()
  end subroutine discover_attractors

  ! Strict weak ordering (transitive) via quantized coordinates
  pure logical function attractor_comes_before(a, b) result(res)
    type(basin_t), intent(in) :: a, b
    integer(i64) :: qa(3), qb(3)

    if (a%is_nuclear .and. b%is_nuclear) then
      res = (a%nucleus_idx < b%nucleus_idx)
      return
    else if (a%is_nuclear .neqv. b%is_nuclear) then
      res = a%is_nuclear
      return
    end if
    qa = nint(a%attractor_pos * COORD_QUANT_SCALE, i64)
    qb = nint(b%attractor_pos * COORD_QUANT_SCALE, i64)
    if (qa(3) /= qb(3)) then
      res = (qa(3) < qb(3))
    else if (qa(2) /= qb(2)) then
      res = (qa(2) < qb(2))
    else if (qa(1) /= qb(1)) then
      res = (qa(1) < qb(1))
    else if (a%attractor_pos(3) < b%attractor_pos(3)) then
      res = .true.
    else if (a%attractor_pos(3) > b%attractor_pos(3)) then
      res = .false.
    else if (a%attractor_pos(2) < b%attractor_pos(2)) then
      res = .true.
    else if (a%attractor_pos(2) > b%attractor_pos(2)) then
      res = .false.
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
    ng = DEFAULT_NGRID_AXIS
    if (present(ngrid_axis)) ng = ngrid_axis

    part%kind       = kind_id
    part%field      => fld
    part%bbox_min   = bbox_min
    part%bbox_max   = bbox_max
    part%exhaustive = .true.
    if (is_elf) then
      part%grad_tol       = 1.0e-9_dp
      part%max_steps      = 200_i32
      part%capture_radius = 0.08_dp
    end if
    if (present(capture_radius)) part%capture_radius = capture_radius

    call discover_attractors(fld, bbox_min, bbox_max, nuc_coords=nuc_coords, &
                             is_elf=is_elf, basins=part%basins, nbasins=part%nbasins, &
                             err=err, ngrid_axis=ng)
    if (.not. err%is_ok()) return

    call partition_update_hash(part)
    call err%clear()
  end subroutine partition_from_field

end module librsbint_attractors
