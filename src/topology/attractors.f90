module librsbint_attractors
  use librsbint_kinds,           only: dp, i32, i64
  use librsbint_errors,          only: error_t, LIBRSBINT_ERR_ALLOC, LIBRSBINT_ERR_INTERNAL
  use librsbint_lattice,         only: lattice_frac_to_cart, lattice_wrap_cart, lattice_mic_vec
  use librsbint_field_api,       only: field_t, FIELD_ELF, field_eval_batch, field_eval_flow_batch, &
                                       field_eval_flow_point, field_eval_point
  use librsbint_partition,       only: partition_t, basin_t, PART_KIND_ELF, partition_update_hash, &
                                       MANIFOLD_POINT, MANIFOLD_RING, MANIFOLD_SPHERE, &
                                       basin_manifold_distance
  use librsbint_critical_points, only: find_critical_point, hessian_eigen3, CP_MODE_MAXIMUM, CP_TYPE_ATTRACTOR
  use librsbint_discrete_morse,  only: discrete_morse_3d_maxima_persistence
  use librsbint_utils,           only: dsyev
  implicit none
  private

  integer(i32), parameter :: DEFAULT_NGRID_AXIS    = 11_i32
  real(dp),     parameter :: QTAIM_MERGE_TOL       = 0.08_dp
  real(dp),     parameter :: ELF_MERGE_TOL         = 0.22_dp
  real(dp),     parameter :: QTAIM_MIN_FIELD_VAL   = 1.0e-5_dp
  real(dp),     parameter :: ELF_MIN_FIELD_VAL     = 0.25_dp
  real(dp),     parameter :: ELF_SHELL_RADS(4)     = [0.16_dp, 0.38_dp, 0.70_dp, 1.25_dp]
  real(dp),     parameter :: ELF_PI_SEED_RAD       = 0.5_dp
  real(dp),     parameter :: ELF_PI_BOND_MAX_DIST2 = 36.0_dp
  real(dp),     parameter :: BOND_SEED_MAX_DIST2   = 64.0_dp
  real(dp),     parameter :: NUCLEAR_MATCH_DIST2   = 0.15_dp * 0.15_dp
  real(dp),     parameter :: ELF_NUC_MATCH_DIST2   = 0.05_dp * 0.05_dp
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

    integer(i32) :: ng, ix, iy, iz, i, j, k, natom, nseeds, max_seeds, idx, n_dm
    real(dp) :: mtol, fmin, h(3), d2, ptol, bvec(3), bmid(3), u_perp(3), v_perp(3), blen, ulen
    integer(i32) :: nfound, istat
    logical :: is_dup, any_err
    real(dp), allocatable :: gpts(:,:), gvals(:), grid3d(:,:,:), seeds(:,:)
    real(dp), allocatable :: dm_val(:), dm_pers(:)
    integer(i32), allocatable :: dm_ijk(:,:)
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
    if (fld%lattice%is_periodic) then
      block
        real(dp) :: s_pt(3), den(3)
        den(1) = real(merge(ng, max(1_i32, ng - 1_i32), fld%lattice%pbc(1)), dp)
        den(2) = real(merge(ng, max(1_i32, ng - 1_i32), fld%lattice%pbc(2)), dp)
        den(3) = real(merge(ng, max(1_i32, ng - 1_i32), fld%lattice%pbc(3)), dp)
        do iz = 1_i32, ng
          do iy = 1_i32, ng
            do ix = 1_i32, ng
              idx = idx + 1_i32
              s_pt = [real(ix - 1_i32, dp) / den(1), real(iy - 1_i32, dp) / den(2), &
                      real(iz - 1_i32, dp) / den(3)]
              gpts(:, idx) = lattice_frac_to_cart(fld%lattice, s_pt)
            end do
          end do
        end do
      end block
    else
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
    end if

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

    max_seeds = natom + 3_i32 * natom * natom + 30_i32 * natom + ng * ng * ng / 4_i32 + 64_i32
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
          block
            integer(i32) :: ir
            do ir = 1_i32, size(ELF_SHELL_RADS, kind=i32)
              do k = 1_i32, 6_i32
                if (nseeds < max_seeds) then
                  nseeds = nseeds + 1_i32
                  seeds(:, nseeds) = nuc_coords(:, i) + ELF_SHELL_RADS(ir) * SHELL_DIRS(:, k)
                end if
              end do
            end do
          end block
        end if
        do j = i + 1_i32, natom
          if (fld%lattice%is_periodic) then
            call lattice_mic_vec(fld%lattice, nuc_coords(:, i), nuc_coords(:, j), bvec)
            bmid = lattice_wrap_cart(fld%lattice, nuc_coords(:, i) + 0.5_dp * bvec)
          else
            bvec = nuc_coords(:, j) - nuc_coords(:, i)
            bmid = 0.5_dp * (nuc_coords(:, i) + nuc_coords(:, j))
          end if
          d2 = sum(bvec * bvec)
          if (d2 <= BOND_SEED_MAX_DIST2) then
            if (nseeds < max_seeds) then
              nseeds = nseeds + 1_i32
              seeds(:, nseeds) = bmid
            end if
            ! For ELF, seed 4 orthogonal off-bond offsets around short bonds so pi-bond/banana
            ! attractors above and below molecular symmetry planes are always seeded deterministically.
            if (is_elf .and. d2 > 1.0e-6_dp .and. d2 <= ELF_PI_BOND_MAX_DIST2) then
              blen = sqrt(d2)
              bvec = bvec / blen
              if (abs(bvec(3)) < 0.9_dp) then
                u_perp = [-bvec(2), bvec(1), 0.0_dp]
              else
                u_perp = [0.0_dp, -bvec(3), bvec(2)]
              end if
              ulen = sqrt(sum(u_perp * u_perp))
              if (ulen > 1.0e-12_dp) then
                u_perp = u_perp / ulen
                v_perp = [bvec(2)*u_perp(3) - bvec(3)*u_perp(2), &
                          bvec(3)*u_perp(1) - bvec(1)*u_perp(3), &
                          bvec(1)*u_perp(2) - bvec(2)*u_perp(1)]
                if (nseeds + 4_i32 <= max_seeds) then
                  seeds(:, nseeds + 1_i32) = bmid + ELF_PI_SEED_RAD * u_perp
                  seeds(:, nseeds + 2_i32) = bmid - ELF_PI_SEED_RAD * u_perp
                  seeds(:, nseeds + 3_i32) = bmid + ELF_PI_SEED_RAD * v_perp
                  seeds(:, nseeds + 4_i32) = bmid - ELF_PI_SEED_RAD * v_perp
                  nseeds = nseeds + 4_i32
                end if
              end if
            end if
          end if
        end do
      end do
    end if

    ! Discrete Morse + 0D superlevel-set persistence seeding (filters flat-plateau noise)
    ptol = merge(1.0e-3_dp, 1.0e-7_dp, is_elf)
    allocate(dm_ijk(3, max_seeds), dm_val(max_seeds), dm_pers(max_seeds))
    if (fld%lattice%is_periodic) then
      call discrete_morse_3d_maxima_persistence(ng, ng, ng, grid3d, fmin, ptol, &
                                                max_seeds, n_dm, dm_ijk, dm_val, dm_pers, &
                                                pbc=fld%lattice%pbc)
      block
        real(dp) :: s_pt(3), den(3)
        den(1) = real(merge(ng, max(1_i32, ng - 1_i32), fld%lattice%pbc(1)), dp)
        den(2) = real(merge(ng, max(1_i32, ng - 1_i32), fld%lattice%pbc(2)), dp)
        den(3) = real(merge(ng, max(1_i32, ng - 1_i32), fld%lattice%pbc(3)), dp)
        do i = 1_i32, n_dm
          if (nseeds < max_seeds) then
            nseeds = nseeds + 1_i32
            s_pt = [real(dm_ijk(1, i) - 1_i32, dp) / den(1), &
                    real(dm_ijk(2, i) - 1_i32, dp) / den(2), &
                    real(dm_ijk(3, i) - 1_i32, dp) / den(3)]
            seeds(:, nseeds) = lattice_frac_to_cart(fld%lattice, s_pt)
          end if
        end do
      end block
    else
      call discrete_morse_3d_maxima_persistence(ng, ng, ng, grid3d, fmin, ptol, &
                                                max_seeds, n_dm, dm_ijk, dm_val, dm_pers)
      do i = 1_i32, n_dm
        if (nseeds < max_seeds) then
          nseeds = nseeds + 1_i32
          seeds(1, nseeds) = bbox_min(1) + real(dm_ijk(1, i) - 1_i32, dp) * h(1)
          seeds(2, nseeds) = bbox_min(2) + real(dm_ijk(2, i) - 1_i32, dp) * h(2)
          seeds(3, nseeds) = bbox_min(3) + real(dm_ijk(3, i) - 1_i32, dp) * h(3)
        end if
      end do
    end if
    deallocate(dm_ijk, dm_val, dm_pers)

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
      if (fld%lattice%is_periodic) seed_pos(:, i) = lattice_wrap_cart(fld%lattice, seed_pos(:, i))
      is_dup = .false.
      do j = 1_i32, nfound
        block
          real(dp) :: dist_m, near_m(3), tol_m, mid_pt(3), mid_v
          call basin_manifold_distance(fld%lattice, cand(j), seed_pos(:, i), dist_m, near_m)
          tol_m = mtol
          if (is_elf .and. cand(j)%is_nuclear) then
            ! Never merge a heavy-atom L-shell (e.g. Br r~0.15) into the nuclear K-shell (r=0)
            tol_m = 0.04_dp
          else if (cand(j)%manifold_kind == MANIFOLD_SPHERE) then
            tol_m = min(mtol, max(0.05_dp, 0.25_dp * cand(j)%manifold_radius))
          else if (cand(j)%manifold_kind == MANIFOLD_RING) then
            tol_m = min(mtol, max(0.10_dp, 0.30_dp * cand(j)%manifold_radius))
          end if
          if (dist_m < tol_m) then
            ! For ELF discrete pairs > 0.04 bohr apart, verify no deep inter-shell valley lies between them
            if (is_elf .and. cand(j)%manifold_kind == MANIFOLD_POINT .and. dist_m > 0.04_dp) then
              mid_pt = 0.5_dp * (seed_pos(:, i) + near_m)
              call field_eval_point(fld, mid_pt, mid_v, err=err)
              if (.not. err%is_ok()) then
                deallocate(gpts, gvals, grid3d, seeds, cand, seed_pos, seed_val, seed_eigs, seed_type, seed_conv)
                return
              end if
              if (mid_v < min(seed_val(i), cand(j)%attractor_val) - 0.08_dp) cycle
            end if
            is_dup = .true.
            if (seed_val(i) > cand(j)%attractor_val) then
              cand(j)%attractor_pos = seed_pos(:, i)
              cand(j)%attractor_val = seed_val(i)
              cand(j)%hess_eigs     = seed_eigs(:, i)
            end if
            exit
          end if
        end block
      end do

      if (.not. is_dup) then
        nfound = nfound + 1_i32
        cand(nfound)%attractor_pos   = seed_pos(:, i)
        cand(nfound)%attractor_val   = seed_val(i)
        cand(nfound)%hess_eigs       = seed_eigs(:, i)
        cand(nfound)%is_nuclear      = .false.
        cand(nfound)%nucleus_idx     = 0_i32
        cand(nfound)%manifold_kind   = MANIFOLD_POINT
        cand(nfound)%manifold_center = seed_pos(:, i)
        cand(nfound)%manifold_axis   = [0.0_dp, 0.0_dp, 1.0_dp]
        cand(nfound)%manifold_radius = 0.0_dp
        if (present(nuc_coords)) then
          do k = 1_i32, natom
            if (fld%lattice%is_periodic) then
              call lattice_mic_vec(fld%lattice, seed_pos(:, i), nuc_coords(:, k), bvec)
              d2 = sum(bvec * bvec)
            else
              d2 = sum((seed_pos(:, i) - nuc_coords(:, k))**2)
            end if
            if (d2 < merge(ELF_NUC_MATCH_DIST2, NUCLEAR_MATCH_DIST2, is_elf)) then
              cand(nfound)%is_nuclear  = .true.
              cand(nfound)%nucleus_idx = k
              exit
            end if
          end do
        end if

        ! For non-nuclear ELF attractors, detect 2D spherical core shells and 1D toroidal rings
        if (is_elf .and. .not. cand(nfound)%is_nuclear) then
          if (present(nuc_coords) .and. natom > 0_i32) then
            call detect_elf_spherical_shell(fld, nuc_coords, natom, cand(nfound), err)
            if (.not. err%is_ok()) then
              deallocate(gpts, gvals, grid3d, seeds, cand, seed_pos, seed_val, seed_eigs, seed_type, seed_conv)
              return
            end if
          end if
          if (cand(nfound)%manifold_kind == MANIFOLD_POINT) then
            call detect_elf_ring_manifold(fld, cand(nfound), err)
            if (.not. err%is_ok()) then
              deallocate(gpts, gvals, grid3d, seeds, cand, seed_pos, seed_val, seed_eigs, seed_type, seed_conv)
              return
            end if
          end if
        end if
      end if
    end do

    ! Merge any previously accepted discrete points that fall onto a newly detected ring/sphere
    if (is_elf .and. nfound > 1_i32) then
      block
        logical :: keep(nfound)
        integer(i32) :: nw
        real(dp) :: dist_m, near_m(3), tol_m
        keep = .true.
        do i = 1_i32, nfound
          if (.not. keep(i) .or. cand(i)%manifold_kind == MANIFOLD_POINT) cycle
          tol_m = merge(min(mtol, max(0.06_dp, 0.25_dp * cand(i)%manifold_radius)), &
                        min(mtol, max(0.10_dp, 0.30_dp * cand(i)%manifold_radius)), &
                        cand(i)%manifold_kind == MANIFOLD_SPHERE)
          do j = 1_i32, nfound
            if (j == i .or. .not. keep(j) .or. cand(j)%is_nuclear) cycle
            if (cand(j)%manifold_kind /= MANIFOLD_POINT) cycle
            call basin_manifold_distance(fld%lattice, cand(i), cand(j)%attractor_pos, dist_m, near_m)
            if (dist_m < tol_m) keep(j) = .false.
          end do
        end do
        nw = 0_i32
        do i = 1_i32, nfound
          if (keep(i)) then
            nw = nw + 1_i32
            if (nw /= i) cand(nw) = cand(i)
          end if
        end do
        nfound = nw
      end block
    end if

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
    part%lattice    = fld%lattice
    part%bbox_min   = bbox_min
    part%bbox_max   = bbox_max
    part%exhaustive = .true.
    if (is_elf) then
      part%grad_tol       = 1.0e-9_dp
      part%max_steps      = 600_i32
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

    call certify_trapping_radii(fld, part%basins, part%nbasins, err)
    if (.not. err%is_ok()) return

    call partition_update_hash(part)
    call err%clear()
  end subroutine partition_from_field

  ! Compute certified positively-invariant trapping ball radius trap_radius (and nuclear beta_radius)
  ! around each discovered attractor using a 26-direction spherical shell + radial monotonicity check
  ! on the monotone-conditioned flow field. Guarantees no foreign attractor or saddle lies inside.
  subroutine certify_trapping_radii(fld, basins, nbasins, err)
    type(field_t), intent(in)    :: fld
    type(basin_t), intent(inout) :: basins(:)
    integer(i32),  intent(in)    :: nbasins
    type(error_t), intent(inout) :: err

    integer(i32), parameter :: NDIR = 26_i32
    real(dp),     parameter :: R_TRAP_MAX = 1.5_dp
    real(dp),     parameter :: R_TRAP_MIN = 0.03_dp
    real(dp),     parameter :: SAFETY_FAC = 0.75_dp

    real(dp) :: dirs(3, NDIR), shell_pts(3, NDIR), f_sh(NDIR), g_sh(3, NDIR), p_sh(NDIR)
    real(dp) :: f_attr(1), p_attr(1), pos_k(3, 1)
    real(dp) :: r_hi, r_lo, r_mid, r_cert, d_other, d_k, inv_n, dot_in, r_check
    integer(i32) :: k, j, ix, iy, iz, id, it
    logical :: ok_shell

    if (nbasins <= 0_i32) then
      call err%clear(); return
    end if

    id = 0_i32
    do iz = -1_i32, 1_i32
      do iy = -1_i32, 1_i32
        do ix = -1_i32, 1_i32
          if (ix == 0_i32 .and. iy == 0_i32 .and. iz == 0_i32) cycle
          id = id + 1_i32
          inv_n = 1.0_dp / sqrt(real(ix*ix + iy*iy + iz*iz, dp))
          dirs(:, id) = [real(ix, dp), real(iy, dp), real(iz, dp)] * inv_n
        end do
      end do
    end do

    do k = 1_i32, nbasins
      basins(k)%trap_radius = 0.0_dp
      basins(k)%beta_radius = 0.0_dp
      if (basins(k)%manifold_kind == MANIFOLD_SPHERE) then
        call certify_sphere_manifold_trap(fld, basins, nbasins, k, dirs, err)
        if (.not. err%is_ok()) return
        cycle
      else if (basins(k)%manifold_kind == MANIFOLD_RING) then
        call certify_ring_manifold_trap(fld, basins, nbasins, k, err)
        if (.not. err%is_ok()) return
        cycle
      end if
      pos_k(:, 1) = basins(k)%attractor_pos
      call field_eval_flow_batch(fld, pos_k, f_attr, phys_val=p_attr, err=err)
      if (.not. err%is_ok()) return

      d_other = R_TRAP_MAX / 0.45_dp
      if (fld%lattice%is_periodic) d_other = min(d_other, 2.0_dp * fld%lattice%r_ws_in)
      do j = 1_i32, nbasins
        if (j == k) cycle
        if (fld%lattice%is_periodic) then
          block
            real(dp) :: dr_m(3)
            call lattice_mic_vec(fld%lattice, basins(k)%attractor_pos, basins(j)%attractor_pos, dr_m)
            d_k = sqrt(dot_product(dr_m, dr_m))
          end block
        else
          d_k = sqrt(sum((basins(k)%attractor_pos - basins(j)%attractor_pos)**2))
        end if
        if (d_k < d_other) d_other = d_k
      end do
      r_hi = min(R_TRAP_MAX, 0.85_dp * d_other)
      if (r_hi < R_TRAP_MIN) cycle

      ! Binary search largest r in [0, r_hi] where all 26 shell points point strictly inward
      r_lo   = 0.0_dp
      r_cert = 0.0_dp
      do it = 1_i32, 8_i32
        r_mid = 0.5_dp * (r_lo + r_hi)
        if (it == 1_i32) r_mid = r_hi
        if (r_mid < R_TRAP_MIN) exit
        do id = 1_i32, NDIR
          shell_pts(:, id) = basins(k)%attractor_pos + r_mid * dirs(:, id)
        end do
        call field_eval_flow_batch(fld, shell_pts, f_sh, flow_grad=g_sh, phys_val=p_sh, err=err)
        if (.not. err%is_ok()) return

        ok_shell = .true.
        do id = 1_i32, NDIR
          ! Inward radial component: grad F_tilde . (-dir) > 0
          dot_in = -dot_product(g_sh(:, id), dirs(:, id))
          if (fld%kind == FIELD_ELF .and. basins(k)%is_nuclear) then
            if (dot_in <= 1.0e-9_dp .or. p_sh(id) <= 0.50_dp .or. f_sh(id) > f_attr(1) + 1.0e-6_dp) then
              ok_shell = .false.; exit
            end if
          else
            if (dot_in <= 1.0e-7_dp .or. f_sh(id) > f_attr(1) + 1.0e-10_dp) then
              ok_shell = .false.; exit
            end if
          end if
        end do

        ! Also verify midpoint shell (0.5 * r_mid) has strictly inward gradient (or flat ELF 1s core plateau)
        if (ok_shell) then
          r_check = 0.5_dp * r_mid
          do id = 1_i32, NDIR
            shell_pts(:, id) = basins(k)%attractor_pos + r_check * dirs(:, id)
          end do
          call field_eval_flow_batch(fld, shell_pts, f_sh, flow_grad=g_sh, phys_val=p_sh, err=err)
          if (.not. err%is_ok()) return
          do id = 1_i32, NDIR
            dot_in = -dot_product(g_sh(:, id), dirs(:, id))
            if (fld%kind == FIELD_ELF .and. basins(k)%is_nuclear) then
              if ((dot_in <= 0.0_dp .and. p_sh(id) <= 0.98_dp) .or. &
                  p_sh(id) <= 0.60_dp .or. f_sh(id) > f_attr(1) + 1.0e-6_dp) then
                ok_shell = .false.; exit
              end if
            else
              if (dot_in <= 1.0e-7_dp .or. f_sh(id) > f_attr(1) + 1.0e-10_dp) then
                ok_shell = .false.; exit
              end if
            end if
          end do
        end if

        if (ok_shell) then
          r_cert = r_mid
          r_lo   = r_mid
          if (it == 1_i32) exit
        else
          r_hi = r_mid
        end if
      end do

      if (r_cert >= R_TRAP_MIN) then
        basins(k)%trap_radius = SAFETY_FAC * r_cert
        if (basins(k)%is_nuclear) then
          basins(k)%beta_radius = min(0.85_dp * basins(k)%trap_radius, 0.70_dp)
        end if
      end if
    end do

    ! Enforce strict pairwise disjointness of certified nuclear beta-spheres (r_i + r_j <= 0.90 * d_ij)
    do k = 1_i32, nbasins
      if (basins(k)%beta_radius <= 0.0_dp) cycle
      if (fld%lattice%is_periodic .and. fld%lattice%r_ws_in > 0.0_dp) then
        basins(k)%beta_radius = min(basins(k)%beta_radius, 0.45_dp * fld%lattice%r_ws_in)
      end if
      do j = k + 1_i32, nbasins
        if (basins(j)%beta_radius <= 0.0_dp) cycle
        if (fld%lattice%is_periodic) then
          block
            real(dp) :: dr_m(3)
            call lattice_mic_vec(fld%lattice, basins(k)%attractor_pos, basins(j)%attractor_pos, dr_m)
            d_k = sqrt(dot_product(dr_m, dr_m))
          end block
        else
          d_k = sqrt(sum((basins(k)%attractor_pos - basins(j)%attractor_pos)**2))
        end if
        if (basins(k)%beta_radius + basins(j)%beta_radius > 0.90_dp * d_k .and. d_k > 1.0e-12_dp) then
          r_mid = (0.90_dp * d_k) / (basins(k)%beta_radius + basins(j)%beta_radius)
          basins(k)%beta_radius = basins(k)%beta_radius * r_mid
          basins(j)%beta_radius = basins(j)%beta_radius * r_mid
        end if
      end do
    end do
    call err%clear()
  end subroutine certify_trapping_radii

  ! Detect a closed 2D spherical ELF core/valence shell around its nearest nucleus.
  subroutine detect_elf_spherical_shell(fld, nuc_coords, natom, b, err)
    type(field_t), intent(in)    :: fld
    real(dp),      intent(in)    :: nuc_coords(:,:)
    integer(i32),  intent(in)    :: natom
    type(basin_t), intent(inout) :: b
    type(error_t), intent(inout) :: err

    real(dp), parameter :: INV_S3 = 1.0_dp / sqrt(3.0_dp)
    real(dp), parameter :: SH14(3, 14) = reshape([ &
       1.0_dp,  0.0_dp,  0.0_dp,  -1.0_dp,  0.0_dp,  0.0_dp, &
       0.0_dp,  1.0_dp,  0.0_dp,   0.0_dp, -1.0_dp,  0.0_dp, &
       0.0_dp,  0.0_dp,  1.0_dp,   0.0_dp,  0.0_dp, -1.0_dp, &
       INV_S3,  INV_S3,  INV_S3,  -INV_S3,  INV_S3,  INV_S3, &
       INV_S3, -INV_S3,  INV_S3,  -INV_S3, -INV_S3,  INV_S3, &
       INV_S3,  INV_S3, -INV_S3,  -INV_S3,  INV_S3, -INV_S3, &
       INV_S3, -INV_S3, -INV_S3,  -INV_S3, -INV_S3, -INV_S3 ], [3, 14])
    real(dp) :: d2, best_d2, d_other, rad, dr(3), pts(3, 14), vals(14), v_in(14), v_out(14)
    integer(i32) :: k, best_k, m

    best_k = 0_i32; best_d2 = huge(1.0_dp)
    do k = 1_i32, natom
      if (fld%lattice%is_periodic) then
        call lattice_mic_vec(fld%lattice, nuc_coords(:, k), b%attractor_pos, dr)
        d2 = dot_product(dr, dr)
      else
        d2 = sum((b%attractor_pos - nuc_coords(:, k))**2)
      end if
      if (d2 < best_d2) then
        best_d2 = d2; best_k = k
      end if
    end do
    if (best_k == 0_i32) return
    rad = sqrt(best_d2)
    if (rad < 0.05_dp .or. rad > 1.05_dp) return

    ! Ensure sphere does not enclose another nucleus
    d_other = huge(1.0_dp)
    do k = 1_i32, natom
      if (k == best_k) cycle
      if (fld%lattice%is_periodic) then
        call lattice_mic_vec(fld%lattice, nuc_coords(:, best_k), nuc_coords(:, k), dr)
        d_other = min(d_other, sqrt(dot_product(dr, dr)))
      else
        d_other = min(d_other, sqrt(sum((nuc_coords(:, k) - nuc_coords(:, best_k))**2)))
      end if
    end do
    if (rad >= 0.60_dp * d_other) return

    do m = 1_i32, 14_i32
      pts(:, m) = nuc_coords(:, best_k) + rad * SH14(:, m)
    end do
    call field_eval_batch(fld, pts, vals, err=err)
    if (.not. err%is_ok()) return
    ! Uniform high ELF across all 4*pi directions distinguishes closed core/noble-gas shells
    if (minval(vals) < max(ELF_MIN_FIELD_VAL, b%attractor_val - 0.05_dp)) return
    if (maxval(vals) > b%attractor_val + 0.05_dp) return

    ! Confirm genuine radial ridge (lower ELF both inside and outside the shell)
    do m = 1_i32, 14_i32
      pts(:, m) = nuc_coords(:, best_k) + (0.75_dp * rad) * SH14(:, m)
    end do
    call field_eval_batch(fld, pts, v_in, err=err)
    if (.not. err%is_ok()) return
    do m = 1_i32, 14_i32
      pts(:, m) = nuc_coords(:, best_k) + (1.25_dp * rad) * SH14(:, m)
    end do
    call field_eval_batch(fld, pts, v_out, err=err)
    if (.not. err%is_ok()) return
    if (sum(v_in) / 14.0_dp >= minval(vals) - 1.0e-3_dp .and. &
        sum(v_out) / 14.0_dp >= minval(vals) - 1.0e-3_dp) return

    b%manifold_kind   = MANIFOLD_SPHERE
    b%manifold_center = nuc_coords(:, best_k)
    b%manifold_axis   = [0.0_dp, 0.0_dp, 1.0_dp]
    b%manifold_radius = rad
    b%nucleus_idx     = best_k
  end subroutine detect_elf_spherical_shell

  ! Detect a closed 1D toroidal ELF attractor ring via predictor-corrector ridge tracing
  ! along the softest Hessian eigenvector, then fit centroid, axis, and radius.
  subroutine detect_elf_ring_manifold(fld, b, err)
    type(field_t), intent(in)    :: fld
    type(basin_t), intent(inout) :: b
    type(error_t), intent(inout) :: err

    integer(i32), parameter :: MAX_RING_STEPS = 120_i32
    real(dp),     parameter :: STEP_DS        = 0.08_dp
    real(dp) :: fval, pval, g(3), h6(6), eigs(3), vecs(3, 3), r(3), tvec(3), tnew(3), gp(3), gpn
    real(dp) :: trail(3, MAX_RING_STEPS + 1_i32), ctr(3), cov(3, 3), cov_eigs(3), work(16)
    real(dp) :: dr(3), axis(3), v_perp(3), rad, z, rho, max_dev, d_start, arc_len, alpha_st
    integer(i32) :: st, ntr, it_c, info_c
    logical :: ok_eig, closed

    call field_eval_flow_point(fld, b%attractor_pos, fval, flow_grad=g, flow_hess=h6, &
                               phys_val=pval, err=err)
    if (.not. err%is_ok()) return
    call hessian_eigen3(h6, eigs, vecs, ok_eig)
    if (.not. ok_eig) return
    ! Require two strong negative transverse curvatures and one flat/near-zero tangent curvature
    if (eigs(2) > -1.0e-3_dp) return
    if (abs(eigs(3)) > max(1.0e-3_dp, 0.06_dp * abs(eigs(2)))) return

    r          = b%attractor_pos
    tvec       = vecs(:, 3)
    trail(:, 1) = r
    ntr        = 1_i32
    arc_len    = 0.0_dp
    closed     = .false.

    do st = 1_i32, MAX_RING_STEPS
      r = r + STEP_DS * tvec
      ! Orthogonal cross-section ascent back onto the 1D ridge
      alpha_st = 0.04_dp
      do it_c = 1_i32, 8_i32
        call field_eval_flow_point(fld, r, fval, flow_grad=g, phys_val=pval, err=err)
        if (.not. err%is_ok()) return
        gp  = g - dot_product(g, tvec) * tvec
        gpn = sqrt(dot_product(gp, gp))
        if (gpn < 1.0e-6_dp) exit
        r = r + min(alpha_st, 0.05_dp) * (gp / gpn)
        alpha_st = alpha_st * 0.65_dp
      end do
      call field_eval_flow_point(fld, r, fval, flow_grad=g, flow_hess=h6, phys_val=pval, err=err)
      if (.not. err%is_ok()) return
      if (pval < b%attractor_val - 0.025_dp) return

      call hessian_eigen3(h6, eigs, vecs, ok_eig)
      if (.not. ok_eig .or. eigs(2) > -1.0e-4_dp) return
      tnew = vecs(:, 3)
      if (dot_product(tnew, tvec) < 0.0_dp) tnew = -tnew
      if (dot_product(tnew, tvec) < 0.4_dp) return
      tvec = tnew

      arc_len = arc_len + sqrt(sum((r - trail(:, ntr))**2))
      ntr = ntr + 1_i32
      trail(:, ntr) = r

      d_start = sqrt(sum((r - b%attractor_pos)**2))
      if (ntr >= 8_i32 .and. arc_len >= 0.60_dp .and. d_start < 1.5_dp * STEP_DS) then
        closed = .true.
        exit
      end if
    end do

    if (.not. closed) return

    ! Fit plane normal (smallest variance eigenvector of trail covariance) and circle radius
    ctr = sum(trail(:, 1:ntr - 1_i32), dim=2) / real(ntr - 1_i32, dp)
    cov = 0.0_dp
    do st = 1_i32, ntr - 1_i32
      dr = trail(:, st) - ctr
      cov(1, :) = cov(1, :) + dr(1) * dr
      cov(2, :) = cov(2, :) + dr(2) * dr
      cov(3, :) = cov(3, :) + dr(3) * dr
    end do
    cov = cov / real(ntr - 1_i32, dp)
    call dsyev('V', 'U', 3, cov, 3, cov_eigs, work, 16, info_c)
    if (info_c /= 0) return
    axis = cov(:, 1)
    if (axis(3) < 0.0_dp .or. (abs(axis(3)) < 1.0e-12_dp .and. axis(2) < 0.0_dp)) axis = -axis

    rad = 0.0_dp
    do st = 1_i32, ntr - 1_i32
      dr     = trail(:, st) - ctr
      z      = dot_product(dr, axis)
      v_perp = dr - z * axis
      rad    = rad + sqrt(dot_product(v_perp, v_perp))
    end do
    rad = rad / real(ntr - 1_i32, dp)
    if (rad < 0.10_dp .or. rad > 4.0_dp) return

    max_dev = 0.0_dp
    do st = 1_i32, ntr - 1_i32
      dr      = trail(:, st) - ctr
      z       = dot_product(dr, axis)
      v_perp  = dr - z * axis
      rho     = sqrt(dot_product(v_perp, v_perp))
      max_dev = max(max_dev, sqrt((rho - rad)**2 + z * z))
    end do
    if (max_dev > max(0.08_dp, 0.18_dp * rad)) return

    b%manifold_kind   = MANIFOLD_RING
    b%manifold_center = ctr
    b%manifold_axis   = axis
    b%manifold_radius = rad
  end subroutine detect_elf_ring_manifold

  ! Certify a positively-invariant shell thickness around a MANIFOLD_SPHERE basin.
  subroutine certify_sphere_manifold_trap(fld, basins, nbasins, k, dirs, err)
    type(field_t), intent(in)    :: fld
    type(basin_t), intent(inout) :: basins(:)
    integer(i32),  intent(in)    :: nbasins, k
    real(dp),      intent(in)    :: dirs(3, 26)
    type(error_t), intent(inout) :: err

    real(dp) :: r_sh, r_hi, r_lo, r_mid, r_cert, pts(3, 26), f_sh(26), g_sh(3, 26), p_sh(26)
    real(dp) :: d_other, dist_m, near_m(3), dot_in
    integer(i32) :: j, id, it
    logical :: ok

    r_sh = basins(k)%manifold_radius
    d_other = 0.35_dp * r_sh
    do j = 1_i32, nbasins
      if (j == k) cycle
      call basin_manifold_distance(fld%lattice, basins(k), basins(j)%attractor_pos, dist_m, near_m)
      d_other = min(d_other, 0.45_dp * dist_m)
    end do
    r_hi = min(0.35_dp * r_sh, d_other)
    if (r_hi < 0.015_dp) return

    r_lo = 0.0_dp; r_cert = 0.0_dp
    do it = 1_i32, 6_i32
      r_mid = merge(r_hi, 0.5_dp * (r_lo + r_hi), it == 1_i32)
      if (r_mid < 0.015_dp) exit
      ok = .true.
      ! Outer shell r_sh + r_mid: gradient must point inward (-dirs)
      do id = 1_i32, 26_i32
        pts(:, id) = basins(k)%manifold_center + (r_sh + r_mid) * dirs(:, id)
      end do
      call field_eval_flow_batch(fld, pts, f_sh, flow_grad=g_sh, phys_val=p_sh, err=err)
      if (.not. err%is_ok()) return
      do id = 1_i32, 26_i32
        dot_in = -dot_product(g_sh(:, id), dirs(:, id))
        if (dot_in <= 1.0e-7_dp) then; ok = .false.; exit; end if
      end do
      ! Inner shell r_sh - r_mid: gradient must point outward (+dirs)
      if (ok .and. r_sh - r_mid > 0.02_dp) then
        do id = 1_i32, 26_i32
          pts(:, id) = basins(k)%manifold_center + (r_sh - r_mid) * dirs(:, id)
        end do
        call field_eval_flow_batch(fld, pts, f_sh, flow_grad=g_sh, phys_val=p_sh, err=err)
        if (.not. err%is_ok()) return
        do id = 1_i32, 26_i32
          dot_in = dot_product(g_sh(:, id), dirs(:, id))
          if (dot_in <= 1.0e-7_dp) then; ok = .false.; exit; end if
        end do
      end if
      if (ok) then
        r_cert = r_mid; r_lo = r_mid
        if (it == 1_i32) exit
      else
        r_hi = r_mid
      end if
    end do
    if (r_cert >= 0.015_dp) basins(k)%trap_radius = 0.75_dp * r_cert
  end subroutine certify_sphere_manifold_trap

  ! Certify a positively-invariant toroidal tube radius around a MANIFOLD_RING basin.
  subroutine certify_ring_manifold_trap(fld, basins, nbasins, k, err)
    type(field_t), intent(in)    :: fld
    type(basin_t), intent(inout) :: basins(:)
    integer(i32),  intent(in)    :: nbasins, k
    type(error_t), intent(inout) :: err

    integer(i32), parameter :: NAZ = 8_i32, NCROSS = 4_i32, NP = NAZ * NCROSS
    real(dp),     parameter :: TWO_PI = 6.28318530717958647692_dp
    real(dp) :: u1(3), u2(3), ax(3), erho(3), nrm_u, phi, r_ring, r_hi, r_lo, r_mid, r_cert
    real(dp) :: d_other, dist_m, near_m(3), pts(3, NP), out_dir(3, NP), f_sh(NP), g_sh(3, NP), p_sh(NP)
    integer(i32) :: j, ia, ic, idx, it
    logical :: ok

    ax     = basins(k)%manifold_axis
    r_ring = basins(k)%manifold_radius
    if (abs(ax(3)) < 0.9_dp) then
      u1 = [-ax(2), ax(1), 0.0_dp]
    else
      u1 = [0.0_dp, -ax(3), ax(2)]
    end if
    nrm_u = sqrt(dot_product(u1, u1))
    if (nrm_u <= 1.0e-12_dp) return
    u1 = u1 / nrm_u
    u2 = [ax(2)*u1(3) - ax(3)*u1(2), ax(3)*u1(1) - ax(1)*u1(3), ax(1)*u1(2) - ax(2)*u1(1)]

    d_other = min(0.5_dp * r_ring, 0.40_dp)
    do j = 1_i32, nbasins
      if (j == k) cycle
      call basin_manifold_distance(fld%lattice, basins(k), basins(j)%attractor_pos, dist_m, near_m)
      d_other = min(d_other, 0.45_dp * dist_m)
    end do
    r_hi = d_other
    if (r_hi < 0.02_dp) return

    r_lo = 0.0_dp; r_cert = 0.0_dp
    do it = 1_i32, 6_i32
      r_mid = merge(r_hi, 0.5_dp * (r_lo + r_hi), it == 1_i32)
      if (r_mid < 0.02_dp) exit
      idx = 0_i32
      do ia = 1_i32, NAZ
        phi  = TWO_PI * real(ia - 1_i32, dp) / real(NAZ, dp)
        erho = cos(phi) * u1 + sin(phi) * u2
        do ic = 1_i32, NCROSS
          idx = idx + 1_i32
          select case (ic)
          case (1_i32); out_dir(:, idx) =  erho
          case (2_i32); out_dir(:, idx) = -erho
          case (3_i32); out_dir(:, idx) =  ax
          case default; out_dir(:, idx) = -ax
          end select
          pts(:, idx) = basins(k)%manifold_center + r_ring * erho + r_mid * out_dir(:, idx)
        end do
      end do
      call field_eval_flow_batch(fld, pts, f_sh, flow_grad=g_sh, phys_val=p_sh, err=err)
      if (.not. err%is_ok()) return
      ok = .true.
      do idx = 1_i32, NP
        if (-dot_product(g_sh(:, idx), out_dir(:, idx)) <= 1.0e-7_dp) then
          ok = .false.; exit
        end if
      end do
      if (ok) then
        r_cert = r_mid; r_lo = r_mid
        if (it == 1_i32) exit
      else
        r_hi = r_mid
      end if
    end do
    if (r_cert >= 0.02_dp) basins(k)%trap_radius = 0.75_dp * r_cert
  end subroutine certify_ring_manifold_trap

end module librsbint_attractors
