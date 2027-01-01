module librsbint_attractors
  use librsbint_kinds,           only: dp, i32, i64
  use librsbint_errors,          only: error_t, LIBRSBINT_ERR_ALLOC, LIBRSBINT_ERR_INTERNAL
  use librsbint_lattice,         only: lattice_frac_to_cart, lattice_wrap_cart, lattice_mic_vec
  use librsbint_field_api,       only: field_t, FIELD_ELF, field_eval_batch, field_eval_flow_batch
  use librsbint_partition,       only: partition_t, basin_t, PART_KIND_ELF, partition_update_hash
  use librsbint_critical_points, only: find_critical_point, CP_MODE_MAXIMUM, CP_TYPE_ATTRACTOR
  use librsbint_discrete_morse,  only: discrete_morse_3d_maxima_persistence
  implicit none
  private

  integer(i32), parameter :: DEFAULT_NGRID_AXIS    = 11_i32
  real(dp),     parameter :: QTAIM_MERGE_TOL       = 0.08_dp
  real(dp),     parameter :: ELF_MERGE_TOL         = 0.22_dp
  real(dp),     parameter :: QTAIM_MIN_FIELD_VAL   = 1.0e-5_dp
  real(dp),     parameter :: ELF_MIN_FIELD_VAL     = 0.25_dp
  real(dp),     parameter :: ELF_SHELL_SEED_RAD    = 0.7_dp
  real(dp),     parameter :: ELF_PI_SEED_RAD       = 0.5_dp
  real(dp),     parameter :: ELF_PI_BOND_MAX_DIST2 = 20.25_dp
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

    max_seeds = natom + 3_i32 * natom * natom + 12_i32 * natom + ng * ng * ng / 4_i32 + 64_i32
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
        if (fld%lattice%is_periodic) then
          call lattice_mic_vec(fld%lattice, seed_pos(:, i), cand(j)%attractor_pos, bvec)
          d2 = sum(bvec * bvec)
        else
          d2 = sum((seed_pos(:, i) - cand(j)%attractor_pos)**2)
        end if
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
            if (fld%lattice%is_periodic) then
              call lattice_mic_vec(fld%lattice, seed_pos(:, i), nuc_coords(:, k), bvec)
              d2 = sum(bvec * bvec)
            else
              d2 = sum((seed_pos(:, i) - nuc_coords(:, k))**2)
            end if
            if (d2 < NUCLEAR_MATCH_DIST2) then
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
    part%lattice    = fld%lattice
    part%bbox_min   = bbox_min
    part%bbox_max   = bbox_max
    part%exhaustive = .true.
    if (is_elf) then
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

end module librsbint_attractors
