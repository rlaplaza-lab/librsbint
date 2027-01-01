module librsbint_yt_grid
  use librsbint_kinds,   only: dp, i32, i64
  use librsbint_errors,  only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_lattice, only: lattice_t, lattice_frac_to_cart, lattice_mic_vec
  use librsbint_omp_utils, only: omp_max_threads_safe, omp_thread_num_safe
  implicit none
  private

  real(dp), parameter :: DEFAULT_VAC_CUT = 1.0e-12_dp
  integer(i32), parameter :: MAX_VOX_BASINS = 16_i32

  type, public :: yt_results_t
    integer(i32) :: nbasins = 0_i32
    integer(i32) :: n_extra = 0_i32
    integer(i64) :: n_active_voxels = 0_i64
    integer(i64) :: n_boundary_voxels = 0_i64
    integer(i64) :: n_vacuum_voxels = 0_i64
    real(dp),     allocatable :: attractor_coords(:,:)  ! (3, nbasins) bohr
    real(dp),     allocatable :: attractor_vals(:)      ! (nbasins)
    real(dp),     allocatable :: volumes(:)             ! (nbasins) bohr^3
    real(dp),     allocatable :: ref_integrals(:)       ! (nbasins) integral of reference grid
    real(dp),     allocatable :: extra_integrals(:,:)   ! (nbasins, n_extra)
    real(dp) :: vacuum_volume   = 0.0_dp
    real(dp) :: vacuum_ref_int  = 0.0_dp
  end type yt_results_t

  public :: yt_partition_and_integrate

contains

  ! Convert IEEE-754 float64 to order-preserving uint64-like int64 key (descending order!).
  pure integer(i64) function dp_to_desc_radix_key(x) result(k)
    real(dp), intent(in) :: x
    integer(i64) :: bits, mask
    bits = transfer(x, 0_i64)
    ! If sign bit (63) is set (negative): flip all bits; else flip only sign bit -> ascending order
    mask = ior(ishft(bits, -63), ishft(1_i64, 63))
    k    = ieor(bits, mask)
    ! Invert all bits for descending sort (highest density first!)
    k    = not(k)
  end function dp_to_desc_radix_key

  ! OpenMP-parallel 8-pass LSB radix sort of (keys, idx) pairs of length n (O(n/T)).
  subroutine parallel_radix_sort_i64(n, keys, idx, err)
    integer(i64), intent(in)    :: n
    integer(i64), intent(inout) :: keys(n), idx(n)
    type(error_t), intent(inout) :: err

    integer(i64), allocatable :: keys_tmp(:), idx_tmp(:)
    integer(i64), allocatable :: hist(:,:), pref(:,:)
    integer(i32) :: nt, tid, pass, b, sh, istat
    integer(i64) :: i, i0, i1, chunk, acc, cnt

    if (n <= 1_i64) then
      call err%clear(); return
    end if

    nt = max(1_i32, omp_max_threads_safe())
    allocate(keys_tmp(n), idx_tmp(n), hist(0:255, nt), pref(0:255, nt), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate parallel radix sort buffers")
      return
    end if

    chunk = (n + int(nt, i64) - 1_i64) / int(nt, i64)

    do pass = 0_i32, 7_i32
      sh = pass * 8_i32
      hist = 0_i64

      if (mod(pass, 2_i32) == 0_i32) then
        !$omp parallel default(none) shared(n, keys, hist, chunk, sh, nt) private(tid, i0, i1, i, b)
        tid = omp_thread_num_safe() + 1_i32
        i0  = int(tid - 1_i32, i64) * chunk + 1_i64
        i1  = min(n, i0 + chunk - 1_i64)
        do i = i0, i1
          b = int(iand(ishft(keys(i), -sh), 255_i64), i32)
          hist(b, tid) = hist(b, tid) + 1_i64
        end do
        !$omp end parallel

        acc = 1_i64
        do b = 0_i32, 255_i32
          do tid = 1_i32, nt
            cnt = hist(b, tid)
            pref(b, tid) = acc
            acc = acc + cnt
          end do
        end do

        !$omp parallel default(none) shared(n, keys, idx, keys_tmp, idx_tmp, pref, chunk, sh, nt) &
        !$omp private(tid, i0, i1, i, b, acc)
        tid = omp_thread_num_safe() + 1_i32
        i0  = int(tid - 1_i32, i64) * chunk + 1_i64
        i1  = min(n, i0 + chunk - 1_i64)
        do i = i0, i1
          b   = int(iand(ishft(keys(i), -sh), 255_i64), i32)
          acc = pref(b, tid)
          keys_tmp(acc) = keys(i)
          idx_tmp(acc)  = idx(i)
          pref(b, tid)  = acc + 1_i64
        end do
        !$omp end parallel
      else
        !$omp parallel default(none) shared(n, keys_tmp, hist, chunk, sh, nt) private(tid, i0, i1, i, b)
        tid = omp_thread_num_safe() + 1_i32
        i0  = int(tid - 1_i32, i64) * chunk + 1_i64
        i1  = min(n, i0 + chunk - 1_i64)
        do i = i0, i1
          b = int(iand(ishft(keys_tmp(i), -sh), 255_i64), i32)
          hist(b, tid) = hist(b, tid) + 1_i64
        end do
        !$omp end parallel

        acc = 1_i64
        do b = 0_i32, 255_i32
          do tid = 1_i32, nt
            cnt = hist(b, tid)
            pref(b, tid) = acc
            acc = acc + cnt
          end do
        end do

        !$omp parallel default(none) shared(n, keys, idx, keys_tmp, idx_tmp, pref, chunk, sh, nt) &
        !$omp private(tid, i0, i1, i, b, acc)
        tid = omp_thread_num_safe() + 1_i32
        i0  = int(tid - 1_i32, i64) * chunk + 1_i64
        i1  = min(n, i0 + chunk - 1_i64)
        do i = i0, i1
          b   = int(iand(ishft(keys_tmp(i), -sh), 255_i64), i32)
          acc = pref(b, tid)
          keys(acc) = keys_tmp(i)
          idx(acc)  = idx_tmp(i)
          pref(b, tid) = acc + 1_i64
        end do
        !$omp end parallel
      end if
    end do

    deallocate(keys_tmp, idx_tmp, hist, pref)
    call err%clear()
  end subroutine parallel_radix_sort_i64

  ! Build neighbor stencil offsets & metric weights for Yu-Trinkle flux propagation:
  !   Orthogonal lattice -> exact 6 face neighbors with weight 1 / h_a^2 (Yu-Trinkle Eq. 14).
  !   Triclinic lattice  -> 26 neighbors with inverse-distance-squared metric weights.
  pure subroutine build_yt_stencil(lat, nx, ny, nz, n_nb, nb_off, nb_wt)
    type(lattice_t), intent(in)  :: lat
    integer(i32),    intent(in)  :: nx, ny, nz
    integer(i32),    intent(out) :: n_nb, nb_off(3, 26)
    real(dp),        intent(out) :: nb_wt(26)

    integer(i32) :: dx, dy, dz
    real(dp) :: dr(3), d2, ds(3)

    n_nb   = 0_i32
    nb_off = 0_i32
    nb_wt  = 0.0_dp

    if (lat%is_ortho) then
      n_nb = 6_i32
      nb_off(:, 1) = [-1_i32,  0_i32,  0_i32]
      nb_off(:, 2) = [ 1_i32,  0_i32,  0_i32]
      nb_off(:, 3) = [ 0_i32, -1_i32,  0_i32]
      nb_off(:, 4) = [ 0_i32,  1_i32,  0_i32]
      nb_off(:, 5) = [ 0_i32,  0_i32, -1_i32]
      nb_off(:, 6) = [ 0_i32,  0_i32,  1_i32]
      nb_wt(1:2) = real(nx, dp)**2 / max(lat%g_metric(1, 1), 1.0e-30_dp)
      nb_wt(3:4) = real(ny, dp)**2 / max(lat%g_metric(2, 2), 1.0e-30_dp)
      nb_wt(5:6) = real(nz, dp)**2 / max(lat%g_metric(3, 3), 1.0e-30_dp)
    else
      do dz = -1_i32, 1_i32
        do dy = -1_i32, 1_i32
          do dx = -1_i32, 1_i32
            if (dx == 0_i32 .and. dy == 0_i32 .and. dz == 0_i32) cycle
            ds = [real(dx, dp)/real(nx, dp), real(dy, dp)/real(ny, dp), real(dz, dp)/real(nz, dp)]
            dr = lattice_frac_to_cart(lat, ds)
            d2 = dot_product(dr, dr)
            if (d2 > 1.0e-30_dp) then
              n_nb = n_nb + 1_i32
              nb_off(:, n_nb) = [dx, dy, dz]
              nb_wt(n_nb)     = 1.0_dp / d2
            end if
          end do
        end do
      end do
    end if
  end subroutine build_yt_stencil

  ! High-speed parallel Yu-Trinkle (2011) volumetric grid partitioner & multi-grid integrator.
  ! - Culls vacuum voxels (ref <= rho_vac) upfront (3x-10x speedup on slabs!).
  ! - Sorts active voxels via OpenMP 8-pass IEEE-754 radix sort.
  ! - Stores single-basin voxels in 1 int32; only boundary voxels (~3-5%) enter compact sparse pool.
  ! - Optionally merges discovered maxima within merge_tol (MIC) to suppress flat-grid duplicates.
  subroutine yt_partition_and_integrate(lat, nx, ny, nz, ref_grid, res, err, &
                                        extra_grids, rho_vac, merge_tol, basin_map_out)
    type(lattice_t), intent(in)    :: lat
    integer(i32),    intent(in)    :: nx, ny, nz
    real(dp),        intent(in)    :: ref_grid(nx, ny, nz)
    type(yt_results_t), intent(out) :: res
    type(error_t),   intent(inout) :: err
    real(dp),        intent(in), optional :: extra_grids(:,:,:,:)  ! (nx, ny, nz, n_extra)
    real(dp),        intent(in), optional :: rho_vac, merge_tol
    integer(i32),    intent(out), optional :: basin_map_out(nx, ny, nz)

    integer(i64) :: ntot, n_act, n_vac, n_bnd, v, k, nb_v, nxy, p0, p1, pool_used, pool_cap
    integer(i32) :: n_nb, nb_off(3, 26), ix, iy, iz, jx, jy, jz, d, n_up, b_id, nb, b_cap, istat
    integer(i32) :: n_loc, slot, m, n_ext, ie, nt, tid, n_raw_b, j, b_merge, b_canon
    real(dp) :: nb_wt(26), v_vac, mtol, dvox, f_cur, f_nb, flux_sum, inv_fsum, w_frac, vac_ref
    real(dp) :: s_cur(3), r_cur(3), dr_m(3), d2
    integer(i64), allocatable :: act_keys(:), act_idx(:), th_cnt(:), th_off(:)
    integer(i32), allocatable :: dom_basin(:), bnd_off(:), bnd_len(:), pool_bid(:), b_remap(:)
    real(dp),     allocatable :: pool_wt(:), ref_flat(:), attr_pos(:,:), attr_val(:)
    real(dp),     allocatable :: vol_tl(:,:), ref_tl(:,:), ext_tl(:,:,:)
    integer(i32) :: loc_bid(MAX_VOX_BASINS), up_bid(26)
    real(dp)     :: loc_wt(MAX_VOX_BASINS), up_flx(26)
    integer(i64) :: up_vox(26)
    logical      :: all_same, oob

    if (.not. lat%is_periodic .or. nx < 3_i32 .or. ny < 3_i32 .or. nz < 3_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "yt_partition_and_integrate requires periodic grid >= 3^3")
      return
    end if

    v_vac = DEFAULT_VAC_CUT; if (present(rho_vac))   v_vac = rho_vac
    mtol  = 0.0_dp;          if (present(merge_tol)) mtol  = max(0.0_dp, merge_tol)
    n_ext = 0_i32;           if (present(extra_grids)) n_ext = size(extra_grids, 4, kind=i32)

    nxy  = int(nx, i64) * int(ny, i64)
    ntot = nxy * int(nz, i64)
    dvox = lat%volume / real(ntot, dp)

    allocate(ref_flat(ntot), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate flat YT grid")
      return
    end if

    ! 1. OpenMP pass: flatten grid & count non-vacuum active voxels per thread
    nt = max(1_i32, omp_max_threads_safe())
    allocate(th_cnt(nt), th_off(nt))
    th_cnt  = 0_i64
    vac_ref = 0.0_dp

    !$omp parallel default(none) shared(nx, ny, nz, nxy, ref_grid, ref_flat, v_vac, th_cnt) &
    !$omp reduction(+:vac_ref) private(tid, ix, iy, iz, v, f_cur)
    tid = omp_thread_num_safe() + 1_i32
    !$omp do schedule(static)
    do iz = 1_i32, nz
      do iy = 1_i32, ny
        do ix = 1_i32, nx
          v = int(ix, i64) + int(iy - 1_i32, i64)*int(nx, i64) + int(iz - 1_i32, i64)*nxy
          f_cur = ref_grid(ix, iy, iz)
          ref_flat(v) = f_cur
          if (f_cur > v_vac) then
            th_cnt(tid) = th_cnt(tid) + 1_i64
          else
            vac_ref = vac_ref + f_cur
          end if
        end do
      end do
    end do
    !$omp end do
    !$omp end parallel

    n_act = sum(th_cnt)
    n_vac = ntot - n_act
    th_off(1) = 1_i64
    do tid = 2_i32, nt
      th_off(tid) = th_off(tid - 1_i32) + th_cnt(tid - 1_i32)
    end do

    res%n_active_voxels = n_act
    res%n_vacuum_voxels = n_vac
    res%vacuum_volume   = real(n_vac, dp) * dvox
    res%vacuum_ref_int  = vac_ref * dvox
    res%n_extra         = n_ext

    if (n_act == 0_i64) then
      deallocate(ref_flat, th_cnt, th_off)
      res%nbasins = 0_i32
      allocate(res%attractor_coords(3, 1), res%attractor_vals(1), res%volumes(1), &
               res%ref_integrals(1), res%extra_integrals(1, max(1_i32, n_ext)))
      if (present(basin_map_out)) basin_map_out = 0_i32
      call err%clear(); return
    end if

    allocate(act_keys(n_act), act_idx(n_act), stat=istat)
    if (istat /= 0) then
      deallocate(ref_flat, th_cnt, th_off)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate active YT voxel arrays")
      return
    end if

    ! Scatter active voxels with radix keys (OpenMP parallel)
    !$omp parallel default(none) shared(nx, ny, nz, nxy, ref_flat, v_vac, th_off, act_keys, act_idx) &
    !$omp private(tid, ix, iy, iz, v, k, f_cur)
    tid = omp_thread_num_safe() + 1_i32
    k   = th_off(tid)
    !$omp do schedule(static)
    do iz = 1_i32, nz
      do iy = 1_i32, ny
        do ix = 1_i32, nx
          v     = int(ix, i64) + int(iy - 1_i32, i64)*int(nx, i64) + int(iz - 1_i32, i64)*nxy
          f_cur = ref_flat(v)
          if (f_cur > v_vac) then
            act_keys(k) = dp_to_desc_radix_key(f_cur)
            act_idx(k)  = v
            k = k + 1_i64
          end if
        end do
      end do
    end do
    !$omp end do
    !$omp end parallel
    deallocate(th_cnt, th_off)

    ! 2. Parallel 8-pass IEEE-754 LSB radix sort (descending by density!)
    call parallel_radix_sort_i64(n_act, act_keys, act_idx, err)
    deallocate(act_keys)
    if (.not. err%is_ok()) then
      deallocate(ref_flat, act_idx); return
    end if

    ! 3. Yu-Trinkle descending weight propagation (sparse boundary pool -> minimal RAM)
    call build_yt_stencil(lat, nx, ny, nz, n_nb, nb_off, nb_wt)

    pool_cap = max(4096_i64, n_act / 4_i64)
    b_cap    = 64_i32
    allocate(dom_basin(ntot), bnd_off(ntot), bnd_len(ntot), &
             pool_bid(pool_cap), pool_wt(pool_cap), &
             attr_pos(3, b_cap), attr_val(b_cap), stat=istat)
    if (istat /= 0) then
      deallocate(ref_flat, act_idx)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate YT propagation buffers")
      return
    end if

    dom_basin = 0_i32
    bnd_off   = 0_i32
    bnd_len   = 0_i32
    pool_used = 0_i64
    n_bnd     = 0_i64
    n_raw_b   = 0_i32

    do k = 1_i64, n_act
      v     = act_idx(k)
      f_cur = ref_flat(v)
      iz    = int((v - 1_i64) / nxy, i32) + 1_i32
      iy    = int(mod(v - 1_i64, nxy) / int(nx, i64), i32) + 1_i32
      ix    = int(mod(v - 1_i64, int(nx, i64)), i32) + 1_i32

      n_up     = 0_i32
      flux_sum = 0.0_dp
      all_same = .true.
      b_id     = 0_i32

      do d = 1_i32, n_nb
        jx = ix + nb_off(1, d); jy = iy + nb_off(2, d); jz = iz + nb_off(3, d)
        oob = .false.
        if (lat%pbc(1)) then
          if (jx < 1_i32) jx = nx
          if (jx > nx)    jx = 1_i32
        else if (jx < 1_i32 .or. jx > nx) then
          oob = .true.
        end if
        if (lat%pbc(2)) then
          if (jy < 1_i32) jy = ny
          if (jy > ny)    jy = 1_i32
        else if (jy < 1_i32 .or. jy > ny) then
          oob = .true.
        end if
        if (lat%pbc(3)) then
          if (jz < 1_i32) jz = nz
          if (jz > nz)    jz = 1_i32
        else if (jz < 1_i32 .or. jz > nz) then
          oob = .true.
        end if
        if (oob) cycle

        nb_v = int(jx, i64) + int(jy - 1_i32, i64)*int(nx, i64) + int(jz - 1_i32, i64)*nxy
        f_nb = ref_flat(nb_v)
        if (f_nb > f_cur .and. dom_basin(nb_v) /= 0_i32) then
          n_up = n_up + 1_i32
          up_vox(n_up) = nb_v
          up_bid(n_up) = dom_basin(nb_v)
          up_flx(n_up) = (f_nb - f_cur) * nb_wt(d)
          flux_sum     = flux_sum + up_flx(n_up)
          if (dom_basin(nb_v) < 0_i32) then
            all_same = .false.
          else if (b_id == 0_i32) then
            b_id = dom_basin(nb_v)
          else if (dom_basin(nb_v) /= b_id) then
            all_same = .false.
          end if
        end if
      end do

      ! Rare fallback when 6-face orthogonal stencil finds no strictly higher neighbor:
      ! check 20 diagonal neighbors (handles diagonal saddles like cos(x)*cos(y)) and
      ! equal-value visited neighbors (prevents spurious maxima on flat plateaus).
      if (n_up == 0_i32) then
        block
          integer(i32) :: ddx, ddy, ddz, eq_bid
          real(dp) :: ds_d(3), dr_d(3), d2_d
          eq_bid = 0_i32
          do ddz = -1_i32, 1_i32
            jz = iz + ddz
            if (lat%pbc(3)) then
              if (jz < 1_i32) jz = nz
              if (jz > nz)    jz = 1_i32
            else if (jz < 1_i32 .or. jz > nz) then
              cycle
            end if
            do ddy = -1_i32, 1_i32
              jy = iy + ddy
              if (lat%pbc(2)) then
                if (jy < 1_i32) jy = ny
                if (jy > ny)    jy = 1_i32
              else if (jy < 1_i32 .or. jy > ny) then
                cycle
              end if
              do ddx = -1_i32, 1_i32
                if (ddx == 0_i32 .and. ddy == 0_i32 .and. ddz == 0_i32) cycle
                jx = ix + ddx
                if (lat%pbc(1)) then
                  if (jx < 1_i32) jx = nx
                  if (jx > nx)    jx = 1_i32
                else if (jx < 1_i32 .or. jx > nx) then
                  cycle
                end if
                nb_v = int(jx, i64) + int(jy - 1_i32, i64)*int(nx, i64) + int(jz - 1_i32, i64)*nxy
                if (dom_basin(nb_v) == 0_i32) cycle
                f_nb = ref_flat(nb_v)
                if (f_nb > f_cur) then
                  ds_d = [real(ddx, dp)/real(nx, dp), real(ddy, dp)/real(ny, dp), real(ddz, dp)/real(nz, dp)]
                  dr_d = lattice_frac_to_cart(lat, ds_d)
                  d2_d = max(dot_product(dr_d, dr_d), 1.0e-30_dp)
                  n_up = n_up + 1_i32
                  up_vox(n_up) = nb_v
                  up_bid(n_up) = dom_basin(nb_v)
                  up_flx(n_up) = (f_nb - f_cur) / d2_d
                  flux_sum     = flux_sum + up_flx(n_up)
                  if (dom_basin(nb_v) < 0_i32) then
                    all_same = .false.
                  else if (b_id == 0_i32) then
                    b_id = dom_basin(nb_v)
                  else if (dom_basin(nb_v) /= b_id) then
                    all_same = .false.
                  end if
                else if (abs(f_nb - f_cur) <= 1.0e-15_dp * max(1.0_dp, abs(f_cur)) .and. &
                         eq_bid == 0_i32 .and. dom_basin(nb_v) > 0_i32) then
                  eq_bid = dom_basin(nb_v)
                end if
              end do
            end do
          end do
          if (n_up == 0_i32 .and. eq_bid > 0_i32) then
            dom_basin(v) = eq_bid
            cycle
          end if
        end block
      end if

      if (n_up == 0_i32) then
        ! New discrete local maximum!
        s_cur = [real(ix - 1_i32, dp) / real(nx, dp), &
                 real(iy - 1_i32, dp) / real(ny, dp), &
                 real(iz - 1_i32, dp) / real(nz, dp)]
        r_cur = lattice_frac_to_cart(lat, s_cur)
        b_merge = 0_i32
        if (mtol > 0.0_dp) then
          do j = 1_i32, n_raw_b
            call lattice_mic_vec(lat, r_cur, attr_pos(:, j), dr_m)
            d2 = dot_product(dr_m, dr_m)
            if (d2 <= mtol * mtol) then
              b_merge = j; exit
            end if
          end do
        end if
        if (b_merge > 0_i32) then
          dom_basin(v) = b_merge
        else
          if (n_raw_b == b_cap) then
            block
              real(dp), allocatable :: tp(:,:), tv(:)
              allocate(tp(3, 2_i32*b_cap), tv(2_i32*b_cap))
              tp(:, 1:b_cap) = attr_pos; call move_alloc(tp, attr_pos)
              tv(1:b_cap)    = attr_val; call move_alloc(tv, attr_val)
              b_cap = 2_i32 * b_cap
            end block
          end if
          n_raw_b = n_raw_b + 1_i32
          attr_pos(:, n_raw_b) = r_cur
          attr_val(n_raw_b)    = f_cur
          dom_basin(v)         = n_raw_b
        end if
      else if (all_same .and. b_id > 0_i32) then
        ! Fast interior voxel (95%+ of grid): single int32 assignment!
        dom_basin(v) = b_id
      else
        ! Boundary voxel: accumulate weighted basin fractions from higher neighbors
        inv_fsum = 1.0_dp / max(flux_sum, 1.0e-300_dp)
        n_loc = 0_i32
        do d = 1_i32, n_up
          w_frac = up_flx(d) * inv_fsum
          if (up_bid(d) > 0_i32) then
            call add_local_weight(loc_bid, loc_wt, n_loc, up_bid(d), w_frac)
          else
            nb_v = up_vox(d)
            p0   = int(bnd_off(nb_v), i64)
            p1   = p0 + int(bnd_len(nb_v), i64) - 1_i64
            do m = int(p0, i32), int(p1, i32)
              call add_local_weight(loc_bid, loc_wt, n_loc, pool_bid(m), w_frac * pool_wt(m))
            end do
          end if
        end do

        if (n_loc == 1_i32) then
          dom_basin(v) = loc_bid(1)
        else
          if (pool_used + int(n_loc, i64) > pool_cap) then
            block
              integer(i32), allocatable :: tb(:)
              real(dp),     allocatable :: tw(:)
              integer(i64) :: new_cap
              new_cap = max(pool_cap * 2_i64, pool_used + int(n_loc, i64) + 1024_i64)
              allocate(tb(new_cap), tw(new_cap))
              tb(1:pool_used) = pool_bid(1:pool_used); call move_alloc(tb, pool_bid)
              tw(1:pool_used) = pool_wt(1:pool_used);  call move_alloc(tw, pool_wt)
              pool_cap = new_cap
            end block
          end if
          dom_basin(v) = -1_i32
          bnd_off(v)   = int(pool_used + 1_i64, i32)
          bnd_len(v)   = n_loc
          do m = 1_i32, n_loc
            pool_bid(pool_used + int(m, i64)) = loc_bid(m)
            pool_wt(pool_used + int(m, i64))  = loc_wt(m)
          end do
          pool_used = pool_used + int(n_loc, i64)
          n_bnd     = n_bnd + 1_i64
        end if
      end if
    end do

    nb = n_raw_b
    res%nbasins           = nb
    res%n_boundary_voxels = n_bnd
    allocate(res%attractor_coords(3, max(1_i32, nb)), res%attractor_vals(max(1_i32, nb)), &
             res%volumes(max(1_i32, nb)), res%ref_integrals(max(1_i32, nb)), &
             res%extra_integrals(max(1_i32, nb), max(1_i32, n_ext)), &
             b_remap(max(1_i32, nb)))
    if (nb > 0_i32) then
      res%attractor_coords(:, 1:nb) = attr_pos(:, 1:nb)
      res%attractor_vals(1:nb)      = attr_val(1:nb)
    end if
    res%volumes = 0.0_dp; res%ref_integrals = 0.0_dp; res%extra_integrals = 0.0_dp

    ! 4. OpenMP parallel integration of reference grid + all extra grids in one pass!
    allocate(vol_tl(max(1_i32, nb), nt), ref_tl(max(1_i32, nb), nt), &
             ext_tl(max(1_i32, nb), max(1_i32, n_ext), nt))
    vol_tl = 0.0_dp; ref_tl = 0.0_dp; ext_tl = 0.0_dp

    !$omp parallel default(none) &
    !$omp shared(n_act, act_idx, dom_basin, bnd_off, bnd_len, pool_bid, pool_wt, &
    !$omp        ref_flat, extra_grids, n_ext, nx, ny, nxy, dvox, vol_tl, ref_tl, ext_tl) &
    !$omp private(tid, k, v, b_id, f_cur, p0, p1, m, slot, w_frac, ix, iy, iz, ie)
    tid = omp_thread_num_safe() + 1_i32
    !$omp do schedule(static)
    do k = 1_i64, n_act
      v     = act_idx(k)
      b_id  = dom_basin(v)
      f_cur = ref_flat(v)
      if (n_ext > 0_i32) then
        iz = int((v - 1_i64) / nxy, i32) + 1_i32
        iy = int(mod(v - 1_i64, nxy) / int(nx, i64), i32) + 1_i32
        ix = int(mod(v - 1_i64, int(nx, i64)), i32) + 1_i32
      end if

      if (b_id > 0_i32) then
        vol_tl(b_id, tid) = vol_tl(b_id, tid) + dvox
        ref_tl(b_id, tid) = ref_tl(b_id, tid) + dvox * f_cur
        do ie = 1_i32, n_ext
          ext_tl(b_id, ie, tid) = ext_tl(b_id, ie, tid) + dvox * extra_grids(ix, iy, iz, ie)
        end do
      else if (b_id < 0_i32) then
        p0 = int(bnd_off(v), i64)
        p1 = p0 + int(bnd_len(v), i64) - 1_i64
        do m = int(p0, i32), int(p1, i32)
          slot   = pool_bid(m)
          w_frac = dvox * pool_wt(m)
          vol_tl(slot, tid) = vol_tl(slot, tid) + w_frac
          ref_tl(slot, tid) = ref_tl(slot, tid) + w_frac * f_cur
          do ie = 1_i32, n_ext
            ext_tl(slot, ie, tid) = ext_tl(slot, ie, tid) + w_frac * extra_grids(ix, iy, iz, ie)
          end do
        end do
      end if
    end do
    !$omp end do
    !$omp end parallel

    do tid = 1_i32, nt
      if (nb > 0_i32) then
        res%volumes(1:nb)       = res%volumes(1:nb)       + vol_tl(1:nb, tid)
        res%ref_integrals(1:nb) = res%ref_integrals(1:nb) + ref_tl(1:nb, tid)
        if (n_ext > 0_i32) then
          res%extra_integrals(1:nb, 1:n_ext) = res%extra_integrals(1:nb, 1:n_ext) + &
                                               ext_tl(1:nb, 1:n_ext, tid)
        end if
      end if
    end do

    if (present(basin_map_out)) then
      !$omp parallel do collapse(2) default(none) &
      !$omp shared(nx, ny, nz, nxy, dom_basin, bnd_off, bnd_len, pool_bid, pool_wt, basin_map_out) &
      !$omp private(ix, iy, iz, v, b_id, p0, p1, m, b_canon, w_frac) schedule(static)
      do iz = 1_i32, nz
        do iy = 1_i32, ny
          do ix = 1_i32, nx
            v    = int(ix, i64) + int(iy - 1_i32, i64)*int(nx, i64) + int(iz - 1_i32, i64)*nxy
            b_id = dom_basin(v)
            if (b_id >= 0_i32) then
              basin_map_out(ix, iy, iz) = b_id
            else
              p0 = int(bnd_off(v), i64); p1 = p0 + int(bnd_len(v), i64) - 1_i64
              b_canon = pool_bid(p0); w_frac = pool_wt(p0)
              do m = int(p0 + 1_i64, i32), int(p1, i32)
                if (pool_wt(m) > w_frac) then
                  w_frac = pool_wt(m); b_canon = pool_bid(m)
                end if
              end do
              basin_map_out(ix, iy, iz) = b_canon
            end if
          end do
        end do
      end do
      !$omp end parallel do
    end if

    deallocate(ref_flat, act_idx, dom_basin, bnd_off, bnd_len, pool_bid, pool_wt, &
               attr_pos, attr_val, vol_tl, ref_tl, ext_tl, b_remap)
    call err%clear()
  end subroutine yt_partition_and_integrate

  pure subroutine add_local_weight(bids, wts, n_loc, bid, wt)
    integer(i32), intent(inout) :: bids(MAX_VOX_BASINS), n_loc
    real(dp),     intent(inout) :: wts(MAX_VOX_BASINS)
    integer(i32), intent(in)    :: bid
    real(dp),     intent(in)    :: wt
    integer(i32) :: i
    do i = 1_i32, n_loc
      if (bids(i) == bid) then
        wts(i) = wts(i) + wt
        return
      end if
    end do
    if (n_loc < MAX_VOX_BASINS) then
      n_loc = n_loc + 1_i32
      bids(n_loc) = bid
      wts(n_loc)  = wt
    end if
  end subroutine add_local_weight

end module librsbint_yt_grid
