module librsbint_one_electron
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_constants,   only: PI, TWO_PI
  use librsbint_errors,      only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_labels,      only: CLASS_OK, BASIN_AMBIGUOUS
  use librsbint_basis,       only: gaussian_basis_t
  use librsbint_orbitals,    only: electronic_state_t
  use librsbint_density,     only: eval_density_batch
  use librsbint_derivatives, only: kinetic_lap_from_tau
  use librsbint_field_api,   only: field_t, field_eval_batch
  use librsbint_cell,        only: CELL_STATE_INTERIOR
  use librsbint_partition,   only: partition_t
  use librsbint_classifier,  only: classify_point
  use librsbint_gauss_rules, only: gauss_legendre_01, box_duffy_point_rule
  use librsbint_adaptive,    only: quadrature_t
  use librsbint_omp_utils,   only: omp_max_threads_safe, omp_thread_num_safe
  use librsbint_mpi_context, only: mpi_context_t, mpi_allreduce_sum_1d_dp, &
                                   mpi_allreduce_sum_2d_dp, mpi_allreduce_sum_scalar_dp
  implicit none
  private

  type, public :: one_electron_results_t
    integer(i32) :: nbasins = 0_i32
    integer(i32) :: natom   = 0_i32
    integer(i64), allocatable :: basin_ids(:)
    real(dp),     allocatable :: pop_alpha(:)     ! (nbasins)
    real(dp),     allocatable :: pop_beta(:)      ! (nbasins)
    real(dp),     allocatable :: populations(:)   ! (nbasins)
    real(dp),     allocatable :: kinetic_tau(:)   ! (nbasins) positive-definite tau
    real(dp),     allocatable :: kinetic_lap(:)   ! (nbasins) Laplacian form K = tau - (1/4) lap(rho)
    real(dp),     allocatable :: v_en(:,:)        ! (nbasins, natom)
    real(dp),     allocatable :: dipoles(:,:)     ! (3, nbasins)  integral_A r * rho dr
    real(dp),     allocatable :: volumes(:)       ! (nbasins)     volume inside rho >= 1e-3 a.u.
    real(dp),     allocatable :: box_volumes(:)   ! (nbasins)     full computational-box volume
    real(dp) :: total_electrons       = 0.0_dp
    real(dp) :: unassigned_electrons  = 0.0_dp
    real(dp) :: tail_electrons        = 0.0_dp
    real(dp) :: total_kinetic_tau     = 0.0_dp
    real(dp) :: total_kinetic_lap     = 0.0_dp
    real(dp) :: total_v_en            = 0.0_dp
  end type one_electron_results_t

  public :: select_molecular_domain, audit_domain_tail, collect_unique_basins
  public :: integrate_scalar_over_quad, integrate_one_electron

contains

  ! Choose finite cubic root box around molecular coordinates using Gaussian slowest exponent
  pure subroutine select_molecular_domain(coords, alpha_min, eps_tail, bbox_min, bbox_max)
    real(dp), intent(in)  :: coords(:,:), alpha_min, eps_tail
    real(dp), intent(out) :: bbox_min(3), bbox_max(3)
    real(dp) :: pad, a_eff, cmin(3), cmax(3)

    a_eff = max(alpha_min, 1.0e-3_dp)
    ! Conservative Gaussian density tail padding: rho ~ exp(-2 * a_eff * R^2) ~ eps_tail
    pad = sqrt(max(4.0_dp, -log(max(eps_tail, 1.0e-15_dp)) / (2.0_dp * a_eff)))
    pad = max(5.0_dp, min(pad, 16.0_dp))

    cmin(1) = minval(coords(1, :)); cmax(1) = maxval(coords(1, :))
    cmin(2) = minval(coords(2, :)); cmax(2) = maxval(coords(2, :))
    cmin(3) = minval(coords(3, :)); cmax(3) = maxval(coords(3, :))

    bbox_min = cmin - pad
    bbox_max = cmax + pad
  end subroutine select_molecular_domain

  ! A posteriori outer-shell spherical quadrature auditing omitted electron density outside root cube
  subroutine audit_domain_tail(basis, state, root_min, root_side, tail_electrons)
    type(gaussian_basis_t),   intent(in)  :: basis
    type(electronic_state_t), intent(in)  :: state
    real(dp),                 intent(in)  :: root_min(3), root_side
    real(dp),                 intent(out) :: tail_electrons

    integer(i32), parameter :: NR = 12_i32, NTH = 8_i32, NPH = 12_i32
    real(dp) :: xr(NR), wr(NR), xt(NTH), wt(NTH), xp(NPH), wp(NPH)
    real(dp) :: ctr(3), r_in, r_out, r, costh, sinth, phi, w_sph, pt(3)
    real(dp), allocatable :: pts(:,:), wts(:), ra(:), rb(:)
    integer(i32) :: ir, it, ip, n_out, max_n

    ctr   = root_min + 0.5_dp * root_side
    r_in  = 0.5_dp * root_side
    r_out = r_in + min(15.0_dp, 5.0_dp / sqrt(max(basis%alpha_min, 1.0e-3_dp)))

    call gauss_legendre_01(NR,  xr, wr)
    call gauss_legendre_01(NTH, xt, wt)
    call gauss_legendre_01(NPH, xp, wp)

    max_n = NR * NTH * NPH
    allocate(pts(3, max_n), wts(max_n))
    n_out = 0_i32

    do ir = 1_i32, NR
      r = r_in + xr(ir) * (r_out - r_in)
      do it = 1_i32, NTH
        costh = -1.0_dp + 2.0_dp * xt(it)
        sinth = sqrt(max(0.0_dp, 1.0_dp - costh * costh))
        do ip = 1_i32, NPH
          phi = TWO_PI * xp(ip)
          pt(1) = ctr(1) + r * sinth * cos(phi)
          pt(2) = ctr(2) + r * sinth * sin(phi)
          pt(3) = ctr(3) + r * costh
          ! Count only points strictly outside the computational cube
          if (any(pt < root_min) .or. any(pt > root_min + root_side)) then
            w_sph = (r_out - r_in) * wr(ir) * (r * r) * (2.0_dp * wt(it)) * (TWO_PI * wp(ip))
            n_out = n_out + 1_i32
            pts(:, n_out) = pt
            wts(n_out)    = w_sph
          end if
        end do
      end do
    end do

    tail_electrons = 0.0_dp
    if (n_out > 0_i32) then
      allocate(ra(n_out), rb(n_out))
      call eval_density_batch(basis, state, pts(:, 1:n_out), ra, rb)
      tail_electrons = sum(wts(1:n_out) * (ra + rb))
      deallocate(ra, rb)
    end if
    deallocate(pts, wts)
  end subroutine audit_domain_tail

  ! Collect unique sorted positive basin IDs present in a quadrature point cloud
  subroutine collect_unique_basins(quad, basin_ids, nbasins)
    type(quadrature_t), intent(in) :: quad
    integer(i64), allocatable, intent(out) :: basin_ids(:)
    integer(i32), intent(out) :: nbasins

    integer(i64) :: q, bid, tmp
    integer(i32) :: k, cap, i, j
    integer(i64), allocatable :: buf(:), buf2(:)
    logical :: found

    cap = 16_i32
    nbasins = 0_i32
    allocate(buf(cap))

    do q = 1_i64, quad%nq
      bid = quad%basin_id(q)
      if (quad%status(q) /= CLASS_OK .or. bid <= 0_i64) cycle
      found = .false.
      do k = 1_i32, nbasins
        if (buf(k) == bid) then
          found = .true.; exit
        end if
      end do
      if (.not. found) then
        if (nbasins == cap) then
          allocate(buf2(2_i32 * cap))
          buf2(1:cap) = buf(1:cap)
          call move_alloc(buf2, buf)
          cap = 2_i32 * cap
        end if
        nbasins = nbasins + 1_i32
        buf(nbasins) = bid
      end if
    end do

    ! Sort ascending for deterministic basin ordering
    do i = 1_i32, nbasins - 1_i32
      do j = i + 1_i32, nbasins
        if (buf(j) < buf(i)) then
          tmp = buf(i); buf(i) = buf(j); buf(j) = tmp
        end if
      end do
    end do

    allocate(basin_ids(max(1_i32, nbasins)))
    if (nbasins > 0_i32) basin_ids(1:nbasins) = buf(1:nbasins)
    deallocate(buf)
  end subroutine collect_unique_basins

  pure integer(i32) function find_basin_slot(basin_ids, nbasins, bid) result(slot)
    integer(i64), intent(in) :: basin_ids(:), bid
    integer(i32), intent(in) :: nbasins
    integer(i32) :: lo, hi, mid
    slot = 0_i32
    lo = 1_i32
    hi = nbasins
    do while (lo <= hi)
      mid = (lo + hi) / 2_i32
      if (basin_ids(mid) == bid) then
        slot = mid; return
      else if (basin_ids(mid) < bid) then
        lo = mid + 1_i32
      else
        hi = mid - 1_i32
      end if
    end do
  end function find_basin_slot

  ! Integrate a scalar field (or constant 1.0 when fld is absent) per basin over quadrature_t
  subroutine integrate_scalar_over_quad(quad, basin_ids, nbasins, basin_vals, unassigned_val, err, fld)
    type(quadrature_t), intent(in) :: quad
    integer(i64), allocatable, intent(out) :: basin_ids(:)
    integer(i32), intent(out) :: nbasins
    real(dp),     allocatable, intent(out) :: basin_vals(:)
    real(dp),     intent(out) :: unassigned_val
    type(error_t), intent(inout) :: err
    type(field_t), intent(in), optional :: fld

    integer(i64), parameter :: CHUNK = 1024_i64
    integer(i64) :: q0, q1, nchunk, q
    integer(i32) :: slot
    real(dp), allocatable :: fvals(:)

    call collect_unique_basins(quad, basin_ids, nbasins)
    allocate(basin_vals(max(1_i32, nbasins)))
    basin_vals     = 0.0_dp
    unassigned_val = 0.0_dp
    if (quad%nq == 0_i64) then
      call err%clear(); return
    end if

    allocate(fvals(CHUNK))
    q0 = 1_i64
    do while (q0 <= quad%nq)
      q1 = min(quad%nq, q0 + CHUNK - 1_i64)
      nchunk = q1 - q0 + 1_i64
      if (present(fld)) then
        call field_eval_batch(fld, quad%x(:, q0:q1), fvals(1:nchunk), err=err)
        if (.not. err%is_ok()) then
          deallocate(fvals); return
        end if
      else
        fvals(1:nchunk) = 1.0_dp
      end if

      do q = 1_i64, nchunk
        if (quad%status(q0 + q - 1_i64) == CLASS_OK .and. quad%basin_id(q0 + q - 1_i64) > 0_i64) then
          slot = find_basin_slot(basin_ids, nbasins, quad%basin_id(q0 + q - 1_i64))
          if (slot > 0_i32) basin_vals(slot) = basin_vals(slot) + quad%w(q0 + q - 1_i64) * fvals(q)
        else if (quad%basin_id(q0 + q - 1_i64) == BASIN_AMBIGUOUS) then
          unassigned_val = unassigned_val + quad%w(q0 + q - 1_i64) * fvals(q)
        end if
      end do
      q0 = q1 + 1_i64
    end do

    deallocate(fvals)
    call err%clear()
  end subroutine integrate_scalar_over_quad

  ! Single-traversal 1e integration for populations, kinetic (tau & Laplacian gauge),
  ! dipoles, and singularity-corrected electron-nuclear attraction V_en(A, K)
  subroutine integrate_one_electron(quad, part, basis, state, natom, nuc_charges, nuc_coords, &
                                    res, err, duffy_order, raw_basin_ids_in, raw_to_group_in, &
                                    n_groups_in, mpi_ctx)
    type(quadrature_t),       intent(in)  :: quad
    type(partition_t),        intent(in)  :: part
    type(gaussian_basis_t),   intent(in)  :: basis
    type(electronic_state_t), intent(in)  :: state
    integer(i32),             intent(in)  :: natom
    real(dp),                 intent(in)  :: nuc_charges(natom), nuc_coords(3, natom)
    type(one_electron_results_t), intent(out) :: res
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in), optional :: duffy_order
    integer(i64),             intent(in), optional :: raw_basin_ids_in(:)
    integer(i32),             intent(in), optional :: raw_to_group_in(:), n_groups_in
    type(mpi_context_t),      intent(in), optional :: mpi_ctx

    integer(i32) :: nb, nb_raw, nt, tid, ic, k, q_loc, npts_c, slot, dord, n_duffy, st_d
    integer(i32) :: rank, nprocs, raw_slot
    integer(i64) :: q0, q1, bid_d
    real(dp) :: w_q, rho_tot, tau_tot, lap_tot, k_tot, dist, r_cut, conf_d
    real(dp), allocatable :: pa_tl(:,:), pb_tl(:,:), kt_tl(:,:), kl_tl(:,:), dip_tl(:,:,:)
    real(dp), allocatable :: vol_tl(:,:), bvol_tl(:,:)
    real(dp), allocatable :: ven_tl(:,:,:), unass_tl(:)
    real(dp), allocatable :: ra(:), rb(:), ta(:), tb(:), la(:), lb(:)
    real(dp), allocatable :: dpts(:,:), dwts(:), dra(:), drb(:)
    integer(i64), allocatable :: lookup_ids(:)
    integer(i32), allocatable :: lookup_map(:)
    logical :: near_nuc, any_err, use_groups
    type(error_t) :: local_err
    real(dp) :: unass_glob

    dord = 6_i32; if (present(duffy_order)) dord = duffy_order

    use_groups = present(raw_basin_ids_in) .and. present(raw_to_group_in) .and. present(n_groups_in)
    if (use_groups) then
      nb_raw = size(raw_basin_ids_in, kind=i32)
      nb     = n_groups_in
      allocate(res%basin_ids(max(1_i32, nb)), lookup_ids(max(1_i32, nb_raw)), lookup_map(max(1_i32, nb_raw)))
      do k = 1_i32, nb
        res%basin_ids(k) = int(k, i64)
      end do
      if (nb_raw > 0_i32) then
        lookup_ids(1:nb_raw) = raw_basin_ids_in(1:nb_raw)
        lookup_map(1:nb_raw) = raw_to_group_in(1:nb_raw)
      end if
    else
      call collect_unique_basins(quad, res%basin_ids, nb)
      nb_raw = nb
      allocate(lookup_ids(max(1_i32, nb)), lookup_map(max(1_i32, nb)))
      if (nb > 0_i32) then
        lookup_ids(1:nb) = res%basin_ids(1:nb)
        do k = 1_i32, nb
          lookup_map(k) = k
        end do
      end if
    end if
    res%nbasins = nb
    res%natom   = natom

    rank   = 0_i32
    nprocs = 1_i32
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank   = mpi_ctx%rank
        nprocs = mpi_ctx%nprocs
      end if
    end if

    allocate(res%pop_alpha(max(1_i32, nb)), res%pop_beta(max(1_i32, nb)), &
             res%populations(max(1_i32, nb)), res%kinetic_tau(max(1_i32, nb)), &
             res%kinetic_lap(max(1_i32, nb)), res%v_en(max(1_i32, nb), natom), &
             res%dipoles(3, max(1_i32, nb)), res%volumes(max(1_i32, nb)), &
             res%box_volumes(max(1_i32, nb)))

    res%pop_alpha   = 0.0_dp; res%pop_beta    = 0.0_dp; res%populations = 0.0_dp
    res%kinetic_tau = 0.0_dp; res%kinetic_lap = 0.0_dp
    res%v_en        = 0.0_dp; res%dipoles     = 0.0_dp
    res%volumes     = 0.0_dp; res%box_volumes = 0.0_dp
    res%unassigned_electrons = 0.0_dp

    if (quad%ncells <= 0_i32 .or. nb == 0_i32) then
      deallocate(lookup_ids, lookup_map)
      call audit_domain_tail(basis, state, quad%root_min, quad%root_side, res%tail_electrons)
      call err%clear(); return
    end if

    nt = omp_max_threads_safe()
    allocate(pa_tl(nb, nt), pb_tl(nb, nt), kt_tl(nb, nt), kl_tl(nb, nt), &
             dip_tl(3, nb, nt), vol_tl(nb, nt), bvol_tl(nb, nt), &
             ven_tl(nb, natom, nt), unass_tl(nt))
    pa_tl = 0.0_dp; pb_tl = 0.0_dp; kt_tl = 0.0_dp; kl_tl = 0.0_dp
    dip_tl = 0.0_dp; vol_tl = 0.0_dp; bvol_tl = 0.0_dp; ven_tl = 0.0_dp; unass_tl = 0.0_dp
    any_err = .false.

    !$omp parallel default(none) &
    !$omp shared(quad, part, basis, state, natom, nuc_charges, nuc_coords, nb, nb_raw, dord, &
    !$omp        lookup_ids, lookup_map, rank, nprocs, &
    !$omp        pa_tl, pb_tl, kt_tl, kl_tl, dip_tl, vol_tl, bvol_tl, ven_tl, unass_tl, any_err) &
    !$omp private(tid, ic, q0, q1, npts_c, ra, rb, ta, tb, la, lb, q_loc, raw_slot, slot, w_q, &
    !$omp         rho_tot, tau_tot, lap_tot, k_tot, k, dist, r_cut, near_nuc, &
    !$omp         n_duffy, dpts, dwts, dra, drb, bid_d, conf_d, st_d, local_err)
    tid = omp_thread_num_safe() + 1_i32
    call local_err%clear()

    !$omp do schedule(dynamic, 4)
    do ic = rank + 1_i32, quad%ncells, nprocs
      q0 = quad%cell_offsets(ic)
      q1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      npts_c = int(q1 - q0 + 1_i64, i32)
      if (npts_c <= 0_i32) cycle

      allocate(ra(npts_c), rb(npts_c), ta(npts_c), tb(npts_c), la(npts_c), lb(npts_c))
      call eval_density_batch(basis, state, quad%x(:, q0:q1), ra, rb, &
                              tau_a=ta, tau_b=tb, lap_a=la, lap_b=lb)

      ! 1. Smooth 1e observables (populations, kinetic, dipoles)
      do q_loc = 1_i32, npts_c
        w_q     = quad%w(q0 + q_loc - 1_i64)
        rho_tot = ra(q_loc) + rb(q_loc)
        tau_tot = ta(q_loc) + tb(q_loc)
        lap_tot = la(q_loc) + lb(q_loc)
        k_tot   = kinetic_lap_from_tau(tau_tot, lap_tot)

        if (quad%status(q0 + q_loc - 1_i64) == CLASS_OK .and. quad%basin_id(q0 + q_loc - 1_i64) > 0_i64) then
          raw_slot = find_basin_slot(lookup_ids, nb_raw, quad%basin_id(q0 + q_loc - 1_i64))
          slot = 0_i32
          if (raw_slot > 0_i32) slot = lookup_map(raw_slot)
          if (slot > 0_i32 .and. slot <= nb) then
            pa_tl(slot, tid) = pa_tl(slot, tid) + w_q * ra(q_loc)
            pb_tl(slot, tid) = pb_tl(slot, tid) + w_q * rb(q_loc)
            kt_tl(slot, tid) = kt_tl(slot, tid) + w_q * tau_tot
            kl_tl(slot, tid) = kl_tl(slot, tid) + w_q * k_tot
            dip_tl(:, slot, tid) = dip_tl(:, slot, tid) + w_q * rho_tot * quad%x(:, q0 + q_loc - 1_i64)
            bvol_tl(slot, tid) = bvol_tl(slot, tid) + w_q
            if (rho_tot >= 1.0e-3_dp) vol_tl(slot, tid) = vol_tl(slot, tid) + w_q
          end if
        else if (quad%basin_id(q0 + q_loc - 1_i64) == BASIN_AMBIGUOUS) then
          unass_tl(tid) = unass_tl(tid) + w_q * rho_tot
        end if
      end do

      ! 2. Electron-nuclear attraction V_en(A, K) with 6-pyramid Duffy rule when nucleus K is near/inside cell
      do k = 1_i32, natom
        if (nuc_charges(k) <= 0.0_dp) cycle
        ! Check if nucleus K lies inside or within 0.25*side of this cell
        r_cut = 0.25_dp * quad%cells(ic)%side
        near_nuc = all(nuc_coords(:, k) >= quad%cells(ic)%xmin - r_cut) .and. &
                   all(nuc_coords(:, k) <= quad%cells(ic)%xmax + r_cut)

        if (near_nuc) then
          call box_duffy_point_rule(quad%cells(ic)%xmin, quad%cells(ic)%xmax, &
                                    nuc_coords(:, k), dord, n_duffy, dpts, dwts)
          if (n_duffy > 0_i32) then
            allocate(dra(n_duffy), drb(n_duffy))
            call eval_density_batch(basis, state, dpts(:, 1:n_duffy), dra, drb)
            do q_loc = 1_i32, n_duffy
              dist = sqrt(sum((dpts(:, q_loc) - nuc_coords(:, k))**2))
              if (dist <= 1.0e-15_dp) cycle
              if (quad%cells(ic)%state == CELL_STATE_INTERIOR .and. quad%cells(ic)%basin_id > 0_i64) then
                bid_d = quad%cells(ic)%basin_id
                st_d  = CLASS_OK
              else
                call classify_point(part, dpts(:, q_loc), bid_d, conf_d, st_d, local_err)
                if (.not. local_err%is_ok()) then
                  !$omp atomic write
                  any_err = .true.
                end if
              end if
              if (st_d == CLASS_OK .and. bid_d > 0_i64) then
                raw_slot = find_basin_slot(lookup_ids, nb_raw, bid_d)
                slot = 0_i32
                if (raw_slot > 0_i32) slot = lookup_map(raw_slot)
                if (slot > 0_i32 .and. slot <= nb) then
                  ven_tl(slot, k, tid) = ven_tl(slot, k, tid) - &
                    nuc_charges(k) * dwts(q_loc) * (dra(q_loc) + drb(q_loc)) / dist
                end if
              end if
            end do
            deallocate(dra, drb)
          end if
          deallocate(dpts, dwts)
        else
          ! Far cell: smooth integrand on existing quadrature nodes
          do q_loc = 1_i32, npts_c
            if (quad%status(q0 + q_loc - 1_i64) == CLASS_OK .and. quad%basin_id(q0 + q_loc - 1_i64) > 0_i64) then
              raw_slot = find_basin_slot(lookup_ids, nb_raw, quad%basin_id(q0 + q_loc - 1_i64))
              slot = 0_i32
              if (raw_slot > 0_i32) slot = lookup_map(raw_slot)
              if (slot > 0_i32 .and. slot <= nb) then
                dist = sqrt(sum((quad%x(:, q0 + q_loc - 1_i64) - nuc_coords(:, k))**2))
                if (dist > 1.0e-15_dp) then
                  ven_tl(slot, k, tid) = ven_tl(slot, k, tid) - &
                    nuc_charges(k) * quad%w(q0 + q_loc - 1_i64) * (ra(q_loc) + rb(q_loc)) / dist
                end if
              end if
            end if
          end do
        end if
      end do

      deallocate(ra, rb, ta, tb, la, lb)
    end do
    !$omp end do
    !$omp end parallel

    if (any_err) then
      deallocate(pa_tl, pb_tl, kt_tl, kl_tl, dip_tl, vol_tl, bvol_tl, ven_tl, unass_tl, lookup_ids, lookup_map)
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Error during Duffy nuclear singularity classification")
      return
    end if

    ! Deterministic reduction across thread-local accumulators
    do tid = 1_i32, nt
      res%pop_alpha            = res%pop_alpha            + pa_tl(:, tid)
      res%pop_beta             = res%pop_beta             + pb_tl(:, tid)
      res%kinetic_tau          = res%kinetic_tau          + kt_tl(:, tid)
      res%kinetic_lap          = res%kinetic_lap          + kl_tl(:, tid)
      res%dipoles              = res%dipoles              + dip_tl(:, :, tid)
      res%volumes              = res%volumes              + vol_tl(:, tid)
      res%box_volumes          = res%box_volumes          + bvol_tl(:, tid)
      res%v_en                 = res%v_en                 + ven_tl(:, :, tid)
      res%unassigned_electrons = res%unassigned_electrons + unass_tl(tid)
    end do
    deallocate(pa_tl, pb_tl, kt_tl, kl_tl, dip_tl, vol_tl, bvol_tl, ven_tl, unass_tl, lookup_ids, lookup_map)

    if (present(mpi_ctx)) then
      call mpi_allreduce_sum_1d_dp(mpi_ctx, res%pop_alpha, err);   if (.not. err%is_ok()) return
      call mpi_allreduce_sum_1d_dp(mpi_ctx, res%pop_beta, err);    if (.not. err%is_ok()) return
      call mpi_allreduce_sum_1d_dp(mpi_ctx, res%kinetic_tau, err); if (.not. err%is_ok()) return
      call mpi_allreduce_sum_1d_dp(mpi_ctx, res%kinetic_lap, err); if (.not. err%is_ok()) return
      call mpi_allreduce_sum_2d_dp(mpi_ctx, res%dipoles, err);     if (.not. err%is_ok()) return
      call mpi_allreduce_sum_1d_dp(mpi_ctx, res%volumes, err);     if (.not. err%is_ok()) return
      call mpi_allreduce_sum_1d_dp(mpi_ctx, res%box_volumes, err); if (.not. err%is_ok()) return
      call mpi_allreduce_sum_2d_dp(mpi_ctx, res%v_en, err);        if (.not. err%is_ok()) return
      call mpi_allreduce_sum_scalar_dp(mpi_ctx, res%unassigned_electrons, unass_glob, err)
      if (.not. err%is_ok()) return
      res%unassigned_electrons = unass_glob
    end if

    res%populations       = res%pop_alpha + res%pop_beta
    res%total_electrons   = sum(res%populations)
    res%total_kinetic_tau = sum(res%kinetic_tau)
    res%total_kinetic_lap = sum(res%kinetic_lap)
    res%total_v_en        = sum(res%v_en)

    ! A posteriori finite-domain tail audit
    call audit_domain_tail(basis, state, quad%root_min, quad%root_side, res%tail_electrons)
    call err%clear()
  end subroutine integrate_one_electron

end module librsbint_one_electron
