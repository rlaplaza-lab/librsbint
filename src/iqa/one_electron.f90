module librsbint_one_electron
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_constants,   only: TWO_PI
  use librsbint_errors,      only: error_t, LIBRSBINT_ERR_INTERNAL
  use librsbint_labels,      only: CLASS_OK, BASIN_AMBIGUOUS
  use librsbint_utils,       only: find_basin_slot, sort_i64_asc
  use librsbint_lattice,     only: lattice_mic_vec
  use librsbint_basis,       only: gaussian_basis_t
  use librsbint_orbitals,    only: electronic_state_t
  use librsbint_density,     only: eval_density_batch, kinetic_lap_from_tau
  use librsbint_field_api,   only: field_t, field_eval_batch
  use librsbint_cell,        only: CELL_STATE_INTERIOR, CELL_KIND_CUBE, CELL_KIND_BETA_SPHERE
  use librsbint_partition,   only: partition_t
  use librsbint_classifier,  only: classify_points_cell_batch
  use librsbint_gauss_rules, only: gauss_legendre_01, box_duffy_point_rule
  use librsbint_tail_frusta, only: build_exterior_frusta_rule
  use librsbint_adaptive,    only: quadrature_t
  use librsbint_symmetry,    only: basin_symmetry_t, symmetry_matches_basins, symmetry_expand_1e
  use librsbint_omp_utils,   only: omp_max_threads_safe, omp_thread_num_safe
  use librsbint_mpi_context, only: mpi_context_t, mpi_allreduce_sum_1d_dp, &
                                   mpi_allreduce_sum_2d_dp, mpi_allreduce_sum_scalar_dp, &
                                   mpi_allreduce_max_i32
  implicit none
  private

  real(dp), parameter :: DOMAIN_PAD_MIN_BOHR = 5.0_dp
  real(dp), parameter :: DOMAIN_PAD_MAX_BOHR = 16.0_dp
  real(dp), parameter :: DUFFY_HALO_FRAC     = 0.25_dp
  real(dp), parameter :: DIST_ZERO_TOL       = 1.0e-15_dp

  type, public :: one_electron_results_t
    integer(i32) :: nbasins = 0_i32
    integer(i32) :: natom   = 0_i32
    integer(i64), allocatable :: basin_ids(:)
    real(dp),     allocatable :: pop_alpha(:)
    real(dp),     allocatable :: pop_beta(:)
    real(dp),     allocatable :: populations(:)
    real(dp),     allocatable :: kinetic_tau(:)
    real(dp),     allocatable :: kinetic_lap(:)
    real(dp),     allocatable :: v_en(:,:)
    real(dp),     allocatable :: dipoles(:,:)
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

  pure subroutine select_molecular_domain(coords, alpha_min, eps_tail, bbox_min, bbox_max)
    real(dp), intent(in)  :: coords(:,:), alpha_min, eps_tail
    real(dp), intent(out) :: bbox_min(3), bbox_max(3)
    real(dp) :: pad, a_eff, cmin(3), cmax(3)

    a_eff = max(alpha_min, 1.0e-3_dp)
    pad   = sqrt(max(4.0_dp, -log(max(eps_tail, 1.0e-15_dp)) / (2.0_dp * a_eff)))
    pad   = max(DOMAIN_PAD_MIN_BOHR, min(pad, DOMAIN_PAD_MAX_BOHR))

    cmin(1) = minval(coords(1, :)); cmax(1) = maxval(coords(1, :))
    cmin(2) = minval(coords(2, :)); cmax(2) = maxval(coords(2, :))
    cmin(3) = minval(coords(3, :)); cmax(3) = maxval(coords(3, :))

    bbox_min = cmin - pad
    bbox_max = cmax + pad
  end subroutine select_molecular_domain

  subroutine audit_domain_tail(basis, state, root_min, root_side, tail_electrons)
    type(gaussian_basis_t),   intent(in)  :: basis
    type(electronic_state_t), intent(in)  :: state
    real(dp),                 intent(in)  :: root_min(3), root_side
    real(dp),                 intent(out) :: tail_electrons

    real(dp), allocatable :: pts(:,:), wts(:), ra(:), rb(:)
    integer(i32) :: n_out

    call build_exterior_frusta_rule(root_min, root_side, 10_i32, 5_i32, n_out, pts, wts)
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

    integer(i64) :: q, bid
    integer(i32) :: k, cap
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

    call sort_i64_asc(buf, nbasins)
    allocate(basin_ids(max(1_i32, nbasins)))
    if (nbasins > 0_i32) basin_ids(1:nbasins) = buf(1:nbasins)
    deallocate(buf)
  end subroutine collect_unique_basins

  subroutine integrate_scalar_over_quad(quad, basin_ids, nbasins, basin_vals, unassigned_val, err, fld)
    type(quadrature_t), intent(in) :: quad
    integer(i64), allocatable, intent(out) :: basin_ids(:)
    integer(i32), intent(out) :: nbasins
    real(dp),     allocatable, intent(out) :: basin_vals(:)
    real(dp),     intent(out) :: unassigned_val
    type(error_t), intent(inout) :: err
    type(field_t), intent(in), optional :: fld

    integer(i64), parameter :: CHUNK = 1024_i64
    integer(i64) :: q0, q1, nchunk, q, idx_g
    integer(i32) :: slot
    real(dp), allocatable :: fvals(:)

    call collect_unique_basins(quad, basin_ids, nbasins)
    allocate(basin_vals(max(1_i32, nbasins)))
    basin_vals = 0.0_dp; unassigned_val = 0.0_dp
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
        if (.not. err%is_ok()) then; deallocate(fvals); return; end if
      else
        fvals(1:nchunk) = 1.0_dp
      end if

      do q = 1_i64, nchunk
        idx_g = q0 + q - 1_i64
        if (quad%status(idx_g) == CLASS_OK .and. quad%basin_id(idx_g) > 0_i64) then
          slot = find_basin_slot(nbasins, basin_ids, quad%basin_id(idx_g))
          if (slot > 0_i32) basin_vals(slot) = basin_vals(slot) + quad%w(idx_g) * fvals(q)
        else if (quad%basin_id(idx_g) == BASIN_AMBIGUOUS) then
          unassigned_val = unassigned_val + quad%w(idx_g) * fvals(q)
        end if
      end do
      q0 = q1 + 1_i64
    end do

    deallocate(fvals)
    call err%clear()
  end subroutine integrate_scalar_over_quad

  ! Single-traversal 1e integration for populations, kinetic (tau & Laplacian gauge),
  ! dipoles, and singularity-corrected electron-nuclear attraction V_en(A, K).
  subroutine integrate_one_electron(quad, part, basis, state, natom, nuc_charges, nuc_coords, &
                                    res, err, duffy_order, raw_basin_ids_in, raw_to_group_in, &
                                    n_groups_in, mpi_ctx, sym_in, rho_tot_out)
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
    type(basin_symmetry_t),   intent(in), optional :: sym_in
    real(dp),                 intent(out), optional :: rho_tot_out(:)

    integer(i32) :: nb, nb_raw, nt, tid, ic, k, q_loc, npts_c, max_npts_c, slot, dord, n_duffy
    integer(i32) :: rank, nprocs, raw_slot, err_loc, err_glob
    integer(i64) :: q0, q1, idx_g
    real(dp) :: w_q, rho_tot, tau_tot, lap_tot, k_tot, dist, r_cut, unass_glob
    real(dp), allocatable :: pa_tl(:,:), pb_tl(:,:), kt_tl(:,:), kl_tl(:,:), dip_tl(:,:,:)
    real(dp), allocatable :: ven_tl(:,:,:), unass_tl(:)
    real(dp), allocatable :: ra(:), rb(:), ta(:), tb(:), la(:), lb(:)
    real(dp), allocatable :: dpts(:,:), dwts(:), dra(:), drb(:), dconfs(:)
    integer(i64), allocatable :: lookup_ids(:), dbids(:)
    integer(i32), allocatable :: lookup_map(:), slot_c(:), dsts(:)
    logical,      allocatable :: nuc_has_beta(:), is_rep(:)
    real(dp) :: b_ctr(3)
    logical :: near_nuc, any_err, use_groups, use_sym, cell_needed, cache_rho
    type(error_t) :: local_err, first_err, sync_err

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

    rank = 0_i32; nprocs = 1_i32
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank = mpi_ctx%rank; nprocs = mpi_ctx%nprocs
      end if
    end if
    cache_rho = .false.
    if (present(rho_tot_out)) cache_rho = (size(rho_tot_out, kind=i64) >= quad%nq .and. nprocs <= 1_i32)

    allocate(res%pop_alpha(max(1_i32, nb)), res%pop_beta(max(1_i32, nb)), &
             res%populations(max(1_i32, nb)), res%kinetic_tau(max(1_i32, nb)), &
             res%kinetic_lap(max(1_i32, nb)), res%v_en(max(1_i32, nb), natom), &
             res%dipoles(3, max(1_i32, nb)))
    res%pop_alpha = 0.0_dp; res%pop_beta = 0.0_dp; res%populations = 0.0_dp
    res%kinetic_tau = 0.0_dp; res%kinetic_lap = 0.0_dp
    res%v_en = 0.0_dp; res%dipoles = 0.0_dp; res%unassigned_electrons = 0.0_dp

    if (quad%ncells <= 0_i32 .or. nb == 0_i32) then
      if (cache_rho .and. quad%nq > 0_i64) rho_tot_out(1:quad%nq) = 0.0_dp
      deallocate(lookup_ids, lookup_map)
      if (quad%lattice%is_periodic) then
        res%tail_electrons = 0.0_dp
      else
        call audit_domain_tail(basis, state, quad%root_min, quad%root_side, res%tail_electrons)
      end if
      call err%clear(); return
    end if

    max_npts_c = 1_i32
    allocate(nuc_has_beta(max(1_i32, natom)))
    nuc_has_beta = .false.
    do ic = 1_i32, quad%ncells
      npts_c = int(quad%cell_offsets(ic + 1_i32) - quad%cell_offsets(ic), i32)
      if (npts_c > max_npts_c) max_npts_c = npts_c
      if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
        b_ctr = 0.5_dp * (quad%cells(ic)%xmin + quad%cells(ic)%xmax)
        do k = 1_i32, natom
          if (sum((b_ctr - nuc_coords(:, k))**2) < 1.0e-6_dp) nuc_has_beta(k) = .true.
        end do
      end if
    end do

    use_sym = .false.
    if (present(sym_in)) use_sym = symmetry_matches_basins(sym_in, nb, res%basin_ids)
    allocate(is_rep(max(1_i32, nb)))
    if (use_sym) then
      is_rep(1:nb) = sym_in%is_rep_basin(1:nb)
    else
      is_rep = .true.
    end if

    nt = omp_max_threads_safe()
    allocate(pa_tl(nb, nt), pb_tl(nb, nt), kt_tl(nb, nt), kl_tl(nb, nt), &
             dip_tl(3, nb, nt), ven_tl(nb, natom, nt), unass_tl(nt))
    pa_tl = 0.0_dp; pb_tl = 0.0_dp; kt_tl = 0.0_dp; kl_tl = 0.0_dp
    dip_tl = 0.0_dp; ven_tl = 0.0_dp; unass_tl = 0.0_dp
    any_err = .false.
    call first_err%clear()

    !$omp parallel default(none) &
    !$omp shared(quad, part, basis, state, natom, nuc_charges, nuc_coords, nuc_has_beta, nb, nb_raw, dord, &
    !$omp        lookup_ids, lookup_map, is_rep, use_sym, rank, nprocs, max_npts_c, cache_rho, rho_tot_out, &
    !$omp        pa_tl, pb_tl, kt_tl, kl_tl, dip_tl, ven_tl, unass_tl, any_err, first_err) &
    !$omp private(tid, ic, q0, q1, idx_g, npts_c, ra, rb, ta, tb, la, lb, slot_c, q_loc, &
    !$omp         raw_slot, slot, w_q, rho_tot, tau_tot, lap_tot, k_tot, k, dist, r_cut, &
    !$omp         near_nuc, cell_needed, n_duffy, dpts, dwts, dra, drb, dbids, dconfs, dsts, local_err)
    tid = omp_thread_num_safe() + 1_i32
    call local_err%clear()
    allocate(ra(max_npts_c), rb(max_npts_c), ta(max_npts_c), tb(max_npts_c), &
             la(max_npts_c), lb(max_npts_c), slot_c(max_npts_c))

    !$omp do schedule(dynamic, 4)
    do ic = rank + 1_i32, quad%ncells, nprocs
      q0 = quad%cell_offsets(ic); q1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      npts_c = int(q1 - q0 + 1_i64, i32)
      if (npts_c <= 0_i32) cycle

      ! Skip cells containing no representative-orbit basin points (and no ambiguous boundary points)
      if (use_sym) then
        cell_needed = .false.
        if (quad%cells(ic)%state == CELL_STATE_INTERIOR .and. quad%cells(ic)%basin_id > 0_i64) then
          raw_slot = find_basin_slot(nb_raw, lookup_ids, quad%cells(ic)%basin_id)
          if (raw_slot > 0_i32) then
            slot = lookup_map(raw_slot)
            if (slot > 0_i32 .and. slot <= nb) cell_needed = is_rep(slot)
          end if
        else
          do q_loc = 1_i32, npts_c
            idx_g = q0 + int(q_loc - 1_i32, i64)
            if (quad%status(idx_g) == CLASS_OK .and. quad%basin_id(idx_g) > 0_i64) then
              raw_slot = find_basin_slot(nb_raw, lookup_ids, quad%basin_id(idx_g))
              if (raw_slot > 0_i32) then
                slot = lookup_map(raw_slot)
                if (slot > 0_i32 .and. slot <= nb) then
                  if (is_rep(slot)) then
                    cell_needed = .true.; exit
                  end if
                end if
              end if
            else if (quad%basin_id(idx_g) == BASIN_AMBIGUOUS) then
              cell_needed = .true.; exit
            end if
          end do
          ! Keep non-interior cube cells inside a non-beta-sphere Duffy halo in case Duffy points hit a rep basin
          if (.not. cell_needed .and. quad%cells(ic)%cell_kind == CELL_KIND_CUBE) then
            r_cut = DUFFY_HALO_FRAC * quad%cells(ic)%side
            do k = 1_i32, natom
              if (nuc_charges(k) > 0.0_dp .and. .not. nuc_has_beta(k) .and. &
                  all(nuc_coords(:, k) >= quad%cells(ic)%xmin - r_cut) .and. &
                  all(nuc_coords(:, k) <= quad%cells(ic)%xmax + r_cut)) then
                cell_needed = .true.; exit
              end if
            end do
          end if
        end if
        if (.not. cell_needed) then
          if (cache_rho) then
            call eval_density_batch(basis, state, quad%x(:, q0:q1), ra(1:npts_c), rb(1:npts_c))
            rho_tot_out(q0:q1) = ra(1:npts_c) + rb(1:npts_c)
          end if
          cycle
        end if
      end if

      call eval_density_batch(basis, state, quad%x(:, q0:q1), ra(1:npts_c), rb(1:npts_c), &
                              tau_a=ta(1:npts_c), tau_b=tb(1:npts_c), &
                              lap_a=la(1:npts_c), lap_b=lb(1:npts_c))
      if (cache_rho) rho_tot_out(q0:q1) = ra(1:npts_c) + rb(1:npts_c)

      ! 1. Smooth 1e observables + cache slot_c(1:npts_c) once per cell for all far nuclei
      do q_loc = 1_i32, npts_c
        idx_g   = q0 + int(q_loc - 1_i32, i64)
        w_q     = quad%w(idx_g)
        rho_tot = ra(q_loc) + rb(q_loc)
        tau_tot = ta(q_loc) + tb(q_loc)
        lap_tot = la(q_loc) + lb(q_loc)
        k_tot   = kinetic_lap_from_tau(tau_tot, lap_tot)

        slot = 0_i32
        if (quad%status(idx_g) == CLASS_OK .and. quad%basin_id(idx_g) > 0_i64) then
          raw_slot = find_basin_slot(nb_raw, lookup_ids, quad%basin_id(idx_g))
          if (raw_slot > 0_i32) slot = lookup_map(raw_slot)
          if (slot > 0_i32 .and. slot <= nb) then
            if (is_rep(slot)) then
              pa_tl(slot, tid)     = pa_tl(slot, tid)     + w_q * ra(q_loc)
              pb_tl(slot, tid)     = pb_tl(slot, tid)     + w_q * rb(q_loc)
              kt_tl(slot, tid)     = kt_tl(slot, tid)     + w_q * tau_tot
              kl_tl(slot, tid)     = kl_tl(slot, tid)     + w_q * k_tot
              dip_tl(:, slot, tid) = dip_tl(:, slot, tid) + w_q * rho_tot * quad%x(:, idx_g)
            else
              slot = 0_i32
            end if
          else
            slot = 0_i32
          end if
        else if (quad%basin_id(idx_g) == BASIN_AMBIGUOUS) then
          unass_tl(tid) = unass_tl(tid) + w_q * rho_tot
        end if
        slot_c(q_loc) = slot
      end do

      ! 2. Electron-nuclear attraction V_en(A, K) with 6-pyramid Duffy rule when nucleus K is near/inside
      r_cut = DUFFY_HALO_FRAC * quad%cells(ic)%side
      do k = 1_i32, natom
        if (nuc_charges(k) <= 0.0_dp) cycle
        near_nuc = (.not. quad%lattice%is_periodic) .and. (.not. nuc_has_beta(k)) .and. &
                   (quad%cells(ic)%cell_kind == CELL_KIND_CUBE) .and. &
                   all(nuc_coords(:, k) >= quad%cells(ic)%xmin - r_cut) .and. &
                   all(nuc_coords(:, k) <= quad%cells(ic)%xmax + r_cut)

        if (near_nuc) then
          call box_duffy_point_rule(quad%cells(ic)%xmin, quad%cells(ic)%xmax, &
                                    nuc_coords(:, k), dord, n_duffy, dpts, dwts)
          if (n_duffy > 0_i32) then
            allocate(dra(n_duffy), drb(n_duffy), dbids(n_duffy), dconfs(n_duffy), dsts(n_duffy))
            call eval_density_batch(basis, state, dpts(:, 1:n_duffy), dra, drb)
            if (quad%cells(ic)%state == CELL_STATE_INTERIOR .and. quad%cells(ic)%basin_id > 0_i64) then
              dbids = quad%cells(ic)%basin_id
              dsts  = CLASS_OK
            else
              call classify_points_cell_batch(part, dpts(:, 1:n_duffy), dbids, dconfs, dsts, local_err)
              if (.not. local_err%is_ok()) then
                !$omp critical(one_e_err)
                if (.not. any_err) then
                  any_err   = .true.
                  first_err = local_err
                end if
                !$omp end critical(one_e_err)
                deallocate(dra, drb, dbids, dconfs, dsts, dpts, dwts)
                cycle
              end if
            end if
            do q_loc = 1_i32, n_duffy
              if (dsts(q_loc) /= CLASS_OK .or. dbids(q_loc) <= 0_i64) cycle
              dist = sqrt(sum((dpts(:, q_loc) - nuc_coords(:, k))**2))
              if (dist <= DIST_ZERO_TOL) cycle
              raw_slot = find_basin_slot(nb_raw, lookup_ids, dbids(q_loc))
              if (raw_slot > 0_i32) then
                slot = lookup_map(raw_slot)
                if (slot > 0_i32 .and. slot <= nb) then
                  if (is_rep(slot)) then
                    ven_tl(slot, k, tid) = ven_tl(slot, k, tid) - &
                      nuc_charges(k) * dwts(q_loc) * (dra(q_loc) + drb(q_loc)) / dist
                  end if
                end if
              end if
            end do
            deallocate(dra, drb, dbids, dconfs, dsts)
          end if
          deallocate(dpts, dwts)
        else
          do q_loc = 1_i32, npts_c
            slot = slot_c(q_loc)
            if (slot <= 0_i32) cycle
            idx_g = q0 + int(q_loc - 1_i32, i64)
            if (quad%lattice%is_periodic) then
              block
                real(dp) :: dr_m(3)
                call lattice_mic_vec(quad%lattice, nuc_coords(:, k), quad%x(:, idx_g), dr_m)
                dist = sqrt(dot_product(dr_m, dr_m))
              end block
            else
              dist = sqrt(sum((quad%x(:, idx_g) - nuc_coords(:, k))**2))
            end if
            if (dist > DIST_ZERO_TOL) then
              ven_tl(slot, k, tid) = ven_tl(slot, k, tid) - &
                nuc_charges(k) * quad%w(idx_g) * (ra(q_loc) + rb(q_loc)) / dist
            end if
          end do
        end if
      end do
    end do
    !$omp end do

    deallocate(ra, rb, ta, tb, la, lb, slot_c)
    !$omp end parallel

    do tid = 1_i32, nt
      res%pop_alpha            = res%pop_alpha            + pa_tl(:, tid)
      res%pop_beta             = res%pop_beta             + pb_tl(:, tid)
      res%kinetic_tau          = res%kinetic_tau          + kt_tl(:, tid)
      res%kinetic_lap          = res%kinetic_lap          + kl_tl(:, tid)
      res%dipoles              = res%dipoles              + dip_tl(:, :, tid)
      res%v_en                 = res%v_en                 + ven_tl(:, :, tid)
      res%unassigned_electrons = res%unassigned_electrons + unass_tl(tid)
    end do
    deallocate(pa_tl, pb_tl, kt_tl, kl_tl, dip_tl, ven_tl, unass_tl, lookup_ids, lookup_map, &
               nuc_has_beta, is_rep)

    if (any_err) then
      err = first_err
    else
      call err%clear()
    end if

    if (present(mpi_ctx)) then
      err_loc = merge(0_i32, 1_i32, err%is_ok())
      call mpi_allreduce_max_i32(mpi_ctx, err_loc, err_glob, sync_err)
      if (err_glob /= 0_i32) then
        if (err%is_ok()) call err%set(LIBRSBINT_ERR_INTERNAL, "Remote MPI rank failed in 1e integration")
        return
      else if (.not. sync_err%is_ok()) then
        err = sync_err; return
      end if
      call mpi_allreduce_sum_1d_dp(mpi_ctx, res%pop_alpha, err);   if (.not. err%is_ok()) return
      call mpi_allreduce_sum_1d_dp(mpi_ctx, res%pop_beta, err);    if (.not. err%is_ok()) return
      call mpi_allreduce_sum_1d_dp(mpi_ctx, res%kinetic_tau, err); if (.not. err%is_ok()) return
      call mpi_allreduce_sum_1d_dp(mpi_ctx, res%kinetic_lap, err); if (.not. err%is_ok()) return
      call mpi_allreduce_sum_2d_dp(mpi_ctx, res%dipoles, err);     if (.not. err%is_ok()) return
      call mpi_allreduce_sum_2d_dp(mpi_ctx, res%v_en, err);        if (.not. err%is_ok()) return
      call mpi_allreduce_sum_scalar_dp(mpi_ctx, res%unassigned_electrons, unass_glob, err)
      if (.not. err%is_ok()) return
      res%unassigned_electrons = unass_glob
    else if (.not. err%is_ok()) then
      return
    end if

    if (use_sym) then
      call symmetry_expand_1e(sym_in, res%pop_alpha, res%pop_beta, &
                              res%kinetic_tau, res%kinetic_lap, res%dipoles, res%v_en)
    end if

    res%populations       = res%pop_alpha + res%pop_beta
    res%total_electrons   = sum(res%populations)
    res%total_kinetic_tau = sum(res%kinetic_tau)
    res%total_kinetic_lap = sum(res%kinetic_lap)
    res%total_v_en        = sum(res%v_en)

    if (quad%lattice%is_periodic) then
      res%tail_electrons = 0.0_dp
    else
      call audit_domain_tail(basis, state, quad%root_min, quad%root_side, res%tail_electrons)
    end if
    call err%clear()
  end subroutine integrate_one_electron

end module librsbint_one_electron
