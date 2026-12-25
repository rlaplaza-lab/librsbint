module librsbint_exchange_hf
  use librsbint_kinds,            only: dp, i32, i64
  use librsbint_errors,           only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_labels,           only: CLASS_OK
  use librsbint_basis,            only: gaussian_basis_t
  use librsbint_orbitals,         only: electronic_state_t
  use librsbint_adaptive,         only: quadrature_t
  use librsbint_nearfield,        only: nearfield_kernel_t, nearfield_kernel_init, &
                                        nearfield_graph_t, nearfield_graph_build
  use librsbint_coulomb_direct,   only: compute_direct_coulomb_matrix
  use librsbint_fmm_adapter,      only: compute_fmm_pair_sparse_coulomb, &
                                        compute_fmm_pair_batch_coulomb
  use librsbint_orbital_products, only: collect_occupied_mo_coeffs, eval_mo_matrix_on_quad, &
                                        compute_basin_overlaps_from_mos
  use librsbint_localization,     only: localize_occupied_mos_pm
  use librsbint_screening,        only: screening_report_t, pair_coulomb_energy_bound, &
                                        screen_pairs_by_energy_bound
  use librsbint_mpi_context,      only: mpi_context_t, mpi_allreduce_sum_2d_dp
  use librsbint_timers,           only: perf_counters_t, wall_time_sec
  implicit none
  private

  integer(i32), parameter, public :: COULOMB_BACKEND_DIRECT = 0_i32
  integer(i32), parameter, public :: COULOMB_BACKEND_FMM    = 1_i32

  public :: compute_hf_exchange_matrix, compute_hf_exchange_from_orbitals

contains

  pure integer(i32) function find_slot(basin_ids, nb, bid) result(s)
    integer(i64), intent(in) :: basin_ids(:), bid
    integer(i32), intent(in) :: nb
    integer(i32) :: lo, hi, mid
    s = 0_i32; lo = 1_i32; hi = nb
    do while (lo <= hi)
      mid = (lo + hi) / 2_i32
      if (basin_ids(mid) == bid) then
        s = mid; return
      else if (basin_ids(mid) < bid) then
        lo = mid + 1_i32
      else
        hi = mid - 1_i32
      end if
    end do
  end function find_slot

  ! Core exchange engine operating on an explicit spin-orbital set mo_vals(nq, n_occ):
  !   - Two-stage energy-audited pair screening (per-cell orbital extent + Young L1-L2 bound)
  !   - Support-sparse sub-domain FMM (or direct small-support) + fused CSR near-field
  !   - Load-balanced MPI distribution across active pairs (sorted descending by support size)
  subroutine compute_hf_exchange_from_orbitals(quad, n_occ, mo_vals, occ_vals, spin_fac, &
                                               basin_ids, nb, x_matrix, err, &
                                               backend, eps_fmm, kern_in, graph_in, &
                                               eps_screen, max_batch_nd, max_mem_mb, &
                                               slot_of_pt_in, mpi_ctx, perf, screen_report)
    type(quadrature_t),       intent(in)    :: quad
    integer(i32),             intent(in)    :: n_occ, nb
    real(dp),                 intent(in)    :: mo_vals(quad%nq, n_occ), occ_vals(n_occ), spin_fac
    integer(i64),             intent(in)    :: basin_ids(:)
    real(dp),                 intent(inout) :: x_matrix(nb, nb)
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in),    optional :: backend, max_batch_nd
    real(dp),                 intent(in),    optional :: eps_fmm, eps_screen
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(nearfield_graph_t),  target, intent(in), optional :: graph_in
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    type(perf_counters_t),    intent(inout), optional :: perf
    type(screening_report_t), intent(out),   optional :: screen_report

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(nearfield_graph_t),  target  :: local_graph
    type(nearfield_graph_t),  pointer :: graph_ptr
    integer(i32) :: bk, b_cap, nc, n_pairs, n_active, ip, i, j, k, ic, rank, nprocs, istat
    integer(i32) :: n_ext, ext_cap, b_ext, e0, e1, n_cur, kk
    integer(i64) :: q, p0, p1, mem_mb, npts_cell_est
    integer(i32), allocatable :: slot_of_pt(:), pair_i(:), pair_j(:), act_i(:), act_j(:)
    integer(i32), allocatable :: act_ncells(:), work_order(:), ext_list(:)
    real(dp),     allocatable :: pair_w(:), act_w(:), e_bounds(:), cell_mo_max(:,:), cell_w_max(:)
    real(dp),     allocatable :: p_buf(:), p_batch(:,:), w_batch(:), j_pair(:,:), x_local(:,:)
    logical,      allocatable :: keep_mask(:), cell_act(:)
    real(dp) :: eps, escreen, mult_ij, w_scale, c_tol, b_rel_tol, mv, pmax_c, frac_act
    type(screening_report_t) :: srep

    if (nb <= 0_i32 .or. n_occ <= 0_i32 .or. quad%nq <= 0_i64) then
      if (present(screen_report)) screen_report = srep
      call err%clear(); return
    end if

    bk      = COULOMB_BACKEND_FMM; if (present(backend))      bk      = backend
    eps     = 1.0e-7_dp;           if (present(eps_fmm))      eps     = eps_fmm
    escreen = 0.0_dp;              if (present(eps_screen))   escreen = max(0.0_dp, eps_screen)
    b_cap   = 32_i32;              if (present(max_batch_nd)) b_cap   = max(1_i32, max_batch_nd)
    mem_mb  = 4096_i64;            if (present(max_mem_mb))   mem_mb  = max(64_i64, max_mem_mb)

    rank   = 0_i32
    nprocs = 1_i32
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank   = mpi_ctx%rank
        nprocs = mpi_ctx%nprocs
      end if
    end if

    if (present(kern_in)) then
      kern_ptr => kern_in
    else
      call nearfield_kernel_init(quad%rule_order, local_kern, err)
      if (.not. err%is_ok()) return
      kern_ptr => local_kern
    end if
    if (present(graph_in)) then
      graph_ptr => graph_in
    else
      call nearfield_graph_build(quad, local_graph, err)
      if (.not. err%is_ok()) return
      graph_ptr => local_graph
    end if

    nc = quad%ncells
    n_pairs = (n_occ * (n_occ + 1_i32)) / 2_i32
    if (present(perf)) perf%n_pairs = perf%n_pairs + int(n_pairs, i64)

    allocate(slot_of_pt(quad%nq), cell_mo_max(nc, n_occ), cell_w_max(nc), &
             pair_i(n_pairs), pair_j(n_pairs), pair_w(n_pairs), &
             e_bounds(n_pairs), keep_mask(n_pairs), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate exchange screening buffers")
      return
    end if

    if (present(slot_of_pt_in)) then
      slot_of_pt = slot_of_pt_in(1:quad%nq)
    else
      !$omp parallel do default(none) shared(quad, basin_ids, nb, slot_of_pt) private(q) schedule(static)
      do q = 1_i64, quad%nq
        if (quad%status(q) == CLASS_OK .and. quad%basin_id(q) > 0_i64) then
          slot_of_pt(q) = find_slot(basin_ids, nb, quad%basin_id(q))
        else
          slot_of_pt(q) = 0_i32
        end if
      end do
      !$omp end parallel do
    end if

    ! Precompute per-cell max |w_q| and max |phi_i(q)| for fast support detection
    !$omp parallel do default(none) shared(quad, nc, n_occ, mo_vals, slot_of_pt, cell_mo_max, cell_w_max) &
    !$omp private(ic, p0, p1, q, i, mv) schedule(static)
    do ic = 1_i32, nc
      p0 = quad%cell_offsets(ic)
      p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      mv = 0.0_dp
      do q = p0, p1
        if (slot_of_pt(q) > 0_i32) mv = max(mv, abs(quad%w(q)))
      end do
      cell_w_max(ic) = mv
      do i = 1_i32, n_occ
        mv = 0.0_dp
        do q = p0, p1
          if (slot_of_pt(q) > 0_i32) mv = max(mv, abs(mo_vals(q, i)))
        end do
        cell_mo_max(ic, i) = mv
      end do
    end do
    !$omp end parallel do

    ip = 0_i32
    do i = 1_i32, n_occ
      do j = i, n_occ
        ip = ip + 1_i32
        pair_i(ip) = i
        pair_j(ip) = j
        mult_ij    = merge(1.0_dp, 2.0_dp, i == j)
        pair_w(ip) = -spin_fac * mult_ij
      end do
    end do

    ! Rigorous energy-audited pair screening (OpenMP parallel across pairs)
    if (escreen > 0.0_dp) then
      !$omp parallel default(none) &
      !$omp shared(n_pairs, pair_i, pair_j, pair_w, occ_vals, mo_vals, quad, nc, cell_mo_max, cell_w_max, e_bounds) &
      !$omp private(ip, i, j, w_scale, ic, p0, p1, q, p_buf, pmax_c)
      allocate(p_buf(quad%nq))
      !$omp do schedule(dynamic, 8)
      do ip = 1_i32, n_pairs
        i = pair_i(ip); j = pair_j(ip)
        w_scale = sqrt(max(0.0_dp, occ_vals(i) * occ_vals(j)))
        ! Quick exact zero-support check over cells
        pmax_c = 0.0_dp
        do ic = 1_i32, nc
          pmax_c = max(pmax_c, w_scale * cell_w_max(ic) * cell_mo_max(ic, i) * cell_mo_max(ic, j))
        end do
        if (pmax_c <= 1.0e-18_dp) then
          e_bounds(ip) = 0.0_dp
        else
          do q = 1_i64, quad%nq
            p_buf(q) = w_scale * mo_vals(q, i) * mo_vals(q, j)
          end do
          e_bounds(ip) = pair_coulomb_energy_bound(quad%nq, quad%w(1:quad%nq), p_buf, pair_w(ip))
        end if
      end do
      !$omp end do
      deallocate(p_buf)
      !$omp end parallel

      call screen_pairs_by_energy_bound(n_pairs, e_bounds, escreen, keep_mask, srep)
    else
      keep_mask = .true.
      srep%n_total       = n_pairs
      srep%n_kept        = n_pairs
      srep%n_screened    = 0_i32
      srep%energy_budget = 0.0_dp
      srep%discarded_energy_bound = 0.0_dp
    end if

    n_active = srep%n_kept
    if (present(perf)) perf%n_pairs_kept = perf%n_pairs_kept + int(n_active, i64)
    if (present(screen_report)) screen_report = srep

    if (n_active <= 0_i32) then
      deallocate(slot_of_pt, cell_mo_max, cell_w_max, pair_i, pair_j, pair_w, e_bounds, keep_mask)
      call err%clear(); return
    end if

    ! Cell & basin support cutoffs derived conservatively from screening/FMM tolerance
    if (escreen > 0.0_dp) then
      c_tol     = min(1.0e-10_dp, 1.0e-4_dp * escreen / real(max(1_i32, nc), dp))
      b_rel_tol = min(1.0e-7_dp,  1.0e-2_dp * escreen)
    else
      c_tol     = 1.0e-16_dp
      b_rel_tol = 0.0_dp
    end if

    allocate(act_i(n_active), act_j(n_active), act_w(n_active), act_ncells(n_active), work_order(n_active))
    k = 0_i32
    do ip = 1_i32, n_pairs
      if (keep_mask(ip)) then
        k = k + 1_i32
        i = pair_i(ip); j = pair_j(ip)
        act_i(k) = i
        act_j(k) = j
        act_w(k) = pair_w(ip)
        w_scale  = sqrt(max(0.0_dp, occ_vals(i) * occ_vals(j)))
        act_ncells(k) = 0_i32
        do ic = 1_i32, nc
          if (w_scale * cell_w_max(ic) * cell_mo_max(ic, i) * cell_mo_max(ic, j) > c_tol) then
            act_ncells(k) = act_ncells(k) + 1_i32
          end if
        end do
        work_order(k) = k
      end if
    end do
    deallocate(pair_i, pair_j, pair_w, e_bounds, keep_mask)

    ! Sort active pairs descending by active cell count for balanced cyclic MPI work distribution
    if (nprocs > 1_i32 .and. n_active > 1_i32) then
      call sort_int_desc(work_order, act_ncells, n_active)
    end if

    allocate(p_buf(quad%nq), cell_act(nc), j_pair(nb, nb), x_local(nb, nb), &
             ext_list(n_active), stat=istat)
    if (istat /= 0) then
      deallocate(slot_of_pt, cell_mo_max, cell_w_max, act_i, act_j, act_w, act_ncells, work_order)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate pair evaluation buffers")
      return
    end if
    x_local = 0.0_dp
    n_ext   = 0_i32
    npts_cell_est = int(quad%rule_order * quad%rule_order * quad%rule_order, i64)

    ! Two-regime dispatch per MPI rank:
    !   1. Compact localized pairs (active cells < 35% of grid OR <= 1024 points) -> sub-domain FMM / small direct
    !   2. Extended / full-grid pairs (>= 35% of grid) -> wide multi-pair FMM batch + DGEMM near-field
    do ip = rank + 1_i32, n_active, nprocs
      k = work_order(ip)
      i = act_i(k)
      j = act_j(k)
      if (act_ncells(k) <= 0_i32) cycle

      frac_act = real(act_ncells(k), dp) / real(max(1_i32, nc), dp)
      if (bk == COULOMB_BACKEND_FMM .and. frac_act >= 0.35_dp .and. &
          int(act_ncells(k), i64) * npts_cell_est > 1024_i64) then
        n_ext = n_ext + 1_i32
        ext_list(n_ext) = k
        cycle
      end if

      w_scale = sqrt(max(0.0_dp, occ_vals(i) * occ_vals(j)))

      !$omp parallel do default(none) &
      !$omp shared(nc, quad, mo_vals, p_buf, cell_mo_max, cell_w_max, cell_act, i, j, w_scale, c_tol) &
      !$omp private(ic, p0, p1, q, pmax_c) schedule(static)
      do ic = 1_i32, nc
        p0 = quad%cell_offsets(ic)
        p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
        if (w_scale * cell_w_max(ic) * cell_mo_max(ic, i) * cell_mo_max(ic, j) > c_tol) then
          pmax_c = 0.0_dp
          do q = p0, p1
            p_buf(q) = w_scale * mo_vals(q, i) * mo_vals(q, j)
            pmax_c   = max(pmax_c, abs(quad%w(q) * p_buf(q)))
          end do
          cell_act(ic) = (pmax_c > c_tol)
        else
          p_buf(p0:p1) = 0.0_dp
          cell_act(ic) = .false.
        end if
      end do
      !$omp end parallel do

      if (.not. any(cell_act)) cycle

      if (bk == COULOMB_BACKEND_DIRECT) then
        call compute_direct_coulomb_matrix(quad, p_buf, p_buf, basin_ids, nb, j_pair, err, &
                                           kern_in=kern_ptr, charge_screen_tol=c_tol, &
                                           slot_of_pt_in=slot_of_pt)
        if (.not. err%is_ok()) then
          deallocate(p_buf, cell_act, j_pair, x_local, ext_list, slot_of_pt, cell_mo_max, cell_w_max, &
                     act_i, act_j, act_w, act_ncells, work_order)
          return
        end if
        x_local = x_local + act_w(k) * j_pair
      else
        call compute_fmm_pair_sparse_coulomb(quad, p_buf, act_w(k), cell_act, &
                                             slot_of_pt, nb, x_local, err, &
                                             eps_fmm=eps, basin_rel_tol=b_rel_tol, &
                                             kern_in=kern_ptr, graph_in=graph_ptr, &
                                             do_nearfield=.true., max_batch_nd=b_cap, &
                                             max_mem_mb=mem_mb, perf=perf)
        if (.not. err%is_ok()) then
          deallocate(p_buf, cell_act, j_pair, x_local, ext_list, slot_of_pt, cell_mo_max, cell_w_max, &
                     act_i, act_j, act_w, act_ncells, work_order)
          return
        end if
      end if
    end do

    ! Regime 2: Wide multi-pair FMM3D batching + DGEMM fused near-field for extended pairs
    if (n_ext > 0_i32) then
      b_ext   = max(1_i32, min(n_ext, max(4_i32, b_cap / max(1_i32, nb) + 1_i32)))
      ext_cap = min(n_ext, max(b_ext, min(16_i32, b_cap)))
      allocate(p_batch(quad%nq, ext_cap), w_batch(ext_cap), stat=istat)
      if (istat /= 0) then
        deallocate(p_buf, cell_act, j_pair, x_local, ext_list, slot_of_pt, cell_mo_max, cell_w_max, &
                   act_i, act_j, act_w, act_ncells, work_order)
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate extended pair batch buffer")
        return
      end if

      e0 = 1_i32
      do while (e0 <= n_ext)
        e1    = min(n_ext, e0 + ext_cap - 1_i32)
        n_cur = e1 - e0 + 1_i32

        do kk = 1_i32, n_cur
          k = ext_list(e0 + kk - 1_i32)
          i = act_i(k); j = act_j(k)
          w_scale = sqrt(max(0.0_dp, occ_vals(i) * occ_vals(j)))
          w_batch(kk) = act_w(k)
          !$omp parallel do default(none) shared(quad, p_batch, mo_vals, kk, i, j, w_scale) private(q) schedule(static)
          do q = 1_i64, quad%nq
            p_batch(q, kk) = w_scale * mo_vals(q, i) * mo_vals(q, j)
          end do
          !$omp end parallel do
        end do

        call compute_fmm_pair_batch_coulomb(quad, n_cur, p_batch(:, 1:n_cur), &
                                            w_batch(1:n_cur), basin_ids, nb, x_local, err, &
                                            eps_fmm=eps, kern_in=kern_ptr, graph_in=graph_ptr, &
                                            max_batch_nd=b_cap, max_mem_mb=mem_mb, perf=perf, &
                                            slot_of_pt_in=slot_of_pt, basin_rel_tol=b_rel_tol)
        if (.not. err%is_ok()) then
          deallocate(p_batch, w_batch, p_buf, cell_act, j_pair, x_local, ext_list, slot_of_pt, &
                     cell_mo_max, cell_w_max, act_i, act_j, act_w, act_ncells, work_order)
          return
        end if
        e0 = e1 + 1_i32
      end do
      deallocate(p_batch, w_batch)
    end if

    if (present(mpi_ctx)) then
      call mpi_allreduce_sum_2d_dp(mpi_ctx, x_local, err)
      if (.not. err%is_ok()) then
        deallocate(p_buf, cell_act, j_pair, x_local, ext_list, slot_of_pt, cell_mo_max, cell_w_max, &
                   act_i, act_j, act_w, act_ncells, work_order)
        return
      end if
    end if

    x_matrix = x_matrix + x_local

    deallocate(p_buf, cell_act, j_pair, x_local, ext_list, slot_of_pt, cell_mo_max, cell_w_max, &
               act_i, act_j, act_w, act_ncells, work_order)
    call err%clear()
  end subroutine compute_hf_exchange_from_orbitals

  ! Compute exact HF/KS determinant exchange raw ordered matrix X_AB.
  ! Optionally applies unitary Löwdin Pipek-Mezey MO localization (strictly invariant X_AB)
  ! and energy-audited pair/support screening, and optionally computes loc_idx / deloc_mat
  ! from the same evaluated MOs (zero redundant MO evaluation).
  subroutine compute_hf_exchange_matrix(quad, basis, state, basin_ids, nb, x_matrix, err, &
                                        backend, eps_fmm, kern_in, graph_in, allow_fractional, &
                                        pair_batch_size, perf, eps_screen, screen_report, &
                                        localize_mos, max_mem_mb, slot_of_pt_in, mpi_ctx, &
                                        loc_idx_out, deloc_mat_out)
    type(quadrature_t),       intent(in)    :: quad
    type(gaussian_basis_t),   intent(in)    :: basis
    type(electronic_state_t), intent(in)    :: state
    integer(i64),             intent(in)    :: basin_ids(:)
    integer(i32),             intent(in)    :: nb
    real(dp),                 intent(out)   :: x_matrix(nb, nb)
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in),    optional :: backend, pair_batch_size
    real(dp),                 intent(in),    optional :: eps_fmm, eps_screen
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(nearfield_graph_t),  target, intent(in), optional :: graph_in
    logical,                  intent(in),    optional :: allow_fractional, localize_mos
    type(perf_counters_t),    intent(inout), optional :: perf
    type(screening_report_t), intent(out),   optional :: screen_report
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    real(dp),                 intent(out),   optional :: loc_idx_out(nb), deloc_mat_out(nb, nb)

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(nearfield_graph_t),  target  :: local_graph
    type(nearfield_graph_t),  pointer :: graph_ptr
    integer(i32) :: bk, b_cap, n_spins, spin, n_occ
    integer(i64) :: mem_mb
    real(dp), allocatable :: c_occ(:,:), c_loc(:,:), mo_vals(:,:), occ_vals(:)
    real(dp) :: spin_fac, eps, escreen, t0, t1, tl0, tl1
    logical :: do_loc, can_loc
    type(screening_report_t) :: srep_spin, srep_tot

    x_matrix = 0.0_dp
    if (present(loc_idx_out))   loc_idx_out   = 0.0_dp
    if (present(deloc_mat_out)) deloc_mat_out = 0.0_dp

    if (nb <= 0_i32 .or. quad%nq <= 0_i64) then
      if (present(screen_report)) screen_report = srep_tot
      call err%clear(); return
    end if

    bk      = COULOMB_BACKEND_DIRECT; if (present(backend))         bk      = backend
    eps     = 1.0e-7_dp;              if (present(eps_fmm))         eps     = eps_fmm
    escreen = 0.0_dp;                 if (present(eps_screen))      escreen = max(0.0_dp, eps_screen)
    b_cap   = 32_i32;                 if (present(pair_batch_size)) b_cap   = max(1_i32, pair_batch_size)
    mem_mb  = 4096_i64;               if (present(max_mem_mb))      mem_mb  = max(64_i64, max_mem_mb)
    do_loc  = .false.;                if (present(localize_mos))    do_loc  = localize_mos

    if (bk /= COULOMB_BACKEND_DIRECT .and. bk /= COULOMB_BACKEND_FMM) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid Coulomb backend in compute_hf_exchange_matrix")
      return
    end if

    t0 = wall_time_sec()
    if (present(kern_in)) then
      kern_ptr => kern_in
    else
      call nearfield_kernel_init(quad%rule_order, local_kern, err)
      if (.not. err%is_ok()) return
      kern_ptr => local_kern
    end if
    if (present(graph_in)) then
      graph_ptr => graph_in
    else
      call nearfield_graph_build(quad, local_graph, err)
      if (.not. err%is_ok()) return
      graph_ptr => local_graph
    end if

    if (state%is_restricted) then
      n_spins  = 1_i32
      spin_fac = 2.0_dp
    else
      n_spins  = 2_i32
      spin_fac = 1.0_dp
    end if

    do spin = 1_i32, n_spins
      call collect_occupied_mo_coeffs(state, spin, n_occ, c_occ, occ_vals, err, &
                                      allow_fractional=allow_fractional)
      if (.not. err%is_ok()) return
      if (n_occ == 0_i32) then
        deallocate(c_occ, occ_vals)
        cycle
      end if

      ! Unitary localization is strictly valid whenever occupied orbitals share equal occupation
      can_loc = do_loc .and. (n_occ >= 2_i32) .and. (basis%natom >= 2_i32) .and. &
                all(abs(occ_vals(1:n_occ) - occ_vals(1)) < 1.0e-10_dp)

      if (can_loc) then
        tl0 = wall_time_sec()
        allocate(c_loc(basis%nao, n_occ))
        call localize_occupied_mos_pm(basis, state%overlap, n_occ, c_occ(:, 1:n_occ), c_loc, err)
        tl1 = wall_time_sec()
        if (present(perf)) perf%t_localize = perf%t_localize + (tl1 - tl0)
        if (.not. err%is_ok()) then
          deallocate(c_occ, occ_vals, c_loc); return
        end if
        call eval_mo_matrix_on_quad(quad, basis, n_occ, c_loc, mo_vals, err)
        deallocate(c_loc)
      else
        call eval_mo_matrix_on_quad(quad, basis, n_occ, c_occ(:, 1:n_occ), mo_vals, err)
      end if
      deallocate(c_occ)
      if (.not. err%is_ok()) then
        deallocate(occ_vals); return
      end if

      ! Reuse the evaluated (unitarily invariant) MOs for localization/delocalization indices
      if (present(loc_idx_out) .and. present(deloc_mat_out)) then
        call compute_basin_overlaps_from_mos(quad, n_occ, mo_vals, occ_vals, spin_fac, &
                                             basin_ids, nb, loc_idx_out, deloc_mat_out, err, &
                                             slot_of_pt_in=slot_of_pt_in)
        if (.not. err%is_ok()) then
          deallocate(mo_vals, occ_vals); return
        end if
      end if

      call compute_hf_exchange_from_orbitals(quad, n_occ, mo_vals, occ_vals, spin_fac, &
                                             basin_ids, nb, x_matrix, err, &
                                             backend=bk, eps_fmm=eps, kern_in=kern_ptr, &
                                             graph_in=graph_ptr, &
                                             eps_screen=escreen / real(n_spins, dp), &
                                             max_batch_nd=b_cap, max_mem_mb=mem_mb, &
                                             slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, &
                                             perf=perf, screen_report=srep_spin)
      deallocate(mo_vals, occ_vals)
      if (.not. err%is_ok()) return

      srep_tot%n_total       = srep_tot%n_total       + srep_spin%n_total
      srep_tot%n_kept        = srep_tot%n_kept        + srep_spin%n_kept
      srep_tot%n_screened    = srep_tot%n_screened    + srep_spin%n_screened
      srep_tot%energy_budget = escreen
      srep_tot%total_bound   = srep_tot%total_bound   + srep_spin%total_bound
      srep_tot%discarded_energy_bound = srep_tot%discarded_energy_bound + srep_spin%discarded_energy_bound
    end do

    x_matrix = 0.5_dp * (x_matrix + transpose(x_matrix))

    t1 = wall_time_sec()
    if (present(perf)) perf%t_exchange = perf%t_exchange + (t1 - t0)
    if (present(screen_report)) screen_report = srep_tot
    call err%clear()
  end subroutine compute_hf_exchange_matrix

  pure subroutine sort_int_desc(idx, keys, n)
    integer(i32), intent(in)    :: n
    integer(i32), intent(inout) :: idx(n)
    integer(i32), intent(in)    :: keys(n)
    integer(i32) :: i, tmp

    do i = n / 2_i32, 1_i32, -1_i32
      call sift_min_int(idx, keys, i, n)
    end do
    do i = n, 2_i32, -1_i32
      tmp = idx(1); idx(1) = idx(i); idx(i) = tmp
      call sift_min_int(idx, keys, 1_i32, i - 1_i32)
    end do
  end subroutine sort_int_desc

  pure subroutine sift_min_int(idx, keys, s, e)
    integer(i32), intent(inout) :: idx(:)
    integer(i32), intent(in)    :: keys(:), s, e
    integer(i32) :: root, child, sw, tmp

    root = s
    do while (2_i32 * root <= e)
      child = 2_i32 * root
      sw    = root
      if (keys(idx(sw)) > keys(idx(child))) sw = child
      if (child + 1_i32 <= e) then
        if (keys(idx(sw)) > keys(idx(child + 1_i32))) sw = child + 1_i32
      end if
      if (sw == root) exit
      tmp = idx(root); idx(root) = idx(sw); idx(sw) = tmp
      root = sw
    end do
  end subroutine sift_min_int

end module librsbint_exchange_hf
