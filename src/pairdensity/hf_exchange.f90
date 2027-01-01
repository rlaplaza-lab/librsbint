module librsbint_exchange_hf
  use librsbint_kinds,            only: dp, i32, i64
  use librsbint_config,           only: ISDF_MODE_OFF, ISDF_MODE_AUTO, ISDF_MODE_ON
  use librsbint_errors,           only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC, &
                                        LIBRSBINT_ERR_INTERNAL
  use librsbint_utils,            only: build_point_slot_map, sort_indices_by_dp
  use librsbint_basis,            only: gaussian_basis_t
  use librsbint_orbitals,         only: electronic_state_t
  use librsbint_adaptive,         only: quadrature_t
  use librsbint_symmetry,         only: basin_symmetry_t, symmetry_matches_basins, &
                                        symmetry_expand_basin_vector, symmetry_expand_basin_matrix
  use librsbint_nearfield,        only: nearfield_kernel_t, nearfield_kernel_init, &
                                        nearfield_graph_t, nearfield_graph_build
  use librsbint_coulomb_direct,   only: compute_direct_coulomb_matrix
  use librsbint_cell_fmm,         only: cell_fmm_tree_t, cell_fmm_tree_build, cell_fmm_tree_destroy, &
                                        compute_cell_fmm_pair_batch_coulomb
  use librsbint_fmm_adapter,      only: compute_fmm_pair_sparse_coulomb, &
                                        compute_fmm_pair_batch_coulomb, &
                                        SMALL_SUPPORT_DIRECT_CUTOFF
  use librsbint_orbital_products, only: collect_occupied_mo_coeffs, eval_mo_matrix_on_quad, &
                                        compute_basin_overlaps_from_mos
  use librsbint_localization,     only: localize_occupied_mos_pm
  use librsbint_screening,        only: screening_report_t, pair_product_energy_bound, &
                                        screen_pairs_by_energy_bound
  use librsbint_isdf,             only: compute_hf_exchange_isdf
  use librsbint_mpi_context,      only: mpi_context_t, mpi_allreduce_sum_2d_dp, &
                                        mpi_allreduce_max_i32, mpi_bcast_2d_dp
  use librsbint_timers,           only: perf_counters_t, wall_time_sec
  implicit none
  private

  integer(i32), parameter, public :: COULOMB_BACKEND_DIRECT     = 0_i32
  integer(i32), parameter, public :: COULOMB_BACKEND_FMM        = 1_i32
  integer(i32), parameter, public :: COULOMB_BACKEND_OCTREE_FMM = 2_i32
  real(dp),     parameter         :: EXTENDED_SUPPORT_FRAC  = 0.35_dp
  real(dp),     parameter         :: PAIR_ZERO_CUTOFF       = 1.0e-18_dp

  public :: compute_hf_exchange_matrix, compute_hf_exchange_from_orbitals

contains

  ! Core exchange engine operating on an explicit spin-orbital set mo_vals(nq, n_occ).
  subroutine compute_hf_exchange_from_orbitals(quad, n_occ, mo_vals, occ_vals, spin_fac, &
                                               basin_ids, nb, x_matrix, err, &
                                               backend, eps_fmm, kern_in, graph_in, tree_in, &
                                               eps_screen, max_batch_nd, max_mem_mb, &
                                               slot_of_pt_in, mpi_ctx, perf, screen_report, &
                                               isdf_mode, isdf_rank_factor, src_basin_mask)
    type(quadrature_t),       intent(in)    :: quad
    integer(i32),             intent(in)    :: n_occ, nb
    real(dp),                 intent(in)    :: mo_vals(quad%nq, n_occ), occ_vals(n_occ), spin_fac
    integer(i64),             intent(in)    :: basin_ids(:)
    real(dp),                 intent(inout) :: x_matrix(nb, nb)
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in),    optional :: backend, max_batch_nd, isdf_mode
    real(dp),                 intent(in),    optional :: eps_fmm, eps_screen, isdf_rank_factor
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(nearfield_graph_t),  target, intent(in), optional :: graph_in
    type(cell_fmm_tree_t),    target, intent(in), optional :: tree_in
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    type(perf_counters_t),    intent(inout), optional :: perf
    type(screening_report_t), intent(out),   optional :: screen_report
    logical,                  intent(in),    optional :: src_basin_mask(:)

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(nearfield_graph_t),  target  :: local_graph
    type(nearfield_graph_t),  pointer :: graph_ptr
    type(cell_fmm_tree_t),    target  :: local_tree
    type(cell_fmm_tree_t),    pointer :: tree_ptr
    integer(i32) :: bk, b_cap, imode, nc, n_pairs, n_active, ip, i, j, k, ic, rank, nprocs, istat
    real(dp)     :: rfac
    logical      :: use_isdf
    integer(i32) :: n_ext, ext_cap, b_ext, e0, e1, n_cur, kk, err_loc, err_glob
    integer(i64) :: q, p0, p1, mem_mb, npts_cell_est
    integer(i32), allocatable :: slot_of_pt(:), pair_i(:), pair_j(:), act_i(:), act_j(:)
    integer(i32), allocatable :: act_ncells(:), work_order(:), ext_list(:), b_i(:), b_j(:)
    real(dp),     allocatable :: pair_w(:), act_w(:), e_bounds(:), cell_mo_max(:,:), cell_w_max(:)
    real(dp),     allocatable :: p_buf(:), p_batch(:,:), w_batch(:), b_scale(:), j_pair(:,:), x_local(:,:)
    real(dp),     allocatable :: ncells_dp(:)
    logical,      allocatable :: keep_mask(:), cell_act(:), batch_mask(:,:)
    real(dp) :: eps, escreen, mult_ij, w_scale, c_tol, b_rel_tol, mv, pmax_c, frac_act
    type(screening_report_t) :: srep
    type(error_t) :: sync_err

    nullify(kern_ptr, graph_ptr, tree_ptr)
    if (nb <= 0_i32 .or. n_occ <= 0_i32 .or. quad%nq <= 0_i64) then
      if (present(screen_report)) screen_report = srep
      call err%clear(); return
    end if

    bk      = COULOMB_BACKEND_FMM; if (present(backend))          bk      = backend
    eps     = 1.0e-7_dp;           if (present(eps_fmm))          eps     = eps_fmm
    escreen = 0.0_dp;              if (present(eps_screen))       escreen = max(0.0_dp, eps_screen)
    b_cap   = 48_i32;              if (present(max_batch_nd))     b_cap   = max(1_i32, max_batch_nd)
    mem_mb  = 4096_i64;            if (present(max_mem_mb))       mem_mb  = max(64_i64, max_mem_mb)
    imode   = ISDF_MODE_AUTO;      if (present(isdf_mode))        imode   = isdf_mode
    rfac    = 8.0_dp;              if (present(isdf_rank_factor)) rfac    = max(2.0_dp, isdf_rank_factor)

    use_isdf = (imode == ISDF_MODE_ON) .or. (imode == ISDF_MODE_AUTO .and. n_occ > 16_i32)
    if (use_isdf) then
      call compute_hf_exchange_isdf(quad, n_occ, mo_vals, occ_vals, spin_fac, rfac, &
                                    basin_ids, nb, x_matrix, err, backend=bk, eps_fmm=eps, &
                                    kern_in=kern_in, graph_in=graph_in, tree_in=tree_in, &
                                    slot_of_pt_in=slot_of_pt_in, &
                                    src_basin_mask=src_basin_mask, max_batch_nd=b_cap, &
                                    max_mem_mb=mem_mb, mpi_ctx=mpi_ctx, perf=perf)
      n_pairs = (n_occ * (n_occ + 1_i32)) / 2_i32
      if (present(screen_report)) then
        srep%n_total = n_pairs
        srep%n_kept  = n_pairs
        screen_report = srep
      end if
      if (present(perf)) then
        perf%n_pairs = perf%n_pairs + int(n_pairs, i64)
        perf%n_pairs_kept = perf%n_pairs_kept + int(n_pairs, i64)
      end if
      return
    end if

    if (bk /= COULOMB_BACKEND_DIRECT .and. bk /= COULOMB_BACKEND_FMM .and. &
        bk /= COULOMB_BACKEND_OCTREE_FMM) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid Coulomb backend in compute_hf_exchange_from_orbitals")
      return
    end if

    rank = 0_i32; nprocs = 1_i32
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank = mpi_ctx%rank; nprocs = mpi_ctx%nprocs
      end if
    end if

    if (present(kern_in)) then
      kern_ptr => kern_in
    else
      call nearfield_kernel_init(quad%rule_order, local_kern, err)
      if (.not. err%is_ok()) return
      kern_ptr => local_kern
    end if
    if (bk == COULOMB_BACKEND_OCTREE_FMM) then
      if (present(tree_in)) then
        tree_ptr => tree_in
      else
        call cell_fmm_tree_build(quad, eps, local_tree, err)
        if (.not. err%is_ok()) return
        tree_ptr => local_tree
      end if
    else if (bk == COULOMB_BACKEND_FMM) then
      if (present(graph_in)) then
        graph_ptr => graph_in
      else
        call nearfield_graph_build(quad, local_graph, err)
        if (.not. err%is_ok()) return
        graph_ptr => local_graph
      end if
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
      call build_point_slot_map(quad%nq, quad%basin_id, quad%status, nb, basin_ids, slot_of_pt)
    end if

    !$omp parallel do default(none) shared(quad, nc, n_occ, mo_vals, slot_of_pt, cell_mo_max, cell_w_max) &
    !$omp private(ic, p0, p1, q, i, mv) schedule(static)
    do ic = 1_i32, nc
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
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
        pair_i(ip) = i; pair_j(ip) = j
        mult_ij    = merge(1.0_dp, 2.0_dp, i == j)
        pair_w(ip) = -spin_fac * mult_ij
      end do
    end do

    ! Allocation-free rigorous energy-audited pair screening
    if (escreen > 0.0_dp) then
      !$omp parallel do default(none) &
      !$omp shared(n_pairs, pair_i, pair_j, pair_w, occ_vals, mo_vals, quad, nc, cell_mo_max, cell_w_max, e_bounds) &
      !$omp private(ip, i, j, w_scale, ic, pmax_c) schedule(dynamic, 8)
      do ip = 1_i32, n_pairs
        i = pair_i(ip); j = pair_j(ip)
        w_scale = sqrt(max(0.0_dp, occ_vals(i) * occ_vals(j)))
        pmax_c = 0.0_dp
        do ic = 1_i32, nc
          pmax_c = max(pmax_c, w_scale * cell_w_max(ic) * cell_mo_max(ic, i) * cell_mo_max(ic, j))
        end do
        if (pmax_c <= PAIR_ZERO_CUTOFF) then
          e_bounds(ip) = 0.0_dp
        else
          e_bounds(ip) = pair_product_energy_bound(quad%nq, quad%w(1:quad%nq), &
                                                   mo_vals(:, i), mo_vals(:, j), w_scale, pair_w(ip))
        end if
      end do
      !$omp end parallel do
      call screen_pairs_by_energy_bound(n_pairs, e_bounds, escreen, keep_mask, srep)
    else
      keep_mask = .true.
      srep%n_total = n_pairs; srep%n_kept = n_pairs
    end if

    n_active = srep%n_kept
    if (present(perf)) perf%n_pairs_kept = perf%n_pairs_kept + int(n_active, i64)
    if (present(screen_report)) screen_report = srep

    if (n_active <= 0_i32) then
      deallocate(slot_of_pt, cell_mo_max, cell_w_max, pair_i, pair_j, pair_w, e_bounds, keep_mask)
      call err%clear(); return
    end if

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
        act_i(k) = i; act_j(k) = j; act_w(k) = pair_w(ip)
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

    if (nprocs > 1_i32 .and. n_active > 1_i32) then
      allocate(ncells_dp(n_active))
      ncells_dp = real(act_ncells, dp)
      call sort_indices_by_dp(work_order, ncells_dp, descending=.true.)
      deallocate(ncells_dp)
    end if

    allocate(p_buf(quad%nq), cell_act(nc), j_pair(nb, nb), x_local(nb, nb), &
             ext_list(n_active), stat=istat)
    if (istat /= 0) then
      deallocate(slot_of_pt, cell_mo_max, cell_w_max, act_i, act_j, act_w, act_ncells, work_order)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate pair evaluation buffers")
      return
    end if
    x_local = 0.0_dp; n_ext = 0_i32
    npts_cell_est = int(quad%rule_order * quad%rule_order * quad%rule_order, i64)
    call err%clear()

    do ip = rank + 1_i32, n_active, nprocs
      k = work_order(ip)
      i = act_i(k); j = act_j(k)
      if (act_ncells(k) <= 0_i32) cycle

      if (bk == COULOMB_BACKEND_OCTREE_FMM) then
        n_ext = n_ext + 1_i32
        ext_list(n_ext) = k
        cycle
      end if

      frac_act = real(act_ncells(k), dp) / real(max(1_i32, nc), dp)
      if (bk == COULOMB_BACKEND_FMM .and. frac_act >= EXTENDED_SUPPORT_FRAC .and. &
          int(act_ncells(k), i64) * npts_cell_est > SMALL_SUPPORT_DIRECT_CUTOFF) then
        n_ext = n_ext + 1_i32
        ext_list(n_ext) = k
        cycle
      end if

      w_scale = sqrt(max(0.0_dp, occ_vals(i) * occ_vals(j)))
      !$omp parallel do default(none) &
      !$omp shared(nc, quad, mo_vals, p_buf, cell_mo_max, cell_w_max, cell_act, i, j, w_scale, c_tol) &
      !$omp private(ic, p0, p1, q, pmax_c) schedule(static)
      do ic = 1_i32, nc
        p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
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
                                           slot_of_pt_in=slot_of_pt, src_basin_mask=src_basin_mask)
        if (.not. err%is_ok()) exit
        x_local = x_local + act_w(k) * j_pair
      else
        call compute_fmm_pair_sparse_coulomb(quad, p_buf, act_w(k), cell_act, &
                                             slot_of_pt, nb, x_local, err, &
                                             eps_fmm=eps, basin_rel_tol=b_rel_tol, &
                                             kern_in=kern_ptr, graph_in=graph_ptr, &
                                             do_nearfield=.true., max_batch_nd=b_cap, &
                                             max_mem_mb=mem_mb, perf=perf, &
                                             src_basin_mask=src_basin_mask)
        if (.not. err%is_ok()) exit
      end if
    end do

    ! Regime 2: Wide multi-pair batching (native Cell-Level Octree FMM or FMM3D)
    if (err%is_ok() .and. n_ext > 0_i32) then
      if (bk == COULOMB_BACKEND_OCTREE_FMM) then
        ext_cap = min(n_ext, max(16_i32, min(48_i32, b_cap)))
      else
        b_ext   = max(1_i32, min(n_ext, max(4_i32, b_cap / max(1_i32, nb) + 1_i32)))
        ext_cap = min(n_ext, max(b_ext, min(16_i32, b_cap)))
      end if
      allocate(p_batch(quad%nq, ext_cap), w_batch(ext_cap), batch_mask(nc, ext_cap), &
               b_i(ext_cap), b_j(ext_cap), b_scale(ext_cap), stat=istat)
      if (istat /= 0) then
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate extended pair batch buffer")
      else
        e0 = 1_i32
        do while (e0 <= n_ext)
          e1    = min(n_ext, e0 + ext_cap - 1_i32)
          n_cur = e1 - e0 + 1_i32
          do kk = 1_i32, n_cur
            k           = ext_list(e0 + kk - 1_i32)
            b_i(kk)     = act_i(k)
            b_j(kk)     = act_j(k)
            b_scale(kk) = sqrt(max(0.0_dp, occ_vals(b_i(kk)) * occ_vals(b_j(kk))))
            w_batch(kk) = act_w(k)
          end do
          !$omp parallel do default(none) &
          !$omp shared(nc, quad, n_cur, p_batch, batch_mask, mo_vals, cell_mo_max, cell_w_max, b_i, b_j, b_scale, c_tol) &
          !$omp private(ic, p0, p1, q, kk, pmax_c) schedule(static)
          do ic = 1_i32, nc
            p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
            do kk = 1_i32, n_cur
              if (b_scale(kk) * cell_w_max(ic) * cell_mo_max(ic, b_i(kk)) * cell_mo_max(ic, b_j(kk)) > c_tol) then
                pmax_c = 0.0_dp
                do q = p0, p1
                  p_batch(q, kk) = b_scale(kk) * mo_vals(q, b_i(kk)) * mo_vals(q, b_j(kk))
                  pmax_c         = max(pmax_c, abs(quad%w(q) * p_batch(q, kk)))
                end do
                batch_mask(ic, kk) = (pmax_c > c_tol)
              else
                p_batch(p0:p1, kk) = 0.0_dp
                batch_mask(ic, kk) = .false.
              end if
            end do
          end do
          !$omp end parallel do

          if (bk == COULOMB_BACKEND_OCTREE_FMM) then
            call compute_cell_fmm_pair_batch_coulomb(quad, n_cur, p_batch(:, 1:n_cur), &
                                                     w_batch(1:n_cur), basin_ids, nb, x_local, err, &
                                                     eps_fmm=eps, kern_in=kern_ptr, tree_in=tree_ptr, &
                                                     cell_mask_in=batch_mask(:, 1:n_cur), &
                                                     max_batch_nd=b_cap, max_mem_mb=mem_mb, perf=perf, &
                                                     slot_of_pt_in=slot_of_pt, &
                                                     src_basin_mask=src_basin_mask)
          else
            call compute_fmm_pair_batch_coulomb(quad, n_cur, p_batch(:, 1:n_cur), &
                                                w_batch(1:n_cur), basin_ids, nb, x_local, err, &
                                                eps_fmm=eps, kern_in=kern_ptr, graph_in=graph_ptr, &
                                                max_batch_nd=b_cap, max_mem_mb=mem_mb, perf=perf, &
                                                slot_of_pt_in=slot_of_pt, basin_rel_tol=b_rel_tol, &
                                                src_basin_mask=src_basin_mask)
          end if
          if (.not. err%is_ok()) exit
          e0 = e1 + 1_i32
        end do
        deallocate(p_batch, w_batch, batch_mask, b_i, b_j, b_scale)
      end if
    end if

    if (bk == COULOMB_BACKEND_OCTREE_FMM .and. .not. present(tree_in)) then
      call cell_fmm_tree_destroy(local_tree)
    end if

    if (present(mpi_ctx)) then
      err_loc = merge(0_i32, 1_i32, err%is_ok())
      call mpi_allreduce_max_i32(mpi_ctx, err_loc, err_glob, sync_err)
      if (err_glob /= 0_i32) then
        if (err%is_ok()) call err%set(LIBRSBINT_ERR_INTERNAL, "Remote MPI rank failed in HF exchange")
      else if (sync_err%is_ok()) then
        call mpi_allreduce_sum_2d_dp(mpi_ctx, x_local, err)
      else
        err = sync_err
      end if
    end if

    if (err%is_ok()) x_matrix = x_matrix + x_local

    deallocate(p_buf, cell_act, j_pair, x_local, ext_list, slot_of_pt, cell_mo_max, cell_w_max, &
               act_i, act_j, act_w, act_ncells, work_order)
  end subroutine compute_hf_exchange_from_orbitals

  ! Compute exact HF/KS determinant exchange raw ordered matrix X_AB.
  subroutine compute_hf_exchange_matrix(quad, basis, state, basin_ids, nb, x_matrix, err, &
                                        backend, eps_fmm, kern_in, graph_in, tree_in, allow_fractional, &
                                        pair_batch_size, perf, eps_screen, screen_report, &
                                        localize_mos, max_mem_mb, slot_of_pt_in, mpi_ctx, &
                                        loc_idx_out, deloc_mat_out, isdf_mode, isdf_rank_factor, &
                                        sym_in)
    type(quadrature_t),       intent(in)    :: quad
    type(gaussian_basis_t),   intent(in)    :: basis
    type(electronic_state_t), intent(in)    :: state
    integer(i64),             intent(in)    :: basin_ids(:)
    integer(i32),             intent(in)    :: nb
    real(dp),                 intent(out)   :: x_matrix(nb, nb)
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in),    optional :: backend, pair_batch_size, isdf_mode
    real(dp),                 intent(in),    optional :: eps_fmm, eps_screen, isdf_rank_factor
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(nearfield_graph_t),  target, intent(in), optional :: graph_in
    type(cell_fmm_tree_t),    target, intent(in), optional :: tree_in
    logical,                  intent(in),    optional :: allow_fractional, localize_mos
    type(perf_counters_t),    intent(inout), optional :: perf
    type(screening_report_t), intent(out),   optional :: screen_report
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    real(dp),                 intent(out),   optional :: loc_idx_out(nb), deloc_mat_out(nb, nb)
    type(basin_symmetry_t),   intent(in),    optional :: sym_in

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(nearfield_graph_t),  target  :: local_graph
    type(nearfield_graph_t),  pointer :: graph_ptr
    type(cell_fmm_tree_t),    target  :: local_tree
    type(cell_fmm_tree_t),    pointer :: tree_ptr
    integer(i32) :: bk, b_cap, n_spins, spin, n_occ
    integer(i64) :: mem_mb
    real(dp), allocatable :: c_occ(:,:), c_loc(:,:), mo_vals(:,:), occ_vals(:)
    real(dp) :: spin_fac, eps, escreen, t0, t1, tl0, tl1
    logical :: do_loc, can_loc, use_sym
    type(screening_report_t) :: srep_spin, srep_tot

    nullify(kern_ptr, graph_ptr, tree_ptr)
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
    b_cap   = 48_i32;                 if (present(pair_batch_size)) b_cap   = max(1_i32, pair_batch_size)
    mem_mb  = 4096_i64;               if (present(max_mem_mb))      mem_mb  = max(64_i64, max_mem_mb)
    do_loc  = .false.;                if (present(localize_mos))    do_loc  = localize_mos

    if (bk /= COULOMB_BACKEND_DIRECT .and. bk /= COULOMB_BACKEND_FMM .and. &
        bk /= COULOMB_BACKEND_OCTREE_FMM) then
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
    if (bk == COULOMB_BACKEND_OCTREE_FMM) then
      if (present(tree_in)) then
        tree_ptr => tree_in
      else
        call cell_fmm_tree_build(quad, eps, local_tree, err)
        if (.not. err%is_ok()) return
        tree_ptr => local_tree
      end if
      graph_ptr => local_graph
    else if (bk == COULOMB_BACKEND_FMM) then
      if (present(graph_in)) then
        graph_ptr => graph_in
      else
        call nearfield_graph_build(quad, local_graph, err)
        if (.not. err%is_ok()) return
        graph_ptr => local_graph
      end if
      tree_ptr => local_tree
    else
      graph_ptr => local_graph
      tree_ptr  => local_tree
    end if

    n_spins  = merge(1_i32, 2_i32, state%is_restricted)
    spin_fac = merge(2.0_dp, 1.0_dp, state%is_restricted)
    use_sym  = .false.
    if (present(sym_in)) use_sym = symmetry_matches_basins(sym_in, nb, basin_ids)

    do spin = 1_i32, n_spins
      call collect_occupied_mo_coeffs(state, spin, n_occ, c_occ, occ_vals, err, &
                                      allow_fractional=allow_fractional)
      if (.not. err%is_ok()) return
      if (n_occ == 0_i32) then
        deallocate(c_occ, occ_vals); cycle
      end if

      can_loc = do_loc .and. (n_occ >= 2_i32) .and. (basis%natom >= 2_i32) .and. &
                all(abs(occ_vals(1:n_occ) - occ_vals(1)) < 1.0e-10_dp)
      if (can_loc) then
        tl0 = wall_time_sec()
        allocate(c_loc(basis%nao, n_occ))
        if (present(mpi_ctx)) then
          if (.not. mpi_ctx%enabled .or. mpi_ctx%nprocs <= 1_i32 .or. mpi_ctx%rank == 0_i32) then
            call localize_occupied_mos_pm(basis, state%overlap, n_occ, c_occ(:, 1:n_occ), c_loc, err)
          else
            c_loc = 0.0_dp
            call err%clear()
          end if
          if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
            call mpi_bcast_2d_dp(mpi_ctx, c_loc, err)
          end if
        else
          call localize_occupied_mos_pm(basis, state%overlap, n_occ, c_occ(:, 1:n_occ), c_loc, err)
        end if
        tl1 = wall_time_sec()
        if (present(perf)) perf%t_localize = perf%t_localize + (tl1 - tl0)
        if (.not. err%is_ok()) then; deallocate(c_occ, occ_vals, c_loc); return; end if
        call eval_mo_matrix_on_quad(quad, basis, n_occ, c_loc, mo_vals, err)
        deallocate(c_loc)
      else
        if (present(mpi_ctx)) then
          if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
            call mpi_bcast_2d_dp(mpi_ctx, c_occ(:, 1:n_occ), err)
            if (.not. err%is_ok()) then; deallocate(c_occ, occ_vals); return; end if
          end if
        end if
        call eval_mo_matrix_on_quad(quad, basis, n_occ, c_occ(:, 1:n_occ), mo_vals, err)
      end if
      deallocate(c_occ)
      if (.not. err%is_ok()) then; deallocate(occ_vals); return; end if

      if (present(loc_idx_out) .and. present(deloc_mat_out)) then
        call compute_basin_overlaps_from_mos(quad, n_occ, mo_vals, occ_vals, spin_fac, &
                                             basin_ids, nb, loc_idx_out, deloc_mat_out, err, &
                                             slot_of_pt_in=slot_of_pt_in)
        if (.not. err%is_ok()) then; deallocate(mo_vals, occ_vals); return; end if
      end if

      if (use_sym) then
        call compute_hf_exchange_from_orbitals(quad, n_occ, mo_vals, occ_vals, spin_fac, &
                                               basin_ids, nb, x_matrix, err, &
                                               backend=bk, eps_fmm=eps, kern_in=kern_ptr, &
                                               graph_in=graph_ptr, tree_in=tree_ptr, &
                                               eps_screen=escreen / real(n_spins, dp), &
                                               max_batch_nd=b_cap, max_mem_mb=mem_mb, &
                                               slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, &
                                               perf=perf, screen_report=srep_spin, &
                                               isdf_mode=isdf_mode, isdf_rank_factor=isdf_rank_factor, &
                                               src_basin_mask=sym_in%is_rep_basin)
      else
        call compute_hf_exchange_from_orbitals(quad, n_occ, mo_vals, occ_vals, spin_fac, &
                                               basin_ids, nb, x_matrix, err, &
                                               backend=bk, eps_fmm=eps, kern_in=kern_ptr, &
                                               graph_in=graph_ptr, tree_in=tree_ptr, &
                                               eps_screen=escreen / real(n_spins, dp), &
                                               max_batch_nd=b_cap, max_mem_mb=mem_mb, &
                                               slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, &
                                               perf=perf, screen_report=srep_spin, &
                                               isdf_mode=isdf_mode, isdf_rank_factor=isdf_rank_factor)
      end if
      deallocate(mo_vals, occ_vals)
      if (.not. err%is_ok()) then
        if (bk == COULOMB_BACKEND_OCTREE_FMM .and. .not. present(tree_in)) call cell_fmm_tree_destroy(local_tree)
        return
      end if

      srep_tot%n_total       = srep_tot%n_total       + srep_spin%n_total
      srep_tot%n_kept        = srep_tot%n_kept        + srep_spin%n_kept
      srep_tot%n_screened    = srep_tot%n_screened    + srep_spin%n_screened
      srep_tot%energy_budget = escreen
      srep_tot%total_bound   = srep_tot%total_bound   + srep_spin%total_bound
      srep_tot%discarded_energy_bound = srep_tot%discarded_energy_bound + srep_spin%discarded_energy_bound
    end do

    if (use_sym) then
      call symmetry_expand_basin_matrix(sym_in, x_matrix)
      if (present(loc_idx_out))   call symmetry_expand_basin_vector(sym_in, loc_idx_out)
      if (present(deloc_mat_out)) call symmetry_expand_basin_matrix(sym_in, deloc_mat_out)
    else
      x_matrix = 0.5_dp * (x_matrix + transpose(x_matrix))
    end if

    if (bk == COULOMB_BACKEND_OCTREE_FMM .and. .not. present(tree_in)) then
      call cell_fmm_tree_destroy(local_tree)
    end if
    t1 = wall_time_sec()
    if (present(perf)) perf%t_exchange = perf%t_exchange + (t1 - t0)
    if (present(screen_report)) screen_report = srep_tot
    call err%clear()
  end subroutine compute_hf_exchange_matrix

end module librsbint_exchange_hf
