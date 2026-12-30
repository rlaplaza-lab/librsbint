module librsbint_two_electron
  use librsbint_kinds,            only: dp, i32, i64
  use librsbint_errors,           only: error_t, LIBRSBINT_ERR_INVALID_ARG
  use librsbint_utils,            only: build_point_slot_map
  use librsbint_basis,            only: gaussian_basis_t
  use librsbint_orbitals,         only: electronic_state_t
  use librsbint_density,          only: eval_density_batch
  use librsbint_adaptive,         only: quadrature_t
  use librsbint_symmetry,         only: basin_symmetry_t, symmetry_matches_basins, &
                                        symmetry_expand_basin_matrix
  use librsbint_nearfield,        only: nearfield_kernel_t, nearfield_kernel_init, &
                                        nearfield_graph_t, nearfield_graph_build
  use librsbint_analytic_potential, only: eval_analytic_esp_batch
  use librsbint_coulomb_direct,   only: compute_direct_coulomb_matrix
  use librsbint_cell_fmm,         only: cell_fmm_tree_t, cell_fmm_tree_build, cell_fmm_tree_destroy, &
                                        compute_cell_fmm_coulomb_matrix
  use librsbint_fmm_adapter,      only: compute_fmm_coulomb_matrix
  use librsbint_exchange_hf,      only: compute_hf_exchange_matrix, &
                                        COULOMB_BACKEND_DIRECT, COULOMB_BACKEND_FMM, &
                                        COULOMB_BACKEND_OCTREE_FMM
  use librsbint_screening,        only: screening_report_t
  use librsbint_mpi_context,      only: mpi_context_t
  use librsbint_timers,           only: perf_counters_t, wall_time_sec
  implicit none
  private

  public :: compute_hf_two_electron

contains

  ! Unified two-electron HF/KS driver: shares one precomputed nearfield_kernel_t AND one
  ! nearfield_graph_t across J_AB and X_AB, computes density in OpenMP parallel over cells,
  ! and computes loc_idx / deloc_mat from the exact same MO pass as X_AB (zero redundant MO eval).
  subroutine compute_hf_two_electron(quad, basis, state, basin_ids, nb, &
                                     j_matrix, x_matrix, loc_idx, deloc_mat, err, &
                                     backend, eps_fmm, perf, localize_mos, eps_screen, &
                                     max_mem_mb, fmm_batch_cap, slot_of_pt_in, mpi_ctx, &
                                     screen_report, use_multipoles, use_analytic_rowsum, &
                                     isdf_mode, isdf_rank_factor, sym_in, rho_tot_in)
    type(quadrature_t),       intent(in)    :: quad
    type(gaussian_basis_t),   intent(in)    :: basis
    type(electronic_state_t), intent(in)    :: state
    integer(i64),             intent(in)    :: basin_ids(:)
    integer(i32),             intent(in)    :: nb
    real(dp),                 intent(out)   :: j_matrix(nb, nb), x_matrix(nb, nb)
    real(dp),                 intent(out)   :: loc_idx(nb), deloc_mat(nb, nb)
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in),    optional :: backend, fmm_batch_cap, isdf_mode
    real(dp),                 intent(in),    optional :: eps_fmm, eps_screen, isdf_rank_factor
    integer(i64),             intent(in),    optional :: max_mem_mb
    logical,                  intent(in),    optional :: localize_mos, use_multipoles, use_analytic_rowsum
    type(perf_counters_t),    intent(inout), optional :: perf
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    type(screening_report_t), intent(out),   optional :: screen_report
    type(basin_symmetry_t),   intent(in),    optional :: sym_in
    real(dp),                 intent(in),    optional :: rho_tot_in(:)

    type(nearfield_kernel_t), target :: kern
    type(nearfield_graph_t),  target :: graph
    type(cell_fmm_tree_t),    target :: fmm_tree
    real(dp),     allocatable :: rho_tot(:), ra(:), rb(:), row_tot(:), x_sub(:,:), v_sub(:)
    integer(i32), allocatable :: slot_loc(:)
    integer(i64), allocatable :: rep_idx(:)
    logical,      allocatable :: active_b(:)
    integer(i64) :: q, q0, q1, mem_mb, n_sub, idx_r
    integer(i32) :: bk, b_cap, ic, npts_c, sa, a, b
    real(dp) :: eps, escreen, t0, t1, off_sum
    logical :: do_loc, do_rowsum, use_sym, has_rho_cache

    j_matrix  = 0.0_dp
    x_matrix  = 0.0_dp
    loc_idx   = 0.0_dp
    deloc_mat = 0.0_dp

    bk      = COULOMB_BACKEND_DIRECT; if (present(backend))       bk      = backend
    eps     = 1.0e-7_dp;              if (present(eps_fmm))       eps     = eps_fmm
    do_loc    = .true.;                 if (present(localize_mos))        do_loc    = localize_mos
    do_rowsum = .false.;                if (present(use_analytic_rowsum)) do_rowsum = use_analytic_rowsum
    escreen = 0.0_dp;                 if (present(eps_screen))    escreen = max(0.0_dp, eps_screen)
    mem_mb  = 4096_i64;               if (present(max_mem_mb))    mem_mb  = max(64_i64, max_mem_mb)
    b_cap   = 32_i32;                 if (present(fmm_batch_cap)) b_cap   = max(1_i32, fmm_batch_cap)

    if (nb <= 0_i32 .or. quad%nq <= 0_i64) then
      call err%clear(); return
    end if

    call nearfield_kernel_init(quad%rule_order, kern, err)
    if (.not. err%is_ok()) return
    if (bk == COULOMB_BACKEND_OCTREE_FMM) then
      call cell_fmm_tree_build(quad, eps, fmm_tree, err)
      if (.not. err%is_ok()) return
    else if (bk == COULOMB_BACKEND_FMM) then
      call nearfield_graph_build(quad, graph, err)
      if (.not. err%is_ok()) return
    end if

    ! 1. Reuse cached total density from 1e pass when provided, else evaluate in OpenMP parallel
    allocate(rho_tot(quad%nq))
    has_rho_cache = .false.
    if (present(rho_tot_in)) has_rho_cache = (size(rho_tot_in, kind=i64) >= quad%nq)
    if (has_rho_cache) then
      rho_tot = rho_tot_in(1:quad%nq)
    else
      !$omp parallel default(none) shared(quad, basis, state, rho_tot) &
      !$omp private(ic, q0, q1, npts_c, ra, rb)
      !$omp do schedule(dynamic, 4)
      do ic = 1_i32, quad%ncells
        q0 = quad%cell_offsets(ic)
        q1 = quad%cell_offsets(ic + 1_i32) - 1_i64
        npts_c = int(q1 - q0 + 1_i64, i32)
        if (npts_c <= 0_i32) cycle
        allocate(ra(npts_c), rb(npts_c))
        call eval_density_batch(basis, state, quad%x(:, q0:q1), ra, rb)
        rho_tot(q0:q1) = ra + rb
        deallocate(ra, rb)
      end do
      !$omp end do
      !$omp end parallel
    end if

    ! 2. Classical Coulomb J_AB
    use_sym = .false.
    if (present(sym_in)) use_sym = symmetry_matches_basins(sym_in, nb, basin_ids)

    t0 = wall_time_sec()
    if (bk == COULOMB_BACKEND_DIRECT) then
      if (use_sym) then
        call compute_direct_coulomb_matrix(quad, rho_tot, rho_tot, basin_ids, nb, j_matrix, err, &
                                           kern_in=kern, slot_of_pt_in=slot_of_pt_in, &
                                           src_basin_mask=sym_in%is_rep_basin)
      else
        call compute_direct_coulomb_matrix(quad, rho_tot, rho_tot, basin_ids, nb, j_matrix, err, &
                                           kern_in=kern, slot_of_pt_in=slot_of_pt_in)
      end if
    else if (bk == COULOMB_BACKEND_FMM) then
      if (use_sym) then
        call compute_fmm_coulomb_matrix(quad, rho_tot, rho_tot, basin_ids, nb, j_matrix, err, &
                                        eps_fmm=eps, kern_in=kern, graph_in=graph, &
                                        max_batch_nd=b_cap, max_mem_mb=mem_mb, perf=perf, &
                                        slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, &
                                        use_multipoles=use_multipoles, &
                                        src_basin_mask=sym_in%is_rep_basin)
      else
        call compute_fmm_coulomb_matrix(quad, rho_tot, rho_tot, basin_ids, nb, j_matrix, err, &
                                        eps_fmm=eps, kern_in=kern, graph_in=graph, &
                                        max_batch_nd=b_cap, max_mem_mb=mem_mb, perf=perf, &
                                        slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, &
                                        use_multipoles=use_multipoles)
      end if
    else if (bk == COULOMB_BACKEND_OCTREE_FMM) then
      if (use_sym) then
        call compute_cell_fmm_coulomb_matrix(quad, rho_tot, rho_tot, basin_ids, nb, j_matrix, err, &
                                             eps_fmm=eps, kern_in=kern, tree_in=fmm_tree, &
                                             max_batch_nd=b_cap, max_mem_mb=mem_mb, perf=perf, &
                                             slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, &
                                             src_basin_mask=sym_in%is_rep_basin, same_fg=.true.)
      else
        call compute_cell_fmm_coulomb_matrix(quad, rho_tot, rho_tot, basin_ids, nb, j_matrix, err, &
                                             eps_fmm=eps, kern_in=kern, tree_in=fmm_tree, &
                                             max_batch_nd=b_cap, max_mem_mb=mem_mb, perf=perf, &
                                             slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, &
                                             same_fg=.true.)
      end if
    else
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid Coulomb backend")
    end if
    if (err%is_ok() .and. do_rowsum) then
      ! Exact analytic Gaussian ESP row-sum identity: J_AA = int_A rho * V_tot^analytic - sum_{B/=A} J_AB
      allocate(row_tot(nb), slot_loc(quad%nq), active_b(nb))
      if (present(slot_of_pt_in)) then
        slot_loc = slot_of_pt_in(1:quad%nq)
      else
        call build_point_slot_map(quad%nq, quad%basin_id, quad%status, nb, basin_ids, slot_loc)
      end if
      if (use_sym) then
        active_b = sym_in%is_rep_basin(1:nb)
      else
        active_b = .true.
      end if

      n_sub = 0_i64
      do q = 1_i64, quad%nq
        sa = slot_loc(q)
        if (sa > 0_i32 .and. sa <= nb) then
          if (active_b(sa)) n_sub = n_sub + 1_i64
        end if
      end do

      row_tot = 0.0_dp
      if (n_sub > 0_i64) then
        allocate(x_sub(3, n_sub), v_sub(n_sub), rep_idx(n_sub))
        idx_r = 0_i64
        do q = 1_i64, quad%nq
          sa = slot_loc(q)
          if (sa > 0_i32 .and. sa <= nb) then
            if (active_b(sa)) then
              idx_r = idx_r + 1_i64
              rep_idx(idx_r)  = q
              x_sub(:, idx_r) = quad%x(:, q)
            end if
          end if
        end do
        call eval_analytic_esp_batch(basis, state, x_sub, v_sub)
        do idx_r = 1_i64, n_sub
          q  = rep_idx(idx_r)
          sa = slot_loc(q)
          row_tot(sa) = row_tot(sa) + quad%w(q) * rho_tot(q) * v_sub(idx_r)
        end do
        deallocate(x_sub, v_sub, rep_idx)
      end if

      do b = 1_i32, nb
        if (.not. active_b(b)) cycle
        off_sum = 0.0_dp
        do a = 1_i32, nb
          if (a /= b) off_sum = off_sum + j_matrix(a, b)
        end do
        j_matrix(b, b) = row_tot(b) - off_sum
      end do
      deallocate(row_tot, slot_loc, active_b)
    end if
    if (err%is_ok() .and. use_sym) call symmetry_expand_basin_matrix(sym_in, j_matrix)
    deallocate(rho_tot)
    if (.not. err%is_ok()) then
      if (bk == COULOMB_BACKEND_OCTREE_FMM) call cell_fmm_tree_destroy(fmm_tree)
      return
    end if
    t1 = wall_time_sec()
    if (present(perf)) perf%t_coulomb = perf%t_coulomb + (t1 - t0)

    ! 3. Exact HF/KS determinant exchange X_AB + basin localization/delocalization (single MO pass!)
    call compute_hf_exchange_matrix(quad, basis, state, basin_ids, nb, x_matrix, err, &
                                    backend=bk, eps_fmm=eps, kern_in=kern, graph_in=graph, &
                                    tree_in=fmm_tree, pair_batch_size=b_cap, perf=perf, &
                                    eps_screen=escreen, screen_report=screen_report, &
                                    localize_mos=do_loc, max_mem_mb=mem_mb, &
                                    slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, &
                                    loc_idx_out=loc_idx, deloc_mat_out=deloc_mat, &
                                    isdf_mode=isdf_mode, isdf_rank_factor=isdf_rank_factor, &
                                    sym_in=sym_in)
    if (bk == COULOMB_BACKEND_OCTREE_FMM) call cell_fmm_tree_destroy(fmm_tree)
  end subroutine compute_hf_two_electron

end module librsbint_two_electron
