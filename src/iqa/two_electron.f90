module librsbint_two_electron
  use librsbint_kinds,            only: dp, i32, i64
  use librsbint_errors,           only: error_t, LIBRSBINT_ERR_INVALID_ARG
  use librsbint_utils,            only: build_point_slot_map
  use librsbint_basis,            only: gaussian_basis_t
  use librsbint_orbitals,         only: electronic_state_t
  use librsbint_density,          only: eval_density_batch
  use librsbint_adaptive,         only: quadrature_t
  use librsbint_nearfield,        only: nearfield_kernel_t, nearfield_kernel_init, &
                                        nearfield_graph_t, nearfield_graph_build
  use librsbint_analytic_potential, only: eval_analytic_esp_batch
  use librsbint_coulomb_direct,   only: compute_direct_coulomb_matrix
  use librsbint_fmm_adapter,      only: compute_fmm_coulomb_matrix
  use librsbint_exchange_hf,      only: compute_hf_exchange_matrix, &
                                        COULOMB_BACKEND_DIRECT, COULOMB_BACKEND_FMM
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
                                     isdf_mode, isdf_rank_factor)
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

    type(nearfield_kernel_t), target :: kern
    type(nearfield_graph_t),  target :: graph
    real(dp),     allocatable :: rho_tot(:), ra(:), rb(:), v_esp(:), row_tot(:)
    integer(i32), allocatable :: slot_loc(:)
    integer(i64) :: q, q0, q1, mem_mb
    integer(i32) :: bk, b_cap, ic, npts_c, sa, a, b
    real(dp) :: eps, escreen, t0, t1, off_sum
    logical :: do_loc, do_rowsum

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
    call nearfield_graph_build(quad, graph, err)
    if (.not. err%is_ok()) return

    ! 1. Evaluate total density on quadrature grid in OpenMP parallel over cells
    allocate(rho_tot(quad%nq))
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

    ! 2. Classical Coulomb J_AB
    t0 = wall_time_sec()
    if (bk == COULOMB_BACKEND_DIRECT) then
      call compute_direct_coulomb_matrix(quad, rho_tot, rho_tot, basin_ids, nb, j_matrix, err, &
                                         kern_in=kern, slot_of_pt_in=slot_of_pt_in)
    else if (bk == COULOMB_BACKEND_FMM) then
      call compute_fmm_coulomb_matrix(quad, rho_tot, rho_tot, basin_ids, nb, j_matrix, err, &
                                      eps_fmm=eps, kern_in=kern, graph_in=graph, &
                                      max_batch_nd=b_cap, max_mem_mb=mem_mb, perf=perf, &
                                      slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, &
                                      use_multipoles=use_multipoles)
    else
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid Coulomb backend")
    end if
    if (err%is_ok() .and. do_rowsum) then
      ! Exact analytic Gaussian ESP row-sum identity: J_AA = int_A rho * V_tot^analytic - sum_{B/=A} J_AB
      allocate(v_esp(quad%nq), row_tot(nb), slot_loc(quad%nq))
      if (present(slot_of_pt_in)) then
        slot_loc = slot_of_pt_in(1:quad%nq)
      else
        call build_point_slot_map(quad%nq, quad%basin_id, quad%status, nb, basin_ids, slot_loc)
      end if
      call eval_analytic_esp_batch(basis, state, quad%x(:, 1:quad%nq), v_esp)
      row_tot = 0.0_dp
      do q = 1_i64, quad%nq
        sa = slot_loc(q)
        if (sa > 0_i32 .and. sa <= nb) row_tot(sa) = row_tot(sa) + quad%w(q) * rho_tot(q) * v_esp(q)
      end do
      do a = 1_i32, nb
        off_sum = 0.0_dp
        do b = 1_i32, nb
          if (b /= a) off_sum = off_sum + j_matrix(a, b)
        end do
        j_matrix(a, a) = row_tot(a) - off_sum
      end do
      deallocate(v_esp, row_tot, slot_loc)
    end if
    deallocate(rho_tot)
    if (.not. err%is_ok()) return
    t1 = wall_time_sec()
    if (present(perf)) perf%t_coulomb = perf%t_coulomb + (t1 - t0)

    ! 3. Exact HF/KS determinant exchange X_AB + basin localization/delocalization (single MO pass!)
    call compute_hf_exchange_matrix(quad, basis, state, basin_ids, nb, x_matrix, err, &
                                    backend=bk, eps_fmm=eps, kern_in=kern, graph_in=graph, &
                                    pair_batch_size=b_cap, perf=perf, eps_screen=escreen, &
                                    screen_report=screen_report, localize_mos=do_loc, &
                                    max_mem_mb=mem_mb, slot_of_pt_in=slot_of_pt_in, &
                                    mpi_ctx=mpi_ctx, loc_idx_out=loc_idx, deloc_mat_out=deloc_mat, &
                                    isdf_mode=isdf_mode, isdf_rank_factor=isdf_rank_factor)
  end subroutine compute_hf_two_electron

end module librsbint_two_electron
