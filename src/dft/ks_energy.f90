module librsbint_ks_energy
  use librsbint_kinds,         only: dp, i32, i64
  use librsbint_errors,        only: error_t, LIBRSBINT_ERR_INTERNAL
  use librsbint_labels,        only: CLASS_OK
  use librsbint_utils,         only: find_basin_slot
  use librsbint_basis,         only: gaussian_basis_t
  use librsbint_orbitals,      only: electronic_state_t
  use librsbint_density,       only: eval_density_batch
  use librsbint_adaptive,      only: quadrature_t
  use librsbint_symmetry,      only: basin_symmetry_t, symmetry_matches_basins, &
                                     symmetry_expand_basin_vector
  use librsbint_libxc_adapter, only: xc_functional_t, xc_eval_exc_batch
  use librsbint_omp_utils,     only: omp_max_threads_safe, omp_thread_num_safe
  use librsbint_mpi_context,   only: mpi_context_t, mpi_allreduce_sum_1d_dp, mpi_allreduce_max_i32
  implicit none
  private

  public :: integrate_semilocal_xc

contains

  ! Integrate semilocal KS XC energy per basin in OpenMP + MPI parallel over octree cells:
  !   E_{xc, A}^{semi} = integral_{Omega_A} rho(r) * eps_{xc}^{semi}(r) dr
  subroutine integrate_semilocal_xc(quad, basis, state, xc, basin_ids, nb, &
                                    exc_semi_basin, exc_semi_total, err, &
                                    slot_of_pt_in, mpi_ctx, sym_in)
    type(quadrature_t),       intent(in)  :: quad
    type(gaussian_basis_t),   intent(in)  :: basis
    type(electronic_state_t), intent(in)  :: state
    type(xc_functional_t),    intent(in)  :: xc
    integer(i64),             intent(in)  :: basin_ids(:)
    integer(i32),             intent(in)  :: nb
    real(dp),                 intent(out) :: exc_semi_basin(nb), exc_semi_total
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in), optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in), optional :: mpi_ctx
    type(basin_symmetry_t),   intent(in), optional :: sym_in

    integer(i32) :: nt, tid, ic, npts_c, max_npts_c, q_loc, slot, rank, nprocs, err_loc, err_glob
    integer(i64) :: q0, q1, idx_g
    real(dp), allocatable :: exc_tl(:,:)
    real(dp), allocatable :: ra(:), rb(:), ga(:,:), gb(:,:), ta(:), tb(:), la(:), lb(:), eps_xc(:)
    logical,  allocatable :: is_rep(:)
    real(dp) :: rho_tot
    logical :: any_err, has_slots, use_sym, cell_needed
    type(error_t) :: local_err, first_err, sync_err

    exc_semi_basin = 0.0_dp
    exc_semi_total = 0.0_dp
    if (nb <= 0_i32 .or. quad%nq <= 0_i64 .or. quad%ncells <= 0_i32) then
      call err%clear(); return
    end if

    rank = 0_i32; nprocs = 1_i32
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank = mpi_ctx%rank; nprocs = mpi_ctx%nprocs
      end if
    end if

    max_npts_c = 1_i32
    do ic = 1_i32, quad%ncells
      npts_c = int(quad%cell_offsets(ic + 1_i32) - quad%cell_offsets(ic), i32)
      if (npts_c > max_npts_c) max_npts_c = npts_c
    end do

    has_slots = present(slot_of_pt_in)
    use_sym = .false.
    if (present(sym_in)) use_sym = symmetry_matches_basins(sym_in, nb, basin_ids)
    allocate(is_rep(max(1_i32, nb)))
    if (use_sym) then
      is_rep(1:nb) = sym_in%is_rep_basin(1:nb)
    else
      is_rep = .true.
    end if

    nt = max(1_i32, omp_max_threads_safe())
    allocate(exc_tl(nb, nt))
    exc_tl  = 0.0_dp
    any_err = .false.
    call first_err%clear()

    !$omp parallel default(none) &
    !$omp shared(quad, basis, state, xc, basin_ids, nb, exc_tl, any_err, first_err, &
    !$omp        rank, nprocs, has_slots, slot_of_pt_in, is_rep, use_sym, max_npts_c) &
    !$omp private(tid, ic, q0, q1, npts_c, ra, rb, ga, gb, ta, tb, la, lb, eps_xc, &
    !$omp         q_loc, idx_g, slot, rho_tot, cell_needed, local_err)
    tid = omp_thread_num_safe() + 1_i32
    call local_err%clear()
    allocate(ra(max_npts_c), rb(max_npts_c), eps_xc(max_npts_c))
    if (xc%needs_grad) allocate(ga(3, max_npts_c), gb(3, max_npts_c))
    if (xc%needs_tau)  allocate(ta(max_npts_c), tb(max_npts_c))
    if (xc%needs_lapl) allocate(la(max_npts_c), lb(max_npts_c))

    !$omp do schedule(dynamic, 4)
    do ic = rank + 1_i32, quad%ncells, nprocs
      q0 = quad%cell_offsets(ic); q1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      npts_c = int(q1 - q0 + 1_i64, i32)
      if (npts_c <= 0_i32) cycle

      if (use_sym) then
        cell_needed = .false.
        do q_loc = 1_i32, npts_c
          idx_g = q0 + int(q_loc - 1_i32, i64)
          if (has_slots) then
            slot = slot_of_pt_in(idx_g)
          else if (quad%status(idx_g) == CLASS_OK .and. quad%basin_id(idx_g) > 0_i64) then
            slot = find_basin_slot(nb, basin_ids, quad%basin_id(idx_g))
          else
            slot = 0_i32
          end if
          if (slot > 0_i32 .and. slot <= nb) then
            if (is_rep(slot)) then
              cell_needed = .true.; exit
            end if
          end if
        end do
        if (.not. cell_needed) cycle
      end if

      if (xc%needs_lapl) then
        call eval_density_batch(basis, state, quad%x(:, q0:q1), ra(1:npts_c), rb(1:npts_c), &
                                grad_a=ga(:, 1:npts_c), grad_b=gb(:, 1:npts_c), &
                                tau_a=ta(1:npts_c), tau_b=tb(1:npts_c), &
                                lap_a=la(1:npts_c), lap_b=lb(1:npts_c))
        call xc_eval_exc_batch(xc, npts_c, ra(1:npts_c), rb(1:npts_c), eps_xc(1:npts_c), local_err, &
                               grad_a=ga(:, 1:npts_c), grad_b=gb(:, 1:npts_c), &
                               tau_a=ta(1:npts_c), tau_b=tb(1:npts_c), &
                               lap_a=la(1:npts_c), lap_b=lb(1:npts_c))
      else if (xc%needs_tau) then
        call eval_density_batch(basis, state, quad%x(:, q0:q1), ra(1:npts_c), rb(1:npts_c), &
                                grad_a=ga(:, 1:npts_c), grad_b=gb(:, 1:npts_c), &
                                tau_a=ta(1:npts_c), tau_b=tb(1:npts_c))
        call xc_eval_exc_batch(xc, npts_c, ra(1:npts_c), rb(1:npts_c), eps_xc(1:npts_c), local_err, &
                               grad_a=ga(:, 1:npts_c), grad_b=gb(:, 1:npts_c), &
                               tau_a=ta(1:npts_c), tau_b=tb(1:npts_c))
      else if (xc%needs_grad) then
        call eval_density_batch(basis, state, quad%x(:, q0:q1), ra(1:npts_c), rb(1:npts_c), &
                                grad_a=ga(:, 1:npts_c), grad_b=gb(:, 1:npts_c))
        call xc_eval_exc_batch(xc, npts_c, ra(1:npts_c), rb(1:npts_c), eps_xc(1:npts_c), local_err, &
                               grad_a=ga(:, 1:npts_c), grad_b=gb(:, 1:npts_c))
      else
        call eval_density_batch(basis, state, quad%x(:, q0:q1), ra(1:npts_c), rb(1:npts_c))
        call xc_eval_exc_batch(xc, npts_c, ra(1:npts_c), rb(1:npts_c), eps_xc(1:npts_c), local_err)
      end if

      if (.not. local_err%is_ok()) then
        !$omp critical(ks_xc_err)
        if (.not. any_err) then
          any_err   = .true.
          first_err = local_err
        end if
        !$omp end critical(ks_xc_err)
      else
        do q_loc = 1_i32, npts_c
          idx_g = q0 + int(q_loc - 1_i32, i64)
          if (has_slots) then
            slot = slot_of_pt_in(idx_g)
          else if (quad%status(idx_g) == CLASS_OK .and. quad%basin_id(idx_g) > 0_i64) then
            slot = find_basin_slot(nb, basin_ids, quad%basin_id(idx_g))
          else
            slot = 0_i32
          end if
          if (slot > 0_i32 .and. slot <= nb) then
            if (is_rep(slot)) then
              rho_tot = ra(q_loc) + rb(q_loc)
              exc_tl(slot, tid) = exc_tl(slot, tid) + quad%w(idx_g) * rho_tot * eps_xc(q_loc)
            end if
          end if
        end do
      end if
    end do
    !$omp end do

    deallocate(ra, rb, eps_xc)
    if (allocated(ga)) deallocate(ga, gb)
    if (allocated(ta)) deallocate(ta, tb)
    if (allocated(la)) deallocate(la, lb)
    !$omp end parallel

    do tid = 1_i32, nt
      exc_semi_basin = exc_semi_basin + exc_tl(:, tid)
    end do
    deallocate(exc_tl, is_rep)

    if (any_err) then
      err = first_err
    else
      call err%clear()
    end if

    if (present(mpi_ctx)) then
      err_loc = merge(0_i32, 1_i32, err%is_ok())
      call mpi_allreduce_max_i32(mpi_ctx, err_loc, err_glob, sync_err)
      if (err_glob /= 0_i32) then
        if (err%is_ok()) call err%set(LIBRSBINT_ERR_INTERNAL, "Remote MPI rank failed in semilocal XC")
        return
      else if (.not. sync_err%is_ok()) then
        err = sync_err; return
      end if
      call mpi_allreduce_sum_1d_dp(mpi_ctx, exc_semi_basin, err)
      if (.not. err%is_ok()) return
    else if (.not. err%is_ok()) then
      return
    end if

    if (use_sym) call symmetry_expand_basin_vector(sym_in, exc_semi_basin)

    exc_semi_total = sum(exc_semi_basin)
    call err%clear()
  end subroutine integrate_semilocal_xc

end module librsbint_ks_energy
