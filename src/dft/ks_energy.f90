module librsbint_ks_energy
  use librsbint_kinds,         only: dp, i32, i64
  use librsbint_errors,        only: error_t, LIBRSBINT_ERR_INTERNAL
  use librsbint_labels,        only: CLASS_OK
  use librsbint_basis,         only: gaussian_basis_t
  use librsbint_orbitals,      only: electronic_state_t
  use librsbint_density,       only: eval_density_batch
  use librsbint_adaptive,      only: quadrature_t
  use librsbint_libxc_adapter, only: xc_functional_t, xc_eval_exc_batch
  use librsbint_omp_utils,     only: omp_max_threads_safe, omp_thread_num_safe
  use librsbint_mpi_context,   only: mpi_context_t, mpi_allreduce_sum_1d_dp
  implicit none
  private

  public :: integrate_semilocal_xc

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

  ! Integrate semilocal KS XC energy per basin in OpenMP + MPI parallel over octree cells:
  !   E_{xc, A}^{semi} = integral_{Omega_A} rho(r) * eps_{xc}^{semi}(r) dr
  subroutine integrate_semilocal_xc(quad, basis, state, xc, basin_ids, nb, &
                                    exc_semi_basin, exc_semi_total, err, &
                                    slot_of_pt_in, mpi_ctx)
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

    integer(i32) :: nt, tid, ic, npts_c, q_loc, slot, rank, nprocs
    integer(i64) :: q0, q1, idx_g
    real(dp), allocatable :: exc_tl(:,:)
    real(dp), allocatable :: ra(:), rb(:), ga(:,:), gb(:,:), ta(:), tb(:), la(:), lb(:), eps_xc(:)
    real(dp) :: rho_tot
    logical :: any_err, has_slots
    type(error_t) :: local_err

    exc_semi_basin = 0.0_dp
    exc_semi_total = 0.0_dp
    if (nb <= 0_i32 .or. quad%nq <= 0_i64 .or. quad%ncells <= 0_i32) then
      call err%clear(); return
    end if

    rank   = 0_i32
    nprocs = 1_i32
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank   = mpi_ctx%rank
        nprocs = mpi_ctx%nprocs
      end if
    end if

    has_slots = present(slot_of_pt_in)
    nt = max(1_i32, omp_max_threads_safe())
    allocate(exc_tl(nb, nt))
    exc_tl  = 0.0_dp
    any_err = .false.

    !$omp parallel default(none) &
    !$omp shared(quad, basis, state, xc, basin_ids, nb, exc_tl, any_err, rank, nprocs, has_slots, slot_of_pt_in) &
    !$omp private(tid, ic, q0, q1, npts_c, ra, rb, ga, gb, ta, tb, la, lb, eps_xc, q_loc, idx_g, slot, rho_tot, local_err)
    tid = omp_thread_num_safe() + 1_i32
    call local_err%clear()

    !$omp do schedule(dynamic, 4)
    do ic = rank + 1_i32, quad%ncells, nprocs
      q0 = quad%cell_offsets(ic)
      q1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      npts_c = int(q1 - q0 + 1_i64, i32)
      if (npts_c <= 0_i32) cycle

      allocate(ra(npts_c), rb(npts_c), eps_xc(npts_c))
      if (xc%needs_tau) then
        allocate(ga(3, npts_c), gb(3, npts_c), ta(npts_c), tb(npts_c), la(npts_c), lb(npts_c))
        call eval_density_batch(basis, state, quad%x(:, q0:q1), ra, rb, &
                                grad_a=ga, grad_b=gb, tau_a=ta, tau_b=tb, lap_a=la, lap_b=lb)
        call xc_eval_exc_batch(xc, npts_c, ra, rb, eps_xc, local_err, &
                               grad_a=ga, grad_b=gb, tau_a=ta, tau_b=tb, lap_a=la, lap_b=lb)
        deallocate(ga, gb, ta, tb, la, lb)
      else if (xc%needs_grad) then
        allocate(ga(3, npts_c), gb(3, npts_c))
        call eval_density_batch(basis, state, quad%x(:, q0:q1), ra, rb, grad_a=ga, grad_b=gb)
        call xc_eval_exc_batch(xc, npts_c, ra, rb, eps_xc, local_err, grad_a=ga, grad_b=gb)
        deallocate(ga, gb)
      else
        call eval_density_batch(basis, state, quad%x(:, q0:q1), ra, rb)
        call xc_eval_exc_batch(xc, npts_c, ra, rb, eps_xc, local_err)
      end if

      if (.not. local_err%is_ok()) then
        !$omp atomic write
        any_err = .true.
      else
        do q_loc = 1_i32, npts_c
          idx_g = q0 + int(q_loc - 1_i32, i64)
          if (has_slots) then
            slot = slot_of_pt_in(idx_g)
          else if (quad%status(idx_g) == CLASS_OK .and. quad%basin_id(idx_g) > 0_i64) then
            slot = find_slot(basin_ids, nb, quad%basin_id(idx_g))
          else
            slot = 0_i32
          end if
          if (slot > 0_i32 .and. slot <= nb) then
            rho_tot = ra(q_loc) + rb(q_loc)
            exc_tl(slot, tid) = exc_tl(slot, tid) + quad%w(idx_g) * rho_tot * eps_xc(q_loc)
          end if
        end do
      end if

      deallocate(ra, rb, eps_xc)
    end do
    !$omp end do
    !$omp end parallel

    if (any_err) then
      deallocate(exc_tl)
      call err%set(LIBRSBINT_ERR_INTERNAL, "Libxc error during semilocal XC integration")
      return
    end if

    do tid = 1_i32, nt
      exc_semi_basin = exc_semi_basin + exc_tl(:, tid)
    end do
    deallocate(exc_tl)

    if (present(mpi_ctx)) then
      call mpi_allreduce_sum_1d_dp(mpi_ctx, exc_semi_basin, err)
      if (.not. err%is_ok()) return
    end if

    exc_semi_total = sum(exc_semi_basin)
    call err%clear()
  end subroutine integrate_semilocal_xc

end module librsbint_ks_energy
