module librsbint_ks_energy
  use librsbint_kinds,         only: dp, i32, i64
  use librsbint_errors,        only: error_t
  use librsbint_labels,        only: CLASS_OK
  use librsbint_basis,         only: gaussian_basis_t
  use librsbint_orbitals,      only: electronic_state_t
  use librsbint_density,       only: eval_density_batch
  use librsbint_adaptive,      only: quadrature_t
  use librsbint_libxc_adapter, only: xc_functional_t, xc_eval_exc_batch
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

  ! Integrate semilocal KS XC energy per basin:
  !   E_{xc, A}^{semi} = integral_{Omega_A} rho(r) * eps_{xc}^{semi}(r) dr
  subroutine integrate_semilocal_xc(quad, basis, state, xc, basin_ids, nb, &
                                    exc_semi_basin, exc_semi_total, err)
    type(quadrature_t),       intent(in)  :: quad
    type(gaussian_basis_t),   intent(in)  :: basis
    type(electronic_state_t), intent(in)  :: state
    type(xc_functional_t),    intent(in)  :: xc
    integer(i64),             intent(in)  :: basin_ids(:)
    integer(i32),             intent(in)  :: nb
    real(dp),                 intent(out) :: exc_semi_basin(nb), exc_semi_total
    type(error_t),            intent(inout) :: err

    integer(i64), parameter :: CHUNK = 1024_i64
    integer(i64) :: q0, q1
    integer(i32) :: nchunk, q, slot
    real(dp), allocatable :: ra(:), rb(:), ga(:,:), gb(:,:), ta(:), tb(:), la(:), lb(:), eps_xc(:)
    real(dp) :: rho_tot

    exc_semi_basin = 0.0_dp
    exc_semi_total = 0.0_dp
    if (nb <= 0_i32 .or. quad%nq <= 0_i64) then
      call err%clear(); return
    end if

    allocate(ra(CHUNK), rb(CHUNK), eps_xc(CHUNK))
    if (xc%needs_grad) allocate(ga(3, CHUNK), gb(3, CHUNK))
    if (xc%needs_tau)  allocate(ta(CHUNK), tb(CHUNK), la(CHUNK), lb(CHUNK))

    q0 = 1_i64
    do while (q0 <= quad%nq)
      q1 = min(quad%nq, q0 + CHUNK - 1_i64)
      nchunk = int(q1 - q0 + 1_i64, i32)

      if (xc%needs_tau) then
        call eval_density_batch(basis, state, quad%x(:, q0:q1), ra(1:nchunk), rb(1:nchunk), &
                                grad_a=ga(:, 1:nchunk), grad_b=gb(:, 1:nchunk), &
                                tau_a=ta(1:nchunk), tau_b=tb(1:nchunk), &
                                lap_a=la(1:nchunk), lap_b=lb(1:nchunk))
        call xc_eval_exc_batch(xc, nchunk, ra(1:nchunk), rb(1:nchunk), eps_xc(1:nchunk), err, &
                               grad_a=ga(:, 1:nchunk), grad_b=gb(:, 1:nchunk), &
                               tau_a=ta(1:nchunk), tau_b=tb(1:nchunk), &
                               lap_a=la(1:nchunk), lap_b=lb(1:nchunk))
      else if (xc%needs_grad) then
        call eval_density_batch(basis, state, quad%x(:, q0:q1), ra(1:nchunk), rb(1:nchunk), &
                                grad_a=ga(:, 1:nchunk), grad_b=gb(:, 1:nchunk))
        call xc_eval_exc_batch(xc, nchunk, ra(1:nchunk), rb(1:nchunk), eps_xc(1:nchunk), err, &
                               grad_a=ga(:, 1:nchunk), grad_b=gb(:, 1:nchunk))
      else
        call eval_density_batch(basis, state, quad%x(:, q0:q1), ra(1:nchunk), rb(1:nchunk))
        call xc_eval_exc_batch(xc, nchunk, ra(1:nchunk), rb(1:nchunk), eps_xc(1:nchunk), err)
      end if

      if (.not. err%is_ok()) then
        deallocate(ra, rb, eps_xc)
        if (allocated(ga)) deallocate(ga, gb)
        if (allocated(ta)) deallocate(ta, tb, la, lb)
        return
      end if

      do q = 1_i32, nchunk
        if (quad%status(q0 + q - 1_i64) == CLASS_OK .and. quad%basin_id(q0 + q - 1_i64) > 0_i64) then
          slot = find_slot(basin_ids, nb, quad%basin_id(q0 + q - 1_i64))
          if (slot > 0_i32) then
            rho_tot = ra(q) + rb(q)
            exc_semi_basin(slot) = exc_semi_basin(slot) + quad%w(q0 + q - 1_i64) * rho_tot * eps_xc(q)
          end if
        end if
      end do

      q0 = q1 + 1_i64
    end do

    exc_semi_total = sum(exc_semi_basin)

    deallocate(ra, rb, eps_xc)
    if (allocated(ga)) deallocate(ga, gb)
    if (allocated(ta)) deallocate(ta, tb, la, lb)
    call err%clear()
  end subroutine integrate_semilocal_xc

end module librsbint_ks_energy
