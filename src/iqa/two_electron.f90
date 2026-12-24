module librsbint_two_electron
  use librsbint_kinds,            only: dp, i32, i64
  use librsbint_errors,           only: error_t, LIBRSBINT_ERR_INVALID_ARG
  use librsbint_basis,            only: gaussian_basis_t
  use librsbint_orbitals,         only: electronic_state_t
  use librsbint_density,          only: eval_density_batch
  use librsbint_adaptive,         only: quadrature_t
  use librsbint_nearfield,        only: nearfield_kernel_t, nearfield_kernel_init
  use librsbint_coulomb_direct,   only: compute_direct_coulomb_matrix
  use librsbint_fmm_adapter,      only: compute_fmm_coulomb_matrix
  use librsbint_orbital_products, only: compute_basin_overlaps_and_deloc
  use librsbint_exchange_hf,      only: compute_hf_exchange_matrix, &
                                        COULOMB_BACKEND_DIRECT, COULOMB_BACKEND_FMM
  use librsbint_timers,           only: perf_counters_t, wall_time_sec
  implicit none
  private

  public :: compute_hf_two_electron

contains

  ! Unified M6 two-electron HF driver: shares one precomputed nearfield_kernel_t across J_AB and X_AB,
  ! plus computes basin localization/delocalization indices in the same quadrature framework.
  subroutine compute_hf_two_electron(quad, basis, state, basin_ids, nb, &
                                     j_matrix, x_matrix, loc_idx, deloc_mat, err, &
                                     backend, eps_fmm, perf)
    type(quadrature_t),       intent(in)    :: quad
    type(gaussian_basis_t),   intent(in)    :: basis
    type(electronic_state_t), intent(in)    :: state
    integer(i64),             intent(in)    :: basin_ids(:)
    integer(i32),             intent(in)    :: nb
    real(dp),                 intent(out)   :: j_matrix(nb, nb), x_matrix(nb, nb)
    real(dp),                 intent(out)   :: loc_idx(nb), deloc_mat(nb, nb)
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in),    optional :: backend
    real(dp),                 intent(in),    optional :: eps_fmm
    type(perf_counters_t),    intent(inout), optional :: perf

    type(nearfield_kernel_t), target :: kern
    real(dp), allocatable :: rho_tot(:), ra(:), rb(:)
    integer(i64) :: q0, q1
    integer(i64), parameter :: CHUNK = 2048_i64
    integer(i32) :: bk
    real(dp) :: eps, t0, t1

    j_matrix  = 0.0_dp
    x_matrix  = 0.0_dp
    loc_idx   = 0.0_dp
    deloc_mat = 0.0_dp

    bk  = COULOMB_BACKEND_DIRECT; if (present(backend)) bk  = backend
    eps = 1.0e-7_dp;              if (present(eps_fmm)) eps = eps_fmm

    if (nb <= 0_i32 .or. quad%nq <= 0_i64) then
      call err%clear(); return
    end if

    call nearfield_kernel_init(quad%rule_order, kern, err)
    if (.not. err%is_ok()) return

    ! 1. Evaluate total density on quadrature grid
    allocate(rho_tot(quad%nq), ra(min(CHUNK, quad%nq)), rb(min(CHUNK, quad%nq)))
    q0 = 1_i64
    do while (q0 <= quad%nq)
      q1 = min(quad%nq, q0 + CHUNK - 1_i64)
      call eval_density_batch(basis, state, quad%x(:, q0:q1), ra(1:q1-q0+1), rb(1:q1-q0+1))
      rho_tot(q0:q1) = ra(1:q1-q0+1) + rb(1:q1-q0+1)
      q0 = q1 + 1_i64
    end do
    deallocate(ra, rb)

    ! 2. Classical Coulomb J_AB
    t0 = wall_time_sec()
    if (bk == COULOMB_BACKEND_DIRECT) then
      call compute_direct_coulomb_matrix(quad, rho_tot, rho_tot, basin_ids, nb, j_matrix, err, kern_in=kern)
    else if (bk == COULOMB_BACKEND_FMM) then
      call compute_fmm_coulomb_matrix(quad, rho_tot, rho_tot, basin_ids, nb, j_matrix, err, &
                                      eps_fmm=eps, kern_in=kern, perf=perf)
    else
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid Coulomb backend")
    end if
    deallocate(rho_tot)
    if (.not. err%is_ok()) return
    t1 = wall_time_sec()
    if (present(perf)) perf%t_coulomb = perf%t_coulomb + (t1 - t0)

    ! 3. Exact HF determinant exchange X_AB
    call compute_hf_exchange_matrix(quad, basis, state, basin_ids, nb, x_matrix, err, &
                                    backend=bk, eps_fmm=eps, kern_in=kern, perf=perf)
    if (.not. err%is_ok()) return

    ! 4. Basin overlaps & localization/delocalization indices
    call compute_basin_overlaps_and_deloc(quad, basis, state, basin_ids, nb, loc_idx, deloc_mat, err)
  end subroutine compute_hf_two_electron

end module librsbint_two_electron
