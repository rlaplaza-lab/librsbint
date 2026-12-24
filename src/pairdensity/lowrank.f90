module librsbint_lowrank
  use librsbint_kinds,     only: dp, i32, i64
  use librsbint_errors,    only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_rdm,       only: rdm2_factors_t
  use librsbint_screening, only: pair_coulomb_energy_bound, screen_pairs_by_energy_bound, &
                                 screening_report_t
  implicit none
  private

  type, public :: lowrank_report_t
    integer(i32) :: original_rank        = 0_i32
    integer(i32) :: compressed_rank      = 0_i32
    real(dp)     :: energy_budget        = 0.0_dp
    real(dp)     :: discarded_energy_est = 0.0_dp
    real(dp)     :: max_chol_diag_res    = 0.0_dp
  end type lowrank_report_t

  public :: compress_rdm2_factors_energy_audited
  public :: pivoted_cholesky_psd

contains

  ! Energy-audited low-rank compression of an indefinite rdm2_factors_t using the
  ! rigorous L1-L2 Coulomb energy upper bound on the actual grid factors f_k(r).
  ! Never relies on raw Euclidean SVD thresholds alone (Spec Sec 8.3).
  subroutine compress_rdm2_factors_energy_audited(nq, w_quad, mo_grid, factors_in, eps_energy, &
                                                factors_out, report, err)
    integer(i64),         intent(in)  :: nq
    real(dp),             intent(in)  :: w_quad(nq)
    real(dp),             intent(in)  :: mo_grid(nq, *)
    type(rdm2_factors_t), intent(in)  :: factors_in
    real(dp),             intent(in)  :: eps_energy
    type(rdm2_factors_t), intent(out) :: factors_out
    type(lowrank_report_t), intent(out) :: report
    type(error_t),        intent(inout) :: err

    real(dp), allocatable :: f_k(:), e_bounds(:)
    logical,  allocatable :: keep(:)
    type(screening_report_t) :: srep
    integer(i32) :: k, ii, p, q_idx, r_new, k_out
    integer(i64) :: iq
    real(dp) :: u_ik

    report%original_rank   = factors_in%rank
    report%compressed_rank = factors_in%rank
    report%energy_budget   = max(0.0_dp, eps_energy)
    report%discarded_energy_est = 0.0_dp

    factors_out%nmo    = factors_in%nmo
    factors_out%n_pair = factors_in%n_pair
    factors_out%diag   = factors_in%diag
    if (allocated(factors_in%pair_p)) then
      allocate(factors_out%pair_p(factors_in%n_pair), factors_out%pair_q(factors_in%n_pair))
      factors_out%pair_p = factors_in%pair_p
      factors_out%pair_q = factors_in%pair_q
    end if

    if (factors_in%rank <= 0_i32) then
      factors_out%rank = 0_i32
      allocate(factors_out%lambda(1), factors_out%vecs(max(1_i32, factors_in%n_pair), 1))
      factors_out%lambda = 0.0_dp; factors_out%vecs = 0.0_dp
      call err%clear(); return
    end if

    allocate(f_k(nq), e_bounds(factors_in%rank), keep(factors_in%rank))

    do k = 1_i32, factors_in%rank
      f_k = 0.0_dp
      do ii = 1_i32, factors_in%n_pair
        u_ik = factors_in%vecs(ii, k)
        if (abs(u_ik) <= 1.0e-15_dp) cycle
        p     = factors_in%pair_p(ii)
        q_idx = factors_in%pair_q(ii)
        do iq = 1_i64, nq
          f_k(iq) = f_k(iq) + u_ik * mo_grid(iq, p) * mo_grid(iq, q_idx)
        end do
      end do
      e_bounds(k) = pair_coulomb_energy_bound(nq, w_quad, f_k, factors_in%lambda(k))
    end do

    call screen_pairs_by_energy_bound(factors_in%rank, e_bounds, eps_energy, keep, srep)

    r_new = srep%n_kept
    factors_out%rank = r_new
    factors_out%diag%factor_rank = r_new
    allocate(factors_out%lambda(max(1_i32, r_new)), &
             factors_out%vecs(factors_in%n_pair, max(1_i32, r_new)))
    factors_out%lambda = 0.0_dp
    factors_out%vecs   = 0.0_dp

    k_out = 0_i32
    do k = 1_i32, factors_in%rank
      if (keep(k)) then
        k_out = k_out + 1_i32
        factors_out%lambda(k_out)  = factors_in%lambda(k)
        factors_out%vecs(:, k_out) = factors_in%vecs(:, k)
      end if
    end do

    report%compressed_rank      = r_new
    report%discarded_energy_est = srep%discarded_energy_bound
    deallocate(f_k, e_bounds, keep)
    call err%clear()
  end subroutine compress_rdm2_factors_energy_audited

  ! Pivoted Cholesky decomposition of a symmetric positive semi-definite matrix A(n, n):
  !   A ~= L(:, 1:rank) * L(:, 1:rank)^T
  ! Stops when max remaining diagonal <= tol, reporting exact trace/max diagonal residual.
  subroutine pivoted_cholesky_psd(n, a_mat, tol, max_rank, l_fac, rank, max_diag_res, err)
    integer(i32), intent(in)  :: n, max_rank
    real(dp),     intent(in)  :: a_mat(n, n), tol
    real(dp), allocatable, intent(out) :: l_fac(:,:)
    integer(i32), intent(out) :: rank
    real(dp),     intent(out) :: max_diag_res
    type(error_t), intent(inout) :: err

    real(dp), allocatable :: diag(:), l_work(:,:)
    integer(i32) :: k, i, piv, r_lim, istat
    real(dp) :: dmax, inv_sq, dot_v

    rank = 0_i32
    max_diag_res = 0.0_dp
    if (n <= 0_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "n must be positive in pivoted_cholesky_psd")
      return
    end if

    r_lim = min(n, max(1_i32, max_rank))
    allocate(diag(n), l_work(n, r_lim), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate pivoted Cholesky workspace")
      return
    end if
    l_work = 0.0_dp
    do i = 1_i32, n
      diag(i) = a_mat(i, i)
    end do

    do k = 1_i32, r_lim
      piv  = 1_i32
      dmax = diag(1)
      do i = 2_i32, n
        if (diag(i) > dmax) then
          dmax = diag(i); piv = i
        end if
      end do
      if (dmax <= max(0.0_dp, tol)) exit

      rank   = k
      inv_sq = 1.0_dp / sqrt(dmax)
      do i = 1_i32, n
        dot_v = 0.0_dp
        if (k > 1_i32) dot_v = dot_product(l_work(i, 1:k-1), l_work(piv, 1:k-1))
        l_work(i, k) = (a_mat(i, piv) - dot_v) * inv_sq
      end do
      do i = 1_i32, n
        diag(i) = max(0.0_dp, diag(i) - l_work(i, k) * l_work(i, k))
      end do
      diag(piv) = 0.0_dp
    end do

    max_diag_res = maxval(diag)
    allocate(l_fac(n, max(1_i32, rank)))
    if (rank > 0_i32) then
      l_fac(:, 1:rank) = l_work(:, 1:rank)
    else
      l_fac = 0.0_dp
    end if

    deallocate(diag, l_work)
    call err%clear()
  end subroutine pivoted_cholesky_psd

end module librsbint_lowrank
