module librsbint_rdm
  use librsbint_kinds,          only: dp, i32, i64
  use librsbint_errors,         only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC, &
                                      LIBRSBINT_ERR_INVARIANT, LIBRSBINT_ERR_INTERNAL
  use librsbint_basis,          only: gaussian_basis_t
  use librsbint_gaussian_eval,  only: eval_ao_batch
  use librsbint_orbitals,       only: electronic_state_t, eval_mo_batch
  use librsbint_adaptive,       only: quadrature_t
  use librsbint_nearfield,      only: nearfield_kernel_t, nearfield_kernel_init
  use librsbint_coulomb_direct, only: compute_direct_coulomb_matrix
  use librsbint_fmm_adapter,    only: compute_fmm_pair_batch_coulomb
  use librsbint_timers,         only: perf_counters_t
  implicit none
  private

  integer(i32), parameter, public :: RDM_ORDER_CHEMIST   = 1_i32 ! D2(p,q,r,s) -> phi_p(1)phi_q(1)phi_r(2)phi_s(2)
  integer(i32), parameter, public :: RDM_ORDER_PHYSICIST = 2_i32 ! D2(p,r,q,s) -> phi_p(1)phi_q(1)phi_r(2)phi_s(2)

  type, public :: rdm2_diagnostics_t
    real(dp)     :: trace_val           = 0.0_dp
    real(dp)     :: trace_target        = 0.0_dp
    real(dp)     :: trace_err           = 0.0_dp
    real(dp)     :: contraction_err     = 0.0_dp
    real(dp)     :: symmetry_err        = 0.0_dp
    integer(i32) :: n_pairs_full        = 0_i32
    integer(i32) :: factor_rank         = 0_i32
    integer(i32) :: n_pos_factors       = 0_i32
    integer(i32) :: n_neg_factors       = 0_i32
    real(dp)     :: discarded_frob_norm = 0.0_dp
    real(dp)     :: recon_err_max       = 0.0_dp
  end type rdm2_diagnostics_t

  ! Compact indefinite symmetric MO-pair factorization:
  !   P2(r1, r2) = sum_{k=1}^{rank} lambda(k) * f_k(r1) * f_k(r2)
  !   f_k(r)     = sum_{I=1}^{n_pair} vecs(I, k) * phi_{pair_p(I)}(r) * phi_{pair_q(I)}(r)
  type, public :: rdm2_factors_t
    integer(i32) :: nmo    = 0_i32
    integer(i32) :: n_pair = 0_i32
    integer(i32) :: rank   = 0_i32
    integer(i32), allocatable :: pair_p(:), pair_q(:)
    real(dp),     allocatable :: lambda(:)
    real(dp),     allocatable :: vecs(:,:)
    type(rdm2_diagnostics_t)  :: diag
  end type rdm2_factors_t

  interface
    subroutine dsyev(jobz, uplo, n, a, lda, w, work, lwork, info)
      import :: dp
      character(len=1), intent(in)    :: jobz, uplo
      integer,          intent(in)    :: n, lda, lwork
      real(dp),         intent(inout) :: a(lda, *)
      real(dp),         intent(out)   :: w(*), work(*)
      integer,          intent(out)   :: info
    end subroutine dsyev
  end interface

  public :: rdm2_validate_and_factorize
  public :: compute_rdm2_basin_matrix

contains

  ! Validate 2-RDM trace N(N-1) and contraction (N-1)*D1, optionally subtract Hartree D1 x D1
  ! or extract pure cumulant, and construct exact indefinite symmetric factorization via DSYEV.
  ! Pass tol_invariant < 0 to record invariants without failing (for perturbative MP2 2-RDMs).
  subroutine rdm2_validate_and_factorize(nmo, n_elec, dm1_mo, dm2_in, ordering, &
                                         subtract_hartree, eig_tol, tol_invariant, factors, err, &
                                         subtract_1rdm_exchange)
    integer(i32), intent(in)  :: nmo, ordering
    real(dp),     intent(in)  :: n_elec
    real(dp),     intent(in)  :: dm1_mo(nmo, nmo)
    real(dp),     intent(in)  :: dm2_in(nmo, nmo, nmo, nmo)
    logical,      intent(in)  :: subtract_hartree
    real(dp),     intent(in)  :: eig_tol, tol_invariant
    type(rdm2_factors_t), intent(out) :: factors
    type(error_t), intent(inout) :: err
    logical,      intent(in), optional :: subtract_1rdm_exchange

    real(dp), allocatable :: d2(:,:,:,:), m_mat(:,:), m_orig(:,:), eigvals(:), work(:)
    integer(i32), allocatable :: idx_sort(:)
    real(dp) :: tr2, tr_target, tr_err, c_err, sym_err, c_pq, d_sym, mi, mj, disc_sq, val
    real(dp) :: work_query(1)
    integer(i32) :: p, q, r, s, npair, ii, jj, k, kk, tmp_i, info, lwork, istat
    logical :: sub_ex

    sub_ex = .false.
    if (present(subtract_1rdm_exchange)) sub_ex = subtract_1rdm_exchange

    if (nmo <= 0_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "nmo must be positive in rdm2_validate_and_factorize")
      return
    end if
    if (ordering /= RDM_ORDER_CHEMIST .and. ordering /= RDM_ORDER_PHYSICIST) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unknown 2-RDM ordering (expected 1=chemist or 2=physicist)")
      return
    end if

    allocate(d2(nmo, nmo, nmo, nmo), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate chemist-ordered 2-RDM workspace")
      return
    end if

    if (ordering == RDM_ORDER_CHEMIST) then
      d2 = dm2_in
    else
      ! Physicist <p r | q s> -> Chemist (p q | r s)
      do s = 1_i32, nmo
        do r = 1_i32, nmo
          do q = 1_i32, nmo
            do p = 1_i32, nmo
              d2(p, q, r, s) = dm2_in(p, r, q, s)
            end do
          end do
        end do
      end do
    end if

    ! 1. Exact invariant checks: trace = N(N-1), contraction sum_r D2(p,q,r,r) = (N-1)*D1(p,q)
    tr2 = 0.0_dp
    do r = 1_i32, nmo
      do p = 1_i32, nmo
        tr2 = tr2 + d2(p, p, r, r)
      end do
    end do
    tr_target = n_elec * (n_elec - 1.0_dp)
    tr_err    = abs(tr2 - tr_target)

    c_err = 0.0_dp
    do q = 1_i32, nmo
      do p = 1_i32, nmo
        c_pq = 0.0_dp
        do r = 1_i32, nmo
          c_pq = c_pq + d2(p, q, r, r)
        end do
        c_err = max(c_err, abs(c_pq - (n_elec - 1.0_dp) * dm1_mo(p, q)))
      end do
    end do

    sym_err = 0.0_dp
    do s = 1_i32, nmo
      do r = 1_i32, nmo
        do q = 1_i32, nmo
          do p = 1_i32, nmo
            sym_err = max(sym_err, abs(d2(p, q, r, s) - d2(r, s, p, q)))
          end do
        end do
      end do
    end do

    factors%diag%trace_val       = tr2
    factors%diag%trace_target    = tr_target
    factors%diag%trace_err       = tr_err
    factors%diag%contraction_err = c_err
    factors%diag%symmetry_err    = sym_err

    if (tol_invariant > 0.0_dp) then
      if (tr_err > tol_invariant) then
        deallocate(d2)
        call err%set(LIBRSBINT_ERR_INVARIANT, &
          "2-RDM trace Tr(D2) != N(N-1) beyond tol_invariant; check normalization/ordering")
        return
      end if
      if (c_err > tol_invariant) then
        deallocate(d2)
        call err%set(LIBRSBINT_ERR_INVARIANT, &
          "2-RDM contraction sum_r D2(p,q,r,r) != (N-1)*D1(p,q) beyond tol_invariant")
        return
      end if
    end if

    ! 2. Optional Hartree subtraction (D2_xc = D2 - D1 x D1) and/or 1-RDM exchange subtraction
    if (subtract_hartree) then
      do s = 1_i32, nmo
        do r = 1_i32, nmo
          do q = 1_i32, nmo
            do p = 1_i32, nmo
              d2(p, q, r, s) = d2(p, q, r, s) - dm1_mo(p, q) * dm1_mo(r, s)
            end do
          end do
        end do
      end do
    end if

    if (sub_ex) then
      ! Spin-unpolarized 1-RDM exchange: -0.5 * D1(p, s) * D1(r, q)
      do s = 1_i32, nmo
        do r = 1_i32, nmo
          do q = 1_i32, nmo
            do p = 1_i32, nmo
              d2(p, q, r, s) = d2(p, q, r, s) + 0.5_dp * dm1_mo(p, s) * dm1_mo(r, q)
            end do
          end do
        end do
      end do
    end if

    ! 3. Assemble compact symmetric pair-space matrix M_{IJ} = m_I * m_J * D2^{sym}(p_I,q_I,p_J,q_J)
    npair = nmo * (nmo + 1_i32) / 2_i32
    factors%nmo    = nmo
    factors%n_pair = npair
    factors%diag%n_pairs_full = npair

    allocate(factors%pair_p(npair), factors%pair_q(npair), &
             m_mat(npair, npair), m_orig(npair, npair), eigvals(npair), idx_sort(npair), stat=istat)
    if (istat /= 0) then
      deallocate(d2)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate pair-space matrix for DSYEV")
      return
    end if

    ii = 0_i32
    do p = 1_i32, nmo
      do q = p, nmo
        ii = ii + 1_i32
        factors%pair_p(ii) = p
        factors%pair_q(ii) = q
      end do
    end do

    do jj = 1_i32, npair
      r  = factors%pair_p(jj)
      s  = factors%pair_q(jj)
      mj = merge(1.0_dp, 2.0_dp, r == s)
      do ii = 1_i32, jj
        p  = factors%pair_p(ii)
        q  = factors%pair_q(ii)
        mi = merge(1.0_dp, 2.0_dp, p == q)
        ! Symmetrize over (p,q), (r,s), and particle swap (pq)<->(rs)
        d_sym = 0.125_dp * ( &
          d2(p, q, r, s) + d2(q, p, r, s) + d2(p, q, s, r) + d2(q, p, s, r) + &
          d2(r, s, p, q) + d2(s, r, p, q) + d2(r, s, q, p) + d2(s, r, q, p) )
        m_mat(ii, jj) = mi * mj * d_sym
        m_mat(jj, ii) = m_mat(ii, jj)
      end do
    end do
    m_orig = m_mat
    deallocate(d2)

    ! 4. Symmetric eigendecomposition M = U diag(lambda) U^T via LAPACK DSYEV
    lwork = -1_i32
    info  = 0_i32
    call dsyev('V', 'U', int(npair), m_mat, int(npair), eigvals, work_query, int(lwork), info)
    if (info /= 0) then
      deallocate(m_mat, m_orig, eigvals, idx_sort)
      call err%set(LIBRSBINT_ERR_INTERNAL, "LAPACK DSYEV workspace query failed")
      return
    end if
    lwork = max(1_i32, int(work_query(1), i32))
    allocate(work(lwork), stat=istat)
    if (istat /= 0) then
      deallocate(m_mat, m_orig, eigvals, idx_sort)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate DSYEV work array")
      return
    end if

    call dsyev('V', 'U', int(npair), m_mat, int(npair), eigvals, work, int(lwork), info)
    deallocate(work)
    if (info /= 0) then
      deallocate(m_mat, m_orig, eigvals, idx_sort)
      call err%set(LIBRSBINT_ERR_INTERNAL, "LAPACK DSYEV failed to converge")
      return
    end if

    ! Sort eigenpairs by descending |lambda_k|
    do k = 1_i32, npair
      idx_sort(k) = k
    end do
    do k = 1_i32, npair - 1_i32
      do kk = k + 1_i32, npair
        if (abs(eigvals(idx_sort(kk))) > abs(eigvals(idx_sort(k)))) then
          tmp_i = idx_sort(k); idx_sort(k) = idx_sort(kk); idx_sort(kk) = tmp_i
        end if
      end do
    end do

    factors%rank = 0_i32
    factors%diag%n_pos_factors = 0_i32
    factors%diag%n_neg_factors = 0_i32
    disc_sq = 0.0_dp
    do k = 1_i32, npair
      val = eigvals(idx_sort(k))
      if (abs(val) > max(0.0_dp, eig_tol)) then
        factors%rank = factors%rank + 1_i32
        if (val > 0.0_dp) then
          factors%diag%n_pos_factors = factors%diag%n_pos_factors + 1_i32
        else
          factors%diag%n_neg_factors = factors%diag%n_neg_factors + 1_i32
        end if
      else
        disc_sq = disc_sq + val * val
      end if
    end do

    factors%diag%factor_rank         = factors%rank
    factors%diag%discarded_frob_norm = sqrt(disc_sq)

    allocate(factors%lambda(max(1_i32, factors%rank)), &
             factors%vecs(npair, max(1_i32, factors%rank)))
    factors%lambda = 0.0_dp
    factors%vecs   = 0.0_dp
    do k = 1_i32, factors%rank
      kk = idx_sort(k)
      factors%lambda(k)  = eigvals(kk)
      factors%vecs(:, k) = m_mat(:, kk)
    end do

    ! Verify reconstruction max|M_orig - U_r diag(lambda_r) U_r^T|
    factors%diag%recon_err_max = 0.0_dp
    do jj = 1_i32, npair
      do ii = 1_i32, jj
        val = 0.0_dp
        do k = 1_i32, factors%rank
          val = val + factors%lambda(k) * factors%vecs(ii, k) * factors%vecs(jj, k)
        end do
        factors%diag%recon_err_max = max(factors%diag%recon_err_max, abs(m_orig(ii, jj) - val))
      end do
    end do

    deallocate(m_mat, m_orig, eigvals, idx_sort)
    call err%clear()
  end subroutine rdm2_validate_and_factorize

  ! Stream factorized pair densities f_k(r) through Direct (0) or FMM3D (1) Coulomb solver:
  !   W_AB = sum_{k=1}^{rank} lambda_k * integral_A dr1 integral_B dr2 f_k(r1) f_k(r2) / r12
  subroutine compute_rdm2_basin_matrix(quad, basis, state, factors, basin_ids, nb, w_mat, err, &
                                       backend, eps_fmm, max_batch_factors, perf)
    type(quadrature_t),       intent(in)    :: quad
    type(gaussian_basis_t),   intent(in)    :: basis
    type(electronic_state_t), intent(in)    :: state
    type(rdm2_factors_t),     intent(in)    :: factors
    integer(i64),             intent(in)    :: basin_ids(:)
    integer(i32),             intent(in)    :: nb
    real(dp),                 intent(out)   :: w_mat(nb, nb)
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in),    optional :: backend, max_batch_factors
    real(dp),                 intent(in),    optional :: eps_fmm
    type(perf_counters_t),    intent(inout), optional :: perf

    integer(i32) :: be, bsize, nmo, nao, npair, nchunk, k0, k1, nb_k, k, ii, p, q_idx, istat
    integer(i64) :: q0, q1, iq
    integer(i64), parameter :: CHUNK = 1024_i64
    real(dp) :: eps, u_ik
    type(nearfield_kernel_t) :: kern
    real(dp), allocatable :: ao_val(:,:), mo_chunk(:,:), mo_grid(:,:), f_batch(:,:), j_tmp(:,:)

    w_mat = 0.0_dp
    if (nb <= 0_i32 .or. quad%nq <= 0_i64 .or. factors%rank <= 0_i32) then
      call err%clear(); return
    end if
    if (.not. state%has_mo) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "MO coefficients must be attached to state for 2-RDM integration")
      return
    end if
    if (state%nmo < factors%nmo) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "state%nmo smaller than 2-RDM nmo")
      return
    end if

    be    = 1_i32;    if (present(backend))           be    = backend
    eps   = 1.0e-7_dp; if (present(eps_fmm))          eps   = eps_fmm
    bsize = 8_i32;    if (present(max_batch_factors)) bsize = max(1_i32, max_batch_factors)

    call nearfield_kernel_init(quad%rule_order, kern, err)
    if (.not. err%is_ok()) return

    nmo   = factors%nmo
    nao   = basis%nao
    npair = factors%n_pair

    ! 1. Evaluate all nmo spatial MOs on quadrature grid once
    allocate(mo_grid(quad%nq, nmo), ao_val(nao, min(CHUNK, quad%nq)), &
             mo_chunk(state%nmo, min(CHUNK, quad%nq)), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MO grid for 2-RDM integration")
      return
    end if

    q0 = 1_i64
    do while (q0 <= quad%nq)
      q1 = min(quad%nq, q0 + CHUNK - 1_i64)
      nchunk = int(q1 - q0 + 1_i64, i32)
      call eval_ao_batch(basis, quad%x(:, q0:q1), ao_val(:, 1:nchunk))
      call eval_mo_batch(state, ao_val(:, 1:nchunk), 1_i32, mo_chunk(:, 1:nchunk))
      do p = 1_i32, nmo
        do iq = 1_i64, int(nchunk, i64)
          mo_grid(q0 + iq - 1_i64, p) = mo_chunk(p, int(iq, i32))
        end do
      end do
      q0 = q1 + 1_i64
    end do
    deallocate(ao_val, mo_chunk)

    ! 2. Stream factor batches through Direct or FMM3D Coulomb solver
    allocate(f_batch(quad%nq, min(bsize, factors%rank)), j_tmp(nb, nb), stat=istat)
    if (istat /= 0) then
      deallocate(mo_grid)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate factor stream batch")
      return
    end if

    k0 = 1_i32
    do while (k0 <= factors%rank)
      k1   = min(factors%rank, k0 + bsize - 1_i32)
      nb_k = k1 - k0 + 1_i32

      f_batch(:, 1:nb_k) = 0.0_dp
      do k = 1_i32, nb_k
        do ii = 1_i32, npair
          u_ik = factors%vecs(ii, k0 + k - 1_i32)
          if (abs(u_ik) <= 1.0e-15_dp) cycle
          p     = factors%pair_p(ii)
          q_idx = factors%pair_q(ii)
          !$omp parallel do default(none) shared(quad, f_batch, mo_grid, u_ik, k, p, q_idx) private(iq)
          do iq = 1_i64, quad%nq
            f_batch(iq, k) = f_batch(iq, k) + u_ik * mo_grid(iq, p) * mo_grid(iq, q_idx)
          end do
          !$omp end parallel do
        end do
      end do

      if (be == 0_i32) then
        do k = 1_i32, nb_k
          call compute_direct_coulomb_matrix(quad, f_batch(:, k), f_batch(:, k), basin_ids, nb, &
                                             j_tmp, err, kern_in=kern)
          if (.not. err%is_ok()) then
            deallocate(mo_grid, f_batch, j_tmp); return
          end if
          w_mat = w_mat + factors%lambda(k0 + k - 1_i32) * j_tmp
        end do
      else if (be == 1_i32) then
        if (present(perf)) then
          call compute_fmm_pair_batch_coulomb(quad, nb_k, f_batch(:, 1:nb_k), &
                                              factors%lambda(k0:k1), basin_ids, nb, w_mat, err, &
                                              eps_fmm=eps, kern_in=kern, perf=perf)
        else
          call compute_fmm_pair_batch_coulomb(quad, nb_k, f_batch(:, 1:nb_k), &
                                              factors%lambda(k0:k1), basin_ids, nb, w_mat, err, &
                                              eps_fmm=eps, kern_in=kern)
        end if
        if (.not. err%is_ok()) then
          deallocate(mo_grid, f_batch, j_tmp); return
        end if
      else
        deallocate(mo_grid, f_batch, j_tmp)
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unknown 2-RDM Coulomb backend (expected 0=direct or 1=fmm)")
        return
      end if

      k0 = k1 + 1_i32
    end do

    w_mat = 0.5_dp * (w_mat + transpose(w_mat))
    deallocate(mo_grid, f_batch, j_tmp)
    call err%clear()
  end subroutine compute_rdm2_basin_matrix

end module librsbint_rdm
