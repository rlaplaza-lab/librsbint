module librsbint_rdm
  use librsbint_kinds,            only: dp, i32, i64
  use librsbint_errors,           only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC, &
                                        LIBRSBINT_ERR_INVARIANT, LIBRSBINT_ERR_INTERNAL
  use librsbint_labels,           only: CLASS_OK
  use librsbint_basis,            only: gaussian_basis_t
  use librsbint_orbitals,         only: electronic_state_t
  use librsbint_adaptive,         only: quadrature_t
  use librsbint_nearfield,        only: nearfield_kernel_t, nearfield_kernel_init, &
                                        nearfield_graph_t, nearfield_graph_build
  use librsbint_coulomb_direct,   only: compute_direct_coulomb_matrix
  use librsbint_fmm_adapter,      only: compute_fmm_pair_batch_coulomb, compute_fmm_pair_sparse_coulomb
  use librsbint_orbital_products, only: eval_mo_matrix_on_quad
  use librsbint_localization,     only: localize_occupied_mos_pm
  use librsbint_exchange_hf,      only: compute_hf_exchange_from_orbitals, &
                                        COULOMB_BACKEND_DIRECT, COULOMB_BACKEND_FMM
  use librsbint_mpi_context,      only: mpi_context_t, mpi_allreduce_sum_2d_dp
  use librsbint_timers,           only: perf_counters_t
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

    subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
      import :: dp
      character(len=1), intent(in) :: transa, transb
      integer, intent(in) :: m, n, k, lda, ldb, ldc
      real(dp), intent(in) :: alpha, beta
      real(dp), intent(in) :: a(lda, *), b(ldb, *)
      real(dp), intent(inout) :: c(ldc, *)
    end subroutine dgemm
  end interface

  public :: rdm2_validate_and_factorize
  public :: compute_rdm2_basin_matrix
  public :: compute_cas_rdm2_xc_matrix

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

  ! Validate 2-RDM trace N(N-1) and contraction (N-1)*D1, optionally subtract Hartree D1 x D1
  ! or extract pure cumulant, and construct exact indefinite symmetric factorization via DSYEV.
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
        d_sym = 0.125_dp * ( &
          d2(p, q, r, s) + d2(q, p, r, s) + d2(p, q, s, r) + d2(q, p, s, r) + &
          d2(r, s, p, q) + d2(s, r, p, q) + d2(r, s, q, p) + d2(s, r, q, p) )
        m_mat(ii, jj) = mi * mj * d_sym
        m_mat(jj, ii) = m_mat(ii, jj)
      end do
    end do
    m_orig = m_mat
    deallocate(d2)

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

  ! Stream factorized pair densities f_k(r) through Direct (0) or FMM3D (1) Coulomb solver
  ! using pre-evaluated MO grid mo_grid(nq, nmo), CSR near-field graph, and optional MPI distribution.
  subroutine stream_factors_on_mo_grid(quad, mo_grid, factors, basin_ids, nb, w_mat, err, &
                                       backend, eps_fmm, kern_in, graph_in, &
                                       max_batch_factors, max_mem_mb, slot_of_pt_in, mpi_ctx, perf)
    type(quadrature_t),       intent(in)    :: quad
    real(dp),                 intent(in)    :: mo_grid(:,:)
    type(rdm2_factors_t),     intent(in)    :: factors
    integer(i64),             intent(in)    :: basin_ids(:)
    integer(i32),             intent(in)    :: nb
    real(dp),                 intent(inout) :: w_mat(nb, nb)
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in),    optional :: backend, max_batch_factors
    real(dp),                 intent(in),    optional :: eps_fmm
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(nearfield_graph_t),  target, intent(in), optional :: graph_in
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    type(perf_counters_t),    intent(inout), optional :: perf

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(nearfield_graph_t),  target  :: local_graph
    type(nearfield_graph_t),  pointer :: graph_ptr
    integer(i32) :: be, bsize, npair, n_my, k0, k1, nb_k, k, kk, ii, p, q_idx, rank, nprocs, istat
    integer(i64) :: iq, mem_mb
    integer(i32), allocatable :: my_k(:), nz_idx(:)
    real(dp),     allocatable :: f_batch(:,:), lam_batch(:), j_tmp(:,:), w_loc(:,:), nz_val(:)
    real(dp) :: eps, acc
    integer(i32) :: n_nz, iz

    if (nb <= 0_i32 .or. quad%nq <= 0_i64 .or. factors%rank <= 0_i32) then
      call err%clear(); return
    end if

    be     = 1_i32;    if (present(backend))           be     = backend
    eps    = 1.0e-7_dp; if (present(eps_fmm))          eps    = eps_fmm
    bsize  = 16_i32;   if (present(max_batch_factors)) bsize  = max(1_i32, max_batch_factors)
    mem_mb = 4096_i64; if (present(max_mem_mb))        mem_mb = max(64_i64, max_mem_mb)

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

    npair = factors%n_pair
    allocate(my_k(factors%rank), w_loc(nb, nb), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MPI factor index buffer")
      return
    end if
    w_loc = 0.0_dp

    n_my = 0_i32
    do k = rank + 1_i32, factors%rank, nprocs
      n_my = n_my + 1_i32
      my_k(n_my) = k
    end do

    if (n_my > 0_i32) then
      allocate(f_batch(quad%nq, min(bsize, n_my)), lam_batch(min(bsize, n_my)), &
               j_tmp(nb, nb), nz_idx(npair), nz_val(npair), stat=istat)
      if (istat /= 0) then
        deallocate(my_k, w_loc)
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate factor stream batch")
        return
      end if

      k0 = 1_i32
      do while (k0 <= n_my)
        k1   = min(n_my, k0 + bsize - 1_i32)
        nb_k = k1 - k0 + 1_i32

        do k = 1_i32, nb_k
          kk = my_k(k0 + k - 1_i32)
          lam_batch(k) = factors%lambda(kk)
          n_nz = 0_i32
          do ii = 1_i32, npair
            if (abs(factors%vecs(ii, kk)) > 1.0e-15_dp) then
              n_nz = n_nz + 1_i32
              nz_idx(n_nz) = ii
              nz_val(n_nz) = factors%vecs(ii, kk)
            end if
          end do

          !$omp parallel do default(none) &
          !$omp shared(quad, f_batch, mo_grid, factors, nz_idx, nz_val, n_nz, k) &
          !$omp private(iq, iz, ii, p, q_idx, acc) schedule(static)
          do iq = 1_i64, quad%nq
            acc = 0.0_dp
            do iz = 1_i32, n_nz
              ii    = nz_idx(iz)
              p     = factors%pair_p(ii)
              q_idx = factors%pair_q(ii)
              acc   = acc + nz_val(iz) * mo_grid(iq, p) * mo_grid(iq, q_idx)
            end do
            f_batch(iq, k) = acc
          end do
          !$omp end parallel do
        end do

        if (be == 0_i32) then
          do k = 1_i32, nb_k
            call compute_direct_coulomb_matrix(quad, f_batch(:, k), f_batch(:, k), basin_ids, nb, &
                                               j_tmp, err, kern_in=kern_ptr, &
                                               slot_of_pt_in=slot_of_pt_in)
            if (.not. err%is_ok()) then
              deallocate(f_batch, lam_batch, j_tmp, nz_idx, nz_val, my_k, w_loc); return
            end if
            w_loc = w_loc + lam_batch(k) * j_tmp
          end do
        else if (be == 1_i32) then
          call compute_fmm_pair_batch_coulomb(quad, nb_k, f_batch(:, 1:nb_k), &
                                              lam_batch(1:nb_k), basin_ids, nb, w_loc, err, &
                                              eps_fmm=eps, kern_in=kern_ptr, graph_in=graph_ptr, &
                                              max_mem_mb=mem_mb, perf=perf, &
                                              slot_of_pt_in=slot_of_pt_in)
          if (.not. err%is_ok()) then
            deallocate(f_batch, lam_batch, j_tmp, nz_idx, nz_val, my_k, w_loc); return
          end if
        else
          deallocate(f_batch, lam_batch, j_tmp, nz_idx, nz_val, my_k, w_loc)
          call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unknown 2-RDM Coulomb backend (expected 0=direct or 1=fmm)")
          return
        end if

        k0 = k1 + 1_i32
      end do
      deallocate(f_batch, lam_batch, j_tmp, nz_idx, nz_val)
    end if

    if (present(mpi_ctx)) then
      call mpi_allreduce_sum_2d_dp(mpi_ctx, w_loc, err)
      if (.not. err%is_ok()) then
        deallocate(my_k, w_loc); return
      end if
    end if

    w_mat = w_mat + 0.5_dp * (w_loc + transpose(w_loc))
    deallocate(my_k, w_loc)
    call err%clear()
  end subroutine stream_factors_on_mo_grid

  ! Stream factorized pair densities f_k(r) through Direct (0) or FMM3D (1) Coulomb solver:
  !   W_AB = sum_{k=1}^{rank} lambda_k * integral_A dr1 integral_B dr2 f_k(r1) f_k(r2) / r12
  subroutine compute_rdm2_basin_matrix(quad, basis, state, factors, basin_ids, nb, w_mat, err, &
                                       backend, eps_fmm, max_batch_factors, max_mem_mb, &
                                       slot_of_pt_in, mpi_ctx, perf)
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
    integer(i64),             intent(in),    optional :: max_mem_mb
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    type(perf_counters_t),    intent(inout), optional :: perf

    real(dp), allocatable :: mo_grid(:,:)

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

    call eval_mo_matrix_on_quad(quad, basis, factors%nmo, state%mo_coeff_alpha(:, 1:factors%nmo), &
                                mo_grid, err)
    if (.not. err%is_ok()) return

    call stream_factors_on_mo_grid(quad, mo_grid, factors, basin_ids, nb, w_mat, err, &
                                   backend=backend, eps_fmm=eps_fmm, &
                                   max_batch_factors=max_batch_factors, max_mem_mb=max_mem_mb, &
                                   slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, perf=perf)
    deallocate(mo_grid)
  end subroutine compute_rdm2_basin_matrix

  ! Exact active-space-separated CAS/CASSCF correlated XC pair matrix W_xc(A, B):
  !   Splits MOs into n_core doubly-occupied inactive orbitals (1..n_core) and
  !   n_act active orbitals (n_core+1 .. n_core+n_act), avoiding O(nmo^6) full-space DSYEV:
  !     W_xc = W_xc(core-core, localized sparse HF exchange)
  !          + W_xc(core-active, natural-active-orbital localized cross-exchange)
  !          + W_xc(active-active, compact DSYEV factorization on n_act^4 tensor)
  subroutine compute_cas_rdm2_xc_matrix(quad, basis, state, n_core, n_act, dm1_act, dm2_act, &
                                        ordering, eig_tol, tol_invariant, basin_ids, nb, &
                                        w_xc, out_rank, diag_out, err, &
                                        backend, eps_fmm, eps_screen, localize_core, &
                                        max_mem_mb, fmm_batch_cap, slot_of_pt_in, mpi_ctx, perf)
    type(quadrature_t),       intent(in)    :: quad
    type(gaussian_basis_t),   intent(in)    :: basis
    type(electronic_state_t), intent(in)    :: state
    integer(i32),             intent(in)    :: n_core, n_act, ordering, nb
    real(dp),                 intent(in)    :: dm1_act(n_act, n_act)
    real(dp),                 intent(in)    :: dm2_act(n_act, n_act, n_act, n_act)
    real(dp),                 intent(in)    :: eig_tol, tol_invariant
    integer(i64),             intent(in)    :: basin_ids(:)
    real(dp),                 intent(out)   :: w_xc(nb, nb)
    integer(i32),             intent(out)   :: out_rank
    type(rdm2_diagnostics_t), intent(out)   :: diag_out
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in),    optional :: backend, fmm_batch_cap
    real(dp),                 intent(in),    optional :: eps_fmm, eps_screen
    logical,                  intent(in),    optional :: localize_core
    integer(i64),             intent(in),    optional :: max_mem_mb
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    type(perf_counters_t),    intent(inout), optional :: perf

    type(nearfield_kernel_t), target :: kern
    type(nearfield_graph_t),  target :: graph
    type(rdm2_factors_t) :: act_fac
    real(dp), allocatable :: c_core(:,:), c_act_nat(:,:), mo_core(:,:), mo_act(:,:), mo_nat(:,:)
    real(dp), allocatable :: occ_core(:), d1_sym(:,:), d1_eigs(:), work(:), p_buf(:), j_pair(:,:)
    real(dp), allocatable :: w_ca(:,:)
    integer(i32), allocatable :: slot_of_pt(:)
    logical,  allocatable :: cell_act(:)
    real(dp) :: n_elec_act, eps, escreen, work_query(1), c_tol, b_rel_tol, pmax_c, w_ca_fac
    integer(i32) :: bk, b_cap, i, a, ic, lwork, info, rank, nprocs, pair_idx, istat
    integer(i64) :: q, p0, p1, mem_mb
    logical :: do_loc

    w_xc     = 0.0_dp
    out_rank = 0_i32
    if (nb <= 0_i32 .or. quad%nq <= 0_i64) then
      call err%clear(); return
    end if
    if (n_core < 0_i32 .or. n_act <= 0_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid n_core or n_act in compute_cas_rdm2_xc_matrix")
      return
    end if
    if (.not. state%has_mo .or. state%nmo < n_core + n_act) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "state%nmo smaller than n_core + n_act")
      return
    end if

    bk      = COULOMB_BACKEND_FMM; if (present(backend))       bk      = backend
    eps     = 1.0e-7_dp;           if (present(eps_fmm))       eps     = eps_fmm
    escreen = 0.0_dp;              if (present(eps_screen))    escreen = max(0.0_dp, eps_screen)
    do_loc  = .true.;              if (present(localize_core)) do_loc  = localize_core
    b_cap   = 32_i32;              if (present(fmm_batch_cap)) b_cap   = max(1_i32, fmm_batch_cap)
    mem_mb  = 4096_i64;            if (present(max_mem_mb))    mem_mb  = max(64_i64, max_mem_mb)

    rank   = 0_i32
    nprocs = 1_i32
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank   = mpi_ctx%rank
        nprocs = mpi_ctx%nprocs
      end if
    end if

    call nearfield_kernel_init(quad%rule_order, kern, err)
    if (.not. err%is_ok()) return
    call nearfield_graph_build(quad, graph, err)
    if (.not. err%is_ok()) return

    ! 1. Active-Active block: validate & factorize ONLY the compact (n_act, n_act, n_act, n_act) tensor
    n_elec_act = 0.0_dp
    do a = 1_i32, n_act
      n_elec_act = n_elec_act + dm1_act(a, a)
    end do

    call rdm2_validate_and_factorize(n_act, n_elec_act, dm1_act, dm2_act, ordering, &
                                     .true., eig_tol, tol_invariant, act_fac, err)
    if (.not. err%is_ok()) return
    out_rank = act_fac%rank
    diag_out = act_fac%diag

    call eval_mo_matrix_on_quad(quad, basis, n_act, &
                                state%mo_coeff_alpha(:, n_core + 1_i32 : n_core + n_act), &
                                mo_act, err)
    if (.not. err%is_ok()) return

    call stream_factors_on_mo_grid(quad, mo_act, act_fac, basin_ids, nb, w_xc, err, &
                                   backend=bk, eps_fmm=eps, kern_in=kern, graph_in=graph, &
                                   max_batch_factors=b_cap, max_mem_mb=mem_mb, &
                                   slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, perf=perf)
    deallocate(mo_act)
    if (.not. err%is_ok()) return

    if (n_core == 0_i32) then
      call err%clear(); return
    end if

    ! 2. Core-Core block: exact closed-shell HF exchange on n_core (optionally localized!)
    allocate(c_core(basis%nao, n_core), occ_core(n_core))
    occ_core = 1.0_dp
    if (do_loc .and. n_core >= 2_i32 .and. basis%natom >= 2_i32) then
      call localize_occupied_mos_pm(basis, state%overlap, n_core, &
                                    state%mo_coeff_alpha(:, 1:n_core), c_core, err)
      if (.not. err%is_ok()) then
        deallocate(c_core, occ_core); return
      end if
    else
      c_core = state%mo_coeff_alpha(:, 1:n_core)
    end if

    call eval_mo_matrix_on_quad(quad, basis, n_core, c_core, mo_core, err)
    deallocate(c_core)
    if (.not. err%is_ok()) then
      deallocate(occ_core); return
    end if

    call compute_hf_exchange_from_orbitals(quad, n_core, mo_core, occ_core, 2.0_dp, &
                                           basin_ids, nb, w_xc, err, &
                                           backend=bk, eps_fmm=eps, kern_in=kern, graph_in=graph, &
                                           eps_screen=escreen, max_batch_nd=b_cap, max_mem_mb=mem_mb, &
                                           slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, perf=perf)
    deallocate(occ_core)
    if (.not. err%is_ok()) then
      deallocate(mo_core); return
    end if

    ! 3. Core-Active block: diagonalize tiny D1_act(n_act, n_act) = V diag(d) V^T -> n_core * n_act pairs
    allocate(d1_sym(n_act, n_act), d1_eigs(n_act), c_act_nat(basis%nao, n_act), stat=istat)
    if (istat /= 0) then
      deallocate(mo_core)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate core-active natural orbital workspace")
      return
    end if
    d1_sym = 0.5_dp * (dm1_act + transpose(dm1_act))

    lwork = -1_i32; info = 0_i32
    call dsyev('V', 'U', int(n_act), d1_sym, int(n_act), d1_eigs, work_query, int(lwork), info)
    lwork = max(1_i32, int(work_query(1), i32))
    allocate(work(lwork))
    call dsyev('V', 'U', int(n_act), d1_sym, int(n_act), d1_eigs, work, int(lwork), info)
    deallocate(work)
    if (info /= 0) then
      deallocate(mo_core, d1_sym, d1_eigs, c_act_nat)
      call err%set(LIBRSBINT_ERR_INTERNAL, "DSYEV failed on active 1-RDM in compute_cas_rdm2_xc_matrix")
      return
    end if

    call dgemm('N', 'N', int(basis%nao), int(n_act), int(n_act), 1.0_dp, &
               state%mo_coeff_alpha(:, n_core + 1_i32 : n_core + n_act), int(basis%nao), &
               d1_sym, int(n_act), 0.0_dp, c_act_nat, int(basis%nao))
    deallocate(d1_sym)

    call eval_mo_matrix_on_quad(quad, basis, n_act, c_act_nat, mo_nat, err)
    deallocate(c_act_nat)
    if (.not. err%is_ok()) then
      deallocate(mo_core, d1_eigs); return
    end if

    allocate(slot_of_pt(quad%nq), p_buf(quad%nq), cell_act(quad%ncells), j_pair(nb, nb), w_ca(nb, nb))
    if (present(slot_of_pt_in)) then
      slot_of_pt = slot_of_pt_in(1:quad%nq)
    else
      do q = 1_i64, quad%nq
        if (quad%status(q) == CLASS_OK .and. quad%basin_id(q) > 0_i64) then
          slot_of_pt(q) = find_slot(basin_ids, nb, quad%basin_id(q))
        else
          slot_of_pt(q) = 0_i32
        end if
      end do
    end if

    if (escreen > 0.0_dp) then
      c_tol     = min(1.0e-10_dp, 1.0e-4_dp * escreen / real(max(1_i32, quad%ncells), dp))
      b_rel_tol = min(1.0e-7_dp,  1.0e-2_dp * escreen)
    else
      c_tol     = 1.0e-16_dp
      b_rel_tol = 0.0_dp
    end if

    w_ca     = 0.0_dp
    pair_idx = 0_i32
    do i = 1_i32, n_core
      do a = 1_i32, n_act
        if (abs(d1_eigs(a)) <= 1.0e-14_dp) cycle
        pair_idx = pair_idx + 1_i32
        if (mod(pair_idx - 1_i32, nprocs) /= rank) cycle

        w_ca_fac = -2.0_dp * d1_eigs(a)
        !$omp parallel do default(none) &
        !$omp shared(quad, mo_core, mo_nat, p_buf, cell_act, i, a, c_tol) &
        !$omp private(ic, p0, p1, q, pmax_c) schedule(static)
        do ic = 1_i32, quad%ncells
          p0 = quad%cell_offsets(ic)
          p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
          pmax_c = 0.0_dp
          do q = p0, p1
            p_buf(q) = mo_core(q, i) * mo_nat(q, a)
            pmax_c   = max(pmax_c, abs(quad%w(q) * p_buf(q)))
          end do
          cell_act(ic) = (pmax_c > c_tol)
        end do
        !$omp end parallel do

        if (.not. any(cell_act)) cycle

        if (bk == COULOMB_BACKEND_DIRECT) then
          call compute_direct_coulomb_matrix(quad, p_buf, p_buf, basin_ids, nb, j_pair, err, &
                                             kern_in=kern, charge_screen_tol=c_tol, &
                                             slot_of_pt_in=slot_of_pt)
          if (.not. err%is_ok()) exit
          w_ca = w_ca + w_ca_fac * j_pair
        else
          call compute_fmm_pair_sparse_coulomb(quad, p_buf, w_ca_fac, cell_act, &
                                               slot_of_pt, nb, w_ca, err, &
                                               eps_fmm=eps, basin_rel_tol=b_rel_tol, &
                                               kern_in=kern, graph_in=graph, &
                                               do_nearfield=.true., max_batch_nd=b_cap, &
                                               max_mem_mb=mem_mb, perf=perf)
          if (.not. err%is_ok()) exit
        end if
      end do
      if (.not. err%is_ok()) exit
    end do

    if (err%is_ok() .and. present(mpi_ctx)) then
      call mpi_allreduce_sum_2d_dp(mpi_ctx, w_ca, err)
    end if
    if (err%is_ok()) then
      w_xc = w_xc + 0.5_dp * (w_ca + transpose(w_ca))
      w_xc = 0.5_dp * (w_xc + transpose(w_xc))
    end if

    deallocate(mo_core, mo_nat, d1_eigs, slot_of_pt, p_buf, cell_act, j_pair, w_ca)
  end subroutine compute_cas_rdm2_xc_matrix

end module librsbint_rdm
