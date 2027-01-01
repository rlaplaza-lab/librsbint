module librsbint_rdm
  use librsbint_kinds,            only: dp, i32, i64
  use librsbint_config,           only: ISDF_MODE_OFF, ISDF_MODE_AUTO, ISDF_MODE_ON
  use librsbint_errors,           only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC, &
                                        LIBRSBINT_ERR_INVARIANT, LIBRSBINT_ERR_INTERNAL
  use librsbint_utils,            only: dgemm, dsyev, build_point_slot_map, sort_indices_by_dp
  use librsbint_basis,            only: gaussian_basis_t
  use librsbint_orbitals,         only: electronic_state_t
  use librsbint_adaptive,         only: quadrature_t
  use librsbint_symmetry,         only: basin_symmetry_t, symmetry_matches_basins, &
                                        symmetry_expand_basin_matrix
  use librsbint_nearfield,        only: nearfield_kernel_t, nearfield_kernel_init, &
                                        nearfield_graph_t, nearfield_graph_build
  use librsbint_coulomb_direct,   only: compute_direct_coulomb_matrix
  use librsbint_cell_fmm,         only: cell_fmm_tree_t, cell_fmm_tree_build, cell_fmm_tree_destroy, &
                                        compute_cell_fmm_pair_batch_coulomb
  use librsbint_fmm_adapter,      only: compute_fmm_pair_batch_coulomb, compute_fmm_pair_sparse_coulomb
  use librsbint_orbital_products, only: eval_mo_matrix_on_quad
  use librsbint_localization,     only: localize_occupied_mos_pm
  use librsbint_exchange_hf,      only: compute_hf_exchange_from_orbitals, &
                                        COULOMB_BACKEND_DIRECT, COULOMB_BACKEND_FMM, &
                                        COULOMB_BACKEND_OCTREE_FMM
  use librsbint_isdf,             only: compute_rdm2_isdf
  use librsbint_mpi_context,      only: mpi_context_t, mpi_allreduce_sum_2d_dp, &
                                        mpi_allreduce_max_i32, mpi_bcast_1d_dp, mpi_bcast_2d_dp
  use librsbint_timers,           only: perf_counters_t
  implicit none
  private

  integer(i32), parameter, public :: RDM_ORDER_CHEMIST   = 1_i32
  integer(i32), parameter, public :: RDM_ORDER_PHYSICIST = 2_i32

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

  public :: rdm2_validate_and_factorize
  public :: compute_rdm2_basin_matrix
  public :: compute_cas_rdm2_xc_matrix

contains

  ! Validate 2-RDM trace N(N-1), contraction (N-1)*D1, and particle-exchange symmetry,
  ! optionally subtract Hartree D1 x D1, and construct indefinite symmetric factorization via DSYEV.
  subroutine rdm2_validate_and_factorize(nmo, n_elec, dm1_mo, dm2_in, ordering, &
                                         subtract_hartree, eig_tol, tol_invariant, factors, err)
    integer(i32), intent(in)  :: nmo, ordering
    real(dp),     intent(in)  :: n_elec
    real(dp),     intent(in)  :: dm1_mo(nmo, nmo)
    real(dp),     intent(in)  :: dm2_in(nmo, nmo, nmo, nmo)
    logical,      intent(in)  :: subtract_hartree
    real(dp),     intent(in)  :: eig_tol, tol_invariant
    type(rdm2_factors_t), intent(out) :: factors
    type(error_t), intent(inout) :: err

    real(dp), allocatable :: d2(:,:,:,:), m_mat(:,:), m_orig(:,:), v_scaled(:,:), m_rec(:,:)
    real(dp), allocatable :: eigvals(:), abs_eigs(:), work(:)
    integer(i32), allocatable :: idx_sort(:)
    real(dp) :: tr2, tr_target, tr_err, c_err, sym_err, c_pq, d_sym, mi, mj, disc_sq, val
    real(dp) :: work_query(1)
    integer(i32) :: p, q, r, s, npair, ii, jj, k, kk, info, lwork, istat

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
      if (sym_err > tol_invariant) then
        deallocate(d2)
        call err%set(LIBRSBINT_ERR_INVARIANT, &
          "2-RDM particle-exchange symmetry D2(p,q,r,s) != D2(r,s,p,q) beyond tol_invariant")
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

    npair = nmo * (nmo + 1_i32) / 2_i32
    factors%nmo    = nmo
    factors%n_pair = npair
    factors%diag%n_pairs_full = npair

    allocate(factors%pair_p(npair), factors%pair_q(npair), &
             m_mat(npair, npair), m_orig(npair, npair), eigvals(npair), &
             abs_eigs(npair), idx_sort(npair), stat=istat)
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
      r  = factors%pair_p(jj); s = factors%pair_q(jj)
      mj = merge(1.0_dp, 2.0_dp, r == s)
      do ii = 1_i32, jj
        p  = factors%pair_p(ii); q = factors%pair_q(ii)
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

    lwork = -1_i32; info = 0_i32
    call dsyev('V', 'U', int(npair), m_mat, int(npair), eigvals, work_query, int(lwork), info)
    if (info /= 0) then
      deallocate(m_mat, m_orig, eigvals, abs_eigs, idx_sort)
      call err%set(LIBRSBINT_ERR_INTERNAL, "LAPACK DSYEV workspace query failed")
      return
    end if
    lwork = max(1_i32, int(work_query(1), i32))
    allocate(work(lwork), stat=istat)
    if (istat /= 0) then
      deallocate(m_mat, m_orig, eigvals, abs_eigs, idx_sort)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate DSYEV work array")
      return
    end if

    call dsyev('V', 'U', int(npair), m_mat, int(npair), eigvals, work, int(lwork), info)
    deallocate(work)
    if (info /= 0) then
      deallocate(m_mat, m_orig, eigvals, abs_eigs, idx_sort)
      call err%set(LIBRSBINT_ERR_INTERNAL, "LAPACK DSYEV failed to converge")
      return
    end if

    do k = 1_i32, npair
      idx_sort(k) = k
      abs_eigs(k) = abs(eigvals(k))
    end do
    call sort_indices_by_dp(idx_sort, abs_eigs, descending=.true.)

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
    factors%lambda = 0.0_dp; factors%vecs = 0.0_dp
    do k = 1_i32, factors%rank
      kk = idx_sort(k)
      factors%lambda(k)  = eigvals(kk)
      factors%vecs(:, k) = m_mat(:, kk)
    end do

    ! Fast BLAS reconstruction residual: M_rec = (V * diag(lambda)) * V^T
    if (factors%rank > 0_i32) then
      allocate(v_scaled(npair, factors%rank), m_rec(npair, npair))
      do k = 1_i32, factors%rank
        v_scaled(:, k) = factors%lambda(k) * factors%vecs(:, k)
      end do
      call dgemm('N', 'T', int(npair), int(npair), int(factors%rank), 1.0_dp, &
                 v_scaled, int(npair), factors%vecs, int(npair), 0.0_dp, m_rec, int(npair))
      factors%diag%recon_err_max = maxval(abs(m_orig - m_rec))
      deallocate(v_scaled, m_rec)
    else
      factors%diag%recon_err_max = maxval(abs(m_orig))
    end if

    deallocate(m_mat, m_orig, eigvals, abs_eigs, idx_sort)
    call err%clear()
  end subroutine rdm2_validate_and_factorize

  subroutine stream_factors_on_mo_grid(quad, mo_grid, factors, basin_ids, nb, w_mat, err, &
                                       backend, eps_fmm, kern_in, graph_in, tree_in, &
                                       max_batch_factors, max_mem_mb, slot_of_pt_in, mpi_ctx, perf, &
                                       src_basin_mask)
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
    type(cell_fmm_tree_t),    target, intent(in), optional :: tree_in
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    type(perf_counters_t),    intent(inout), optional :: perf
    logical,                  intent(in),    optional :: src_basin_mask(:)

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(nearfield_graph_t),  target  :: local_graph
    type(nearfield_graph_t),  pointer :: graph_ptr
    type(cell_fmm_tree_t),    target  :: local_tree
    type(cell_fmm_tree_t),    pointer :: tree_ptr
    integer(i32) :: be, bsize, npair, n_my, k0, k1, nb_k, k, kk, ii, p, q_idx
    integer(i32) :: rank, nprocs, istat, n_nz, iz, err_loc, err_glob
    integer(i64) :: iq, mem_mb
    integer(i32), allocatable :: my_k(:), nz_idx(:)
    real(dp),     allocatable :: f_batch(:,:), lam_batch(:), j_tmp(:,:), w_loc(:,:), nz_val(:)
    real(dp),     allocatable :: vecs_sync(:,:), lam_sync(:)
    real(dp) :: eps, acc
    type(error_t) :: sync_err

    if (nb <= 0_i32 .or. quad%nq <= 0_i64 .or. factors%rank <= 0_i32) then
      call err%clear(); return
    end if

    be     = COULOMB_BACKEND_FMM; if (present(backend))           be     = backend
    eps    = 1.0e-7_dp;           if (present(eps_fmm))           eps    = eps_fmm
    bsize  = 16_i32;              if (present(max_batch_factors)) bsize  = max(1_i32, max_batch_factors)
    mem_mb = 4096_i64;            if (present(max_mem_mb))        mem_mb = max(64_i64, max_mem_mb)

    if (be /= COULOMB_BACKEND_DIRECT .and. be /= COULOMB_BACKEND_FMM .and. &
        be /= COULOMB_BACKEND_OCTREE_FMM) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unknown 2-RDM Coulomb backend (expected 0=direct, 1=fmm, or 2=octree_fmm)")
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
    if (be == COULOMB_BACKEND_OCTREE_FMM) then
      if (present(tree_in)) then
        tree_ptr => tree_in
      else
        call cell_fmm_tree_build(quad, eps, local_tree, err)
        if (.not. err%is_ok()) return
        tree_ptr => local_tree
      end if
      graph_ptr => local_graph
    else if (be == COULOMB_BACKEND_FMM) then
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

    npair = factors%n_pair
    allocate(my_k(factors%rank), w_loc(nb, nb), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MPI factor index buffer")
      return
    end if
    w_loc = 0.0_dp
    call err%clear()

    if (nprocs > 1_i32 .and. present(mpi_ctx)) then
      allocate(vecs_sync(npair, factors%rank), lam_sync(factors%rank), stat=istat)
      if (istat /= 0) then
        deallocate(my_k, w_loc)
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MPI factor sync buffers")
        return
      end if
      vecs_sync = factors%vecs(1:npair, 1:factors%rank)
      lam_sync  = factors%lambda(1:factors%rank)
      call mpi_bcast_2d_dp(mpi_ctx, vecs_sync, err)
      if (err%is_ok()) call mpi_bcast_1d_dp(mpi_ctx, lam_sync, err)
      if (.not. err%is_ok()) then
        deallocate(vecs_sync, lam_sync, my_k, w_loc); return
      end if
    end if

    n_my = 0_i32
    do k = rank + 1_i32, factors%rank, nprocs
      n_my = n_my + 1_i32
      my_k(n_my) = k
    end do

    if (n_my > 0_i32) then
      allocate(f_batch(quad%nq, min(bsize, n_my)), lam_batch(min(bsize, n_my)), &
               j_tmp(nb, nb), nz_idx(npair), nz_val(npair), stat=istat)
      if (istat /= 0) then
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate factor stream batch")
      else
        k0 = 1_i32
        do while (k0 <= n_my)
          k1   = min(n_my, k0 + bsize - 1_i32)
          nb_k = k1 - k0 + 1_i32

          do k = 1_i32, nb_k
            kk = my_k(k0 + k - 1_i32)
            if (allocated(lam_sync)) then
              lam_batch(k) = lam_sync(kk)
            else
              lam_batch(k) = factors%lambda(kk)
            end if
            n_nz = 0_i32
            do ii = 1_i32, npair
              if (allocated(vecs_sync)) then
                if (abs(vecs_sync(ii, kk)) > 1.0e-15_dp) then
                  n_nz = n_nz + 1_i32
                  nz_idx(n_nz) = ii; nz_val(n_nz) = vecs_sync(ii, kk)
                end if
              else if (abs(factors%vecs(ii, kk)) > 1.0e-15_dp) then
                n_nz = n_nz + 1_i32
                nz_idx(n_nz) = ii; nz_val(n_nz) = factors%vecs(ii, kk)
              end if
            end do

            !$omp parallel do default(none) &
            !$omp shared(quad, f_batch, mo_grid, factors, nz_idx, nz_val, n_nz, k) &
            !$omp private(iq, iz, ii, p, q_idx, acc) schedule(static)
            do iq = 1_i64, quad%nq
              acc = 0.0_dp
              do iz = 1_i32, n_nz
                ii = nz_idx(iz); p = factors%pair_p(ii); q_idx = factors%pair_q(ii)
                acc = acc + nz_val(iz) * mo_grid(iq, p) * mo_grid(iq, q_idx)
              end do
              f_batch(iq, k) = acc
            end do
            !$omp end parallel do
          end do

          if (be == COULOMB_BACKEND_DIRECT) then
            do k = 1_i32, nb_k
              call compute_direct_coulomb_matrix(quad, f_batch(:, k), f_batch(:, k), basin_ids, nb, &
                                                 j_tmp, err, kern_in=kern_ptr, &
                                                 slot_of_pt_in=slot_of_pt_in, &
                                                 src_basin_mask=src_basin_mask)
              if (.not. err%is_ok()) exit
              w_loc = w_loc + lam_batch(k) * j_tmp
            end do
          else if (be == COULOMB_BACKEND_OCTREE_FMM) then
            call compute_cell_fmm_pair_batch_coulomb(quad, nb_k, f_batch(:, 1:nb_k), &
                                                     lam_batch(1:nb_k), basin_ids, nb, w_loc, err, &
                                                     eps_fmm=eps, kern_in=kern_ptr, tree_in=tree_ptr, &
                                                     max_batch_nd=bsize, max_mem_mb=mem_mb, perf=perf, &
                                                     slot_of_pt_in=slot_of_pt_in, &
                                                     src_basin_mask=src_basin_mask)
          else
            call compute_fmm_pair_batch_coulomb(quad, nb_k, f_batch(:, 1:nb_k), &
                                                lam_batch(1:nb_k), basin_ids, nb, w_loc, err, &
                                                eps_fmm=eps, kern_in=kern_ptr, graph_in=graph_ptr, &
                                                max_batch_nd=bsize, max_mem_mb=mem_mb, perf=perf, &
                                                slot_of_pt_in=slot_of_pt_in, &
                                                src_basin_mask=src_basin_mask)
          end if
          if (.not. err%is_ok()) exit
          k0 = k1 + 1_i32
        end do
        deallocate(f_batch, lam_batch, j_tmp, nz_idx, nz_val)
      end if
    end if

    if (present(mpi_ctx)) then
      err_loc = merge(0_i32, 1_i32, err%is_ok())
      call mpi_allreduce_max_i32(mpi_ctx, err_loc, err_glob, sync_err)
      if (err_glob /= 0_i32) then
        if (err%is_ok()) call err%set(LIBRSBINT_ERR_INTERNAL, "Remote MPI rank failed in 2-RDM stream")
      else if (sync_err%is_ok()) then
        call mpi_allreduce_sum_2d_dp(mpi_ctx, w_loc, err)
      else
        err = sync_err
      end if
    end if

    if (err%is_ok()) then
      if (present(src_basin_mask)) then
        w_mat = w_mat + w_loc
      else
        w_mat = w_mat + 0.5_dp * (w_loc + transpose(w_loc))
      end if
    end if
    if (be == COULOMB_BACKEND_OCTREE_FMM .and. .not. present(tree_in)) then
      call cell_fmm_tree_destroy(local_tree)
    end if
    deallocate(my_k, w_loc)
  end subroutine stream_factors_on_mo_grid

  subroutine compute_rdm2_basin_matrix(quad, basis, state, factors, basin_ids, nb, w_mat, err, &
                                       backend, eps_fmm, kern_in, graph_in, tree_in, max_batch_factors, &
                                       max_mem_mb, slot_of_pt_in, mpi_ctx, perf, sym_in)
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
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(nearfield_graph_t),  target, intent(in), optional :: graph_in
    type(cell_fmm_tree_t),    target, intent(in), optional :: tree_in
    integer(i64),             intent(in),    optional :: max_mem_mb
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    type(perf_counters_t),    intent(inout), optional :: perf
    type(basin_symmetry_t),   intent(in),    optional :: sym_in

    real(dp), allocatable :: mo_grid(:,:)
    logical :: use_sym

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

    use_sym = .false.
    if (present(sym_in)) use_sym = symmetry_matches_basins(sym_in, nb, basin_ids)

    if (use_sym) then
      call stream_factors_on_mo_grid(quad, mo_grid, factors, basin_ids, nb, w_mat, err, &
                                     backend=backend, eps_fmm=eps_fmm, kern_in=kern_in, &
                                     graph_in=graph_in, tree_in=tree_in, max_batch_factors=max_batch_factors, &
                                     max_mem_mb=max_mem_mb, slot_of_pt_in=slot_of_pt_in, &
                                     mpi_ctx=mpi_ctx, perf=perf, &
                                     src_basin_mask=sym_in%is_rep_basin)
      if (err%is_ok()) call symmetry_expand_basin_matrix(sym_in, w_mat)
    else
      call stream_factors_on_mo_grid(quad, mo_grid, factors, basin_ids, nb, w_mat, err, &
                                     backend=backend, eps_fmm=eps_fmm, kern_in=kern_in, &
                                     graph_in=graph_in, tree_in=tree_in, max_batch_factors=max_batch_factors, &
                                     max_mem_mb=max_mem_mb, slot_of_pt_in=slot_of_pt_in, &
                                     mpi_ctx=mpi_ctx, perf=perf)
    end if
    deallocate(mo_grid)
  end subroutine compute_rdm2_basin_matrix

  ! Exact active-space-separated CAS/CASSCF correlated XC pair matrix W_xc(A, B).
  ! Reuses mo_act via BLAS DGEMM (mo_nat = mo_act * V) and accepts shared nearfield kernel/graph/tree.
  subroutine compute_cas_rdm2_xc_matrix(quad, basis, state, n_core, n_act, dm1_act, dm2_act, &
                                        ordering, eig_tol, tol_invariant, basin_ids, nb, &
                                        w_xc, out_rank, diag_out, err, &
                                        backend, eps_fmm, kern_in, graph_in, tree_in, eps_screen, &
                                        localize_core, max_mem_mb, fmm_batch_cap, slot_of_pt_in, &
                                        mpi_ctx, perf, isdf_mode, isdf_rank_factor, sym_in)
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
    integer(i32),             intent(in),    optional :: backend, fmm_batch_cap, isdf_mode
    real(dp),                 intent(in),    optional :: eps_fmm, eps_screen, isdf_rank_factor
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(nearfield_graph_t),  target, intent(in), optional :: graph_in
    type(cell_fmm_tree_t),    target, intent(in), optional :: tree_in
    logical,                  intent(in),    optional :: localize_core
    integer(i64),             intent(in),    optional :: max_mem_mb
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    type(perf_counters_t),    intent(inout), optional :: perf
    type(basin_symmetry_t),   intent(in),    optional :: sym_in

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(nearfield_graph_t),  target  :: local_graph
    type(nearfield_graph_t),  pointer :: graph_ptr
    type(cell_fmm_tree_t),    target  :: local_tree
    type(cell_fmm_tree_t),    pointer :: tree_ptr
    type(rdm2_factors_t) :: act_fac
    real(dp), allocatable :: c_core(:,:), mo_core(:,:), mo_act(:,:), mo_nat(:,:), d2_xc(:,:,:,:)
    real(dp), allocatable :: occ_core(:), d1_sym(:,:), d1_eigs(:), work(:), p_buf(:), j_pair(:,:), w_ca(:,:)
    integer(i32), allocatable :: slot_of_pt(:)
    logical,  allocatable :: cell_act(:)
    real(dp) :: n_elec_act, eps, escreen, work_query(1), c_tol, b_rel_tol, pmax_c, w_ca_fac, r_fac
    integer(i32) :: bk, b_cap, i, a, p, q_i, r_i, s_i, ic, lwork, info, rank, nprocs, pair_idx, istat, err_loc, err_glob
    integer(i32) :: imode, npair_act
    integer(i64) :: q, p0, p1, mem_mb
    logical :: do_loc, use_isdf, use_sym
    type(error_t) :: sync_err

    w_xc = 0.0_dp; out_rank = 0_i32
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

    bk      = COULOMB_BACKEND_FMM; if (present(backend))          bk      = backend
    eps     = 1.0e-7_dp;           if (present(eps_fmm))          eps     = eps_fmm
    escreen = 0.0_dp;              if (present(eps_screen))       escreen = max(0.0_dp, eps_screen)
    do_loc  = .true.;              if (present(localize_core))    do_loc  = localize_core
    b_cap   = 48_i32;              if (present(fmm_batch_cap))    b_cap   = max(1_i32, fmm_batch_cap)
    mem_mb  = 4096_i64;            if (present(max_mem_mb))       mem_mb  = max(64_i64, max_mem_mb)
    imode   = ISDF_MODE_OFF;       if (present(isdf_mode))        imode   = isdf_mode
    r_fac   = 8.0_dp;              if (present(isdf_rank_factor)) r_fac   = max(1.0_dp, isdf_rank_factor)

    if (bk /= COULOMB_BACKEND_DIRECT .and. bk /= COULOMB_BACKEND_FMM .and. &
        bk /= COULOMB_BACKEND_OCTREE_FMM) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unknown Coulomb backend in compute_cas_rdm2_xc_matrix")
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

    ! 1. Active-Active block
    n_elec_act = 0.0_dp
    do a = 1_i32, n_act
      n_elec_act = n_elec_act + dm1_act(a, a)
    end do

    call eval_mo_matrix_on_quad(quad, basis, n_act, &
                                state%mo_coeff_alpha(:, n_core + 1_i32 : n_core + n_act), &
                                mo_act, err)
    if (.not. err%is_ok()) return

    npair_act = n_act * (n_act + 1_i32) / 2_i32
    use_isdf  = (imode == ISDF_MODE_ON) .or. (imode == ISDF_MODE_AUTO .and. npair_act > 250_i32)
    use_sym   = .false.
    if (present(sym_in)) use_sym = symmetry_matches_basins(sym_in, nb, basin_ids)

    if (use_isdf) then
      allocate(d2_xc(n_act, n_act, n_act, n_act))
      do s_i = 1_i32, n_act
        do r_i = 1_i32, n_act
          do q_i = 1_i32, n_act
            do p = 1_i32, n_act
              if (ordering == RDM_ORDER_CHEMIST) then
                d2_xc(p, q_i, r_i, s_i) = dm2_act(p, q_i, r_i, s_i) - dm1_act(p, q_i) * dm1_act(r_i, s_i)
              else
                d2_xc(p, q_i, r_i, s_i) = dm2_act(p, r_i, q_i, s_i) - dm1_act(p, q_i) * dm1_act(r_i, s_i)
              end if
            end do
          end do
        end do
      end do
      if (use_sym) then
        call compute_rdm2_isdf(quad, n_act, mo_act, d2_xc, r_fac, basin_ids, nb, w_xc, err, &
                               backend=bk, eps_fmm=eps, kern_in=kern_ptr, graph_in=graph_ptr, &
                               tree_in=tree_ptr, slot_of_pt_in=slot_of_pt_in, rank_used_out=out_rank, &
                               src_basin_mask=sym_in%is_rep_basin, max_batch_nd=b_cap, &
                               max_mem_mb=mem_mb, mpi_ctx=mpi_ctx, perf=perf)
      else
        call compute_rdm2_isdf(quad, n_act, mo_act, d2_xc, r_fac, basin_ids, nb, w_xc, err, &
                               backend=bk, eps_fmm=eps, kern_in=kern_ptr, graph_in=graph_ptr, &
                               tree_in=tree_ptr, slot_of_pt_in=slot_of_pt_in, rank_used_out=out_rank, &
                               max_batch_nd=b_cap, max_mem_mb=mem_mb, mpi_ctx=mpi_ctx, perf=perf)
      end if
      deallocate(d2_xc)
      diag_out%n_pairs_full = npair_act
      diag_out%factor_rank  = out_rank
    else
      call rdm2_validate_and_factorize(n_act, n_elec_act, dm1_act, dm2_act, ordering, &
                                       .true., eig_tol, tol_invariant, act_fac, err)
      if (.not. err%is_ok()) then
        if (bk == COULOMB_BACKEND_OCTREE_FMM .and. .not. present(tree_in)) call cell_fmm_tree_destroy(local_tree)
        deallocate(mo_act); return
      end if
      out_rank = act_fac%rank
      diag_out = act_fac%diag

      if (use_sym) then
        call stream_factors_on_mo_grid(quad, mo_act, act_fac, basin_ids, nb, w_xc, err, &
                                       backend=bk, eps_fmm=eps, kern_in=kern_ptr, graph_in=graph_ptr, &
                                       tree_in=tree_ptr, max_batch_factors=b_cap, max_mem_mb=mem_mb, &
                                       slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, perf=perf, &
                                       src_basin_mask=sym_in%is_rep_basin)
      else
        call stream_factors_on_mo_grid(quad, mo_act, act_fac, basin_ids, nb, w_xc, err, &
                                       backend=bk, eps_fmm=eps, kern_in=kern_ptr, graph_in=graph_ptr, &
                                       tree_in=tree_ptr, max_batch_factors=b_cap, max_mem_mb=mem_mb, &
                                       slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, perf=perf)
      end if
    end if
    if (.not. err%is_ok()) then
      if (bk == COULOMB_BACKEND_OCTREE_FMM .and. .not. present(tree_in)) call cell_fmm_tree_destroy(local_tree)
      deallocate(mo_act); return
    end if

    if (n_core == 0_i32) then
      if (use_sym) call symmetry_expand_basin_matrix(sym_in, w_xc)
      if (bk == COULOMB_BACKEND_OCTREE_FMM .and. .not. present(tree_in)) call cell_fmm_tree_destroy(local_tree)
      deallocate(mo_act); call err%clear(); return
    end if

    ! 2. Core-Core block
    allocate(c_core(basis%nao, n_core), occ_core(n_core))
    occ_core = 1.0_dp
    if (do_loc .and. n_core >= 2_i32 .and. basis%natom >= 2_i32) then
      if (present(mpi_ctx)) then
        if (.not. mpi_ctx%enabled .or. mpi_ctx%nprocs <= 1_i32 .or. mpi_ctx%rank == 0_i32) then
          call localize_occupied_mos_pm(basis, state%overlap, n_core, &
                                        state%mo_coeff_alpha(:, 1:n_core), c_core, err)
        else
          c_core = 0.0_dp
          call err%clear()
        end if
        if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
          call mpi_bcast_2d_dp(mpi_ctx, c_core, err)
        end if
      else
        call localize_occupied_mos_pm(basis, state%overlap, n_core, &
                                      state%mo_coeff_alpha(:, 1:n_core), c_core, err)
      end if
      if (.not. err%is_ok()) then
        deallocate(mo_act, c_core, occ_core); return
      end if
    else
      c_core = state%mo_coeff_alpha(:, 1:n_core)
      if (present(mpi_ctx)) then
        if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
          call mpi_bcast_2d_dp(mpi_ctx, c_core, err)
          if (.not. err%is_ok()) then; deallocate(mo_act, c_core, occ_core); return; end if
        end if
      end if
    end if

    call eval_mo_matrix_on_quad(quad, basis, n_core, c_core, mo_core, err)
    deallocate(c_core)
    if (.not. err%is_ok()) then
      deallocate(mo_act, occ_core); return
    end if

    if (use_sym) then
      call compute_hf_exchange_from_orbitals(quad, n_core, mo_core, occ_core, 2.0_dp, &
                                             basin_ids, nb, w_xc, err, &
                                             backend=bk, eps_fmm=eps, kern_in=kern_ptr, &
                                             graph_in=graph_ptr, tree_in=tree_ptr, eps_screen=escreen, &
                                             max_batch_nd=b_cap, max_mem_mb=mem_mb, &
                                             slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, perf=perf, &
                                             src_basin_mask=sym_in%is_rep_basin)
    else
      call compute_hf_exchange_from_orbitals(quad, n_core, mo_core, occ_core, 2.0_dp, &
                                             basin_ids, nb, w_xc, err, &
                                             backend=bk, eps_fmm=eps, kern_in=kern_ptr, &
                                             graph_in=graph_ptr, tree_in=tree_ptr, eps_screen=escreen, &
                                             max_batch_nd=b_cap, max_mem_mb=mem_mb, &
                                             slot_of_pt_in=slot_of_pt_in, mpi_ctx=mpi_ctx, perf=perf)
    end if
    deallocate(occ_core)
    if (.not. err%is_ok()) then
      deallocate(mo_act, mo_core); return
    end if

    ! 3. Core-Active block: transform mo_act -> mo_nat = mo_act * V via single DGEMM (no grid re-eval!)
    allocate(d1_sym(n_act, n_act), d1_eigs(n_act), mo_nat(quad%nq, n_act), stat=istat)
    if (istat /= 0) then
      deallocate(mo_act, mo_core)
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
      deallocate(mo_act, mo_core, d1_sym, d1_eigs, mo_nat)
      call err%set(LIBRSBINT_ERR_INTERNAL, "DSYEV failed on active 1-RDM in compute_cas_rdm2_xc_matrix")
      return
    end if

    call dgemm('N', 'N', int(quad%nq), int(n_act), int(n_act), 1.0_dp, &
               mo_act, int(quad%nq), d1_sym, int(n_act), 0.0_dp, mo_nat, int(quad%nq))
    deallocate(mo_act, d1_sym)

    allocate(slot_of_pt(quad%nq), p_buf(quad%nq), cell_act(quad%ncells), j_pair(nb, nb), w_ca(nb, nb))
    if (present(slot_of_pt_in)) then
      slot_of_pt = slot_of_pt_in(1:quad%nq)
    else
      call build_point_slot_map(quad%nq, quad%basin_id, quad%status, nb, basin_ids, slot_of_pt)
    end if

    if (escreen > 0.0_dp) then
      c_tol     = min(1.0e-10_dp, 1.0e-4_dp * escreen / real(max(1_i32, quad%ncells), dp))
      b_rel_tol = min(1.0e-7_dp,  1.0e-2_dp * escreen)
    else
      c_tol     = 1.0e-16_dp
      b_rel_tol = 0.0_dp
    end if

    w_ca = 0.0_dp; pair_idx = 0_i32
    call err%clear()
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
          p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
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
          if (use_sym) then
            call compute_direct_coulomb_matrix(quad, p_buf, p_buf, basin_ids, nb, j_pair, err, &
                                               kern_in=kern_ptr, charge_screen_tol=c_tol, &
                                               slot_of_pt_in=slot_of_pt, &
                                               src_basin_mask=sym_in%is_rep_basin)
          else
            call compute_direct_coulomb_matrix(quad, p_buf, p_buf, basin_ids, nb, j_pair, err, &
                                               kern_in=kern_ptr, charge_screen_tol=c_tol, &
                                               slot_of_pt_in=slot_of_pt)
          end if
          if (.not. err%is_ok()) exit
          w_ca = w_ca + w_ca_fac * j_pair
        else if (bk == COULOMB_BACKEND_OCTREE_FMM) then
          if (use_sym) then
            call compute_cell_fmm_pair_batch_coulomb(quad, 1_i32, reshape(p_buf, [quad%nq, 1_i64]), &
                                                     [w_ca_fac], basin_ids, nb, w_ca, err, &
                                                     eps_fmm=eps, kern_in=kern_ptr, tree_in=tree_ptr, &
                                                     cell_mask_in=reshape(cell_act, [quad%ncells, 1_i32]), &
                                                     max_batch_nd=b_cap, max_mem_mb=mem_mb, perf=perf, &
                                                     slot_of_pt_in=slot_of_pt, &
                                                     src_basin_mask=sym_in%is_rep_basin)
          else
            call compute_cell_fmm_pair_batch_coulomb(quad, 1_i32, reshape(p_buf, [quad%nq, 1_i64]), &
                                                     [w_ca_fac], basin_ids, nb, w_ca, err, &
                                                     eps_fmm=eps, kern_in=kern_ptr, tree_in=tree_ptr, &
                                                     cell_mask_in=reshape(cell_act, [quad%ncells, 1_i32]), &
                                                     max_batch_nd=b_cap, max_mem_mb=mem_mb, perf=perf, &
                                                     slot_of_pt_in=slot_of_pt)
          end if
          if (.not. err%is_ok()) exit
        else
          if (use_sym) then
            call compute_fmm_pair_sparse_coulomb(quad, p_buf, w_ca_fac, cell_act, &
                                                 slot_of_pt, nb, w_ca, err, &
                                                 eps_fmm=eps, basin_rel_tol=b_rel_tol, &
                                                 kern_in=kern_ptr, graph_in=graph_ptr, &
                                                 do_nearfield=.true., max_batch_nd=b_cap, &
                                                 max_mem_mb=mem_mb, perf=perf, &
                                                 src_basin_mask=sym_in%is_rep_basin)
          else
            call compute_fmm_pair_sparse_coulomb(quad, p_buf, w_ca_fac, cell_act, &
                                                 slot_of_pt, nb, w_ca, err, &
                                                 eps_fmm=eps, basin_rel_tol=b_rel_tol, &
                                                 kern_in=kern_ptr, graph_in=graph_ptr, &
                                                 do_nearfield=.true., max_batch_nd=b_cap, &
                                                 max_mem_mb=mem_mb, perf=perf)
          end if
          if (.not. err%is_ok()) exit
        end if
      end do
      if (.not. err%is_ok()) exit
    end do

    if (present(mpi_ctx)) then
      err_loc = merge(0_i32, 1_i32, err%is_ok())
      call mpi_allreduce_max_i32(mpi_ctx, err_loc, err_glob, sync_err)
      if (err_glob /= 0_i32) then
        if (err%is_ok()) call err%set(LIBRSBINT_ERR_INTERNAL, "Remote MPI rank failed in CAS core-active")
      else if (sync_err%is_ok()) then
        call mpi_allreduce_sum_2d_dp(mpi_ctx, w_ca, err)
      else
        err = sync_err
      end if
    end if

    if (err%is_ok()) then
      if (use_sym) then
        w_xc = w_xc + w_ca
        call symmetry_expand_basin_matrix(sym_in, w_xc)
      else
        w_xc = w_xc + 0.5_dp * (w_ca + transpose(w_ca))
        w_xc = 0.5_dp * (w_xc + transpose(w_xc))
      end if
    end if

    if (bk == COULOMB_BACKEND_OCTREE_FMM .and. .not. present(tree_in)) then
      call cell_fmm_tree_destroy(local_tree)
    end if
    deallocate(mo_core, mo_nat, d1_eigs, slot_of_pt, p_buf, cell_act, j_pair, w_ca)
  end subroutine compute_cas_rdm2_xc_matrix

end module librsbint_rdm
