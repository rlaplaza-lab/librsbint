module librsbint_isdf
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_constants,   only: TWO_PI
  use librsbint_errors,      only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC, &
                                   LIBRSBINT_ERR_INTERNAL
  use librsbint_utils,       only: dgemm, dgeqp3, dpotrf, dpotrs, dgesvd, dsyev
  use librsbint_adaptive,    only: quadrature_t
  use librsbint_nearfield,   only: nearfield_kernel_t
  use librsbint_coulomb_direct, only: compute_direct_coulomb_matrix
  use librsbint_cell_fmm,       only: cell_fmm_tree_t, cell_fmm_tree_build, cell_fmm_tree_destroy, &
                                      compute_cell_fmm_pair_batch_coulomb
  use librsbint_omp_utils,      only: omp_max_threads_safe
  use librsbint_mpi_context,    only: mpi_context_t, mpi_allreduce_sum_2d_dp, &
                                      mpi_allreduce_max_i32, mpi_bcast_1d_dp, &
                                      mpi_bcast_2d_dp, mpi_bcast_1d_i64
  use librsbint_timers,         only: perf_counters_t
  implicit none
  private

  integer(i32), parameter :: ISDF_BACKEND_DIRECT     = 0_i32
  integer(i32), parameter :: ISDF_BACKEND_OCTREE_FMM = 2_i32

  public :: isdf_build_from_mos, compute_hf_exchange_isdf, compute_rdm2_isdf

contains

  ! Deterministic overflow-free xorshift64 -> Box-Muller standard normal generator for randomized QRCP
  subroutine fill_random_gaussian(nrow, ncol, seed_in, mat)
    integer(i32), intent(in)  :: nrow, ncol
    integer(i64), intent(in)  :: seed_in
    real(dp),     intent(out) :: mat(nrow, ncol)
    integer(i64) :: s
    integer(i32) :: i, j
    real(dp) :: u1, u2, r, theta
    real(dp), parameter :: INV_2P53 = 1.0_dp / 9007199254740992.0_dp

    s = seed_in
    if (s == 0_i64) s = 88172645463325252_i64
    do j = 1_i32, ncol
      i = 1_i32
      do while (i <= nrow)
        s = ieor(s, ishft(s, 13))
        s = ieor(s, ishft(s, -7))
        s = ieor(s, ishft(s, 17))
        u1 = max(1.0e-12_dp, real(ishft(s, -11), dp) * INV_2P53)

        s = ieor(s, ishft(s, 13))
        s = ieor(s, ishft(s, -7))
        s = ieor(s, ishft(s, 17))
        u2 = real(ishft(s, -11), dp) * INV_2P53

        r     = sqrt(-2.0_dp * log(u1))
        theta = TWO_PI * u2
        mat(i, j) = r * cos(theta)
        if (i + 1_i32 <= nrow) mat(i + 1_i32, j) = r * sin(theta)
        i = i + 2_i32
      end do
    end do
  end subroutine fill_random_gaussian

  ! Lu & Ying (2015) Randomized Interpolative Separable Density Fitting (ISDF / THC):
  !   phi_i(r_q) * phi_j(r_q) ~= sum_{mu=1}^{r} zeta(q, mu) * phi_i(r_{idx(mu)}) * phi_j(r_{idx(mu)})
  ! Uses rank-1 separable Gaussian Khatri-Rao sketching + DGEQP3 pivoting (O(nq * n_mo * r)) and
  ! Hadamard-product normal equations (P_sub^o2) * zeta^T = (P_grid,sub^o2)^T (O(nq * r * n_mo + r^3)).
  subroutine isdf_build_from_mos(nq, w, n_mo, mo_vals, rank_req, rank_out, interp_idx, zeta, err, &
                                 mpi_ctx)
    integer(i64), intent(in)  :: nq
    integer(i32), intent(in)  :: n_mo, rank_req
    real(dp),     intent(in)  :: w(nq), mo_vals(nq, n_mo)
    integer(i32), intent(out) :: rank_out
    integer(i64), allocatable, intent(out) :: interp_idx(:)
    real(dp),     allocatable, intent(out) :: zeta(:,:) ! (nq, rank_out)
    type(error_t), intent(inout) :: err
    type(mpi_context_t), intent(in), optional :: mpi_ctx

    integer(i32) :: r, r_ov, nq32, lwork, info, istat, mu, nu, rank, nprocs, err_loc, err_glob
    integer(i32) :: nt, n_blk, ib, b_lo, b_hi, nb_k, k_loc, n_cand, cand_off, qb, mub, q_hi, mu_hi
    integer(i64) :: q
    integer,  allocatable :: jpvt(:), blk_jpvt(:), cand_idx(:)
    integer(i32), allocatable :: blk_lo(:), blk_hi(:), blk_keep(:), blk_off(:)
    real(dp), allocatable :: g1(:,:), g2(:,:), m1(:,:), m2(:,:), sketch_t(:,:), tau(:), work(:)
    real(dp), allocatable :: blk_buf(:,:), blk_tau(:), blk_work(:), cand_sketch(:,:)
    real(dp), allocatable :: mo_sub(:,:), p_sub(:,:), p_gs(:,:), gram(:,:), rhs(:,:), inv_d(:)
    real(dp), allocatable :: s_svd(:), u_svd(:,:), vt_svd(:,:), tmp(:,:)
    real(dp) :: sw, s_cut, work_q(1)
    logical :: blk_err
    type(error_t) :: sync_err

    rank_out = 0_i32
    if (nq <= 0_i64 .or. n_mo <= 0_i32 .or. rank_req <= 0_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid arguments to isdf_build_from_mos")
      return
    end if
    if (nq > int(huge(1_i32), i64)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "ISDF requires nq <= 2^31 - 1")
      return
    end if

    rank = 0_i32; nprocs = 1_i32
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank = mpi_ctx%rank; nprocs = mpi_ctx%nprocs
      end if
    end if

    nq32 = int(nq, i32)
    r    = min(rank_req, nq32)
    r_ov = min(nq32, r + 8_i32)

    ! Run randomized Khatri-Rao sketch + Stage-1/2 QRCP on rank 0 only when MPI > 1,
    ! then broadcast selected interpolation points interp_idx to all ranks.
    call err%clear()
    if (rank == 0_i32) then
      allocate(g1(n_mo, r_ov), g2(n_mo, r_ov), m1(nq32, r_ov), m2(nq32, r_ov), &
               sketch_t(r_ov, nq32), stat=istat)
      if (istat /= 0) then
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate ISDF sketch workspace")
      else
        call fill_random_gaussian(n_mo, r_ov, 123456789_i64, g1)
        call fill_random_gaussian(n_mo, r_ov, 987654321_i64, g2)
        call dgemm('N', 'N', int(nq32), int(r_ov), int(n_mo), 1.0_dp, &
                   mo_vals, int(nq32), g1, int(n_mo), 0.0_dp, m1, int(nq32))
        call dgemm('N', 'N', int(nq32), int(r_ov), int(n_mo), 1.0_dp, &
                   mo_vals, int(nq32), g2, int(n_mo), 0.0_dp, m2, int(nq32))
        deallocate(g1, g2)

        !$omp parallel do default(none) shared(nq32, r_ov, w, m1, m2, sketch_t) private(q, mu, sw) schedule(static)
        do q = 1_i64, int(nq32, i64)
          sw = sqrt(max(0.0_dp, w(q)))
          do mu = 1_i32, r_ov
            sketch_t(mu, q) = sw * m1(q, mu) * m2(q, mu)
          end do
        end do
        !$omp end parallel do
        deallocate(m1, m2)

        nt = max(1_i32, omp_max_threads_safe())
        if (nq32 > max(8192_i32, 4_i32 * r_ov) .and. nt > 1_i32) then
          n_blk = min(max(4_i32, 2_i32 * nt), max(2_i32, nq32 / max(1_i32, 2_i32 * r_ov)))
          allocate(blk_lo(n_blk), blk_hi(n_blk), blk_keep(n_blk), blk_off(n_blk + 1_i32))
          blk_off(1) = 1_i32
          do ib = 1_i32, n_blk
            b_lo = 1_i32 + int((int(ib - 1_i32, i64) * int(nq32, i64)) / int(n_blk, i64), i32)
            b_hi = int((int(ib, i64) * int(nq32, i64)) / int(n_blk, i64), i32)
            nb_k = b_hi - b_lo + 1_i32
            if (ib == n_blk) then
              k_loc = min(nb_k, r_ov)
            else
              k_loc = min(nb_k, min(r_ov, max(r_ov / n_blk + 24_i32, (4_i32 * r_ov + n_blk - 1_i32) / n_blk)))
            end if
            blk_lo(ib)   = b_lo
            blk_hi(ib)   = b_hi
            blk_keep(ib) = k_loc
            blk_off(ib + 1_i32) = blk_off(ib) + k_loc
          end do
          n_cand = blk_off(n_blk + 1_i32) - 1_i32
          allocate(cand_idx(n_cand), cand_sketch(r_ov, n_cand), stat=istat)
          if (istat /= 0) then
            deallocate(sketch_t, blk_lo, blk_hi, blk_keep, blk_off)
            call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate blocked ISDF candidate buffers")
          else
            blk_err = .false.
            !$omp parallel default(none) &
            !$omp shared(n_blk, r_ov, sketch_t, blk_lo, blk_hi, blk_keep, blk_off, cand_idx, cand_sketch, blk_err) &
            !$omp private(ib, b_lo, b_hi, nb_k, k_loc, cand_off, blk_buf, blk_jpvt, blk_tau, blk_work, &
            !$omp         lwork, info, work_q, mu)
            !$omp do schedule(dynamic, 1)
            do ib = 1_i32, n_blk
              b_lo  = blk_lo(ib); b_hi = blk_hi(ib); nb_k = b_hi - b_lo + 1_i32
              k_loc = blk_keep(ib); cand_off = blk_off(ib)
              if (nb_k <= 0_i32 .or. k_loc <= 0_i32) cycle
              allocate(blk_buf(r_ov, nb_k), blk_jpvt(nb_k), blk_tau(min(r_ov, nb_k)))
              blk_buf  = sketch_t(:, b_lo:b_hi)
              blk_jpvt = 0
              lwork = -1_i32; info = 0
              call dgeqp3(int(r_ov), int(nb_k), blk_buf, int(r_ov), blk_jpvt, blk_tau, work_q, int(lwork), info)
              lwork = max(1_i32, int(work_q(1), i32))
              allocate(blk_work(lwork))
              call dgeqp3(int(r_ov), int(nb_k), blk_buf, int(r_ov), blk_jpvt, blk_tau, blk_work, int(lwork), info)
              if (info /= 0) then
                !$omp atomic write
                blk_err = .true.
              else
                do mu = 1_i32, k_loc
                  cand_idx(cand_off + mu - 1_i32)       = b_lo + blk_jpvt(mu) - 1_i32
                  cand_sketch(:, cand_off + mu - 1_i32) = sketch_t(:, b_lo + blk_jpvt(mu) - 1_i32)
                end do
              end if
              deallocate(blk_buf, blk_jpvt, blk_tau, blk_work)
            end do
            !$omp end do
            !$omp end parallel
            deallocate(sketch_t, blk_lo, blk_hi, blk_keep, blk_off)
            if (blk_err) then
              deallocate(cand_idx, cand_sketch)
              call err%set(LIBRSBINT_ERR_INTERNAL, "Stage-1 blocked DGEQP3 failed in ISDF point selection")
            else
              allocate(jpvt(n_cand), tau(min(r_ov, n_cand)), stat=istat)
              if (istat /= 0) then
                deallocate(cand_idx, cand_sketch)
                call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate Stage-2 ISDF QRCP buffers")
              else
                jpvt = 0; lwork = -1_i32; info = 0
                call dgeqp3(int(r_ov), int(n_cand), cand_sketch, int(r_ov), jpvt, tau, work_q, int(lwork), info)
                lwork = max(1_i32, int(work_q(1), i32))
                allocate(work(lwork), stat=istat)
                if (istat /= 0) then
                  deallocate(cand_idx, cand_sketch, jpvt, tau)
                  call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate Stage-2 DGEQP3 workspace in ISDF")
                else
                  call dgeqp3(int(r_ov), int(n_cand), cand_sketch, int(r_ov), jpvt, tau, work, int(lwork), info)
                  deallocate(cand_sketch, tau, work)
                  if (info /= 0) then
                    deallocate(cand_idx, jpvt)
                    call err%set(LIBRSBINT_ERR_INTERNAL, "Stage-2 DGEQP3 failed in ISDF point selection")
                  else
                    rank_out = min(r, n_cand)
                    allocate(interp_idx(rank_out), stat=istat)
                    if (istat /= 0) then
                      deallocate(cand_idx, jpvt)
                      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate ISDF interp_idx")
                    else
                      do mu = 1_i32, rank_out
                        interp_idx(mu) = int(cand_idx(jpvt(mu)), i64)
                      end do
                      r = rank_out
                      deallocate(cand_idx, jpvt)
                    end if
                  end if
                end if
              end if
            end if
          end if
        else
          allocate(jpvt(nq32), tau(r_ov), stat=istat)
          if (istat /= 0) then
            deallocate(sketch_t)
            call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate ISDF QRCP buffers")
          else
            jpvt  = 0
            lwork = -1_i32; info = 0
            call dgeqp3(int(r_ov), int(nq32), sketch_t, int(r_ov), jpvt, tau, work_q, int(lwork), info)
            lwork = max(1_i32, int(work_q(1), i32))
            allocate(work(lwork), stat=istat)
            if (istat /= 0) then
              deallocate(sketch_t, jpvt, tau)
              call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate DGEQP3 workspace in ISDF")
            else
              call dgeqp3(int(r_ov), int(nq32), sketch_t, int(r_ov), jpvt, tau, work, int(lwork), info)
              deallocate(sketch_t, tau, work)
              if (info /= 0) then
                deallocate(jpvt)
                call err%set(LIBRSBINT_ERR_INTERNAL, "LAPACK DGEQP3 failed in ISDF point selection")
              else
                rank_out = r
                allocate(interp_idx(r), stat=istat)
                if (istat /= 0) then
                  deallocate(jpvt)
                  call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate ISDF interp_idx")
                else
                  do mu = 1_i32, r
                    interp_idx(mu) = int(jpvt(mu), i64)
                  end do
                  deallocate(jpvt)
                end if
              end if
            end if
          end if
        end if
      end if
    end if

    if (nprocs > 1_i32) then
      err_loc = merge(0_i32, 1_i32, err%is_ok())
      call mpi_allreduce_max_i32(mpi_ctx, err_loc, err_glob, sync_err)
      if (err_glob /= 0_i32 .or. .not. sync_err%is_ok()) then
        if (allocated(interp_idx)) deallocate(interp_idx)
        if (err%is_ok()) call err%set(LIBRSBINT_ERR_INTERNAL, "ISDF point selection failed on rank 0")
        return
      end if
      call mpi_allreduce_max_i32(mpi_ctx, rank_out, r, sync_err)
      if (.not. sync_err%is_ok()) then
        if (allocated(interp_idx)) deallocate(interp_idx)
        err = sync_err; return
      end if
      rank_out = r
      if (.not. allocated(interp_idx)) allocate(interp_idx(r))
      call mpi_bcast_1d_i64(mpi_ctx, interp_idx(1:r), err)
      if (.not. err%is_ok()) then
        deallocate(interp_idx); return
      end if
    else if (.not. err%is_ok()) then
      return
    end if

    allocate(mo_sub(r, n_mo), p_sub(r, r), p_gs(nq32, r), &
             gram(r, r), rhs(r, nq32), inv_d(r), zeta(nq32, r), stat=istat)
    if (istat /= 0) then
      deallocate(interp_idx)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate ISDF normal equation workspace")
      return
    end if
    do mu = 1_i32, r
      mo_sub(mu, :) = mo_vals(interp_idx(mu), :)
    end do

    ! 3. Exact Hadamard-product normal equations with symmetric Jacobi diagonal equilibration:
    !    P_sub = mo_sub * mo_sub^T (r x r), P_gs = mo_vals * mo_sub^T (nq x r), D = diag(P_sub).
    !    Solving (D^{-1} (P_sub o P_sub) D^{-1}) (D zeta^T) = D^{-1} (P_gs o P_gs)^T sets every
    !    diagonal entry to 1.0 so heavy-atom 1s cores (~1e10) never over-regularize valence (~1e-2).
    call dgemm('N', 'T', int(r), int(r), int(n_mo), 1.0_dp, &
               mo_sub, int(r), mo_sub, int(r), 0.0_dp, p_sub, int(r))
    call dgemm('N', 'T', int(nq32), int(r), int(n_mo), 1.0_dp, &
               mo_vals, int(nq32), mo_sub, int(r), 0.0_dp, p_gs, int(nq32))

    do mu = 1_i32, r
      inv_d(mu) = 1.0_dp / max(1.0e-15_dp, abs(p_sub(mu, mu)))
    end do
    do nu = 1_i32, r
      do mu = 1_i32, r
        gram(mu, nu) = (p_sub(mu, nu) * p_sub(mu, nu)) * (inv_d(mu) * inv_d(nu))
      end do
      gram(nu, nu) = gram(nu, nu) + 1.0e-12_dp
    end do

    ! 32x32 cache-tiled transpose filling rhs(r, nq) from p_gs(nq, r)
    !$omp parallel do default(none) shared(nq32, r, p_gs, rhs, inv_d) &
    !$omp private(qb, mub, q_hi, mu_hi, q, mu) schedule(static)
    do qb = 1_i32, nq32, 32_i32
      q_hi = min(nq32, qb + 31_i32)
      do mub = 1_i32, r, 32_i32
        mu_hi = min(r, mub + 31_i32)
        do q = int(qb, i64), int(q_hi, i64)
          do mu = mub, mu_hi
            rhs(mu, q) = (p_gs(q, mu) * p_gs(q, mu)) * inv_d(mu)
          end do
        end do
      end do
    end do
    !$omp end parallel do

    call dpotrf('U', int(r), gram, int(r), info)
    if (info == 0) then
      call dpotrs('U', int(r), int(nq32), gram, int(r), rhs, int(r), info)
    end if

    ! SVD pseudoinverse fallback on the unit-equilibrated Gram matrix if numerically rank-deficient
    if (info /= 0) then
      do nu = 1_i32, r
        do mu = 1_i32, r
          gram(mu, nu) = (p_sub(mu, nu) * p_sub(mu, nu)) * (inv_d(mu) * inv_d(nu))
        end do
      end do
      allocate(s_svd(r), u_svd(r, r), vt_svd(r, r), tmp(r, nq32))
      lwork = -1_i32
      call dgesvd('A', 'A', int(r), int(r), gram, int(r), s_svd, u_svd, int(r), vt_svd, int(r), work_q, int(lwork), info)
      lwork = max(1_i32, int(work_q(1), i32))
      allocate(work(lwork))
      call dgesvd('A', 'A', int(r), int(r), gram, int(r), s_svd, u_svd, int(r), vt_svd, int(r), work, int(lwork), info)
      deallocate(work)
      if (info /= 0) then
        deallocate(mo_sub, p_sub, p_gs, gram, rhs, inv_d, s_svd, u_svd, vt_svd, tmp)
        call err%set(LIBRSBINT_ERR_INTERNAL, "ISDF SVD fallback failed")
        return
      end if
      call dgemm('T', 'N', int(r), int(nq32), int(r), 1.0_dp, &
                 u_svd, int(r), rhs, int(r), 0.0_dp, tmp, int(r))
      s_cut = 1.0e-11_dp * max(1.0_dp, s_svd(1))
      do mu = 1_i32, r
        if (s_svd(mu) > s_cut) then
          tmp(mu, :) = tmp(mu, :) / s_svd(mu)
        else
          tmp(mu, :) = 0.0_dp
        end if
      end do
      call dgemm('T', 'N', int(r), int(nq32), int(r), 1.0_dp, &
                 vt_svd, int(r), tmp, int(r), 0.0_dp, rhs, int(r))
      deallocate(s_svd, u_svd, vt_svd, tmp)
    end if

    ! 32x32 cache-tiled transpose filling zeta(nq, r) from rhs(r, nq)
    !$omp parallel do default(none) shared(nq32, r, rhs, zeta, inv_d) &
    !$omp private(mub, qb, mu_hi, q_hi, mu, q) schedule(static)
    do mub = 1_i32, r, 32_i32
      mu_hi = min(r, mub + 31_i32)
      do qb = 1_i32, nq32, 32_i32
        q_hi = min(nq32, qb + 31_i32)
        do mu = mub, mu_hi
          do q = int(qb, i64), int(q_hi, i64)
            zeta(q, mu) = rhs(mu, q) * inv_d(mu)
          end do
        end do
      end do
    end do
    !$omp end parallel do

    deallocate(mo_sub, p_sub, p_gs, gram, rhs, inv_d)
    call err%clear()
  end subroutine isdf_build_from_mos

  ! Evaluate symmetric auxiliary Coulomb tensor V_{AB, mu, nu} = int_A dr1 int_B dr2 zeta_mu(1) zeta_nu(2) / r12
  ! and immediately contract with any symmetric (r x r) coefficient matrix T(mu, nu):
  !   out_mat(A, B) += scale * sum_{mu, nu} T(mu, nu) * V_{AB, mu, nu}
  ! Exploits eigendecomposition T = sum_k eig_k v_k v_k^T, distributes active modes across MPI ranks,
  ! and batches them through native Cell-Level Octree FMM.
  subroutine contract_isdf_coulomb(quad, r, zeta, t_mat, scale, basin_ids, nb, out_mat, err, &
                                   backend, eps_fmm, kern_in, tree_in, slot_of_pt_in, src_basin_mask, &
                                   max_batch_nd, max_mem_mb, mpi_ctx, perf)
    type(quadrature_t),       intent(in)    :: quad
    integer(i32),             intent(in)    :: r, nb
    real(dp),                 intent(in)    :: zeta(quad%nq, r), t_mat(r, r), scale
    integer(i64),             intent(in)    :: basin_ids(:)
    real(dp),                 intent(inout) :: out_mat(nb, nb)
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in),    optional :: backend, max_batch_nd
    real(dp),                 intent(in),    optional :: eps_fmm
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(cell_fmm_tree_t),    target, intent(in), optional :: tree_in
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    logical,                  intent(in),    optional :: src_basin_mask(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    type(perf_counters_t),    intent(inout), optional :: perf

    type(cell_fmm_tree_t),  target  :: local_tree
    type(cell_fmm_tree_t),  pointer :: tree_ptr
    integer(i32) :: bk, b_cap, lwork, info, k, m, istat, rank, nprocs, nc, ic
    integer(i32) :: n_act, n_loc, b_sz, b0, b1, n_cur, err_loc, err_glob
    integer(i64) :: mem_mb, p0, p1, q
    real(dp) :: eps, work_q(1), max_e, eig_cut, max_c, c_tol
    integer(i32), allocatable :: loc_idx(:)
    logical,      allocatable :: f_mask(:,:)
    real(dp), allocatable :: t_sym(:,:), eigs(:), work(:), f_vec(:), j_tmp(:,:)
    real(dp), allocatable :: local_mat(:,:), v_batch(:,:), f_batch(:,:), w_batch(:)
    type(error_t) :: sync_err

    nullify(tree_ptr)
    bk     = ISDF_BACKEND_OCTREE_FMM; if (present(backend))      bk     = backend
    eps    = 5.0e-6_dp;               if (present(eps_fmm))      eps    = eps_fmm
    b_cap  = 48_i32;                  if (present(max_batch_nd)) b_cap  = max(1_i32, max_batch_nd)
    mem_mb = 4096_i64;                if (present(max_mem_mb))   mem_mb = max(64_i64, max_mem_mb)

    rank = 0_i32; nprocs = 1_i32
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank = mpi_ctx%rank; nprocs = mpi_ctx%nprocs
      end if
    end if

    allocate(t_sym(r, r), eigs(r), local_mat(nb, nb), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate ISDF contraction workspace")
      return
    end if
    local_mat = 0.0_dp
    t_sym = 0.5_dp * (t_mat + transpose(t_mat))
    eigs  = 0.0_dp

    ! Run DSYEV on rank 0 only when MPI > 1, then broadcast identical eigenbasis to all ranks.
    info = 0
    if (rank == 0_i32) then
      lwork = -1_i32
      call dsyev('V', 'U', int(r), t_sym, int(r), eigs, work_q, int(lwork), info)
      lwork = max(1_i32, int(work_q(1), i32))
      allocate(work(lwork), stat=istat)
      if (istat /= 0) then
        info = -999
      else
        call dsyev('V', 'U', int(r), t_sym, int(r), eigs, work, int(lwork), info)
        deallocate(work)
      end if
    end if

    if (nprocs > 1_i32) then
      err_loc = merge(0_i32, 1_i32, info == 0)
      call mpi_allreduce_max_i32(mpi_ctx, err_loc, err_glob, sync_err)
      if (err_glob /= 0_i32 .or. .not. sync_err%is_ok()) then
        deallocate(t_sym, eigs, local_mat)
        call err%set(LIBRSBINT_ERR_INTERNAL, "DSYEV failed on ISDF coefficient matrix T")
        return
      end if
      call mpi_bcast_2d_dp(mpi_ctx, t_sym, err)
      if (.not. err%is_ok()) then; deallocate(t_sym, eigs, local_mat); return; end if
      call mpi_bcast_1d_dp(mpi_ctx, eigs, err)
      if (.not. err%is_ok()) then; deallocate(t_sym, eigs, local_mat); return; end if
    else if (info /= 0) then
      deallocate(t_sym, eigs, local_mat)
      call err%set(LIBRSBINT_ERR_INTERNAL, "DSYEV failed on ISDF coefficient matrix T")
      return
    end if

    max_e   = maxval(abs(eigs))
    eig_cut = min(1.0e-10_dp, 1.0e-4_dp * eps) * max(1.0_dp, max_e)
    allocate(loc_idx(r), stat=istat)
    if (istat /= 0) then
      deallocate(t_sym, eigs, local_mat)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate ISDF mode index buffer")
      return
    end if

    ! Filter active modes and cyclically distribute across MPI ranks
    n_act = 0_i32
    n_loc = 0_i32
    do k = 1_i32, r
      if (abs(eigs(k)) > eig_cut) then
        if (mod(n_act, nprocs) == rank) then
          n_loc = n_loc + 1_i32
          loc_idx(n_loc) = k
        end if
        n_act = n_act + 1_i32
      end if
    end do

    call err%clear()
    if (n_loc > 0_i32) then
      if (bk == ISDF_BACKEND_DIRECT) then
        allocate(f_vec(quad%nq), j_tmp(nb, nb), stat=istat)
        if (istat /= 0) then
          call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate ISDF direct workspace")
        else
          do m = 1_i32, n_loc
            k = loc_idx(m)
            call dgemm('N', 'N', int(quad%nq), 1, int(r), 1.0_dp, &
                       zeta, int(quad%nq), t_sym(:, k), int(r), 0.0_dp, f_vec, int(quad%nq))
            call compute_direct_coulomb_matrix(quad, f_vec, f_vec, basin_ids, nb, j_tmp, err, &
                                               kern_in=kern_in, slot_of_pt_in=slot_of_pt_in, &
                                               src_basin_mask=src_basin_mask)
            if (.not. err%is_ok()) exit
            local_mat = local_mat + (scale * eigs(k)) * j_tmp
          end do
          deallocate(f_vec, j_tmp)
        end if
      else
        ! Batch eigenmodes through native Cell-Level Octree FMM
        if (present(tree_in)) then
          tree_ptr => tree_in
        else
          call cell_fmm_tree_build(quad, eps, local_tree, err)
          tree_ptr => local_tree
        end if
        if (err%is_ok()) then
          nc   = quad%ncells
          b_sz = max(1_i32, min(n_loc, max(4_i32, b_cap)))
          allocate(v_batch(r, b_sz), f_batch(quad%nq, b_sz), w_batch(b_sz), f_mask(nc, b_sz), stat=istat)
          if (istat /= 0) then
            call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate ISDF FMM batch workspace")
          else
            c_tol = 1.0e-16_dp
            b0 = 1_i32
            do while (b0 <= n_loc)
              b1    = min(n_loc, b0 + b_sz - 1_i32)
              n_cur = b1 - b0 + 1_i32
              do m = 1_i32, n_cur
                k = loc_idx(b0 + m - 1_i32)
                v_batch(:, m) = t_sym(:, k)
                w_batch(m)    = scale * eigs(k)
              end do
              call dgemm('N', 'N', int(quad%nq), int(n_cur), int(r), 1.0_dp, &
                         zeta, int(quad%nq), v_batch(:, 1:n_cur), int(r), 0.0_dp, &
                         f_batch(:, 1:n_cur), int(quad%nq))
              !$omp parallel do default(none) shared(quad, nc, n_cur, f_batch, f_mask, c_tol) &
              !$omp private(m, ic, p0, p1, q, max_c) schedule(static)
              do m = 1_i32, n_cur
                do ic = 1_i32, nc
                  p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
                  max_c = 0.0_dp
                  do q = p0, p1
                    max_c = max(max_c, abs(quad%w(q) * f_batch(q, m)))
                  end do
                  f_mask(ic, m) = (max_c > c_tol)
                end do
              end do
              !$omp end parallel do
              call compute_cell_fmm_pair_batch_coulomb(quad, n_cur, f_batch(:, 1:n_cur), &
                                                       w_batch(1:n_cur), basin_ids, nb, local_mat, err, &
                                                       eps_fmm=eps, kern_in=kern_in, tree_in=tree_ptr, &
                                                       cell_mask_in=f_mask(:, 1:n_cur), &
                                                       max_batch_nd=b_cap, max_mem_mb=mem_mb, perf=perf, &
                                                       slot_of_pt_in=slot_of_pt_in, &
                                                       src_basin_mask=src_basin_mask)
              if (.not. err%is_ok()) exit
              b0 = b1 + 1_i32
            end do
            deallocate(v_batch, f_batch, w_batch, f_mask)
          end if
          if (.not. present(tree_in)) call cell_fmm_tree_destroy(local_tree)
        end if
      end if
    end if

    if (present(mpi_ctx)) then
      err_loc = merge(0_i32, 1_i32, err%is_ok())
      call mpi_allreduce_max_i32(mpi_ctx, err_loc, err_glob, sync_err)
      if (err_glob /= 0_i32) then
        if (err%is_ok()) call err%set(LIBRSBINT_ERR_INTERNAL, "ISDF contraction failed on another MPI rank")
      else
        call mpi_allreduce_sum_2d_dp(mpi_ctx, local_mat, err)
      end if
    end if

    if (err%is_ok()) out_mat = out_mat + local_mat

    deallocate(t_sym, eigs, local_mat, loc_idx)
  end subroutine contract_isdf_coulomb

  ! O(N_occ) ISDF/THC Hartree-Fock / KS exchange matrix X_AB from spin-orbitals mo_vals(nq, n_occ).
  subroutine compute_hf_exchange_isdf(quad, n_occ, mo_vals, occ_vals, spin_fac, &
                                      rank_factor, basin_ids, nb, x_matrix, err, &
                                      backend, eps_fmm, kern_in, tree_in, slot_of_pt_in, &
                                      rank_used_out, src_basin_mask, max_batch_nd, max_mem_mb, &
                                      mpi_ctx, perf)
    type(quadrature_t),       intent(in)    :: quad
    integer(i32),             intent(in)    :: n_occ, nb
    real(dp),                 intent(in)    :: mo_vals(quad%nq, n_occ), occ_vals(n_occ), spin_fac, rank_factor
    integer(i64),             intent(in)    :: basin_ids(:)
    real(dp),                 intent(inout) :: x_matrix(nb, nb)
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in),    optional :: backend, max_batch_nd
    real(dp),                 intent(in),    optional :: eps_fmm
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(cell_fmm_tree_t),    target, intent(in), optional :: tree_in
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    integer(i32),             intent(out),   optional :: rank_used_out
    logical,                  intent(in),    optional :: src_basin_mask(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    type(perf_counters_t),    intent(inout), optional :: perf

    integer(i32) :: r_req, r_out, i, mu
    integer(i64), allocatable :: idx(:)
    real(dp),     allocatable :: zeta(:,:), mo_sub(:,:), p_mat(:,:), t_mat(:,:)

    r_req = max(n_occ, min(int(quad%nq, i32), nint(rank_factor * real(n_occ, dp), i32)))
    call isdf_build_from_mos(quad%nq, quad%w, n_occ, mo_vals, r_req, r_out, idx, zeta, err, &
                             mpi_ctx=mpi_ctx)
    if (.not. err%is_ok()) return
    if (present(rank_used_out)) rank_used_out = r_out

    allocate(mo_sub(r_out, n_occ), p_mat(r_out, r_out), t_mat(r_out, r_out))
    do i = 1_i32, n_occ
      do mu = 1_i32, r_out
        mo_sub(mu, i) = sqrt(max(0.0_dp, occ_vals(i))) * mo_vals(idx(mu), i)
      end do
    end do
    call dgemm('N', 'T', int(r_out), int(r_out), int(n_occ), 1.0_dp, &
               mo_sub, int(r_out), mo_sub, int(r_out), 0.0_dp, p_mat, int(r_out))
    t_mat = p_mat * p_mat

    call contract_isdf_coulomb(quad, r_out, zeta, t_mat, -spin_fac, basin_ids, nb, x_matrix, err, &
                               backend=backend, eps_fmm=eps_fmm, kern_in=kern_in, &
                               tree_in=tree_in, slot_of_pt_in=slot_of_pt_in, &
                               src_basin_mask=src_basin_mask, max_batch_nd=max_batch_nd, &
                               max_mem_mb=max_mem_mb, mpi_ctx=mpi_ctx, perf=perf)
    deallocate(idx, zeta, mo_sub, p_mat, t_mat)
  end subroutine compute_hf_exchange_isdf

  ! ISDF/THC correlated 2-RDM basin matrix W_xc(A, B) bypassing O(n_mo^6) DSYEV completely!
  !   T(mu, nu) = sum_{p,q,r,s} D2_xc(p,q,r,s) phi_p(r_mu) phi_q(r_mu) phi_r(r_nu) phi_s(r_nu)
  subroutine compute_rdm2_isdf(quad, nmo, mo_grid, d2_xc_chem, rank_factor, basin_ids, nb, w_mat, err, &
                               backend, eps_fmm, kern_in, tree_in, slot_of_pt_in, rank_used_out, &
                               src_basin_mask, max_batch_nd, max_mem_mb, mpi_ctx, perf)
    type(quadrature_t),       intent(in)    :: quad
    integer(i32),             intent(in)    :: nmo, nb
    real(dp),                 intent(in)    :: mo_grid(quad%nq, nmo), d2_xc_chem(nmo, nmo, nmo, nmo), rank_factor
    integer(i64),             intent(in)    :: basin_ids(:)
    real(dp),                 intent(inout) :: w_mat(nb, nb)
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in),    optional :: backend, max_batch_nd
    real(dp),                 intent(in),    optional :: eps_fmm
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(cell_fmm_tree_t),    target, intent(in), optional :: tree_in
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    integer(i32),             intent(out),   optional :: rank_used_out
    logical,                  intent(in),    optional :: src_basin_mask(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    type(perf_counters_t),    intent(inout), optional :: perf

    integer(i32) :: r_req, r_out, p, q, mu, n2
    integer(i64), allocatable :: idx(:)
    real(dp),     allocatable :: zeta(:,:), phi_pair(:,:), tmp(:,:), t_mat(:,:)

    r_req = max(nmo, min(int(quad%nq, i32), nint(rank_factor * real(nmo, dp), i32)))
    call isdf_build_from_mos(quad%nq, quad%w, nmo, mo_grid, r_req, r_out, idx, zeta, err, &
                             mpi_ctx=mpi_ctx)
    if (.not. err%is_ok()) return
    if (present(rank_used_out)) rank_used_out = r_out

    n2 = nmo * nmo
    allocate(phi_pair(n2, r_out), tmp(n2, r_out), t_mat(r_out, r_out))
    do mu = 1_i32, r_out
      do q = 1_i32, nmo
        do p = 1_i32, nmo
          phi_pair(p + (q - 1_i32) * nmo, mu) = mo_grid(idx(mu), p) * mo_grid(idx(mu), q)
        end do
      end do
    end do

    call dgemm('N', 'N', int(n2), int(r_out), int(n2), 1.0_dp, &
               d2_xc_chem, int(n2), phi_pair, int(n2), 0.0_dp, tmp, int(n2))
    call dgemm('T', 'N', int(r_out), int(r_out), int(n2), 1.0_dp, &
               phi_pair, int(n2), tmp, int(n2), 0.0_dp, t_mat, int(r_out))
    deallocate(phi_pair, tmp)

    call contract_isdf_coulomb(quad, r_out, zeta, t_mat, 1.0_dp, basin_ids, nb, w_mat, err, &
                               backend=backend, eps_fmm=eps_fmm, kern_in=kern_in, &
                               tree_in=tree_in, slot_of_pt_in=slot_of_pt_in, &
                               src_basin_mask=src_basin_mask, max_batch_nd=max_batch_nd, &
                               max_mem_mb=max_mem_mb, mpi_ctx=mpi_ctx, perf=perf)
    deallocate(idx, zeta, t_mat)
  end subroutine compute_rdm2_isdf

end module librsbint_isdf
