module librsbint_bloch_overlaps
  use librsbint_kinds,         only: dp, i32, i64
  use librsbint_errors,        only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_utils,         only: zherk, zgemm, build_point_slot_map
  use librsbint_lattice,       only: lattice_t, lattice_shell_translations
  use librsbint_basis,         only: gaussian_basis_t
  use librsbint_orbitals,      only: electronic_state_t, REPR_GRID
  use librsbint_periodic_grid, only: periodic_grid_eval_bloch_batch
  use librsbint_periodic_gto,  only: eval_pbc_gto_bloch_all_k_batch
  use librsbint_adaptive,      only: quadrature_t
  use librsbint_omp_utils,     only: omp_max_threads_safe, omp_thread_num_safe, omp_in_parallel_safe
  use librsbint_mpi_context,   only: mpi_context_t, mpi_allreduce_sum_2d_z
  implicit none
  private

  real(dp), parameter :: OCC_CUTOFF = 1.0e-12_dp

  public :: compute_bloch_delocalization

contains

  ! Compute exact periodic localization indices lambda(A) and lattice-resolved delocalization
  ! indices delta(A_0, B_T) for all periodic lattice translations |T| <= r_max:
  !   S^A_{m k, n k2} = int_{Omega_A} psi_{m k}^*(r) psi_{n k2}(r) dr   (single BLAS-3 ZHERK!)
  !   delta(A_0, B_T) = 2 sum_sigma sum_{k,k2} w_k w_{k2} Re[ e^{i(k-k2).T} Tr(S^A(k,k2) S^B(k,k2)^H) ]
  ! Supports both Periodic GTO Bloch states and FFTed Plane-Wave Bloch B-spline states.
  ! Fully hybrid MPI (cell-strided) + OpenMP (cell-dynamic) + BLAS-3 (ZHERK/ZGEMM) parallel!
  subroutine compute_bloch_delocalization(quad, basis, state, basin_ids, nb, r_max, &
                                          loc_idx, n_t, t_int, t_cart, deloc_t, err, &
                                          mpi_ctx, slot_of_pt_in)
    type(quadrature_t),       intent(in)    :: quad
    type(gaussian_basis_t),   intent(in)    :: basis
    type(electronic_state_t), intent(in)    :: state
    integer(i64),             intent(in)    :: basin_ids(:)
    integer(i32),             intent(in)    :: nb
    real(dp),                 intent(in)    :: r_max
    real(dp),                 intent(out)   :: loc_idx(nb)
    integer(i32),             intent(out)   :: n_t
    integer(i32), allocatable, intent(out)  :: t_int(:,:)        ! (3, n_t), T=0 at index 1
    real(dp),     allocatable, intent(out)  :: t_cart(:,:)       ! (3, n_t)
    real(dp),     allocatable, intent(out)  :: deloc_t(:,:,:)    ! (nb, nb, n_t)
    type(error_t),            intent(inout) :: err
    type(mpi_context_t),      intent(in), optional :: mpi_ctx
    integer(i32),             intent(in), optional :: slot_of_pt_in(:)

    integer(i32) :: nspin, spin, nk, ik, jk, m_tot, max_occ, n_o, i, j, a, b, it
    integer(i32) :: ic, npts_c, max_npts_c, q_loc, s, b_cnt, nt, tid, rank, nprocs, istat
    integer(i32) :: o1, o2, m1, m2, n_blk
    integer(i64) :: q0, q1
    real(dp)     :: spin_fac, sw, occ_v, ww, dkt, tr_re
    complex(dp)  :: ph_t
    logical      :: is_grid_bloch
    integer(i32), allocatable :: slot_of_pt(:), n_occ_k(:), k_off(:), occ_idx_k(:,:)
    real(dp),     allocatable :: sq_occ_k(:,:), kpts_c(:,:), kw(:)
    complex(dp),  allocatable :: s_ov(:,:,:), s_tl(:,:,:,:), psi_k(:,:,:), phi_flat(:,:), phi_b(:,:)
    complex(dp),  allocatable :: v_mat(:,:), c_ab(:,:), s_flat(:,:)

    loc_idx = 0.0_dp
    if (nb <= 0_i32 .or. quad%nq <= 0_i64) then
      n_t = 1_i32
      allocate(t_int(3, 1), t_cart(3, 1), deloc_t(1, 1, 1))
      t_int = 0_i32; t_cart = 0.0_dp; deloc_t = 0.0_dp
      call err%clear(); return
    end if

    is_grid_bloch = (state%repr_kind == REPR_GRID .and. associated(state%pgrid))
    if (is_grid_bloch) then
      if (.not. state%pgrid%has_bloch) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Periodic grid state has no Bloch orbitals attached")
        return
      end if
      nk = state%pgrid%nk
      allocate(kpts_c(3, nk), kw(nk))
      kpts_c = state%pgrid%kpts_cart
      kw     = state%pgrid%k_weights
    else if (state%is_periodic_k .and. state%has_mo) then
      nk = state%nk
      allocate(kpts_c(3, nk), kw(nk))
      kpts_c = state%kpts_cart
      kw     = state%k_weights
    else
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "State must have periodic Bloch MOs for Bloch delocalization")
      return
    end if

    ! Enumerate unique Born-von Karman (BvK) Wigner-Seitz lattice translations T within r_max
    block
      integer(i32) :: n_t_raw, n_bvk(3), ax, d_n, it_r, it_k, mod_t(3), mod_k(3)
      integer(i32), allocatable :: ti_raw(:,:), ti_keep(:,:)
      real(dp),     allocatable :: tc_raw(:,:), tc_keep(:,:), kf(:,:)
      logical :: is_dup_bvk, all_int
      real(dp) :: val_d, r_eff

      allocate(kf(3, nk))
      do ik = 1_i32, nk
        kf(:, ik) = matmul(transpose(quad%lattice%a), kpts_c(:, ik)) / (2.0_dp * acos(-1.0_dp))
      end do
      n_bvk = 1_i32
      do ax = 1_i32, 3_i32
        if (.not. quad%lattice%pbc(ax)) then
          n_bvk(ax) = 1_i32; cycle
        end if
        n_bvk(ax) = max(1_i32, nk)
        do d_n = 1_i32, max(1_i32, nk)
          all_int = .true.
          do ik = 2_i32, nk
            val_d = real(d_n, dp) * (kf(ax, ik) - kf(ax, 1_i32))
            if (abs(val_d - real(nint(val_d), dp)) > 1.0e-4_dp) then
              all_int = .false.; exit
            end if
          end do
          if (all_int) then
            n_bvk(ax) = d_n; exit
          end if
        end do
      end do
      deallocate(kf)

      r_eff = r_max
      if (r_eff <= 0.0_dp) then
        r_eff = real(n_bvk(1), dp) * sqrt(sum(quad%lattice%a(:,1)**2)) + &
                real(n_bvk(2), dp) * sqrt(sum(quad%lattice%a(:,2)**2)) + &
                real(n_bvk(3), dp) * sqrt(sum(quad%lattice%a(:,3)**2))
      end if

      call lattice_shell_translations(quad%lattice, r_eff, n_t_raw, ti_raw, tc_raw, err)
      if (.not. err%is_ok()) then
        deallocate(kpts_c, kw); return
      end if

      allocate(ti_keep(3, n_t_raw), tc_keep(3, n_t_raw))
      n_t = 0_i32
      do it_r = 1_i32, n_t_raw
        do ax = 1_i32, 3_i32
          mod_t(ax) = modulo(ti_raw(ax, it_r), n_bvk(ax))
        end do
        is_dup_bvk = .false.
        do it_k = 1_i32, n_t
          do ax = 1_i32, 3_i32
            mod_k(ax) = modulo(ti_keep(ax, it_k), n_bvk(ax))
          end do
          if (all(mod_t == mod_k)) then
            is_dup_bvk = .true.; exit
          end if
        end do
        if (.not. is_dup_bvk) then
          n_t = n_t + 1_i32
          ti_keep(:, n_t) = ti_raw(:, it_r)
          tc_keep(:, n_t) = tc_raw(:, it_r)
        end if
      end do
      allocate(t_int(3, n_t), t_cart(3, n_t))
      t_int  = ti_keep(:, 1:n_t)
      t_cart = tc_keep(:, 1:n_t)
      deallocate(ti_raw, tc_raw, ti_keep, tc_keep)
    end block

    allocate(deloc_t(max(1_i32, nb), max(1_i32, nb), max(1_i32, n_t)), stat=istat)
    if (istat /= 0) then
      deallocate(kpts_c, kw)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate periodic delocalization tensor")
      return
    end if
    deloc_t = 0.0_dp

    allocate(slot_of_pt(quad%nq))
    if (present(slot_of_pt_in)) then
      slot_of_pt = slot_of_pt_in(1:quad%nq)
    else
      call build_point_slot_map(quad%nq, quad%basin_id, quad%status, nb, basin_ids, slot_of_pt)
    end if

    max_npts_c = 1_i32
    do ic = 1_i32, quad%ncells
      npts_c = int(quad%cell_offsets(ic + 1_i32) - quad%cell_offsets(ic), i32)
      if (npts_c > max_npts_c) max_npts_c = npts_c
    end do

    rank = 0_i32; nprocs = 1_i32
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank = mpi_ctx%rank; nprocs = mpi_ctx%nprocs
      end if
    end if

    nspin    = merge(1_i32, 2_i32, state%is_restricted)
    spin_fac = merge(2.0_dp, 1.0_dp, state%is_restricted)
    nt       = max(1_i32, omp_max_threads_safe())

    do spin = 1_i32, nspin
      ! 1. Collect occupied bands across all k-points into flattened index 1..m_tot
      allocate(n_occ_k(nk), k_off(nk + 1_i32))
      n_occ_k = 0_i32
      max_occ = 0_i32
      do ik = 1_i32, nk
        if (is_grid_bloch) then
          if (spin == 2_i32 .and. allocated(state%pgrid%occ_b)) then
            n_o = count(state%pgrid%occ_b(:, ik) > OCC_CUTOFF)
          else
            n_o = count(state%pgrid%occ_a(:, ik) > OCC_CUTOFF)
          end if
        else
          if (spin == 2_i32 .and. .not. state%is_restricted) then
            n_o = count(state%mo_occ_k_beta(:, ik) > OCC_CUTOFF)
          else
            n_o = count(state%mo_occ_k_alpha(:, ik) > OCC_CUTOFF)
          end if
        end if
        n_occ_k(ik) = n_o
        if (n_o > max_occ) max_occ = n_o
      end do

      k_off(1) = 1_i32
      do ik = 1_i32, nk
        k_off(ik + 1_i32) = k_off(ik) + n_occ_k(ik)
      end do
      m_tot = k_off(nk + 1_i32) - 1_i32
      if (m_tot <= 0_i32) then
        deallocate(n_occ_k, k_off); cycle
      end if

      allocate(occ_idx_k(max_occ, nk), sq_occ_k(max_occ, nk))
      occ_idx_k = 0_i32; sq_occ_k = 0.0_dp
      do ik = 1_i32, nk
        n_o = 0_i32
        if (is_grid_bloch) then
          if (spin == 2_i32 .and. allocated(state%pgrid%occ_b)) then
            do i = 1_i32, state%pgrid%nband_b
              occ_v = state%pgrid%occ_b(i, ik)
              if (occ_v > OCC_CUTOFF) then
                n_o = n_o + 1_i32; occ_idx_k(n_o, ik) = i; sq_occ_k(n_o, ik) = sqrt(occ_v)
              end if
            end do
          else
            do i = 1_i32, state%pgrid%nband_a
              occ_v = state%pgrid%occ_a(i, ik)
              if (occ_v > OCC_CUTOFF) then
                n_o = n_o + 1_i32; occ_idx_k(n_o, ik) = i; sq_occ_k(n_o, ik) = sqrt(occ_v)
              end if
            end do
          end if
        else
          do i = 1_i32, state%nmo
            if (spin == 2_i32 .and. .not. state%is_restricted) then
              occ_v = state%mo_occ_k_beta(i, ik)
            else
              occ_v = state%mo_occ_k_alpha(i, ik)
            end if
            if (occ_v > OCC_CUTOFF) then
              n_o = n_o + 1_i32; occ_idx_k(n_o, ik) = i; sq_occ_k(n_o, ik) = sqrt(occ_v)
            end if
          end do
        end if
      end do

      ! 2. Hybrid MPI + OpenMP cell pass: accumulate S^A(m_tot, m_tot) via BLAS-3 ZHERK
      allocate(s_ov(m_tot, m_tot, nb), s_tl(m_tot, m_tot, nb, nt), stat=istat)
      if (istat /= 0) then
        deallocate(n_occ_k, k_off, occ_idx_k, sq_occ_k, kpts_c, kw, slot_of_pt)
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate Bloch basin overlap workspace")
        return
      end if
      s_ov = (0.0_dp, 0.0_dp)
      s_tl = (0.0_dp, 0.0_dp)

      !$omp parallel default(none) &
      !$omp shared(quad, basis, state, is_grid_bloch, spin, nk, m_tot, max_occ, n_occ_k, k_off, &
      !$omp        occ_idx_k, sq_occ_k, slot_of_pt, nb, rank, nprocs, max_npts_c, s_tl) &
      !$omp private(tid, ic, q0, q1, npts_c, psi_k, phi_flat, phi_b, ik, n_o, i, q_loc, s, sw, b_cnt)
      tid = omp_thread_num_safe() + 1_i32
      allocate(psi_k(max_npts_c, max(1_i32, max_occ), nk), &
               phi_flat(max_npts_c, m_tot), phi_b(max_npts_c, m_tot))

      !$omp do schedule(dynamic, 4)
      do ic = rank + 1_i32, quad%ncells, nprocs
        q0 = quad%cell_offsets(ic); q1 = quad%cell_offsets(ic + 1_i32) - 1_i64
        npts_c = int(q1 - q0 + 1_i64, i32)
        if (npts_c <= 0_i32) cycle

        if (is_grid_bloch) then
          block
            complex(dp), allocatable :: ptmp(:,:)
            integer(i32) :: nband_raw
            nband_raw = merge(state%pgrid%nband_b, state%pgrid%nband_a, &
                              spin == 2_i32 .and. allocated(state%pgrid%u_bspl_b))
            allocate(ptmp(npts_c, max(1_i32, nband_raw)))
            do ik = 1_i32, nk
              n_o = n_occ_k(ik)
              if (n_o <= 0_i32) cycle
              call periodic_grid_eval_bloch_batch(state%pgrid, spin, ik, quad%x(:, q0:q1), ptmp)
              do i = 1_i32, n_o
                psi_k(1:npts_c, i, ik) = ptmp(1:npts_c, occ_idx_k(i, ik))
              end do
            end do
            deallocate(ptmp)
          end block
        else
          call eval_pbc_gto_bloch_all_k_batch(basis, state, spin, quad%x(:, q0:q1), &
                                              n_occ_k, occ_idx_k, psi_k(1:npts_c, :, :))
        end if

        ! Weight by sqrt(w_q * occ_{n,k}) into contiguous phi_flat(1:npts_c, 1:m_tot)
        do ik = 1_i32, nk
          n_o = n_occ_k(ik)
          do i = 1_i32, n_o
            do q_loc = 1_i32, npts_c
              sw = sqrt(max(0.0_dp, quad%w(q0 + int(q_loc - 1_i32, i64)))) * sq_occ_k(i, ik)
              phi_flat(q_loc, k_off(ik) + i - 1_i32) = sw * psi_k(q_loc, i, ik)
            end do
          end do
        end do

        ! Accumulate per-basin upper-triangular Hermitian overlap via BLAS-3 ZHERK
        do s = 1_i32, nb
          b_cnt = 0_i32
          do q_loc = 1_i32, npts_c
            if (slot_of_pt(q0 + int(q_loc - 1_i32, i64)) == s) then
              b_cnt = b_cnt + 1_i32
              phi_b(b_cnt, 1:m_tot) = phi_flat(q_loc, 1:m_tot)
            end if
          end do
          if (b_cnt > 0_i32) then
            if (omp_in_parallel_safe() .or. m_tot <= 16_i32) then
              s_tl(1:m_tot, 1:m_tot, s, tid) = s_tl(1:m_tot, 1:m_tot, s, tid) + &
                matmul(conjg(transpose(phi_b(1:b_cnt, 1:m_tot))), phi_b(1:b_cnt, 1:m_tot))
            else
              call zherk('U', 'C', int(m_tot), int(b_cnt), 1.0_dp, &
                         phi_b, int(max_npts_c), 1.0_dp, s_tl(:, :, s, tid), int(m_tot))
            end if
          end if
        end do
      end do
      !$omp end do

      deallocate(psi_k, phi_flat, phi_b)
      !$omp end parallel

      do tid = 1_i32, nt
        s_ov = s_ov + s_tl(:, :, :, tid)
      end do
      deallocate(s_tl)

      ! Fill lower triangle by Hermiticity before MPI reduction
      do s = 1_i32, nb
        do j = 1_i32, m_tot
          do i = j + 1_i32, m_tot
            s_ov(i, j, s) = conjg(s_ov(j, i, s))
          end do
        end do
      end do

      if (present(mpi_ctx)) then
        allocate(s_flat(m_tot * m_tot, nb))
        do s = 1_i32, nb
          s_flat(:, s) = reshape(s_ov(:, :, s), [m_tot * m_tot])
        end do
        call mpi_allreduce_sum_2d_z(mpi_ctx, s_flat, err)
        if (.not. err%is_ok()) then
          deallocate(s_flat, s_ov, n_occ_k, k_off, occ_idx_k, sq_occ_k, kpts_c, kw, slot_of_pt)
          return
        end if
        do s = 1_i32, nb
          s_ov(:, :, s) = reshape(s_flat(:, s), [m_tot, m_tot])
        end do
        deallocate(s_flat)
      end if

      ! 3. Contract (ik, jk) blocks via BLAS-3 ZGEMM -> C_AB(ik, jk) -> lambda(A) and delta(A_0, B_T)!
      allocate(c_ab(nb, nb))
      do ik = 1_i32, nk
        m1 = n_occ_k(ik); if (m1 <= 0_i32) cycle
        o1 = k_off(ik)
        do jk = 1_i32, nk
          m2 = n_occ_k(jk); if (m2 <= 0_i32) cycle
          o2    = k_off(jk)
          n_blk = m1 * m2
          ww    = spin_fac * kw(ik) * kw(jk)

          allocate(v_mat(n_blk, nb))
          do s = 1_i32, nb
            v_mat(:, s) = reshape(s_ov(o1:o1 + m1 - 1_i32, o2:o2 + m2 - 1_i32, s), [n_blk])
          end do
          ! c_ab(A, B) = sum_{m,n} (S^A_{m,n})^* * S^B_{m,n} -> transpose-conjugate matches S^A * (S^B)^*
          ! Specifically: [V^H * V](B, A) = sum (S^B)^* S^A = Tr(S^A (S^B)^H)!
          call zgemm('C', 'N', int(nb), int(nb), int(n_blk), (1.0_dp, 0.0_dp), &
                     v_mat, int(n_blk), v_mat, int(n_blk), (0.0_dp, 0.0_dp), c_ab, int(nb))
          deallocate(v_mat)

          ! Localization index (T = 0, A == B)
          do a = 1_i32, nb
            loc_idx(a) = loc_idx(a) + ww * real(c_ab(a, a), dp)
          end do

          ! Lattice-resolved delocalization delta(A_0, B_T) with exact phase e^{i (k_ik - k_jk) . T}
          !$omp parallel do default(none) shared(n_t, t_cart, kpts_c, ik, jk, nb, ww, c_ab, deloc_t) &
          !$omp private(it, dkt, ph_t, a, b, tr_re) schedule(static)
          do it = 1_i32, n_t
            dkt  = dot_product(kpts_c(:, ik) - kpts_c(:, jk), t_cart(:, it))
            ph_t = cmplx(cos(dkt), sin(dkt), dp)
            do b = 1_i32, nb
              do a = 1_i32, nb
                if (it == 1_i32 .and. a == b) cycle
                ! c_ab(b, a) = sum (S^b)^* S^a = Tr(S^a (S^b)^H)
                tr_re = real(ph_t * c_ab(b, a), dp)
                deloc_t(a, b, it) = deloc_t(a, b, it) + 2.0_dp * ww * tr_re
              end do
            end do
          end do
          !$omp end parallel do
        end do
      end do
      deallocate(c_ab, s_ov, n_occ_k, k_off, occ_idx_k, sq_occ_k)
    end do

    deallocate(kpts_c, kw, slot_of_pt)
    call err%clear()
  end subroutine compute_bloch_delocalization

end module librsbint_bloch_overlaps
