module librsbint_pbc_exchange
  use librsbint_kinds,         only: dp, i32, i64
  use librsbint_errors,        only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_utils,         only: build_point_slot_map
  use librsbint_lattice,       only: lattice_t, lattice_init, ewald_nuclear_repulsion
  use librsbint_basis,         only: gaussian_basis_t
  use librsbint_orbitals,      only: electronic_state_t, REPR_GRID
  use librsbint_periodic_grid, only: periodic_grid_eval_bloch_batch
  use librsbint_periodic_gto,  only: eval_pbc_gto_bloch_all_k_batch
  use librsbint_adaptive,      only: quadrature_t
  use librsbint_ewald_coulomb, only: compute_ewald_q_matrix_z
  use librsbint_mpi_context,   only: mpi_context_t
  implicit none
  private

  integer(i32), parameter, public :: EXXDIV_NONE  = 0_i32
  integer(i32), parameter, public :: EXXDIV_EWALD = 1_i32
  real(dp),     parameter         :: OCC_CUTOFF   = 1.0e-12_dp

  public :: compute_pbc_hf_exchange_matrix

contains

  ! Periodic exact HF/KS exchange matrix X_AB^PBC for Bloch states (periodic GTOs or FFTed PW grids).
  ! Supports exxdiv = EXXDIV_NONE (G!=0 only) and EXXDIV_EWALD (PySCF-PBC Madelung shift xi_M / Nk).
  subroutine compute_pbc_hf_exchange_matrix(quad, basis, state, basin_ids, nb, x_pbc, err, &
                                            exxdiv, eta_in, mpi_ctx, slot_of_pt_in)
    type(quadrature_t),       intent(in)    :: quad
    type(gaussian_basis_t),   intent(in)    :: basis
    type(electronic_state_t), intent(in)    :: state
    integer(i64),             intent(in)    :: basin_ids(:)
    integer(i32),             intent(in)    :: nb
    real(dp),                 intent(out)   :: x_pbc(nb, nb)
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in), optional :: exxdiv
    real(dp),                 intent(in), optional :: eta_in
    type(mpi_context_t),      intent(in), optional :: mpi_ctx
    integer(i32),             intent(in), optional :: slot_of_pt_in(:)

    integer(i32) :: exx_mode, nspin, spin, nk, ik, jk, max_occ, n_o, i, j, m1, m2, n_modes, im
    integer(i32) :: ic, npts_c, istat, a, b
    integer(i64) :: q0, q1, q
    real(dp)     :: spin_fac, q_vec(3), xi_m, vnn_dum, dummy_z(1), dummy_r(3, 1), occ_v
    logical      :: is_grid_bloch
    integer(i32), allocatable :: slot_of_pt(:), n_occ_k(:), occ_idx_k(:,:)
    real(dp),     allocatable :: occ_val_k(:,:), kpts_c(:,:), kw(:), mode_wts(:), x_pos(:,:)
    complex(dp),  allocatable :: psi_all(:,:,:), modes_z(:,:), s_diag(:,:,:)

    x_pbc    = 0.0_dp
    exx_mode = EXXDIV_EWALD; if (present(exxdiv)) exx_mode = exxdiv
    if (nb <= 0_i32 .or. quad%nq <= 0_i64) then
      call err%clear(); return
    end if

    is_grid_bloch = (state%repr_kind == REPR_GRID .and. associated(state%pgrid))
    if (is_grid_bloch) then
      if (.not. state%pgrid%has_bloch) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Periodic grid state has no Bloch orbitals for exchange")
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
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Periodic Bloch MOs required for compute_pbc_hf_exchange_matrix")
      return
    end if

    allocate(slot_of_pt(quad%nq), x_pos(nb, nb))
    if (present(slot_of_pt_in)) then
      slot_of_pt = slot_of_pt_in(1:quad%nq)
    else
      call build_point_slot_map(quad%nq, quad%basin_id, quad%status, nb, basin_ids, slot_of_pt)
    end if

    ! Exact BvK-supercell Madelung constant xi_M (< 0) matching PySCF-PBC madelung(cell, kpts)
    xi_m = 0.0_dp
    if (exx_mode == EXXDIV_EWALD) then
      block
        type(lattice_t) :: lat_bvk
        real(dp) :: a_bvk(3, 3), kf(3), k_min_step(3), dk
        integer(i32) :: ax, nmesh(3)
        ! Infer BvK supercell mesh [nk1, nk2, nk3] from smallest non-zero fractional k-spacing
        nmesh = 1_i32
        if (nk > 1_i32) then
          k_min_step = 1.0_dp
          do ik = 1_i32, nk
            kf = matmul(transpose(quad%lattice%a), kpts_c(:, ik)) / (2.0_dp * 3.14159265358979323846_dp)
            do ax = 1_i32, 3_i32
              dk = abs(kf(ax) - nint(kf(ax)))
              if (dk > 1.0e-5_dp .and. dk < k_min_step(ax)) k_min_step(ax) = dk
            end do
          end do
          do ax = 1_i32, 3_i32
            if (quad%lattice%pbc(ax) .and. k_min_step(ax) < 0.99_dp) then
              nmesh(ax) = max(1_i32, nint(1.0_dp / k_min_step(ax), i32))
            end if
          end do
        end if
        do ax = 1_i32, 3_i32
          a_bvk(:, ax) = real(nmesh(ax), dp) * quad%lattice%a(:, ax)
        end do
        call lattice_init(a_bvk, quad%lattice%pbc, lat_bvk, err)
        if (.not. err%is_ok()) then; deallocate(kpts_c, kw, slot_of_pt, x_pos); return; end if
        dummy_z = 1.0_dp; dummy_r = 0.0_dp
        call ewald_nuclear_repulsion(lat_bvk, 1_i32, dummy_z, dummy_r, vnn_dum, err, madelung_out=xi_m)
        if (.not. err%is_ok()) then; deallocate(kpts_c, kw, slot_of_pt, x_pos); return; end if
      end block
    end if

    nspin    = merge(1_i32, 2_i32, state%is_restricted)
    spin_fac = merge(2.0_dp, 1.0_dp, state%is_restricted)
    x_pos    = 0.0_dp

    do spin = 1_i32, nspin
      allocate(n_occ_k(nk))
      n_occ_k = 0_i32; max_occ = 0_i32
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
      if (max_occ <= 0_i32) then; deallocate(n_occ_k); cycle; end if

      allocate(occ_idx_k(max_occ, nk), occ_val_k(max_occ, nk), &
               psi_all(quad%nq, max_occ, nk), stat=istat)
      if (istat /= 0) then
        deallocate(n_occ_k, kpts_c, kw, slot_of_pt, x_pos)
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate periodic exchange orbital buffer")
        return
      end if
      occ_idx_k = 0_i32; occ_val_k = 0.0_dp; psi_all = (0.0_dp, 0.0_dp)

      do ik = 1_i32, nk
        n_o = 0_i32
        if (is_grid_bloch) then
          if (spin == 2_i32 .and. allocated(state%pgrid%occ_b)) then
            do i = 1_i32, state%pgrid%nband_b
              occ_v = state%pgrid%occ_b(i, ik)
              if (occ_v > OCC_CUTOFF) then
                n_o = n_o + 1_i32; occ_idx_k(n_o, ik) = i; occ_val_k(n_o, ik) = occ_v
              end if
            end do
          else
            do i = 1_i32, state%pgrid%nband_a
              occ_v = state%pgrid%occ_a(i, ik)
              if (occ_v > OCC_CUTOFF) then
                n_o = n_o + 1_i32; occ_idx_k(n_o, ik) = i; occ_val_k(n_o, ik) = occ_v
              end if
            end do
          end if
        else
          do i = 1_i32, state%nmo
            occ_v = merge(state%mo_occ_k_beta(i, ik), state%mo_occ_k_alpha(i, ik), &
                          spin == 2_i32 .and. .not. state%is_restricted)
            if (occ_v > OCC_CUTOFF) then
              n_o = n_o + 1_i32; occ_idx_k(n_o, ik) = i; occ_val_k(n_o, ik) = occ_v
            end if
          end do
        end if
      end do

      ! Evaluate all occupied Bloch orbitals on the quadrature cloud in OpenMP parallel
      !$omp parallel default(none) shared(quad, basis, state, is_grid_bloch, spin, nk, n_occ_k, occ_idx_k, psi_all) &
      !$omp private(ic, q0, q1, npts_c, ik, n_o, i)
      !$omp do schedule(dynamic, 4)
      do ic = 1_i32, quad%ncells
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
                psi_all(q0:q1, i, ik) = ptmp(1:npts_c, occ_idx_k(i, ik))
              end do
            end do
            deallocate(ptmp)
          end block
        else
          call eval_pbc_gto_bloch_all_k_batch(basis, state, spin, quad%x(:, q0:q1), &
                                              n_occ_k, occ_idx_k, psi_all(q0:q1, :, :))
        end if
      end do
      !$omp end do
      !$omp end parallel

      ! Pairwise (ik, jk) Ewald solves at momentum transfer q = k_jk - k_ik
      do ik = 1_i32, nk
        m1 = n_occ_k(ik); if (m1 <= 0_i32) cycle
        do jk = ik, nk
          m2 = n_occ_k(jk); if (m2 <= 0_i32) cycle
          q_vec   = kpts_c(:, jk) - kpts_c(:, ik)
          n_modes = m1 * m2
          allocate(modes_z(quad%nq, n_modes), mode_wts(n_modes))
          im = 0_i32
          do i = 1_i32, m1
            do j = 1_i32, m2
              im = im + 1_i32
              modes_z(:, im) = conjg(psi_all(:, i, ik)) * psi_all(:, j, jk)
              mode_wts(im)   = spin_fac * kw(ik) * kw(jk) * occ_val_k(i, ik) * occ_val_k(j, jk) * &
                               merge(1.0_dp, 2.0_dp, ik == jk)
            end do
          end do
          call compute_ewald_q_matrix_z(quad, q_vec, n_modes, modes_z, mode_wts, &
                                        basin_ids, nb, x_pos, err, eta_in=eta_in, &
                                        mpi_ctx=mpi_ctx, slot_of_pt_in=slot_of_pt)
          deallocate(modes_z, mode_wts)
          if (.not. err%is_ok()) then
            deallocate(n_occ_k, occ_idx_k, occ_val_k, psi_all, kpts_c, kw, slot_of_pt, x_pos)
            return
          end if
        end do
      end do

      ! Optional PySCF-PBC Madelung finite-size exchange correction (exxdiv='ewald')
      ! Delta X_AB = +xi_M * spin_fac * sum_k w_k^2 sum_{m,n} f_m f_n Re[S^A_{mn}(k,k) (S^B_{mn}(k,k))^*]
      ! (Note: xi_M < 0, so subtracting from x_pos adds +xi_M to X_AB = -x_pos!)
      if (exx_mode == EXXDIV_EWALD .and. abs(xi_m) > 0.0_dp) then
        allocate(s_diag(max_occ, max_occ, nb))
        do ik = 1_i32, nk
          m1 = n_occ_k(ik); if (m1 <= 0_i32) cycle
          s_diag = (0.0_dp, 0.0_dp)
          do q = 1_i64, quad%nq
            a = slot_of_pt(q)
            if (a <= 0_i32 .or. a > nb) cycle
            do j = 1_i32, m1
              do i = 1_i32, m1
                s_diag(i, j, a) = s_diag(i, j, a) + quad%w(q) * conjg(psi_all(q, i, ik)) * psi_all(q, j, ik)
              end do
            end do
          end do
          do b = 1_i32, nb
            do a = 1_i32, nb
              do j = 1_i32, m1
                do i = 1_i32, m1
                  x_pos(a, b) = x_pos(a, b) - xi_m * spin_fac * kw(ik) * &
                                occ_val_k(i, ik) * occ_val_k(j, ik) * &
                                real(s_diag(i, j, a) * conjg(s_diag(i, j, b)), dp)
                end do
              end do
            end do
          end do
        end do
        deallocate(s_diag)
      end if

      deallocate(n_occ_k, occ_idx_k, occ_val_k, psi_all)
    end do

    x_pbc = -x_pos
    deallocate(kpts_c, kw, slot_of_pt, x_pos)
    call err%clear()
  end subroutine compute_pbc_hf_exchange_matrix

end module librsbint_pbc_exchange
