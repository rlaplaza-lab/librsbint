module librsbint_c_api_pbc
  use, intrinsic :: iso_c_binding
  use librsbint_kinds,          only: dp, i32, i64
  use librsbint_errors,         only: error_t, LIBRSBINT_OK, LIBRSBINT_ERR_INVALID_ARG, &
                                      LIBRSBINT_ERR_ALLOC, clear_last_error
  use librsbint_handles,        only: HANDLE_KIND_SYSTEM, HANDLE_KIND_BASIS, HANDLE_KIND_STATE, &
                                      HANDLE_KIND_PARTITION, HANDLE_KIND_PERIODIC_GRID, &
                                      handle_register, handle_lookup
  use librsbint_lattice,        only: lattice_t, lattice_init, lattice_wrap_cart, lattice_mic_vec, &
                                      ewald_nuclear_repulsion
  use librsbint_periodic_grid,  only: periodic_grid_t, periodic_grid_init, &
                                      periodic_grid_set_tau, periodic_grid_set_bloch
  use librsbint_basis,          only: gaussian_basis_t, basis_set_lattice
  use librsbint_orbitals,       only: electronic_state_t, state_build_bloch, &
                                      state_build_from_grid, state_build_realspace_dm_dt
  use librsbint_field_api,      only: field_t, field_make_periodic_grid
  use librsbint_partition,      only: partition_t, PART_KIND_QTAIM
  use librsbint_attractors,     only: partition_from_field
  use librsbint_adaptive,       only: quadrature_t
  use librsbint_yt_grid,        only: yt_results_t, yt_partition_and_integrate
  use librsbint_ewald_coulomb,  only: compute_ewald_coulomb_and_ven
  use librsbint_bloch_overlaps, only: compute_bloch_delocalization
  use librsbint_pbc_exchange,   only: compute_pbc_hf_exchange_matrix
  use librsbint_libxc_adapter,  only: xc_functional_t, xc_functional_init, xc_functional_destroy
  use librsbint_ks_energy,      only: integrate_semilocal_xc
  use librsbint_c_api_state,    only: COINCIDENT_NUC_R2_TOL, system_t, global_mpi_ctx, &
                                      fail_rc, system_compute_vnn, state_dtor, system_dtor, &
                                      partition_dtor, periodic_grid_dtor, lookup_qbs_handles, &
                                      collect_unique_basins, eval_rho_tot_omp
  implicit none
  private

  public :: c_create_system_pbc, c_basis_set_lattice, c_create_state_bloch, &
            c_create_periodic_grid, c_periodic_grid_set_tau, c_periodic_grid_set_bloch, &
            c_create_state_from_grid, c_create_partition_grid, c_yt_integrate_grid, &
            c_bloch_delocalization, c_pbc_ewald_coulomb, c_pbc_hf_exchange, c_pbc_semilocal_xc

contains

  integer(c_int32_t) function c_create_system_pbc(natom, z_ptr, q_ptr, coords_ptr, &
      lattice_ptr, pbc_ptr, net_charge, spin_mult, out_handle) &
      bind(C, name="librsbint_create_system_pbc") result(rc)
    integer(c_int32_t), value, intent(in) :: natom, spin_mult
    type(c_ptr),        value, intent(in) :: z_ptr, q_ptr, coords_ptr, lattice_ptr, pbc_ptr
    real(c_double),     value, intent(in) :: net_charge
    integer(c_int64_t),        intent(out) :: out_handle

    integer(c_int32_t), pointer :: z_c(:), pbc_c(:)
    real(c_double),     pointer :: q_c(:), xyz_c(:,:), lat_c(:,:)
    type(system_t),     pointer :: sys
    type(error_t) :: err
    real(dp) :: dr(3)
    integer(i32) :: i, j, na, istat
    logical :: pbc_f(3)

    call clear_last_error()
    out_handle = 0_c_int64_t
    if (natom <= 0_c_int32_t .or. spin_mult < 1_c_int32_t .or. &
        .not. c_associated(z_ptr) .or. .not. c_associated(q_ptr) .or. &
        .not. c_associated(coords_ptr) .or. .not. c_associated(lattice_ptr) .or. &
        .not. c_associated(pbc_ptr)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid arguments to librsbint_create_system_pbc")
      rc = fail_rc(err); return
    end if

    na = int(natom, i32)
    call c_f_pointer(z_ptr,       z_c,   [int(na)])
    call c_f_pointer(q_ptr,       q_c,   [int(na)])
    call c_f_pointer(coords_ptr,  xyz_c, [3, int(na)])
    call c_f_pointer(lattice_ptr, lat_c, [3, 3])
    call c_f_pointer(pbc_ptr,     pbc_c, [3])

    allocate(sys, stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate periodic system_t")
      rc = fail_rc(err); return
    end if

    pbc_f = (pbc_c /= 0_c_int32_t)
    call lattice_init(real(lat_c, dp), pbc_f, sys%lattice, err)
    if (.not. err%is_ok()) then
      deallocate(sys); rc = fail_rc(err); return
    end if

    sys%natom      = na
    sys%net_charge = real(net_charge, dp)
    sys%spin_mult  = int(spin_mult, i32)
    allocate(sys%atomic_numbers(na), sys%nuclear_charges(na), sys%coords(3, na), &
             sys%v_nn_pair(na, na), stat=istat)
    if (istat /= 0) then
      deallocate(sys)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate periodic system arrays")
      rc = fail_rc(err); return
    end if
    sys%atomic_numbers  = int(z_c, i32)
    sys%nuclear_charges = real(q_c, dp)
    sys%v_nn_pair       = 0.0_dp
    if (any(sys%atomic_numbers < 0_i32) .or. any(sys%nuclear_charges < 0.0_dp)) then
      deallocate(sys)
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Atomic numbers and nuclear charges must be non-negative")
      rc = fail_rc(err); return
    end if
    do i = 1_i32, na
      sys%coords(:, i) = lattice_wrap_cart(sys%lattice, real(xyz_c(:, i), dp))
    end do

    do i = 1_i32, na - 1_i32
      do j = i + 1_i32, na
        call lattice_mic_vec(sys%lattice, sys%coords(:, i), sys%coords(:, j), dr)
        if (dot_product(dr, dr) < COINCIDENT_NUC_R2_TOL) then
          deallocate(sys)
          call err%set(LIBRSBINT_ERR_INVALID_ARG, "Coincident periodic nuclei detected")
          rc = fail_rc(err); return
        end if
      end do
    end do

    if (sys%lattice%pbc_dim == 3_i32 .or. sys%lattice%pbc_dim == 2_i32) then
      call ewald_nuclear_repulsion(sys%lattice, na, sys%nuclear_charges, sys%coords, sys%v_nn, err, &
                                   v_nn_pair=sys%v_nn_pair)
      if (.not. err%is_ok()) then
        deallocate(sys); rc = fail_rc(err); return
      end if
    else
      sys%v_nn = system_compute_vnn(na, sys%nuclear_charges, sys%coords)
      do i = 1_i32, na - 1_i32
        do j = i + 1_i32, na
          dr = sys%coords(:, j) - sys%coords(:, i)
          sys%v_nn_pair(i, j) = sys%nuclear_charges(i) * sys%nuclear_charges(j) / &
                                sqrt(dot_product(dr, dr))
          sys%v_nn_pair(j, i) = sys%v_nn_pair(i, j)
        end do
      end do
    end if

    call handle_register(c_loc(sys), HANDLE_KIND_SYSTEM, system_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(sys); rc = fail_rc(err); return
    end if
    rc = LIBRSBINT_OK
  end function c_create_system_pbc

  integer(c_int32_t) function c_basis_set_lattice(basis_handle, sys_handle, r_cut_override) &
      bind(C, name="librsbint_basis_set_lattice") result(rc)
    integer(c_int64_t), value, intent(in) :: basis_handle, sys_handle
    real(c_double),     value, intent(in) :: r_cut_override
    type(c_ptr) :: bp, sp
    type(gaussian_basis_t), pointer :: bas
    type(system_t),         pointer :: sys
    type(error_t) :: err

    call clear_last_error()
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS,  bp, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call handle_lookup(int(sys_handle,   i64), HANDLE_KIND_SYSTEM, sp, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(bp, bas)
    call c_f_pointer(sp, sys)

    if (r_cut_override > 0.0_c_double) then
      call basis_set_lattice(bas, sys%lattice, err, r_cut_override=real(r_cut_override, dp))
    else
      call basis_set_lattice(bas, sys%lattice, err)
    end if
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    rc = LIBRSBINT_OK
  end function c_basis_set_lattice

  integer(c_int32_t) function c_create_state_bloch(basis_handle, nao, nk, kpts_ptr, kw_ptr, &
      ov_re_ptr, ov_im_ptr, dma_re_ptr, dma_im_ptr, dmb_re_ptr, dmb_im_ptr, &
      n_alpha, n_beta, is_restricted, nmo, moa_re_ptr, moa_im_ptr, occa_ptr, &
      mob_re_ptr, mob_im_ptr, occb_ptr, tol_norm, out_handle) &
      bind(C, name="librsbint_create_state_bloch") result(rc)
    integer(c_int64_t), value, intent(in) :: basis_handle
    integer(c_int32_t), value, intent(in) :: nao, nk, is_restricted, nmo
    real(c_double),     value, intent(in) :: n_alpha, n_beta, tol_norm
    type(c_ptr),        value, intent(in) :: kpts_ptr, kw_ptr, ov_re_ptr, ov_im_ptr
    type(c_ptr),        value, intent(in) :: dma_re_ptr, dma_im_ptr, dmb_re_ptr, dmb_im_ptr
    type(c_ptr),        value, intent(in) :: moa_re_ptr, moa_im_ptr, occa_ptr
    type(c_ptr),        value, intent(in) :: mob_re_ptr, mob_im_ptr, occb_ptr
    integer(c_int64_t),        intent(out) :: out_handle

    type(c_ptr) :: bp
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    real(c_double), pointer :: kp_c(:,:), kw_c(:), ovr(:,:,:), ovi(:,:,:)
    real(c_double), pointer :: dar(:,:,:), dai(:,:,:), dbr(:,:,:), dbi(:,:,:)
    real(c_double), pointer :: mar(:,:,:), mai(:,:,:), oa(:,:), mbr(:,:,:), mbi(:,:,:), ob(:,:)
    complex(dp), allocatable :: ov_k(:,:,:), dma_k(:,:,:), dmb_k(:,:,:), moa_k(:,:,:), mob_k(:,:,:)
    type(error_t) :: err
    integer(i32) :: na, nkf, nm, ik, i, j, istat

    call clear_last_error()
    out_handle = 0_c_int64_t
    if (nao <= 0_c_int32_t .or. nk <= 0_c_int32_t .or. .not. c_associated(kpts_ptr) .or. &
        .not. c_associated(kw_ptr) .or. .not. c_associated(ov_re_ptr) .or. &
        .not. c_associated(ov_im_ptr) .or. .not. c_associated(dma_re_ptr) .or. &
        .not. c_associated(dma_im_ptr) .or. .not. c_associated(dmb_re_ptr) .or. &
        .not. c_associated(dmb_im_ptr)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid arguments to librsbint_create_state_bloch")
      rc = fail_rc(err); return
    end if

    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS, bp, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(bp, bas)

    na  = int(nao, i32)
    nkf = int(nk, i32)
    call c_f_pointer(kpts_ptr,   kp_c, [3, int(nkf)])
    call c_f_pointer(kw_ptr,     kw_c, [int(nkf)])
    call c_f_pointer(ov_re_ptr,  ovr,  [int(na), int(na), int(nkf)])
    call c_f_pointer(ov_im_ptr,  ovi,  [int(na), int(na), int(nkf)])
    call c_f_pointer(dma_re_ptr, dar,  [int(na), int(na), int(nkf)])
    call c_f_pointer(dma_im_ptr, dai,  [int(na), int(na), int(nkf)])
    call c_f_pointer(dmb_re_ptr, dbr,  [int(na), int(na), int(nkf)])
    call c_f_pointer(dmb_im_ptr, dbi,  [int(na), int(na), int(nkf)])

    allocate(st, ov_k(na, na, nkf), dma_k(na, na, nkf), dmb_k(na, na, nkf), stat=istat)
    if (istat /= 0) then
      if (associated(st)) deallocate(st)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate Bloch state buffers")
      rc = fail_rc(err); return
    end if

    ! C-order (nk, nao, nao) maps to F-order (nao, nao, nk) with matrix transpose (j, i, k)
    do ik = 1_i32, nkf
      do j = 1_i32, na
        do i = 1_i32, na
          ov_k(i, j, ik)  = cmplx(real(ovr(j, i, ik), dp), real(ovi(j, i, ik), dp), dp)
          dma_k(i, j, ik) = cmplx(real(dar(j, i, ik), dp), real(dai(j, i, ik), dp), dp)
          dmb_k(i, j, ik) = cmplx(real(dbr(j, i, ik), dp), real(dbi(j, i, ik), dp), dp)
        end do
      end do
    end do

    nm = int(nmo, i32)
    if (nm > 0_i32 .and. c_associated(moa_re_ptr) .and. c_associated(moa_im_ptr) .and. &
        c_associated(occa_ptr)) then
      call c_f_pointer(moa_re_ptr, mar, [int(na), int(nm), int(nkf)])
      call c_f_pointer(moa_im_ptr, mai, [int(na), int(nm), int(nkf)])
      call c_f_pointer(occa_ptr,   oa,  [int(nm), int(nkf)])
      allocate(moa_k(na, nm, nkf))
      moa_k = cmplx(real(mar, dp), real(mai, dp), dp)
      if (c_associated(mob_re_ptr) .and. c_associated(mob_im_ptr) .and. c_associated(occb_ptr)) then
        call c_f_pointer(mob_re_ptr, mbr, [int(na), int(nm), int(nkf)])
        call c_f_pointer(mob_im_ptr, mbi, [int(na), int(nm), int(nkf)])
        call c_f_pointer(occb_ptr,   ob,  [int(nm), int(nkf)])
        allocate(mob_k(na, nm, nkf))
        mob_k = cmplx(real(mbr, dp), real(mbi, dp), dp)
        call state_build_bloch(na, nkf, real(kp_c, dp), real(kw_c, dp), ov_k, dma_k, dmb_k, &
                               real(n_alpha, dp), real(n_beta, dp), (is_restricted /= 0_c_int32_t), &
                               st, err, nmo=nm, mo_k_alpha=moa_k, mo_occ_k_alpha=real(oa, dp), &
                               mo_k_beta=mob_k, mo_occ_k_beta=real(ob, dp), tol_norm=real(tol_norm, dp))
        deallocate(mob_k)
      else
        call state_build_bloch(na, nkf, real(kp_c, dp), real(kw_c, dp), ov_k, dma_k, dmb_k, &
                               real(n_alpha, dp), real(n_beta, dp), (is_restricted /= 0_c_int32_t), &
                               st, err, nmo=nm, mo_k_alpha=moa_k, mo_occ_k_alpha=real(oa, dp), &
                               tol_norm=real(tol_norm, dp))
      end if
      deallocate(moa_k)
    else
      call state_build_bloch(na, nkf, real(kp_c, dp), real(kw_c, dp), ov_k, dma_k, dmb_k, &
                             real(n_alpha, dp), real(n_beta, dp), (is_restricted /= 0_c_int32_t), &
                             st, err, tol_norm=real(tol_norm, dp))
    end if
    deallocate(ov_k, dma_k, dmb_k)
    if (.not. err%is_ok()) then
      deallocate(st); rc = fail_rc(err); return
    end if

    if (bas%is_periodic .and. bas%n_trans > 0_i32) then
      call state_build_realspace_dm_dt(st, bas%lattice, bas%n_trans, bas%trans_int, err)
      if (.not. err%is_ok()) then
        deallocate(st); rc = fail_rc(err); return
      end if
    end if

    call handle_register(c_loc(st), HANDLE_KIND_STATE, state_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(st); rc = fail_rc(err); return
    end if
    rc = LIBRSBINT_OK
  end function c_create_state_bloch

  integer(c_int32_t) function c_create_periodic_grid(sys_handle, nx, ny, nz, val_a_ptr, &
      val_b_ptr, out_handle) bind(C, name="librsbint_create_periodic_grid") result(rc)
    integer(c_int64_t), value, intent(in) :: sys_handle
    integer(c_int32_t), value, intent(in) :: nx, ny, nz
    type(c_ptr),        value, intent(in) :: val_a_ptr, val_b_ptr
    integer(c_int64_t),        intent(out) :: out_handle

    type(c_ptr) :: sp
    type(system_t),        pointer :: sys
    type(periodic_grid_t), pointer :: grid
    real(c_double),        pointer :: va(:,:,:), vb(:,:,:)
    type(error_t) :: err
    integer :: istat

    call clear_last_error()
    out_handle = 0_c_int64_t
    if (.not. c_associated(val_a_ptr) .or. nx < 3_c_int32_t .or. ny < 3_c_int32_t .or. nz < 3_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid arguments to librsbint_create_periodic_grid")
      rc = fail_rc(err); return
    end if
    call handle_lookup(int(sys_handle, i64), HANDLE_KIND_SYSTEM, sp, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(sp, sys)
    call c_f_pointer(val_a_ptr, va, [int(nx), int(ny), int(nz)])

    allocate(grid, stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate periodic_grid_t")
      rc = fail_rc(err); return
    end if

    if (c_associated(val_b_ptr)) then
      call c_f_pointer(val_b_ptr, vb, [int(nx), int(ny), int(nz)])
      call periodic_grid_init(sys%lattice, int(nx, i32), int(ny, i32), int(nz, i32), &
                              real(va, dp), grid, err, val_b=real(vb, dp))
    else
      call periodic_grid_init(sys%lattice, int(nx, i32), int(ny, i32), int(nz, i32), &
                              real(va, dp), grid, err)
    end if
    if (.not. err%is_ok()) then
      deallocate(grid); rc = fail_rc(err); return
    end if
    call handle_register(c_loc(grid), HANDLE_KIND_PERIODIC_GRID, periodic_grid_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(grid); rc = fail_rc(err); return
    end if
    rc = LIBRSBINT_OK
  end function c_create_periodic_grid

  integer(c_int32_t) function c_periodic_grid_set_tau(grid_handle, tau_a_ptr, tau_b_ptr) &
      bind(C, name="librsbint_periodic_grid_set_tau") result(rc)
    integer(c_int64_t), value, intent(in) :: grid_handle
    type(c_ptr),        value, intent(in) :: tau_a_ptr, tau_b_ptr
    type(c_ptr) :: gp
    type(periodic_grid_t), pointer :: grid
    real(c_double),        pointer :: ta(:,:,:), tb(:,:,:)
    type(error_t) :: err

    call clear_last_error()
    if (.not. c_associated(tau_a_ptr)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "NULL tau_a in librsbint_periodic_grid_set_tau")
      rc = fail_rc(err); return
    end if
    call handle_lookup(int(grid_handle, i64), HANDLE_KIND_PERIODIC_GRID, gp, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(gp, grid)
    call c_f_pointer(tau_a_ptr, ta, [int(grid%nx), int(grid%ny), int(grid%nz)])
    if (c_associated(tau_b_ptr)) then
      call c_f_pointer(tau_b_ptr, tb, [int(grid%nx), int(grid%ny), int(grid%nz)])
      call periodic_grid_set_tau(grid, real(ta, dp), err, tau_b=real(tb, dp))
    else
      call periodic_grid_set_tau(grid, real(ta, dp), err)
    end if
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    rc = LIBRSBINT_OK
  end function c_periodic_grid_set_tau

  integer(c_int32_t) function c_periodic_grid_set_bloch(grid_handle, unx, uny, unz, nk, nband_a, &
      kpts_ptr, kw_ptr, occ_a_ptr, ua_re_ptr, ua_im_ptr, nband_b, occ_b_ptr, ub_re_ptr, ub_im_ptr) &
      bind(C, name="librsbint_periodic_grid_set_bloch") result(rc)
    integer(c_int64_t), value, intent(in) :: grid_handle
    integer(c_int32_t), value, intent(in) :: unx, uny, unz, nk, nband_a, nband_b
    type(c_ptr),        value, intent(in) :: kpts_ptr, kw_ptr, occ_a_ptr, ua_re_ptr, ua_im_ptr
    type(c_ptr),        value, intent(in) :: occ_b_ptr, ub_re_ptr, ub_im_ptr

    type(c_ptr) :: gp
    type(periodic_grid_t), pointer :: grid
    real(c_double), pointer :: kp(:,:), kw(:), oa(:,:), uar(:,:,:,:,:), uai(:,:,:,:,:)
    real(c_double), pointer :: ob(:,:), ubr(:,:,:,:,:), ubi(:,:,:,:,:)
    complex(dp), allocatable :: ua(:,:,:,:,:), ub(:,:,:,:,:)
    type(error_t) :: err

    call clear_last_error()
    if (.not. c_associated(kpts_ptr) .or. .not. c_associated(kw_ptr) .or. &
        .not. c_associated(occ_a_ptr) .or. .not. c_associated(ua_re_ptr) .or. &
        .not. c_associated(ua_im_ptr)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "NULL pointer in librsbint_periodic_grid_set_bloch")
      rc = fail_rc(err); return
    end if
    call handle_lookup(int(grid_handle, i64), HANDLE_KIND_PERIODIC_GRID, gp, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(gp, grid)

    call c_f_pointer(kpts_ptr,  kp,  [3, int(nk)])
    call c_f_pointer(kw_ptr,    kw,  [int(nk)])
    call c_f_pointer(occ_a_ptr, oa,  [int(nband_a), int(nk)])
    call c_f_pointer(ua_re_ptr, uar, [int(unx), int(uny), int(unz), int(nband_a), int(nk)])
    call c_f_pointer(ua_im_ptr, uai, [int(unx), int(uny), int(unz), int(nband_a), int(nk)])
    allocate(ua(unx, uny, unz, nband_a, nk))
    ua = cmplx(real(uar, dp), real(uai, dp), dp)

    if (nband_b > 0_c_int32_t .and. c_associated(occ_b_ptr) .and. &
        c_associated(ub_re_ptr) .and. c_associated(ub_im_ptr)) then
      call c_f_pointer(occ_b_ptr, ob,  [int(nband_b), int(nk)])
      call c_f_pointer(ub_re_ptr, ubr, [int(unx), int(uny), int(unz), int(nband_b), int(nk)])
      call c_f_pointer(ub_im_ptr, ubi, [int(unx), int(uny), int(unz), int(nband_b), int(nk)])
      allocate(ub(unx, uny, unz, nband_b, nk))
      ub = cmplx(real(ubr, dp), real(ubi, dp), dp)
      call periodic_grid_set_bloch(grid, int(unx, i32), int(uny, i32), int(unz, i32), &
                                   int(nk, i32), int(nband_a, i32), real(kp, dp), real(kw, dp), &
                                   real(oa, dp), ua, err, nband_b=int(nband_b, i32), &
                                   occ_b=real(ob, dp), u_b=ub)
      deallocate(ub)
    else
      call periodic_grid_set_bloch(grid, int(unx, i32), int(uny, i32), int(unz, i32), &
                                   int(nk, i32), int(nband_a, i32), real(kp, dp), real(kw, dp), &
                                   real(oa, dp), ua, err)
    end if
    deallocate(ua)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    rc = LIBRSBINT_OK
  end function c_periodic_grid_set_bloch

  integer(c_int32_t) function c_create_state_from_grid(grid_handle, n_alpha, n_beta, out_handle) &
      bind(C, name="librsbint_create_state_from_grid") result(rc)
    integer(c_int64_t), value, intent(in) :: grid_handle
    real(c_double),     value, intent(in) :: n_alpha, n_beta
    integer(c_int64_t),        intent(out) :: out_handle
    type(c_ptr) :: gp
    type(periodic_grid_t),    pointer :: grid
    type(electronic_state_t), pointer :: st
    type(error_t) :: err
    integer :: istat

    call clear_last_error()
    out_handle = 0_c_int64_t
    call handle_lookup(int(grid_handle, i64), HANDLE_KIND_PERIODIC_GRID, gp, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(gp, grid)

    allocate(st, stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate grid electronic_state_t")
      rc = fail_rc(err); return
    end if
    call state_build_from_grid(grid, real(n_alpha, dp), real(n_beta, dp), st, err)
    if (.not. err%is_ok()) then
      deallocate(st); rc = fail_rc(err); return
    end if
    call handle_register(c_loc(st), HANDLE_KIND_STATE, state_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(st); rc = fail_rc(err); return
    end if
    rc = LIBRSBINT_OK
  end function c_create_state_from_grid

  integer(c_int32_t) function c_create_partition_grid(sys_handle, grid_handle, ngrid_axis, &
      use_log_flow, out_handle) bind(C, name="librsbint_create_partition_grid") result(rc)
    integer(c_int64_t), value, intent(in) :: sys_handle, grid_handle
    integer(c_int32_t), value, intent(in) :: ngrid_axis, use_log_flow
    integer(c_int64_t),        intent(out) :: out_handle

    type(c_ptr) :: sp, gp
    type(system_t),        pointer :: sys
    type(periodic_grid_t), pointer :: grid
    type(field_t),         pointer :: fld
    type(partition_t),     pointer :: part
    type(error_t) :: err
    real(dp) :: bmin(3), bmax(3)
    integer :: istat

    call clear_last_error()
    out_handle = 0_c_int64_t
    call handle_lookup(int(sys_handle,  i64), HANDLE_KIND_SYSTEM,        sp, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call handle_lookup(int(grid_handle, i64), HANDLE_KIND_PERIODIC_GRID, gp, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(sp, sys)
    call c_f_pointer(gp, grid)

    allocate(fld, part, stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate periodic grid partition")
      rc = fail_rc(err); return
    end if
    call field_make_periodic_grid(grid, fld, err, use_log_flow=(use_log_flow /= 0_c_int32_t))
    if (.not. err%is_ok()) then
      deallocate(fld, part); rc = fail_rc(err); return
    end if

    bmin = 0.0_dp
    bmax = real(grid%lattice%tile, dp)
    call partition_from_field(PART_KIND_QTAIM, fld, bmin, bmax, part, err, &
                              nuc_coords=sys%coords, ngrid_axis=int(ngrid_axis, i32))
    if (.not. err%is_ok()) then
      deallocate(fld, part); rc = fail_rc(err); return
    end if
    call handle_register(c_loc(part), HANDLE_KIND_PARTITION, partition_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(fld, part); rc = fail_rc(err); return
    end if
    rc = LIBRSBINT_OK
  end function c_create_partition_grid

  integer(c_int32_t) function c_yt_integrate_grid(sys_handle, nx, ny, nz, ref_ptr, n_extra, &
      extra_ptr, rho_vac, merge_tol, max_basins, out_nbasins, attr_coords, attr_vals, &
      volumes, ref_ints, extra_ints_ptr, stats_out) &
      bind(C, name="librsbint_yt_integrate_grid") result(rc)
    integer(c_int64_t), value, intent(in) :: sys_handle
    integer(c_int32_t), value, intent(in) :: nx, ny, nz, n_extra, max_basins
    type(c_ptr),        value, intent(in) :: ref_ptr, extra_ptr, extra_ints_ptr
    real(c_double),     value, intent(in) :: rho_vac, merge_tol
    integer(c_int32_t),        intent(out) :: out_nbasins
    real(c_double),            intent(out) :: attr_coords(*), attr_vals(*), volumes(*), ref_ints(*)
    real(c_double),            intent(out) :: stats_out(*)

    type(c_ptr) :: sp
    type(system_t), pointer :: sys
    real(c_double), pointer :: ref_c(:,:,:), ext_c(:,:,:,:), eout_c(:,:)
    type(yt_results_t) :: res
    type(error_t) :: err
    integer(i32) :: nb, k, ie

    call clear_last_error()
    out_nbasins = 0_c_int32_t
    if (.not. c_associated(ref_ptr) .or. max_basins <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid arguments to librsbint_yt_integrate_grid")
      rc = fail_rc(err); return
    end if
    call handle_lookup(int(sys_handle, i64), HANDLE_KIND_SYSTEM, sp, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(sp, sys)
    call c_f_pointer(ref_ptr, ref_c, [int(nx), int(ny), int(nz)])

    if (n_extra > 0_c_int32_t .and. c_associated(extra_ptr)) then
      call c_f_pointer(extra_ptr, ext_c, [int(nx), int(ny), int(nz), int(n_extra)])
      call yt_partition_and_integrate(sys%lattice, int(nx, i32), int(ny, i32), int(nz, i32), &
                                      real(ref_c, dp), res, err, extra_grids=real(ext_c, dp), &
                                      rho_vac=real(rho_vac, dp), merge_tol=real(merge_tol, dp))
    else
      call yt_partition_and_integrate(sys%lattice, int(nx, i32), int(ny, i32), int(nz, i32), &
                                      real(ref_c, dp), res, err, &
                                      rho_vac=real(rho_vac, dp), merge_tol=real(merge_tol, dp))
    end if
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    out_nbasins = int(res%nbasins, c_int32_t)
    nb = min(res%nbasins, int(max_basins, i32))
    do k = 1_i32, nb
      attr_coords(3*(k-1) + 1) = real(res%attractor_coords(1, k), c_double)
      attr_coords(3*(k-1) + 2) = real(res%attractor_coords(2, k), c_double)
      attr_coords(3*(k-1) + 3) = real(res%attractor_coords(3, k), c_double)
      attr_vals(k)             = real(res%attractor_vals(k), c_double)
      volumes(k)               = real(res%volumes(k), c_double)
      ref_ints(k)              = real(res%ref_integrals(k), c_double)
    end do
    if (n_extra > 0_c_int32_t .and. c_associated(extra_ints_ptr) .and. nb > 0_i32) then
      call c_f_pointer(extra_ints_ptr, eout_c, [int(max_basins), int(n_extra)])
      do ie = 1_i32, int(n_extra, i32)
        do k = 1_i32, nb
          eout_c(k, ie) = real(res%extra_integrals(k, ie), c_double)
        end do
      end do
    end if
    stats_out(1) = real(res%n_active_voxels, c_double)
    stats_out(2) = real(res%n_boundary_voxels, c_double)
    stats_out(3) = real(res%n_vacuum_voxels, c_double)
    stats_out(4) = real(res%vacuum_volume, c_double)
    stats_out(5) = real(res%vacuum_ref_int, c_double)
    rc = LIBRSBINT_OK
  end function c_yt_integrate_grid

  integer(c_int32_t) function c_bloch_delocalization(quad_handle, basis_handle, state_handle, &
      r_max, max_basins, max_t, out_nbasins, out_nt, basin_ids, loc_idx, t_int_out, t_cart_out, &
      deloc_t_out) bind(C, name="librsbint_bloch_delocalization") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, basis_handle, state_handle
    real(c_double),     value, intent(in) :: r_max
    integer(c_int32_t), value, intent(in) :: max_basins, max_t
    integer(c_int32_t),        intent(out) :: out_nbasins, out_nt
    integer(c_int64_t),        intent(out) :: basin_ids(*)
    real(c_double),            intent(out) :: loc_idx(*), t_cart_out(*), deloc_t_out(*)
    integer(c_int32_t),        intent(out) :: t_int_out(*)

    type(quadrature_t),       pointer :: q
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    integer(i64), allocatable :: uniq_ids(:)
    integer(i32), allocatable :: ti(:,:)
    real(dp),     allocatable :: loc_f(:), tc(:,:), dt(:,:,:)
    integer(i32) :: nb, nt_f, nbc, ntc, a, b, it, idx
    type(error_t) :: err

    call clear_last_error()
    out_nbasins = 0_c_int32_t; out_nt = 0_c_int32_t
    if (max_basins <= 0_c_int32_t .or. max_t <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "max_basins and max_t must be positive")
      rc = fail_rc(err); return
    end if
    call lookup_qbs_handles(quad_handle, basis_handle, state_handle, q, bas, st, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    call collect_unique_basins(q, uniq_ids, nb)
    allocate(loc_f(max(1_i32, nb)))
    call compute_bloch_delocalization(q, bas, st, uniq_ids, nb, real(r_max, dp), &
                                      loc_f, nt_f, ti, tc, dt, err, mpi_ctx=global_mpi_ctx)
    if (.not. err%is_ok()) then
      deallocate(uniq_ids, loc_f); rc = fail_rc(err); return
    end if

    out_nbasins = int(nb, c_int32_t)
    out_nt      = int(nt_f, c_int32_t)
    nbc = min(nb,   int(max_basins, i32))
    ntc = min(nt_f, int(max_t, i32))
    do a = 1_i32, nbc
      basin_ids(a) = int(uniq_ids(a), c_int64_t)
      loc_idx(a)   = real(loc_f(a), c_double)
    end do
    do it = 1_i32, ntc
      t_int_out(3*(it-1) + 1)  = int(ti(1, it), c_int32_t)
      t_int_out(3*(it-1) + 2)  = int(ti(2, it), c_int32_t)
      t_int_out(3*(it-1) + 3)  = int(ti(3, it), c_int32_t)
      t_cart_out(3*(it-1) + 1) = real(tc(1, it), c_double)
      t_cart_out(3*(it-1) + 2) = real(tc(2, it), c_double)
      t_cart_out(3*(it-1) + 3) = real(tc(3, it), c_double)
      do a = 1_i32, nbc
        do b = 1_i32, nbc
          ! C-order (max_t, max_basins, max_basins): slot = ((it-1)*max_b + (a-1))*max_b + b
          idx = ((it - 1_i32) * int(max_basins, i32) + (a - 1_i32)) * int(max_basins, i32) + b
          deloc_t_out(idx) = real(dt(a, b, it), c_double)
        end do
      end do
    end do
    deallocate(uniq_ids, loc_f, ti, tc, dt)
    rc = LIBRSBINT_OK
  end function c_bloch_delocalization

  integer(c_int32_t) function c_pbc_ewald_coulomb(quad_handle, sys_handle, basis_handle, &
      state_handle, eta_override, max_basins, out_nbasins, basin_ids, j_out, ven_out, &
      j_self_out, ven_self_out, vnn_pair_out, scalars_out) bind(C, name="librsbint_pbc_ewald_coulomb") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, sys_handle, basis_handle, state_handle
    real(c_double),     value, intent(in) :: eta_override
    integer(c_int32_t), value, intent(in) :: max_basins
    integer(c_int32_t),        intent(out) :: out_nbasins
    integer(c_int64_t),        intent(out) :: basin_ids(*)
    real(c_double),            intent(out) :: j_out(*), ven_out(*), j_self_out(*), ven_self_out(*)
    real(c_double),            intent(out) :: vnn_pair_out(*), scalars_out(*)

    type(c_ptr) :: sp
    type(quadrature_t),       pointer :: q
    type(system_t),           pointer :: sys
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    integer(i64), allocatable :: uniq_ids(:)
    real(dp),     allocatable :: rho_tot(:), j_mat(:,:), ven(:,:), jb(:), vens(:,:)
    integer(i32) :: nb, nbc, a, b, k, l
    real(dp) :: eh, even
    type(error_t) :: err

    call clear_last_error()
    out_nbasins = 0_c_int32_t
    if (max_basins <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "max_basins must be positive")
      rc = fail_rc(err); return
    end if
    call lookup_qbs_handles(quad_handle, basis_handle, state_handle, q, bas, st, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call handle_lookup(int(sys_handle, i64), HANDLE_KIND_SYSTEM, sp, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(sp, sys)

    call collect_unique_basins(q, uniq_ids, nb)
    allocate(rho_tot(max(1_i64, q%nq)), j_mat(max(1_i32, nb), max(1_i32, nb)), &
             ven(max(1_i32, nb), max(1_i32, sys%natom)), jb(max(1_i32, nb)), &
             vens(max(1_i32, nb), max(1_i32, sys%natom)))

    call eval_rho_tot_omp(q, bas, st, rho_tot)

    if (eta_override > 0.0_c_double) then
      call compute_ewald_coulomb_and_ven(q, rho_tot, sys%natom, sys%nuclear_charges, sys%coords, &
                                         uniq_ids, nb, j_mat, ven, err, eta_in=real(eta_override, dp), &
                                         mpi_ctx=global_mpi_ctx, j_self_bare=jb, v_en_self=vens)
    else
      call compute_ewald_coulomb_and_ven(q, rho_tot, sys%natom, sys%nuclear_charges, sys%coords, &
                                         uniq_ids, nb, j_mat, ven, err, &
                                         mpi_ctx=global_mpi_ctx, j_self_bare=jb, v_en_self=vens)
    end if
    if (.not. err%is_ok()) then
      deallocate(uniq_ids, rho_tot, j_mat, ven, jb, vens)
      rc = fail_rc(err); return
    end if

    out_nbasins = int(nb, c_int32_t)
    nbc = min(nb, int(max_basins, i32))
    do a = 1_i32, nbc
      basin_ids(a)  = int(uniq_ids(a), c_int64_t)
      j_self_out(a) = real(jb(a), c_double)
      do b = 1_i32, nbc
        j_out((a - 1_i32) * int(max_basins, i32) + b) = real(j_mat(a, b), c_double)
      end do
      do k = 1_i32, sys%natom
        ven_out((a - 1_i32) * sys%natom + k)      = real(ven(a, k), c_double)
        ven_self_out((a - 1_i32) * sys%natom + k) = real(vens(a, k), c_double)
      end do
    end do
    do k = 1_i32, sys%natom
      do l = 1_i32, sys%natom
        if (allocated(sys%v_nn_pair)) then
          vnn_pair_out((k - 1_i32) * sys%natom + l) = real(sys%v_nn_pair(k, l), c_double)
        else
          vnn_pair_out((k - 1_i32) * sys%natom + l) = 0.0_c_double
        end if
      end do
    end do
    eh   = 0.5_dp * sum(j_mat(1:nb, 1:nb))
    even = sum(ven(1:nb, 1:sys%natom))
    scalars_out(1) = real(eh, c_double)
    scalars_out(2) = real(even, c_double)
    scalars_out(3) = real(sys%v_nn, c_double)
    scalars_out(4) = real(eh + even + sys%v_nn, c_double)
    deallocate(uniq_ids, rho_tot, j_mat, ven, jb, vens)
    rc = LIBRSBINT_OK
  end function c_pbc_ewald_coulomb

  integer(c_int32_t) function c_pbc_hf_exchange(quad_handle, basis_handle, state_handle, &
      exxdiv, eta_override, max_basins, out_nbasins, basin_ids, x_out, out_e_x) &
      bind(C, name="librsbint_pbc_hf_exchange") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, basis_handle, state_handle
    integer(c_int32_t), value, intent(in) :: exxdiv, max_basins
    real(c_double),     value, intent(in) :: eta_override
    integer(c_int32_t),        intent(out) :: out_nbasins
    integer(c_int64_t),        intent(out) :: basin_ids(*)
    real(c_double),            intent(out) :: x_out(*), out_e_x

    type(quadrature_t),       pointer :: q
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    integer(i64), allocatable :: uniq_ids(:)
    real(dp),     allocatable :: x_mat(:,:)
    integer(i32) :: nb, nbc, a, b
    type(error_t) :: err

    call clear_last_error()
    out_nbasins = 0_c_int32_t; out_e_x = 0.0_c_double
    if (max_basins <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "max_basins must be positive")
      rc = fail_rc(err); return
    end if
    call lookup_qbs_handles(quad_handle, basis_handle, state_handle, q, bas, st, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    call collect_unique_basins(q, uniq_ids, nb)
    allocate(x_mat(max(1_i32, nb), max(1_i32, nb)))
    if (eta_override > 0.0_c_double) then
      call compute_pbc_hf_exchange_matrix(q, bas, st, uniq_ids, nb, x_mat, err, &
                                          exxdiv=int(exxdiv, i32), eta_in=real(eta_override, dp), &
                                          mpi_ctx=global_mpi_ctx)
    else
      call compute_pbc_hf_exchange_matrix(q, bas, st, uniq_ids, nb, x_mat, err, &
                                          exxdiv=int(exxdiv, i32), mpi_ctx=global_mpi_ctx)
    end if
    if (.not. err%is_ok()) then
      deallocate(uniq_ids, x_mat); rc = fail_rc(err); return
    end if

    out_nbasins = int(nb, c_int32_t)
    nbc = min(nb, int(max_basins, i32))
    do a = 1_i32, nbc
      basin_ids(a) = int(uniq_ids(a), c_int64_t)
      do b = 1_i32, nbc
        x_out((a - 1_i32) * int(max_basins, i32) + b) = real(x_mat(a, b), c_double)
      end do
    end do
    out_e_x = real(0.5_dp * sum(x_mat(1:nb, 1:nb)), c_double)
    deallocate(uniq_ids, x_mat)
    rc = LIBRSBINT_OK
  end function c_pbc_hf_exchange

  integer(c_int32_t) function c_pbc_semilocal_xc(quad_handle, basis_handle, state_handle, &
      n_comp, func_ids_ptr, weights_ptr, max_basins, out_nbasins, basin_ids, exc_out, out_tot) &
      bind(C, name="librsbint_pbc_semilocal_xc") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, basis_handle, state_handle
    integer(c_int32_t), value, intent(in) :: n_comp, max_basins
    type(c_ptr),        value, intent(in) :: func_ids_ptr, weights_ptr
    integer(c_int32_t),        intent(out) :: out_nbasins
    integer(c_int64_t),        intent(out) :: basin_ids(*)
    real(c_double),            intent(out) :: exc_out(*), out_tot

    type(quadrature_t),       pointer :: q
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    integer(c_int32_t), pointer :: fids(:)
    real(c_double),     pointer :: wts(:)
    type(xc_functional_t) :: xc
    integer(i64), allocatable :: uniq_ids(:)
    real(dp),     allocatable :: exc_b(:)
    real(dp) :: exc_tot
    integer(i32) :: nb, nbc, a
    type(error_t) :: err

    call clear_last_error()
    out_nbasins = 0_c_int32_t; out_tot = 0.0_c_double
    if (n_comp <= 0_c_int32_t .or. max_basins <= 0_c_int32_t .or. &
        .not. c_associated(func_ids_ptr) .or. .not. c_associated(weights_ptr)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid XC functional spec in librsbint_pbc_semilocal_xc")
      rc = fail_rc(err); return
    end if
    call lookup_qbs_handles(quad_handle, basis_handle, state_handle, q, bas, st, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    call c_f_pointer(func_ids_ptr, fids, [int(n_comp)])
    call c_f_pointer(weights_ptr,  wts,  [int(n_comp)])
    call xc_functional_init(int(n_comp, i32), int(fids, i32), real(wts, dp), .not. st%is_restricted, xc, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    call collect_unique_basins(q, uniq_ids, nb)
    allocate(exc_b(max(1_i32, nb)))
    call integrate_semilocal_xc(q, bas, st, xc, uniq_ids, nb, exc_b, exc_tot, err, mpi_ctx=global_mpi_ctx)
    call xc_functional_destroy(xc)
    if (.not. err%is_ok()) then
      deallocate(uniq_ids, exc_b); rc = fail_rc(err); return
    end if

    out_nbasins = int(nb, c_int32_t)
    nbc = min(nb, int(max_basins, i32))
    do a = 1_i32, nbc
      basin_ids(a) = int(uniq_ids(a), c_int64_t)
      exc_out(a)   = real(exc_b(a), c_double)
    end do
    out_tot = real(exc_tot, c_double)
    deallocate(uniq_ids, exc_b)
    rc = LIBRSBINT_OK
  end function c_pbc_semilocal_xc

end module librsbint_c_api_pbc
