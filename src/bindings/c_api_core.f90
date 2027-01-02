module librsbint_c_api_core
  use, intrinsic :: iso_c_binding
  use librsbint_kinds,           only: dp, i32, i64
  use librsbint_build_info
  use librsbint_errors,          only: error_t, LIBRSBINT_OK, LIBRSBINT_ERR_INVALID_ARG, &
                                       LIBRSBINT_ERR_ALLOC, clear_last_error, get_last_error, &
                                       LIBRSBINT_ERR_MSG_LEN
  use librsbint_config,          only: default_config
  use librsbint_omp_utils,       only: omp_max_threads_safe, compensated_sum_dp, &
                                       clamp_blas_threads_if_omp
  use librsbint_mpi_context,     only: mpi_ctx_init, mpi_ctx_finalize, &
                                       mpi_bcast_1d_dp, mpi_bcast_2d_dp
  use librsbint_utils,           only: sort_indices_by_dp
  use librsbint_provenance,      only: build_provenance_summary
  use librsbint_handles,         only: HANDLE_KIND_SYSTEM, HANDLE_KIND_BASIS, HANDLE_KIND_STATE, &
                                       handle_registry_init, handle_registry_shutdown, &
                                       handle_register, handle_lookup, handle_destroy, &
                                       handle_active_count
  use librsbint_basis,           only: gaussian_basis_t, basis_build
  use librsbint_gaussian_eval,   only: eval_ao_batch
  use librsbint_orbitals,        only: electronic_state_t, state_build, &
                                       state_cache_occ_mos, check_mo_orthonormality, REPR_GRID
  use librsbint_density,         only: eval_density_batch
  use librsbint_elf,             only: elf_from_spin_ingredients, &
                                       ELF_DEFAULT_RHO_MIN, ELF_DEFAULT_REG_EPS
  use librsbint_molsymm_adapter, only: molsymm_info_t, molsymm_analyze_system, molsymm_info_clear
  use librsbint_symmetry,        only: symmetry_init, symmetry_clear
  use librsbint_c_api_state,     only: COINCIDENT_NUC_R2_TOL, system_t, empty_basis_dummy, &
                                       global_mpi_ctx, global_cfg, last_perf, global_sym, &
                                       lib_initialized, has_basin_groups, grp_n_raw, grp_n_groups, &
                                       grp_raw_ids, grp_raw_to_group, &
                                       fail_rc, copy_f_to_c_str, system_compute_vnn, &
                                       system_dtor, basis_dtor, state_dtor
  implicit none
  private

  public :: librsbint_init, librsbint_finalize, librsbint_version, librsbint_features, &
            librsbint_build_summary, librsbint_last_error, &
            librsbint_mpi_rank_size, librsbint_omp_max_threads, librsbint_destroy_handle, &
            librsbint_active_handles, librsbint_compensated_sum, &
            librsbint_create_system, librsbint_system_nuclear_repulsion, librsbint_system_natom, &
            librsbint_create_basis, librsbint_basis_nao, librsbint_create_state, c_state_set_mos, &
            librsbint_eval_ao, librsbint_eval_density_fields, &
            c_set_iqa_options, c_set_advanced_options, c_get_last_perf, c_set_basin_groups, &
            c_system_symmetry, c_set_basin_symmetry

contains

  ! ---------------- Lifecycle & diagnostics ----------------

  integer(c_int32_t) function librsbint_init() bind(C, name="librsbint_init") result(rc)
    type(error_t) :: err
    call clear_last_error()
    if (.not. lib_initialized) then
      global_cfg = default_config()
      call clamp_blas_threads_if_omp()
      call handle_registry_init()
      call mpi_ctx_init(global_mpi_ctx, err)
      if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
      lib_initialized = .true.
    end if
    rc = LIBRSBINT_OK
  end function librsbint_init

  integer(c_int32_t) function librsbint_finalize() bind(C, name="librsbint_finalize") result(rc)
    type(error_t) :: err
    call clear_last_error()
    if (allocated(grp_raw_ids))      deallocate(grp_raw_ids)
    if (allocated(grp_raw_to_group)) deallocate(grp_raw_to_group)
    has_basin_groups = .false.
    grp_n_raw        = 0_i32
    grp_n_groups     = 0_i32
    call symmetry_clear(global_sym)
    if (lib_initialized) then
      call handle_registry_shutdown()
      call mpi_ctx_finalize(global_mpi_ctx, err)
      lib_initialized = .false.
      if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    end if
    rc = LIBRSBINT_OK
  end function librsbint_finalize

  integer(c_int32_t) function librsbint_version(major, minor, patch) &
      bind(C, name="librsbint_version") result(rc)
    integer(c_int32_t), intent(out) :: major, minor, patch
    call clear_last_error()
    major = int(LIBRSBINT_VERSION_MAJOR, c_int32_t)
    minor = int(LIBRSBINT_VERSION_MINOR, c_int32_t)
    patch = int(LIBRSBINT_VERSION_PATCH, c_int32_t)
    rc = LIBRSBINT_OK
  end function librsbint_version

  integer(c_int32_t) function librsbint_features(mask) &
      bind(C, name="librsbint_features") result(rc)
    integer(c_int32_t), intent(out) :: mask
    call clear_last_error()
    mask = 0_c_int32_t
    if (LIBRSBINT_HAS_OPENMP) mask = ior(mask, 1_c_int32_t)
    if (LIBRSBINT_HAS_MPI)    mask = ior(mask, 2_c_int32_t)
    if (LIBRSBINT_HAS_HDF5)    mask = ior(mask, 4_c_int32_t)
    if (LIBRSBINT_HAS_LIBXC)   mask = ior(mask, 16_c_int32_t)
    if (LIBRSBINT_HAS_MOLSYMM) mask = ior(mask, 32_c_int32_t)
    rc = LIBRSBINT_OK
  end function librsbint_features

  integer(c_int32_t) function librsbint_build_summary(buf, buf_len) &
      bind(C, name="librsbint_build_summary") result(rc)
    character(kind=c_char), intent(out) :: buf(*)
    integer(c_int32_t), value, intent(in) :: buf_len
    character(len=256) :: summary
    type(error_t) :: err
    call clear_last_error()
    if (buf_len <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "buf_len must be positive")
      rc = fail_rc(err); return
    end if
    call build_provenance_summary(summary)
    call copy_f_to_c_str(summary, buf, buf_len)
    rc = LIBRSBINT_OK
  end function librsbint_build_summary

  integer(c_int32_t) function librsbint_last_error(code, buf, buf_len) &
      bind(C, name="librsbint_last_error") result(rc)
    integer(c_int32_t), intent(out) :: code
    character(kind=c_char), intent(out) :: buf(*)
    integer(c_int32_t), value, intent(in) :: buf_len
    character(len=LIBRSBINT_ERR_MSG_LEN) :: fmsg
    integer(i32) :: fcode
    call get_last_error(fcode, fmsg)
    code = int(fcode, c_int32_t)
    call copy_f_to_c_str(fmsg, buf, buf_len)
    rc = LIBRSBINT_OK
  end function librsbint_last_error

  integer(c_int32_t) function librsbint_mpi_rank_size(rank, nprocs) &
      bind(C, name="librsbint_mpi_rank_size") result(rc)
    integer(c_int32_t), intent(out) :: rank, nprocs
    rank   = int(global_mpi_ctx%rank, c_int32_t)
    nprocs = int(global_mpi_ctx%nprocs, c_int32_t)
    rc = LIBRSBINT_OK
  end function librsbint_mpi_rank_size

  integer(c_int32_t) function librsbint_omp_max_threads(nthreads) &
      bind(C, name="librsbint_omp_max_threads") result(rc)
    integer(c_int32_t), intent(out) :: nthreads
    nthreads = int(omp_max_threads_safe(), c_int32_t)
    rc = LIBRSBINT_OK
  end function librsbint_omp_max_threads

  integer(c_int32_t) function librsbint_destroy_handle(handle) &
      bind(C, name="librsbint_destroy_handle") result(rc)
    integer(c_int64_t), value, intent(in) :: handle
    type(error_t) :: err
    call clear_last_error()
    call handle_destroy(int(handle, i64), err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    rc = LIBRSBINT_OK
  end function librsbint_destroy_handle

  integer(c_int32_t) function librsbint_active_handles(count) &
      bind(C, name="librsbint_active_handles") result(rc)
    integer(c_int32_t), intent(out) :: count
    count = int(handle_active_count(), c_int32_t)
    rc = LIBRSBINT_OK
  end function librsbint_active_handles

  integer(c_int32_t) function librsbint_compensated_sum(n, values, out_sum) &
      bind(C, name="librsbint_compensated_sum") result(rc)
    integer(c_int64_t), value, intent(in) :: n
    real(c_double), intent(in) :: values(*)
    real(c_double), intent(out) :: out_sum
    type(error_t) :: err

    call clear_last_error()
    out_sum = 0.0_c_double
    if (n < 0_c_int64_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Negative array length")
      rc = fail_rc(err); return
    end if
    if (n > 0_c_int64_t) out_sum = real(compensated_sum_dp(values(1:n)), c_double)
    rc = LIBRSBINT_OK
  end function librsbint_compensated_sum

  ! ---------------- System, basis & electronic state ----------------

  integer(c_int32_t) function librsbint_create_system(natom, atomic_numbers, &
      nuclear_charges, coords_bohr, net_charge, spin_mult, out_handle) &
      bind(C, name="librsbint_create_system") result(rc)
    integer(c_int32_t), value, intent(in) :: natom, spin_mult
    integer(c_int32_t), intent(in) :: atomic_numbers(*)
    real(c_double),     intent(in) :: nuclear_charges(*), coords_bohr(*)
    real(c_double),     value, intent(in) :: net_charge
    integer(c_int64_t), intent(out) :: out_handle

    type(system_t), pointer :: sys
    type(error_t) :: err
    integer(i32) :: i, j, istat
    real(dp) :: dx, dy, dz, r2

    call clear_last_error()
    out_handle = 0_c_int64_t
    if (natom <= 0_c_int32_t .or. spin_mult <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "natom and spin_mult must be positive")
      rc = fail_rc(err); return
    end if

    allocate(sys, stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate system_t")
      rc = fail_rc(err); return
    end if

    sys%natom      = int(natom, i32)
    sys%net_charge = real(net_charge, dp)
    sys%spin_mult  = int(spin_mult, i32)
    allocate(sys%atomic_numbers(sys%natom), sys%nuclear_charges(sys%natom), &
             sys%coords(3, sys%natom), stat=istat)
    if (istat /= 0) then
      deallocate(sys)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate system arrays")
      rc = fail_rc(err); return
    end if

    do i = 1_i32, sys%natom
      sys%atomic_numbers(i)  = int(atomic_numbers(i), i32)
      sys%nuclear_charges(i) = real(nuclear_charges(i), dp)
      sys%coords(1, i)       = real(coords_bohr(3*(i - 1) + 1), dp)
      sys%coords(2, i)       = real(coords_bohr(3*(i - 1) + 2), dp)
      sys%coords(3, i)       = real(coords_bohr(3*(i - 1) + 3), dp)
      if (sys%nuclear_charges(i) < 0.0_dp) then
        deallocate(sys)
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Negative nuclear charge")
        rc = fail_rc(err); return
      end if
    end do

    do i = 1_i32, sys%natom - 1_i32
      do j = i + 1_i32, sys%natom
        dx = sys%coords(1, i) - sys%coords(1, j)
        dy = sys%coords(2, i) - sys%coords(2, j)
        dz = sys%coords(3, i) - sys%coords(3, j)
        r2 = dx*dx + dy*dy + dz*dz
        if (r2 < COINCIDENT_NUC_R2_TOL) then
          deallocate(sys)
          call err%set(LIBRSBINT_ERR_INVALID_ARG, "Coincident nuclear coordinates detected")
          rc = fail_rc(err); return
        end if
      end do
    end do

    sys%v_nn = system_compute_vnn(sys%natom, sys%nuclear_charges, sys%coords)
    call handle_register(c_loc(sys), HANDLE_KIND_SYSTEM, system_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(sys); rc = fail_rc(err); return
    end if
    rc = LIBRSBINT_OK
  end function librsbint_create_system

  integer(c_int32_t) function librsbint_system_nuclear_repulsion(sys_handle, v_nn) &
      bind(C, name="librsbint_system_nuclear_repulsion") result(rc)
    integer(c_int64_t), value, intent(in) :: sys_handle
    real(c_double), intent(out) :: v_nn
    type(c_ptr) :: ptr
    type(system_t), pointer :: sys
    type(error_t) :: err

    call clear_last_error()
    v_nn = 0.0_c_double
    call handle_lookup(int(sys_handle, i64), HANDLE_KIND_SYSTEM, ptr, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(ptr, sys)
    v_nn = real(sys%v_nn, c_double)
    rc = LIBRSBINT_OK
  end function librsbint_system_nuclear_repulsion

  integer(c_int32_t) function librsbint_system_natom(sys_handle, natom) &
      bind(C, name="librsbint_system_natom") result(rc)
    integer(c_int64_t), value, intent(in) :: sys_handle
    integer(c_int32_t), intent(out) :: natom
    type(c_ptr) :: ptr
    type(system_t), pointer :: sys
    type(error_t) :: err

    call clear_last_error()
    natom = 0_c_int32_t
    call handle_lookup(int(sys_handle, i64), HANDLE_KIND_SYSTEM, ptr, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(ptr, sys)
    natom = int(sys%natom, c_int32_t)
    rc = LIBRSBINT_OK
  end function librsbint_system_natom

  integer(c_int32_t) function librsbint_create_basis(natom, coords_bohr, nshell, &
      shell_centers, shell_ang_mom, shell_is_spherical, shell_prim_offsets, &
      nprim, prim_exps, prim_coeffs, norm_mode, out_handle) &
      bind(C, name="librsbint_create_basis") result(rc)
    integer(c_int32_t), value, intent(in) :: natom, nshell, nprim, norm_mode
    real(c_double),     intent(in) :: coords_bohr(*)
    integer(c_int32_t), intent(in) :: shell_centers(*), shell_ang_mom(*)
    integer(c_int32_t), intent(in) :: shell_is_spherical(*), shell_prim_offsets(*)
    real(c_double),     intent(in) :: prim_exps(*), prim_coeffs(*)
    integer(c_int64_t), intent(out) :: out_handle

    type(gaussian_basis_t), pointer :: bas
    type(error_t) :: err
    real(dp), allocatable :: coords(:,:)
    integer(i32) :: i, istat

    call clear_last_error()
    out_handle = 0_c_int64_t
    if (natom <= 0_c_int32_t .or. nshell <= 0_c_int32_t .or. nprim <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "natom, nshell, and nprim must be positive")
      rc = fail_rc(err); return
    end if

    allocate(bas, coords(3, natom), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate gaussian_basis_t")
      rc = fail_rc(err); return
    end if

    do i = 1_i32, natom
      coords(1, i) = real(coords_bohr(3*(i - 1) + 1), dp)
      coords(2, i) = real(coords_bohr(3*(i - 1) + 2), dp)
      coords(3, i) = real(coords_bohr(3*(i - 1) + 3), dp)
    end do

    call basis_build(int(natom, i32), coords, int(nshell, i32), &
                     int(shell_centers(1:nshell), i32), int(shell_ang_mom(1:nshell), i32), &
                     int(shell_is_spherical(1:nshell), i32), int(shell_prim_offsets(1:nshell + 1), i32), &
                     real(prim_exps(1:nprim), dp), real(prim_coeffs(1:nprim), dp), &
                     int(norm_mode, i32), bas, err)
    deallocate(coords)
    if (.not. err%is_ok()) then
      deallocate(bas); rc = fail_rc(err); return
    end if

    call handle_register(c_loc(bas), HANDLE_KIND_BASIS, basis_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(bas); rc = fail_rc(err); return
    end if
    rc = LIBRSBINT_OK
  end function librsbint_create_basis

  integer(c_int32_t) function librsbint_basis_nao(basis_handle, nao) &
      bind(C, name="librsbint_basis_nao") result(rc)
    integer(c_int64_t), value, intent(in) :: basis_handle
    integer(c_int32_t), intent(out) :: nao
    type(c_ptr) :: ptr
    type(gaussian_basis_t), pointer :: bas
    type(error_t) :: err

    call clear_last_error()
    nao = 0_c_int32_t
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS, ptr, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(ptr, bas)
    nao = int(bas%nao, c_int32_t)
    rc = LIBRSBINT_OK
  end function librsbint_basis_nao

  integer(c_int32_t) function librsbint_create_state(nao, overlap, dm_alpha, dm_beta, &
      n_alpha, n_beta, is_restricted, is_complex, tol_norm, out_handle) &
      bind(C, name="librsbint_create_state") result(rc)
    integer(c_int32_t), value, intent(in) :: nao, is_restricted, is_complex
    real(c_double),     intent(in) :: overlap(*), dm_alpha(*), dm_beta(*)
    real(c_double),     value, intent(in) :: n_alpha, n_beta, tol_norm
    integer(c_int64_t), intent(out) :: out_handle

    type(electronic_state_t), pointer :: st
    type(error_t) :: err
    real(dp), allocatable :: s_mat(:,:), da(:,:), db(:,:)
    integer(i32) :: i, j, istat

    call clear_last_error()
    out_handle = 0_c_int64_t
    if (nao <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "nao must be positive")
      rc = fail_rc(err); return
    end if

    allocate(st, s_mat(nao, nao), da(nao, nao), db(nao, nao), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate electronic_state_t")
      rc = fail_rc(err); return
    end if

    do j = 1_i32, nao
      do i = 1_i32, nao
        s_mat(i, j) = real(overlap((i - 1)*nao + j), dp)
        da(i, j)    = real(dm_alpha((i - 1)*nao + j), dp)
        db(i, j)    = real(dm_beta((i - 1)*nao + j), dp)
      end do
    end do

    ! Broadcast rank-0 matrices so independent per-rank SCF solves produce bit-identical states,
    ! partitions, adaptive grids, and FMM interaction lists across all MPI ranks.
    if (global_mpi_ctx%enabled .and. global_mpi_ctx%nprocs > 1_i32) then
      call mpi_bcast_2d_dp(global_mpi_ctx, s_mat, err)
      if (err%is_ok()) call mpi_bcast_2d_dp(global_mpi_ctx, da, err)
      if (err%is_ok()) call mpi_bcast_2d_dp(global_mpi_ctx, db, err)
      if (.not. err%is_ok()) then
        deallocate(s_mat, da, db, st); rc = fail_rc(err); return
      end if
    end if

    call state_build(int(nao, i32), s_mat, da, db, real(n_alpha, dp), real(n_beta, dp), &
                     (is_restricted /= 0_c_int32_t), (is_complex /= 0_c_int32_t), &
                     st, err, tol_norm=real(tol_norm, dp))
    deallocate(s_mat, da, db)
    if (.not. err%is_ok()) then
      deallocate(st); rc = fail_rc(err); return
    end if

    call handle_register(c_loc(st), HANDLE_KIND_STATE, state_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(st); rc = fail_rc(err); return
    end if
    rc = LIBRSBINT_OK
  end function librsbint_create_state

  integer(c_int32_t) function c_state_set_mos(state_handle, nmo, mo_ca_ptr, mo_oa_ptr, &
      mo_cb_ptr, mo_ob_ptr, tol_ortho) bind(C, name="librsbint_state_set_mos") result(rc)
    integer(c_int64_t), value, intent(in) :: state_handle
    integer(c_int32_t), value, intent(in) :: nmo
    type(c_ptr), value, intent(in) :: mo_ca_ptr, mo_oa_ptr, mo_cb_ptr, mo_ob_ptr
    real(c_double), value, intent(in) :: tol_ortho

    type(c_ptr) :: stp
    type(electronic_state_t), pointer :: st
    real(c_double), pointer :: ca_raw(:), oa_raw(:), cb_raw(:), ob_raw(:)
    real(dp), allocatable :: ca(:,:), cb(:,:), ob(:)
    real(dp) :: tol
    integer(i32) :: nao, i, j, istat
    logical :: has_cb, has_ob
    type(error_t) :: err

    call clear_last_error()
    has_cb = c_associated(mo_cb_ptr)
    has_ob = c_associated(mo_ob_ptr)
    if (nmo <= 0_c_int32_t .or. .not. c_associated(mo_ca_ptr) .or. .not. c_associated(mo_oa_ptr)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid arguments to librsbint_state_set_mos")
      rc = fail_rc(err); return
    end if
    if (has_cb .neqv. has_ob) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Both mo_coeff_beta and mo_occ_beta must be provided or NULL")
      rc = fail_rc(err); return
    end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE, stp, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(stp, st)

    nao = st%nao
    call c_f_pointer(mo_ca_ptr, ca_raw, [int(nao) * int(nmo)])
    call c_f_pointer(mo_oa_ptr, oa_raw, [int(nmo)])

    allocate(ca(nao, nmo), cb(nao, nmo), ob(nmo), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MO workspace")
      rc = fail_rc(err); return
    end if

    do i = 1_i32, nao
      do j = 1_i32, nmo
        ca(i, j) = real(ca_raw((i - 1_i32) * int(nmo, i32) + j), dp)
      end do
    end do

    tol = max(1.0e-12_dp, real(tol_ortho, dp))
    call check_mo_orthonormality(st%overlap, ca, tol, "alpha", err)
    if (.not. err%is_ok()) then
      deallocate(ca, cb, ob); rc = fail_rc(err); return
    end if

    if (has_cb) then
      call c_f_pointer(mo_cb_ptr, cb_raw, [int(nao) * int(nmo)])
      call c_f_pointer(mo_ob_ptr, ob_raw, [int(nmo)])
      do i = 1_i32, nao
        do j = 1_i32, nmo
          cb(i, j) = real(cb_raw((i - 1_i32) * int(nmo, i32) + j), dp)
        end do
      end do
      ob = real(ob_raw(1:nmo), dp)
      call check_mo_orthonormality(st%overlap, cb, tol, "beta", err)
      if (.not. err%is_ok()) then
        deallocate(ca, cb, ob); rc = fail_rc(err); return
      end if
    else
      cb = ca
      ob = real(oa_raw(1:nmo), dp)
    end if

    if (allocated(st%mo_coeff_alpha)) deallocate(st%mo_coeff_alpha)
    if (allocated(st%mo_occ_alpha))   deallocate(st%mo_occ_alpha)
    if (allocated(st%mo_coeff_beta))  deallocate(st%mo_coeff_beta)
    if (allocated(st%mo_occ_beta))    deallocate(st%mo_occ_beta)

    st%nmo    = int(nmo, i32)
    st%has_mo = .true.
    allocate(st%mo_coeff_alpha(nao, nmo), st%mo_occ_alpha(nmo), &
             st%mo_coeff_beta(nao, nmo),  st%mo_occ_beta(nmo))
    st%mo_coeff_alpha = ca
    st%mo_occ_alpha   = real(oa_raw(1:nmo), dp)
    st%mo_coeff_beta  = cb
    st%mo_occ_beta    = ob

    if (global_mpi_ctx%enabled .and. global_mpi_ctx%nprocs > 1_i32) then
      call mpi_bcast_2d_dp(global_mpi_ctx, st%mo_coeff_alpha, err)
      if (err%is_ok()) call mpi_bcast_1d_dp(global_mpi_ctx, st%mo_occ_alpha, err)
      if (err%is_ok()) call mpi_bcast_2d_dp(global_mpi_ctx, st%mo_coeff_beta, err)
      if (err%is_ok()) call mpi_bcast_1d_dp(global_mpi_ctx, st%mo_occ_beta, err)
      if (.not. err%is_ok()) then
        deallocate(ca, cb, ob); rc = fail_rc(err); return
      end if
    end if

    call state_cache_occ_mos(st)
    deallocate(ca, cb, ob)
    rc = LIBRSBINT_OK
  end function c_state_set_mos

  ! ---------------- Field evaluation ----------------

  integer(c_int32_t) function librsbint_eval_ao(basis_handle, npts, pts_bohr, &
      ao_val_ptr, ao_grad_ptr, ao_lap_ptr) bind(C, name="librsbint_eval_ao") result(rc)
    integer(c_int64_t), value, intent(in) :: basis_handle
    integer(c_int32_t), value, intent(in) :: npts
    type(c_ptr), value, intent(in) :: pts_bohr, ao_val_ptr, ao_grad_ptr, ao_lap_ptr

    type(c_ptr) :: ptr
    type(gaussian_basis_t), pointer :: bas
    real(c_double), pointer :: pts(:,:), val(:,:), grad(:,:,:), lap(:,:)
    type(error_t) :: err
    logical :: has_grad, has_lap

    call clear_last_error()
    if (npts <= 0_c_int32_t .or. .not. c_associated(pts_bohr) .or. .not. c_associated(ao_val_ptr)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid arguments to librsbint_eval_ao")
      rc = fail_rc(err); return
    end if
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS, ptr, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(ptr, bas)
    call c_f_pointer(pts_bohr, pts, [3, int(npts)])
    call c_f_pointer(ao_val_ptr, val, [int(bas%nao), int(npts)])

    has_grad = c_associated(ao_grad_ptr)
    has_lap  = c_associated(ao_lap_ptr)
    if (has_grad .and. has_lap) then
      call c_f_pointer(ao_grad_ptr, grad, [int(bas%nao), int(npts), 3])
      call c_f_pointer(ao_lap_ptr,  lap,  [int(bas%nao), int(npts)])
      call eval_ao_batch(bas, pts, val, ao_grad=grad, ao_lap=lap)
    else if (has_grad) then
      call c_f_pointer(ao_grad_ptr, grad, [int(bas%nao), int(npts), 3])
      call eval_ao_batch(bas, pts, val, ao_grad=grad)
    else if (has_lap) then
      call c_f_pointer(ao_lap_ptr, lap, [int(bas%nao), int(npts)])
      call eval_ao_batch(bas, pts, val, ao_lap=lap)
    else
      call eval_ao_batch(bas, pts, val)
    end if
    rc = LIBRSBINT_OK
  end function librsbint_eval_ao

  integer(c_int32_t) function librsbint_eval_density_fields(basis_handle, state_handle, &
      npts, pts_bohr, rho_a_ptr, rho_b_ptr, grad_tot_ptr, tau_tot_ptr, lap_tot_ptr, elf_ptr) &
      bind(C, name="librsbint_eval_density_fields") result(rc)
    integer(c_int64_t), value, intent(in) :: basis_handle, state_handle
    integer(c_int32_t), value, intent(in) :: npts
    type(c_ptr), value, intent(in) :: pts_bohr, rho_a_ptr, rho_b_ptr
    type(c_ptr), value, intent(in) :: grad_tot_ptr, tau_tot_ptr, lap_tot_ptr, elf_ptr

    type(c_ptr) :: bptr, sptr
    type(gaussian_basis_t), pointer :: bas
    type(electronic_state_t), pointer :: st
    real(c_double), pointer :: pts(:,:), ra(:), rb(:), gtot(:,:), ttot(:), ltot(:), elfv(:)
    real(dp), allocatable :: ga(:,:), gb(:,:), ta(:), tb(:), la(:), lb(:)
    type(error_t) :: err
    logical :: need_grad, need_tau, need_lap, need_elf, masked
    integer(i32) :: q

    call clear_last_error()
    if (npts <= 0_c_int32_t .or. .not. c_associated(pts_bohr) .or. &
        .not. c_associated(rho_a_ptr) .or. .not. c_associated(rho_b_ptr)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid arguments to librsbint_eval_density_fields")
      rc = fail_rc(err); return
    end if

    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE, sptr, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(sptr, st)
    if (basis_handle == 0_c_int64_t .and. st%repr_kind == REPR_GRID) then
      bas => empty_basis_dummy
    else
      call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS, bptr, err)
      if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
      call c_f_pointer(bptr, bas)
      if (bas%nao /= st%nao) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Basis and state nao mismatch")
        rc = fail_rc(err); return
      end if
    end if

    call c_f_pointer(pts_bohr,  pts, [3, int(npts)])
    call c_f_pointer(rho_a_ptr, ra,  [int(npts)])
    call c_f_pointer(rho_b_ptr, rb,  [int(npts)])

    need_elf  = c_associated(elf_ptr)
    need_grad = c_associated(grad_tot_ptr) .or. need_elf
    need_tau  = c_associated(tau_tot_ptr)  .or. need_elf
    need_lap  = c_associated(lap_tot_ptr)

    if (need_grad) allocate(ga(3, npts), gb(3, npts))
    if (need_tau)  allocate(ta(npts), tb(npts))
    if (need_lap)  allocate(la(npts), lb(npts))

    call eval_density_batch(bas, st, pts, ra, rb, grad_a=ga, grad_b=gb, &
                            tau_a=ta, tau_b=tb, lap_a=la, lap_b=lb)

    if (c_associated(grad_tot_ptr)) then
      call c_f_pointer(grad_tot_ptr, gtot, [3, int(npts)])
      gtot = ga + gb
    end if
    if (c_associated(tau_tot_ptr)) then
      call c_f_pointer(tau_tot_ptr, ttot, [int(npts)])
      ttot = ta + tb
    end if
    if (c_associated(lap_tot_ptr)) then
      call c_f_pointer(lap_tot_ptr, ltot, [int(npts)])
      ltot = la + lb
    end if
    if (need_elf) then
      call c_f_pointer(elf_ptr, elfv, [int(npts)])
      do q = 1_i32, int(npts, i32)
        call elf_from_spin_ingredients(ra(q), rb(q), ga(:, q), gb(:, q), ta(q), tb(q), &
                                       ELF_DEFAULT_RHO_MIN, ELF_DEFAULT_REG_EPS, elfv(q), masked)
      end do
    end if
    rc = LIBRSBINT_OK
  end function librsbint_eval_density_fields

  integer(c_int32_t) function c_set_iqa_options(localize_mos, eps_screen, max_memory_mb, fmm_batch_cap) &
      bind(C, name="librsbint_set_iqa_options") result(rc)
    integer(c_int32_t), value, intent(in) :: localize_mos, fmm_batch_cap
    real(c_double),     value, intent(in) :: eps_screen
    integer(c_int64_t), value, intent(in) :: max_memory_mb

    call clear_last_error()
    global_cfg%localize_mos  = (localize_mos /= 0_c_int32_t)
    global_cfg%eps_screen    = max(0.0_dp, real(eps_screen, dp))
    if (max_memory_mb > 0_c_int64_t) global_cfg%max_memory_mb = int(max_memory_mb, i64)
    if (fmm_batch_cap > 0_c_int32_t) global_cfg%fmm_batch_cap = int(fmm_batch_cap, i32)
    rc = LIBRSBINT_OK
  end function c_set_iqa_options

  integer(c_int32_t) function c_set_advanced_options(cutcell_mode, rule_family, &
      use_beta_spheres, use_tail_frusta, use_multipole_farfield, use_analytic_rowsum, &
      isdf_mode, isdf_rank_factor) bind(C, name="librsbint_set_advanced_options") result(rc)
    integer(c_int32_t), value, intent(in) :: cutcell_mode, rule_family
    integer(c_int32_t), value, intent(in) :: use_beta_spheres, use_tail_frusta
    integer(c_int32_t), value, intent(in) :: use_multipole_farfield, use_analytic_rowsum, isdf_mode
    real(c_double),     value, intent(in) :: isdf_rank_factor

    call clear_last_error()
    if (cutcell_mode >= 0_c_int32_t .and. cutcell_mode <= 2_c_int32_t) then
      global_cfg%cutcell_mode = int(cutcell_mode, i32)
    end if
    if (rule_family >= 0_c_int32_t .and. rule_family <= 1_c_int32_t) then
      global_cfg%rule_family = int(rule_family, i32)
    end if
    if (use_beta_spheres >= 0_c_int32_t)       global_cfg%use_beta_spheres       = (use_beta_spheres /= 0_c_int32_t)
    if (use_tail_frusta >= 0_c_int32_t)        global_cfg%use_tail_frusta        = (use_tail_frusta /= 0_c_int32_t)
    if (use_multipole_farfield == -999_c_int32_t) continue ! kept for signature stability
    if (use_analytic_rowsum >= 0_c_int32_t)    global_cfg%use_analytic_rowsum    = (use_analytic_rowsum /= 0_c_int32_t)
    if (isdf_mode >= 0_c_int32_t .and. isdf_mode <= 2_c_int32_t) then
      global_cfg%isdf_mode = int(isdf_mode, i32)
    end if
    if (real(isdf_rank_factor, dp) > 0.0_dp) global_cfg%isdf_rank_factor = real(isdf_rank_factor, dp)
    rc = LIBRSBINT_OK
  end function c_set_advanced_options

  integer(c_int32_t) function c_get_last_perf(timings_out, counts_out) &
      bind(C, name="librsbint_get_last_perf") result(rc)
    real(c_double),     intent(out) :: timings_out(8)
    integer(c_int64_t), intent(out) :: counts_out(3)

    call clear_last_error()
    timings_out(1) = real(last_perf%t_1e,        c_double)
    timings_out(2) = real(last_perf%t_coulomb,   c_double)
    timings_out(3) = real(last_perf%t_fmm_solve, c_double)
    timings_out(4) = real(last_perf%t_nearfield, c_double)
    timings_out(5) = real(last_perf%t_localize,  c_double)
    timings_out(6) = real(last_perf%t_exchange,  c_double)
    timings_out(7) = real(last_perf%t_xc,        c_double)
    timings_out(8) = real(last_perf%t_total,     c_double)

    counts_out(1)  = int(last_perf%n_fmm_calls,  c_int64_t)
    counts_out(2)  = int(last_perf%n_pairs,      c_int64_t)
    counts_out(3)  = int(last_perf%n_pairs_kept, c_int64_t)
    rc = LIBRSBINT_OK
  end function c_get_last_perf

  integer(c_int32_t) function c_set_basin_groups(n_raw, raw_ids_ptr, raw_map_ptr, n_groups) &
      bind(C, name="librsbint_set_basin_groups") result(rc)
    integer(c_int32_t), value, intent(in) :: n_raw, n_groups
    type(c_ptr),        value, intent(in) :: raw_ids_ptr, raw_map_ptr
    integer(c_int64_t), pointer :: rids(:)
    integer(c_int32_t), pointer :: rmap(:)
    integer(i32) :: i
    integer(i32), allocatable :: ord(:), tmp_map(:)
    integer(i64), allocatable :: tmp_ids(:)
    real(dp),     allocatable :: keys(:)
    type(error_t) :: err

    call clear_last_error()
    if (allocated(grp_raw_ids))      deallocate(grp_raw_ids)
    if (allocated(grp_raw_to_group)) deallocate(grp_raw_to_group)
    has_basin_groups = .false.
    grp_n_raw        = 0_i32
    grp_n_groups     = 0_i32

    if (n_raw <= 0_c_int32_t .or. n_groups <= 0_c_int32_t .or. &
        .not. c_associated(raw_ids_ptr) .or. .not. c_associated(raw_map_ptr)) then
      rc = LIBRSBINT_OK
      return
    end if

    call c_f_pointer(raw_ids_ptr, rids, [int(n_raw)])
    call c_f_pointer(raw_map_ptr, rmap, [int(n_raw)])

    grp_n_raw    = int(n_raw, i32)
    grp_n_groups = int(n_groups, i32)
    allocate(grp_raw_ids(grp_n_raw), grp_raw_to_group(grp_n_raw))
    do i = 1_i32, grp_n_raw
      grp_raw_ids(i)      = int(rids(i), i64)
      grp_raw_to_group(i) = int(rmap(i), i32)
      if (grp_raw_to_group(i) < 1_i32 .or. grp_raw_to_group(i) > grp_n_groups) then
        deallocate(grp_raw_ids, grp_raw_to_group)
        grp_n_raw = 0_i32; grp_n_groups = 0_i32
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Group slot out of range [1, n_groups] in librsbint_set_basin_groups")
        rc = fail_rc(err); return
      end if
    end do

    if (grp_n_raw > 1_i32) then
      allocate(ord(grp_n_raw), keys(grp_n_raw), tmp_ids(grp_n_raw), tmp_map(grp_n_raw))
      do i = 1_i32, grp_n_raw
        ord(i)  = i
        keys(i) = real(grp_raw_ids(i), dp)
      end do
      call sort_indices_by_dp(ord, keys, descending=.false.)
      do i = 1_i32, grp_n_raw
        tmp_ids(i) = grp_raw_ids(ord(i))
        tmp_map(i) = grp_raw_to_group(ord(i))
      end do
      grp_raw_ids      = tmp_ids
      grp_raw_to_group = tmp_map
      deallocate(ord, keys, tmp_ids, tmp_map)
    end if

    has_basin_groups = .true.
    rc = LIBRSBINT_OK
  end function c_set_basin_groups

  integer(c_int32_t) function c_system_symmetry(sys_handle, tol_bohr, pg_buf, pg_buf_len, &
      out_order, out_symmetry_number, out_n_ops, out_n_atom_orbits, atom_is_rep_ptr) &
      bind(C, name="librsbint_system_symmetry") result(rc)
    integer(c_int64_t), value, intent(in) :: sys_handle
    real(c_double),     value, intent(in) :: tol_bohr
    character(kind=c_char),    intent(out) :: pg_buf(*)
    integer(c_int32_t), value, intent(in) :: pg_buf_len
    integer(c_int32_t),        intent(out) :: out_order, out_symmetry_number
    integer(c_int32_t),        intent(out) :: out_n_ops, out_n_atom_orbits
    type(c_ptr),        value, intent(in) :: atom_is_rep_ptr

    type(c_ptr) :: sp
    type(system_t), pointer :: sys
    type(molsymm_info_t) :: info
    type(error_t) :: err
    integer(c_int32_t), pointer :: rep_out(:)
    integer(i32) :: i

    call clear_last_error()
    out_order           = 1_c_int32_t
    out_symmetry_number = 1_c_int32_t
    out_n_ops           = 0_c_int32_t
    out_n_atom_orbits   = 0_c_int32_t
    if (pg_buf_len <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "pg_buf_len must be positive")
      rc = fail_rc(err); return
    end if
    call copy_f_to_c_str("C1", pg_buf, pg_buf_len)

    call handle_lookup(int(sys_handle, i64), HANDLE_KIND_SYSTEM, sp, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(sp, sys)

    call molsymm_analyze_system(sys%natom, sys%atomic_numbers, sys%coords, &
                                real(tol_bohr, dp), info, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    call copy_f_to_c_str(trim(info%point_group), pg_buf, pg_buf_len)
    out_order           = int(info%order, c_int32_t)
    out_symmetry_number = int(info%symmetry_number, c_int32_t)
    out_n_ops           = int(info%n_ops, c_int32_t)
    out_n_atom_orbits   = int(info%n_atom_orbits, c_int32_t)

    if (c_associated(atom_is_rep_ptr) .and. allocated(info%atom_is_rep) .and. sys%natom > 0_i32) then
      call c_f_pointer(atom_is_rep_ptr, rep_out, [int(sys%natom)])
      do i = 1_i32, sys%natom
        rep_out(i) = merge(1_c_int32_t, 0_c_int32_t, info%atom_is_rep(i))
      end do
    end if

    call molsymm_info_clear(info)
    rc = LIBRSBINT_OK
  end function c_system_symmetry

  integer(c_int32_t) function c_set_basin_symmetry(nb, natom, n_ops, basin_ids_ptr, &
      basin_perm_ptr, atom_perm_ptr, op_rot_ptr, origin_ptr) &
      bind(C, name="librsbint_set_basin_symmetry") result(rc)
    integer(c_int32_t), value, intent(in) :: nb, natom, n_ops
    type(c_ptr),        value, intent(in) :: basin_ids_ptr, basin_perm_ptr
    type(c_ptr),        value, intent(in) :: atom_perm_ptr, op_rot_ptr, origin_ptr

    integer(c_int64_t), pointer :: bids_c(:)
    integer(c_int32_t), pointer :: bperm_c(:), aperm_c(:)
    real(c_double),     pointer :: rot_c(:), orig_c(:)
    integer(i64), allocatable :: bids_f(:)
    integer(i32), allocatable :: bperm_f(:,:), aperm_f(:,:)
    real(dp),     allocatable :: rot_f(:,:,:)
    real(dp) :: orig_f(3)
    integer(i32) :: g, a, k, r, c, nb_f, nat_f, nops_f
    type(error_t) :: err

    call clear_last_error()
    call symmetry_clear(global_sym)

    if (nb <= 0_c_int32_t .or. n_ops <= 0_c_int32_t .or. &
        .not. c_associated(basin_ids_ptr) .or. .not. c_associated(basin_perm_ptr) .or. &
        .not. c_associated(op_rot_ptr) .or. .not. c_associated(origin_ptr)) then
      rc = LIBRSBINT_OK
      return
    end if
    if (natom < 0_c_int32_t .or. (natom > 0_c_int32_t .and. .not. c_associated(atom_perm_ptr))) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid atom_perm in librsbint_set_basin_symmetry")
      rc = fail_rc(err); return
    end if

    nb_f   = int(nb, i32)
    nat_f  = int(natom, i32)
    nops_f = int(n_ops, i32)

    call c_f_pointer(basin_ids_ptr,  bids_c,  [int(nb_f)])
    call c_f_pointer(basin_perm_ptr, bperm_c, [int(nops_f * nb_f)])
    call c_f_pointer(op_rot_ptr,     rot_c,   [int(nops_f * 9_i32)])
    call c_f_pointer(origin_ptr,     orig_c,  [3])

    allocate(bids_f(nb_f), bperm_f(nb_f, nops_f), aperm_f(max(1_i32, nat_f), nops_f), &
             rot_f(3, 3, nops_f))
    do a = 1_i32, nb_f
      bids_f(a) = int(bids_c(a), i64)
    end do
    do g = 1_i32, nops_f
      do a = 1_i32, nb_f
        bperm_f(a, g) = int(bperm_c((g - 1_i32) * nb_f + a), i32)
      end do
      do r = 1_i32, 3_i32
        do c = 1_i32, 3_i32
          rot_f(r, c, g) = real(rot_c((g - 1_i32) * 9_i32 + (r - 1_i32) * 3_i32 + c), dp)
        end do
      end do
    end do

    aperm_f = 1_i32
    if (nat_f > 0_i32) then
      call c_f_pointer(atom_perm_ptr, aperm_c, [int(nops_f * nat_f)])
      do g = 1_i32, nops_f
        do k = 1_i32, nat_f
          aperm_f(k, g) = int(aperm_c((g - 1_i32) * nat_f + k), i32)
        end do
      end do
    end if
    orig_f(1) = real(orig_c(1), dp)
    orig_f(2) = real(orig_c(2), dp)
    orig_f(3) = real(orig_c(3), dp)

    call symmetry_init(nb_f, nat_f, nops_f, bids_f, bperm_f, aperm_f, rot_f, orig_f, global_sym, err)
    deallocate(bids_f, bperm_f, aperm_f, rot_f)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    rc = LIBRSBINT_OK
  end function c_set_basin_symmetry

end module librsbint_c_api_core
