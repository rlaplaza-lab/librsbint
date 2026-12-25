module librsbint_c_api
  use, intrinsic :: iso_c_binding
  use librsbint_kinds,      only: dp, i32, i64
  use librsbint_build_info
  use librsbint_errors,     only: error_t, LIBRSBINT_OK, LIBRSBINT_ERR_INVALID_ARG, &
                                  LIBRSBINT_ERR_ALLOC, LIBRSBINT_ERR_UNSUPPORTED, &
                                  record_error, clear_last_error, &
                                  get_last_error, LIBRSBINT_ERR_MSG_LEN
  use librsbint_logging,    only: log_set_level, log_set_rank
  use librsbint_config,     only: runtime_config_t, default_config
  use librsbint_omp_utils,  only: omp_max_threads_safe, compensated_sum_dp
  use librsbint_mpi_context,only: mpi_context_t, mpi_ctx_init, mpi_ctx_finalize
  use librsbint_provenance, only: build_provenance_summary
  use librsbint_handles,    only: HANDLE_KIND_SYSTEM, HANDLE_KIND_BASIS, HANDLE_KIND_STATE, &
                                  HANDLE_KIND_PARTITION, HANDLE_KIND_QUADRATURE, &
                                  handle_registry_init, &
                                  handle_registry_shutdown, handle_register, &
                                  handle_lookup, handle_destroy, handle_active_count
  use librsbint_basis,      only: gaussian_basis_t, basis_build, basis_atom_nuclear_h_targets
  use librsbint_gaussian_eval, only: eval_ao_batch
  use librsbint_orbitals,   only: electronic_state_t, state_build, state_cache_occ_mos
  use librsbint_density,    only: eval_density_batch
  use librsbint_elf,        only: eval_elf_batch
  use librsbint_field_api,  only: field_t, FIELD_RHO, FIELD_RHO_ALPHA, FIELD_RHO_BETA, &
                                  FIELD_TAU, FIELD_LAP_RHO, FIELD_ELF, FIELD_NEG_LAP_RHO, &
                                  field_make_electronic
  use librsbint_partition,  only: partition_t, PART_KIND_QTAIM, PART_KIND_ELF, &
                                  PART_KIND_GRADIENT_FIELD, &
                                  partition_make_implicit, partition_make_boolean
  use librsbint_attractors, only: partition_from_field
  use librsbint_classifier, only: classify_points_batch
  use librsbint_adaptive,   only: quadrature_t, build_adaptive_quadrature
  use librsbint_one_electron, only: one_electron_results_t, select_molecular_domain, &
                                    integrate_one_electron
  use librsbint_coulomb_direct, only: compute_direct_coulomb_matrix
  use librsbint_fmm_adapter,    only: compute_fmm_coulomb_matrix
  use librsbint_orbital_products, only: compute_basin_overlaps_and_deloc
  use librsbint_exchange_hf,    only: compute_hf_exchange_matrix
  use librsbint_two_electron,   only: compute_hf_two_electron
  use librsbint_rdm,            only: rdm2_factors_t, rdm2_diagnostics_t, rdm2_validate_and_factorize, &
                                      compute_rdm2_basin_matrix, compute_cas_rdm2_xc_matrix
  use librsbint_libxc_adapter,  only: xc_functional_t, libxc_get_version, xc_functional_init
  use librsbint_ks_energy,      only: integrate_semilocal_xc
  use librsbint_pendas_2016,    only: dft_iqa_xc_t, compute_pendas_2016_partition
  use librsbint_assembly,       only: iqa_results_t, assemble_hf_iqa, assemble_dft_iqa, &
                                      assemble_rdm2_iqa
  use librsbint_timers,         only: perf_counters_t, wall_time_sec, peak_rss_mb
  use librsbint_labels,     only: CLASS_OK
  implicit none
  private

  type, public :: system_t
    integer(i32) :: natom = 0_i32
    integer(i32), allocatable :: atomic_numbers(:)
    real(dp),     allocatable :: nuclear_charges(:)
    real(dp),     allocatable :: coords(:,:)  ! (3, natom), bohr
    real(dp)     :: net_charge = 0.0_dp
    integer(i32) :: spin_mult  = 1_i32
    real(dp)     :: v_nn       = 0.0_dp
  end type system_t

  type(mpi_context_t)    :: global_mpi_ctx
  type(runtime_config_t) :: global_cfg
  type(perf_counters_t)  :: last_perf
  logical                :: lib_initialized = .false.
  logical                :: has_basin_groups = .false.
  integer(i32)           :: grp_n_raw = 0_i32, grp_n_groups = 0_i32
  integer(i64), allocatable :: grp_raw_ids(:)
  integer(i32), allocatable :: grp_raw_to_group(:)

  public :: system_compute_vnn, system_dtor
  public :: librsbint_init, librsbint_finalize, librsbint_version, librsbint_features, &
            librsbint_build_summary, librsbint_last_error, librsbint_set_log_level, &
            librsbint_mpi_rank_size, librsbint_omp_max_threads, librsbint_destroy_handle, &
            librsbint_active_handles, librsbint_create_system, librsbint_system_nuclear_repulsion, &
            librsbint_system_natom, librsbint_compensated_sum, librsbint_create_basis, &
            librsbint_basis_nao, librsbint_create_state, librsbint_eval_ao, &
            librsbint_eval_density_fields, librsbint_create_partition_qtaim, &
            librsbint_create_partition_elf, librsbint_create_partition_field, &
            librsbint_create_partition_implicit, &
            librsbint_create_partition_boolean, librsbint_partition_nbasins, &
            librsbint_partition_attractors, librsbint_classify_points, &
            librsbint_build_quadrature_electronic, librsbint_quadrature_info, &
            librsbint_integrate_1e, c_direct_coulomb, c_coulomb_matrix, c_state_set_mos, &
            c_hf_exchange, c_run_hf_iqa, c_libxc_version, c_run_dft_iqa, c_run_rdm2_iqa, &
            c_basin_overlaps, c_set_iqa_options, c_get_last_perf, c_set_basin_groups, &
            c_run_cas_rdm2_iqa

contains

  subroutine copy_f_to_c_str(fstr, cbuf, buf_len)
    character(len=*), intent(in) :: fstr
    character(kind=c_char), intent(out) :: cbuf(*)
    integer(c_int32_t), intent(in) :: buf_len
    integer :: ncopy, i

    if (buf_len <= 0) return
    ncopy = min(len_trim(fstr), int(buf_len) - 1)
    do i = 1, ncopy
      cbuf(i) = fstr(i:i)
    end do
    cbuf(ncopy + 1) = c_null_char
  end subroutine copy_f_to_c_str

  pure real(dp) function system_compute_vnn(natom, z, coords) result(vnn)
    integer(i32), intent(in) :: natom
    real(dp), intent(in)     :: z(natom), coords(3, natom)
    integer(i32) :: i, j
    real(dp) :: dx, dy, dz, r

    vnn = 0.0_dp
    do i = 1_i32, natom - 1_i32
      do j = i + 1_i32, natom
        dx = coords(1, i) - coords(1, j)
        dy = coords(2, i) - coords(2, j)
        dz = coords(3, i) - coords(3, j)
        r = sqrt(dx*dx + dy*dy + dz*dz)
        if (r > 0.0_dp) then
          vnn = vnn + z(i) * z(j) / r
        end if
      end do
    end do
  end function system_compute_vnn

  subroutine system_dtor(ptr)
    type(c_ptr), intent(inout) :: ptr
    type(system_t), pointer :: sys
    if (c_associated(ptr)) then
      call c_f_pointer(ptr, sys)
      deallocate(sys)
      ptr = c_null_ptr
    end if
  end subroutine system_dtor

  integer(c_int32_t) function librsbint_init() bind(C, name="librsbint_init") result(rc)
    type(error_t) :: err
    call clear_last_error()
    if (.not. lib_initialized) then
      global_cfg = default_config()
      call handle_registry_init()
      call mpi_ctx_init(global_mpi_ctx, err)
      if (.not. err%is_ok()) then
        call record_error(err)
        rc = err%code
        return
      end if
      call log_set_rank(global_mpi_ctx%rank)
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
    if (lib_initialized) then
      call handle_registry_shutdown()
      call mpi_ctx_finalize(global_mpi_ctx, err)
      lib_initialized = .false.
      if (.not. err%is_ok()) then
        call record_error(err)
        rc = err%code
        return
      end if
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
    if (LIBRSBINT_HAS_HDF5)   mask = ior(mask, 4_c_int32_t)
    if (LIBRSBINT_HAS_FMM3D)  mask = ior(mask, 8_c_int32_t)
    if (LIBRSBINT_HAS_LIBXC)  mask = ior(mask, 16_c_int32_t)
    rc = LIBRSBINT_OK
  end function librsbint_features

  integer(c_int32_t) function librsbint_build_summary(buf, buf_len) &
      bind(C, name="librsbint_build_summary") result(rc)
    character(kind=c_char), intent(out) :: buf(*)
    integer(c_int32_t), value, intent(in) :: buf_len
    character(len=256) :: summary
    call clear_last_error()
    if (buf_len <= 0_c_int32_t) then
      rc = LIBRSBINT_ERR_INVALID_ARG
      return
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

  integer(c_int32_t) function librsbint_set_log_level(level) &
      bind(C, name="librsbint_set_log_level") result(rc)
    integer(c_int32_t), value, intent(in) :: level
    call log_set_level(int(level, i32))
    rc = LIBRSBINT_OK
  end function librsbint_set_log_level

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
    if (.not. err%is_ok()) call record_error(err)
    rc = int(err%code, c_int32_t)
  end function librsbint_destroy_handle

  integer(c_int32_t) function librsbint_active_handles(count) &
      bind(C, name="librsbint_active_handles") result(rc)
    integer(c_int32_t), intent(out) :: count
    count = int(handle_active_count(), c_int32_t)
    rc = LIBRSBINT_OK
  end function librsbint_active_handles

  integer(c_int32_t) function librsbint_create_system(natom, atomic_numbers, &
      nuclear_charges, coords_bohr, net_charge, spin_mult, out_handle) &
      bind(C, name="librsbint_create_system") result(rc)
    integer(c_int32_t), value, intent(in) :: natom, spin_mult
    integer(c_int32_t), intent(in) :: atomic_numbers(*)
    real(c_double),     intent(in) :: nuclear_charges(*)
    real(c_double),     intent(in) :: coords_bohr(*)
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
      call record_error(err)
      rc = int(err%code, c_int32_t)
      return
    end if

    allocate(sys, stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate system_t")
      call record_error(err)
      rc = int(err%code, c_int32_t)
      return
    end if

    sys%natom = int(natom, i32)
    sys%net_charge = real(net_charge, dp)
    sys%spin_mult  = int(spin_mult, i32)
    allocate(sys%atomic_numbers(sys%natom), sys%nuclear_charges(sys%natom), &
             sys%coords(3, sys%natom), stat=istat)
    if (istat /= 0) then
      deallocate(sys)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate system arrays")
      call record_error(err)
      rc = int(err%code, c_int32_t)
      return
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
        call record_error(err)
        rc = int(err%code, c_int32_t)
        return
      end if
    end do

    ! Validate distinct nuclear positions
    do i = 1_i32, sys%natom - 1_i32
      do j = i + 1_i32, sys%natom
        dx = sys%coords(1, i) - sys%coords(1, j)
        dy = sys%coords(2, i) - sys%coords(2, j)
        dz = sys%coords(3, i) - sys%coords(3, j)
        r2 = dx*dx + dy*dy + dz*dz
        if (r2 < 1.0e-12_dp) then
          deallocate(sys)
          call err%set(LIBRSBINT_ERR_INVALID_ARG, "Coincident nuclear coordinates detected")
          call record_error(err)
          rc = int(err%code, c_int32_t)
          return
        end if
      end do
    end do

    sys%v_nn = system_compute_vnn(sys%natom, sys%nuclear_charges, sys%coords)
    call handle_register(c_loc(sys), HANDLE_KIND_SYSTEM, system_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(sys)
      call record_error(err)
      rc = int(err%code, c_int32_t)
      return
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
    if (.not. err%is_ok()) then
      call record_error(err)
      rc = int(err%code, c_int32_t)
      return
    end if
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
    if (.not. err%is_ok()) then
      call record_error(err)
      rc = int(err%code, c_int32_t)
      return
    end if
    call c_f_pointer(ptr, sys)
    natom = int(sys%natom, c_int32_t)
    rc = LIBRSBINT_OK
  end function librsbint_system_natom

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
      call record_error(err)
      rc = int(err%code, c_int32_t)
      return
    end if
    if (n == 0_c_int64_t) then
      rc = LIBRSBINT_OK
      return
    end if
    out_sum = real(compensated_sum_dp(values(1:n)), c_double)
    rc = LIBRSBINT_OK
  end function librsbint_compensated_sum

  subroutine basis_dtor(ptr)
    type(c_ptr), intent(inout) :: ptr
    type(gaussian_basis_t), pointer :: bas
    if (c_associated(ptr)) then
      call c_f_pointer(ptr, bas)
      deallocate(bas)
      ptr = c_null_ptr
    end if
  end subroutine basis_dtor

  subroutine state_dtor(ptr)
    type(c_ptr), intent(inout) :: ptr
    type(electronic_state_t), pointer :: st
    if (c_associated(ptr)) then
      call c_f_pointer(ptr, st)
      deallocate(st)
      ptr = c_null_ptr
    end if
  end subroutine state_dtor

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
      call record_error(err)
      rc = int(err%code, c_int32_t)
      return
    end if

    allocate(bas, coords(3, natom), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate gaussian_basis_t")
      call record_error(err)
      rc = int(err%code, c_int32_t)
      return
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
      deallocate(bas)
      call record_error(err)
      rc = int(err%code, c_int32_t)
      return
    end if

    call handle_register(c_loc(bas), HANDLE_KIND_BASIS, basis_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(bas)
      call record_error(err)
      rc = int(err%code, c_int32_t)
      return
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
    if (.not. err%is_ok()) then
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if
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
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    allocate(st, s_mat(nao, nao), da(nao, nao), db(nao, nao), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate electronic_state_t")
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    do j = 1_i32, nao
      do i = 1_i32, nao
        s_mat(i, j) = real(overlap((i - 1)*nao + j), dp)
        da(i, j)    = real(dm_alpha((i - 1)*nao + j), dp)
        db(i, j)    = real(dm_beta((i - 1)*nao + j), dp)
      end do
    end do

    call state_build(int(nao, i32), s_mat, da, db, real(n_alpha, dp), real(n_beta, dp), &
                     (is_restricted /= 0_c_int32_t), (is_complex /= 0_c_int32_t), &
                     st, err, tol_norm=real(tol_norm, dp))
    deallocate(s_mat, da, db)
    if (.not. err%is_ok()) then
      deallocate(st); call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    call handle_register(c_loc(st), HANDLE_KIND_STATE, state_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(st); call record_error(err); rc = int(err%code, c_int32_t); return
    end if
    rc = LIBRSBINT_OK
  end function librsbint_create_state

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
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS, ptr, err)
    if (.not. err%is_ok()) then
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if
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

    call clear_last_error()
    if (npts <= 0_c_int32_t .or. .not. c_associated(pts_bohr) .or. &
        .not. c_associated(rho_a_ptr) .or. .not. c_associated(rho_b_ptr)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid arguments to librsbint_eval_density_fields")
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS, bptr, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE, sptr, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    call c_f_pointer(bptr, bas)
    call c_f_pointer(sptr, st)
    if (bas%nao /= st%nao) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Basis and state nao mismatch")
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    call c_f_pointer(pts_bohr,  pts, [3, int(npts)])
    call c_f_pointer(rho_a_ptr, ra,  [int(npts)])
    call c_f_pointer(rho_b_ptr, rb,  [int(npts)])

    allocate(ga(3, npts), gb(3, npts), ta(npts), tb(npts), la(npts), lb(npts))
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
    if (c_associated(elf_ptr)) then
      call c_f_pointer(elf_ptr, elfv, [int(npts)])
      call eval_elf_batch(bas, st, pts, elfv)
    end if

    deallocate(ga, gb, ta, tb, la, lb)
    rc = LIBRSBINT_OK
  end function librsbint_eval_density_fields

  ! Wrapper owning an optional field_t alongside partition_t so C ABI lifetime is clean
  subroutine partition_dtor(ptr)
    type(c_ptr), intent(inout) :: ptr
    type(partition_t), pointer :: part
    if (c_associated(ptr)) then
      call c_f_pointer(ptr, part)
      if (associated(part%field)) then
        deallocate(part%field)
        nullify(part%field)
      end if
      deallocate(part)
      ptr = c_null_ptr
    end if
  end subroutine partition_dtor

  integer(c_int32_t) function create_electronic_partition(part_kind, field_kind, &
      sys_handle, basis_handle, state_handle, bbox_min, bbox_max, ngrid_axis, out_handle) result(rc)
    integer(i32), intent(in) :: part_kind, field_kind
    integer(c_int64_t), value, intent(in) :: sys_handle, basis_handle, state_handle
    real(c_double), intent(in) :: bbox_min(3), bbox_max(3)
    integer(c_int32_t), value, intent(in) :: ngrid_axis
    integer(c_int64_t), intent(out) :: out_handle

    type(c_ptr) :: sys_p, bas_p, st_p
    type(system_t), pointer :: sys
    type(gaussian_basis_t), pointer :: bas
    type(electronic_state_t), pointer :: st
    type(field_t), pointer :: fld
    type(partition_t), pointer :: part
    type(error_t) :: err
    integer :: istat

    call clear_last_error()
    out_handle = 0_c_int64_t

    call handle_lookup(int(sys_handle, i64), HANDLE_KIND_SYSTEM, sys_p, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS, bas_p, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE, st_p, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    call c_f_pointer(sys_p, sys)
    call c_f_pointer(bas_p, bas)
    call c_f_pointer(st_p, st)

    allocate(fld, part, stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate field/partition")
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    call field_make_electronic(field_kind, bas, st, fld, err)
    if (.not. err%is_ok()) then
      deallocate(fld, part); call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    call partition_from_field(part_kind, fld, real(bbox_min, dp), real(bbox_max, dp), &
                              part, err, nuc_coords=sys%coords, ngrid_axis=int(ngrid_axis, i32))
    if (.not. err%is_ok()) then
      deallocate(fld, part); call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    call handle_register(c_loc(part), HANDLE_KIND_PARTITION, partition_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(fld, part); call record_error(err); rc = int(err%code, c_int32_t); return
    end if
    rc = LIBRSBINT_OK
  end function create_electronic_partition

  integer(c_int32_t) function librsbint_create_partition_qtaim(sys_handle, basis_handle, &
      state_handle, bbox_min, bbox_max, ngrid_axis, out_handle) &
      bind(C, name="librsbint_create_partition_qtaim") result(rc)
    integer(c_int64_t), value, intent(in) :: sys_handle, basis_handle, state_handle
    real(c_double), intent(in) :: bbox_min(3), bbox_max(3)
    integer(c_int32_t), value, intent(in) :: ngrid_axis
    integer(c_int64_t), intent(out) :: out_handle
    rc = create_electronic_partition(PART_KIND_QTAIM, FIELD_RHO, sys_handle, basis_handle, &
                                     state_handle, bbox_min, bbox_max, ngrid_axis, out_handle)
  end function librsbint_create_partition_qtaim

  integer(c_int32_t) function librsbint_create_partition_elf(sys_handle, basis_handle, &
      state_handle, bbox_min, bbox_max, ngrid_axis, out_handle) &
      bind(C, name="librsbint_create_partition_elf") result(rc)
    integer(c_int64_t), value, intent(in) :: sys_handle, basis_handle, state_handle
    real(c_double), intent(in) :: bbox_min(3), bbox_max(3)
    integer(c_int32_t), value, intent(in) :: ngrid_axis
    integer(c_int64_t), intent(out) :: out_handle
    rc = create_electronic_partition(PART_KIND_ELF, FIELD_ELF, sys_handle, basis_handle, &
                                     state_handle, bbox_min, bbox_max, ngrid_axis, out_handle)
  end function librsbint_create_partition_elf

  integer(c_int32_t) function librsbint_create_partition_field(field_kind, sys_handle, &
      basis_handle, state_handle, bbox_min, bbox_max, ngrid_axis, out_handle) &
      bind(C, name="librsbint_create_partition_field") result(rc)
    integer(c_int32_t), value, intent(in) :: field_kind
    integer(c_int64_t), value, intent(in) :: sys_handle, basis_handle, state_handle
    real(c_double), intent(in) :: bbox_min(3), bbox_max(3)
    integer(c_int32_t), value, intent(in) :: ngrid_axis
    integer(c_int64_t), intent(out) :: out_handle
    integer(i32) :: fk, pk
    type(error_t) :: err

    fk = int(field_kind, i32)
    select case (fk)
    case (FIELD_RHO)
      pk = PART_KIND_QTAIM
    case (FIELD_ELF)
      pk = PART_KIND_ELF
    case (FIELD_RHO_ALPHA, FIELD_RHO_BETA, FIELD_TAU, FIELD_LAP_RHO, FIELD_NEG_LAP_RHO)
      pk = PART_KIND_GRADIENT_FIELD
    case default
      out_handle = 0_c_int64_t
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unsupported scalar field kind for partition")
      call record_error(err)
      rc = int(err%code, c_int32_t)
      return
    end select
    rc = create_electronic_partition(pk, fk, sys_handle, basis_handle, &
                                     state_handle, bbox_min, bbox_max, ngrid_axis, out_handle)
  end function librsbint_create_partition_field

  integer(c_int32_t) function librsbint_create_partition_implicit(implicit_kind, &
      bbox_min, bbox_max, center1, radii, center2_ptr, normal_ptr, plane_offset, &
      neck_radius, basin_id, out_handle) &
      bind(C, name="librsbint_create_partition_implicit") result(rc)
    integer(c_int32_t), value, intent(in) :: implicit_kind
    real(c_double), intent(in) :: bbox_min(3), bbox_max(3), center1(3), radii(3)
    type(c_ptr), value, intent(in) :: center2_ptr, normal_ptr
    real(c_double), value, intent(in) :: plane_offset, neck_radius
    integer(c_int64_t), value, intent(in) :: basin_id
    integer(c_int64_t), intent(out) :: out_handle

    type(partition_t), pointer :: part
    real(c_double), pointer :: c2(:), nrm(:)
    real(dp) :: c2_val(3), nrm_val(3)
    type(error_t) :: err
    integer :: istat

    call clear_last_error()
    out_handle = 0_c_int64_t
    allocate(part, stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate implicit partition")
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    c2_val  = 0.0_dp
    nrm_val = [0.0_dp, 0.0_dp, 1.0_dp]
    if (c_associated(center2_ptr)) then
      call c_f_pointer(center2_ptr, c2, [3])
      c2_val = real(c2, dp)
    end if
    if (c_associated(normal_ptr)) then
      call c_f_pointer(normal_ptr, nrm, [3])
      nrm_val = real(nrm, dp)
    end if

    call partition_make_implicit(int(implicit_kind, i32), real(bbox_min, dp), real(bbox_max, dp), &
                                 real(center1, dp), real(radii, dp), part, err, &
                                 center2=c2_val, normal=nrm_val, &
                                 plane_offset=real(plane_offset, dp), &
                                 neck_radius=real(neck_radius, dp), &
                                 basin_id=int(basin_id, i64))
    if (.not. err%is_ok()) then
      deallocate(part); call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    call handle_register(c_loc(part), HANDLE_KIND_PARTITION, partition_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(part); call record_error(err); rc = int(err%code, c_int32_t); return
    end if
    rc = LIBRSBINT_OK
  end function librsbint_create_partition_implicit

  integer(c_int32_t) function librsbint_create_partition_boolean(bool_op, &
      part1_handle, part2_handle, out_handle) &
      bind(C, name="librsbint_create_partition_boolean") result(rc)
    integer(c_int32_t), value, intent(in) :: bool_op
    integer(c_int64_t), value, intent(in) :: part1_handle, part2_handle
    integer(c_int64_t), intent(out) :: out_handle

    type(c_ptr) :: p1, p2
    type(partition_t), pointer :: part1, part2, part
    type(error_t) :: err
    integer :: istat

    call clear_last_error()
    out_handle = 0_c_int64_t
    call handle_lookup(int(part1_handle, i64), HANDLE_KIND_PARTITION, p1, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(part2_handle, i64), HANDLE_KIND_PARTITION, p2, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    call c_f_pointer(p1, part1)
    call c_f_pointer(p2, part2)

    allocate(part, stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate boolean partition")
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    call partition_make_boolean(int(bool_op, i32), part1, part2, part, err)
    if (.not. err%is_ok()) then
      deallocate(part); call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    call handle_register(c_loc(part), HANDLE_KIND_PARTITION, partition_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(part); call record_error(err); rc = int(err%code, c_int32_t); return
    end if
    rc = LIBRSBINT_OK
  end function librsbint_create_partition_boolean

  integer(c_int32_t) function librsbint_partition_nbasins(part_handle, nbasins) &
      bind(C, name="librsbint_partition_nbasins") result(rc)
    integer(c_int64_t), value, intent(in) :: part_handle
    integer(c_int32_t), intent(out) :: nbasins
    type(c_ptr) :: ptr
    type(partition_t), pointer :: part
    type(error_t) :: err

    call clear_last_error()
    nbasins = 0_c_int32_t
    call handle_lookup(int(part_handle, i64), HANDLE_KIND_PARTITION, ptr, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call c_f_pointer(ptr, part)
    nbasins = int(part%nbasins, c_int32_t)
    rc = LIBRSBINT_OK
  end function librsbint_partition_nbasins

  integer(c_int32_t) function librsbint_partition_attractors(part_handle, max_basins, &
      basin_ids, attractor_coords, attractor_vals) &
      bind(C, name="librsbint_partition_attractors") result(rc)
    integer(c_int64_t), value, intent(in) :: part_handle
    integer(c_int32_t), value, intent(in) :: max_basins
    integer(c_int64_t), intent(out) :: basin_ids(*)
    real(c_double),     intent(out) :: attractor_coords(*), attractor_vals(*)
    type(c_ptr) :: ptr
    type(partition_t), pointer :: part
    type(error_t) :: err
    integer(i32) :: k, ncopy

    call clear_last_error()
    call handle_lookup(int(part_handle, i64), HANDLE_KIND_PARTITION, ptr, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call c_f_pointer(ptr, part)
    ncopy = min(part%nbasins, int(max_basins, i32))
    do k = 1_i32, ncopy
      basin_ids(k)                  = int(part%basins(k)%id, c_int64_t)
      attractor_coords(3*(k-1) + 1) = real(part%basins(k)%attractor_pos(1), c_double)
      attractor_coords(3*(k-1) + 2) = real(part%basins(k)%attractor_pos(2), c_double)
      attractor_coords(3*(k-1) + 3) = real(part%basins(k)%attractor_pos(3), c_double)
      attractor_vals(k)             = real(part%basins(k)%attractor_val, c_double)
    end do
    rc = LIBRSBINT_OK
  end function librsbint_partition_attractors

  integer(c_int32_t) function librsbint_classify_points(part_handle, npts, pts_bohr, &
      basin_ids, confidences, statuses) bind(C, name="librsbint_classify_points") result(rc)
    integer(c_int64_t), value, intent(in) :: part_handle
    integer(c_int32_t), value, intent(in) :: npts
    type(c_ptr), value, intent(in) :: pts_bohr, basin_ids, confidences, statuses
    type(c_ptr) :: ptr
    type(partition_t), pointer :: part
    real(c_double), pointer :: pts(:,:), conf(:)
    integer(c_int64_t), pointer :: bids(:)
    integer(c_int32_t), pointer :: sts(:)
    type(error_t) :: err

    call clear_last_error()
    if (npts <= 0_c_int32_t) then; rc = LIBRSBINT_OK; return; end if
    call handle_lookup(int(part_handle, i64), HANDLE_KIND_PARTITION, ptr, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call c_f_pointer(ptr, part)
    call c_f_pointer(pts_bohr, pts, [3, int(npts)])
    call c_f_pointer(basin_ids, bids, [int(npts)])
    call c_f_pointer(confidences, conf, [int(npts)])
    call c_f_pointer(statuses, sts, [int(npts)])

    call classify_points_batch(part, pts, bids, conf, sts, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    rc = LIBRSBINT_OK
  end function librsbint_classify_points

  subroutine quadrature_dtor(ptr)
    type(c_ptr), intent(inout) :: ptr
    type(quadrature_t), pointer :: q
    if (c_associated(ptr)) then
      call c_f_pointer(ptr, q)
      deallocate(q)
      ptr = c_null_ptr
    end if
  end subroutine quadrature_dtor

  integer(c_int32_t) function librsbint_build_quadrature_electronic(sys_handle, basis_handle, &
      state_handle, part_handle, atol, rtol, init_level, max_depth, max_points, rule_order, &
      out_quad_handle) bind(C, name="librsbint_build_quadrature_electronic") result(rc)
    integer(c_int64_t), value, intent(in) :: sys_handle, basis_handle, state_handle, part_handle
    real(c_double),     value, intent(in) :: atol, rtol
    integer(c_int32_t), value, intent(in) :: init_level, max_depth, rule_order
    integer(c_int64_t), value, intent(in) :: max_points
    integer(c_int64_t), intent(out) :: out_quad_handle

    type(c_ptr) :: sys_p, bas_p, st_p, pt_p
    type(system_t),           pointer :: sys
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(partition_t),        pointer :: part
    type(quadrature_t),       pointer :: quad
    type(field_t) :: rho_fld
    type(error_t) :: err
    real(dp) :: bmin(3), bmax(3)
    real(dp), allocatable :: nuc_h(:)
    integer :: istat

    call clear_last_error()
    out_quad_handle = 0_c_int64_t

    call handle_lookup(int(sys_handle, i64), HANDLE_KIND_SYSTEM, sys_p, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS, bas_p, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE, st_p, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(part_handle, i64), HANDLE_KIND_PARTITION, pt_p, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    call c_f_pointer(sys_p, sys)
    call c_f_pointer(bas_p, bas)
    call c_f_pointer(st_p,  st)
    call c_f_pointer(pt_p,  part)

    call field_make_electronic(FIELD_RHO, bas, st, rho_fld, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    call select_molecular_domain(sys%coords, bas%alpha_min, max(1.0e-8_dp, real(atol, dp) * 0.1_dp), bmin, bmax)

    allocate(quad, stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate quadrature_t")
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    allocate(nuc_h(max(1_i32, bas%natom)), stat=istat)
    if (istat /= 0) then
      deallocate(quad)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate nuclear target spacing array")
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if
    if (bas%natom > 0_i32) call basis_atom_nuclear_h_targets(bas, nuc_h(1:bas%natom))

    call build_adaptive_quadrature(part, bmin, bmax, quad, err, &
                                   fld=rho_fld, nuc_coords=sys%coords, &
                                   nuc_h_targets=nuc_h(1:bas%natom), &
                                   atol=real(atol, dp), rtol=real(rtol, dp), &
                                   init_level=int(init_level, i32), max_depth=int(max_depth, i32), &
                                   max_points=int(max_points, i64), rule_order=int(rule_order, i32))
    deallocate(nuc_h)
    if (.not. err%is_ok()) then
      deallocate(quad); call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    call handle_register(c_loc(quad), HANDLE_KIND_QUADRATURE, quadrature_dtor, out_quad_handle, err)
    if (.not. err%is_ok()) then
      deallocate(quad); call record_error(err); rc = int(err%code, c_int32_t); return
    end if
    rc = LIBRSBINT_OK
  end function librsbint_build_quadrature_electronic

  integer(c_int32_t) function librsbint_quadrature_info(quad_handle, nq, ncells, max_level, &
      est_err_smooth, est_err_geometry, n_ambiguous_pts) &
      bind(C, name="librsbint_quadrature_info") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle
    integer(c_int64_t), intent(out) :: nq, n_ambiguous_pts
    integer(c_int32_t), intent(out) :: ncells, max_level
    real(c_double),     intent(out) :: est_err_smooth, est_err_geometry
    type(c_ptr) :: ptr
    type(quadrature_t), pointer :: q
    type(error_t) :: err

    call clear_last_error()
    call handle_lookup(int(quad_handle, i64), HANDLE_KIND_QUADRATURE, ptr, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call c_f_pointer(ptr, q)
    nq               = int(q%nq, c_int64_t)
    ncells           = int(q%ncells, c_int32_t)
    max_level        = int(q%max_level, c_int32_t)
    est_err_smooth   = real(q%est_err_smooth, c_double)
    est_err_geometry = real(q%est_err_geometry, c_double)
    n_ambiguous_pts  = int(q%n_ambiguous_pts, c_int64_t)
    rc = LIBRSBINT_OK
  end function librsbint_quadrature_info

  integer(c_int32_t) function librsbint_integrate_1e(quad_handle, part_handle, sys_handle, &
      basis_handle, state_handle, duffy_order, max_basins, out_nbasins, basin_ids, &
      pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, dipoles, &
      unassigned_electrons, tail_electrons) bind(C, name="librsbint_integrate_1e") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, part_handle, sys_handle, basis_handle, state_handle
    integer(c_int32_t), value, intent(in) :: duffy_order, max_basins
    integer(c_int32_t), intent(out) :: out_nbasins
    integer(c_int64_t), intent(out) :: basin_ids(*)
    real(c_double),     intent(out) :: pop_alpha(*), pop_beta(*), kinetic_tau(*), kinetic_lap(*)
    real(c_double),     intent(out) :: v_en(*), dipoles(*)
    real(c_double),     intent(out) :: unassigned_electrons, tail_electrons

    type(c_ptr) :: qp, pp, sp, bp, stp
    type(quadrature_t),       pointer :: q
    type(partition_t),        pointer :: part
    type(system_t),           pointer :: sys
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(one_electron_results_t) :: res
    type(error_t) :: err
    integer(i32) :: nb, b, k

    call clear_last_error()
    out_nbasins = 0_c_int32_t
    unassigned_electrons = 0.0_c_double
    tail_electrons       = 0.0_c_double

    call handle_lookup(int(quad_handle,  i64), HANDLE_KIND_QUADRATURE, qp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(part_handle,  i64), HANDLE_KIND_PARTITION,  pp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(sys_handle,   i64), HANDLE_KIND_SYSTEM,     sp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS,      bp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE,      stp, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    call c_f_pointer(qp,  q)
    call c_f_pointer(pp,  part)
    call c_f_pointer(sp,  sys)
    call c_f_pointer(bp,  bas)
    call c_f_pointer(stp, st)

    call integrate_one_electron(q, part, bas, st, sys%natom, sys%nuclear_charges, sys%coords, &
                                res, err, duffy_order=int(duffy_order, i32))
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    out_nbasins = int(res%nbasins, c_int32_t)
    nb = min(res%nbasins, int(max_basins, i32))
    do b = 1_i32, nb
      basin_ids(b)   = int(res%basin_ids(b), c_int64_t)
      pop_alpha(b)   = real(res%pop_alpha(b), c_double)
      pop_beta(b)    = real(res%pop_beta(b), c_double)
      kinetic_tau(b) = real(res%kinetic_tau(b), c_double)
      kinetic_lap(b) = real(res%kinetic_lap(b), c_double)
      dipoles(3*(b-1) + 1) = real(res%dipoles(1, b), c_double)
      dipoles(3*(b-1) + 2) = real(res%dipoles(2, b), c_double)
      dipoles(3*(b-1) + 3) = real(res%dipoles(3, b), c_double)
      do k = 1_i32, sys%natom
        ! C-contiguous (nb, natom) layout: row b-1, col k-1
        v_en((b - 1_i32) * sys%natom + k) = real(res%v_en(b, k), c_double)
      end do
    end do

    unassigned_electrons = real(res%unassigned_electrons, c_double)
    tail_electrons       = real(res%tail_electrons, c_double)
    rc = LIBRSBINT_OK
  end function librsbint_integrate_1e

  integer(c_int32_t) function c_direct_coulomb(quad_handle, basis_handle, state_handle, &
      max_basins, out_nbasins, basin_ids, j_matrix, out_e_hartree) &
      bind(C, name="librsbint_direct_coulomb") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, basis_handle, state_handle
    integer(c_int32_t), value, intent(in) :: max_basins
    integer(c_int32_t), intent(out) :: out_nbasins
    integer(c_int64_t), intent(out) :: basin_ids(*)
    real(c_double),     intent(out) :: j_matrix(*), out_e_hartree

    type(c_ptr) :: qp, bp, stp
    type(quadrature_t),       pointer :: q
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(error_t) :: err
    real(dp), allocatable :: rho_a(:), rho_b(:), rho_tot(:), j_loc(:,:)
    integer(i64), allocatable :: uniq_ids(:)
    integer(i32) :: nb, a, b, k, cap, i, j
    integer(i64) :: iq, q0, q1, bid, tmp
    integer(i64), parameter :: CHUNK = 2048_i64
    logical :: found

    call clear_last_error()
    out_nbasins   = 0_c_int32_t
    out_e_hartree = 0.0_c_double

    call handle_lookup(int(quad_handle,  i64), HANDLE_KIND_QUADRATURE, qp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS,      bp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE,      stp, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    call c_f_pointer(qp,  q)
    call c_f_pointer(bp,  bas)
    call c_f_pointer(stp, st)

    ! Collect unique sorted positive basin IDs
    cap = max(16_i32, int(max_basins, i32))
    allocate(uniq_ids(cap))
    nb = 0_i32
    do iq = 1_i64, q%nq
      bid = q%basin_id(iq)
      if (q%status(iq) /= CLASS_OK .or. bid <= 0_i64) cycle
      found = .false.
      do k = 1_i32, nb
        if (uniq_ids(k) == bid) then; found = .true.; exit; end if
      end do
      if (.not. found) then
        if (nb < cap) then
          nb = nb + 1_i32
          uniq_ids(nb) = bid
        end if
      end if
    end do
    do i = 1_i32, nb - 1_i32
      do j = i + 1_i32, nb
        if (uniq_ids(j) < uniq_ids(i)) then
          tmp = uniq_ids(i); uniq_ids(i) = uniq_ids(j); uniq_ids(j) = tmp
        end if
      end do
    end do

    out_nbasins = int(nb, c_int32_t)
    if (nb == 0_i32 .or. q%nq == 0_i64) then
      deallocate(uniq_ids)
      rc = LIBRSBINT_OK
      return
    end if

    allocate(rho_tot(q%nq), rho_a(min(CHUNK, q%nq)), rho_b(min(CHUNK, q%nq)), j_loc(nb, nb))
    q0 = 1_i64
    do while (q0 <= q%nq)
      q1 = min(q%nq, q0 + CHUNK - 1_i64)
      call eval_density_batch(bas, st, q%x(:, q0:q1), rho_a(1:q1-q0+1), rho_b(1:q1-q0+1))
      rho_tot(q0:q1) = rho_a(1:q1-q0+1) + rho_b(1:q1-q0+1)
      q0 = q1 + 1_i64
    end do

    call compute_direct_coulomb_matrix(q, rho_tot, rho_tot, uniq_ids(1:nb), nb, j_loc, err)
    deallocate(rho_tot, rho_a, rho_b)
    if (.not. err%is_ok()) then
      deallocate(uniq_ids, j_loc)
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    do a = 1_i32, min(nb, int(max_basins, i32))
      basin_ids(a) = int(uniq_ids(a), c_int64_t)
      do b = 1_i32, min(nb, int(max_basins, i32))
        j_matrix((a - 1_i32) * int(max_basins, i32) + b) = real(j_loc(a, b), c_double)
      end do
    end do
    out_e_hartree = real(0.5_dp * sum(j_loc), c_double)

    deallocate(uniq_ids, j_loc)
    rc = LIBRSBINT_OK
  end function c_direct_coulomb

  integer(c_int32_t) function c_coulomb_matrix(quad_handle, basis_handle, state_handle, &
      backend, eps_fmm, max_basins, out_nbasins, basin_ids, j_matrix, out_e_hartree) &
      bind(C, name="librsbint_coulomb_matrix") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, basis_handle, state_handle
    integer(c_int32_t), value, intent(in) :: backend, max_basins
    real(c_double),     value, intent(in) :: eps_fmm
    integer(c_int32_t), intent(out) :: out_nbasins
    integer(c_int64_t), intent(out) :: basin_ids(*)
    real(c_double),     intent(out) :: j_matrix(*), out_e_hartree

    type(c_ptr) :: qp, bp, stp
    type(quadrature_t),       pointer :: q
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(error_t) :: err
    real(dp), allocatable :: rho_tot(:), j_loc(:,:)
    integer(i64), allocatable :: uniq_ids(:)
    integer(i32) :: nb, a, b, k, cap, i, j
    integer(i64) :: iq, bid, tmp
    logical :: found

    call clear_last_error()
    out_nbasins   = 0_c_int32_t
    out_e_hartree = 0.0_c_double

    call handle_lookup(int(quad_handle,  i64), HANDLE_KIND_QUADRATURE, qp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS,      bp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE,      stp, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    call c_f_pointer(qp,  q)
    call c_f_pointer(bp,  bas)
    call c_f_pointer(stp, st)

    cap = max(16_i32, int(max_basins, i32))
    allocate(uniq_ids(cap))
    nb = 0_i32
    do iq = 1_i64, q%nq
      bid = q%basin_id(iq)
      if (q%status(iq) /= CLASS_OK .or. bid <= 0_i64) cycle
      found = .false.
      do k = 1_i32, nb
        if (uniq_ids(k) == bid) then; found = .true.; exit; end if
      end do
      if (.not. found .and. nb < cap) then
        nb = nb + 1_i32
        uniq_ids(nb) = bid
      end if
    end do
    do i = 1_i32, nb - 1_i32
      do j = i + 1_i32, nb
        if (uniq_ids(j) < uniq_ids(i)) then
          tmp = uniq_ids(i); uniq_ids(i) = uniq_ids(j); uniq_ids(j) = tmp
        end if
      end do
    end do

    out_nbasins = int(nb, c_int32_t)
    if (nb == 0_i32 .or. q%nq == 0_i64) then
      deallocate(uniq_ids); rc = LIBRSBINT_OK; return
    end if

    allocate(rho_tot(q%nq), j_loc(nb, nb))
    call eval_rho_tot_omp(q, bas, st, rho_tot)

    if (backend == 0_c_int32_t) then
      call compute_direct_coulomb_matrix(q, rho_tot, rho_tot, uniq_ids(1:nb), nb, j_loc, err)
    else if (backend == 1_c_int32_t) then
      call compute_fmm_coulomb_matrix(q, rho_tot, rho_tot, uniq_ids(1:nb), nb, j_loc, err, &
                                      eps_fmm=real(eps_fmm, dp), &
                                      max_batch_nd=global_cfg%fmm_batch_cap, &
                                      max_mem_mb=global_cfg%max_memory_mb, &
                                      mpi_ctx=global_mpi_ctx)
    else
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unknown Coulomb backend (expected 0=direct or 1=fmm)")
    end if
    deallocate(rho_tot)
    if (.not. err%is_ok()) then
      deallocate(uniq_ids, j_loc)
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    do a = 1_i32, min(nb, int(max_basins, i32))
      basin_ids(a) = int(uniq_ids(a), c_int64_t)
      do b = 1_i32, min(nb, int(max_basins, i32))
        j_matrix((a - 1_i32) * int(max_basins, i32) + b) = real(j_loc(a, b), c_double)
      end do
    end do
    out_e_hartree = real(0.5_dp * sum(j_loc), c_double)

    deallocate(uniq_ids, j_loc)
    rc = LIBRSBINT_OK
  end function c_coulomb_matrix

  integer(c_int32_t) function c_state_set_mos(state_handle, nmo, mo_ca_ptr, mo_oa_ptr, &
      mo_cb_ptr, mo_ob_ptr, tol_ortho) bind(C, name="librsbint_state_set_mos") result(rc)
    integer(c_int64_t), value, intent(in) :: state_handle
    integer(c_int32_t), value, intent(in) :: nmo
    type(c_ptr), value, intent(in) :: mo_ca_ptr, mo_oa_ptr, mo_cb_ptr, mo_ob_ptr
    real(c_double), value, intent(in) :: tol_ortho

    type(c_ptr) :: stp
    type(electronic_state_t), pointer :: st
    real(c_double), pointer :: ca_raw(:), oa_raw(:), cb_raw(:), ob_raw(:)
    real(dp), allocatable :: ca(:,:), cb(:,:), sc(:,:), ctsc(:,:)
    real(dp) :: err_o, tol
    integer(i32) :: nao, i, j, istat
    type(error_t) :: err

    call clear_last_error()
    if (nmo <= 0_c_int32_t .or. .not. c_associated(mo_ca_ptr) .or. .not. c_associated(mo_oa_ptr)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid arguments to librsbint_state_set_mos")
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE, stp, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call c_f_pointer(stp, st)

    nao = st%nao
    call c_f_pointer(mo_ca_ptr, ca_raw, [int(nao) * int(nmo)])
    call c_f_pointer(mo_oa_ptr, oa_raw, [int(nmo)])

    allocate(ca(nao, nmo), cb(nao, nmo), sc(nao, nmo), ctsc(nmo, nmo), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MO workspace")
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    ! C-order (nao, nmo): element (i, j) is at (i - 1) * nmo + j
    do i = 1_i32, nao
      do j = 1_i32, nmo
        ca(i, j) = real(ca_raw((i - 1_i32) * int(nmo, i32) + j), dp)
      end do
    end do

    tol = max(1.0e-12_dp, real(tol_ortho, dp))
    sc   = matmul(st%overlap, ca)
    ctsc = matmul(transpose(ca), sc)
    err_o = 0.0_dp
    do j = 1_i32, nmo
      do i = 1_i32, nmo
        if (i == j) then
          err_o = max(err_o, abs(ctsc(i, j) - 1.0_dp))
        else
          err_o = max(err_o, abs(ctsc(i, j)))
        end if
      end do
    end do
    if (err_o > tol) then
      deallocate(ca, cb, sc, ctsc)
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "MO alpha orthonormality C^T S C = I check failed")
      call record_error(err); rc = int(err%code, c_int32_t); return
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

    if (c_associated(mo_cb_ptr) .and. c_associated(mo_ob_ptr)) then
      call c_f_pointer(mo_cb_ptr, cb_raw, [int(nao) * int(nmo)])
      call c_f_pointer(mo_ob_ptr, ob_raw, [int(nmo)])
      do i = 1_i32, nao
        do j = 1_i32, nmo
          cb(i, j) = real(cb_raw((i - 1_i32) * int(nmo, i32) + j), dp)
        end do
      end do
      st%mo_coeff_beta = cb
      st%mo_occ_beta   = real(ob_raw(1:nmo), dp)
    else
      st%mo_coeff_beta = ca
      st%mo_occ_beta   = st%mo_occ_alpha
    end if

    call state_cache_occ_mos(st)

    deallocate(ca, cb, sc, ctsc)
    rc = LIBRSBINT_OK
  end function c_state_set_mos

  integer(c_int32_t) function c_hf_exchange(quad_handle, basis_handle, state_handle, &
      backend, eps_fmm, max_basins, out_nbasins, basin_ids, x_matrix, loc_idx, &
      deloc_matrix, out_e_exchange) bind(C, name="librsbint_hf_exchange") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, basis_handle, state_handle
    integer(c_int32_t), value, intent(in) :: backend, max_basins
    real(c_double),     value, intent(in) :: eps_fmm
    integer(c_int32_t), intent(out) :: out_nbasins
    integer(c_int64_t), intent(out) :: basin_ids(*)
    real(c_double),     intent(out) :: x_matrix(*), loc_idx(*), deloc_matrix(*), out_e_exchange

    type(c_ptr) :: qp, bp, stp
    type(quadrature_t),       pointer :: q
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(error_t) :: err
    real(dp), allocatable :: x_loc(:,:), loc_loc(:), deloc_loc(:,:)
    integer(i64), allocatable :: uniq_ids(:)
    integer(i32) :: nb, a, b, k, cap, i, j
    integer(i64) :: iq, bid, tmp
    logical :: found

    call clear_last_error()
    out_nbasins    = 0_c_int32_t
    out_e_exchange = 0.0_c_double

    call handle_lookup(int(quad_handle,  i64), HANDLE_KIND_QUADRATURE, qp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS,      bp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE,      stp, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    call c_f_pointer(qp,  q)
    call c_f_pointer(bp,  bas)
    call c_f_pointer(stp, st)

    cap = max(16_i32, int(max_basins, i32))
    allocate(uniq_ids(cap))
    nb = 0_i32
    do iq = 1_i64, q%nq
      bid = q%basin_id(iq)
      if (q%status(iq) /= CLASS_OK .or. bid <= 0_i64) cycle
      found = .false.
      do k = 1_i32, nb
        if (uniq_ids(k) == bid) then; found = .true.; exit; end if
      end do
      if (.not. found .and. nb < cap) then
        nb = nb + 1_i32; uniq_ids(nb) = bid
      end if
    end do
    do i = 1_i32, nb - 1_i32
      do j = i + 1_i32, nb
        if (uniq_ids(j) < uniq_ids(i)) then
          tmp = uniq_ids(i); uniq_ids(i) = uniq_ids(j); uniq_ids(j) = tmp
        end if
      end do
    end do

    out_nbasins = int(nb, c_int32_t)
    if (nb == 0_i32 .or. q%nq == 0_i64) then
      deallocate(uniq_ids); rc = LIBRSBINT_OK; return
    end if

    allocate(x_loc(nb, nb), loc_loc(nb), deloc_loc(nb, nb))
    call compute_hf_exchange_matrix(q, bas, st, uniq_ids(1:nb), nb, x_loc, err, &
                                    backend=int(backend, i32), eps_fmm=real(eps_fmm, dp), &
                                    pair_batch_size=global_cfg%fmm_batch_cap, &
                                    eps_screen=global_cfg%eps_screen, &
                                    localize_mos=global_cfg%localize_mos, &
                                    max_mem_mb=global_cfg%max_memory_mb, &
                                    mpi_ctx=global_mpi_ctx, &
                                    loc_idx_out=loc_loc, deloc_mat_out=deloc_loc)
    if (.not. err%is_ok()) then
      deallocate(uniq_ids, x_loc, loc_loc, deloc_loc)
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    do a = 1_i32, min(nb, int(max_basins, i32))
      basin_ids(a) = int(uniq_ids(a), c_int64_t)
      loc_idx(a)   = real(loc_loc(a), c_double)
      do b = 1_i32, min(nb, int(max_basins, i32))
        x_matrix((a - 1_i32) * int(max_basins, i32) + b)     = real(x_loc(a, b), c_double)
        deloc_matrix((a - 1_i32) * int(max_basins, i32) + b) = real(deloc_loc(a, b), c_double)
      end do
    end do
    out_e_exchange = real(0.5_dp * sum(x_loc), c_double)

    deallocate(uniq_ids, x_loc, loc_loc, deloc_loc)
    rc = LIBRSBINT_OK
  end function c_hf_exchange

  integer(c_int32_t) function c_run_hf_iqa(quad_handle, part_handle, sys_handle, &
      basis_handle, state_handle, backend, eps_fmm, duffy_order, nuclear_policy, &
      max_basins, out_nbasins, out_all_nuclei_assigned, basin_ids, nucleus_to_basin, &
      pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, v_nn, j_matrix, x_matrix, &
      loc_idx, deloc_matrix, e_self, v_cl, v_xc, e_inter, scalars_out) &
      bind(C, name="librsbint_run_hf_iqa") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, part_handle, sys_handle, basis_handle, state_handle
    integer(c_int32_t), value, intent(in) :: backend, duffy_order, nuclear_policy, max_basins
    real(c_double),     value, intent(in) :: eps_fmm
    integer(c_int32_t), intent(out) :: out_nbasins, out_all_nuclei_assigned
    integer(c_int64_t), intent(out) :: basin_ids(*)
    integer(c_int32_t), intent(out) :: nucleus_to_basin(*)
    real(c_double),     intent(out) :: pop_alpha(*), pop_beta(*), kinetic_tau(*), kinetic_lap(*)
    real(c_double),     intent(out) :: v_en(*), v_nn(*), j_matrix(*), x_matrix(*)
    real(c_double),     intent(out) :: loc_idx(*), deloc_matrix(*), e_self(*)
    real(c_double),     intent(out) :: v_cl(*), v_xc(*), e_inter(*), scalars_out(12)

    type(c_ptr) :: qp, pp, sp, bp, stp
    type(quadrature_t),       pointer :: q
    type(partition_t),        pointer :: part
    type(system_t),           pointer :: sys
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(one_electron_results_t) :: res1e
    type(iqa_results_t)          :: iqa
    type(perf_counters_t)        :: perf
    type(error_t) :: err
    real(dp), allocatable :: j_loc(:,:), x_loc(:,:), loc_loc(:), deloc_loc(:,:)
    integer(i32), allocatable :: slot_map(:)
    real(dp) :: t0, t1, t1e0
    integer(i32) :: nb, ncopy, a, b, k, l

    call clear_last_error()
    out_nbasins = 0_c_int32_t
    out_all_nuclei_assigned = 0_c_int32_t
    scalars_out = 0.0_c_double
    t0 = wall_time_sec()

    call handle_lookup(int(quad_handle,  i64), HANDLE_KIND_QUADRATURE, qp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(part_handle,  i64), HANDLE_KIND_PARTITION,  pp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(sys_handle,   i64), HANDLE_KIND_SYSTEM,     sp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS,      bp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE,      stp, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    call c_f_pointer(qp,  q)
    call c_f_pointer(pp,  part)
    call c_f_pointer(sp,  sys)
    call c_f_pointer(bp,  bas)
    call c_f_pointer(stp, st)

    ! 1. One-electron observables + nuclear Duffy + tail audit
    t1e0 = wall_time_sec()
    call run_one_electron_with_groups(q, part, bas, st, sys, int(duffy_order, i32), res1e, err)
    perf%t_1e = wall_time_sec() - t1e0
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    nb = res1e%nbasins
    out_nbasins = int(nb, c_int32_t)
    if (nb == 0_i32) then; rc = LIBRSBINT_OK; return; end if

    call build_point_slot_map(q, res1e%basin_ids(1:nb), nb, slot_map)

    ! 2. Two-electron classical Coulomb + exact HF exchange + delocalization
    allocate(j_loc(nb, nb), x_loc(nb, nb), loc_loc(nb), deloc_loc(nb, nb))
    call compute_hf_two_electron(q, bas, st, res1e%basin_ids(1:nb), nb, &
                                 j_loc, x_loc, loc_loc, deloc_loc, err, &
                                 backend=int(backend, i32), eps_fmm=real(eps_fmm, dp), perf=perf, &
                                 localize_mos=global_cfg%localize_mos, &
                                 eps_screen=global_cfg%eps_screen, &
                                 max_mem_mb=global_cfg%max_memory_mb, &
                                 fmm_batch_cap=global_cfg%fmm_batch_cap, &
                                 slot_of_pt_in=slot_map, mpi_ctx=global_mpi_ctx)
    deallocate(slot_map)
    if (.not. err%is_ok()) then
      deallocate(j_loc, x_loc, loc_loc, deloc_loc)
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    ! 3. Full IQA assembly
    if (has_basin_groups) then
      call assemble_hf_iqa(res1e, part, sys%natom, sys%nuclear_charges, sys%coords, &
                           j_loc, x_loc, loc_loc, deloc_loc, int(nuclear_policy, i32), iqa, err, &
                           raw_basin_ids_in=grp_raw_ids(1:grp_n_raw), &
                           raw_to_group_in=grp_raw_to_group(1:grp_n_raw))
    else
      call assemble_hf_iqa(res1e, part, sys%natom, sys%nuclear_charges, sys%coords, &
                           j_loc, x_loc, loc_loc, deloc_loc, int(nuclear_policy, i32), iqa, err)
    end if
    deallocate(j_loc, x_loc, loc_loc, deloc_loc)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    t1 = wall_time_sec()
    perf%t_total     = t1 - t0
    perf%peak_rss_mb = peak_rss_mb()
    last_perf        = perf
    out_all_nuclei_assigned = merge(1_c_int32_t, 0_c_int32_t, iqa%all_nuclei_assigned)

    do k = 1_i32, sys%natom
      nucleus_to_basin(k) = int(iqa%nucleus_to_basin(k), c_int32_t)
      do l = 1_i32, sys%natom
        v_nn((k - 1_i32) * sys%natom + l) = real(iqa%v_nn(k, l), c_double)
      end do
    end do

    ncopy = min(nb, int(max_basins, i32))
    do a = 1_i32, ncopy
      basin_ids(a)   = int(iqa%basin_ids(a), c_int64_t)
      pop_alpha(a)   = real(iqa%pop_alpha(a), c_double)
      pop_beta(a)    = real(iqa%pop_beta(a), c_double)
      kinetic_tau(a) = real(iqa%kinetic_tau(a), c_double)
      kinetic_lap(a) = real(iqa%kinetic_lap(a), c_double)
      loc_idx(a)     = real(iqa%loc_idx(a), c_double)
      e_self(a)      = real(iqa%e_self(a), c_double)
      do k = 1_i32, sys%natom
        v_en((a - 1_i32) * sys%natom + k) = real(iqa%v_en(a, k), c_double)
      end do
      do b = 1_i32, ncopy
        j_matrix((a - 1_i32) * int(max_basins, i32) + b)     = real(iqa%j_matrix(a, b), c_double)
        x_matrix((a - 1_i32) * int(max_basins, i32) + b)     = real(iqa%x_matrix(a, b), c_double)
        deloc_matrix((a - 1_i32) * int(max_basins, i32) + b) = real(iqa%deloc_matrix(a, b), c_double)
        v_cl((a - 1_i32) * int(max_basins, i32) + b)         = real(iqa%v_cl(a, b), c_double)
        v_xc((a - 1_i32) * int(max_basins, i32) + b)         = real(iqa%v_xc(a, b), c_double)
        e_inter((a - 1_i32) * int(max_basins, i32) + b)      = real(iqa%e_inter(a, b), c_double)
      end do
    end do

    scalars_out(1)  = real(iqa%total_kinetic_tau,    c_double)
    scalars_out(2)  = real(iqa%total_v_en,           c_double)
    scalars_out(3)  = real(iqa%total_e_hartree,      c_double)
    scalars_out(4)  = real(iqa%total_e_exchange,     c_double)
    scalars_out(5)  = real(iqa%total_v_nn,           c_double)
    scalars_out(6)  = real(iqa%total_e_components,   c_double)
    scalars_out(7)  = real(iqa%total_e_assembled,    c_double)
    scalars_out(8)  = real(iqa%assembly_residual,    c_double)
    scalars_out(9)  = real(iqa%unassigned_electrons, c_double)
    scalars_out(10) = real(iqa%tail_electrons,       c_double)
    scalars_out(11) = real(t1 - t0,                  c_double)
    scalars_out(12) = real(peak_rss_mb(),            c_double)
    rc = LIBRSBINT_OK
  end function c_run_hf_iqa

  integer(c_int32_t) function c_libxc_version(major, minor, micro) &
      bind(C, name="librsbint_libxc_version") result(rc)
    integer(c_int32_t), intent(out) :: major, minor, micro
    integer(i32) :: mj, mn, mc
    type(error_t) :: err

    call clear_last_error()
    call libxc_get_version(mj, mn, mc, err)
    major = int(mj, c_int32_t); minor = int(mn, c_int32_t); micro = int(mc, c_int32_t)
    if (.not. err%is_ok()) then
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if
    rc = LIBRSBINT_OK
  end function c_libxc_version

  integer(c_int32_t) function c_run_dft_iqa(quad_handle, part_handle, sys_handle, &
      basis_handle, state_handle, n_comp, func_ids, comp_weights, exx_override, &
      allow_experimental_non_atomic, backend, eps_fmm, duffy_order, nuclear_policy, &
      max_basins, out_nbasins, out_all_nuclei_assigned, out_n_guarded, basin_ids, &
      nucleus_to_basin, pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, v_nn, &
      j_matrix, x_matrix, loc_idx, deloc_matrix, exc_semi_basin, lambda_scale, vxc_intra, &
      e_self, v_cl, v_xc, e_inter, scalars_out) &
      bind(C, name="librsbint_run_dft_iqa") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, part_handle, sys_handle, basis_handle, state_handle
    integer(c_int32_t), value, intent(in) :: n_comp, allow_experimental_non_atomic
    integer(c_int32_t), intent(in) :: func_ids(*)
    real(c_double),     intent(in) :: comp_weights(*)
    real(c_double),     value, intent(in) :: exx_override, eps_fmm
    integer(c_int32_t), value, intent(in) :: backend, duffy_order, nuclear_policy, max_basins
    integer(c_int32_t), intent(out) :: out_nbasins, out_all_nuclei_assigned, out_n_guarded
    integer(c_int64_t), intent(out) :: basin_ids(*)
    integer(c_int32_t), intent(out) :: nucleus_to_basin(*)
    real(c_double),     intent(out) :: pop_alpha(*), pop_beta(*), kinetic_tau(*), kinetic_lap(*)
    real(c_double),     intent(out) :: v_en(*), v_nn(*), j_matrix(*), x_matrix(*)
    real(c_double),     intent(out) :: loc_idx(*), deloc_matrix(*)
    real(c_double),     intent(out) :: exc_semi_basin(*), lambda_scale(*), vxc_intra(*)
    real(c_double),     intent(out) :: e_self(*), v_cl(*), v_xc(*), e_inter(*), scalars_out(16)

    type(c_ptr) :: qp, pp, sp, bp, stp
    type(quadrature_t),       pointer :: q
    type(partition_t),        pointer :: part
    type(system_t),           pointer :: sys
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(one_electron_results_t) :: res1e
    type(xc_functional_t)        :: xc
    type(dft_iqa_xc_t)           :: dft_xc
    type(iqa_results_t)          :: iqa
    type(perf_counters_t)        :: perf
    type(error_t) :: err
    integer(i32), allocatable :: fids(:), slot_map(:)
    real(dp),     allocatable :: fwts(:), j_loc(:,:), x_loc(:,:), loc_loc(:), deloc_loc(:,:), exc_loc(:)
    real(dp) :: exc_tot, t0, t1, t1e0, txc0
    integer(i32) :: nb, ncopy, a, b, k, l
    logical :: is_pol, allow_exp

    call clear_last_error()
    out_nbasins = 0_c_int32_t
    out_all_nuclei_assigned = 0_c_int32_t
    out_n_guarded = 0_c_int32_t
    scalars_out = 0.0_c_double
    t0 = wall_time_sec()

    if (n_comp <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "n_comp must be positive in librsbint_run_dft_iqa")
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    call handle_lookup(int(quad_handle,  i64), HANDLE_KIND_QUADRATURE, qp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(part_handle,  i64), HANDLE_KIND_PARTITION,  pp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(sys_handle,   i64), HANDLE_KIND_SYSTEM,     sp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS,      bp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE,      stp, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    call c_f_pointer(qp,  q)
    call c_f_pointer(pp,  part)
    call c_f_pointer(sp,  sys)
    call c_f_pointer(bp,  bas)
    call c_f_pointer(stp, st)

    ! 0. Fail fast on experimental non-QTAIM DFT-IQA before 1e/2e integration
    allow_exp = (allow_experimental_non_atomic /= 0_c_int32_t)
    if (part%kind /= PART_KIND_QTAIM .and. .not. allow_exp) then
      call err%set(LIBRSBINT_ERR_UNSUPPORTED, &
        "Francisco2016 DFT-IQA on non-QTAIM/ELF basins is experimental; pass allow_experimental_non_atomic=1")
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    ! 1. Initialize & validate Libxc composite functional (rejects CAM/VV10 early!)
    allocate(fids(n_comp), fwts(n_comp))
    do k = 1_i32, int(n_comp, i32)
      fids(k) = int(func_ids(k), i32)
      fwts(k) = real(comp_weights(k), dp)
    end do
    is_pol = .not. st%is_restricted
    if (real(exx_override, dp) >= 0.0_dp) then
      call xc_functional_init(int(n_comp, i32), fids, fwts, is_pol, xc, err, &
                              exx_override=real(exx_override, dp))
    else
      call xc_functional_init(int(n_comp, i32), fids, fwts, is_pol, xc, err)
    end if
    deallocate(fids, fwts)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    ! 2. One-electron observables
    t1e0 = wall_time_sec()
    call run_one_electron_with_groups(q, part, bas, st, sys, int(duffy_order, i32), res1e, err)
    perf%t_1e = wall_time_sec() - t1e0
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    nb = res1e%nbasins
    out_nbasins = int(nb, c_int32_t)
    if (nb == 0_i32) then; rc = LIBRSBINT_OK; return; end if

    call build_point_slot_map(q, res1e%basin_ids(1:nb), nb, slot_map)

    ! 3. Classical Coulomb + KS determinant exchange + delocalization
    allocate(j_loc(nb, nb), x_loc(nb, nb), loc_loc(nb), deloc_loc(nb, nb), exc_loc(nb))
    call compute_hf_two_electron(q, bas, st, res1e%basin_ids(1:nb), nb, &
                                 j_loc, x_loc, loc_loc, deloc_loc, err, &
                                 backend=int(backend, i32), eps_fmm=real(eps_fmm, dp), perf=perf, &
                                 localize_mos=global_cfg%localize_mos, &
                                 eps_screen=global_cfg%eps_screen, &
                                 max_mem_mb=global_cfg%max_memory_mb, &
                                 fmm_batch_cap=global_cfg%fmm_batch_cap, &
                                 slot_of_pt_in=slot_map, mpi_ctx=global_mpi_ctx)
    if (.not. err%is_ok()) then
      deallocate(slot_map, j_loc, x_loc, loc_loc, deloc_loc, exc_loc)
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    ! 4. Semilocal Libxc integration per basin
    txc0 = wall_time_sec()
    call integrate_semilocal_xc(q, bas, st, xc, res1e%basin_ids(1:nb), nb, exc_loc, exc_tot, err, &
                                slot_of_pt_in=slot_map, mpi_ctx=global_mpi_ctx)
    perf%t_xc = wall_time_sec() - txc0
    deallocate(slot_map)
    if (.not. err%is_ok()) then
      deallocate(j_loc, x_loc, loc_loc, deloc_loc, exc_loc)
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    ! 5. Francisco et al. (2016) atomic scaling partition
    allow_exp = (allow_experimental_non_atomic /= 0_c_int32_t)
    call compute_pendas_2016_partition(nb, part%kind, x_loc, exc_loc, xc%hyb_exx_frac, &
                                       dft_xc, err, allow_experimental_non_atomic=allow_exp)
    if (.not. err%is_ok()) then
      deallocate(j_loc, x_loc, loc_loc, deloc_loc, exc_loc)
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    ! 6. Assemble full DFT-IQA
    if (has_basin_groups) then
      call assemble_dft_iqa(res1e, part, sys%natom, sys%nuclear_charges, sys%coords, &
                            j_loc, x_loc, dft_xc, loc_loc, deloc_loc, int(nuclear_policy, i32), iqa, err, &
                            raw_basin_ids_in=grp_raw_ids(1:grp_n_raw), &
                            raw_to_group_in=grp_raw_to_group(1:grp_n_raw))
    else
      call assemble_dft_iqa(res1e, part, sys%natom, sys%nuclear_charges, sys%coords, &
                            j_loc, x_loc, dft_xc, loc_loc, deloc_loc, int(nuclear_policy, i32), iqa, err)
    end if
    deallocate(j_loc, x_loc, loc_loc, deloc_loc, exc_loc)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    t1 = wall_time_sec()
    perf%t_total     = t1 - t0
    perf%peak_rss_mb = peak_rss_mb()
    last_perf        = perf
    out_all_nuclei_assigned = merge(1_c_int32_t, 0_c_int32_t, iqa%all_nuclei_assigned)
    out_n_guarded           = int(iqa%n_guarded_basins, c_int32_t)

    do k = 1_i32, sys%natom
      nucleus_to_basin(k) = int(iqa%nucleus_to_basin(k), c_int32_t)
      do l = 1_i32, sys%natom
        v_nn((k - 1_i32) * sys%natom + l) = real(iqa%v_nn(k, l), c_double)
      end do
    end do

    ncopy = min(nb, int(max_basins, i32))
    do a = 1_i32, ncopy
      basin_ids(a)      = int(iqa%basin_ids(a), c_int64_t)
      pop_alpha(a)      = real(iqa%pop_alpha(a), c_double)
      pop_beta(a)       = real(iqa%pop_beta(a), c_double)
      kinetic_tau(a)    = real(iqa%kinetic_tau(a), c_double)
      kinetic_lap(a)    = real(iqa%kinetic_lap(a), c_double)
      loc_idx(a)        = real(iqa%loc_idx(a), c_double)
      exc_semi_basin(a) = real(iqa%exc_semi_basin(a), c_double)
      lambda_scale(a)   = real(iqa%lambda_scale(a), c_double)
      vxc_intra(a)      = real(iqa%vxc_intra(a), c_double)
      e_self(a)         = real(iqa%e_self(a), c_double)
      do k = 1_i32, sys%natom
        v_en((a - 1_i32) * sys%natom + k) = real(iqa%v_en(a, k), c_double)
      end do
      do b = 1_i32, ncopy
        j_matrix((a - 1_i32) * int(max_basins, i32) + b)     = real(iqa%j_matrix(a, b), c_double)
        x_matrix((a - 1_i32) * int(max_basins, i32) + b)     = real(iqa%x_matrix(a, b), c_double)
        deloc_matrix((a - 1_i32) * int(max_basins, i32) + b) = real(iqa%deloc_matrix(a, b), c_double)
        v_cl((a - 1_i32) * int(max_basins, i32) + b)         = real(iqa%v_cl(a, b), c_double)
        v_xc((a - 1_i32) * int(max_basins, i32) + b)         = real(iqa%v_xc(a, b), c_double)
        e_inter((a - 1_i32) * int(max_basins, i32) + b)      = real(iqa%e_inter(a, b), c_double)
      end do
    end do

    scalars_out(1)  = real(iqa%total_kinetic_tau,    c_double)
    scalars_out(2)  = real(iqa%total_v_en,           c_double)
    scalars_out(3)  = real(iqa%total_e_hartree,      c_double)
    scalars_out(4)  = real(iqa%total_e_exchange,     c_double)
    scalars_out(5)  = real(iqa%total_v_nn,           c_double)
    scalars_out(6)  = real(iqa%total_e_components,   c_double)
    scalars_out(7)  = real(iqa%total_e_assembled,    c_double)
    scalars_out(8)  = real(iqa%assembly_residual,    c_double)
    scalars_out(9)  = real(iqa%unassigned_electrons, c_double)
    scalars_out(10) = real(iqa%tail_electrons,       c_double)
    scalars_out(11) = real(t1 - t0,                  c_double)
    scalars_out(12) = real(peak_rss_mb(),            c_double)
    scalars_out(13) = real(iqa%total_exc_semi,       c_double)
    scalars_out(14) = real(iqa%total_exc_dft,        c_double)
    scalars_out(15) = real(iqa%hyb_exx_frac,         c_double)
    scalars_out(16) = real(iqa%dft_additivity_res,   c_double)
    rc = LIBRSBINT_OK
  end function c_run_dft_iqa

  integer(c_int32_t) function c_run_rdm2_iqa(quad_handle, part_handle, sys_handle, &
      basis_handle, state_handle, nmo, dm1_ptr, dm2_ptr, ordering, eig_tol, tol_invariant, &
      backend, eps_fmm, duffy_order, nuclear_policy, max_basins, out_nbasins, &
      out_all_nuclei_assigned, out_factor_rank, basin_ids, nucleus_to_basin, &
      pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, v_nn, j_matrix, w_xc_matrix, &
      w_full_matrix, e_self, v_cl, v_xc, e_inter, scalars_out) &
      bind(C, name="librsbint_run_rdm2_iqa") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, part_handle, sys_handle, basis_handle, state_handle
    integer(c_int32_t), value, intent(in) :: nmo, ordering, backend, duffy_order, nuclear_policy, max_basins
    type(c_ptr),        value, intent(in) :: dm1_ptr, dm2_ptr
    real(c_double),     value, intent(in) :: eig_tol, tol_invariant, eps_fmm
    integer(c_int32_t), intent(out) :: out_nbasins, out_all_nuclei_assigned, out_factor_rank
    integer(c_int64_t), intent(out) :: basin_ids(*)
    integer(c_int32_t), intent(out) :: nucleus_to_basin(*)
    real(c_double),     intent(out) :: pop_alpha(*), pop_beta(*), kinetic_tau(*), kinetic_lap(*)
    real(c_double),     intent(out) :: v_en(*), v_nn(*), j_matrix(*), w_xc_matrix(*), w_full_matrix(*)
    real(c_double),     intent(out) :: e_self(*), v_cl(*), v_xc(*), e_inter(*), scalars_out(18)

    type(c_ptr) :: qp, pp, sp, bp, stp
    type(quadrature_t),       pointer :: q
    type(partition_t),        pointer :: part
    type(system_t),           pointer :: sys
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(one_electron_results_t) :: res1e
    type(rdm2_factors_t)         :: factors
    type(iqa_results_t)          :: iqa
    type(perf_counters_t)        :: perf
    type(error_t) :: err
    real(dp), allocatable :: dm1_f(:,:), dm2_f(:,:,:,:)
    real(dp), allocatable :: rho_tot(:), j_loc(:,:), wxc_loc(:,:), wfull_loc(:,:)
    integer(i32), allocatable :: slot_map(:)
    integer(i32) :: n, nb
    real(dp) :: t0, t1, t1e0, tc0, n_elec

    call clear_last_error()
    out_nbasins = 0_c_int32_t
    out_all_nuclei_assigned = 0_c_int32_t
    out_factor_rank = 0_c_int32_t
    scalars_out = 0.0_c_double
    t0 = wall_time_sec()

    n = int(nmo, i32)
    if (n <= 0_i32 .or. .not. c_associated(dm1_ptr) .or. .not. c_associated(dm2_ptr)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid nmo or NULL 1-RDM/2-RDM pointer")
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    call handle_lookup(int(quad_handle,  i64), HANDLE_KIND_QUADRATURE, qp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(part_handle,  i64), HANDLE_KIND_PARTITION,  pp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(sys_handle,   i64), HANDLE_KIND_SYSTEM,     sp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS,      bp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE,      stp, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    call c_f_pointer(qp,  q)
    call c_f_pointer(pp,  part)
    call c_f_pointer(sp,  sys)
    call c_f_pointer(bp,  bas)
    call c_f_pointer(stp, st)

    call unpack_rdm12_c(n, dm1_ptr, dm2_ptr, dm1_f, dm2_f, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    n_elec = st%n_alpha + st%n_beta

    ! 1. Validate 2-RDM invariants and factorize XC part (D2 - D1 x D1)
    call rdm2_validate_and_factorize(n, n_elec, dm1_f, dm2_f, int(ordering, i32), .true., &
                                     real(eig_tol, dp), real(tol_invariant, dp), factors, err)
    deallocate(dm1_f, dm2_f)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    out_factor_rank = int(factors%rank, c_int32_t)

    ! 2. One-electron observables (uses correlated AO 1-RDM stored in state!)
    t1e0 = wall_time_sec()
    call run_one_electron_with_groups(q, part, bas, st, sys, int(duffy_order, i32), res1e, err)
    perf%t_1e = wall_time_sec() - t1e0
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    nb = res1e%nbasins
    out_nbasins = int(nb, c_int32_t)
    if (nb == 0_i32) then; rc = LIBRSBINT_OK; return; end if

    call build_point_slot_map(q, res1e%basin_ids(1:nb), nb, slot_map)

    ! 3. Classical Coulomb J_AB from correlated density rho(r)
    allocate(rho_tot(q%nq), j_loc(nb, nb), wxc_loc(nb, nb), wfull_loc(nb, nb))
    call eval_rho_tot_omp(q, bas, st, rho_tot)

    tc0 = wall_time_sec()
    if (backend == 0_c_int32_t) then
      call compute_direct_coulomb_matrix(q, rho_tot, rho_tot, res1e%basin_ids(1:nb), nb, j_loc, err, &
                                         slot_of_pt_in=slot_map)
    else
      call compute_fmm_coulomb_matrix(q, rho_tot, rho_tot, res1e%basin_ids(1:nb), nb, j_loc, err, &
                                      eps_fmm=real(eps_fmm, dp), max_batch_nd=global_cfg%fmm_batch_cap, &
                                      max_mem_mb=global_cfg%max_memory_mb, perf=perf, &
                                      slot_of_pt_in=slot_map, mpi_ctx=global_mpi_ctx)
    end if
    perf%t_coulomb = wall_time_sec() - tc0
    deallocate(rho_tot)
    if (.not. err%is_ok()) then
      deallocate(slot_map, j_loc, wxc_loc, wfull_loc)
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    ! 4. Correlated XC pair matrix W_xc(A,B) from indefinite factorized 2-RDM
    call compute_rdm2_basin_matrix(q, bas, st, factors, res1e%basin_ids(1:nb), nb, wxc_loc, err, &
                                   backend=int(backend, i32), eps_fmm=real(eps_fmm, dp), &
                                   max_batch_factors=global_cfg%fmm_batch_cap, &
                                   max_mem_mb=global_cfg%max_memory_mb, &
                                   slot_of_pt_in=slot_map, mpi_ctx=global_mpi_ctx, perf=perf)
    deallocate(slot_map)
    if (.not. err%is_ok()) then
      deallocate(j_loc, wxc_loc, wfull_loc)
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if
    wfull_loc = j_loc + wxc_loc

    ! 5. Assemble correlated IQA
    if (has_basin_groups) then
      call assemble_rdm2_iqa(res1e, part, sys%natom, sys%nuclear_charges, sys%coords, &
                             j_loc, wxc_loc, int(nuclear_policy, i32), iqa, err, &
                             raw_basin_ids_in=grp_raw_ids(1:grp_n_raw), &
                             raw_to_group_in=grp_raw_to_group(1:grp_n_raw))
    else
      call assemble_rdm2_iqa(res1e, part, sys%natom, sys%nuclear_charges, sys%coords, &
                             j_loc, wxc_loc, int(nuclear_policy, i32), iqa, err)
    end if
    if (.not. err%is_ok()) then
      deallocate(j_loc, wxc_loc, wfull_loc)
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    t1 = wall_time_sec()
    perf%t_total     = t1 - t0
    perf%peak_rss_mb = peak_rss_mb()
    last_perf        = perf
    call copy_rdm2_iqa_outputs(sys, iqa, nb, int(max_basins, i32), j_loc, wxc_loc, wfull_loc, &
                               factors%diag, t1 - t0, out_all_nuclei_assigned, basin_ids, &
                               nucleus_to_basin, pop_alpha, pop_beta, kinetic_tau, kinetic_lap, &
                               v_en, v_nn, j_matrix, w_xc_matrix, w_full_matrix, e_self, v_cl, &
                               v_xc, e_inter, scalars_out)

    deallocate(j_loc, wxc_loc, wfull_loc)
    rc = LIBRSBINT_OK
  end function c_run_rdm2_iqa

  integer(c_int32_t) function c_basin_overlaps(quad_handle, basis_handle, state_handle, &
      rho_vol_cut, max_basins, out_nbasins, basin_ids, loc_idx, deloc_matrix, volumes) &
      bind(C, name="librsbint_basin_overlaps") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, basis_handle, state_handle
    real(c_double),     value, intent(in) :: rho_vol_cut
    integer(c_int32_t), value, intent(in) :: max_basins
    integer(c_int32_t), intent(out) :: out_nbasins
    integer(c_int64_t), intent(out) :: basin_ids(*)
    real(c_double),     intent(out) :: loc_idx(*), deloc_matrix(*), volumes(*)

    type(c_ptr) :: qp, bp, stp
    type(quadrature_t),       pointer :: q
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(error_t) :: err
    integer(i64), allocatable :: uniq_ids(:)
    real(dp),     allocatable :: loc_loc(:), deloc_loc(:,:), vol_loc(:), ra(:), rb(:)
    integer(i32) :: nb, ncopy, cap, a, b, k, i, j, slot, nchunk
    integer(i64) :: iq, q0, q1, bid, tmp
    integer(i64), parameter :: CHUNK = 2048_i64
    real(dp) :: rcut
    logical :: found

    call clear_last_error()
    out_nbasins = 0_c_int32_t
    rcut = real(rho_vol_cut, dp)

    call handle_lookup(int(quad_handle,  i64), HANDLE_KIND_QUADRATURE, qp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS,      bp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE,      stp, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    call c_f_pointer(qp,  q)
    call c_f_pointer(bp,  bas)
    call c_f_pointer(stp, st)

    cap = max(16_i32, int(max_basins, i32))
    allocate(uniq_ids(cap))
    nb = 0_i32
    do iq = 1_i64, q%nq
      bid = q%basin_id(iq)
      if (q%status(iq) /= CLASS_OK .or. bid <= 0_i64) cycle
      found = .false.
      do k = 1_i32, nb
        if (uniq_ids(k) == bid) then; found = .true.; exit; end if
      end do
      if (.not. found .and. nb < cap) then
        nb = nb + 1_i32; uniq_ids(nb) = bid
      end if
    end do
    do i = 1_i32, nb - 1_i32
      do j = i + 1_i32, nb
        if (uniq_ids(j) < uniq_ids(i)) then
          tmp = uniq_ids(i); uniq_ids(i) = uniq_ids(j); uniq_ids(j) = tmp
        end if
      end do
    end do

    out_nbasins = int(nb, c_int32_t)
    if (nb == 0_i32 .or. q%nq == 0_i64) then
      deallocate(uniq_ids); rc = LIBRSBINT_OK; return
    end if

    allocate(loc_loc(nb), deloc_loc(nb, nb), vol_loc(nb))
    loc_loc = 0.0_dp; deloc_loc = 0.0_dp; vol_loc = 0.0_dp

    if (st%has_mo) then
      call compute_basin_overlaps_and_deloc(q, bas, st, uniq_ids(1:nb), nb, loc_loc, deloc_loc, err)
      if (.not. err%is_ok()) then
        deallocate(uniq_ids, loc_loc, deloc_loc, vol_loc)
        call record_error(err); rc = int(err%code, c_int32_t); return
      end if
    end if

    ! Compute basin volume (within rho >= rcut if rcut > 0, else full box)
    allocate(ra(min(CHUNK, q%nq)), rb(min(CHUNK, q%nq)))
    q0 = 1_i64
    do while (q0 <= q%nq)
      q1 = min(q%nq, q0 + CHUNK - 1_i64)
      nchunk = int(q1 - q0 + 1_i64, i32)
      if (rcut > 0.0_dp) then
        call eval_density_batch(bas, st, q%x(:, q0:q1), ra(1:nchunk), rb(1:nchunk))
      end if
      do i = 1_i32, nchunk
        iq = q0 + int(i - 1_i32, i64)
        if (q%status(iq) == CLASS_OK .and. q%basin_id(iq) > 0_i64) then
          if (rcut <= 0.0_dp .or. (ra(i) + rb(i) >= rcut)) then
            slot = 0_i32
            do k = 1_i32, nb
              if (uniq_ids(k) == q%basin_id(iq)) then; slot = k; exit; end if
            end do
            if (slot > 0_i32) vol_loc(slot) = vol_loc(slot) + q%w(iq)
          end if
        end if
      end do
      q0 = q1 + 1_i64
    end do
    deallocate(ra, rb)

    ncopy = min(nb, int(max_basins, i32))
    do a = 1_i32, ncopy
      basin_ids(a) = int(uniq_ids(a), c_int64_t)
      loc_idx(a)   = real(loc_loc(a), c_double)
      volumes(a)   = real(vol_loc(a), c_double)
      do b = 1_i32, ncopy
        deloc_matrix((a - 1_i32) * int(max_basins, i32) + b) = real(deloc_loc(a, b), c_double)
      end do
    end do

    deallocate(uniq_ids, loc_loc, deloc_loc, vol_loc)
    rc = LIBRSBINT_OK
  end function c_basin_overlaps

  subroutine eval_rho_tot_omp(q, bas, st, rho_tot)
    type(quadrature_t),       intent(in)  :: q
    type(gaussian_basis_t),   intent(in)  :: bas
    type(electronic_state_t), intent(in)  :: st
    real(dp),                 intent(out) :: rho_tot(q%nq)
    integer(i32) :: ic, npts_c
    integer(i64) :: q0, q1
    integer(i64), parameter :: CHUNK = 2048_i64
    real(dp), allocatable :: ra(:), rb(:)

    if (q%nq <= 0_i64) return
    if (q%ncells > 0_i32) then
      !$omp parallel default(none) shared(q, bas, st, rho_tot) private(ic, q0, q1, npts_c, ra, rb)
      !$omp do schedule(dynamic, 4)
      do ic = 1_i32, q%ncells
        q0 = q%cell_offsets(ic); q1 = q%cell_offsets(ic + 1_i32) - 1_i64
        npts_c = int(q1 - q0 + 1_i64, i32)
        if (npts_c <= 0_i32) cycle
        allocate(ra(npts_c), rb(npts_c))
        call eval_density_batch(bas, st, q%x(:, q0:q1), ra, rb)
        rho_tot(q0:q1) = ra + rb
        deallocate(ra, rb)
      end do
      !$omp end do
      !$omp end parallel
    else
      allocate(ra(min(CHUNK, q%nq)), rb(min(CHUNK, q%nq)))
      q0 = 1_i64
      do while (q0 <= q%nq)
        q1 = min(q%nq, q0 + CHUNK - 1_i64)
        npts_c = int(q1 - q0 + 1_i64, i32)
        call eval_density_batch(bas, st, q%x(:, q0:q1), ra(1:npts_c), rb(1:npts_c))
        rho_tot(q0:q1) = ra(1:npts_c) + rb(1:npts_c)
        q0 = q1 + 1_i64
      end do
      deallocate(ra, rb)
    end if
  end subroutine eval_rho_tot_omp

  subroutine run_one_electron_with_groups(q, part, bas, st, sys, duffy_order, res1e, err)
    type(quadrature_t),          intent(in)  :: q
    type(partition_t),           intent(in)  :: part
    type(gaussian_basis_t),      intent(in)  :: bas
    type(electronic_state_t),    intent(in)  :: st
    type(system_t),              intent(in)  :: sys
    integer(i32),                intent(in)  :: duffy_order
    type(one_electron_results_t),intent(out) :: res1e
    type(error_t),               intent(out) :: err

    if (has_basin_groups) then
      call integrate_one_electron(q, part, bas, st, sys%natom, sys%nuclear_charges, sys%coords, &
                                  res1e, err, duffy_order=duffy_order, &
                                  raw_basin_ids_in=grp_raw_ids(1:grp_n_raw), &
                                  raw_to_group_in=grp_raw_to_group(1:grp_n_raw), &
                                  n_groups_in=grp_n_groups, mpi_ctx=global_mpi_ctx)
    else
      call integrate_one_electron(q, part, bas, st, sys%natom, sys%nuclear_charges, sys%coords, &
                                  res1e, err, duffy_order=duffy_order, mpi_ctx=global_mpi_ctx)
    end if
  end subroutine run_one_electron_with_groups

  subroutine unpack_rdm12_c(n, dm1_ptr, dm2_ptr, dm1_f, dm2_f, err)
    integer(i32), intent(in) :: n
    type(c_ptr),  intent(in) :: dm1_ptr, dm2_ptr
    real(dp), allocatable, intent(out) :: dm1_f(:,:), dm2_f(:,:,:,:)
    type(error_t), intent(out) :: err
    real(c_double), pointer :: dm1_raw(:), dm2_raw(:)
    integer(i32) :: p, qq, r, s, istat
    integer(i64) :: n64, idx4

    call err%clear()
    n64 = int(n, i64)
    call c_f_pointer(dm1_ptr, dm1_raw, [n64 * n64])
    call c_f_pointer(dm2_ptr, dm2_raw, [n64**4])
    allocate(dm1_f(n, n), dm2_f(n, n, n, n), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate 2-RDM unpack buffer")
      return
    end if
    do p = 1_i32, n
      do qq = 1_i32, n
        dm1_f(p, qq) = real(dm1_raw(int(p - 1_i32, i64) * n64 + int(qq, i64)), dp)
      end do
    end do
    do p = 1_i32, n
      do qq = 1_i32, n
        do r = 1_i32, n
          do s = 1_i32, n
            idx4 = (((int(p - 1_i32, i64) * n64 + int(qq - 1_i32, i64)) * n64 + &
                    int(r - 1_i32, i64)) * n64) + int(s, i64)
            dm2_f(p, qq, r, s) = real(dm2_raw(idx4), dp)
          end do
        end do
      end do
    end do
  end subroutine unpack_rdm12_c

  subroutine copy_rdm2_iqa_outputs(sys, iqa, nb, max_basins, j_loc, wxc_loc, wfull_loc, diag, &
      elapsed_s, out_all_nuclei_assigned, basin_ids, nucleus_to_basin, pop_alpha, pop_beta, &
      kinetic_tau, kinetic_lap, v_en, v_nn, j_matrix, w_xc_matrix, w_full_matrix, e_self, &
      v_cl, v_xc, e_inter, scalars_out)
    type(system_t),           intent(in)  :: sys
    type(iqa_results_t),      intent(in)  :: iqa
    integer(i32),             intent(in)  :: nb, max_basins
    real(dp),                 intent(in)  :: j_loc(nb, nb), wxc_loc(nb, nb), wfull_loc(nb, nb)
    type(rdm2_diagnostics_t), intent(in)  :: diag
    real(dp),                 intent(in)  :: elapsed_s
    integer(c_int32_t),       intent(out) :: out_all_nuclei_assigned
    integer(c_int64_t),       intent(out) :: basin_ids(*)
    integer(c_int32_t),       intent(out) :: nucleus_to_basin(*)
    real(c_double),           intent(out) :: pop_alpha(*), pop_beta(*), kinetic_tau(*), kinetic_lap(*)
    real(c_double),           intent(out) :: v_en(*), v_nn(*), j_matrix(*), w_xc_matrix(*), w_full_matrix(*)
    real(c_double),           intent(out) :: e_self(*), v_cl(*), v_xc(*), e_inter(*), scalars_out(18)
    integer(i32) :: ncopy, a, b, k, l

    out_all_nuclei_assigned = merge(1_c_int32_t, 0_c_int32_t, iqa%all_nuclei_assigned)
    do k = 1_i32, sys%natom
      nucleus_to_basin(k) = int(iqa%nucleus_to_basin(k), c_int32_t)
      do l = 1_i32, sys%natom
        v_nn((k - 1_i32) * sys%natom + l) = real(iqa%v_nn(k, l), c_double)
      end do
    end do

    ncopy = min(nb, max_basins)
    do a = 1_i32, ncopy
      basin_ids(a)   = int(iqa%basin_ids(a), c_int64_t)
      pop_alpha(a)   = real(iqa%pop_alpha(a), c_double)
      pop_beta(a)    = real(iqa%pop_beta(a), c_double)
      kinetic_tau(a) = real(iqa%kinetic_tau(a), c_double)
      kinetic_lap(a) = real(iqa%kinetic_lap(a), c_double)
      e_self(a)      = real(iqa%e_self(a), c_double)
      do k = 1_i32, sys%natom
        v_en((a - 1_i32) * sys%natom + k) = real(iqa%v_en(a, k), c_double)
      end do
      do b = 1_i32, ncopy
        j_matrix((a - 1_i32) * max_basins + b)      = real(j_loc(a, b), c_double)
        w_xc_matrix((a - 1_i32) * max_basins + b)   = real(wxc_loc(a, b), c_double)
        w_full_matrix((a - 1_i32) * max_basins + b) = real(wfull_loc(a, b), c_double)
        v_cl((a - 1_i32) * max_basins + b)          = real(iqa%v_cl(a, b), c_double)
        v_xc((a - 1_i32) * max_basins + b)          = real(iqa%v_xc(a, b), c_double)
        e_inter((a - 1_i32) * max_basins + b)       = real(iqa%e_inter(a, b), c_double)
      end do
    end do

    scalars_out(1)  = real(iqa%total_kinetic_tau,    c_double)
    scalars_out(2)  = real(iqa%total_v_en,           c_double)
    scalars_out(3)  = real(iqa%total_e_hartree,      c_double)
    scalars_out(4)  = real(iqa%total_e_exchange,     c_double)
    scalars_out(5)  = real(iqa%total_v_nn,           c_double)
    scalars_out(6)  = real(iqa%total_e_components,   c_double)
    scalars_out(7)  = real(iqa%total_e_assembled,    c_double)
    scalars_out(8)  = real(iqa%assembly_residual,    c_double)
    scalars_out(9)  = real(iqa%unassigned_electrons, c_double)
    scalars_out(10) = real(iqa%tail_electrons,       c_double)
    scalars_out(11) = real(elapsed_s,                c_double)
    scalars_out(12) = real(peak_rss_mb(),            c_double)
    scalars_out(13) = real(diag%trace_val,           c_double)
    scalars_out(14) = real(diag%trace_err,           c_double)
    scalars_out(15) = real(diag%contraction_err,     c_double)
    scalars_out(16) = real(diag%discarded_frob_norm, c_double)
    scalars_out(17) = real(diag%recon_err_max,       c_double)
    scalars_out(18) = real(0.5_dp * sum(wfull_loc),  c_double)
  end subroutine copy_rdm2_iqa_outputs

  subroutine build_point_slot_map(q, basin_ids, nb, slot_map)
    type(quadrature_t), intent(in)  :: q
    integer(i32),       intent(in)  :: nb
    integer(i64),       intent(in)  :: basin_ids(nb)
    integer(i32), allocatable, intent(out) :: slot_map(:)
    integer(i64) :: iq, bid
    integer(i32) :: lo, hi, mid, s

    allocate(slot_map(max(1_i64, q%nq)))
    slot_map = 0_i32
    if (q%nq <= 0_i64 .or. nb <= 0_i32) return

    if (has_basin_groups) then
      !$omp parallel do default(none) &
      !$omp shared(q, grp_raw_ids, grp_raw_to_group, grp_n_raw, slot_map) &
      !$omp private(iq, bid, lo, hi, mid, s) schedule(static)
      do iq = 1_i64, q%nq
        if (q%status(iq) == CLASS_OK .and. q%basin_id(iq) > 0_i64) then
          bid = q%basin_id(iq)
          s = 0_i32; lo = 1_i32; hi = grp_n_raw
          do while (lo <= hi)
            mid = (lo + hi) / 2_i32
            if (grp_raw_ids(mid) == bid) then
              s = grp_raw_to_group(mid); exit
            else if (grp_raw_ids(mid) < bid) then
              lo = mid + 1_i32
            else
              hi = mid - 1_i32
            end if
          end do
          slot_map(iq) = s
        end if
      end do
      !$omp end parallel do
    else
      !$omp parallel do default(none) &
      !$omp shared(q, basin_ids, nb, slot_map) &
      !$omp private(iq, bid, lo, hi, mid, s) schedule(static)
      do iq = 1_i64, q%nq
        if (q%status(iq) == CLASS_OK .and. q%basin_id(iq) > 0_i64) then
          bid = q%basin_id(iq)
          s = 0_i32; lo = 1_i32; hi = nb
          do while (lo <= hi)
            mid = (lo + hi) / 2_i32
            if (basin_ids(mid) == bid) then
              s = mid; exit
            else if (basin_ids(mid) < bid) then
              lo = mid + 1_i32
            else
              hi = mid - 1_i32
            end if
          end do
          slot_map(iq) = s
        end if
      end do
      !$omp end parallel do
    end if
  end subroutine build_point_slot_map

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
    integer(i32) :: i, j, tmpm
    integer(i64) :: tmpi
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
      if (grp_raw_to_group(i) < 0_i32 .or. grp_raw_to_group(i) > grp_n_groups) then
        deallocate(grp_raw_ids, grp_raw_to_group)
        grp_n_raw = 0_i32; grp_n_groups = 0_i32
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Group slot out of range in librsbint_set_basin_groups")
        call record_error(err); rc = int(err%code, c_int32_t); return
      end if
    end do

    do i = 1_i32, grp_n_raw - 1_i32
      do j = i + 1_i32, grp_n_raw
        if (grp_raw_ids(j) < grp_raw_ids(i)) then
          tmpi = grp_raw_ids(i); grp_raw_ids(i) = grp_raw_ids(j); grp_raw_ids(j) = tmpi
          tmpm = grp_raw_to_group(i); grp_raw_to_group(i) = grp_raw_to_group(j); grp_raw_to_group(j) = tmpm
        end if
      end do
    end do

    has_basin_groups = .true.
    rc = LIBRSBINT_OK
  end function c_set_basin_groups

  integer(c_int32_t) function c_run_cas_rdm2_iqa(quad_handle, part_handle, sys_handle, &
      basis_handle, state_handle, n_core, n_act, dm1_ptr, dm2_ptr, ordering, eig_tol, tol_invariant, &
      backend, eps_fmm, duffy_order, nuclear_policy, max_basins, out_nbasins, &
      out_all_nuclei_assigned, out_factor_rank, basin_ids, nucleus_to_basin, &
      pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, v_nn, j_matrix, w_xc_matrix, &
      w_full_matrix, e_self, v_cl, v_xc, e_inter, scalars_out) &
      bind(C, name="librsbint_run_cas_rdm2_iqa") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, part_handle, sys_handle, basis_handle, state_handle
    integer(c_int32_t), value, intent(in) :: n_core, n_act, ordering, backend, duffy_order, nuclear_policy, max_basins
    type(c_ptr),        value, intent(in) :: dm1_ptr, dm2_ptr
    real(c_double),     value, intent(in) :: eig_tol, tol_invariant, eps_fmm
    integer(c_int32_t), intent(out) :: out_nbasins, out_all_nuclei_assigned, out_factor_rank
    integer(c_int64_t), intent(out) :: basin_ids(*)
    integer(c_int32_t), intent(out) :: nucleus_to_basin(*)
    real(c_double),     intent(out) :: pop_alpha(*), pop_beta(*), kinetic_tau(*), kinetic_lap(*)
    real(c_double),     intent(out) :: v_en(*), v_nn(*), j_matrix(*), w_xc_matrix(*), w_full_matrix(*)
    real(c_double),     intent(out) :: e_self(*), v_cl(*), v_xc(*), e_inter(*), scalars_out(18)

    type(c_ptr) :: qp, pp, sp, bp, stp
    type(quadrature_t),       pointer :: q
    type(partition_t),        pointer :: part
    type(system_t),           pointer :: sys
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(one_electron_results_t) :: res1e
    type(rdm2_diagnostics_t)     :: cas_diag
    type(iqa_results_t)          :: iqa
    type(perf_counters_t)        :: perf
    type(error_t) :: err
    real(dp), allocatable :: dm1_f(:,:), dm2_f(:,:,:,:), rho_tot(:)
    real(dp), allocatable :: j_loc(:,:), wxc_loc(:,:), wfull_loc(:,:)
    integer(i32), allocatable :: slot_map(:)
    integer(i32) :: na, nb, rank_act
    real(dp) :: t0, t1, t1e0, tc0

    call clear_last_error()
    out_nbasins = 0_c_int32_t
    out_all_nuclei_assigned = 0_c_int32_t
    out_factor_rank = 0_c_int32_t
    scalars_out = 0.0_c_double
    t0 = wall_time_sec()

    na = int(n_act, i32)
    if (na <= 0_i32 .or. n_core < 0_c_int32_t .or. .not. c_associated(dm1_ptr) .or. .not. c_associated(dm2_ptr)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid n_core/n_act or NULL active RDM pointer")
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    call handle_lookup(int(quad_handle,  i64), HANDLE_KIND_QUADRATURE, qp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(part_handle,  i64), HANDLE_KIND_PARTITION,  pp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(sys_handle,   i64), HANDLE_KIND_SYSTEM,     sp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS,      bp,  err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE,      stp, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    call c_f_pointer(qp,  q)
    call c_f_pointer(pp,  part)
    call c_f_pointer(sp,  sys)
    call c_f_pointer(bp,  bas)
    call c_f_pointer(stp, st)

    call unpack_rdm12_c(na, dm1_ptr, dm2_ptr, dm1_f, dm2_f, err)
    if (.not. err%is_ok()) then; call record_error(err); rc = int(err%code, c_int32_t); return; end if

    t1e0 = wall_time_sec()
    call run_one_electron_with_groups(q, part, bas, st, sys, int(duffy_order, i32), res1e, err)
    perf%t_1e = wall_time_sec() - t1e0
    if (.not. err%is_ok()) then
      deallocate(dm1_f, dm2_f); call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    nb = res1e%nbasins
    out_nbasins = int(nb, c_int32_t)
    if (nb == 0_i32) then
      deallocate(dm1_f, dm2_f); rc = LIBRSBINT_OK; return
    end if

    call build_point_slot_map(q, res1e%basin_ids(1:nb), nb, slot_map)

    allocate(rho_tot(q%nq), j_loc(nb, nb), wxc_loc(nb, nb), wfull_loc(nb, nb))
    call eval_rho_tot_omp(q, bas, st, rho_tot)

    tc0 = wall_time_sec()
    if (backend == 0_c_int32_t) then
      call compute_direct_coulomb_matrix(q, rho_tot, rho_tot, res1e%basin_ids(1:nb), nb, j_loc, err, &
                                         slot_of_pt_in=slot_map)
    else
      call compute_fmm_coulomb_matrix(q, rho_tot, rho_tot, res1e%basin_ids(1:nb), nb, j_loc, err, &
                                      eps_fmm=real(eps_fmm, dp), max_batch_nd=global_cfg%fmm_batch_cap, &
                                      max_mem_mb=global_cfg%max_memory_mb, perf=perf, &
                                      slot_of_pt_in=slot_map, mpi_ctx=global_mpi_ctx)
    end if
    perf%t_coulomb = wall_time_sec() - tc0
    deallocate(rho_tot)
    if (.not. err%is_ok()) then
      deallocate(dm1_f, dm2_f, slot_map, j_loc, wxc_loc, wfull_loc)
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    call compute_cas_rdm2_xc_matrix(q, bas, st, int(n_core, i32), na, dm1_f, dm2_f, &
                                    int(ordering, i32), real(eig_tol, dp), real(tol_invariant, dp), &
                                    res1e%basin_ids(1:nb), nb, wxc_loc, rank_act, cas_diag, err, &
                                    backend=int(backend, i32), eps_fmm=real(eps_fmm, dp), &
                                    eps_screen=global_cfg%eps_screen, &
                                    localize_core=global_cfg%localize_mos, &
                                    max_mem_mb=global_cfg%max_memory_mb, &
                                    fmm_batch_cap=global_cfg%fmm_batch_cap, &
                                    slot_of_pt_in=slot_map, mpi_ctx=global_mpi_ctx, perf=perf)
    deallocate(dm1_f, dm2_f, slot_map)
    if (.not. err%is_ok()) then
      deallocate(j_loc, wxc_loc, wfull_loc)
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    out_factor_rank = int(rank_act, c_int32_t)
    wfull_loc = j_loc + wxc_loc

    if (has_basin_groups) then
      call assemble_rdm2_iqa(res1e, part, sys%natom, sys%nuclear_charges, sys%coords, &
                             j_loc, wxc_loc, int(nuclear_policy, i32), iqa, err, &
                             raw_basin_ids_in=grp_raw_ids(1:grp_n_raw), &
                             raw_to_group_in=grp_raw_to_group(1:grp_n_raw))
    else
      call assemble_rdm2_iqa(res1e, part, sys%natom, sys%nuclear_charges, sys%coords, &
                             j_loc, wxc_loc, int(nuclear_policy, i32), iqa, err)
    end if
    if (.not. err%is_ok()) then
      deallocate(j_loc, wxc_loc, wfull_loc)
      call record_error(err); rc = int(err%code, c_int32_t); return
    end if

    t1 = wall_time_sec()
    perf%t_total     = t1 - t0
    perf%peak_rss_mb = peak_rss_mb()
    last_perf        = perf
    call copy_rdm2_iqa_outputs(sys, iqa, nb, int(max_basins, i32), j_loc, wxc_loc, wfull_loc, &
                               cas_diag, t1 - t0, out_all_nuclei_assigned, basin_ids, &
                               nucleus_to_basin, pop_alpha, pop_beta, kinetic_tau, kinetic_lap, &
                               v_en, v_nn, j_matrix, w_xc_matrix, w_full_matrix, e_self, v_cl, &
                               v_xc, e_inter, scalars_out)

    deallocate(j_loc, wxc_loc, wfull_loc)
    rc = LIBRSBINT_OK
  end function c_run_cas_rdm2_iqa

end module librsbint_c_api
