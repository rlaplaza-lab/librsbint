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
  use librsbint_mpi_context,only: mpi_context_t, mpi_ctx_init, mpi_ctx_finalize, &
                                  mpi_bcast_1d_dp, mpi_bcast_2d_dp
  use librsbint_utils,      only: find_basin_slot, sort_i64_asc, &
                                  build_point_slot_map_raw => build_point_slot_map
  use librsbint_provenance, only: build_provenance_summary
  use librsbint_handles,    only: HANDLE_KIND_SYSTEM, HANDLE_KIND_BASIS, HANDLE_KIND_STATE, &
                                  HANDLE_KIND_PARTITION, HANDLE_KIND_QUADRATURE, &
                                  HANDLE_KIND_PERIODIC_GRID, &
                                  handle_registry_init, handle_registry_shutdown, &
                                  handle_register, handle_lookup, handle_destroy, &
                                  handle_active_count
  use librsbint_lattice,    only: lattice_t, lattice_init, lattice_wrap_cart, lattice_mic_vec, &
                                  ewald_nuclear_repulsion
  use librsbint_periodic_grid, only: periodic_grid_t, periodic_grid_init, &
                                     periodic_grid_set_tau, periodic_grid_set_bloch
  use librsbint_basis,      only: gaussian_basis_t, basis_build, basis_set_lattice, &
                                  basis_atom_nuclear_h_targets
  use librsbint_gaussian_eval, only: eval_ao_batch
  use librsbint_orbitals,   only: electronic_state_t, state_build, state_build_bloch, &
                                  state_build_from_grid, state_build_realspace_dm_dt, &
                                  state_cache_occ_mos, check_mo_orthonormality, REPR_GRID
  use librsbint_density,    only: eval_density_batch
  use librsbint_elf,        only: elf_from_spin_ingredients, &
                                  ELF_DEFAULT_RHO_MIN, ELF_DEFAULT_REG_EPS
  use librsbint_field_api,  only: field_t, FIELD_RHO, FIELD_RHO_ALPHA, FIELD_RHO_BETA, &
                                  FIELD_TAU, FIELD_LAP_RHO, FIELD_ELF, FIELD_NEG_LAP_RHO, &
                                  FIELD_ENERGY_PROXY, field_make_electronic, field_make_periodic_grid
  use librsbint_partition,  only: partition_t, PART_KIND_QTAIM, PART_KIND_ELF, &
                                  PART_KIND_GRADIENT_FIELD, &
                                  partition_make_implicit, partition_make_boolean
  use librsbint_attractors, only: partition_from_field
  use librsbint_saddle_dynamics, only: cp_network_t, discover_all_critical_points
  use librsbint_classifier, only: classify_points_batch
  use librsbint_adaptive,   only: quadrature_t, build_adaptive_quadrature
  use librsbint_yt_grid,    only: yt_results_t, yt_partition_and_integrate
  use librsbint_one_electron, only: one_electron_results_t, select_molecular_domain, &
                                    integrate_one_electron
  use librsbint_nearfield,  only: nearfield_kernel_t, nearfield_kernel_init, &
                                  nearfield_graph_t, nearfield_graph_build
  use librsbint_coulomb_direct, only: compute_direct_coulomb_matrix
  use librsbint_cell_fmm,       only: cell_fmm_tree_t, cell_fmm_tree_build, cell_fmm_tree_destroy, &
                                      compute_cell_fmm_coulomb_matrix
  use librsbint_fmm_adapter,    only: compute_fmm_coulomb_matrix
  use librsbint_ewald_coulomb,  only: compute_ewald_coulomb_and_ven
  use librsbint_orbital_products, only: compute_basin_overlaps_and_deloc
  use librsbint_bloch_overlaps,   only: compute_bloch_delocalization
  use librsbint_exchange_hf,    only: compute_hf_exchange_matrix
  use librsbint_pbc_exchange,   only: compute_pbc_hf_exchange_matrix
  use librsbint_two_electron,   only: compute_hf_two_electron
  use librsbint_rdm,            only: rdm2_factors_t, rdm2_diagnostics_t, &
                                      rdm2_validate_and_factorize, &
                                      compute_rdm2_basin_matrix, compute_cas_rdm2_xc_matrix
  use librsbint_libxc_adapter,  only: xc_functional_t, libxc_get_version, &
                                      xc_functional_init, xc_functional_destroy
  use librsbint_ks_energy,      only: integrate_semilocal_xc
  use librsbint_pendas_2016,    only: dft_iqa_xc_t, compute_pendas_2016_partition
  use librsbint_assembly,       only: iqa_results_t, assemble_hf_iqa, assemble_dft_iqa, &
                                      assemble_rdm2_iqa
  use librsbint_timers,         only: perf_counters_t, wall_time_sec, peak_rss_mb
  use librsbint_labels,     only: CLASS_OK
  use librsbint_molsymm_adapter, only: molsymm_info_t, molsymm_analyze_system, molsymm_info_clear
  use librsbint_symmetry,        only: basin_symmetry_t, symmetry_init, symmetry_clear, &
                                       symmetry_matches_basins, symmetry_expand_basin_vector, &
                                       symmetry_expand_basin_matrix
  implicit none
  private

  real(dp), parameter :: COINCIDENT_NUC_R2_TOL = 1.0e-12_dp

  type, public :: system_t
    integer(i32) :: natom = 0_i32
    integer(i32), allocatable :: atomic_numbers(:)
    real(dp),     allocatable :: nuclear_charges(:)
    real(dp),     allocatable :: coords(:,:)  ! (3, natom), bohr
    real(dp)     :: net_charge = 0.0_dp
    integer(i32) :: spin_mult  = 1_i32
    real(dp)     :: v_nn       = 0.0_dp
    type(lattice_t) :: lattice
  end type system_t

  type(gaussian_basis_t), target :: empty_basis_dummy
  type(mpi_context_t)    :: global_mpi_ctx
  type(runtime_config_t) :: global_cfg
  type(perf_counters_t)  :: last_perf
  type(basin_symmetry_t) :: global_sym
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
            c_basin_overlaps, c_set_iqa_options, c_set_advanced_options, &
            c_find_critical_points, c_get_last_perf, c_set_basin_groups, &
            c_run_cas_rdm2_iqa, c_system_symmetry, c_set_basin_symmetry, &
            c_create_system_pbc, c_basis_set_lattice, c_create_state_bloch, &
            c_create_periodic_grid, c_periodic_grid_set_tau, c_periodic_grid_set_bloch, &
            c_create_state_from_grid, c_create_partition_grid, c_yt_integrate_grid, &
            c_bloch_delocalization, c_pbc_ewald_coulomb, c_pbc_hf_exchange, c_pbc_semilocal_xc

contains

  integer(c_int32_t) function fail_rc(err) result(rc)
    type(error_t), intent(in) :: err
    call record_error(err)
    rc = int(err%code, c_int32_t)
  end function fail_rc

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
        if (r > 0.0_dp) vnn = vnn + z(i) * z(j) / r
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

  subroutine quadrature_dtor(ptr)
    type(c_ptr), intent(inout) :: ptr
    type(quadrature_t), pointer :: q
    if (c_associated(ptr)) then
      call c_f_pointer(ptr, q)
      deallocate(q)
      ptr = c_null_ptr
    end if
  end subroutine quadrature_dtor

  subroutine periodic_grid_dtor(ptr)
    type(c_ptr), intent(inout) :: ptr
    type(periodic_grid_t), pointer :: g
    if (c_associated(ptr)) then
      call c_f_pointer(ptr, g)
      deallocate(g)
      ptr = c_null_ptr
    end if
  end subroutine periodic_grid_dtor

  subroutine lookup_qbs_handles(quad_h, basis_h, state_h, q, bas, st, err)
    integer(c_int64_t), intent(in)  :: quad_h, basis_h, state_h
    type(quadrature_t),       pointer, intent(out) :: q
    type(gaussian_basis_t),   pointer, intent(out) :: bas
    type(electronic_state_t), pointer, intent(out) :: st
    type(error_t), intent(inout) :: err
    type(c_ptr) :: qp, bp, stp

    nullify(q, bas, st)
    call handle_lookup(int(quad_h,  i64), HANDLE_KIND_QUADRATURE, qp,  err)
    if (.not. err%is_ok()) return
    call handle_lookup(int(state_h, i64), HANDLE_KIND_STATE,      stp, err)
    if (.not. err%is_ok()) return
    call c_f_pointer(qp,  q)
    call c_f_pointer(stp, st)
    if (basis_h == 0_c_int64_t .and. st%repr_kind == REPR_GRID) then
      bas => empty_basis_dummy
    else
      call handle_lookup(int(basis_h, i64), HANDLE_KIND_BASIS, bp, err)
      if (.not. err%is_ok()) return
      call c_f_pointer(bp, bas)
    end if
  end subroutine lookup_qbs_handles

  subroutine lookup_iqa_handles(quad_h, part_h, sys_h, basis_h, state_h, &
                                q, part, sys, bas, st, err)
    integer(c_int64_t), intent(in) :: quad_h, part_h, sys_h, basis_h, state_h
    type(quadrature_t),       pointer, intent(out) :: q
    type(partition_t),        pointer, intent(out) :: part
    type(system_t),           pointer, intent(out) :: sys
    type(gaussian_basis_t),   pointer, intent(out) :: bas
    type(electronic_state_t), pointer, intent(out) :: st
    type(error_t), intent(inout) :: err
    type(c_ptr) :: pp, sp

    nullify(q, part, sys, bas, st)
    call lookup_qbs_handles(quad_h, basis_h, state_h, q, bas, st, err)
    if (.not. err%is_ok()) return
    call handle_lookup(int(part_h, i64), HANDLE_KIND_PARTITION, pp, err)
    if (.not. err%is_ok()) return
    call handle_lookup(int(sys_h,  i64), HANDLE_KIND_SYSTEM,    sp, err)
    if (.not. err%is_ok()) return
    call c_f_pointer(pp, part)
    call c_f_pointer(sp, sys)
  end subroutine lookup_iqa_handles

  subroutine collect_unique_basins(q, uniq_ids, nb)
    type(quadrature_t), intent(in) :: q
    integer(i64), allocatable, intent(out) :: uniq_ids(:)
    integer(i32), intent(out) :: nb
    integer(i64), allocatable :: tmp(:)
    integer(i32) :: cap, k
    integer(i64) :: iq, bid
    logical :: found

    cap = 32_i32
    allocate(uniq_ids(cap))
    nb = 0_i32
    do iq = 1_i64, q%nq
      bid = q%basin_id(iq)
      if (q%status(iq) /= CLASS_OK .or. bid <= 0_i64) cycle
      found = .false.
      do k = 1_i32, nb
        if (uniq_ids(k) == bid) then
          found = .true.
          exit
        end if
      end do
      if (.not. found) then
        if (nb == cap) then
          cap = cap * 2_i32
          allocate(tmp(cap))
          tmp(1:nb) = uniq_ids(1:nb)
          call move_alloc(tmp, uniq_ids)
        end if
        nb = nb + 1_i32
        uniq_ids(nb) = bid
      end if
    end do
    if (nb > 1_i32) call sort_i64_asc(uniq_ids, nb)
  end subroutine collect_unique_basins

  ! ---------------- Lifecycle & diagnostics ----------------

  integer(c_int32_t) function librsbint_init() bind(C, name="librsbint_init") result(rc)
    type(error_t) :: err
    call clear_last_error()
    if (.not. lib_initialized) then
      global_cfg = default_config()
      call handle_registry_init()
      call mpi_ctx_init(global_mpi_ctx, err)
      if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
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
    if (LIBRSBINT_HAS_HDF5)   mask = ior(mask, 4_c_int32_t)
    if (LIBRSBINT_HAS_FMM3D)   mask = ior(mask, 8_c_int32_t)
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

  ! ---------------- Partitions ----------------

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
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE, st_p, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(sys_p, sys)
    call c_f_pointer(st_p, st)
    if (basis_handle == 0_c_int64_t .and. st%repr_kind == REPR_GRID) then
      bas => empty_basis_dummy
    else
      call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS, bas_p, err)
      if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
      call c_f_pointer(bas_p, bas)
    end if

    allocate(fld, part, stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate field/partition")
      rc = fail_rc(err); return
    end if

    call field_make_electronic(field_kind, bas, st, fld, err)
    if (.not. err%is_ok()) then
      deallocate(fld, part); rc = fail_rc(err); return
    end if

    call partition_from_field(part_kind, fld, real(bbox_min, dp), real(bbox_max, dp), &
                              part, err, nuc_coords=sys%coords, ngrid_axis=int(ngrid_axis, i32))
    if (.not. err%is_ok()) then
      deallocate(fld, part); rc = fail_rc(err); return
    end if

    call handle_register(c_loc(part), HANDLE_KIND_PARTITION, partition_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(fld, part); rc = fail_rc(err); return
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
      rc = fail_rc(err); return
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
      rc = fail_rc(err); return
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
      deallocate(part); rc = fail_rc(err); return
    end if

    call handle_register(c_loc(part), HANDLE_KIND_PARTITION, partition_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(part); rc = fail_rc(err); return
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
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call handle_lookup(int(part2_handle, i64), HANDLE_KIND_PARTITION, p2, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    call c_f_pointer(p1, part1)
    call c_f_pointer(p2, part2)

    allocate(part, stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate boolean partition")
      rc = fail_rc(err); return
    end if

    call partition_make_boolean(int(bool_op, i32), part1, part2, part, err)
    if (.not. err%is_ok()) then
      deallocate(part); rc = fail_rc(err); return
    end if

    call handle_register(c_loc(part), HANDLE_KIND_PARTITION, partition_dtor, out_handle, err)
    if (.not. err%is_ok()) then
      deallocate(part); rc = fail_rc(err); return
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
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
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
    if (max_basins < 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "max_basins must be non-negative")
      rc = fail_rc(err); return
    end if
    call handle_lookup(int(part_handle, i64), HANDLE_KIND_PARTITION, ptr, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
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
    if (.not. c_associated(pts_bohr) .or. .not. c_associated(basin_ids) .or. &
        .not. c_associated(confidences) .or. .not. c_associated(statuses)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "NULL buffer passed to librsbint_classify_points")
      rc = fail_rc(err); return
    end if
    call handle_lookup(int(part_handle, i64), HANDLE_KIND_PARTITION, ptr, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(ptr, part)
    call c_f_pointer(pts_bohr,    pts,  [3, int(npts)])
    call c_f_pointer(basin_ids,   bids, [int(npts)])
    call c_f_pointer(confidences, conf, [int(npts)])
    call c_f_pointer(statuses,    sts,  [int(npts)])

    call classify_points_batch(part, pts, bids, conf, sts, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    rc = LIBRSBINT_OK
  end function librsbint_classify_points

  ! ---------------- Quadrature & 1e / 2e standalone ----------------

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

    call handle_lookup(int(sys_handle,   i64), HANDLE_KIND_SYSTEM,    sys_p, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call handle_lookup(int(state_handle, i64), HANDLE_KIND_STATE,     st_p,  err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call handle_lookup(int(part_handle,  i64), HANDLE_KIND_PARTITION, pt_p,  err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    call c_f_pointer(sys_p, sys)
    call c_f_pointer(st_p,  st)
    call c_f_pointer(pt_p,  part)
    if (basis_handle == 0_c_int64_t .and. st%repr_kind == REPR_GRID) then
      bas => empty_basis_dummy
    else
      call handle_lookup(int(basis_handle, i64), HANDLE_KIND_BASIS, bas_p, err)
      if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
      call c_f_pointer(bas_p, bas)
    end if

    call field_make_electronic(merge(FIELD_ENERGY_PROXY, FIELD_RHO, &
                                     (part%kind == PART_KIND_QTAIM .or. part%kind == PART_KIND_ELF) .and. &
                                     st%repr_kind /= REPR_GRID), &
                               bas, st, rho_fld, err, &
                               nuc_coords=sys%coords, nuc_charges=sys%nuclear_charges)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    call select_molecular_domain(sys%coords, merge(0.5_dp, bas%alpha_min, st%repr_kind == REPR_GRID), &
                                 max(1.0e-8_dp, real(atol, dp) * 0.1_dp), bmin, bmax)

    allocate(quad, nuc_h(max(1_i32, sys%natom)), stat=istat)
    if (istat /= 0) then
      if (associated(quad)) deallocate(quad)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate quadrature_t")
      rc = fail_rc(err); return
    end if
    nuc_h = 0.35_dp
    if (bas%natom > 0_i32 .and. bas%natom == sys%natom) call basis_atom_nuclear_h_targets(bas, nuc_h(1:sys%natom))

    call build_adaptive_quadrature(part, bmin, bmax, quad, err, &
                                   fld=rho_fld, nuc_coords=sys%coords, &
                                   nuc_charges=sys%nuclear_charges, &
                                   nuc_h_targets=nuc_h(1:sys%natom), &
                                   atol=real(atol, dp), rtol=real(rtol, dp), &
                                   init_level=int(init_level, i32), max_depth=int(max_depth, i32), &
                                   max_points=int(max_points, i64), rule_order=int(rule_order, i32), &
                                   rule_family=global_cfg%rule_family, &
                                   cutcell_mode=global_cfg%cutcell_mode, &
                                   use_beta_spheres=global_cfg%use_beta_spheres, &
                                   use_tail_frusta=global_cfg%use_tail_frusta, &
                                   mpi_ctx=global_mpi_ctx)
    deallocate(nuc_h)
    if (.not. err%is_ok()) then
      deallocate(quad); rc = fail_rc(err); return
    end if

    call handle_register(c_loc(quad), HANDLE_KIND_QUADRATURE, quadrature_dtor, out_quad_handle, err)
    if (.not. err%is_ok()) then
      deallocate(quad); rc = fail_rc(err); return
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
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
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

    type(quadrature_t),       pointer :: q
    type(partition_t),        pointer :: part
    type(system_t),           pointer :: sys
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(one_electron_results_t) :: res
    type(error_t) :: err
    integer(i32) :: nb, b, k

    call clear_last_error()
    out_nbasins          = 0_c_int32_t
    unassigned_electrons = 0.0_c_double
    tail_electrons       = 0.0_c_double
    if (max_basins <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "max_basins must be positive")
      rc = fail_rc(err); return
    end if

    call lookup_iqa_handles(quad_handle, part_handle, sys_handle, basis_handle, state_handle, &
                            q, part, sys, bas, st, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    call integrate_one_electron(q, part, bas, st, sys%natom, sys%nuclear_charges, sys%coords, &
                                res, err, duffy_order=int(duffy_order, i32), mpi_ctx=global_mpi_ctx, &
                                sym_in=global_sym)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    out_nbasins = int(res%nbasins, c_int32_t)
    nb = min(res%nbasins, int(max_basins, i32))
    do b = 1_i32, nb
      basin_ids(b)         = int(res%basin_ids(b), c_int64_t)
      pop_alpha(b)         = real(res%pop_alpha(b), c_double)
      pop_beta(b)          = real(res%pop_beta(b), c_double)
      kinetic_tau(b)       = real(res%kinetic_tau(b), c_double)
      kinetic_lap(b)       = real(res%kinetic_lap(b), c_double)
      dipoles(3*(b-1) + 1) = real(res%dipoles(1, b), c_double)
      dipoles(3*(b-1) + 2) = real(res%dipoles(2, b), c_double)
      dipoles(3*(b-1) + 3) = real(res%dipoles(3, b), c_double)
      do k = 1_i32, sys%natom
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

    rc = c_coulomb_matrix(quad_handle, basis_handle, state_handle, 0_c_int32_t, 0.0_c_double, &
                          max_basins, out_nbasins, basin_ids, j_matrix, out_e_hartree)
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

    type(quadrature_t),       pointer :: q
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(error_t) :: err
    real(dp), allocatable :: rho_tot(:), j_loc(:,:)
    integer(i64), allocatable :: uniq_ids(:)
    integer(i32) :: nb, ncopy, a, b

    call clear_last_error()
    out_nbasins   = 0_c_int32_t
    out_e_hartree = 0.0_c_double
    if (max_basins <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "max_basins must be positive")
      rc = fail_rc(err); return
    end if

    call lookup_qbs_handles(quad_handle, basis_handle, state_handle, q, bas, st, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    call collect_unique_basins(q, uniq_ids, nb)
    out_nbasins = int(nb, c_int32_t)
    if (nb == 0_i32 .or. q%nq == 0_i64) then
      deallocate(uniq_ids); rc = LIBRSBINT_OK; return
    end if

    allocate(rho_tot(q%nq), j_loc(nb, nb))
    call eval_rho_tot_omp(q, bas, st, rho_tot)
    call dispatch_coulomb_with_sym(q, rho_tot, uniq_ids(1:nb), nb, int(backend, i32), &
                                   real(eps_fmm, dp), j_loc, err)
    deallocate(rho_tot)
    if (.not. err%is_ok()) then
      deallocate(uniq_ids, j_loc); rc = fail_rc(err); return
    end if

    ncopy = min(nb, int(max_basins, i32))
    do a = 1_i32, ncopy
      basin_ids(a) = int(uniq_ids(a), c_int64_t)
      do b = 1_i32, ncopy
        j_matrix((a - 1_i32) * int(max_basins, i32) + b) = real(j_loc(a, b), c_double)
      end do
    end do
    out_e_hartree = real(0.5_dp * sum(j_loc), c_double)

    deallocate(uniq_ids, j_loc)
    rc = LIBRSBINT_OK
  end function c_coulomb_matrix

  integer(c_int32_t) function c_hf_exchange(quad_handle, basis_handle, state_handle, &
      backend, eps_fmm, max_basins, out_nbasins, basin_ids, x_matrix, loc_idx, &
      deloc_matrix, out_e_exchange) bind(C, name="librsbint_hf_exchange") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, basis_handle, state_handle
    integer(c_int32_t), value, intent(in) :: backend, max_basins
    real(c_double),     value, intent(in) :: eps_fmm
    integer(c_int32_t), intent(out) :: out_nbasins
    integer(c_int64_t), intent(out) :: basin_ids(*)
    real(c_double),     intent(out) :: x_matrix(*), loc_idx(*), deloc_matrix(*), out_e_exchange

    type(quadrature_t),       pointer :: q
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(error_t) :: err
    real(dp), allocatable :: x_loc(:,:), loc_loc(:), deloc_loc(:,:)
    integer(i64), allocatable :: uniq_ids(:)
    integer(i32) :: nb, ncopy, a, b

    call clear_last_error()
    out_nbasins    = 0_c_int32_t
    out_e_exchange = 0.0_c_double
    if (max_basins <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "max_basins must be positive")
      rc = fail_rc(err); return
    end if

    call lookup_qbs_handles(quad_handle, basis_handle, state_handle, q, bas, st, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    call collect_unique_basins(q, uniq_ids, nb)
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
                                    loc_idx_out=loc_loc, deloc_mat_out=deloc_loc, &
                                    isdf_mode=global_cfg%isdf_mode, &
                                    isdf_rank_factor=global_cfg%isdf_rank_factor, &
                                    sym_in=global_sym)
    if (.not. err%is_ok()) then
      deallocate(uniq_ids, x_loc, loc_loc, deloc_loc); rc = fail_rc(err); return
    end if

    ncopy = min(nb, int(max_basins, i32))
    do a = 1_i32, ncopy
      basin_ids(a) = int(uniq_ids(a), c_int64_t)
      loc_idx(a)   = real(loc_loc(a), c_double)
      do b = 1_i32, ncopy
        x_matrix((a - 1_i32) * int(max_basins, i32) + b)     = real(x_loc(a, b), c_double)
        deloc_matrix((a - 1_i32) * int(max_basins, i32) + b) = real(deloc_loc(a, b), c_double)
      end do
    end do
    out_e_exchange = real(0.5_dp * sum(x_loc), c_double)

    deallocate(uniq_ids, x_loc, loc_loc, deloc_loc)
    rc = LIBRSBINT_OK
  end function c_hf_exchange

  integer(c_int32_t) function c_basin_overlaps(quad_handle, basis_handle, state_handle, &
      rho_vol_cut, max_basins, out_nbasins, basin_ids, loc_idx, deloc_matrix, volumes) &
      bind(C, name="librsbint_basin_overlaps") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, basis_handle, state_handle
    real(c_double),     value, intent(in) :: rho_vol_cut
    integer(c_int32_t), value, intent(in) :: max_basins
    integer(c_int32_t), intent(out) :: out_nbasins
    integer(c_int64_t), intent(out) :: basin_ids(*)
    real(c_double),     intent(out) :: loc_idx(*), deloc_matrix(*), volumes(*)

    type(quadrature_t),       pointer :: q
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(error_t) :: err
    integer(i64), allocatable :: uniq_ids(:)
    real(dp),     allocatable :: loc_loc(:), deloc_loc(:,:), vol_loc(:), rho_tot(:)
    integer(i32) :: nb, ncopy, a, b, slot
    integer(i64) :: iq
    real(dp) :: rcut

    call clear_last_error()
    out_nbasins = 0_c_int32_t
    rcut = real(rho_vol_cut, dp)
    if (max_basins <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "max_basins must be positive")
      rc = fail_rc(err); return
    end if

    call lookup_qbs_handles(quad_handle, basis_handle, state_handle, q, bas, st, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    call collect_unique_basins(q, uniq_ids, nb)
    out_nbasins = int(nb, c_int32_t)
    if (nb == 0_i32 .or. q%nq == 0_i64) then
      deallocate(uniq_ids); rc = LIBRSBINT_OK; return
    end if

    allocate(loc_loc(nb), deloc_loc(nb, nb), vol_loc(nb))
    loc_loc = 0.0_dp; deloc_loc = 0.0_dp; vol_loc = 0.0_dp

    if (st%has_mo) then
      call compute_basin_overlaps_and_deloc(q, bas, st, uniq_ids(1:nb), nb, loc_loc, deloc_loc, err)
      if (.not. err%is_ok()) then
        deallocate(uniq_ids, loc_loc, deloc_loc, vol_loc); rc = fail_rc(err); return
      end if
    end if

    if (rcut > 0.0_dp) then
      allocate(rho_tot(q%nq))
      call eval_rho_tot_omp(q, bas, st, rho_tot)
      do iq = 1_i64, q%nq
        if (q%status(iq) == CLASS_OK .and. q%basin_id(iq) > 0_i64 .and. rho_tot(iq) >= rcut) then
          slot = find_basin_slot(nb, uniq_ids, q%basin_id(iq))
          if (slot > 0_i32) vol_loc(slot) = vol_loc(slot) + q%w(iq)
        end if
      end do
      deallocate(rho_tot)
    else
      do iq = 1_i64, q%nq
        if (q%status(iq) == CLASS_OK .and. q%basin_id(iq) > 0_i64) then
          slot = find_basin_slot(nb, uniq_ids, q%basin_id(iq))
          if (slot > 0_i32) vol_loc(slot) = vol_loc(slot) + q%w(iq)
        end if
      end do
    end if

    if (symmetry_matches_basins(global_sym, nb, uniq_ids)) then
      call symmetry_expand_basin_vector(global_sym, loc_loc)
      call symmetry_expand_basin_matrix(global_sym, deloc_loc)
      call symmetry_expand_basin_vector(global_sym, vol_loc)
    end if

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

  ! ---------------- IQA drivers (HF, DFT, RDM2/CAS) ----------------

  subroutine copy_common_iqa_outputs(sys, iqa, nb, max_basins, elapsed_s, rss_mb, &
      out_all_nuclei_assigned, basin_ids, nucleus_to_basin, pop_alpha, pop_beta, &
      kinetic_tau, kinetic_lap, v_en, v_nn, j_matrix, e_self, v_cl, v_xc, e_inter, scalars_out)
    type(system_t),      intent(in)  :: sys
    type(iqa_results_t), intent(in)  :: iqa
    integer(i32),        intent(in)  :: nb, max_basins
    real(dp),            intent(in)  :: elapsed_s, rss_mb
    integer(c_int32_t),  intent(out) :: out_all_nuclei_assigned
    integer(c_int64_t),  intent(out) :: basin_ids(*)
    integer(c_int32_t),  intent(out) :: nucleus_to_basin(*)
    real(c_double),      intent(out) :: pop_alpha(*), pop_beta(*), kinetic_tau(*), kinetic_lap(*)
    real(c_double),      intent(out) :: v_en(*), v_nn(*), j_matrix(*)
    real(c_double),      intent(out) :: e_self(*), v_cl(*), v_xc(*), e_inter(*), scalars_out(*)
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
        j_matrix((a - 1_i32) * max_basins + b) = real(iqa%j_matrix(a, b), c_double)
        v_cl((a - 1_i32) * max_basins + b)     = real(iqa%v_cl(a, b), c_double)
        v_xc((a - 1_i32) * max_basins + b)     = real(iqa%v_xc(a, b), c_double)
        e_inter((a - 1_i32) * max_basins + b)  = real(iqa%e_inter(a, b), c_double)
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
    scalars_out(12) = real(rss_mb,                   c_double)
  end subroutine copy_common_iqa_outputs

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

    type(quadrature_t),       pointer :: q
    type(partition_t),        pointer :: part
    type(system_t),           pointer :: sys
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(one_electron_results_t) :: res1e
    type(iqa_results_t)          :: iqa
    type(perf_counters_t)        :: perf
    type(error_t) :: err
    real(dp), allocatable :: j_loc(:,:), x_loc(:,:), loc_loc(:), deloc_loc(:,:), rho_cache(:)
    integer(i32), allocatable :: slot_map(:)
    real(dp) :: t0, t1, t1e0, rss
    integer(i32) :: nb, ncopy, a, b
    logical :: can_cache_rho

    call clear_last_error()
    out_nbasins = 0_c_int32_t
    out_all_nuclei_assigned = 0_c_int32_t
    scalars_out = 0.0_c_double
    t0 = wall_time_sec()
    if (max_basins <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "max_basins must be positive")
      rc = fail_rc(err); return
    end if

    call lookup_iqa_handles(quad_handle, part_handle, sys_handle, basis_handle, state_handle, &
                            q, part, sys, bas, st, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    can_cache_rho = (q%nq > 0_i64 .and. (.not. global_mpi_ctx%enabled .or. global_mpi_ctx%nprocs <= 1_i32))
    allocate(rho_cache(merge(q%nq, 0_i64, can_cache_rho)))
    t1e0 = wall_time_sec()
    call run_one_electron_with_groups(q, part, bas, st, sys, int(duffy_order, i32), res1e, err, &
                                      rho_tot_out=rho_cache)
    perf%t_1e = wall_time_sec() - t1e0
    if (.not. err%is_ok()) then
      deallocate(rho_cache)
      rc = fail_rc(err); return
    end if

    nb = res1e%nbasins
    out_nbasins = int(nb, c_int32_t)
    if (nb == 0_i32) then
      deallocate(rho_cache)
      rc = LIBRSBINT_OK; return
    end if

    call build_point_slot_map_grouped(q, res1e%basin_ids(1:nb), nb, slot_map)

    allocate(j_loc(nb, nb), x_loc(nb, nb), loc_loc(nb), deloc_loc(nb, nb))
    call compute_hf_two_electron(q, bas, st, res1e%basin_ids(1:nb), nb, &
                                 j_loc, x_loc, loc_loc, deloc_loc, err, &
                                 backend=int(backend, i32), eps_fmm=real(eps_fmm, dp), perf=perf, &
                                 localize_mos=global_cfg%localize_mos, &
                                 eps_screen=global_cfg%eps_screen, &
                                 max_mem_mb=global_cfg%max_memory_mb, &
                                 fmm_batch_cap=global_cfg%fmm_batch_cap, &
                                 slot_of_pt_in=slot_map, mpi_ctx=global_mpi_ctx, &
                                 use_multipoles=global_cfg%use_multipole_farfield, &
                                 use_analytic_rowsum=global_cfg%use_analytic_rowsum, &
                                 isdf_mode=global_cfg%isdf_mode, &
                                 isdf_rank_factor=global_cfg%isdf_rank_factor, &
                                 sym_in=global_sym, rho_tot_in=rho_cache)
    deallocate(rho_cache, slot_map)
    if (.not. err%is_ok()) then
      deallocate(j_loc, x_loc, loc_loc, deloc_loc); rc = fail_rc(err); return
    end if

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
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    t1  = wall_time_sec()
    rss = peak_rss_mb()
    perf%t_total     = t1 - t0
    perf%peak_rss_mb = rss
    last_perf        = perf

    call copy_common_iqa_outputs(sys, iqa, nb, int(max_basins, i32), t1 - t0, rss, &
                                 out_all_nuclei_assigned, basin_ids, nucleus_to_basin, &
                                 pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, v_nn, &
                                 j_matrix, e_self, v_cl, v_xc, e_inter, scalars_out)

    ncopy = min(nb, int(max_basins, i32))
    do a = 1_i32, ncopy
      loc_idx(a) = real(iqa%loc_idx(a), c_double)
      do b = 1_i32, ncopy
        x_matrix((a - 1_i32) * int(max_basins, i32) + b)     = real(iqa%x_matrix(a, b), c_double)
        deloc_matrix((a - 1_i32) * int(max_basins, i32) + b) = real(iqa%deloc_matrix(a, b), c_double)
      end do
    end do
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
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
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
    real(dp),     allocatable :: fwts(:), j_loc(:,:), x_loc(:,:), loc_loc(:), deloc_loc(:,:), exc_loc(:), rho_cache(:)
    real(dp) :: exc_tot, t0, t1, t1e0, txc0, rss
    integer(i32) :: nb, ncopy, a, b, k
    logical :: is_pol, allow_exp, can_cache_rho

    call clear_last_error()
    out_nbasins = 0_c_int32_t
    out_all_nuclei_assigned = 0_c_int32_t
    out_n_guarded = 0_c_int32_t
    scalars_out = 0.0_c_double
    t0 = wall_time_sec()

    if (n_comp <= 0_c_int32_t .or. max_basins <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "n_comp and max_basins must be positive in librsbint_run_dft_iqa")
      rc = fail_rc(err); return
    end if

    call lookup_iqa_handles(quad_handle, part_handle, sys_handle, basis_handle, state_handle, &
                            q, part, sys, bas, st, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    allow_exp = (allow_experimental_non_atomic /= 0_c_int32_t)
    if (part%kind /= PART_KIND_QTAIM .and. .not. allow_exp) then
      call err%set(LIBRSBINT_ERR_UNSUPPORTED, &
        "Francisco2016 DFT-IQA on non-QTAIM/ELF basins is experimental; pass allow_experimental_non_atomic=1")
      rc = fail_rc(err); return
    end if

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
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    can_cache_rho = (q%nq > 0_i64 .and. (.not. global_mpi_ctx%enabled .or. global_mpi_ctx%nprocs <= 1_i32))
    allocate(rho_cache(merge(q%nq, 0_i64, can_cache_rho)))
    t1e0 = wall_time_sec()
    call run_one_electron_with_groups(q, part, bas, st, sys, int(duffy_order, i32), res1e, err, &
                                      rho_tot_out=rho_cache)
    perf%t_1e = wall_time_sec() - t1e0
    if (.not. err%is_ok()) then
      deallocate(rho_cache)
      call xc_functional_destroy(xc); rc = fail_rc(err); return
    end if

    nb = res1e%nbasins
    out_nbasins = int(nb, c_int32_t)
    if (nb == 0_i32) then
      deallocate(rho_cache)
      call xc_functional_destroy(xc); rc = LIBRSBINT_OK; return
    end if

    call build_point_slot_map_grouped(q, res1e%basin_ids(1:nb), nb, slot_map)

    allocate(j_loc(nb, nb), x_loc(nb, nb), loc_loc(nb), deloc_loc(nb, nb), exc_loc(nb))
    call compute_hf_two_electron(q, bas, st, res1e%basin_ids(1:nb), nb, &
                                 j_loc, x_loc, loc_loc, deloc_loc, err, &
                                 backend=int(backend, i32), eps_fmm=real(eps_fmm, dp), perf=perf, &
                                 localize_mos=global_cfg%localize_mos, &
                                 eps_screen=global_cfg%eps_screen, &
                                 max_mem_mb=global_cfg%max_memory_mb, &
                                 fmm_batch_cap=global_cfg%fmm_batch_cap, &
                                 slot_of_pt_in=slot_map, mpi_ctx=global_mpi_ctx, &
                                 use_multipoles=global_cfg%use_multipole_farfield, &
                                 use_analytic_rowsum=global_cfg%use_analytic_rowsum, &
                                 isdf_mode=global_cfg%isdf_mode, &
                                 isdf_rank_factor=global_cfg%isdf_rank_factor, &
                                 sym_in=global_sym, rho_tot_in=rho_cache)
    deallocate(rho_cache)
    if (.not. err%is_ok()) then
      call xc_functional_destroy(xc)
      deallocate(slot_map, j_loc, x_loc, loc_loc, deloc_loc, exc_loc)
      rc = fail_rc(err); return
    end if

    txc0 = wall_time_sec()
    call integrate_semilocal_xc(q, bas, st, xc, res1e%basin_ids(1:nb), nb, exc_loc, exc_tot, err, &
                                slot_of_pt_in=slot_map, mpi_ctx=global_mpi_ctx, sym_in=global_sym)
    perf%t_xc = wall_time_sec() - txc0
    deallocate(slot_map)
    if (.not. err%is_ok()) then
      call xc_functional_destroy(xc)
      deallocate(j_loc, x_loc, loc_loc, deloc_loc, exc_loc)
      rc = fail_rc(err); return
    end if

    call compute_pendas_2016_partition(nb, part%kind, x_loc, exc_loc, xc%hyb_exx_frac, &
                                       dft_xc, err, allow_experimental_non_atomic=allow_exp)
    call xc_functional_destroy(xc)
    if (.not. err%is_ok()) then
      deallocate(j_loc, x_loc, loc_loc, deloc_loc, exc_loc)
      rc = fail_rc(err); return
    end if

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
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    t1  = wall_time_sec()
    rss = peak_rss_mb()
    perf%t_total     = t1 - t0
    perf%peak_rss_mb = rss
    last_perf        = perf
    out_n_guarded    = int(iqa%n_guarded_basins, c_int32_t)

    call copy_common_iqa_outputs(sys, iqa, nb, int(max_basins, i32), t1 - t0, rss, &
                                 out_all_nuclei_assigned, basin_ids, nucleus_to_basin, &
                                 pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, v_nn, &
                                 j_matrix, e_self, v_cl, v_xc, e_inter, scalars_out)

    ncopy = min(nb, int(max_basins, i32))
    do a = 1_i32, ncopy
      loc_idx(a)        = real(iqa%loc_idx(a), c_double)
      exc_semi_basin(a) = real(iqa%exc_semi_basin(a), c_double)
      lambda_scale(a)   = real(iqa%lambda_scale(a), c_double)
      vxc_intra(a)      = real(iqa%vxc_intra(a), c_double)
      do b = 1_i32, ncopy
        x_matrix((a - 1_i32) * int(max_basins, i32) + b)     = real(iqa%x_matrix(a, b), c_double)
        deloc_matrix((a - 1_i32) * int(max_basins, i32) + b) = real(iqa%deloc_matrix(a, b), c_double)
      end do
    end do

    scalars_out(13) = real(iqa%total_exc_semi,     c_double)
    scalars_out(14) = real(iqa%total_exc_dft,      c_double)
    scalars_out(15) = real(iqa%hyb_exx_frac,       c_double)
    scalars_out(16) = real(iqa%dft_additivity_res, c_double)
    rc = LIBRSBINT_OK
  end function c_run_dft_iqa

  integer(c_int32_t) function run_rdm2_iqa_impl(is_cas, quad_handle, part_handle, sys_handle, &
      basis_handle, state_handle, n_core, n_act, dm1_ptr, dm2_ptr, ordering, eig_tol, &
      tol_invariant, backend, eps_fmm, duffy_order, nuclear_policy, max_basins, out_nbasins, &
      out_all_nuclei_assigned, out_factor_rank, basin_ids, nucleus_to_basin, &
      pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, v_nn, j_matrix, w_xc_matrix, &
      w_full_matrix, e_self, v_cl, v_xc, e_inter, scalars_out) result(rc)
    logical,            intent(in) :: is_cas
    integer(c_int64_t), intent(in) :: quad_handle, part_handle, sys_handle, basis_handle, state_handle
    integer(c_int32_t), intent(in) :: n_core, n_act, ordering, backend, duffy_order, nuclear_policy, max_basins
    type(c_ptr),        intent(in) :: dm1_ptr, dm2_ptr
    real(c_double),     intent(in) :: eig_tol, tol_invariant, eps_fmm
    integer(c_int32_t), intent(out) :: out_nbasins, out_all_nuclei_assigned, out_factor_rank
    integer(c_int64_t), intent(out) :: basin_ids(*)
    integer(c_int32_t), intent(out) :: nucleus_to_basin(*)
    real(c_double),     intent(out) :: pop_alpha(*), pop_beta(*), kinetic_tau(*), kinetic_lap(*)
    real(c_double),     intent(out) :: v_en(*), v_nn(*), j_matrix(*), w_xc_matrix(*), w_full_matrix(*)
    real(c_double),     intent(out) :: e_self(*), v_cl(*), v_xc(*), e_inter(*), scalars_out(18)

    type(quadrature_t),       pointer :: q
    type(partition_t),        pointer :: part
    type(system_t),           pointer :: sys
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(one_electron_results_t) :: res1e
    type(nearfield_kernel_t), target :: kern
    type(nearfield_graph_t),  target :: graph
    type(cell_fmm_tree_t),    target :: fmm_tree
    type(rdm2_factors_t)         :: factors
    type(rdm2_diagnostics_t)     :: diag
    type(iqa_results_t)          :: iqa
    type(perf_counters_t)        :: perf
    type(error_t) :: err
    real(dp), allocatable :: dm1_f(:,:), dm2_f(:,:,:,:), rho_tot(:)
    real(dp), allocatable :: j_loc(:,:), wxc_loc(:,:), wfull_loc(:,:)
    integer(i32), allocatable :: slot_map(:)
    integer(i32) :: n, nb, ncopy, a, b, rank_out
    real(dp) :: t0, t1, t1e0, tc0, n_elec, rss
    logical :: can_cache_rho

    call clear_last_error()
    out_nbasins = 0_c_int32_t
    out_all_nuclei_assigned = 0_c_int32_t
    out_factor_rank = 0_c_int32_t
    scalars_out = 0.0_c_double
    t0 = wall_time_sec()

    n = int(n_act, i32)
    if (n <= 0_i32 .or. (is_cas .and. n_core < 0_c_int32_t) .or. max_basins <= 0_c_int32_t .or. &
        .not. c_associated(dm1_ptr) .or. .not. c_associated(dm2_ptr)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid dimensions or NULL RDM pointer")
      rc = fail_rc(err); return
    end if
    if (backend /= 0_c_int32_t .and. backend /= 1_c_int32_t .and. backend /= 2_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unknown Coulomb backend (expected 0=direct, 1=fmm, or 2=octree_fmm)")
      rc = fail_rc(err); return
    end if

    call lookup_iqa_handles(quad_handle, part_handle, sys_handle, basis_handle, state_handle, &
                            q, part, sys, bas, st, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    call unpack_rdm12_c(n, dm1_ptr, dm2_ptr, dm1_f, dm2_f, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    if (.not. is_cas) then
      n_elec = st%n_alpha + st%n_beta
      call rdm2_validate_and_factorize(n, n_elec, dm1_f, dm2_f, int(ordering, i32), .true., &
                                       real(eig_tol, dp), real(tol_invariant, dp), factors, err)
      deallocate(dm1_f, dm2_f)
      if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
      rank_out = factors%rank
      diag     = factors%diag
      out_factor_rank = int(rank_out, c_int32_t)
    end if

    can_cache_rho = (q%nq > 0_i64 .and. (.not. global_mpi_ctx%enabled .or. global_mpi_ctx%nprocs <= 1_i32))
    allocate(rho_tot(merge(q%nq, 0_i64, can_cache_rho)))
    t1e0 = wall_time_sec()
    call run_one_electron_with_groups(q, part, bas, st, sys, int(duffy_order, i32), res1e, err, &
                                      rho_tot_out=rho_tot)
    perf%t_1e = wall_time_sec() - t1e0
    if (.not. err%is_ok()) then
      if (allocated(dm1_f)) deallocate(dm1_f, dm2_f)
      deallocate(rho_tot)
      rc = fail_rc(err); return
    end if

    nb = res1e%nbasins
    out_nbasins = int(nb, c_int32_t)
    if (nb == 0_i32) then
      if (allocated(dm1_f)) deallocate(dm1_f, dm2_f)
      deallocate(rho_tot)
      rc = LIBRSBINT_OK; return
    end if

    call build_point_slot_map_grouped(q, res1e%basin_ids(1:nb), nb, slot_map)

    ! Build shared nearfield kernel + graph/tree once for both J_AB and W_xc
    call nearfield_kernel_init(q%rule_order, kern, err)
    if (err%is_ok() .and. backend == 2_c_int32_t) then
      call cell_fmm_tree_build(q, real(eps_fmm, dp), fmm_tree, err)
    else if (err%is_ok() .and. backend == 1_c_int32_t) then
      call nearfield_graph_build(q, graph, err)
    end if
    if (.not. err%is_ok()) then
      if (allocated(dm1_f)) deallocate(dm1_f, dm2_f)
      deallocate(rho_tot, slot_map); rc = fail_rc(err); return
    end if

    if (size(rho_tot, kind=i64) < q%nq) then
      deallocate(rho_tot)
      allocate(rho_tot(q%nq))
      call eval_rho_tot_omp(q, bas, st, rho_tot)
    end if
    allocate(j_loc(nb, nb), wxc_loc(nb, nb), wfull_loc(nb, nb))

    tc0 = wall_time_sec()
    call dispatch_coulomb_with_sym(q, rho_tot, res1e%basin_ids(1:nb), nb, int(backend, i32), &
                                   real(eps_fmm, dp), j_loc, err, &
                                   kern_in=kern, graph_in=graph, tree_in=fmm_tree, &
                                   slot_of_pt_in=slot_map, perf=perf)
    perf%t_coulomb = wall_time_sec() - tc0
    deallocate(rho_tot)
    if (.not. err%is_ok()) then
      if (backend == 2_c_int32_t) call cell_fmm_tree_destroy(fmm_tree)
      if (allocated(dm1_f)) deallocate(dm1_f, dm2_f)
      deallocate(slot_map, j_loc, wxc_loc, wfull_loc); rc = fail_rc(err); return
    end if

    if (is_cas) then
      call compute_cas_rdm2_xc_matrix(q, bas, st, int(n_core, i32), n, dm1_f, dm2_f, &
                                      int(ordering, i32), real(eig_tol, dp), real(tol_invariant, dp), &
                                      res1e%basin_ids(1:nb), nb, wxc_loc, rank_out, diag, err, &
                                      backend=int(backend, i32), eps_fmm=real(eps_fmm, dp), &
                                      kern_in=kern, graph_in=graph, tree_in=fmm_tree, &
                                      eps_screen=global_cfg%eps_screen, &
                                      localize_core=global_cfg%localize_mos, &
                                      max_mem_mb=global_cfg%max_memory_mb, &
                                      fmm_batch_cap=global_cfg%fmm_batch_cap, &
                                      slot_of_pt_in=slot_map, mpi_ctx=global_mpi_ctx, perf=perf, &
                                      isdf_mode=global_cfg%isdf_mode, &
                                      isdf_rank_factor=global_cfg%isdf_rank_factor, &
                                      sym_in=global_sym)
      deallocate(dm1_f, dm2_f)
      out_factor_rank = int(rank_out, c_int32_t)
    else
      call compute_rdm2_basin_matrix(q, bas, st, factors, res1e%basin_ids(1:nb), nb, wxc_loc, err, &
                                     backend=int(backend, i32), eps_fmm=real(eps_fmm, dp), &
                                     kern_in=kern, graph_in=graph, tree_in=fmm_tree, &
                                     max_batch_factors=global_cfg%fmm_batch_cap, &
                                     max_mem_mb=global_cfg%max_memory_mb, &
                                     slot_of_pt_in=slot_map, mpi_ctx=global_mpi_ctx, perf=perf, &
                                     sym_in=global_sym)
    end if
    if (backend == 2_c_int32_t) call cell_fmm_tree_destroy(fmm_tree)
    deallocate(slot_map)
    if (.not. err%is_ok()) then
      deallocate(j_loc, wxc_loc, wfull_loc); rc = fail_rc(err); return
    end if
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
      deallocate(j_loc, wxc_loc, wfull_loc); rc = fail_rc(err); return
    end if

    t1  = wall_time_sec()
    rss = peak_rss_mb()
    perf%t_total     = t1 - t0
    perf%peak_rss_mb = rss
    last_perf        = perf

    call copy_common_iqa_outputs(sys, iqa, nb, int(max_basins, i32), t1 - t0, rss, &
                                 out_all_nuclei_assigned, basin_ids, nucleus_to_basin, &
                                 pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, v_nn, &
                                 j_matrix, e_self, v_cl, v_xc, e_inter, scalars_out)

    ncopy = min(nb, int(max_basins, i32))
    do a = 1_i32, ncopy
      do b = 1_i32, ncopy
        w_xc_matrix((a - 1_i32) * int(max_basins, i32) + b)   = real(wxc_loc(a, b), c_double)
        w_full_matrix((a - 1_i32) * int(max_basins, i32) + b) = real(wfull_loc(a, b), c_double)
      end do
    end do

    scalars_out(13) = real(diag%trace_val,           c_double)
    scalars_out(14) = real(diag%trace_err,           c_double)
    scalars_out(15) = real(diag%contraction_err,     c_double)
    scalars_out(16) = real(diag%discarded_frob_norm, c_double)
    scalars_out(17) = real(diag%recon_err_max,       c_double)
    scalars_out(18) = real(0.5_dp * sum(wfull_loc),  c_double)

    deallocate(j_loc, wxc_loc, wfull_loc)
    rc = LIBRSBINT_OK
  end function run_rdm2_iqa_impl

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

    rc = run_rdm2_iqa_impl(.false., quad_handle, part_handle, sys_handle, basis_handle, &
                           state_handle, 0_c_int32_t, nmo, dm1_ptr, dm2_ptr, ordering, eig_tol, &
                           tol_invariant, backend, eps_fmm, duffy_order, nuclear_policy, &
                           max_basins, out_nbasins, out_all_nuclei_assigned, out_factor_rank, &
                           basin_ids, nucleus_to_basin, pop_alpha, pop_beta, kinetic_tau, &
                           kinetic_lap, v_en, v_nn, j_matrix, w_xc_matrix, w_full_matrix, &
                           e_self, v_cl, v_xc, e_inter, scalars_out)
  end function c_run_rdm2_iqa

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

    rc = run_rdm2_iqa_impl(.true., quad_handle, part_handle, sys_handle, basis_handle, &
                           state_handle, n_core, n_act, dm1_ptr, dm2_ptr, ordering, eig_tol, &
                           tol_invariant, backend, eps_fmm, duffy_order, nuclear_policy, &
                           max_basins, out_nbasins, out_all_nuclei_assigned, out_factor_rank, &
                           basin_ids, nucleus_to_basin, pop_alpha, pop_beta, kinetic_tau, &
                           kinetic_lap, v_en, v_nn, j_matrix, w_xc_matrix, w_full_matrix, &
                           e_self, v_cl, v_xc, e_inter, scalars_out)
  end function c_run_cas_rdm2_iqa

  ! ---------------- Internal helpers & options ----------------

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

  subroutine run_one_electron_with_groups(q, part, bas, st, sys, duffy_order, res1e, err, rho_tot_out)
    type(quadrature_t),           intent(in)  :: q
    type(partition_t),            intent(in)  :: part
    type(gaussian_basis_t),       intent(in)  :: bas
    type(electronic_state_t),     intent(in)  :: st
    type(system_t),               intent(in)  :: sys
    integer(i32),                 intent(in)  :: duffy_order
    type(one_electron_results_t), intent(out) :: res1e
    type(error_t),                intent(out) :: err
    real(dp),                     intent(out), optional :: rho_tot_out(:)

    if (has_basin_groups) then
      call integrate_one_electron(q, part, bas, st, sys%natom, sys%nuclear_charges, sys%coords, &
                                  res1e, err, duffy_order=duffy_order, &
                                  raw_basin_ids_in=grp_raw_ids(1:grp_n_raw), &
                                  raw_to_group_in=grp_raw_to_group(1:grp_n_raw), &
                                  n_groups_in=grp_n_groups, mpi_ctx=global_mpi_ctx, &
                                  sym_in=global_sym, rho_tot_out=rho_tot_out)
    else
      call integrate_one_electron(q, part, bas, st, sys%natom, sys%nuclear_charges, sys%coords, &
                                  res1e, err, duffy_order=duffy_order, mpi_ctx=global_mpi_ctx, &
                                  sym_in=global_sym, rho_tot_out=rho_tot_out)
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

  subroutine dispatch_coulomb_with_sym(q, rho_tot, basin_ids, nb, backend, eps_fmm, j_loc, err, &
                                       kern_in, graph_in, tree_in, slot_of_pt_in, perf)
    type(quadrature_t),       intent(in)    :: q
    real(dp),                 intent(in)    :: rho_tot(:)
    integer(i32),             intent(in)    :: nb, backend
    integer(i64),             intent(in)    :: basin_ids(nb)
    real(dp),                 intent(in)    :: eps_fmm
    real(dp),                 intent(out)   :: j_loc(nb, nb)
    type(error_t),            intent(inout) :: err
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(nearfield_graph_t),  target, intent(in), optional :: graph_in
    type(cell_fmm_tree_t),    target, intent(in), optional :: tree_in
    integer(i32),             intent(in), optional :: slot_of_pt_in(:)
    type(perf_counters_t),    intent(inout), optional :: perf
    logical :: use_sym

    use_sym = symmetry_matches_basins(global_sym, nb, basin_ids)
    if (backend == 0_i32) then
      if (use_sym) then
        call compute_direct_coulomb_matrix(q, rho_tot, rho_tot, basin_ids, nb, j_loc, err, &
                                           kern_in=kern_in, slot_of_pt_in=slot_of_pt_in, &
                                           src_basin_mask=global_sym%is_rep_basin)
      else
        call compute_direct_coulomb_matrix(q, rho_tot, rho_tot, basin_ids, nb, j_loc, err, &
                                           kern_in=kern_in, slot_of_pt_in=slot_of_pt_in)
      end if
    else if (backend == 1_i32) then
      if (use_sym) then
        call compute_fmm_coulomb_matrix(q, rho_tot, rho_tot, basin_ids, nb, j_loc, err, &
                                        eps_fmm=eps_fmm, kern_in=kern_in, graph_in=graph_in, &
                                        max_batch_nd=global_cfg%fmm_batch_cap, &
                                        max_mem_mb=global_cfg%max_memory_mb, perf=perf, &
                                        slot_of_pt_in=slot_of_pt_in, mpi_ctx=global_mpi_ctx, &
                                        use_multipoles=global_cfg%use_multipole_farfield, &
                                        src_basin_mask=global_sym%is_rep_basin)
      else
        call compute_fmm_coulomb_matrix(q, rho_tot, rho_tot, basin_ids, nb, j_loc, err, &
                                        eps_fmm=eps_fmm, kern_in=kern_in, graph_in=graph_in, &
                                        max_batch_nd=global_cfg%fmm_batch_cap, &
                                        max_mem_mb=global_cfg%max_memory_mb, perf=perf, &
                                        slot_of_pt_in=slot_of_pt_in, mpi_ctx=global_mpi_ctx, &
                                        use_multipoles=global_cfg%use_multipole_farfield)
      end if
    else if (backend == 2_i32) then
      if (use_sym) then
        call compute_cell_fmm_coulomb_matrix(q, rho_tot, rho_tot, basin_ids, nb, j_loc, err, &
                                             eps_fmm=eps_fmm, kern_in=kern_in, tree_in=tree_in, &
                                             max_batch_nd=global_cfg%fmm_batch_cap, &
                                             max_mem_mb=global_cfg%max_memory_mb, perf=perf, &
                                             slot_of_pt_in=slot_of_pt_in, mpi_ctx=global_mpi_ctx, &
                                             src_basin_mask=global_sym%is_rep_basin, same_fg=.true.)
      else
        call compute_cell_fmm_coulomb_matrix(q, rho_tot, rho_tot, basin_ids, nb, j_loc, err, &
                                             eps_fmm=eps_fmm, kern_in=kern_in, tree_in=tree_in, &
                                             max_batch_nd=global_cfg%fmm_batch_cap, &
                                             max_mem_mb=global_cfg%max_memory_mb, perf=perf, &
                                             slot_of_pt_in=slot_of_pt_in, mpi_ctx=global_mpi_ctx, &
                                             same_fg=.true.)
      end if
    else
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unknown Coulomb backend (expected 0=direct, 1=fmm, or 2=octree_fmm)")
    end if
    if (err%is_ok() .and. use_sym) call symmetry_expand_basin_matrix(global_sym, j_loc)
  end subroutine dispatch_coulomb_with_sym

  subroutine build_point_slot_map_grouped(q, basin_ids, nb, slot_map)
    type(quadrature_t), intent(in)  :: q
    integer(i32),       intent(in)  :: nb
    integer(i64),       intent(in)  :: basin_ids(nb)
    integer(i32), allocatable, intent(out) :: slot_map(:)
    integer(i64) :: iq
    integer(i32) :: raw_s

    allocate(slot_map(max(1_i64, q%nq)))
    slot_map = 0_i32
    if (q%nq <= 0_i64 .or. nb <= 0_i32) return

    if (has_basin_groups) then
      !$omp parallel do default(none) &
      !$omp shared(q, grp_raw_ids, grp_raw_to_group, grp_n_raw, slot_map) &
      !$omp private(iq, raw_s) schedule(static)
      do iq = 1_i64, q%nq
        if (q%status(iq) == CLASS_OK .and. q%basin_id(iq) > 0_i64) then
          raw_s = find_basin_slot(grp_n_raw, grp_raw_ids, q%basin_id(iq))
          if (raw_s > 0_i32) slot_map(iq) = grp_raw_to_group(raw_s)
        end if
      end do
      !$omp end parallel do
    else
      call build_point_slot_map_raw(q%nq, q%basin_id, q%status, nb, basin_ids, slot_map)
    end if
  end subroutine build_point_slot_map_grouped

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
    if (use_multipole_farfield >= 0_c_int32_t) global_cfg%use_multipole_farfield = (use_multipole_farfield /= 0_c_int32_t)
    if (use_analytic_rowsum >= 0_c_int32_t)    global_cfg%use_analytic_rowsum    = (use_analytic_rowsum /= 0_c_int32_t)
    if (isdf_mode >= 0_c_int32_t .and. isdf_mode <= 2_c_int32_t) then
      global_cfg%isdf_mode = int(isdf_mode, i32)
    end if
    if (real(isdf_rank_factor, dp) > 0.0_dp) global_cfg%isdf_rank_factor = real(isdf_rank_factor, dp)
    rc = LIBRSBINT_OK
  end function c_set_advanced_options

  integer(c_int32_t) function c_find_critical_points(part_handle, use_degree_audit, max_cps, &
      out_ncps, counts_out, cp_types, cp_coords, cp_vals, cp_hess_eigs, cp_bond_attrs) &
      bind(C, name="librsbint_find_critical_points") result(rc)
    integer(c_int64_t), value, intent(in) :: part_handle
    integer(c_int32_t), value, intent(in) :: use_degree_audit, max_cps
    integer(c_int32_t), intent(out) :: out_ncps, counts_out(5), cp_types(*), cp_bond_attrs(*)
    real(c_double),     intent(out) :: cp_coords(*), cp_vals(*), cp_hess_eigs(*)

    type(c_ptr) :: pt_p
    type(partition_t), pointer :: part
    type(cp_network_t) :: net
    type(error_t) :: err
    real(dp), allocatable :: attr_pos(:,:), attr_val(:), attr_eigs(:,:)
    integer(i32) :: na, i, ncopy, deg_depth

    call clear_last_error()
    out_ncps = 0_c_int32_t
    counts_out = 0_c_int32_t
    if (max_cps <= 0_c_int32_t) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "max_cps must be positive")
      rc = fail_rc(err); return
    end if

    call handle_lookup(int(part_handle, i64), HANDLE_KIND_PARTITION, pt_p, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(pt_p, part)

    if (.not. associated(part%field) .or. part%nbasins <= 0_i32) then
      call err%set(LIBRSBINT_ERR_UNSUPPORTED, &
        "Critical-point discovery requires a gradient-field partition (QTAIM, ELF, or scalar field)")
      rc = fail_rc(err); return
    end if

    na = part%nbasins
    allocate(attr_pos(3, na), attr_val(na), attr_eigs(3, na))
    do i = 1_i32, na
      attr_pos(:, i)  = part%basins(i)%attractor_pos
      attr_val(i)     = part%basins(i)%attractor_val
      attr_eigs(:, i) = part%basins(i)%hess_eigs
    end do

    deg_depth = merge(3_i32, 0_i32, use_degree_audit /= 0_c_int32_t)
    call discover_all_critical_points(part%field, na, attr_pos, attr_val, attr_eigs, &
                                      part%bbox_min, part%bbox_max, net, err, &
                                      degree_fallback_depth=deg_depth)
    deallocate(attr_pos, attr_val, attr_eigs)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    out_ncps      = int(net%n_cps, c_int32_t)
    counts_out(1) = int(net%n_attractors, c_int32_t)
    counts_out(2) = int(net%n_bonds,      c_int32_t)
    counts_out(3) = int(net%n_rings,      c_int32_t)
    counts_out(4) = int(net%n_cages,      c_int32_t)
    counts_out(5) = int(net%poincare_hopf_residual, c_int32_t)

    ncopy = min(net%n_cps, int(max_cps, i32))
    do i = 1_i32, ncopy
      cp_types(i)              = int(net%cps(i)%cp_type, c_int32_t)
      cp_vals(i)               = real(net%cps(i)%val, c_double)
      cp_coords(3*(i-1) + 1)   = real(net%cps(i)%pos(1), c_double)
      cp_coords(3*(i-1) + 2)   = real(net%cps(i)%pos(2), c_double)
      cp_coords(3*(i-1) + 3)   = real(net%cps(i)%pos(3), c_double)
      cp_hess_eigs(3*(i-1) + 1) = real(net%cps(i)%hess_eigs(1), c_double)
      cp_hess_eigs(3*(i-1) + 2) = real(net%cps(i)%hess_eigs(2), c_double)
      cp_hess_eigs(3*(i-1) + 3) = real(net%cps(i)%hess_eigs(3), c_double)
      cp_bond_attrs(2*(i-1) + 1) = int(net%cps(i)%bond_attr(1), c_int32_t)
      cp_bond_attrs(2*(i-1) + 2) = int(net%cps(i)%bond_attr(2), c_int32_t)
    end do
    rc = LIBRSBINT_OK
  end function c_find_critical_points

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
      if (grp_raw_to_group(i) < 1_i32 .or. grp_raw_to_group(i) > grp_n_groups) then
        deallocate(grp_raw_ids, grp_raw_to_group)
        grp_n_raw = 0_i32; grp_n_groups = 0_i32
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Group slot out of range [1, n_groups] in librsbint_set_basin_groups")
        rc = fail_rc(err); return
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

  ! ================= Periodic Boundary Conditions (0D / 1D / 2D Slab / 3D Solid) =================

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
    if (natom <= 0_c_int32_t .or. .not. c_associated(z_ptr) .or. .not. c_associated(q_ptr) .or. &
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
    allocate(sys%atomic_numbers(na), sys%nuclear_charges(na), sys%coords(3, na), stat=istat)
    if (istat /= 0) then
      deallocate(sys)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate periodic system arrays")
      rc = fail_rc(err); return
    end if
    sys%atomic_numbers  = int(z_c, i32)
    sys%nuclear_charges = real(q_c, dp)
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
      call ewald_nuclear_repulsion(sys%lattice, na, sys%nuclear_charges, sys%coords, sys%v_nn, err)
      if (.not. err%is_ok()) then
        deallocate(sys); rc = fail_rc(err); return
      end if
    else
      sys%v_nn = system_compute_vnn(na, sys%nuclear_charges, sys%coords)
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
        .not. c_associated(dma_re_ptr) .or. .not. c_associated(dmb_re_ptr)) then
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
      j_self_out, ven_self_out, scalars_out) bind(C, name="librsbint_pbc_ewald_coulomb") result(rc)
    integer(c_int64_t), value, intent(in) :: quad_handle, sys_handle, basis_handle, state_handle
    real(c_double),     value, intent(in) :: eta_override
    integer(c_int32_t), value, intent(in) :: max_basins
    integer(c_int32_t),        intent(out) :: out_nbasins
    integer(c_int64_t),        intent(out) :: basin_ids(*)
    real(c_double),            intent(out) :: j_out(*), ven_out(*), j_self_out(*), ven_self_out(*)
    real(c_double),            intent(out) :: scalars_out(*)

    type(c_ptr) :: sp
    type(quadrature_t),       pointer :: q
    type(system_t),           pointer :: sys
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    integer(i64), allocatable :: uniq_ids(:)
    real(dp),     allocatable :: rho_tot(:), ra(:), rb(:), j_mat(:,:), ven(:,:), jb(:), vens(:,:)
    integer(i32) :: nb, nbc, ic, npts_c, a, b, k
    integer(i64) :: q0, q1
    real(dp) :: eh, even
    type(error_t) :: err

    call clear_last_error()
    out_nbasins = 0_c_int32_t
    call lookup_qbs_handles(quad_handle, basis_handle, state_handle, q, bas, st, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call handle_lookup(int(sys_handle, i64), HANDLE_KIND_SYSTEM, sp, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if
    call c_f_pointer(sp, sys)

    call collect_unique_basins(q, uniq_ids, nb)
    allocate(rho_tot(max(1_i64, q%nq)), j_mat(max(1_i32, nb), max(1_i32, nb)), &
             ven(max(1_i32, nb), max(1_i32, sys%natom)), jb(max(1_i32, nb)), &
             vens(max(1_i32, nb), max(1_i32, sys%natom)))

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
    if (n_comp <= 0_c_int32_t .or. .not. c_associated(func_ids_ptr) .or. .not. c_associated(weights_ptr)) then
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

end module librsbint_c_api
