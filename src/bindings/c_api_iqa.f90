module librsbint_c_api_iqa
  use, intrinsic :: iso_c_binding
  use librsbint_kinds,            only: dp, i32, i64
  use librsbint_errors,           only: error_t, LIBRSBINT_OK, LIBRSBINT_ERR_INVALID_ARG, &
                                        LIBRSBINT_ERR_UNSUPPORTED, clear_last_error
  use librsbint_utils,            only: find_basin_slot
  use librsbint_labels,           only: CLASS_OK
  use librsbint_basis,            only: gaussian_basis_t
  use librsbint_orbitals,         only: electronic_state_t
  use librsbint_partition,        only: partition_t, PART_KIND_QTAIM
  use librsbint_adaptive,         only: quadrature_t
  use librsbint_one_electron,     only: one_electron_results_t, integrate_one_electron
  use librsbint_nearfield,        only: nearfield_kernel_t, nearfield_kernel_init
  use librsbint_cell_fmm,         only: cell_fmm_tree_t, cell_fmm_tree_build, cell_fmm_tree_destroy
  use librsbint_orbital_products, only: compute_basin_overlaps_and_deloc
  use librsbint_exchange_hf,      only: compute_hf_exchange_matrix
  use librsbint_two_electron,     only: compute_hf_two_electron
  use librsbint_rdm,              only: rdm2_factors_t, rdm2_diagnostics_t, &
                                        rdm2_validate_and_factorize, &
                                        compute_rdm2_basin_matrix, compute_cas_rdm2_xc_matrix
  use librsbint_libxc_adapter,    only: xc_functional_t, libxc_get_version, &
                                        xc_functional_init, xc_functional_destroy
  use librsbint_ks_energy,        only: integrate_semilocal_xc
  use librsbint_pendas_2016,      only: dft_iqa_xc_t, compute_pendas_2016_partition
  use librsbint_assembly,         only: iqa_results_t, assemble_hf_iqa, assemble_dft_iqa, &
                                        assemble_rdm2_iqa
  use librsbint_timers,           only: perf_counters_t, wall_time_sec, peak_rss_mb
  use librsbint_symmetry,         only: symmetry_matches_basins, symmetry_expand_basin_vector, &
                                        symmetry_expand_basin_matrix
  use librsbint_c_api_state,      only: system_t, global_mpi_ctx, global_cfg, last_perf, &
                                        global_sym, has_basin_groups, grp_n_raw, &
                                        grp_raw_ids, grp_raw_to_group, &
                                        fail_rc, lookup_qbs_handles, lookup_iqa_handles, &
                                        collect_unique_basins, eval_rho_tot_omp, &
                                        run_one_electron_with_groups, unpack_rdm12_c, &
                                        dispatch_coulomb_with_sym, build_point_slot_map_grouped, &
                                        copy_common_iqa_outputs
  implicit none
  private

  public :: librsbint_integrate_1e, c_coulomb_matrix, c_hf_exchange, c_basin_overlaps, &
            c_run_hf_iqa, c_libxc_version, c_run_dft_iqa, c_run_rdm2_iqa, c_run_cas_rdm2_iqa

contains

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

  integer(c_int32_t) function run_hf_or_dft_iqa_impl(is_dft, quad_handle, part_handle, sys_handle, &
      basis_handle, state_handle, n_comp, func_ids, comp_weights, exx_override, &
      allow_experimental_non_atomic, backend, eps_fmm, duffy_order, nuclear_policy, &
      max_basins, out_nbasins, out_all_nuclei_assigned, out_n_guarded, basin_ids, &
      nucleus_to_basin, pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, v_nn, &
      j_matrix, x_matrix, loc_idx, deloc_matrix, exc_semi_basin, lambda_scale, vxc_intra, &
      e_self, v_cl, v_xc, e_inter, scalars_out) result(rc)
    logical,            intent(in) :: is_dft
    integer(c_int64_t), intent(in) :: quad_handle, part_handle, sys_handle, basis_handle, state_handle
    integer(c_int32_t), intent(in) :: n_comp, allow_experimental_non_atomic
    integer(c_int32_t), intent(in) :: func_ids(*)
    real(c_double),     intent(in) :: comp_weights(*)
    real(c_double),     intent(in) :: exx_override, eps_fmm
    integer(c_int32_t), intent(in) :: backend, duffy_order, nuclear_policy, max_basins
    integer(c_int32_t), intent(out) :: out_nbasins, out_all_nuclei_assigned, out_n_guarded
    integer(c_int64_t), intent(out) :: basin_ids(*)
    integer(c_int32_t), intent(out) :: nucleus_to_basin(*)
    real(c_double),     intent(out) :: pop_alpha(*), pop_beta(*), kinetic_tau(*), kinetic_lap(*)
    real(c_double),     intent(out) :: v_en(*), v_nn(*), j_matrix(*), x_matrix(*)
    real(c_double),     intent(out) :: loc_idx(*), deloc_matrix(*)
    real(c_double),     intent(out) :: exc_semi_basin(*), lambda_scale(*), vxc_intra(*)
    real(c_double),     intent(out) :: e_self(*), v_cl(*), v_xc(*), e_inter(*), scalars_out(*)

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
    scalars_out(1:merge(16, 12, is_dft)) = 0.0_c_double
    t0 = wall_time_sec()

    if (max_basins <= 0_c_int32_t .or. (is_dft .and. n_comp <= 0_c_int32_t)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "max_basins (and n_comp for DFT) must be positive")
      rc = fail_rc(err); return
    end if

    call lookup_iqa_handles(quad_handle, part_handle, sys_handle, basis_handle, state_handle, &
                            q, part, sys, bas, st, err)
    if (.not. err%is_ok()) then; rc = fail_rc(err); return; end if

    allow_exp = (allow_experimental_non_atomic /= 0_c_int32_t)
    if (is_dft) then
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
    end if

    can_cache_rho = (q%nq > 0_i64 .and. (.not. global_mpi_ctx%enabled .or. global_mpi_ctx%nprocs <= 1_i32))
    allocate(rho_cache(merge(q%nq, 0_i64, can_cache_rho)))
    t1e0 = wall_time_sec()
    call run_one_electron_with_groups(q, part, bas, st, sys, int(duffy_order, i32), res1e, err, &
                                      rho_tot_out=rho_cache)
    perf%t_1e = wall_time_sec() - t1e0
    if (.not. err%is_ok()) then
      deallocate(rho_cache)
      if (is_dft) call xc_functional_destroy(xc)
      rc = fail_rc(err); return
    end if

    nb = res1e%nbasins
    out_nbasins = int(nb, c_int32_t)
    if (nb == 0_i32) then
      deallocate(rho_cache)
      if (is_dft) call xc_functional_destroy(xc)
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
                                 use_analytic_rowsum=global_cfg%use_analytic_rowsum, &
                                 isdf_mode=global_cfg%isdf_mode, &
                                 isdf_rank_factor=global_cfg%isdf_rank_factor, &
                                 sym_in=global_sym, rho_tot_in=rho_cache)
    deallocate(rho_cache)
    if (.not. err%is_ok()) then
      if (is_dft) call xc_functional_destroy(xc)
      deallocate(slot_map, j_loc, x_loc, loc_loc, deloc_loc)
      rc = fail_rc(err); return
    end if

    if (is_dft) then
      allocate(exc_loc(nb))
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
      deallocate(exc_loc)
      if (.not. err%is_ok()) then
        deallocate(j_loc, x_loc, loc_loc, deloc_loc)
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
    else
      deallocate(slot_map)
      if (has_basin_groups) then
        call assemble_hf_iqa(res1e, part, sys%natom, sys%nuclear_charges, sys%coords, &
                             j_loc, x_loc, loc_loc, deloc_loc, int(nuclear_policy, i32), iqa, err, &
                             raw_basin_ids_in=grp_raw_ids(1:grp_n_raw), &
                             raw_to_group_in=grp_raw_to_group(1:grp_n_raw))
      else
        call assemble_hf_iqa(res1e, part, sys%natom, sys%nuclear_charges, sys%coords, &
                             j_loc, x_loc, loc_loc, deloc_loc, int(nuclear_policy, i32), iqa, err)
      end if
    end if
    deallocate(j_loc, x_loc, loc_loc, deloc_loc)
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
                                 j_matrix, e_self, v_cl, v_xc, e_inter, scalars_out(1:12))

    ncopy = min(nb, int(max_basins, i32))
    do a = 1_i32, ncopy
      loc_idx(a) = real(iqa%loc_idx(a), c_double)
      if (is_dft) then
        exc_semi_basin(a) = real(iqa%exc_semi_basin(a), c_double)
        lambda_scale(a)   = real(iqa%lambda_scale(a), c_double)
        vxc_intra(a)      = real(iqa%vxc_intra(a), c_double)
      end if
      do b = 1_i32, ncopy
        x_matrix((a - 1_i32) * int(max_basins, i32) + b)     = real(iqa%x_matrix(a, b), c_double)
        deloc_matrix((a - 1_i32) * int(max_basins, i32) + b) = real(iqa%deloc_matrix(a, b), c_double)
      end do
    end do
    if (is_dft) then
      scalars_out(13) = real(iqa%total_exc_semi,     c_double)
      scalars_out(14) = real(iqa%total_exc_dft,      c_double)
      scalars_out(15) = real(iqa%hyb_exx_frac,       c_double)
      scalars_out(16) = real(iqa%dft_additivity_res, c_double)
    end if
    rc = LIBRSBINT_OK
  end function run_hf_or_dft_iqa_impl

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
    integer(c_int32_t) :: dummy_fid(1), dummy_ng
    real(c_double)     :: dummy_w(1), dummy_exc(1), dummy_lam(1), dummy_vxc(1)

    dummy_fid = 0_c_int32_t; dummy_w = 0.0_c_double
    rc = run_hf_or_dft_iqa_impl(.false., quad_handle, part_handle, sys_handle, &
           basis_handle, state_handle, 0_c_int32_t, dummy_fid, dummy_w, -1.0_c_double, &
           1_c_int32_t, backend, eps_fmm, duffy_order, nuclear_policy, max_basins, &
           out_nbasins, out_all_nuclei_assigned, dummy_ng, basin_ids, nucleus_to_basin, &
           pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, v_nn, j_matrix, x_matrix, &
           loc_idx, deloc_matrix, dummy_exc, dummy_lam, dummy_vxc, &
           e_self, v_cl, v_xc, e_inter, scalars_out)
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

    rc = run_hf_or_dft_iqa_impl(.true., quad_handle, part_handle, sys_handle, &
           basis_handle, state_handle, n_comp, func_ids, comp_weights, exx_override, &
           allow_experimental_non_atomic, backend, eps_fmm, duffy_order, nuclear_policy, &
           max_basins, out_nbasins, out_all_nuclei_assigned, out_n_guarded, basin_ids, &
           nucleus_to_basin, pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, v_nn, &
           j_matrix, x_matrix, loc_idx, deloc_matrix, exc_semi_basin, lambda_scale, vxc_intra, &
           e_self, v_cl, v_xc, e_inter, scalars_out)
  end function c_run_dft_iqa

  integer(c_int32_t) function run_rdm2_iqa_impl(is_cas, quad_handle, part_handle, sys_handle, &
      basis_handle, state_handle, n_core, n_act, dm1_ptr, dm2_ptr, ordering, eig_tol, &
      tol_invariant, backend, eps_fmm, duffy_order, nuclear_policy, max_basins, out_nbasins, &
      out_all_nuclei_assigned, out_factor_rank, basin_ids, nucleus_to_basin, &
      pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, v_nn, j_matrix, w_xc_matrix, &
      w_full_matrix, loc_idx, deloc_matrix, e_self, v_cl, v_xc, e_inter, scalars_out) result(rc)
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
    real(c_double),     intent(out) :: loc_idx(*), deloc_matrix(*)
    real(c_double),     intent(out) :: e_self(*), v_cl(*), v_xc(*), e_inter(*), scalars_out(18)

    type(quadrature_t),       pointer :: q
    type(partition_t),        pointer :: part
    type(system_t),           pointer :: sys
    type(gaussian_basis_t),   pointer :: bas
    type(electronic_state_t), pointer :: st
    type(one_electron_results_t) :: res1e
    type(nearfield_kernel_t), target :: kern
    type(cell_fmm_tree_t),    target :: fmm_tree
    type(rdm2_factors_t)         :: factors
    type(rdm2_diagnostics_t)     :: diag
    type(iqa_results_t)          :: iqa
    type(perf_counters_t)        :: perf
    type(error_t) :: err
    real(dp), allocatable :: dm1_f(:,:), dm2_f(:,:,:,:), rho_tot(:)
    real(dp), allocatable :: j_loc(:,:), wxc_loc(:,:), wfull_loc(:,:), loc_f(:), del_f(:,:)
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

    ! Build shared nearfield kernel + tree once for both J_AB and W_xc
    call nearfield_kernel_init(q%rule_order, kern, err)
    if (err%is_ok() .and. backend /= 0_c_int32_t) then
      call cell_fmm_tree_build(q, real(eps_fmm, dp), fmm_tree, err)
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
    allocate(j_loc(nb, nb), wxc_loc(nb, nb), wfull_loc(nb, nb), loc_f(nb), del_f(nb, nb))
    loc_f = 0.0_dp; del_f = 0.0_dp

    tc0 = wall_time_sec()
    call dispatch_coulomb_with_sym(q, rho_tot, res1e%basin_ids(1:nb), nb, int(backend, i32), &
                                   real(eps_fmm, dp), j_loc, err, &
                                   kern_in=kern, tree_in=fmm_tree, &
                                   slot_of_pt_in=slot_map, perf=perf)
    perf%t_coulomb = wall_time_sec() - tc0
    deallocate(rho_tot)
    if (.not. err%is_ok()) then
      if (backend /= 0_c_int32_t) call cell_fmm_tree_destroy(fmm_tree)
      if (allocated(dm1_f)) deallocate(dm1_f, dm2_f)
      deallocate(slot_map, j_loc, wxc_loc, wfull_loc, loc_f, del_f); rc = fail_rc(err); return
    end if

    if (is_cas) then
      call compute_cas_rdm2_xc_matrix(q, bas, st, int(n_core, i32), n, dm1_f, dm2_f, &
                                      int(ordering, i32), real(eig_tol, dp), real(tol_invariant, dp), &
                                      res1e%basin_ids(1:nb), nb, wxc_loc, rank_out, diag, err, &
                                      backend=int(backend, i32), eps_fmm=real(eps_fmm, dp), &
                                      kern_in=kern, tree_in=fmm_tree, &
                                      eps_screen=global_cfg%eps_screen, &
                                      localize_core=global_cfg%localize_mos, &
                                      max_mem_mb=global_cfg%max_memory_mb, &
                                      fmm_batch_cap=global_cfg%fmm_batch_cap, &
                                      slot_of_pt_in=slot_map, mpi_ctx=global_mpi_ctx, perf=perf, &
                                      isdf_mode=global_cfg%isdf_mode, &
                                      isdf_rank_factor=global_cfg%isdf_rank_factor, &
                                      sym_in=global_sym, loc_idx_out=loc_f, deloc_mat_out=del_f)
      deallocate(dm1_f, dm2_f)
      out_factor_rank = int(rank_out, c_int32_t)
    else
      call compute_rdm2_basin_matrix(q, bas, st, factors, res1e%basin_ids(1:nb), nb, wxc_loc, err, &
                                     backend=int(backend, i32), eps_fmm=real(eps_fmm, dp), &
                                     kern_in=kern, tree_in=fmm_tree, &
                                     max_batch_factors=global_cfg%fmm_batch_cap, &
                                     max_mem_mb=global_cfg%max_memory_mb, &
                                     slot_of_pt_in=slot_map, mpi_ctx=global_mpi_ctx, perf=perf, &
                                     sym_in=global_sym, loc_idx_out=loc_f, deloc_mat_out=del_f)
    end if
    if (backend /= 0_c_int32_t) call cell_fmm_tree_destroy(fmm_tree)
    deallocate(slot_map)
    if (.not. err%is_ok()) then
      deallocate(j_loc, wxc_loc, wfull_loc, loc_f, del_f); rc = fail_rc(err); return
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
      deallocate(j_loc, wxc_loc, wfull_loc, loc_f, del_f); rc = fail_rc(err); return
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
      loc_idx(a) = real(loc_f(a), c_double)
      do b = 1_i32, ncopy
        w_xc_matrix((a - 1_i32) * int(max_basins, i32) + b)   = real(wxc_loc(a, b), c_double)
        w_full_matrix((a - 1_i32) * int(max_basins, i32) + b) = real(wfull_loc(a, b), c_double)
        deloc_matrix((a - 1_i32) * int(max_basins, i32) + b)  = real(del_f(a, b), c_double)
      end do
    end do

    scalars_out(13) = real(diag%trace_val,           c_double)
    scalars_out(14) = real(diag%trace_err,           c_double)
    scalars_out(15) = real(diag%contraction_err,     c_double)
    scalars_out(16) = real(diag%discarded_frob_norm, c_double)
    scalars_out(17) = real(diag%recon_err_max,       c_double)
    scalars_out(18) = real(0.5_dp * sum(wfull_loc),  c_double)

    deallocate(j_loc, wxc_loc, wfull_loc, loc_f, del_f)
    rc = LIBRSBINT_OK
  end function run_rdm2_iqa_impl

  integer(c_int32_t) function c_run_rdm2_iqa(quad_handle, part_handle, sys_handle, &
      basis_handle, state_handle, nmo, dm1_ptr, dm2_ptr, ordering, eig_tol, tol_invariant, &
      backend, eps_fmm, duffy_order, nuclear_policy, max_basins, out_nbasins, &
      out_all_nuclei_assigned, out_factor_rank, basin_ids, nucleus_to_basin, &
      pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, v_nn, j_matrix, w_xc_matrix, &
      w_full_matrix, loc_idx, deloc_matrix, e_self, v_cl, v_xc, e_inter, scalars_out) &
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
    real(c_double),     intent(out) :: loc_idx(*), deloc_matrix(*)
    real(c_double),     intent(out) :: e_self(*), v_cl(*), v_xc(*), e_inter(*), scalars_out(18)

    rc = run_rdm2_iqa_impl(.false., quad_handle, part_handle, sys_handle, basis_handle, &
                           state_handle, 0_c_int32_t, nmo, dm1_ptr, dm2_ptr, ordering, eig_tol, &
                           tol_invariant, backend, eps_fmm, duffy_order, nuclear_policy, &
                           max_basins, out_nbasins, out_all_nuclei_assigned, out_factor_rank, &
                           basin_ids, nucleus_to_basin, pop_alpha, pop_beta, kinetic_tau, &
                           kinetic_lap, v_en, v_nn, j_matrix, w_xc_matrix, w_full_matrix, &
                           loc_idx, deloc_matrix, e_self, v_cl, v_xc, e_inter, scalars_out)
  end function c_run_rdm2_iqa

  integer(c_int32_t) function c_run_cas_rdm2_iqa(quad_handle, part_handle, sys_handle, &
      basis_handle, state_handle, n_core, n_act, dm1_ptr, dm2_ptr, ordering, eig_tol, tol_invariant, &
      backend, eps_fmm, duffy_order, nuclear_policy, max_basins, out_nbasins, &
      out_all_nuclei_assigned, out_factor_rank, basin_ids, nucleus_to_basin, &
      pop_alpha, pop_beta, kinetic_tau, kinetic_lap, v_en, v_nn, j_matrix, w_xc_matrix, &
      w_full_matrix, loc_idx, deloc_matrix, e_self, v_cl, v_xc, e_inter, scalars_out) &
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
    real(c_double),     intent(out) :: loc_idx(*), deloc_matrix(*)
    real(c_double),     intent(out) :: e_self(*), v_cl(*), v_xc(*), e_inter(*), scalars_out(18)

    rc = run_rdm2_iqa_impl(.true., quad_handle, part_handle, sys_handle, basis_handle, &
                           state_handle, n_core, n_act, dm1_ptr, dm2_ptr, ordering, eig_tol, &
                           tol_invariant, backend, eps_fmm, duffy_order, nuclear_policy, &
                           max_basins, out_nbasins, out_all_nuclei_assigned, out_factor_rank, &
                           basin_ids, nucleus_to_basin, pop_alpha, pop_beta, kinetic_tau, &
                           kinetic_lap, v_en, v_nn, j_matrix, w_xc_matrix, w_full_matrix, &
                           loc_idx, deloc_matrix, e_self, v_cl, v_xc, e_inter, scalars_out)
  end function c_run_cas_rdm2_iqa

end module librsbint_c_api_iqa
