module librsbint_c_api_state
  use, intrinsic :: iso_c_binding
  use librsbint_kinds,          only: dp, i32, i64
  use librsbint_errors,         only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC, &
                                      record_error
  use librsbint_config,         only: runtime_config_t
  use librsbint_mpi_context,    only: mpi_context_t
  use librsbint_utils,          only: find_basin_slot, &
                                      collect_unique_basins_raw => collect_unique_basins, &
                                      build_point_slot_map_raw => build_point_slot_map
  use librsbint_handles,        only: HANDLE_KIND_SYSTEM, HANDLE_KIND_BASIS, HANDLE_KIND_STATE, &
                                      HANDLE_KIND_PARTITION, HANDLE_KIND_QUADRATURE, &
                                      handle_lookup
  use librsbint_lattice,        only: lattice_t
  use librsbint_periodic_grid,  only: periodic_grid_t
  use librsbint_basis,          only: gaussian_basis_t
  use librsbint_orbitals,       only: electronic_state_t, REPR_GRID
  use librsbint_density,        only: eval_density_batch
  use librsbint_partition,      only: partition_t
  use librsbint_adaptive,       only: quadrature_t
  use librsbint_one_electron,   only: one_electron_results_t, integrate_one_electron
  use librsbint_nearfield,      only: nearfield_kernel_t
  use librsbint_coulomb_direct, only: compute_direct_coulomb_matrix
  use librsbint_cell_fmm,       only: cell_fmm_tree_t, compute_cell_fmm_coulomb_matrix
  use librsbint_assembly,       only: iqa_results_t
  use librsbint_timers,         only: perf_counters_t
  use librsbint_labels,         only: CLASS_OK
  use librsbint_symmetry,       only: basin_symmetry_t, symmetry_matches_basins, &
                                      symmetry_expand_basin_matrix
  implicit none
  private

  real(dp), parameter, public :: COINCIDENT_NUC_R2_TOL = 1.0e-12_dp

  type, public :: system_t
    integer(i32) :: natom = 0_i32
    integer(i32), allocatable :: atomic_numbers(:)
    real(dp),     allocatable :: nuclear_charges(:)
    real(dp),     allocatable :: coords(:,:)  ! (3, natom), bohr
    real(dp)     :: net_charge = 0.0_dp
    integer(i32) :: spin_mult  = 1_i32
    real(dp)     :: v_nn       = 0.0_dp
    real(dp),     allocatable :: v_nn_pair(:,:)  ! (natom, natom), Hartree
    type(lattice_t) :: lattice
  end type system_t

  type(gaussian_basis_t), target, public :: empty_basis_dummy
  type(mpi_context_t),            public :: global_mpi_ctx
  type(runtime_config_t),         public :: global_cfg
  type(perf_counters_t),          public :: last_perf
  type(basin_symmetry_t),         public :: global_sym
  logical,                        public :: lib_initialized = .false.
  logical,                        public :: has_basin_groups = .false.
  integer(i32),                   public :: grp_n_raw = 0_i32, grp_n_groups = 0_i32
  integer(i64), allocatable,      public :: grp_raw_ids(:)
  integer(i32), allocatable,      public :: grp_raw_to_group(:)

  public :: fail_rc, copy_f_to_c_str, system_compute_vnn
  public :: system_dtor, basis_dtor, state_dtor, partition_dtor, quadrature_dtor, periodic_grid_dtor
  public :: lookup_qbs_handles, lookup_iqa_handles, collect_unique_basins
  public :: eval_rho_tot_omp, run_one_electron_with_groups, unpack_rdm12_c
  public :: dispatch_coulomb_with_sym, build_point_slot_map_grouped, copy_common_iqa_outputs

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
    call collect_unique_basins_raw(q%nq, q%basin_id, q%status, nb, uniq_ids)
  end subroutine collect_unique_basins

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
                                       kern_in, tree_in, slot_of_pt_in, perf)
    type(quadrature_t),       intent(in)    :: q
    real(dp),                 intent(in)    :: rho_tot(:)
    integer(i32),             intent(in)    :: nb, backend
    integer(i64),             intent(in)    :: basin_ids(nb)
    real(dp),                 intent(in)    :: eps_fmm
    real(dp),                 intent(out)   :: j_loc(nb, nb)
    type(error_t),            intent(inout) :: err
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(cell_fmm_tree_t),    target, intent(in), optional :: tree_in
    integer(i32),             intent(in), optional :: slot_of_pt_in(:)
    type(perf_counters_t),    intent(inout), optional :: perf
    logical, allocatable :: rep_mask(:)
    logical :: use_sym

    use_sym = symmetry_matches_basins(global_sym, nb, basin_ids)
    allocate(rep_mask(nb))
    if (use_sym) then
      rep_mask = global_sym%is_rep_basin(1:nb)
    else
      rep_mask = .true.
    end if
    if (backend == 0_i32) then
      call compute_direct_coulomb_matrix(q, rho_tot, rho_tot, basin_ids, nb, j_loc, err, &
                                         kern_in=kern_in, slot_of_pt_in=slot_of_pt_in, &
                                         src_basin_mask=rep_mask)
    else if (backend == 1_i32 .or. backend == 2_i32) then
      call compute_cell_fmm_coulomb_matrix(q, rho_tot, rho_tot, basin_ids, nb, j_loc, err, &
                                           eps_fmm=eps_fmm, kern_in=kern_in, tree_in=tree_in, &
                                           max_batch_nd=global_cfg%fmm_batch_cap, &
                                           max_mem_mb=global_cfg%max_memory_mb, perf=perf, &
                                           slot_of_pt_in=slot_of_pt_in, mpi_ctx=global_mpi_ctx, &
                                           src_basin_mask=rep_mask, same_fg=.true.)
    else
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unknown Coulomb backend (expected 0=direct or 2=octree_fmm)")
    end if
    deallocate(rep_mask)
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

end module librsbint_c_api_state
