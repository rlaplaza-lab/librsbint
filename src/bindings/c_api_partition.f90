module librsbint_c_api_partition
  use, intrinsic :: iso_c_binding
  use librsbint_kinds,           only: dp, i32, i64
  use librsbint_errors,          only: error_t, LIBRSBINT_OK, LIBRSBINT_ERR_INVALID_ARG, &
                                       LIBRSBINT_ERR_ALLOC, LIBRSBINT_ERR_UNSUPPORTED, &
                                       clear_last_error
  use librsbint_handles,         only: HANDLE_KIND_SYSTEM, HANDLE_KIND_BASIS, HANDLE_KIND_STATE, &
                                       HANDLE_KIND_PARTITION, HANDLE_KIND_QUADRATURE, &
                                       handle_register, handle_lookup
  use librsbint_basis,           only: gaussian_basis_t, basis_atom_nuclear_h_targets
  use librsbint_orbitals,        only: electronic_state_t, REPR_GRID
  use librsbint_field_api,       only: field_t, FIELD_RHO, FIELD_RHO_ALPHA, FIELD_RHO_BETA, &
                                       FIELD_TAU, FIELD_LAP_RHO, FIELD_ELF, FIELD_NEG_LAP_RHO, &
                                       FIELD_ENERGY_PROXY, field_make_electronic, &
                                       field_make_periodic_grid
  use librsbint_partition,       only: partition_t, PART_KIND_QTAIM, PART_KIND_ELF, &
                                       PART_KIND_GRADIENT_FIELD, &
                                       partition_make_implicit, partition_make_boolean
  use librsbint_attractors,      only: partition_from_field
  use librsbint_saddle_dynamics, only: cp_network_t, discover_all_critical_points
  use librsbint_classifier,      only: classify_points_batch
  use librsbint_adaptive,        only: quadrature_t, build_adaptive_quadrature
  use librsbint_one_electron,    only: select_molecular_domain
  use librsbint_c_api_state,     only: system_t, empty_basis_dummy, global_cfg, global_mpi_ctx, &
                                       fail_rc, partition_dtor, quadrature_dtor
  implicit none
  private

  public :: librsbint_create_partition_field, librsbint_create_partition_implicit, &
            librsbint_create_partition_boolean, librsbint_partition_nbasins, &
            librsbint_partition_attractors, librsbint_classify_points, &
            librsbint_build_quadrature_electronic, librsbint_quadrature_info, &
            c_find_critical_points

contains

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

end module librsbint_c_api_partition
