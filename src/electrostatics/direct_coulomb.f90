module librsbint_coulomb_direct
  use librsbint_kinds,     only: dp, i32, i64
  use librsbint_errors,    only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_utils,     only: build_point_slot_map
  use librsbint_adaptive,  only: quadrature_t
  use librsbint_cell,      only: CELL_KIND_BETA_SPHERE
  use librsbint_nearfield, only: nearfield_kernel_t, nearfield_kernel_init, &
                                 cells_are_near, eval_nearfield_pair
  use librsbint_omp_utils, only: omp_max_threads_safe, omp_thread_num_safe
  use librsbint_symmetry,  only: symmetry_build_cell_rep_mask
  implicit none
  private

  real(dp), parameter :: DEFAULT_CHARGE_SCREEN_TOL = 1.0e-16_dp

  public :: compute_direct_coulomb_matrix

contains

  ! Reference continuous-cell direct Coulomb solver:
  !   J_AB = integral_A dr1 integral_B dr2 f(r1) g(r2) / |r1 - r2|
  subroutine compute_direct_coulomb_matrix(quad, f_vals, g_vals, basin_ids, nb, j_matrix, err, &
                                           kern_in, charge_screen_tol, slot_of_pt_in, src_basin_mask)
    type(quadrature_t), intent(in) :: quad
    real(dp),           intent(in) :: f_vals(:), g_vals(:)
    integer(i64),       intent(in) :: basin_ids(:)
    integer(i32),       intent(in) :: nb
    real(dp),           intent(out) :: j_matrix(nb, nb)
    type(error_t),      intent(inout) :: err
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    real(dp),                 intent(in), optional :: charge_screen_tol
    integer(i32),             intent(in), optional :: slot_of_pt_in(:)
    logical,                  intent(in), optional :: src_basin_mask(:)

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    integer(i32), allocatable :: slot_of_pt(:)
    logical,      allocatable :: cell_active(:), cell_has_rep(:)
    real(dp),     allocatable :: wf(:), wg(:), j_tl(:,:,:)
    real(dp) :: ctol, max_c, dx, dy, dz, r, term
    integer(i32) :: nc, nt, tid, ic, jc, sa, sb, istat
    integer(i64) :: q, p0, p1, q0, q1, i, j

    j_matrix = 0.0_dp
    if (nb <= 0_i32 .or. quad%nq <= 0_i64 .or. quad%ncells <= 0_i32) then
      call err%clear(); return
    end if
    if (size(f_vals, kind=i64) < quad%nq .or. size(g_vals, kind=i64) < quad%nq) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "f_vals/g_vals shorter than quadrature nq")
      return
    end if

    ctol = DEFAULT_CHARGE_SCREEN_TOL
    if (present(charge_screen_tol)) ctol = charge_screen_tol

    if (present(kern_in)) then
      kern_ptr => kern_in
    else
      call nearfield_kernel_init(quad%rule_order, local_kern, err)
      if (.not. err%is_ok()) return
      kern_ptr => local_kern
    end if

    nc = quad%ncells
    nt = omp_max_threads_safe()
    allocate(slot_of_pt(quad%nq), cell_active(nc), cell_has_rep(nc), wf(quad%nq), wg(quad%nq), &
             j_tl(nb, nb, nt), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate direct Coulomb workspace")
      return
    end if

    if (present(slot_of_pt_in)) then
      slot_of_pt = slot_of_pt_in(1:quad%nq)
    else
      call build_point_slot_map(quad%nq, quad%basin_id, quad%status, nb, basin_ids, slot_of_pt)
    end if

    !$omp parallel do default(none) shared(quad, f_vals, g_vals, wf, wg) private(q) schedule(static)
    do q = 1_i64, quad%nq
      wf(q) = quad%w(q) * f_vals(q)
      wg(q) = quad%w(q) * g_vals(q)
    end do
    !$omp end parallel do

    do ic = 1_i32, nc
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      max_c = 0.0_dp
      do q = p0, p1
        if (slot_of_pt(q) > 0_i32) max_c = max(max_c, abs(wf(q)), abs(wg(q)))
      end do
      cell_active(ic) = (max_c > ctol)
    end do
    call symmetry_build_cell_rep_mask(nc, quad%cell_offsets, slot_of_pt, nb, &
                                      cell_has_rep, src_basin_mask)

    j_tl = 0.0_dp

    !$omp parallel default(none) &
    !$omp shared(quad, f_vals, g_vals, wf, wg, slot_of_pt, cell_active, cell_has_rep, nc, j_tl, kern_ptr) &
    !$omp private(tid, ic, jc, p0, p1, q0, q1, i, j, sa, sb, dx, dy, dz, r, term)
    tid = omp_thread_num_safe() + 1_i32
    !$omp do schedule(dynamic, 2)
    do ic = 1_i32, nc
      if (.not. cell_active(ic)) cycle
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      do jc = ic, nc
        if (.not. cell_active(jc)) cycle
        if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle
        if (cells_are_near(quad%cells(ic), quad%cells(jc)) .or. &
            quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE .or. &
            quad%cells(jc)%cell_kind == CELL_KIND_BETA_SPHERE) then
          call eval_nearfield_pair(kern_ptr, quad, ic, jc, f_vals, g_vals, slot_of_pt, j_tl(:, :, tid))
        else
          q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
          do i = p0, p1
            sa = slot_of_pt(i)
            if (sa <= 0_i32) cycle
            do j = q0, q1
              sb = slot_of_pt(j)
              if (sb <= 0_i32) cycle
              dx = quad%x(1, i) - quad%x(1, j)
              dy = quad%x(2, i) - quad%x(2, j)
              dz = quad%x(3, i) - quad%x(3, j)
              r  = sqrt(dx*dx + dy*dy + dz*dz)
              term = wf(i) * wg(j) / r
              j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + term
              term = wf(j) * wg(i) / r
              j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + term
            end do
          end do
        end if
      end do
    end do
    !$omp end do
    !$omp end parallel

    do tid = 1_i32, nt
      j_matrix = j_matrix + j_tl(:, :, tid)
    end do

    deallocate(slot_of_pt, cell_active, cell_has_rep, wf, wg, j_tl)
    call err%clear()
  end subroutine compute_direct_coulomb_matrix

end module librsbint_coulomb_direct
