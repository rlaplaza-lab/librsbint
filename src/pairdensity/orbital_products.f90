module librsbint_orbital_products
  use librsbint_kinds,         only: dp, i32, i64
  use librsbint_errors,        only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC, &
                                     LIBRSBINT_ERR_UNSUPPORTED
  use librsbint_utils,         only: dgemm, dsyrk, build_point_slot_map
  use librsbint_basis,         only: gaussian_basis_t
  use librsbint_gaussian_eval, only: eval_ao_batch_active
  use librsbint_orbitals,      only: electronic_state_t
  use librsbint_adaptive,      only: quadrature_t
  implicit none
  private

  public :: collect_occupied_mo_coeffs
  public :: eval_mo_matrix_on_quad
  public :: eval_occupied_mos_on_quad
  public :: compute_basin_overlaps_from_mos
  public :: compute_basin_overlaps_and_deloc

contains

  ! Extract occupied spin-orbital coefficient matrix c_occ(nao, n_occ) and occ_out(n_occ).
  subroutine collect_occupied_mo_coeffs(state, spin, n_occ, c_occ, occ_out, err, allow_fractional)
    type(electronic_state_t), intent(in)  :: state
    integer(i32),             intent(in)  :: spin
    integer(i32),             intent(out) :: n_occ
    real(dp), allocatable,    intent(out) :: c_occ(:,:), occ_out(:)
    type(error_t),            intent(inout) :: err
    logical,                  intent(in), optional :: allow_fractional

    logical :: allow_frac
    integer(i32) :: i, idx, k, nmo, nao, istat
    integer(i32), allocatable :: occ_idx(:)
    real(dp) :: occ_v

    n_occ = 0_i32
    allow_frac = .false.
    if (present(allow_fractional)) allow_frac = allow_fractional

    if (.not. state%has_mo) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, &
        "MO coefficients and occupations must be supplied on electronic_state_t for exchange")
      return
    end if

    nmo = state%nmo; nao = state%nao
    allocate(occ_idx(nmo))
    do i = 1_i32, nmo
      if (spin == 1_i32 .or. state%is_restricted) then
        occ_v = state%mo_occ_alpha(i)
      else
        occ_v = state%mo_occ_beta(i)
      end if
      if (occ_v < -1.0e-10_dp) then
        deallocate(occ_idx)
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Negative MO occupation detected")
        return
      end if
      if (occ_v > 1.0e-12_dp) then
        if (.not. allow_frac .and. abs(occ_v - 1.0_dp) > 1.0e-7_dp) then
          deallocate(occ_idx)
          call err%set(LIBRSBINT_ERR_UNSUPPORTED, &
            "Fractional spin-orbital occupation detected; single-determinant HF exchange requires n_i = 1")
          return
        end if
        n_occ = n_occ + 1_i32
        occ_idx(n_occ) = i
      end if
    end do

    allocate(c_occ(nao, max(1_i32, n_occ)), occ_out(max(1_i32, n_occ)), stat=istat)
    if (istat /= 0) then
      deallocate(occ_idx)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate occupied MO coefficients")
      return
    end if
    c_occ = 0.0_dp; occ_out = 0.0_dp

    do k = 1_i32, n_occ
      idx = occ_idx(k)
      if (spin == 1_i32 .or. state%is_restricted) then
        c_occ(:, k) = state%mo_coeff_alpha(:, idx)
        occ_out(k)  = state%mo_occ_alpha(idx)
      else
        c_occ(:, k) = state%mo_coeff_beta(:, idx)
        occ_out(k)  = state%mo_occ_beta(idx)
      end if
    end do

    deallocate(occ_idx)
    call err%clear()
  end subroutine collect_occupied_mo_coeffs

  ! Evaluate MO matrix c_mat(nao, n_orb) on all quadrature cells in parallel via active-shell DGEMM.
  subroutine eval_mo_matrix_on_quad(quad, basis, n_orb, c_mat, mo_vals, err)
    type(quadrature_t),     intent(in)  :: quad
    type(gaussian_basis_t), intent(in)  :: basis
    integer(i32),           intent(in)  :: n_orb
    real(dp),               intent(in)  :: c_mat(basis%nao, n_orb)
    real(dp), allocatable,  intent(out) :: mo_vals(:,:)
    type(error_t),          intent(inout) :: err

    integer(i32) :: ic, npts_c, n_act, k, istat
    integer(i64) :: q0, q1
    integer(i32), allocatable :: ao_idx(:)
    real(dp),     allocatable :: ao_val(:,:), c_sub(:,:)

    if (n_orb <= 0_i32 .or. quad%nq <= 0_i64) then
      allocate(mo_vals(max(1_i64, quad%nq), max(1_i32, n_orb)))
      mo_vals = 0.0_dp
      call err%clear(); return
    end if

    allocate(mo_vals(quad%nq, n_orb), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MO grid values")
      return
    end if

    !$omp parallel default(none) shared(quad, basis, n_orb, c_mat, mo_vals) &
    !$omp private(ic, q0, q1, npts_c, n_act, ao_idx, ao_val, c_sub, k)
    !$omp do schedule(dynamic, 4)
    do ic = 1_i32, quad%ncells
      q0 = quad%cell_offsets(ic); q1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      npts_c = int(q1 - q0 + 1_i64, i32)
      if (npts_c <= 0_i32) cycle

      call eval_ao_batch_active(basis, quad%x(:, q0:q1), n_act, ao_idx, ao_val)
      if (n_act <= 0_i32) then
        mo_vals(q0:q1, 1:n_orb) = 0.0_dp
        deallocate(ao_idx, ao_val)
        cycle
      end if

      allocate(c_sub(n_act, n_orb))
      do k = 1_i32, n_orb
        c_sub(:, k) = c_mat(ao_idx(1:n_act), k)
      end do
      ! Write directly into mo_vals(q0:q1, 1:n_orb) without intermediate transpose copy!
      call dgemm('T', 'N', int(npts_c), int(n_orb), int(n_act), 1.0_dp, &
                 ao_val, int(n_act), c_sub, int(n_act), 0.0_dp, mo_vals(q0, 1), int(quad%nq))

      deallocate(ao_idx, ao_val, c_sub)
    end do
    !$omp end do
    !$omp end parallel

    call err%clear()
  end subroutine eval_mo_matrix_on_quad

  subroutine eval_occupied_mos_on_quad(quad, basis, state, spin, n_occ, mo_vals, occ_out, err, &
                                       allow_fractional)
    type(quadrature_t),       intent(in)  :: quad
    type(gaussian_basis_t),   intent(in)  :: basis
    type(electronic_state_t), intent(in)  :: state
    integer(i32),             intent(in)  :: spin
    integer(i32),             intent(out) :: n_occ
    real(dp), allocatable,    intent(out) :: mo_vals(:,:), occ_out(:)
    type(error_t),            intent(inout) :: err
    logical,                  intent(in), optional :: allow_fractional
    real(dp), allocatable :: c_occ(:,:)

    call collect_occupied_mo_coeffs(state, spin, n_occ, c_occ, occ_out, err, &
                                    allow_fractional=allow_fractional)
    if (.not. err%is_ok()) return
    if (n_occ == 0_i32 .or. quad%nq <= 0_i64) then
      allocate(mo_vals(max(1_i64, quad%nq), max(1_i32, n_occ)))
      mo_vals = 0.0_dp
      deallocate(c_occ); call err%clear(); return
    end if
    call eval_mo_matrix_on_quad(quad, basis, n_occ, c_occ(:, 1:n_occ), mo_vals, err)
    deallocate(c_occ)
  end subroutine eval_occupied_mos_on_quad

  ! Accumulate localization/delocalization indices from pre-evaluated occupied MOs using chunked DSYRK.
  subroutine compute_basin_overlaps_from_mos(quad, n_occ, mo_vals, occ_vals, spin_fac, &
                                             basin_ids, nb, loc_idx, deloc_mat, err, &
                                             slot_of_pt_in)
    type(quadrature_t), intent(in)    :: quad
    integer(i32),       intent(in)    :: n_occ, nb
    real(dp),           intent(in)    :: mo_vals(quad%nq, n_occ), occ_vals(n_occ), spin_fac
    integer(i64),       intent(in)    :: basin_ids(:)
    real(dp),           intent(inout) :: loc_idx(nb), deloc_mat(nb, nb)
    type(error_t),      intent(inout) :: err
    integer(i32),       intent(in), optional :: slot_of_pt_in(:)

    integer(i64), parameter :: BLOCK_PTS = 4096_i64
    integer(i32), allocatable :: slot_of_pt(:), b_cnt(:), b_off(:), b_cur(:)
    integer(i64), allocatable :: b_pts(:)
    real(dp),     allocatable :: s_ov(:,:,:), sq_occ(:), phi_b(:,:), s_loc(:,:)
    integer(i64) :: q, n_b, p0, p1, n_blk, p_idx
    integer(i32) :: s, a, b, i, j, istat
    real(dp) :: sw, tr_ab

    if (n_occ <= 0_i32 .or. nb <= 0_i32 .or. quad%nq <= 0_i64) then
      call err%clear(); return
    end if

    allocate(slot_of_pt(quad%nq), b_cnt(nb), b_off(nb + 1_i32), b_cur(nb), sq_occ(n_occ), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate basin overlap index workspace")
      return
    end if

    if (present(slot_of_pt_in)) then
      slot_of_pt = slot_of_pt_in(1:quad%nq)
    else
      call build_point_slot_map(quad%nq, quad%basin_id, quad%status, nb, basin_ids, slot_of_pt)
    end if

    b_cnt = 0_i32
    do q = 1_i64, quad%nq
      s = slot_of_pt(q)
      if (s > 0_i32 .and. s <= nb) b_cnt(s) = b_cnt(s) + 1_i32
    end do
    b_off(1) = 1_i32
    do s = 1_i32, nb
      b_off(s + 1_i32) = b_off(s) + b_cnt(s)
    end do

    allocate(b_pts(max(1_i32, b_off(nb + 1_i32) - 1_i32)), s_ov(n_occ, n_occ, nb), stat=istat)
    if (istat /= 0) then
      deallocate(slot_of_pt, b_cnt, b_off, b_cur, sq_occ)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate basin overlap matrices")
      return
    end if

    b_cur = b_off(1:nb)
    do q = 1_i64, quad%nq
      s = slot_of_pt(q)
      if (s > 0_i32 .and. s <= nb) then
        b_pts(b_cur(s)) = q
        b_cur(s) = b_cur(s) + 1_i32
      end if
    end do

    do i = 1_i32, n_occ
      sq_occ(i) = sqrt(max(0.0_dp, occ_vals(i)))
    end do
    s_ov = 0.0_dp

    ! Bounded-memory chunked DSYRK per basin in OpenMP parallel over basins
    !$omp parallel default(none) shared(quad, mo_vals, sq_occ, nb, n_occ, b_cnt, b_off, b_pts, s_ov) &
    !$omp private(s, n_b, phi_b, s_loc, p0, p1, n_blk, p_idx, q, sw, i, j)
    allocate(phi_b(n_occ, BLOCK_PTS), s_loc(n_occ, n_occ))
    !$omp do schedule(dynamic, 1)
    do s = 1_i32, nb
      n_b = int(b_cnt(s), i64)
      if (n_b <= 0_i64) cycle
      s_loc = 0.0_dp
      p0 = 1_i64
      do while (p0 <= n_b)
        p1    = min(n_b, p0 + BLOCK_PTS - 1_i64)
        n_blk = p1 - p0 + 1_i64
        do p_idx = 1_i64, n_blk
          q  = b_pts(b_off(s) + int(p0 + p_idx - 2_i64, i32))
          sw = sqrt(max(0.0_dp, quad%w(q)))
          do i = 1_i32, n_occ
            phi_b(i, p_idx) = (sw * sq_occ(i)) * mo_vals(q, i)
          end do
        end do
        call dsyrk('U', 'N', int(n_occ), int(n_blk), 1.0_dp, phi_b, int(n_occ), 1.0_dp, s_loc, int(n_occ))
        p0 = p1 + 1_i64
      end do
      do j = 1_i32, n_occ
        do i = 1_i32, j - 1_i32
          s_loc(j, i) = s_loc(i, j)
        end do
      end do
      s_ov(:, :, s) = s_loc
    end do
    !$omp end do
    deallocate(phi_b, s_loc)
    !$omp end parallel

    !$omp parallel do default(none) shared(nb, s_ov, spin_fac, loc_idx, deloc_mat) private(a, b, tr_ab) schedule(dynamic, 1)
    do a = 1_i32, nb
      tr_ab = sum(s_ov(:, :, a) * s_ov(:, :, a))
      loc_idx(a) = loc_idx(a) + spin_fac * tr_ab
      do b = a + 1_i32, nb
        tr_ab = sum(s_ov(:, :, a) * s_ov(:, :, b))
        deloc_mat(a, b) = deloc_mat(a, b) + 2.0_dp * spin_fac * tr_ab
        deloc_mat(b, a) = deloc_mat(a, b)
      end do
    end do
    !$omp end parallel do

    deallocate(slot_of_pt, b_cnt, b_off, b_cur, sq_occ, b_pts, s_ov)
    call err%clear()
  end subroutine compute_basin_overlaps_from_mos

  subroutine compute_basin_overlaps_and_deloc(quad, basis, state, basin_ids, nb, &
                                              loc_idx, deloc_mat, err, allow_fractional)
    type(quadrature_t),       intent(in)  :: quad
    type(gaussian_basis_t),   intent(in)  :: basis
    type(electronic_state_t), intent(in)  :: state
    integer(i64),             intent(in)  :: basin_ids(:)
    integer(i32),             intent(in)  :: nb
    real(dp),                 intent(out) :: loc_idx(nb), deloc_mat(nb, nb)
    type(error_t),            intent(inout) :: err
    logical,                  intent(in), optional :: allow_fractional

    integer(i32) :: spin, n_spins, n_occ
    real(dp) :: spin_fac
    real(dp), allocatable :: mo_vals(:,:), occ_vals(:)

    loc_idx = 0.0_dp; deloc_mat = 0.0_dp
    if (nb <= 0_i32 .or. quad%nq <= 0_i64) then
      call err%clear(); return
    end if
    n_spins  = merge(1_i32, 2_i32, state%is_restricted)
    spin_fac = merge(2.0_dp, 1.0_dp, state%is_restricted)

    do spin = 1_i32, n_spins
      call eval_occupied_mos_on_quad(quad, basis, state, spin, n_occ, mo_vals, occ_vals, err, &
                                     allow_fractional=allow_fractional)
      if (.not. err%is_ok()) return
      if (n_occ > 0_i32) then
        call compute_basin_overlaps_from_mos(quad, n_occ, mo_vals, occ_vals, spin_fac, &
                                             basin_ids, nb, loc_idx, deloc_mat, err)
      end if
      deallocate(mo_vals, occ_vals)
      if (.not. err%is_ok()) return
    end do
    call err%clear()
  end subroutine compute_basin_overlaps_and_deloc

end module librsbint_orbital_products
