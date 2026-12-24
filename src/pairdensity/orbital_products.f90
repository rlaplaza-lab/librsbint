module librsbint_orbital_products
  use librsbint_kinds,         only: dp, i32, i64
  use librsbint_errors,        only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC, &
                                     LIBRSBINT_ERR_UNSUPPORTED
  use librsbint_labels,        only: CLASS_OK
  use librsbint_basis,         only: gaussian_basis_t
  use librsbint_gaussian_eval, only: eval_ao_batch
  use librsbint_orbitals,      only: electronic_state_t, eval_mo_batch
  use librsbint_adaptive,      only: quadrature_t
  implicit none
  private

  public :: eval_occupied_mos_on_quad, compute_basin_overlaps_and_deloc

contains

  pure integer(i32) function find_slot(basin_ids, nb, bid) result(s)
    integer(i64), intent(in) :: basin_ids(:), bid
    integer(i32), intent(in) :: nb
    integer(i32) :: lo, hi, mid
    s = 0_i32; lo = 1_i32; hi = nb
    do while (lo <= hi)
      mid = (lo + hi) / 2_i32
      if (basin_ids(mid) == bid) then
        s = mid; return
      else if (basin_ids(mid) < bid) then
        lo = mid + 1_i32
      else
        hi = mid - 1_i32
      end if
    end do
  end function find_slot

  ! Evaluate all occupied spin-orbitals (mo_occ > 1e-12) at all quadrature points.
  ! Rejects fractional occupations unless allow_fractional=.true. (Section 8.1).
  ! Output: mo_occ_vals(nq, n_occ), occ_out(n_occ)
  subroutine eval_occupied_mos_on_quad(quad, basis, state, spin, n_occ, mo_vals, occ_out, err, &
                                       allow_fractional)
    type(quadrature_t),       intent(in)  :: quad
    type(gaussian_basis_t),   intent(in)  :: basis
    type(electronic_state_t), intent(in)  :: state
    integer(i32),             intent(in)  :: spin  ! 1=alpha, 2=beta
    integer(i32),             intent(out) :: n_occ
    real(dp), allocatable,    intent(out) :: mo_vals(:,:), occ_out(:)
    type(error_t),            intent(inout) :: err
    logical,                  intent(in), optional :: allow_fractional

    logical :: allow_frac
    integer(i32) :: i, idx, nmo, nao, istat, nchunk, k
    integer(i64) :: q0, q1, q
    integer(i64), parameter :: CHUNK = 1024_i64
    integer(i32), allocatable :: occ_idx(:)
    real(dp),     allocatable :: ao_val(:,:), mo_all(:,:)
    real(dp) :: occ_v

    n_occ = 0_i32
    allow_frac = .false.
    if (present(allow_fractional)) allow_frac = allow_fractional

    if (.not. state%has_mo) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, &
        "MO coefficients and occupations must be supplied on electronic_state_t for exchange")
      return
    end if

    nmo = state%nmo
    nao = basis%nao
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

    if (n_occ == 0_i32 .or. quad%nq <= 0_i64) then
      allocate(mo_vals(max(1_i64, quad%nq), max(1_i32, n_occ)), occ_out(max(1_i32, n_occ)))
      mo_vals = 0.0_dp; occ_out = 0.0_dp
      deallocate(occ_idx)
      call err%clear(); return
    end if

    allocate(mo_vals(quad%nq, n_occ), occ_out(n_occ), stat=istat)
    if (istat /= 0) then
      deallocate(occ_idx)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate occupied MO grid values")
      return
    end if

    do k = 1_i32, n_occ
      idx = occ_idx(k)
      if (spin == 1_i32 .or. state%is_restricted) then
        occ_out(k) = state%mo_occ_alpha(idx)
      else
        occ_out(k) = state%mo_occ_beta(idx)
      end if
    end do

    allocate(ao_val(nao, min(CHUNK, quad%nq)), mo_all(nmo, min(CHUNK, quad%nq)))
    q0 = 1_i64
    do while (q0 <= quad%nq)
      q1 = min(quad%nq, q0 + CHUNK - 1_i64)
      nchunk = int(q1 - q0 + 1_i64, i32)
      call eval_ao_batch(basis, quad%x(:, q0:q1), ao_val(:, 1:nchunk))
      call eval_mo_batch(state, ao_val(:, 1:nchunk), spin, mo_all(:, 1:nchunk))
      do k = 1_i32, n_occ
        idx = occ_idx(k)
        do q = 1_i64, int(nchunk, i64)
          mo_vals(q0 + q - 1_i64, k) = mo_all(idx, int(q, i32))
        end do
      end do
      q0 = q1 + 1_i64
    end do

    deallocate(occ_idx, ao_val, mo_all)
    call err%clear()
  end subroutine eval_occupied_mos_on_quad

  ! Compute single-determinant basin-restricted orbital overlaps S^A_{ij,sigma},
  ! localization indices lambda(A) = sum_sigma Tr(S^A S^A), and
  ! delocalization indices delta(A,B) = 2 sum_sigma Tr(S^A S^B) (A /= B).
  ! Exact sum rule: lambda(A) + 0.5 * sum_{B /= A} delta(A, B) = N_A.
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

    integer(i32) :: spin, n_spins, n_occ, i, j, a, b, s
    integer(i64) :: q
    real(dp) :: spin_fac, w_q, tr_ab
    real(dp), allocatable :: mo_vals(:,:), occ_vals(:), s_ov(:,:,:)
    integer(i32), allocatable :: slot_of_pt(:)

    loc_idx   = 0.0_dp
    deloc_mat = 0.0_dp
    if (nb <= 0_i32 .or. quad%nq <= 0_i64) then
      call err%clear(); return
    end if

    allocate(slot_of_pt(quad%nq))
    do q = 1_i64, quad%nq
      if (quad%status(q) == CLASS_OK .and. quad%basin_id(q) > 0_i64) then
        slot_of_pt(q) = find_slot(basin_ids, nb, quad%basin_id(q))
      else
        slot_of_pt(q) = 0_i32
      end if
    end do

    if (state%is_restricted) then
      n_spins  = 1_i32
      spin_fac = 2.0_dp
    else
      n_spins  = 2_i32
      spin_fac = 1.0_dp
    end if

    do spin = 1_i32, n_spins
      call eval_occupied_mos_on_quad(quad, basis, state, spin, n_occ, mo_vals, occ_vals, err, &
                                     allow_fractional=allow_fractional)
      if (.not. err%is_ok()) then
        deallocate(slot_of_pt); return
      end if
      if (n_occ == 0_i32) then
        deallocate(mo_vals, occ_vals)
        cycle
      end if

      allocate(s_ov(n_occ, n_occ, nb))
      s_ov = 0.0_dp
      do q = 1_i64, quad%nq
        s = slot_of_pt(q)
        if (s <= 0_i32) cycle
        w_q = quad%w(q)
        do j = 1_i32, n_occ
          do i = 1_i32, j
            s_ov(i, j, s) = s_ov(i, j, s) + w_q * sqrt(occ_vals(i) * occ_vals(j)) * &
                            mo_vals(q, i) * mo_vals(q, j)
          end do
        end do
      end do
      do s = 1_i32, nb
        do j = 1_i32, n_occ
          do i = 1_i32, j - 1_i32
            s_ov(j, i, s) = s_ov(i, j, s)
          end do
        end do
      end do

      do a = 1_i32, nb
        tr_ab = sum(s_ov(:, :, a) * s_ov(:, :, a))
        loc_idx(a) = loc_idx(a) + spin_fac * tr_ab
        do b = a + 1_i32, nb
          tr_ab = sum(s_ov(:, :, a) * s_ov(:, :, b))
          deloc_mat(a, b) = deloc_mat(a, b) + 2.0_dp * spin_fac * tr_ab
          deloc_mat(b, a) = deloc_mat(a, b)
        end do
      end do

      deallocate(s_ov, mo_vals, occ_vals)
    end do

    deallocate(slot_of_pt)
    call err%clear()
  end subroutine compute_basin_overlaps_and_deloc

end module librsbint_orbital_products
