module librsbint_orbitals
  use librsbint_kinds,  only: dp, i32
  use librsbint_errors, only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC, &
                              LIBRSBINT_ERR_UNSUPPORTED, LIBRSBINT_ERR_INVARIANT
  use librsbint_utils,  only: dgemm
  implicit none
  private

  real(dp), parameter :: SYMMETRY_TOL  = 1.0e-8_dp
  real(dp), parameter :: DEFAULT_TOL   = 1.0e-7_dp
  real(dp), parameter :: OCC_ZERO_TOL  = 1.0e-12_dp
  real(dp), parameter :: DM_MATCH_TOL  = 1.0e-8_dp

  type, public :: electronic_state_t
    integer(i32) :: nao           = 0_i32
    integer(i32) :: nmo           = 0_i32
    real(dp)     :: n_alpha       = 0.0_dp
    real(dp)     :: n_beta        = 0.0_dp
    logical      :: is_restricted = .true.
    logical      :: is_complex    = .false.
    logical      :: has_mo        = .false.
    logical      :: mo_matches_dm = .false.
    integer(i32) :: n_occ_alpha   = 0_i32
    integer(i32) :: n_occ_beta    = 0_i32
    real(dp), allocatable :: overlap(:,:)       ! (nao, nao)
    real(dp), allocatable :: dm_alpha(:,:)      ! (nao, nao)
    real(dp), allocatable :: dm_beta(:,:)       ! (nao, nao)
    real(dp), allocatable :: mo_coeff_alpha(:,:)! (nao, nmo)
    real(dp), allocatable :: mo_coeff_beta(:,:) ! (nao, nmo)
    real(dp), allocatable :: mo_occ_alpha(:)    ! (nmo)
    real(dp), allocatable :: mo_occ_beta(:)     ! (nmo)
    real(dp), allocatable :: c_occ_alpha(:,:)   ! (nao, n_occ_alpha), scaled by sqrt(occ)
    real(dp), allocatable :: c_occ_beta(:,:)    ! (nao, n_occ_beta),  scaled by sqrt(occ)
  end type electronic_state_t

  public :: state_build, state_cache_occ_mos, check_mo_orthonormality

contains

  ! Verify C^T S C = I within tol; sets err on allocation or invariant failure.
  subroutine check_mo_orthonormality(overlap, mo_coeff, tol, label, err)
    real(dp),         intent(in)    :: overlap(:,:), mo_coeff(:,:), tol
    character(len=*), intent(in)    :: label
    type(error_t),    intent(inout) :: err
    integer(i32) :: nao, nmo, i, j, istat
    real(dp), allocatable :: sc(:,:), ctsc(:,:)
    real(dp) :: err_ortho

    nao = size(overlap, 1, kind=i32)
    nmo = size(mo_coeff, 2, kind=i32)
    allocate(sc(nao, nmo), ctsc(nmo, nmo), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MO orthonormality workspace")
      return
    end if
    call dgemm('N', 'N', int(nao), int(nmo), int(nao), 1.0_dp, &
               overlap, int(nao), mo_coeff, int(nao), 0.0_dp, sc, int(nao))
    call dgemm('T', 'N', int(nmo), int(nmo), int(nao), 1.0_dp, &
               mo_coeff, int(nao), sc, int(nao), 0.0_dp, ctsc, int(nmo))
    err_ortho = 0.0_dp
    do j = 1_i32, nmo
      do i = 1_i32, nmo
        if (i == j) then
          err_ortho = max(err_ortho, abs(ctsc(i, j) - 1.0_dp))
        else
          err_ortho = max(err_ortho, abs(ctsc(i, j)))
        end if
      end do
    end do
    deallocate(sc, ctsc)
    if (err_ortho > tol) then
      call err%set(LIBRSBINT_ERR_INVARIANT, "MO " // trim(label) // " orthonormality C^T S C = I failed")
      return
    end if
    call err%clear()
  end subroutine check_mo_orthonormality

  subroutine state_build(nao, overlap, dm_alpha, dm_beta, n_alpha, n_beta, &
                         is_restricted, is_complex, state, err, &
                         mo_coeff_alpha, mo_coeff_beta, mo_occ_alpha, mo_occ_beta, &
                         tol_norm)
    integer(i32), intent(in) :: nao
    real(dp),     intent(in) :: overlap(nao, nao), dm_alpha(nao, nao), dm_beta(nao, nao)
    real(dp),     intent(in) :: n_alpha, n_beta
    logical,      intent(in) :: is_restricted, is_complex
    type(electronic_state_t), intent(out) :: state
    type(error_t), intent(inout) :: err
    real(dp), intent(in), optional :: mo_coeff_alpha(:,:), mo_coeff_beta(:,:)
    real(dp), intent(in), optional :: mo_occ_alpha(:), mo_occ_beta(:)
    real(dp), intent(in), optional :: tol_norm

    real(dp) :: tol, asym_s, asym_a, asym_b, tr_a, tr_b
    integer(i32) :: nmo, istat

    if (is_complex) then
      call err%set(LIBRSBINT_ERR_UNSUPPORTED, "Complex electronic states are not supported in v1")
      return
    end if
    if (nao <= 0_i32 .or. n_alpha < 0.0_dp .or. n_beta < 0.0_dp) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid nao or negative spin electron count")
      return
    end if

    tol = DEFAULT_TOL
    if (present(tol_norm)) tol = tol_norm

    asym_s = maxval(abs(overlap  - transpose(overlap)))
    asym_a = maxval(abs(dm_alpha - transpose(dm_alpha)))
    asym_b = maxval(abs(dm_beta  - transpose(dm_beta)))
    if (asym_s > SYMMETRY_TOL .or. asym_a > SYMMETRY_TOL .or. asym_b > SYMMETRY_TOL) then
      call err%set(LIBRSBINT_ERR_INVARIANT, "Overlap or density matrix is not symmetric within 1e-8")
      return
    end if

    tr_a = sum(dm_alpha * overlap)
    tr_b = sum(dm_beta  * overlap)
    if (abs(tr_a - n_alpha) > tol .or. abs(tr_b - n_beta) > tol) then
      call err%set(LIBRSBINT_ERR_INVARIANT, "Density normalization invariant Tr(D_sigma * S) = N_sigma failed")
      return
    end if

    state%nao           = nao
    state%n_alpha       = n_alpha
    state%n_beta        = n_beta
    state%is_restricted = is_restricted
    state%is_complex    = .false.
    state%has_mo        = .false.
    state%nmo           = 0_i32

    allocate(state%overlap(nao, nao), state%dm_alpha(nao, nao), state%dm_beta(nao, nao), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate electronic_state_t matrices")
      return
    end if

    state%overlap  = 0.5_dp * (overlap  + transpose(overlap))
    state%dm_alpha = 0.5_dp * (dm_alpha + transpose(dm_alpha))
    state%dm_beta  = 0.5_dp * (dm_beta  + transpose(dm_beta))

    if (present(mo_coeff_alpha) .and. present(mo_occ_alpha)) then
      nmo = size(mo_coeff_alpha, 2, kind=i32)
      if (size(mo_coeff_alpha, 1) /= nao .or. size(mo_occ_alpha) /= nmo) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "MO alpha coefficient/occupation shape mismatch")
        return
      end if

      call check_mo_orthonormality(state%overlap, mo_coeff_alpha, tol, "alpha", err)
      if (.not. err%is_ok()) return

      if (present(mo_coeff_beta) .neqv. present(mo_occ_beta)) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Both mo_coeff_beta and mo_occ_beta must be provided together")
        return
      end if
      if (present(mo_coeff_beta) .and. present(mo_occ_beta)) then
        if (size(mo_coeff_beta, 1) /= nao .or. size(mo_coeff_beta, 2) /= nmo .or. size(mo_occ_beta) /= nmo) then
          call err%set(LIBRSBINT_ERR_INVALID_ARG, "MO beta coefficient/occupation shape mismatch")
          return
        end if
        call check_mo_orthonormality(state%overlap, mo_coeff_beta, tol, "beta", err)
        if (.not. err%is_ok()) return
      end if

      state%nmo    = nmo
      state%has_mo = .true.
      allocate(state%mo_coeff_alpha(nao, nmo), state%mo_occ_alpha(nmo), &
               state%mo_coeff_beta(nao, nmo),  state%mo_occ_beta(nmo), stat=istat)
      if (istat /= 0) then
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MO arrays")
        return
      end if
      state%mo_coeff_alpha = mo_coeff_alpha
      state%mo_occ_alpha   = mo_occ_alpha

      if (present(mo_coeff_beta) .and. present(mo_occ_beta)) then
        state%mo_coeff_beta = mo_coeff_beta
        state%mo_occ_beta   = mo_occ_beta
      else
        state%mo_coeff_beta = mo_coeff_alpha
        state%mo_occ_beta   = mo_occ_alpha
      end if
      call state_cache_occ_mos(state)
    end if

    call err%clear()
  end subroutine state_build

  ! Build sqrt(occ)-scaled occupied MO factors c_occ_alpha / c_occ_beta and verify whether
  ! C_occ * C_occ^T reproduces dm_alpha / dm_beta to < 1e-8 (enabling fast O(n_act * n_occ) density eval).
  subroutine state_cache_occ_mos(state)
    type(electronic_state_t), intent(inout) :: state
    integer(i32) :: nao, nmo, i, na, nb, istat
    real(dp), allocatable :: dm_chk(:,:)
    real(dp) :: err_a, err_b
    logical :: ok_a, ok_b

    state%mo_matches_dm = .false.
    state%n_occ_alpha   = 0_i32
    state%n_occ_beta    = 0_i32
    if (allocated(state%c_occ_alpha)) deallocate(state%c_occ_alpha)
    if (allocated(state%c_occ_beta))  deallocate(state%c_occ_beta)

    if (.not. state%has_mo .or. state%nmo <= 0_i32 .or. state%nao <= 0_i32) return
    nao = state%nao
    nmo = state%nmo

    if (any(state%mo_occ_alpha < -OCC_ZERO_TOL) .or. any(state%mo_occ_beta < -OCC_ZERO_TOL)) return

    na = count(state%mo_occ_alpha > OCC_ZERO_TOL)
    nb = count(state%mo_occ_beta  > OCC_ZERO_TOL)
    state%n_occ_alpha = na
    state%n_occ_beta  = nb

    allocate(state%c_occ_alpha(nao, max(1_i32, na)), &
             state%c_occ_beta(nao, max(1_i32, nb)), &
             dm_chk(nao, nao), stat=istat)
    if (istat /= 0) then
      if (allocated(state%c_occ_alpha)) deallocate(state%c_occ_alpha)
      if (allocated(state%c_occ_beta))  deallocate(state%c_occ_beta)
      state%n_occ_alpha = 0_i32
      state%n_occ_beta  = 0_i32
      return
    end if
    state%c_occ_alpha = 0.0_dp
    state%c_occ_beta  = 0.0_dp

    na = 0_i32
    do i = 1_i32, nmo
      if (state%mo_occ_alpha(i) > OCC_ZERO_TOL) then
        na = na + 1_i32
        state%c_occ_alpha(:, na) = sqrt(state%mo_occ_alpha(i)) * state%mo_coeff_alpha(:, i)
      end if
    end do

    nb = 0_i32
    do i = 1_i32, nmo
      if (state%mo_occ_beta(i) > OCC_ZERO_TOL) then
        nb = nb + 1_i32
        state%c_occ_beta(:, nb) = sqrt(state%mo_occ_beta(i)) * state%mo_coeff_beta(:, i)
      end if
    end do

    dm_chk = 0.0_dp
    if (state%n_occ_alpha > 0_i32) then
      call dgemm('N', 'T', int(nao), int(nao), int(state%n_occ_alpha), 1.0_dp, &
                 state%c_occ_alpha, int(nao), state%c_occ_alpha, int(nao), 0.0_dp, dm_chk, int(nao))
    end if
    err_a = maxval(abs(dm_chk - state%dm_alpha))
    ok_a  = (err_a < DM_MATCH_TOL)

    if (state%is_restricted) then
      ok_b = ok_a
    else
      dm_chk = 0.0_dp
      if (state%n_occ_beta > 0_i32) then
        call dgemm('N', 'T', int(nao), int(nao), int(state%n_occ_beta), 1.0_dp, &
                   state%c_occ_beta, int(nao), state%c_occ_beta, int(nao), 0.0_dp, dm_chk, int(nao))
      end if
      err_b = maxval(abs(dm_chk - state%dm_beta))
      ok_b  = (err_b < DM_MATCH_TOL)
    end if
    deallocate(dm_chk)

    state%mo_matches_dm = (ok_a .and. ok_b)
  end subroutine state_cache_occ_mos

end module librsbint_orbitals
