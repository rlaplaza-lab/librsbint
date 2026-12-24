module librsbint_orbitals
  use librsbint_kinds,  only: dp, i32
  use librsbint_errors, only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC, &
                              LIBRSBINT_ERR_UNSUPPORTED, LIBRSBINT_ERR_INVARIANT
  implicit none
  private

  type, public :: electronic_state_t
    integer(i32) :: nao           = 0_i32
    integer(i32) :: nmo           = 0_i32
    real(dp)     :: n_alpha       = 0.0_dp
    real(dp)     :: n_beta        = 0.0_dp
    logical      :: is_restricted = .true.
    logical      :: is_complex    = .false.
    logical      :: has_mo        = .false.
    character(len=64) :: method        = "unknown"
    character(len=64) :: functional_id = ""
    real(dp), allocatable :: overlap(:,:)       ! (nao, nao)
    real(dp), allocatable :: dm_alpha(:,:)      ! (nao, nao)
    real(dp), allocatable :: dm_beta(:,:)       ! (nao, nao)
    real(dp), allocatable :: mo_coeff_alpha(:,:)! (nao, nmo)
    real(dp), allocatable :: mo_coeff_beta(:,:) ! (nao, nmo)
    real(dp), allocatable :: mo_occ_alpha(:)    ! (nmo)
    real(dp), allocatable :: mo_occ_beta(:)     ! (nmo)
  end type electronic_state_t

  interface
    subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
      import :: dp
      character(len=1), intent(in) :: transa, transb
      integer, intent(in) :: m, n, k, lda, ldb, ldc
      real(dp), intent(in) :: alpha, beta
      real(dp), intent(in) :: a(lda, *), b(ldb, *)
      real(dp), intent(inout) :: c(ldc, *)
    end subroutine dgemm
  end interface

  public :: state_build, eval_mo_batch

contains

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

    real(dp) :: tol, asym_s, asym_a, asym_b, tr_a, tr_b, err_ortho
    real(dp), allocatable :: sc(:,:), ctsc(:,:)
    integer(i32) :: i, j, nmo, istat

    if (is_complex) then
      call err%set(LIBRSBINT_ERR_UNSUPPORTED, "Complex electronic states are not supported in v1")
      return
    end if
    if (nao <= 0_i32 .or. n_alpha < 0.0_dp .or. n_beta < 0.0_dp) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid nao or negative spin electron count")
      return
    end if

    tol = 1.0e-7_dp
    if (present(tol_norm)) tol = tol_norm

    ! Symmetry / Hermiticity checks
    asym_s = maxval(abs(overlap  - transpose(overlap)))
    asym_a = maxval(abs(dm_alpha - transpose(dm_alpha)))
    asym_b = maxval(abs(dm_beta  - transpose(dm_beta)))
    if (asym_s > 1.0e-8_dp .or. asym_a > 1.0e-8_dp .or. asym_b > 1.0e-8_dp) then
      call err%set(LIBRSBINT_ERR_INVARIANT, "Overlap or density matrix is not symmetric within 1e-8")
      return
    end if

    ! Trace normalization Tr(D_sigma * S) = N_sigma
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

    ! Symmetrize exactly to avoid tiny floating-point asymmetries
    state%overlap  = 0.5_dp * (overlap  + transpose(overlap))
    state%dm_alpha = 0.5_dp * (dm_alpha + transpose(dm_alpha))
    state%dm_beta  = 0.5_dp * (dm_beta  + transpose(dm_beta))

    if (present(mo_coeff_alpha) .and. present(mo_occ_alpha)) then
      nmo = size(mo_coeff_alpha, 2, kind=i32)
      if (size(mo_coeff_alpha, 1) /= nao .or. size(mo_occ_alpha) /= nmo) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "MO alpha coefficient/occupation shape mismatch")
        return
      end if

      ! Verify C^T S C = I
      allocate(sc(nao, nmo), ctsc(nmo, nmo), stat=istat)
      if (istat /= 0) then
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate MO orthonormality workspace")
        return
      end if
      sc   = matmul(state%overlap, mo_coeff_alpha)
      ctsc = matmul(transpose(mo_coeff_alpha), sc)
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
        call err%set(LIBRSBINT_ERR_INVARIANT, "MO alpha orthonormality C^T S C = I failed")
        return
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
        if (size(mo_coeff_beta, 1) /= nao .or. size(mo_coeff_beta, 2) /= nmo .or. size(mo_occ_beta) /= nmo) then
          call err%set(LIBRSBINT_ERR_INVALID_ARG, "MO beta coefficient/occupation shape mismatch")
          return
        end if
        state%mo_coeff_beta = mo_coeff_beta
        state%mo_occ_beta   = mo_occ_beta
      else
        state%mo_coeff_beta = mo_coeff_alpha
        state%mo_occ_beta   = mo_occ_alpha
      end if
    end if

    call err%clear()
  end subroutine state_build

  ! Evaluate MO values at batch of points: mo_val(nmo, npts) = C^T * ao_val(nao, npts)
  subroutine eval_mo_batch(state, ao_val, spin, mo_val)
    type(electronic_state_t), intent(in) :: state
    real(dp), intent(in)  :: ao_val(:,:)
    integer(i32), intent(in) :: spin   ! 1=alpha, 2=beta
    real(dp), intent(out) :: mo_val(:,:)
    integer :: m, n, k

    m = int(state%nmo)
    n = size(ao_val, 2)
    k = int(state%nao)
    if (m <= 0 .or. n <= 0) return

    if (spin == 1_i32 .or. state%is_restricted) then
      call dgemm('T', 'N', m, n, k, 1.0_dp, state%mo_coeff_alpha, k, ao_val, k, 0.0_dp, mo_val, m)
    else
      call dgemm('T', 'N', m, n, k, 1.0_dp, state%mo_coeff_beta,  k, ao_val, k, 0.0_dp, mo_val, m)
    end if
  end subroutine eval_mo_batch

end module librsbint_orbitals
