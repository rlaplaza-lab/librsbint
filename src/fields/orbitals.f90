module librsbint_orbitals
  use librsbint_kinds,         only: dp, i32
  use librsbint_errors,        only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC, &
                                     LIBRSBINT_ERR_UNSUPPORTED, LIBRSBINT_ERR_INVARIANT
  use librsbint_utils,         only: dgemm, zgemm
  use librsbint_lattice,       only: lattice_t
  use librsbint_periodic_grid, only: periodic_grid_t
  implicit none
  private

  integer(i32), parameter, public :: REPR_GTO  = 1_i32
  integer(i32), parameter, public :: REPR_GRID = 2_i32

  real(dp), parameter :: SYMMETRY_TOL  = 1.0e-8_dp
  real(dp), parameter :: DEFAULT_TOL   = 1.0e-7_dp
  real(dp), parameter :: OCC_ZERO_TOL  = 1.0e-12_dp
  real(dp), parameter :: DM_MATCH_TOL  = 1.0e-8_dp

  type, public :: electronic_state_t
    integer(i32) :: repr_kind     = REPR_GTO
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
    ! Periodic Bloch k-point GTO state (nk > 0 => periodic k-mesh)
    logical      :: is_periodic_k = .false.
    integer(i32) :: nk            = 0_i32
    real(dp),    allocatable :: kpts_cart(:,:)        ! (3, nk) bohr^-1
    real(dp),    allocatable :: k_weights(:)          ! (nk) sum = 1
    complex(dp), allocatable :: overlap_k(:,:,:)      ! (nao, nao, nk)
    complex(dp), allocatable :: dm_k_alpha(:,:,:)     ! (nao, nao, nk)
    complex(dp), allocatable :: dm_k_beta(:,:,:)      ! (nao, nao, nk)
    complex(dp), allocatable :: mo_k_alpha(:,:,:)     ! (nao, nmo, nk)
    complex(dp), allocatable :: mo_k_beta(:,:,:)      ! (nao, nmo, nk)
    real(dp),    allocatable :: mo_occ_k_alpha(:,:)   ! (nmo, nk)
    real(dp),    allocatable :: mo_occ_k_beta(:,:)    ! (nmo, nk)
    ! O(1)-in-Nk real-space T-folded density matrices P(mu, nu; dT) for real BLAS-3 DGEMM density!
    integer(i32) :: dt_lim(3) = 0_i32
    integer(i32) :: n_dt      = 0_i32
    integer(i32), allocatable :: dt_map(:,:,:)        ! (-dt_lim(1):dt_lim(1), ...) -> slot in 1..n_dt
    real(dp),     allocatable :: dm_dt_alpha(:,:,:)   ! (nao, nao, n_dt)
    real(dp),     allocatable :: dm_dt_beta(:,:,:)    ! (nao, nao, n_dt)
    ! Periodic 3D grid / FFTed plane-wave representation (REPR_GRID)
    type(periodic_grid_t), pointer :: pgrid => null()
  end type electronic_state_t

  public :: state_build, state_build_bloch, state_build_from_grid
  public :: state_cache_occ_mos, state_build_realspace_dm_dt, check_mo_orthonormality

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

  ! Build a periodic k-point Bloch GTO state (audits Hermiticity, Tr(D(k)S(k)) = N_sigma, and C^H S C = I).
  subroutine state_build_bloch(nao, nk, kpts_cart, k_weights, overlap_k, dm_k_alpha, dm_k_beta, &
                               n_alpha, n_beta, is_restricted, state, err, &
                               nmo, mo_k_alpha, mo_occ_k_alpha, mo_k_beta, mo_occ_k_beta, tol_norm)
    integer(i32), intent(in) :: nao, nk
    real(dp),     intent(in) :: kpts_cart(3, nk), k_weights(nk), n_alpha, n_beta
    complex(dp),  intent(in) :: overlap_k(nao, nao, nk), dm_k_alpha(nao, nao, nk), dm_k_beta(nao, nao, nk)
    logical,      intent(in) :: is_restricted
    type(electronic_state_t), intent(out) :: state
    type(error_t),            intent(inout) :: err
    integer(i32), intent(in), optional :: nmo
    complex(dp),  intent(in), optional :: mo_k_alpha(:,:,:), mo_k_beta(:,:,:)
    real(dp),     intent(in), optional :: mo_occ_k_alpha(:,:), mo_occ_k_beta(:,:)
    real(dp),     intent(in), optional :: tol_norm

    real(dp) :: tol, tr_a, tr_b, wsum, err_o
    integer(i32) :: ik, i, j, nm, istat
    complex(dp), allocatable :: sc(:,:), chsc(:,:)

    if (nao <= 0_i32 .or. nk <= 0_i32 .or. n_alpha < 0.0_dp .or. n_beta < 0.0_dp) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid nao, nk, or electron count in state_build_bloch")
      return
    end if
    tol = DEFAULT_TOL; if (present(tol_norm)) tol = tol_norm
    wsum = sum(k_weights)
    if (abs(wsum - 1.0_dp) > 1.0e-6_dp) then
      call err%set(LIBRSBINT_ERR_INVARIANT, "k_weights must sum to 1.0")
      return
    end if

    tr_a = 0.0_dp; tr_b = 0.0_dp
    do ik = 1_i32, nk
      ! Note: rho(r) = sum_k w_k sum_{mu,nu} D_{mu,nu}^k phi_mu^k (phi_nu^k)^* => N = sum_k w_k Tr(D^k S^{k,T})
      ! With S_{mu,nu}^k = <phi_mu^k | phi_nu^k> = int (phi_mu^k)^* phi_nu^k dr, Tr(D^k S^k) = sum_{mu,nu} D_{mu,nu} S_{nu,mu}
      tr_a = tr_a + k_weights(ik) * real(sum(dm_k_alpha(:, :, ik) * transpose(overlap_k(:, :, ik))), dp)
      tr_b = tr_b + k_weights(ik) * real(sum(dm_k_beta(:, :, ik)  * transpose(overlap_k(:, :, ik))), dp)
    end do
    if (abs(tr_a - n_alpha) > tol .or. abs(tr_b - n_beta) > tol) then
      call err%set(LIBRSBINT_ERR_INVARIANT, "Bloch density normalization sum_k w_k Tr(D_k S_k) = N_sigma failed")
      return
    end if

    state%repr_kind     = REPR_GTO
    state%nao           = nao
    state%nk            = nk
    state%n_alpha       = n_alpha
    state%n_beta        = n_beta
    state%is_restricted = is_restricted
    state%is_complex    = .true.
    state%is_periodic_k = .true.
    state%has_mo        = .false.
    state%nmo           = 0_i32

    allocate(state%kpts_cart(3, nk), state%k_weights(nk), &
             state%overlap_k(nao, nao, nk), state%dm_k_alpha(nao, nao, nk), &
             state%dm_k_beta(nao, nao, nk), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate Bloch state arrays")
      return
    end if
    state%kpts_cart = kpts_cart
    state%k_weights = k_weights
    do ik = 1_i32, nk
      state%overlap_k(:, :, ik)  = 0.5_dp * (overlap_k(:, :, ik)  + conjg(transpose(overlap_k(:, :, ik))))
      state%dm_k_alpha(:, :, ik) = 0.5_dp * (dm_k_alpha(:, :, ik) + conjg(transpose(dm_k_alpha(:, :, ik))))
      state%dm_k_beta(:, :, ik)  = 0.5_dp * (dm_k_beta(:, :, ik)  + conjg(transpose(dm_k_beta(:, :, ik))))
    end do

    if (present(nmo) .and. present(mo_k_alpha) .and. present(mo_occ_k_alpha)) then
      nm = nmo
      if (nm <= 0_i32) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "nmo must be positive")
        return
      end if
      allocate(sc(nao, nm), chsc(nm, nm), stat=istat)
      if (istat /= 0) then
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate Bloch MO orthonormality workspace")
        return
      end if
      do ik = 1_i32, nk
        call zgemm('N', 'N', int(nao), int(nm), int(nao), (1.0_dp, 0.0_dp), &
                   state%overlap_k(:, :, ik), int(nao), mo_k_alpha(:, :, ik), int(nao), &
                   (0.0_dp, 0.0_dp), sc, int(nao))
        call zgemm('C', 'N', int(nm), int(nm), int(nao), (1.0_dp, 0.0_dp), &
                   mo_k_alpha(:, :, ik), int(nao), sc, int(nao), (0.0_dp, 0.0_dp), chsc, int(nm))
        err_o = 0.0_dp
        do j = 1_i32, nm
          do i = 1_i32, nm
            if (i == j) then
              err_o = max(err_o, abs(chsc(i, j) - (1.0_dp, 0.0_dp)))
            else
              err_o = max(err_o, abs(chsc(i, j)))
            end if
          end do
        end do
        if (err_o > tol) then
          deallocate(sc, chsc)
          call err%set(LIBRSBINT_ERR_INVARIANT, "Bloch alpha MO orthonormality C^H(k) S(k) C(k) = I failed")
          return
        end if
        if (.not. is_restricted .and. present(mo_k_beta) .and. present(mo_occ_k_beta)) then
          call zgemm('N', 'N', int(nao), int(nm), int(nao), (1.0_dp, 0.0_dp), &
                     state%overlap_k(:, :, ik), int(nao), mo_k_beta(:, :, ik), int(nao), &
                     (0.0_dp, 0.0_dp), sc, int(nao))
          call zgemm('C', 'N', int(nm), int(nm), int(nao), (1.0_dp, 0.0_dp), &
                     mo_k_beta(:, :, ik), int(nao), sc, int(nao), (0.0_dp, 0.0_dp), chsc, int(nm))
          err_o = 0.0_dp
          do j = 1_i32, nm
            do i = 1_i32, nm
              if (i == j) then
                err_o = max(err_o, abs(chsc(i, j) - (1.0_dp, 0.0_dp)))
              else
                err_o = max(err_o, abs(chsc(i, j)))
              end if
            end do
          end do
          if (err_o > tol) then
            deallocate(sc, chsc)
            call err%set(LIBRSBINT_ERR_INVARIANT, "Bloch beta MO orthonormality C^H(k) S(k) C(k) = I failed")
            return
          end if
        end if
      end do
      deallocate(sc, chsc)

      state%nmo    = nm
      state%has_mo = .true.
      allocate(state%mo_k_alpha(nao, nm, nk), state%mo_occ_k_alpha(nm, nk), &
               state%mo_k_beta(nao, nm, nk),  state%mo_occ_k_beta(nm, nk), stat=istat)
      if (istat /= 0) then
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate Bloch MO arrays")
        return
      end if
      state%mo_k_alpha     = mo_k_alpha(1:nao, 1:nm, 1:nk)
      state%mo_occ_k_alpha = mo_occ_k_alpha(1:nm, 1:nk)
      if (present(mo_k_beta) .and. present(mo_occ_k_beta)) then
        state%mo_k_beta     = mo_k_beta(1:nao, 1:nm, 1:nk)
        state%mo_occ_k_beta = mo_occ_k_beta(1:nm, 1:nk)
      else
        state%mo_k_beta     = state%mo_k_alpha
        state%mo_occ_k_beta = state%mo_occ_k_alpha
      end if
    end if
    call err%clear()
  end subroutine state_build_bloch

  ! Precompute O(1)-in-Nk real-space translation density matrices P(mu, nu; dT) = Re[sum_k w_k e^{i k.dT} D^k]:
  !   rho(r) = sum_{T1,T2} sum_{mu,nu} P(mu, nu; T1 - T2) chi_mu(r - R_mu - T1) chi_nu(r - R_nu - T2)
  ! Covers all differences dT = T1 - T2 from basis%trans_int(:, 1:n_trans).
  subroutine state_build_realspace_dm_dt(state, lat, n_trans, trans_int, err)
    type(electronic_state_t), intent(inout) :: state
    type(lattice_t),          intent(in)    :: lat
    integer(i32),             intent(in)    :: n_trans, trans_int(3, n_trans)
    type(error_t),            intent(inout) :: err

    integer(i32) :: tlim(3), i1, i2, dx, dy, dz, ndt, ik, slot, istat
    integer(i32), allocatable :: dt_list(:,:)
    real(dp) :: t_cart(3), kd
    complex(dp) :: ph

    if (.not. state%is_periodic_k .or. state%nk <= 0_i32 .or. n_trans <= 0_i32) then
      call err%clear(); return
    end if
    if (allocated(state%dt_map))      deallocate(state%dt_map)
    if (allocated(state%dm_dt_alpha)) deallocate(state%dm_dt_alpha)
    if (allocated(state%dm_dt_beta))  deallocate(state%dm_dt_beta)

    tlim(1) = 2_i32 * maxval(abs(trans_int(1, 1:n_trans)))
    tlim(2) = 2_i32 * maxval(abs(trans_int(2, 1:n_trans)))
    tlim(3) = 2_i32 * maxval(abs(trans_int(3, 1:n_trans)))
    state%dt_lim = tlim

    allocate(state%dt_map(-tlim(1):tlim(1), -tlim(2):tlim(2), -tlim(3):tlim(3)), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate real-space dT lookup map")
      return
    end if
    state%dt_map = 0_i32

    ndt = 0_i32
    do i1 = 1_i32, n_trans
      do i2 = 1_i32, n_trans
        dx = trans_int(1, i1) - trans_int(1, i2)
        dy = trans_int(2, i1) - trans_int(2, i2)
        dz = trans_int(3, i1) - trans_int(3, i2)
        if (state%dt_map(dx, dy, dz) == 0_i32) then
          ndt = ndt + 1_i32
          state%dt_map(dx, dy, dz) = ndt
        end if
      end do
    end do

    state%n_dt = ndt
    allocate(dt_list(3, ndt), state%dm_dt_alpha(state%nao, state%nao, ndt), &
             state%dm_dt_beta(state%nao, state%nao, ndt), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate real-space dm_dt arrays")
      return
    end if

    do dz = -tlim(3), tlim(3)
      do dy = -tlim(2), tlim(2)
        do dx = -tlim(1), tlim(1)
          slot = state%dt_map(dx, dy, dz)
          if (slot > 0_i32) dt_list(:, slot) = [dx, dy, dz]
        end do
      end do
    end do

    !$omp parallel do default(none) shared(ndt, dt_list, lat, state) &
    !$omp private(slot, t_cart, ik, kd, ph) schedule(static)
    do slot = 1_i32, ndt
      t_cart = real(dt_list(1, slot), dp)*lat%a(:,1) + &
               real(dt_list(2, slot), dp)*lat%a(:,2) + &
               real(dt_list(3, slot), dp)*lat%a(:,3)
      state%dm_dt_alpha(:, :, slot) = 0.0_dp
      if (.not. state%is_restricted) state%dm_dt_beta(:, :, slot) = 0.0_dp
      do ik = 1_i32, state%nk
        kd = dot_product(state%kpts_cart(:, ik), t_cart)
        ph = state%k_weights(ik) * cmplx(cos(kd), sin(kd), dp)
        state%dm_dt_alpha(:, :, slot) = state%dm_dt_alpha(:, :, slot) + &
                                        real(ph * state%dm_k_alpha(:, :, ik), dp)
        if (.not. state%is_restricted) then
          state%dm_dt_beta(:, :, slot) = state%dm_dt_beta(:, :, slot) + &
                                         real(ph * state%dm_k_beta(:, :, ik), dp)
        end if
      end do
      if (state%is_restricted) state%dm_dt_beta(:, :, slot) = state%dm_dt_alpha(:, :, slot)
    end do
    !$omp end parallel do

    deallocate(dt_list)
    call err%clear()
  end subroutine state_build_realspace_dm_dt

  ! Wrap a prefiltered periodic_grid_t (volumetric grid or FFTed plane-wave state) as an electronic_state_t.
  subroutine state_build_from_grid(pgrid, n_alpha, n_beta, state, err)
    type(periodic_grid_t), target, intent(in) :: pgrid
    real(dp), intent(in) :: n_alpha, n_beta
    type(electronic_state_t), intent(out) :: state
    type(error_t), intent(inout) :: err

    if (.not. pgrid%ready) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "periodic_grid_t is not initialized")
      return
    end if
    state%repr_kind     = REPR_GRID
    state%nao           = 0_i32
    state%nmo           = pgrid%nband_a
    state%nk            = pgrid%nk
    state%n_alpha       = n_alpha
    state%n_beta        = n_beta
    state%is_restricted = .not. pgrid%is_spin_polarized
    state%is_complex    = pgrid%has_bloch
    state%has_mo        = pgrid%has_bloch
    state%pgrid         => pgrid
    call err%clear()
  end subroutine state_build_from_grid

end module librsbint_orbitals
