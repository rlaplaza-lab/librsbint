module librsbint_elf
  use librsbint_kinds,     only: dp, i32, i64
  use librsbint_constants, only: CF_SPIN_UEG
  use librsbint_basis,     only: gaussian_basis_t
  use librsbint_orbitals,  only: electronic_state_t
  use librsbint_density,   only: eval_density_batch
  implicit none
  private

  real(dp), parameter, public :: ELF_DEFAULT_RHO_MIN = 1.0e-12_dp
  real(dp), parameter, public :: ELF_DEFAULT_REG_EPS = 0.0_dp
  real(dp), parameter, public :: ELF_DEFAULT_FD_STEP = 1.0e-5_dp
  real(dp), parameter         :: CHI_OVERFLOW_CAP    = 1.0e150_dp

  public :: elf_from_spin_ingredients, eval_elf_batch

contains

  pure subroutine spin_pauli_ueg(rho, grad, tau, rho_cut, d_s, d0_s)
    real(dp), intent(in)  :: rho, grad(3), tau, rho_cut
    real(dp), intent(out) :: d_s, d0_s
    real(dp) :: g2
    if (rho >= rho_cut) then
      g2   = grad(1)**2 + grad(2)**2 + grad(3)**2
      d_s  = max(0.0_dp, tau - g2 / (8.0_dp * rho))
      d0_s = CF_SPIN_UEG * (rho**(5.0_dp / 3.0_dp))
    else
      d_s  = 0.0_dp
      d0_s = 0.0_dp
    end if
  end subroutine spin_pauli_ueg

  pure subroutine spin_pauli_ueg_grad(rho, grad, hess, tau, gtau, rho_cut, d_s, d0_s, gd_s, gd0_s)
    real(dp), intent(in)  :: rho, grad(3), hess(6), tau, gtau(3), rho_cut
    real(dp), intent(out) :: d_s, d0_s, gd_s(3), gd0_s(3)
    real(dp) :: g2, d_raw, hg(3)
    if (rho >= rho_cut) then
      g2    = grad(1)**2 + grad(2)**2 + grad(3)**2
      d_raw = tau - g2 / (8.0_dp * rho)
      d0_s  = CF_SPIN_UEG * (rho**(5.0_dp / 3.0_dp))
      gd0_s = (5.0_dp / 3.0_dp) * CF_SPIN_UEG * (rho**(2.0_dp / 3.0_dp)) * grad
      if (d_raw > 0.0_dp) then
        d_s   = d_raw
        hg(1) = hess(1) * grad(1) + hess(2) * grad(2) + hess(3) * grad(3)
        hg(2) = hess(2) * grad(1) + hess(4) * grad(2) + hess(5) * grad(3)
        hg(3) = hess(3) * grad(1) + hess(5) * grad(2) + hess(6) * grad(3)
        gd_s  = gtau - hg / (4.0_dp * rho) + (g2 / (8.0_dp * rho * rho)) * grad
      else
        d_s  = 0.0_dp
        gd_s = 0.0_dp
      end if
    else
      d_s = 0.0_dp; d0_s = 0.0_dp; gd_s = 0.0_dp; gd0_s = 0.0_dp
    end if
  end subroutine spin_pauli_ueg_grad

  ! Becke-Edgecombe / Savin ELF from spin-resolved ingredients (positive-definite tau_sigma):
  !   D_s  = tau_s - |grad rho_s|^2 / (8 * rho_s)
  !   D_s0 = (3/10) * (6*pi^2)^(2/3) * rho_s^(5/3)
  !   chi  = (D_a + D_b + reg_eps) / (D_a0 + D_b0)
  !   ELF  = 1 / (1 + chi^2)
  pure subroutine elf_from_spin_ingredients(rho_a, rho_b, grad_a, grad_b, tau_a, tau_b, &
                                            rho_min, reg_eps, elf_val, masked)
    real(dp), intent(in)  :: rho_a, rho_b, grad_a(3), grad_b(3), tau_a, tau_b
    real(dp), intent(in)  :: rho_min, reg_eps
    real(dp), intent(out) :: elf_val
    logical,  intent(out) :: masked
    real(dp) :: d_a, d_b, d0_a, d0_b, d0_tot, chi

    if (rho_a + rho_b < rho_min) then
      elf_val = 0.0_dp; masked = .true.; return
    end if
    masked = .false.
    call spin_pauli_ueg(rho_a, grad_a, tau_a, 0.5_dp * rho_min, d_a, d0_a)
    call spin_pauli_ueg(rho_b, grad_b, tau_b, 0.5_dp * rho_min, d_b, d0_b)

    d0_tot = d0_a + d0_b
    if (d0_tot <= 0.0_dp) then
      elf_val = 0.0_dp; masked = .true.; return
    end if
    chi = (d_a + d_b + reg_eps) / d0_tot
    elf_val = merge(0.0_dp, 1.0_dp / (1.0_dp + chi * chi), chi > CHI_OVERFLOW_CAP)
  end subroutine elf_from_spin_ingredients

  ! Exact analytic ELF value AND gradient grad(ELF) from spin-resolved density, gradient,
  ! Hessian, tau, and grad(tau) — eliminates 7-point FD stencil and FD gradient noise.
  pure subroutine elf_and_grad_from_spin_ingredients(rho_a, rho_b, grad_a, grad_b, &
                                                     hess_a, hess_b, tau_a, tau_b, &
                                                     gtau_a, gtau_b, rho_min, reg_eps, &
                                                     elf_val, elf_grad, masked)
    real(dp), intent(in)  :: rho_a, rho_b, grad_a(3), grad_b(3), hess_a(6), hess_b(6)
    real(dp), intent(in)  :: tau_a, tau_b, gtau_a(3), gtau_b(3), rho_min, reg_eps
    real(dp), intent(out) :: elf_val, elf_grad(3)
    logical,  intent(out) :: masked
    real(dp) :: d_a, d_b, d0_a, d0_b, d0_tot, chi, denom, scale
    real(dp) :: gd_a(3), gd_b(3), gd0_a(3), gd0_b(3), gchi(3)

    elf_val = 0.0_dp; elf_grad = 0.0_dp
    if (rho_a + rho_b < rho_min) then
      masked = .true.; return
    end if
    masked = .false.
    call spin_pauli_ueg_grad(rho_a, grad_a, hess_a, tau_a, gtau_a, 0.5_dp * rho_min, d_a, d0_a, gd_a, gd0_a)
    call spin_pauli_ueg_grad(rho_b, grad_b, hess_b, tau_b, gtau_b, 0.5_dp * rho_min, d_b, d0_b, gd_b, gd0_b)

    d0_tot = d0_a + d0_b
    if (d0_tot <= 0.0_dp) then
      masked = .true.; return
    end if
    chi = (d_a + d_b + reg_eps) / d0_tot
    if (chi <= CHI_OVERFLOW_CAP) then
      denom    = 1.0_dp + chi * chi
      elf_val  = 1.0_dp / denom
      gchi     = ((gd_a + gd_b) - chi * (gd0_a + gd0_b)) / d0_tot
      scale    = -2.0_dp * chi / (denom * denom)
      elf_grad = scale * gchi
    end if
  end subroutine elf_and_grad_from_spin_ingredients

  ! Evaluate ELF (exact analytic gradient; optional Hessian via 7-point central FD of analytic gradient)
  subroutine eval_elf_batch(basis, state, pts, elf_val, elf_grad, elf_hess, &
                            rho_min, reg_eps, fd_step, n_masked)
    type(gaussian_basis_t),   intent(in) :: basis
    type(electronic_state_t), intent(in) :: state
    real(dp), intent(in)  :: pts(:,:)
    real(dp), intent(out) :: elf_val(:)
    real(dp), intent(out), optional :: elf_grad(:,:)
    real(dp), intent(out), optional :: elf_hess(:,:)
    real(dp), intent(in),  optional :: rho_min, reg_eps, fd_step
    integer(i64), intent(out), optional :: n_masked

    real(dp) :: rmin, reps, h, inv2h, dgd(3, 3)
    integer(i32) :: npts, q, c, idx, ntot
    integer(i64) :: masked_cnt
    real(dp), allocatable :: spts(:,:), ra(:), rb(:), ga(:,:), gb(:,:), ta(:), tb(:)
    real(dp), allocatable :: ha(:,:), hb(:,:), gta(:,:), gtb(:,:), evals(:), egrads(:,:)
    logical :: need_grad, need_hess, mflag

    npts = size(pts, 2, kind=i32)
    if (npts <= 0_i32) then
      if (present(n_masked)) n_masked = 0_i64
      return
    end if

    rmin = ELF_DEFAULT_RHO_MIN; if (present(rho_min)) rmin = rho_min
    reps = ELF_DEFAULT_REG_EPS; if (present(reg_eps)) reps = reg_eps
    h    = ELF_DEFAULT_FD_STEP; if (present(fd_step)) h    = fd_step

    need_grad = present(elf_grad)
    need_hess = present(elf_hess)

    if (.not. need_grad .and. .not. need_hess) then
      allocate(ra(npts), rb(npts), ga(3, npts), gb(3, npts), ta(npts), tb(npts))
      call eval_density_batch(basis, state, pts, ra, rb, grad_a=ga, grad_b=gb, tau_a=ta, tau_b=tb)
      masked_cnt = 0_i64
      do q = 1_i32, npts
        call elf_from_spin_ingredients(ra(q), rb(q), ga(:, q), gb(:, q), ta(q), tb(q), &
                                       rmin, reps, elf_val(q), mflag)
        if (mflag) masked_cnt = masked_cnt + 1_i64
      end do
      if (present(n_masked)) n_masked = masked_cnt
      deallocate(ra, rb, ga, gb, ta, tb)
      return
    end if

    if (.not. need_hess) then
      allocate(ra(npts), rb(npts), ga(3, npts), gb(3, npts), ta(npts), tb(npts), &
               ha(6, npts), hb(6, npts), gta(3, npts), gtb(3, npts))
      call eval_density_batch(basis, state, pts, ra, rb, grad_a=ga, grad_b=gb, &
                              tau_a=ta, tau_b=tb, hess_a=ha, hess_b=hb, &
                              grad_tau_a=gta, grad_tau_b=gtb)
      masked_cnt = 0_i64
      do q = 1_i32, npts
        call elf_and_grad_from_spin_ingredients(ra(q), rb(q), ga(:, q), gb(:, q), &
                                                ha(:, q), hb(:, q), ta(q), tb(q), &
                                                gta(:, q), gtb(:, q), rmin, reps, &
                                                elf_val(q), elf_grad(:, q), mflag)
        if (mflag) masked_cnt = masked_cnt + 1_i64
      end do
      if (present(n_masked)) n_masked = masked_cnt
      deallocate(ra, rb, ga, gb, ta, tb, ha, hb, gta, gtb)
      return
    end if

    ! Hessian requested (critical-point Newton steps only): 7-point central FD of analytic gradient
    ntot = npts * 7_i32
    allocate(spts(3, ntot), ra(ntot), rb(ntot), ga(3, ntot), gb(3, ntot), &
             ta(ntot), tb(ntot), ha(6, ntot), hb(6, ntot), gta(3, ntot), gtb(3, ntot), &
             evals(ntot), egrads(3, ntot))

    do q = 1_i32, npts
      idx = (q - 1_i32) * 7_i32 + 1_i32
      spts(:, idx) = pts(:, q)
      do c = 1_i32, 3_i32
        spts(:, idx + 2*c - 1) = pts(:, q); spts(c, idx + 2*c - 1) = pts(c, q) + h
        spts(:, idx + 2*c)     = pts(:, q); spts(c, idx + 2*c)     = pts(c, q) - h
      end do
    end do

    call eval_density_batch(basis, state, spts, ra, rb, grad_a=ga, grad_b=gb, &
                            tau_a=ta, tau_b=tb, hess_a=ha, hess_b=hb, &
                            grad_tau_a=gta, grad_tau_b=gtb)

    masked_cnt = 0_i64
    do q = 1_i32, ntot
      call elf_and_grad_from_spin_ingredients(ra(q), rb(q), ga(:, q), gb(:, q), &
                                              ha(:, q), hb(:, q), ta(q), tb(q), &
                                              gta(:, q), gtb(:, q), rmin, reps, &
                                              evals(q), egrads(:, q), mflag)
      if (mod(q - 1_i32, 7_i32) == 0_i32 .and. mflag) masked_cnt = masked_cnt + 1_i64
    end do

    inv2h = 0.5_dp / h
    do q = 1_i32, npts
      idx = (q - 1_i32) * 7_i32 + 1_i32
      elf_val(q) = evals(idx)
      if (need_grad) elf_grad(:, q) = egrads(:, idx)
      do c = 1_i32, 3_i32
        dgd(:, c) = (egrads(:, idx + 2*c - 1) - egrads(:, idx + 2*c)) * inv2h
      end do
      elf_hess(1, q) = dgd(1, 1)
      elf_hess(2, q) = 0.5_dp * (dgd(1, 2) + dgd(2, 1))
      elf_hess(3, q) = 0.5_dp * (dgd(1, 3) + dgd(3, 1))
      elf_hess(4, q) = dgd(2, 2)
      elf_hess(5, q) = 0.5_dp * (dgd(2, 3) + dgd(3, 2))
      elf_hess(6, q) = dgd(3, 3)
    end do

    if (present(n_masked)) n_masked = masked_cnt
    deallocate(spts, ra, rb, ga, gb, ta, tb, ha, hb, gta, gtb, evals, egrads)
  end subroutine eval_elf_batch

end module librsbint_elf
