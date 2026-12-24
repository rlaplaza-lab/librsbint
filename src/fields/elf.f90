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

  public :: elf_from_spin_ingredients, elf_and_grad_from_spin_ingredients, eval_elf_batch

contains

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

    real(dp) :: d_a, d_b, d0_a, d0_b, d_tot, d0_tot, chi, g2_a, g2_b

    if (rho_a + rho_b < rho_min) then
      elf_val = 0.0_dp
      masked  = .true.
      return
    end if
    masked = .false.

    if (rho_a >= rho_min * 0.5_dp) then
      g2_a = grad_a(1)**2 + grad_a(2)**2 + grad_a(3)**2
      d_a  = max(0.0_dp, tau_a - g2_a / (8.0_dp * rho_a))
      d0_a = CF_SPIN_UEG * (rho_a**(5.0_dp / 3.0_dp))
    else
      d_a  = 0.0_dp
      d0_a = 0.0_dp
    end if

    if (rho_b >= rho_min * 0.5_dp) then
      g2_b = grad_b(1)**2 + grad_b(2)**2 + grad_b(3)**2
      d_b  = max(0.0_dp, tau_b - g2_b / (8.0_dp * rho_b))
      d0_b = CF_SPIN_UEG * (rho_b**(5.0_dp / 3.0_dp))
    else
      d_b  = 0.0_dp
      d0_b = 0.0_dp
    end if

    d_tot  = d_a + d_b + reg_eps
    d0_tot = d0_a + d0_b
    if (d0_tot <= 0.0_dp) then
      elf_val = 0.0_dp
      masked  = .true.
      return
    end if

    chi = d_tot / d0_tot
    if (chi > 1.0e150_dp) then
      elf_val = 0.0_dp
    else
      elf_val = 1.0_dp / (1.0_dp + chi * chi)
    end if
  end subroutine elf_from_spin_ingredients

  ! Exact analytic ELF value AND gradient grad(ELF) from spin-resolved density, gradient,
  ! Hessian, tau, and grad(tau) — eliminates 7-point FD stencil and FD gradient noise.
  pure subroutine elf_and_grad_from_spin_ingredients(rho_a, rho_b, grad_a, grad_b, &
                                                     hess_a, hess_b, tau_a, tau_b, &
                                                     gtau_a, gtau_b, rho_min, reg_eps, &
                                                     elf_val, elf_grad, masked)
    real(dp), intent(in)  :: rho_a, rho_b, grad_a(3), grad_b(3), hess_a(6), hess_b(6)
    real(dp), intent(in)  :: tau_a, tau_b, gtau_a(3), gtau_b(3)
    real(dp), intent(in)  :: rho_min, reg_eps
    real(dp), intent(out) :: elf_val, elf_grad(3)
    logical,  intent(out) :: masked

    real(dp) :: d_a, d_b, d0_a, d0_b, d_tot, d0_tot, chi, denom, g2, d_raw, scale
    real(dp) :: gd_a(3), gd_b(3), gd0_a(3), gd0_b(3), gd_tot(3), gd0_tot(3), gchi(3), hg(3)

    elf_val  = 0.0_dp
    elf_grad = 0.0_dp

    if (rho_a + rho_b < rho_min) then
      masked = .true.
      return
    end if
    masked = .false.

    if (rho_a >= rho_min * 0.5_dp) then
      g2    = grad_a(1)**2 + grad_a(2)**2 + grad_a(3)**2
      d_raw = tau_a - g2 / (8.0_dp * rho_a)
      d0_a  = CF_SPIN_UEG * (rho_a**(5.0_dp / 3.0_dp))
      gd0_a = (5.0_dp / 3.0_dp) * CF_SPIN_UEG * (rho_a**(2.0_dp / 3.0_dp)) * grad_a
      if (d_raw > 0.0_dp) then
        d_a   = d_raw
        hg(1) = hess_a(1) * grad_a(1) + hess_a(2) * grad_a(2) + hess_a(3) * grad_a(3)
        hg(2) = hess_a(2) * grad_a(1) + hess_a(4) * grad_a(2) + hess_a(5) * grad_a(3)
        hg(3) = hess_a(3) * grad_a(1) + hess_a(5) * grad_a(2) + hess_a(6) * grad_a(3)
        gd_a  = gtau_a - hg / (4.0_dp * rho_a) + (g2 / (8.0_dp * rho_a * rho_a)) * grad_a
      else
        d_a  = 0.0_dp
        gd_a = 0.0_dp
      end if
    else
      d_a = 0.0_dp; d0_a = 0.0_dp; gd_a = 0.0_dp; gd0_a = 0.0_dp
    end if

    if (rho_b >= rho_min * 0.5_dp) then
      g2    = grad_b(1)**2 + grad_b(2)**2 + grad_b(3)**2
      d_raw = tau_b - g2 / (8.0_dp * rho_b)
      d0_b  = CF_SPIN_UEG * (rho_b**(5.0_dp / 3.0_dp))
      gd0_b = (5.0_dp / 3.0_dp) * CF_SPIN_UEG * (rho_b**(2.0_dp / 3.0_dp)) * grad_b
      if (d_raw > 0.0_dp) then
        d_b   = d_raw
        hg(1) = hess_b(1) * grad_b(1) + hess_b(2) * grad_b(2) + hess_b(3) * grad_b(3)
        hg(2) = hess_b(2) * grad_b(1) + hess_b(4) * grad_b(2) + hess_b(5) * grad_b(3)
        hg(3) = hess_b(3) * grad_b(1) + hess_b(5) * grad_b(2) + hess_b(6) * grad_b(3)
        gd_b  = gtau_b - hg / (4.0_dp * rho_b) + (g2 / (8.0_dp * rho_b * rho_b)) * grad_b
      else
        d_b  = 0.0_dp
        gd_b = 0.0_dp
      end if
    else
      d_b = 0.0_dp; d0_b = 0.0_dp; gd_b = 0.0_dp; gd0_b = 0.0_dp
    end if

    d_tot   = d_a + d_b + reg_eps
    d0_tot  = d0_a + d0_b
    gd_tot  = gd_a + gd_b
    gd0_tot = gd0_a + gd0_b

    if (d0_tot <= 0.0_dp) then
      masked = .true.
      return
    end if

    chi = d_tot / d0_tot
    if (chi > 1.0e150_dp) then
      elf_val  = 0.0_dp
      elf_grad = 0.0_dp
    else
      denom    = 1.0_dp + chi * chi
      elf_val  = 1.0_dp / denom
      gchi     = (gd_tot - chi * gd0_tot) / d0_tot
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

    real(dp) :: rmin, reps, h, inv2h
    integer(i32) :: npts, q, c, idx, ntot
    integer(i64) :: masked_cnt
    real(dp), allocatable :: spts(:,:), ra(:), rb(:), ga(:,:), gb(:,:), ta(:), tb(:)
    real(dp), allocatable :: ha(:,:), hb(:,:), gta(:,:), gtb(:,:), evals(:), egrads(:,:)
    real(dp) :: g_dummy(3), dgd(3, 3)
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

    ! Value only: single pass without AO Hessian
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

    ! Value + exact analytic gradient: single pass with zero FD stencil!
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

    ! Hessian requested (critical-point Newton steps only): 7-point central FD of exact analytic gradient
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
      g_dummy    = egrads(:, idx)
      if (need_grad) elf_grad(:, q) = g_dummy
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
