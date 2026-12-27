module librsbint_elf
  use librsbint_kinds,     only: dp, i32, i64
  use librsbint_constants, only: CF_SPIN_UEG
  use librsbint_basis,     only: gaussian_basis_t
  use librsbint_orbitals,  only: electronic_state_t
  use librsbint_density,   only: eval_density_batch, T3_MAP
  implicit none
  private

  real(dp), parameter, public :: ELF_DEFAULT_RHO_MIN = 1.0e-12_dp
  real(dp), parameter, public :: ELF_DEFAULT_REG_EPS = 0.0_dp
  real(dp), parameter, public :: ELF_DEFAULT_FD_STEP = 1.0e-5_dp
  real(dp), parameter         :: CHI_OVERFLOW_CAP    = 1.0e150_dp

  integer(i32), parameter :: H_I(6) = [1, 1, 1, 2, 2, 3]
  integer(i32), parameter :: H_J(6) = [1, 2, 3, 2, 3, 3]
  integer(i32), parameter :: H_MAP(3, 3) = reshape([1, 2, 3, 2, 4, 5, 3, 5, 6], [3, 3])

  public :: elf_from_spin_ingredients, eval_elf_batch, eval_elf_flow_batch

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

  ! Exact value, gradient, and Hessian of Pauli excess D_s and UEG reference D_s0
  pure subroutine spin_pauli_ueg_hess(rho, grad, hess, third, tau, gtau, htau, rho_cut, &
                                      d_s, d0_s, gd_s, gd0_s, hd_s, hd0_s)
    real(dp), intent(in)  :: rho, grad(3), hess(6), third(10), tau, gtau(3), htau(6), rho_cut
    real(dp), intent(out) :: d_s, d0_s, gd_s(3), gd0_s(3), hd_s(6), hd0_s(6)
    real(dp) :: g2, d_raw, hg(3), inv_r, inv_r2, inv_r3, r23, rm13, hw_c, hh_sum, tg_sum
    integer(i32) :: c, a, b, d

    d_s = 0.0_dp; d0_s = 0.0_dp; gd_s = 0.0_dp; gd0_s = 0.0_dp; hd_s = 0.0_dp; hd0_s = 0.0_dp
    if (rho < rho_cut) return

    inv_r  = 1.0_dp / rho
    inv_r2 = inv_r * inv_r
    inv_r3 = inv_r2 * inv_r
    g2     = grad(1)**2 + grad(2)**2 + grad(3)**2
    d_raw  = tau - 0.125_dp * g2 * inv_r

    r23   = rho**(2.0_dp / 3.0_dp)
    rm13  = r23 * inv_r
    d0_s  = CF_SPIN_UEG * rho * r23
    gd0_s = (5.0_dp / 3.0_dp) * CF_SPIN_UEG * r23 * grad
    do c = 1_i32, 6_i32
      a = H_I(c); b = H_J(c)
      hd0_s(c) = (5.0_dp / 3.0_dp) * CF_SPIN_UEG * r23 * hess(c) + &
                 (10.0_dp / 9.0_dp) * CF_SPIN_UEG * rm13 * grad(a) * grad(b)
    end do

    if (d_raw > 0.0_dp) then
      d_s   = d_raw
      hg(1) = hess(1) * grad(1) + hess(2) * grad(2) + hess(3) * grad(3)
      hg(2) = hess(2) * grad(1) + hess(4) * grad(2) + hess(5) * grad(3)
      hg(3) = hess(3) * grad(1) + hess(5) * grad(2) + hess(6) * grad(3)
      gd_s  = gtau - 0.25_dp * inv_r * hg + 0.125_dp * g2 * inv_r2 * grad

      do c = 1_i32, 6_i32
        a = H_I(c); b = H_J(c)
        hh_sum = 0.0_dp; tg_sum = 0.0_dp
        do d = 1_i32, 3_i32
          hh_sum = hh_sum + hess(H_MAP(a, d)) * hess(H_MAP(b, d))
          tg_sum = tg_sum + third(T3_MAP(a, b, d)) * grad(d)
        end do
        hw_c = 0.25_dp * inv_r * (hh_sum + tg_sum) - &
               0.25_dp * inv_r2 * (grad(b) * hg(a) + grad(a) * hg(b)) - &
               0.125_dp * g2 * inv_r2 * hess(c) + &
               0.25_dp * g2 * inv_r3 * grad(a) * grad(b)
        hd_s(c) = htau(c) - hw_c
      end do
    end if
  end subroutine spin_pauli_ueg_hess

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

  pure subroutine chi_and_grad_from_spin(rho_a, rho_b, grad_a, grad_b, hess_a, hess_b, &
                                         tau_a, tau_b, gtau_a, gtau_b, rho_min, reg_eps, &
                                         chi, gchi, masked)
    real(dp), intent(in)  :: rho_a, rho_b, grad_a(3), grad_b(3), hess_a(6), hess_b(6)
    real(dp), intent(in)  :: tau_a, tau_b, gtau_a(3), gtau_b(3), rho_min, reg_eps
    real(dp), intent(out) :: chi, gchi(3)
    logical,  intent(out) :: masked
    real(dp) :: d_a, d_b, d0_a, d0_b, d0_tot
    real(dp) :: gd_a(3), gd_b(3), gd0_a(3), gd0_b(3)

    chi = 0.0_dp; gchi = 0.0_dp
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
    chi  = (d_a + d_b + reg_eps) / d0_tot
    gchi = ((gd_a + gd_b) - chi * (gd0_a + gd0_b)) / d0_tot
  end subroutine chi_and_grad_from_spin

  pure subroutine chi_grad_hess_from_spin(rho_a, rho_b, grad_a, grad_b, hess_a, hess_b, &
                                          third_a, third_b, tau_a, tau_b, gtau_a, gtau_b, &
                                          htau_a, htau_b, rho_min, reg_eps, chi, gchi, hchi, masked)
    real(dp), intent(in)  :: rho_a, rho_b, grad_a(3), grad_b(3), hess_a(6), hess_b(6)
    real(dp), intent(in)  :: third_a(10), third_b(10), tau_a, tau_b, gtau_a(3), gtau_b(3)
    real(dp), intent(in)  :: htau_a(6), htau_b(6), rho_min, reg_eps
    real(dp), intent(out) :: chi, gchi(3), hchi(6)
    logical,  intent(out) :: masked
    real(dp) :: d_a, d_b, d0_a, d0_b, d0_tot
    real(dp) :: gd_a(3), gd_b(3), gd0_a(3), gd0_b(3), gd0_tot(3)
    real(dp) :: hd_a(6), hd_b(6), hd0_a(6), hd0_b(6), hd_tot(6), hd0_tot(6)
    integer(i32) :: c, a, b

    chi = 0.0_dp; gchi = 0.0_dp; hchi = 0.0_dp
    if (rho_a + rho_b < rho_min) then
      masked = .true.; return
    end if
    masked = .false.
    call spin_pauli_ueg_hess(rho_a, grad_a, hess_a, third_a, tau_a, gtau_a, htau_a, &
                             0.5_dp * rho_min, d_a, d0_a, gd_a, gd0_a, hd_a, hd0_a)
    call spin_pauli_ueg_hess(rho_b, grad_b, hess_b, third_b, tau_b, gtau_b, htau_b, &
                             0.5_dp * rho_min, d_b, d0_b, gd_b, gd0_b, hd_b, hd0_b)

    d0_tot = d0_a + d0_b
    if (d0_tot <= 0.0_dp) then
      masked = .true.; return
    end if
    gd0_tot = gd0_a + gd0_b
    hd_tot  = hd_a  + hd_b
    hd0_tot = hd0_a + hd0_b
    chi     = (d_a + d_b + reg_eps) / d0_tot
    gchi    = ((gd_a + gd_b) - chi * gd0_tot) / d0_tot
    do c = 1_i32, 6_i32
      a = H_I(c); b = H_J(c)
      hchi(c) = (hd_tot(c) - chi * hd0_tot(c) - gchi(a) * gd0_tot(b) - gchi(b) * gd0_tot(a)) / d0_tot
    end do
  end subroutine chi_grad_hess_from_spin

  ! Evaluate physical ELF eta = 1/(1+chi^2) with exact analytic gradient AND exact analytic Hessian.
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

    real(dp) :: rmin, reps, chi, gchi(3), hchi(6), denom, d1, d2
    integer(i32) :: npts, q, c
    integer(i64) :: masked_cnt
    real(dp), allocatable :: ra(:), rb(:), ga(:,:), gb(:,:), ta(:), tb(:)
    real(dp), allocatable :: ha(:,:), hb(:,:), gta(:,:), gtb(:,:)
    real(dp), allocatable :: t3a(:,:), t3b(:,:), hta(:,:), htb(:,:)
    logical :: need_grad, need_hess, mflag

    npts = size(pts, 2, kind=i32)
    if (npts <= 0_i32) then
      if (present(n_masked)) n_masked = 0_i64
      return
    end if

    rmin = ELF_DEFAULT_RHO_MIN; if (present(rho_min)) rmin = rho_min
    reps = ELF_DEFAULT_REG_EPS; if (present(reg_eps)) reps = reg_eps
    if (present(fd_step)) continue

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
        call chi_and_grad_from_spin(ra(q), rb(q), ga(:, q), gb(:, q), ha(:, q), hb(:, q), &
                                    ta(q), tb(q), gta(:, q), gtb(:, q), rmin, reps, chi, gchi, mflag)
        if (mflag .or. chi > CHI_OVERFLOW_CAP) then
          if (mflag) masked_cnt = masked_cnt + 1_i64
          elf_val(q) = 0.0_dp
          elf_grad(:, q) = 0.0_dp
        else
          denom = 1.0_dp + chi * chi
          elf_val(q) = 1.0_dp / denom
          elf_grad(:, q) = (-2.0_dp * chi / (denom * denom)) * gchi
        end if
      end do
      if (present(n_masked)) n_masked = masked_cnt
      deallocate(ra, rb, ga, gb, ta, tb, ha, hb, gta, gtb)
      return
    end if

    ! Exact analytic Hessian (zero finite differences!)
    allocate(ra(npts), rb(npts), ga(3, npts), gb(3, npts), ta(npts), tb(npts), &
             ha(6, npts), hb(6, npts), gta(3, npts), gtb(3, npts), &
             t3a(10, npts), t3b(10, npts), hta(6, npts), htb(6, npts))
    call eval_density_batch(basis, state, pts, ra, rb, grad_a=ga, grad_b=gb, &
                            tau_a=ta, tau_b=tb, hess_a=ha, hess_b=hb, &
                            grad_tau_a=gta, grad_tau_b=gtb, &
                            third_a=t3a, third_b=t3b, hess_tau_a=hta, hess_tau_b=htb)
    masked_cnt = 0_i64
    do q = 1_i32, npts
      call chi_grad_hess_from_spin(ra(q), rb(q), ga(:, q), gb(:, q), ha(:, q), hb(:, q), &
                                   t3a(:, q), t3b(:, q), ta(q), tb(q), gta(:, q), gtb(:, q), &
                                   hta(:, q), htb(:, q), rmin, reps, chi, gchi, hchi, mflag)
      if (mflag .or. chi > CHI_OVERFLOW_CAP) then
        if (mflag) masked_cnt = masked_cnt + 1_i64
        elf_val(q) = 0.0_dp
        if (need_grad) elf_grad(:, q) = 0.0_dp
        elf_hess(:, q) = 0.0_dp
      else
        denom = 1.0_dp + chi * chi
        d1 = -2.0_dp * chi / (denom * denom)
        d2 = (6.0_dp * chi * chi - 2.0_dp) / (denom * denom * denom)
        elf_val(q) = 1.0_dp / denom
        if (need_grad) elf_grad(:, q) = d1 * gchi
        do c = 1_i32, 6_i32
          elf_hess(c, q) = d1 * hchi(c) + d2 * gchi(H_I(c)) * gchi(H_J(c))
        end do
      end if
    end do
    if (present(n_masked)) n_masked = masked_cnt
    deallocate(ra, rb, ga, gb, ta, tb, ha, hb, gta, gtb, t3a, t3b, hta, htb)
  end subroutine eval_elf_batch

  ! Monotone ELF flow potential F_tilde = -asinh(chi), which has the EXACT same basins
  ! and critical points as eta = 1/(1+chi^2) while removing the flat-plateau singularity at chi -> 0
  ! and overflow at chi -> infinity. Also optionally returns physical eta_val.
  subroutine eval_elf_flow_batch(basis, state, pts, flow_val, flow_grad, flow_hess, &
                                 eta_val, rho_min, reg_eps)
    type(gaussian_basis_t),   intent(in) :: basis
    type(electronic_state_t), intent(in) :: state
    real(dp), intent(in)  :: pts(:,:)
    real(dp), intent(out) :: flow_val(:)
    real(dp), intent(out), optional :: flow_grad(:,:)
    real(dp), intent(out), optional :: flow_hess(:,:)
    real(dp), intent(out), optional :: eta_val(:)
    real(dp), intent(in),  optional :: rho_min, reg_eps

    real(dp) :: rmin, reps, chi, gchi(3), hchi(6), s_rad, s1, s2, d_a, d_b, d0_a, d0_b, d0_tot
    integer(i32) :: npts, q, c
    real(dp), allocatable :: ra(:), rb(:), ga(:,:), gb(:,:), ta(:), tb(:)
    real(dp), allocatable :: ha(:,:), hb(:,:), gta(:,:), gtb(:,:)
    real(dp), allocatable :: t3a(:,:), t3b(:,:), hta(:,:), htb(:,:)
    logical :: need_grad, need_hess, mflag

    npts = size(pts, 2, kind=i32)
    if (npts <= 0_i32) return
    rmin = ELF_DEFAULT_RHO_MIN; if (present(rho_min)) rmin = rho_min
    reps = ELF_DEFAULT_REG_EPS; if (present(reg_eps)) reps = reg_eps
    need_grad = present(flow_grad)
    need_hess = present(flow_hess)

    if (.not. need_grad .and. .not. need_hess) then
      allocate(ra(npts), rb(npts), ga(3, npts), gb(3, npts), ta(npts), tb(npts))
      call eval_density_batch(basis, state, pts, ra, rb, grad_a=ga, grad_b=gb, tau_a=ta, tau_b=tb)
      do q = 1_i32, npts
        if (ra(q) + rb(q) < rmin) then
          flow_val(q) = -100.0_dp
          if (present(eta_val)) eta_val(q) = 0.0_dp
        else
          call spin_pauli_ueg(ra(q), ga(:, q), ta(q), 0.5_dp * rmin, d_a, d0_a)
          call spin_pauli_ueg(rb(q), gb(:, q), tb(q), 0.5_dp * rmin, d_b, d0_b)
          d0_tot = d0_a + d0_b
          if (d0_tot <= 0.0_dp) then
            flow_val(q) = -100.0_dp
            if (present(eta_val)) eta_val(q) = 0.0_dp
          else
            chi = min(CHI_OVERFLOW_CAP, (d_a + d_b + reps) / d0_tot)
            flow_val(q) = -asinh(chi)
            if (present(eta_val)) eta_val(q) = merge(0.0_dp, 1.0_dp / (1.0_dp + chi * chi), chi >= CHI_OVERFLOW_CAP)
          end if
        end if
      end do
      deallocate(ra, rb, ga, gb, ta, tb)
      return
    end if

    if (.not. need_hess) then
      allocate(ra(npts), rb(npts), ga(3, npts), gb(3, npts), ta(npts), tb(npts), &
               ha(6, npts), hb(6, npts), gta(3, npts), gtb(3, npts))
      call eval_density_batch(basis, state, pts, ra, rb, grad_a=ga, grad_b=gb, &
                              tau_a=ta, tau_b=tb, hess_a=ha, hess_b=hb, &
                              grad_tau_a=gta, grad_tau_b=gtb)
      do q = 1_i32, npts
        call chi_and_grad_from_spin(ra(q), rb(q), ga(:, q), gb(:, q), ha(:, q), hb(:, q), &
                                    ta(q), tb(q), gta(:, q), gtb(:, q), rmin, reps, chi, gchi, mflag)
        if (mflag .or. chi > CHI_OVERFLOW_CAP) then
          flow_val(q) = -100.0_dp
          flow_grad(:, q) = 0.0_dp
          if (present(eta_val)) eta_val(q) = 0.0_dp
        else
          s_rad = hypot(1.0_dp, chi)
          flow_val(q) = -asinh(chi)
          flow_grad(:, q) = (-1.0_dp / s_rad) * gchi
          if (present(eta_val)) eta_val(q) = 1.0_dp / (1.0_dp + chi * chi)
        end if
      end do
      deallocate(ra, rb, ga, gb, ta, tb, ha, hb, gta, gtb)
      return
    end if

    allocate(ra(npts), rb(npts), ga(3, npts), gb(3, npts), ta(npts), tb(npts), &
             ha(6, npts), hb(6, npts), gta(3, npts), gtb(3, npts), &
             t3a(10, npts), t3b(10, npts), hta(6, npts), htb(6, npts))
    call eval_density_batch(basis, state, pts, ra, rb, grad_a=ga, grad_b=gb, &
                            tau_a=ta, tau_b=tb, hess_a=ha, hess_b=hb, &
                            grad_tau_a=gta, grad_tau_b=gtb, &
                            third_a=t3a, third_b=t3b, hess_tau_a=hta, hess_tau_b=htb)
    do q = 1_i32, npts
      call chi_grad_hess_from_spin(ra(q), rb(q), ga(:, q), gb(:, q), ha(:, q), hb(:, q), &
                                   t3a(:, q), t3b(:, q), ta(q), tb(q), gta(:, q), gtb(:, q), &
                                   hta(:, q), htb(:, q), rmin, reps, chi, gchi, hchi, mflag)
      if (mflag .or. chi > CHI_OVERFLOW_CAP) then
        flow_val(q) = -100.0_dp
        if (need_grad) flow_grad(:, q) = 0.0_dp
        flow_hess(:, q) = 0.0_dp
        if (present(eta_val)) eta_val(q) = 0.0_dp
      else
        s_rad = hypot(1.0_dp, chi)
        s1    = -1.0_dp / s_rad
        s2    = chi / (s_rad * s_rad * s_rad)
        flow_val(q) = -asinh(chi)
        if (need_grad) flow_grad(:, q) = s1 * gchi
        do c = 1_i32, 6_i32
          flow_hess(c, q) = s1 * hchi(c) + s2 * gchi(H_I(c)) * gchi(H_J(c))
        end do
        if (present(eta_val)) eta_val(q) = 1.0_dp / (1.0_dp + chi * chi)
      end if
    end do
    deallocate(ra, rb, ga, gb, ta, tb, ha, hb, gta, gtb, t3a, t3b, hta, htb)
  end subroutine eval_elf_flow_batch

end module librsbint_elf
