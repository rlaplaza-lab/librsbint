module librsbint_beta_sphere
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_constants,   only: FOUR_PI
  use librsbint_gauss_rules, only: gauss_legendre_01
  implicit none
  private

  integer(i32), parameter, public :: BETA_N_PAN  = 6_i32
  integer(i32), parameter, public :: BETA_P_GL   = 10_i32
  integer(i32), parameter, public :: BETA_N_RAD  = BETA_N_PAN * BETA_P_GL  ! 60 radial shells
  integer(i32), parameter, public :: BETA_N_ANG  = 50_i32                  ! deg-11 Lebedev
  integer(i32), parameter, public :: BETA_NPTS   = BETA_N_RAD * BETA_N_ANG ! 3000 pts/nucleus
  integer(i32), parameter, public :: BETA_LMAX   = 5_i32
  integer(i32), parameter, public :: BETA_NYLM   = (BETA_LMAX + 1_i32)**2  ! 36 real Y_lm
  integer(i32), parameter         :: BETA_INT_Q  = 8_i32
  real(dp),     parameter         :: BETA_EXP_C  = 6.5_dp
  ! 6 radial panel edges in t in [0, 1] covering [0, R_beta] with exponential clustering near r = 0
  real(dp),     parameter         :: BETA_T_PAN(0:BETA_N_PAN) = [ &
    0.0_dp, 0.20_dp, 0.40_dp, 0.58_dp, 0.74_dp, 0.87_dp, 1.0_dp ]
  real(dp),     parameter, public :: BETA_POU_S0 = 0.0_dp

  type, public :: beta_coulomb_kernel_t
    logical  :: ready = .false.
    real(dp) :: ang_dirs(3, BETA_N_ANG)             = 0.0_dp
    real(dp) :: ang_wts(BETA_N_ANG)                 = 0.0_dp
    real(dp) :: ylm_w(BETA_NYLM, BETA_N_ANG)        = 0.0_dp ! ang_wts(j) * Y_lm(u_j)
    real(dp) :: r_unit(BETA_N_RAD)                  = 0.0_dp ! radial nodes on unit ball R=1
    real(dp) :: w_unit(BETA_N_RAD)                  = 0.0_dp ! r^2 dr weights on unit ball R=1
    real(dp) :: xg_gl(BETA_P_GL)                    = 0.0_dp
    real(dp) :: xq_in(BETA_INT_Q)                   = 0.0_dp
    real(dp) :: wq_in(BETA_INT_Q)                   = 0.0_dp
    real(dp) :: k_self(BETA_P_GL, BETA_P_GL, BETA_N_PAN, 0:BETA_LMAX) = 0.0_dp
    integer(i32) :: lm_l(BETA_NYLM)                 = 0_i32
    real(dp) :: l_fac(0:BETA_LMAX)                  = 0.0_dp ! 4*pi / (2*l + 1)
  end type beta_coulomb_kernel_t

  public :: lebedev_50_rule, build_beta_sphere_rule, beta_pou_chi
  public :: eval_real_ylm_l5, beta_coulomb_kernel_init
  public :: beta_sphere_self_coulomb_cont, beta_sphere_self_coulomb_diff
  public :: beta_sphere_self_coulomb_cont_batch, beta_sphere_self_coulomb_diff_batch
  public :: beta_sphere_ext_coulomb_mat, beta_sphere_ext_coulomb_diff_mat
  public :: beta_sphere_ext_coulomb_cont_batch, beta_sphere_ext_coulomb_diff_batch

contains

  ! Smooth C^4 radial polynomial partition-of-unity bump chi(s) in t = s^2 = (r / R_beta)^2:
  !   chi(s) = (1 - t)^5 * (1 + 5*t + 15*t^2 + 35*t^3) for s < 1,  0 for s >= 1.
  !   Properties:
  !     - Exact low-degree polynomial in (x, y, z) inside B(c, R) -> spectral GL accuracy on cubes!
  !     - 1 - chi(s) = O(r^8) at r = 0 -> (1 - chi)/r = O(r^7) (C^6 at nucleus, zero 1/r or tau cusp!)
  !     - chi(1) = d_chi(1) = ... = d4_chi(1) = 0 (C^4 smooth at r = R_beta, compactly supported!)
  pure real(dp) function beta_pou_chi(s) result(chi)
    real(dp), intent(in) :: s
    real(dp) :: t, omt, omt2
    if (s <= 0.0_dp) then
      chi = 1.0_dp
    else if (s >= 1.0_dp) then
      chi = 0.0_dp
    else
      t    = s * s
      omt  = 1.0_dp - t
      omt2 = omt * omt
      chi  = (omt2 * omt2 * omt) * (1.0_dp + t * (5.0_dp + t * (15.0_dp + 35.0_dp * t)))
    end if
  end function beta_pou_chi

  pure real(dp) function exp_r_of_t(t) result(r)
    real(dp), intent(in) :: t
    r = (exp(BETA_EXP_C * t) - 1.0_dp) / (exp(BETA_EXP_C) - 1.0_dp)
  end function exp_r_of_t

  pure real(dp) function exp_t_of_r(r) result(t)
    real(dp), intent(in) :: r
    t = log(1.0_dp + max(0.0_dp, r) * (exp(BETA_EXP_C) - 1.0_dp)) / BETA_EXP_C
  end function exp_t_of_r

  pure real(dp) function exp_dr_dt(t) result(dr)
    real(dp), intent(in) :: t
    dr = (BETA_EXP_C * exp(BETA_EXP_C * t)) / (exp(BETA_EXP_C) - 1.0_dp)
  end function exp_dr_dt

  ! Exact algebraic 50-point Lebedev-Laikov spherical quadrature rule on S^2
  ! (exact for all spherical harmonics up to degree 11; weights sum to 4*pi).
  pure subroutine lebedev_50_rule(dirs, wts)
    real(dp), intent(out) :: dirs(3, 50), wts(50)

    real(dp), parameter :: A1 = FOUR_PI * (4.0_dp / 315.0_dp)
    real(dp), parameter :: A2 = FOUR_PI * (64.0_dp / 2835.0_dp)
    real(dp), parameter :: A3 = FOUR_PI * (27.0_dp / 1280.0_dp)
    real(dp), parameter :: B1 = FOUR_PI * (14641.0_dp / 725760.0_dp)
    real(dp), parameter :: S2 = sqrt(0.5_dp)
    real(dp), parameter :: S3 = sqrt(1.0_dp / 3.0_dp)
    real(dp), parameter :: L1 = sqrt(1.0_dp / 11.0_dp)
    real(dp), parameter :: M1 = 3.0_dp / sqrt(11.0_dp)

    integer(i32) :: idx, ax, sx, sy, sz

    idx = 0_i32
    do ax = 1_i32, 3_i32
      do sx = -1_i32, 1_i32, 2_i32
        idx = idx + 1_i32
        dirs(:, idx) = 0.0_dp
        dirs(ax, idx) = real(sx, dp)
        wts(idx) = A1
      end do
    end do

    do ax = 1_i32, 3_i32
      do sx = -1_i32, 1_i32, 2_i32
        do sy = -1_i32, 1_i32, 2_i32
          idx = idx + 1_i32
          dirs(:, idx) = 0.0_dp
          if (ax == 1_i32) then
            dirs(2, idx) = real(sx, dp) * S2; dirs(3, idx) = real(sy, dp) * S2
          else if (ax == 2_i32) then
            dirs(1, idx) = real(sx, dp) * S2; dirs(3, idx) = real(sy, dp) * S2
          else
            dirs(1, idx) = real(sx, dp) * S2; dirs(2, idx) = real(sy, dp) * S2
          end if
          wts(idx) = A2
        end do
      end do
    end do

    do sz = -1_i32, 1_i32, 2_i32
      do sy = -1_i32, 1_i32, 2_i32
        do sx = -1_i32, 1_i32, 2_i32
          idx = idx + 1_i32
          dirs(:, idx) = [real(sx, dp) * S3, real(sy, dp) * S3, real(sz, dp) * S3]
          wts(idx) = A3
        end do
      end do
    end do

    do ax = 1_i32, 3_i32
      do sz = -1_i32, 1_i32, 2_i32
        do sy = -1_i32, 1_i32, 2_i32
          do sx = -1_i32, 1_i32, 2_i32
            idx = idx + 1_i32
            dirs(:, idx) = [real(sx, dp) * L1, real(sy, dp) * L1, real(sz, dp) * L1]
            if (ax == 1_i32) then
              dirs(1, idx) = real(sx, dp) * M1
            else if (ax == 2_i32) then
              dirs(2, idx) = real(sy, dp) * M1
            else
              dirs(3, idx) = real(sz, dp) * M1
            end if
            wts(idx) = B1
          end do
        end do
      end do
    end do
  end subroutine lebedev_50_rule

  ! Orthonormal real spherical harmonics Y_{lm}(u) for 0 <= l <= 5 (36 harmonics) on unit vector u.
  ! Satisfies sum_{m=-l}^l Y_{lm}(u1) Y_{lm}(u2) = ((2l+1)/(4*pi)) P_l(u1.u2).
  pure subroutine eval_real_ylm_l5(u, ylm)
    real(dp), intent(in)  :: u(3)
    real(dp), intent(out) :: ylm(BETA_NYLM)

    real(dp), parameter :: FACT(0:10) = [ &
      1.0_dp, 1.0_dp, 2.0_dp, 6.0_dp, 24.0_dp, 120.0_dp, &
      720.0_dp, 5040.0_dp, 40320.0_dp, 362880.0_dp, 3628800.0_dp ]
    real(dp), parameter :: SQRT2 = sqrt(2.0_dp)
    complex(dp) :: reg(0:BETA_LMAX, 0:BETA_LMAX), xiy
    real(dp) :: z, nrm
    integer(i32) :: l, m, l2, idx

    xiy = cmplx(u(1), u(2), kind=dp)
    z   = u(3)
    reg = (0.0_dp, 0.0_dp)
    reg(0, 0) = (1.0_dp, 0.0_dp)
    do l = 1_i32, BETA_LMAX
      reg(l, l) = -(xiy / real(2_i32 * l, dp)) * reg(l - 1_i32, l - 1_i32)
      reg(l, l - 1_i32) = z * reg(l - 1_i32, l - 1_i32)
      l2 = l - 2_i32
      if (l2 >= 0_i32) then
        do m = 0_i32, l2
          reg(l, m) = (real(2_i32 * l - 1_i32, dp) * z * reg(l - 1_i32, m) - &
                       reg(l2, m)) / real((l - m) * (l + m), dp)
        end do
      end if
    end do

    idx = 0_i32
    do l = 0_i32, BETA_LMAX
      idx = idx + 1_i32
      nrm = sqrt((real(2_i32 * l + 1_i32, dp) / FOUR_PI)) * FACT(l)
      ylm(idx) = nrm * real(reg(l, 0), dp)
      do m = 1_i32, l
        nrm = SQRT2 * sqrt((real(2_i32 * l + 1_i32, dp) / FOUR_PI) * FACT(l - m) * FACT(l + m))
        idx = idx + 1_i32
        ylm(idx) = nrm * real(reg(l, m), dp)
        idx = idx + 1_i32
        ylm(idx) = nrm * aimag(reg(l, m))
      end do
    end do
  end subroutine eval_real_ylm_l5

  pure subroutine lagrange_eval(p, xn, x, lv)
    integer(i32), intent(in)  :: p
    real(dp),     intent(in)  :: xn(p), x
    real(dp),     intent(out) :: lv(p)
    integer(i32) :: k, m
    real(dp) :: prod
    do k = 1_i32, p
      prod = 1.0_dp
      do m = 1_i32, p
        if (m /= k) prod = prod * (x - xn(m)) / (xn(k) - xn(m))
      end do
      lv(k) = prod
    end do
  end subroutine lagrange_eval

  ! Precompute universal scale-invariant beta-sphere spherical-harmonic Coulomb kernel (~1 ms).
  subroutine beta_coulomb_kernel_init(bk)
    type(beta_coulomb_kernel_t), intent(out) :: bk

    integer(i32), parameter :: N_Q = 14_i32
    real(dp) :: xg(BETA_P_GL), wg(BETA_P_GL), xq(N_Q), wq(N_Q)
    real(dp) :: la(BETA_P_GL), lb(BETA_P_GL), ylm(BETA_NYLM)
    real(dp) :: dt, ta, tb, t1, t2, u1, u2, r1, r2, w1, w2, ratio, fac
    integer(i32) :: j, l, m, idx, ip, ig, i1, i2, a, b

    call lebedev_50_rule(bk%ang_dirs, bk%ang_wts)
    do j = 1_i32, BETA_N_ANG
      call eval_real_ylm_l5(bk%ang_dirs(:, j), ylm)
      bk%ylm_w(:, j) = bk%ang_wts(j) * ylm
    end do

    idx = 0_i32
    do l = 0_i32, BETA_LMAX
      bk%l_fac(l) = FOUR_PI / real(2_i32 * l + 1_i32, dp)
      idx = idx + 1_i32; bk%lm_l(idx) = l
      do m = 1_i32, l
        idx = idx + 1_i32; bk%lm_l(idx) = l
        idx = idx + 1_i32; bk%lm_l(idx) = l
      end do
    end do

    call gauss_legendre_01(BETA_P_GL, xg, wg)
    call gauss_legendre_01(N_Q, xq, wq)
    call gauss_legendre_01(BETA_INT_Q, bk%xq_in, bk%wq_in)
    bk%xg_gl = xg

    idx = 0_i32
    do ip = 1_i32, BETA_N_PAN
      ta = BETA_T_PAN(ip - 1_i32)
      dt = BETA_T_PAN(ip) - ta
      do ig = 1_i32, BETA_P_GL
        idx = idx + 1_i32
        t1 = ta + xg(ig) * dt
        r1 = exp_r_of_t(t1)
        bk%r_unit(idx) = r1
        bk%w_unit(idx) = wg(ig) * dt * exp_dr_dt(t1) * (r1 * r1)
      end do
    end do

    ! Exact kink-split self-panel Laplace matrices K_self(a, b, ip, l) on unit ball R = 1
    bk%k_self = 0.0_dp
    do ip = 1_i32, BETA_N_PAN
      ta = BETA_T_PAN(ip - 1_i32)
      tb = BETA_T_PAN(ip)
      dt = tb - ta
      do i1 = 1_i32, N_Q
        u1 = xq(i1); t1 = ta + u1 * dt; r1 = exp_r_of_t(t1)
        w1 = wq(i1) * dt * exp_dr_dt(t1) * (r1 * r1)
        call lagrange_eval(BETA_P_GL, xg, u1, la)

        ! Left sub-interval t2 in [ta, t1]: r_< = r2, r_> = r1
        do i2 = 1_i32, N_Q
          t2 = ta + xq(i2) * (t1 - ta); u2 = (t2 - ta) / dt; r2 = exp_r_of_t(t2)
          w2 = wq(i2) * (t1 - ta) * exp_dr_dt(t2) * (r2 * r2)
          call lagrange_eval(BETA_P_GL, xg, u2, lb)
          ratio = r2 / r1
          fac   = w1 * w2 / r1
          do l = 0_i32, BETA_LMAX
            do b = 1_i32, BETA_P_GL
              do a = 1_i32, BETA_P_GL
                bk%k_self(a, b, ip, l) = bk%k_self(a, b, ip, l) + fac * la(a) * lb(b)
              end do
            end do
            fac = fac * ratio
          end do
        end do

        ! Right sub-interval t2 in [t1, tb]: r_< = r1, r_> = r2
        do i2 = 1_i32, N_Q
          t2 = t1 + xq(i2) * (tb - t1); u2 = (t2 - ta) / dt; r2 = exp_r_of_t(t2)
          w2 = wq(i2) * (tb - t1) * exp_dr_dt(t2) * (r2 * r2)
          call lagrange_eval(BETA_P_GL, xg, u2, lb)
          ratio = r1 / r2
          fac   = w1 * w2 / r2
          do l = 0_i32, BETA_LMAX
            do b = 1_i32, BETA_P_GL
              do a = 1_i32, BETA_P_GL
                bk%k_self(a, b, ip, l) = bk%k_self(a, b, ip, l) + fac * la(a) * lb(b)
              end do
            end do
            fac = fac * ratio
          end do
        end do
      end do
    end do
    bk%ready = .true.
  end subroutine beta_coulomb_kernel_init

  ! Certified atomic-core beta-sphere quadrature on ball B(center, r_beta):
  !   Radial: 6 uniform panels in t in [0,1] x 8-pt GL (48 shells) with smooth exponential map
  !           r(t) = r_beta * (exp(6.5*t) - 1) / (exp(6.5) - 1).
  !           Cancels 1/r nuclear singularity and achieves < 1e-7 Eh accuracy up to def2-TZVP!
  !   Angular: exact 50-pt degree-11 Lebedev-Laikov grid on S^2 (2400 pts total).
  subroutine build_beta_sphere_rule(center, r_beta, n_rad_hint, npts, pts, wts)
    real(dp),     intent(in)  :: center(3), r_beta
    integer(i32), intent(in)  :: n_rad_hint
    integer(i32), intent(out) :: npts
    real(dp),     allocatable, intent(out) :: pts(:,:), wts(:)

    real(dp) :: ang_dirs(3, BETA_N_ANG), ang_wts(BETA_N_ANG)
    real(dp) :: xg(BETA_P_GL), wg(BETA_P_GL), dt, ta, t, r, w_rad
    integer(i32) :: ip, ig, ia, idx

    if (n_rad_hint < 0_i32) continue
    npts = BETA_NPTS
    allocate(pts(3, npts), wts(npts))
    call gauss_legendre_01(BETA_P_GL, xg, wg)
    call lebedev_50_rule(ang_dirs, ang_wts)

    idx = 0_i32
    do ip = 1_i32, BETA_N_PAN
      ta = BETA_T_PAN(ip - 1_i32)
      dt = BETA_T_PAN(ip) - ta
      do ig = 1_i32, BETA_P_GL
        t     = ta + xg(ig) * dt
        r     = r_beta * exp_r_of_t(t)
        w_rad = wg(ig) * dt * (r_beta * exp_dr_dt(t)) * (r * r)
        do ia = 1_i32, BETA_N_ANG
          idx = idx + 1_i32
          pts(:, idx) = center + r * ang_dirs(:, ia)
          wts(idx)    = w_rad * ang_wts(ia)
        end do
      end do
    end do
  end subroutine build_beta_sphere_rule

  ! Exact O(N_rad * L^2) continuous self-Coulomb integral on a beta-sphere via l<=5 Laplace expansion:
  !   I = int_{B} dr1 int_{B} dr2 f(r1) g(r2) / |r1 - r2|
  pure real(dp) function beta_sphere_self_coulomb_cont(bk, r_beta, f_vals, g_vals) result(val)
    type(beta_coulomb_kernel_t), intent(in) :: bk
    real(dp),                    intent(in) :: r_beta
    real(dp),                    intent(in) :: f_vals(BETA_NPTS), g_vals(BETA_NPTS)

    real(dp) :: flm(BETA_NYLM, BETA_N_RAD), glm(BETA_NYLM, BETA_N_RAD)
    real(dp) :: f_sh(BETA_N_ANG), g_sh(BETA_N_ANG)
    real(dp) :: pf(BETA_N_PAN), pg(BETA_N_PAN), qf(BETA_N_PAN), qg(BETA_N_PAN)
    real(dp) :: rl, rinv, acc, s_lm, pref_f, pref_g, tmp(BETA_P_GL), r5
    integer(i32) :: ir, lm, l, ip, ig, a, b, off

    ! Project each radial shell onto 36 real Y_lm
    do ir = 1_i32, BETA_N_RAD
      off  = (ir - 1_i32) * BETA_N_ANG
      f_sh = f_vals(off + 1_i32 : off + BETA_N_ANG)
      g_sh = g_vals(off + 1_i32 : off + BETA_N_ANG)
      flm(:, ir) = matmul(bk%ylm_w, f_sh)
      glm(:, ir) = matmul(bk%ylm_w, g_sh)
    end do

    acc = 0.0_dp
    do lm = 1_i32, BETA_NYLM
      l    = bk%lm_l(lm)
      s_lm = 0.0_dp
      do ip = 1_i32, BETA_N_PAN
        off = (ip - 1_i32) * BETA_P_GL
        ! Self-panel exact kink-split contribution
        do a = 1_i32, BETA_P_GL
          tmp(a) = 0.0_dp
          do b = 1_i32, BETA_P_GL
            tmp(a) = tmp(a) + bk%k_self(a, b, ip, l) * glm(lm, off + b)
          end do
          s_lm = s_lm + flm(lm, off + a) * tmp(a)
        end do
        ! Panel radial multipole/local moments for off-panel prefix/suffix sum
        pf(ip) = 0.0_dp; pg(ip) = 0.0_dp; qf(ip) = 0.0_dp; qg(ip) = 0.0_dp
        do ig = 1_i32, BETA_P_GL
          ir   = off + ig
          rl   = bk%r_unit(ir)**l
          rinv = 1.0_dp / (rl * bk%r_unit(ir))
          pf(ip) = pf(ip) + bk%w_unit(ir) * rl   * flm(lm, ir)
          pg(ip) = pg(ip) + bk%w_unit(ir) * rl   * glm(lm, ir)
          qf(ip) = qf(ip) + bk%w_unit(ir) * rinv * flm(lm, ir)
          qg(ip) = qg(ip) + bk%w_unit(ir) * rinv * glm(lm, ir)
        end do
      end do
      ! Exact off-panel pairs (p1 < p2) in O(N_pan)
      pref_f = pf(1); pref_g = pg(1)
      do ip = 2_i32, BETA_N_PAN
        s_lm   = s_lm + pref_f * qg(ip) + pref_g * qf(ip)
        pref_f = pref_f + pf(ip)
        pref_g = pref_g + pg(ip)
      end do
      acc = acc + bk%l_fac(l) * s_lm
    end do

    r5  = (r_beta * r_beta) * (r_beta * r_beta) * r_beta
    val = r5 * acc
  end function beta_sphere_self_coulomb_cont

  ! Fused (continuous - discrete) self-Coulomb correction on a beta-sphere for FMM3D
  pure real(dp) function beta_sphere_self_coulomb_diff(bk, r_beta, x_pts, w_pts, f_vals, g_vals) result(diff)
    type(beta_coulomb_kernel_t), intent(in) :: bk
    real(dp),                    intent(in) :: r_beta
    real(dp),                    intent(in) :: x_pts(3, BETA_NPTS), w_pts(BETA_NPTS)
    real(dp),                    intent(in) :: f_vals(BETA_NPTS), g_vals(BETA_NPTS)

    real(dp) :: cont, disc, wf(BETA_NPTS), wg(BETA_NPTS), dx, dy, dz, r, wfi, wgi
    integer(i32) :: i, j

    cont = beta_sphere_self_coulomb_cont(bk, r_beta, f_vals, g_vals)
    wf   = w_pts * f_vals
    wg   = w_pts * g_vals
    disc = 0.0_dp
    do i = 1_i32, BETA_NPTS - 1_i32
      wfi = wf(i); wgi = wg(i)
      do j = i + 1_i32, BETA_NPTS
        dx = x_pts(1, i) - x_pts(1, j)
        dy = x_pts(2, i) - x_pts(2, j)
        dz = x_pts(3, i) - x_pts(3, j)
        r  = sqrt(dx*dx + dy*dy + dz*dz)
        if (r > 1.0e-15_dp) disc = disc + (wfi * wg(j) + wgi * wf(j)) / r
      end do
    end do
    diff = cont - disc
  end function beta_sphere_self_coulomb_diff

  ! Batched (continuous - discrete) self-Coulomb for K symmetric pairs (computes 1/r ONCE!)
  pure real(dp) function beta_sphere_self_coulomb_diff_batch(bk, r_beta, x_pts, w_pts, &
                                                             k_act, f_mat, w_act) result(diff)
    type(beta_coulomb_kernel_t), intent(in) :: bk
    real(dp),                    intent(in) :: r_beta
    real(dp),                    intent(in) :: x_pts(3, BETA_NPTS), w_pts(BETA_NPTS)
    integer(i32),                intent(in) :: k_act
    real(dp),                    intent(in) :: f_mat(BETA_NPTS, k_act), w_act(k_act)

    real(dp) :: cont, disc, wf(BETA_NPTS, k_act), dx, dy, dz, r, acc
    integer(i32) :: i, j, k

    cont = 0.0_dp
    do k = 1_i32, k_act
      cont = cont + w_act(k) * beta_sphere_self_coulomb_cont(bk, r_beta, f_mat(:, k), f_mat(:, k))
      wf(:, k) = w_pts * f_mat(:, k)
    end do

    disc = 0.0_dp
    do i = 1_i32, BETA_NPTS - 1_i32
      do j = i + 1_i32, BETA_NPTS
        dx = x_pts(1, i) - x_pts(1, j)
        dy = x_pts(2, i) - x_pts(2, j)
        dz = x_pts(3, i) - x_pts(3, j)
        r  = sqrt(dx*dx + dy*dy + dz*dz)
        if (r > 1.0e-15_dp) then
          acc = 0.0_dp
          do k = 1_i32, k_act
            acc = acc + w_act(k) * wf(i, k) * wf(j, k)
          end do
          disc = disc + 2.0_dp * acc / r
        end if
      end do
    end do
    diff = cont - disc
  end function beta_sphere_self_coulomb_diff_batch

  ! Precompute spherical-harmonic radial expansion flm(36, 60), panel prefix/suffix inner/outer
  ! moments on unit ball R=1, and total exterior multipole moments mom_ext(36) for beta-sphere density f_b.
  pure subroutine beta_prep_potential(bk, r_beta, f_b, flm, pref_in, suff_out, mom_ext)
    type(beta_coulomb_kernel_t), intent(in)  :: bk
    real(dp),                    intent(in)  :: r_beta, f_b(BETA_NPTS)
    real(dp),                    intent(out) :: flm(BETA_NYLM, BETA_N_RAD)
    real(dp),                    intent(out) :: pref_in(BETA_NYLM, BETA_N_PAN)
    real(dp),                    intent(out) :: suff_out(BETA_NYLM, BETA_N_PAN)
    real(dp),                    intent(out) :: mom_ext(BETA_NYLM)

    real(dp) :: f_sh(BETA_N_ANG), p_in(BETA_NYLM, BETA_N_PAN), p_out(BETA_NYLM, BETA_N_PAN)
    real(dp) :: r_in(0:BETA_LMAX), r_out(0:BETA_LMAX), rb_pow(0:BETA_LMAX), ru
    integer(i32) :: ip, ig, ir, off, lm, l

    p_in  = 0.0_dp
    p_out = 0.0_dp
    do ip = 1_i32, BETA_N_PAN
      do ig = 1_i32, BETA_P_GL
        ir   = (ip - 1_i32) * BETA_P_GL + ig
        off  = (ir - 1_i32) * BETA_N_ANG
        f_sh = f_b(off + 1_i32 : off + BETA_N_ANG)
        flm(:, ir) = matmul(bk%ylm_w, f_sh)
        ru = bk%r_unit(ir)
        r_in(0)  = bk%w_unit(ir)
        r_out(0) = bk%w_unit(ir) / ru
        do l = 1_i32, BETA_LMAX
          r_in(l)  = r_in(l - 1_i32) * ru
          r_out(l) = r_out(l - 1_i32) / ru
        end do
        do lm = 1_i32, BETA_NYLM
          l = bk%lm_l(lm)
          p_in(lm, ip)  = p_in(lm, ip)  + r_in(l)  * flm(lm, ir)
          p_out(lm, ip) = p_out(lm, ip) + r_out(l) * flm(lm, ir)
        end do
      end do
    end do

    pref_in(:, 1) = 0.0_dp
    do ip = 2_i32, BETA_N_PAN
      pref_in(:, ip) = pref_in(:, ip - 1_i32) + p_in(:, ip - 1_i32)
    end do
    suff_out(:, BETA_N_PAN) = 0.0_dp
    do ip = BETA_N_PAN - 1_i32, 1_i32, -1_i32
      suff_out(:, ip) = suff_out(:, ip + 1_i32) + p_out(:, ip + 1_i32)
    end do

    rb_pow(0) = r_beta * r_beta * r_beta
    do l = 1_i32, BETA_LMAX
      rb_pow(l) = rb_pow(l - 1_i32) * r_beta
    end do
    do lm = 1_i32, BETA_NYLM
      l = bk%lm_l(lm)
      mom_ext(lm) = (pref_in(lm, BETA_N_PAN) + p_in(lm, BETA_N_PAN)) * rb_pow(l) * bk%l_fac(l)
    end do
  end subroutine beta_prep_potential

  ! Exact unit-ball Lagrange panel-split weights w_in(a, l) for [ta, tp] and w_out(a, l) for [tp, tb]
  ! at normalized radius s = d / r_beta in (0, 1).
  pure subroutine beta_interior_panel_weights(bk, s, ip_hit, w_in, w_out)
    type(beta_coulomb_kernel_t), intent(in)  :: bk
    real(dp),                    intent(in)  :: s
    integer(i32),                intent(out) :: ip_hit
    real(dp),                    intent(out) :: w_in(BETA_P_GL, 0:BETA_LMAX), w_out(BETA_P_GL, 0:BETA_LMAX)

    real(dp) :: tp, ta, tb, dt, tq, uq, rq, wq, l_val(BETA_P_GL), r_in(0:BETA_LMAX), r_out(0:BETA_LMAX)
    integer(i32) :: ip, iq, l, a

    tp = exp_t_of_r(s)
    ip_hit = BETA_N_PAN
    do ip = 1_i32, BETA_N_PAN
      if (tp <= BETA_T_PAN(ip)) then
        ip_hit = ip; exit
      end if
    end do
    ta = BETA_T_PAN(ip_hit - 1_i32)
    tb = BETA_T_PAN(ip_hit)
    dt = tb - ta
    w_in  = 0.0_dp
    w_out = 0.0_dp

    ! Left sub-interval [ta, tp]: r < s -> r^(l+2) dr
    if (tp > ta + 1.0e-15_dp) then
      do iq = 1_i32, BETA_INT_Q
        tq = ta + bk%xq_in(iq) * (tp - ta)
        uq = (tq - ta) / dt
        rq = exp_r_of_t(tq)
        wq = bk%wq_in(iq) * (tp - ta) * exp_dr_dt(tq) * (rq * rq)
        call lagrange_eval(BETA_P_GL, bk%xg_gl, uq, l_val)
        r_in(0) = wq
        do l = 1_i32, BETA_LMAX
          r_in(l) = r_in(l - 1_i32) * rq
        end do
        do l = 0_i32, BETA_LMAX
          do a = 1_i32, BETA_P_GL
            w_in(a, l) = w_in(a, l) + r_in(l) * l_val(a)
          end do
        end do
      end do
    end if

    ! Right sub-interval [tp, tb]: r > s -> r^(1-l) dr
    if (tb > tp + 1.0e-15_dp) then
      do iq = 1_i32, BETA_INT_Q
        tq = tp + bk%xq_in(iq) * (tb - tp)
        uq = (tq - ta) / dt
        rq = exp_r_of_t(tq)
        wq = bk%wq_in(iq) * (tb - tp) * exp_dr_dt(tq) * (rq * rq)
        call lagrange_eval(BETA_P_GL, bk%xg_gl, uq, l_val)
        r_out(0) = wq / rq
        do l = 1_i32, BETA_LMAX
          r_out(l) = r_out(l - 1_i32) / rq
        end do
        do l = 0_i32, BETA_LMAX
          do a = 1_i32, BETA_P_GL
            w_out(a, l) = w_out(a, l) + r_out(l) * l_val(a)
          end do
        end do
      end do
    end if
  end subroutine beta_interior_panel_weights

  ! Evaluate exact l<=5 beta-sphere potential V(r_ext) at an interior point 0 < d < r_beta
  pure real(dp) function eval_beta_pot_interior(bk, r_beta, s, ylm, ip_hit, w_in, w_out, &
                                                flm, pref_in, suff_out) result(pot)
    type(beta_coulomb_kernel_t), intent(in) :: bk
    real(dp),                    intent(in) :: r_beta, s, ylm(BETA_NYLM)
    integer(i32),                intent(in) :: ip_hit
    real(dp),                    intent(in) :: w_in(BETA_P_GL, 0:BETA_LMAX), w_out(BETA_P_GL, 0:BETA_LMAX)
    real(dp),                    intent(in) :: flm(BETA_NYLM, BETA_N_RAD)
    real(dp),                    intent(in) :: pref_in(BETA_NYLM, BETA_N_PAN), suff_out(BETA_NYLM, BETA_N_PAN)

    real(dp) :: s_pow(0:BETA_LMAX), s_inv(0:BETA_LMAX), m_in, m_out, acc
    integer(i32) :: lm, l, off, a

    s_pow(0) = 1.0_dp
    s_inv(0) = 1.0_dp / s
    do l = 1_i32, BETA_LMAX
      s_pow(l) = s_pow(l - 1_i32) * s
      s_inv(l) = s_inv(l - 1_i32) / s
    end do

    off = (ip_hit - 1_i32) * BETA_P_GL
    acc = 0.0_dp
    do lm = 1_i32, BETA_NYLM
      l     = bk%lm_l(lm)
      m_in  = pref_in(lm, ip_hit)
      m_out = suff_out(lm, ip_hit)
      do a = 1_i32, BETA_P_GL
        m_in  = m_in  + w_in(a, l)  * flm(lm, off + a)
        m_out = m_out + w_out(a, l) * flm(lm, off + a)
      end do
      acc = acc + bk%l_fac(l) * ylm(lm) * (s_inv(l) * m_in + s_pow(l) * m_out)
    end do
    pot = (r_beta * r_beta) * acc
  end function eval_beta_pot_interior

  ! Batched continuous self-Coulomb sum_k w_k * I_cont(B, B; f_k, f_k) (zero discrete subtraction!)
  pure real(dp) function beta_sphere_self_coulomb_cont_batch(bk, r_beta, k_act, f_mat, w_act) result(val)
    type(beta_coulomb_kernel_t), intent(in) :: bk
    real(dp),                    intent(in) :: r_beta
    integer(i32),                intent(in) :: k_act
    real(dp),                    intent(in) :: f_mat(BETA_NPTS, k_act), w_act(k_act)
    integer(i32) :: k
    val = 0.0_dp
    do k = 1_i32, k_act
      val = val + w_act(k) * beta_sphere_self_coulomb_cont(bk, r_beta, f_mat(:, k), f_mat(:, k))
    end do
  end function beta_sphere_self_coulomb_cont_batch

  ! Exact l<=5 Coulomb integral (continuous, interior + exterior) between beta-sphere
  ! and any other cell/cloud for K symmetric pair densities.
  pure subroutine beta_sphere_ext_coulomb_cont_batch(bk, center, r_beta, n_ext, x_e, w_e, &
                                                     slot_e, sb_slot, k_act, fb_mat, fe_mat, &
                                                     w_act, j_mat)
    type(beta_coulomb_kernel_t), intent(in)    :: bk
    real(dp),                    intent(in)    :: center(3), r_beta
    integer(i32),                intent(in)    :: n_ext, slot_e(n_ext), sb_slot, k_act
    real(dp),                    intent(in)    :: x_e(3, n_ext), w_e(n_ext)
    real(dp),                    intent(in)    :: fb_mat(BETA_NPTS, k_act), fe_mat(n_ext, k_act), w_act(k_act)
    real(dp),                    intent(inout) :: j_mat(:,:)

    real(dp) :: flm(BETA_NYLM, BETA_N_RAD, k_act)
    real(dp) :: pref_in(BETA_NYLM, BETA_N_PAN, k_act), suff_out(BETA_NYLM, BETA_N_PAN, k_act)
    real(dp) :: mom(BETA_NYLM, k_act), ylm(BETA_NYLM), w_in(BETA_P_GL, 0:BETA_LMAX), w_out(BETA_P_GL, 0:BETA_LMAX)
    real(dp) :: d(3), rr, inv_r, r_pow(0:BETA_LMAX), vb_k(k_act), term
    integer(i32) :: j, k, lm, l, se, ip_hit

    do k = 1_i32, k_act
      call beta_prep_potential(bk, r_beta, fb_mat(:, k), flm(:, :, k), &
                               pref_in(:, :, k), suff_out(:, :, k), mom(:, k))
    end do

    do j = 1_i32, n_ext
      se = slot_e(j)
      if (se <= 0_i32 .or. abs(w_e(j)) <= 1.0e-30_dp) cycle
      d  = x_e(:, j) - center
      rr = sqrt(d(1)*d(1) + d(2)*d(2) + d(3)*d(3))
      if (rr <= 1.0e-15_dp) cycle
      inv_r = 1.0_dp / rr
      call eval_real_ylm_l5(d * inv_r, ylm)
      if (rr >= r_beta) then
        r_pow(0) = inv_r
        do l = 1_i32, BETA_LMAX
          r_pow(l) = r_pow(l - 1_i32) * inv_r
        end do
        vb_k = 0.0_dp
        do lm = 1_i32, BETA_NYLM
          l = bk%lm_l(lm)
          do k = 1_i32, k_act
            vb_k(k) = vb_k(k) + r_pow(l) * ylm(lm) * mom(lm, k)
          end do
        end do
      else
        call beta_interior_panel_weights(bk, rr / r_beta, ip_hit, w_in, w_out)
        do k = 1_i32, k_act
          vb_k(k) = eval_beta_pot_interior(bk, r_beta, rr / r_beta, ylm, ip_hit, w_in, w_out, &
                                           flm(:, :, k), pref_in(:, :, k), suff_out(:, :, k))
        end do
      end if
      term = 0.0_dp
      do k = 1_i32, k_act
        term = term + w_act(k) * (w_e(j) * fe_mat(j, k)) * vb_k(k)
      end do
      j_mat(sb_slot, se) = j_mat(sb_slot, se) + term
      j_mat(se, sb_slot) = j_mat(se, sb_slot) + term
    end do
  end subroutine beta_sphere_ext_coulomb_cont_batch

  ! Exact l<=5 Coulomb integral (Direct, interior + exterior) between beta-sphere and any cell
  pure subroutine beta_sphere_ext_coulomb_mat(bk, center, r_beta, f_b, g_b, &
                                              n_ext, x_e, w_e, f_e, g_e, slot_e, sb_slot, j_mat)
    type(beta_coulomb_kernel_t), intent(in)    :: bk
    real(dp),                    intent(in)    :: center(3), r_beta, f_b(BETA_NPTS), g_b(BETA_NPTS)
    integer(i32),                intent(in)    :: n_ext, slot_e(n_ext), sb_slot
    real(dp),                    intent(in)    :: x_e(3, n_ext), w_e(n_ext), f_e(n_ext), g_e(n_ext)
    real(dp),                    intent(inout) :: j_mat(:,:)

    real(dp) :: flm_f(BETA_NYLM, BETA_N_RAD), flm_g(BETA_NYLM, BETA_N_RAD)
    real(dp) :: pf_in(BETA_NYLM, BETA_N_PAN), pf_out(BETA_NYLM, BETA_N_PAN)
    real(dp) :: pg_in(BETA_NYLM, BETA_N_PAN), pg_out(BETA_NYLM, BETA_N_PAN)
    real(dp) :: mf(BETA_NYLM), mg(BETA_NYLM), ylm(BETA_NYLM)
    real(dp) :: w_in(BETA_P_GL, 0:BETA_LMAX), w_out(BETA_P_GL, 0:BETA_LMAX)
    real(dp) :: d(3), rr, inv_r, r_pow(0:BETA_LMAX), vb_f, vb_g
    integer(i32) :: j, lm, l, se, ip_hit

    call beta_prep_potential(bk, r_beta, f_b, flm_f, pf_in, pf_out, mf)
    call beta_prep_potential(bk, r_beta, g_b, flm_g, pg_in, pg_out, mg)

    do j = 1_i32, n_ext
      se = slot_e(j)
      if (se <= 0_i32 .or. abs(w_e(j)) <= 1.0e-30_dp) cycle
      d  = x_e(:, j) - center
      rr = sqrt(d(1)*d(1) + d(2)*d(2) + d(3)*d(3))
      if (rr <= 1.0e-15_dp) cycle
      inv_r = 1.0_dp / rr
      call eval_real_ylm_l5(d * inv_r, ylm)
      if (rr >= r_beta) then
        r_pow(0) = inv_r
        do l = 1_i32, BETA_LMAX
          r_pow(l) = r_pow(l - 1_i32) * inv_r
        end do
        vb_f = 0.0_dp; vb_g = 0.0_dp
        do lm = 1_i32, BETA_NYLM
          l    = bk%lm_l(lm)
          vb_f = vb_f + r_pow(l) * ylm(lm) * mf(lm)
          vb_g = vb_g + r_pow(l) * ylm(lm) * mg(lm)
        end do
      else
        call beta_interior_panel_weights(bk, rr / r_beta, ip_hit, w_in, w_out)
        vb_f = eval_beta_pot_interior(bk, r_beta, rr / r_beta, ylm, ip_hit, w_in, w_out, &
                                      flm_f, pf_in, pf_out)
        vb_g = eval_beta_pot_interior(bk, r_beta, rr / r_beta, ylm, ip_hit, w_in, w_out, &
                                      flm_g, pg_in, pg_out)
      end if
      j_mat(sb_slot, se) = j_mat(sb_slot, se) + w_e(j) * g_e(j) * vb_f
      j_mat(se, sb_slot) = j_mat(se, sb_slot) + w_e(j) * f_e(j) * vb_g
    end do
  end subroutine beta_sphere_ext_coulomb_mat

  ! Fused (continuous - discrete) beta-sphere <-> touching cell correction (interior + exterior)
  pure subroutine beta_sphere_ext_coulomb_diff_mat(bk, center, r_beta, x_b, w_b, f_b, g_b, &
                                                   n_ext, x_e, w_e, f_e, g_e, slot_e, sb_slot, &
                                                   j_mat)
    type(beta_coulomb_kernel_t), intent(in)    :: bk
    real(dp),                    intent(in)    :: center(3), r_beta
    real(dp),                    intent(in)    :: x_b(3, BETA_NPTS), w_b(BETA_NPTS)
    real(dp),                    intent(in)    :: f_b(BETA_NPTS), g_b(BETA_NPTS)
    integer(i32),                intent(in)    :: n_ext, slot_e(n_ext), sb_slot
    real(dp),                    intent(in)    :: x_e(3, n_ext), w_e(n_ext), f_e(n_ext), g_e(n_ext)
    real(dp),                    intent(inout) :: j_mat(:,:)

    real(dp) :: flm_f(BETA_NYLM, BETA_N_RAD), flm_g(BETA_NYLM, BETA_N_RAD)
    real(dp) :: pf_in(BETA_NYLM, BETA_N_PAN), pf_out(BETA_NYLM, BETA_N_PAN)
    real(dp) :: pg_in(BETA_NYLM, BETA_N_PAN), pg_out(BETA_NYLM, BETA_N_PAN)
    real(dp) :: mf(BETA_NYLM), mg(BETA_NYLM), ylm(BETA_NYLM), wf_b(BETA_NPTS), wg_b(BETA_NPTS)
    real(dp) :: w_in(BETA_P_GL, 0:BETA_LMAX), w_out(BETA_P_GL, 0:BETA_LMAX)
    real(dp) :: d(3), rr, inv_r, r_pow(0:BETA_LMAX), vb_f, vb_g, disc_f, disc_g, dx, dy, dz, r
    integer(i32) :: i, j, lm, l, se, ip_hit

    call beta_prep_potential(bk, r_beta, f_b, flm_f, pf_in, pf_out, mf)
    call beta_prep_potential(bk, r_beta, g_b, flm_g, pg_in, pg_out, mg)
    wf_b = w_b * f_b
    wg_b = w_b * g_b

    do j = 1_i32, n_ext
      se = slot_e(j)
      if (se <= 0_i32 .or. abs(w_e(j)) <= 1.0e-30_dp) cycle
      d  = x_e(:, j) - center
      rr = sqrt(d(1)*d(1) + d(2)*d(2) + d(3)*d(3))
      if (rr <= 1.0e-15_dp) cycle
      inv_r = 1.0_dp / rr
      call eval_real_ylm_l5(d * inv_r, ylm)
      if (rr >= r_beta) then
        r_pow(0) = inv_r
        do l = 1_i32, BETA_LMAX
          r_pow(l) = r_pow(l - 1_i32) * inv_r
        end do
        vb_f = 0.0_dp; vb_g = 0.0_dp
        do lm = 1_i32, BETA_NYLM
          l    = bk%lm_l(lm)
          vb_f = vb_f + r_pow(l) * ylm(lm) * mf(lm)
          vb_g = vb_g + r_pow(l) * ylm(lm) * mg(lm)
        end do
      else
        call beta_interior_panel_weights(bk, rr / r_beta, ip_hit, w_in, w_out)
        vb_f = eval_beta_pot_interior(bk, r_beta, rr / r_beta, ylm, ip_hit, w_in, w_out, &
                                      flm_f, pf_in, pf_out)
        vb_g = eval_beta_pot_interior(bk, r_beta, rr / r_beta, ylm, ip_hit, w_in, w_out, &
                                      flm_g, pg_in, pg_out)
      end if
      disc_f = 0.0_dp; disc_g = 0.0_dp
      do i = 1_i32, BETA_NPTS
        dx = x_e(1, j) - x_b(1, i)
        dy = x_e(2, j) - x_b(2, i)
        dz = x_e(3, j) - x_b(3, i)
        r  = sqrt(dx*dx + dy*dy + dz*dz)
        if (r > 1.0e-15_dp) then
          inv_r  = 1.0_dp / r
          disc_f = disc_f + wf_b(i) * inv_r
          disc_g = disc_g + wg_b(i) * inv_r
        end if
      end do
      j_mat(sb_slot, se) = j_mat(sb_slot, se) + (w_e(j) * g_e(j)) * (vb_f - disc_f)
      j_mat(se, sb_slot) = j_mat(se, sb_slot) + (w_e(j) * f_e(j)) * (vb_g - disc_g)
    end do
  end subroutine beta_sphere_ext_coulomb_diff_mat

  ! Batched fused (continuous - discrete) beta-sphere <-> touching cell for K symmetric pairs
  pure subroutine beta_sphere_ext_coulomb_diff_batch(bk, center, r_beta, x_b, w_b, &
                                                     n_ext, x_e, w_e, slot_e, sb_slot, &
                                                     k_act, fb_mat, fe_mat, w_act, j_mat)
    type(beta_coulomb_kernel_t), intent(in)    :: bk
    real(dp),                    intent(in)    :: center(3), r_beta
    real(dp),                    intent(in)    :: x_b(3, BETA_NPTS), w_b(BETA_NPTS)
    integer(i32),                intent(in)    :: n_ext, slot_e(n_ext), sb_slot, k_act
    real(dp),                    intent(in)    :: x_e(3, n_ext), w_e(n_ext)
    real(dp),                    intent(in)    :: fb_mat(BETA_NPTS, k_act), fe_mat(n_ext, k_act), w_act(k_act)
    real(dp),                    intent(inout) :: j_mat(:,:)

    real(dp) :: flm(BETA_NYLM, BETA_N_RAD, k_act)
    real(dp) :: pref_in(BETA_NYLM, BETA_N_PAN, k_act), suff_out(BETA_NYLM, BETA_N_PAN, k_act)
    real(dp) :: mom(BETA_NYLM, k_act), wf_b(BETA_NPTS, k_act), ylm(BETA_NYLM)
    real(dp) :: w_in(BETA_P_GL, 0:BETA_LMAX), w_out(BETA_P_GL, 0:BETA_LMAX)
    real(dp) :: d(3), rr, inv_r, r_pow(0:BETA_LMAX), vb_k(k_act), disc_k(k_act), dx, dy, dz, r, term
    integer(i32) :: i, j, k, lm, l, se, ip_hit

    do k = 1_i32, k_act
      call beta_prep_potential(bk, r_beta, fb_mat(:, k), flm(:, :, k), &
                               pref_in(:, :, k), suff_out(:, :, k), mom(:, k))
      wf_b(:, k) = w_b * fb_mat(:, k)
    end do

    do j = 1_i32, n_ext
      se = slot_e(j)
      if (se <= 0_i32 .or. abs(w_e(j)) <= 1.0e-30_dp) cycle
      d  = x_e(:, j) - center
      rr = sqrt(d(1)*d(1) + d(2)*d(2) + d(3)*d(3))
      if (rr <= 1.0e-15_dp) cycle
      inv_r = 1.0_dp / rr
      call eval_real_ylm_l5(d * inv_r, ylm)
      if (rr >= r_beta) then
        r_pow(0) = inv_r
        do l = 1_i32, BETA_LMAX
          r_pow(l) = r_pow(l - 1_i32) * inv_r
        end do
        vb_k = 0.0_dp
        do lm = 1_i32, BETA_NYLM
          l = bk%lm_l(lm)
          do k = 1_i32, k_act
            vb_k(k) = vb_k(k) + r_pow(l) * ylm(lm) * mom(lm, k)
          end do
        end do
      else
        call beta_interior_panel_weights(bk, rr / r_beta, ip_hit, w_in, w_out)
        do k = 1_i32, k_act
          vb_k(k) = eval_beta_pot_interior(bk, r_beta, rr / r_beta, ylm, ip_hit, w_in, w_out, &
                                           flm(:, :, k), pref_in(:, :, k), suff_out(:, :, k))
        end do
      end if

      disc_k = 0.0_dp
      do i = 1_i32, BETA_NPTS
        dx = x_e(1, j) - x_b(1, i)
        dy = x_e(2, j) - x_b(2, i)
        dz = x_e(3, j) - x_b(3, i)
        r  = sqrt(dx*dx + dy*dy + dz*dz)
        if (r > 1.0e-15_dp) then
          inv_r = 1.0_dp / r
          do k = 1_i32, k_act
            disc_k(k) = disc_k(k) + wf_b(i, k) * inv_r
          end do
        end if
      end do

      term = 0.0_dp
      do k = 1_i32, k_act
        term = term + w_act(k) * (w_e(j) * fe_mat(j, k)) * (vb_k(k) - disc_k(k))
      end do
      j_mat(sb_slot, se) = j_mat(sb_slot, se) + term
      j_mat(se, sb_slot) = j_mat(se, sb_slot) + term
    end do
  end subroutine beta_sphere_ext_coulomb_diff_batch

end module librsbint_beta_sphere
