module librsbint_beta_sphere
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_constants,   only: FOUR_PI
  use librsbint_gauss_rules, only: gauss_legendre_01
  implicit none
  private

  ! Tier IDs for Z- and quality-adaptive nuclear PoU beta-spheres
  integer(i32), parameter, public :: BETA_TIER_LIGHT    = 1_i32  ! Z<=2 std: 5x8 rad x 38 Lebedev = 1520 pts, L=4
  integer(i32), parameter, public :: BETA_TIER_STANDARD = 2_i32  ! Z>2  std: 6x10 rad x 50 Lebedev = 3000 pts, L=5
  integer(i32), parameter, public :: BETA_TIER_TIGHT    = 3_i32  ! Z>2  tgh: 6x10 rad x 86 Lebedev = 5160 pts, L=7
  integer(i32), parameter, public :: BETA_N_TIERS       = 3_i32

  ! Canonical default (Tier 2) dimensions preserved for backwards compatibility
  integer(i32), parameter, public :: BETA_N_PAN  = 6_i32
  integer(i32), parameter, public :: BETA_P_GL   = 10_i32
  integer(i32), parameter, public :: BETA_N_RAD  = BETA_N_PAN * BETA_P_GL  ! 60 radial shells
  integer(i32), parameter, public :: BETA_N_ANG  = 50_i32                  ! deg-11 Lebedev
  integer(i32), parameter, public :: BETA_NPTS   = BETA_N_RAD * BETA_N_ANG ! 3000 pts
  integer(i32), parameter, public :: BETA_LMAX   = 5_i32
  integer(i32), parameter, public :: BETA_NYLM   = (BETA_LMAX + 1_i32)**2  ! 36 real Y_lm
  integer(i32), parameter, public :: BETA_MAX_L  = 7_i32
  integer(i32), parameter         :: BETA_INT_Q  = 8_i32
  real(dp),     parameter         :: BETA_EXP_C  = 6.5_dp

  ! Flat-top C^4 PoU inner radius s0 = exp_r_of_t(0.86), aligned EXACTLY to radial panel edge t=0.86
  ! so chi(r/R_beta) is an exact smooth polynomial on every radial panel (zero kink inside panels)
  ! while 1 - chi == 0 identically for r <= s0 * R_beta (all inner core octree cubes dropped!).
  real(dp),     parameter         :: BETA_T_S0   = 0.86_dp
  real(dp),     parameter, public :: BETA_POU_S0 = 0.4016238461795408_dp
  real(dp),     parameter         :: BETA_POU_S02 = BETA_POU_S0 * BETA_POU_S0
  real(dp),     parameter         :: BETA_POU_INV_SPAN2 = 1.0_dp / (1.0_dp - BETA_POU_S02)

  ! Radial panel edges aligned with BETA_T_S0 = 0.86 (tight inner cusp panels + exact s0 panel edge)
  real(dp),     parameter         :: BETA_T_PAN_5(0:5) = [ &
    0.0_dp, 0.22_dp, 0.44_dp, 0.66_dp, 0.86_dp, 1.0_dp ]
  real(dp),     parameter         :: BETA_T_PAN_6(0:6) = [ &
    0.0_dp, 0.20_dp, 0.40_dp, 0.58_dp, 0.74_dp, 0.86_dp, 1.0_dp ]

  type, public :: beta_coulomb_kernel_t
    logical      :: ready = .false.
    integer(i32) :: tier  = BETA_TIER_STANDARD
    integer(i32) :: n_pan = 0_i32
    integer(i32) :: p_gl  = 0_i32
    integer(i32) :: n_rad = 0_i32
    integer(i32) :: n_ang = 0_i32
    integer(i32) :: npts  = 0_i32
    integer(i32) :: lmax  = 0_i32
    integer(i32) :: nylm  = 0_i32
    real(dp),     allocatable :: t_pan(:)        ! (0:n_pan)
    real(dp),     allocatable :: ang_dirs(:,:)   ! (3, n_ang)
    real(dp),     allocatable :: ang_wts(:)      ! (n_ang)
    real(dp),     allocatable :: ylm_w(:,:)      ! (nylm, n_ang): ang_wts(j) * Y_lm(u_j)
    real(dp),     allocatable :: r_unit(:)       ! (n_rad): radial nodes on unit ball R=1
    real(dp),     allocatable :: w_unit(:)       ! (n_rad): r^2 dr weights on unit ball R=1
    real(dp),     allocatable :: xg_gl(:)        ! (p_gl)
    real(dp)                  :: xq_in(BETA_INT_Q) = 0.0_dp
    real(dp)                  :: wq_in(BETA_INT_Q) = 0.0_dp
    real(dp),     allocatable :: k_self(:,:,:,:) ! (p_gl, p_gl, n_pan, 0:lmax)
    integer(i32), allocatable :: lm_l(:)         ! (nylm)
    real(dp),     allocatable :: l_fac(:)        ! (0:lmax): 4*pi / (2*l + 1)
  end type beta_coulomb_kernel_t

  public :: lebedev_38_rule, lebedev_50_rule, lebedev_86_rule
  public :: beta_tier_for_atom, beta_tier_from_npts, beta_tier_npts
  public :: build_beta_sphere_rule, beta_pou_chi
  public :: eval_real_ylm, eval_real_ylm_l5
  public :: beta_coulomb_kernel_init, beta_prep_potential
  public :: beta_sphere_self_coulomb_cont, beta_sphere_self_coulomb_diff
  public :: beta_sphere_self_coulomb_cont_batch, beta_sphere_self_coulomb_diff_batch
  public :: beta_sphere_ext_coulomb_mat, beta_sphere_ext_coulomb_diff_mat
  public :: beta_sphere_ext_coulomb_cont_batch, beta_sphere_ext_coulomb_diff_batch

contains

  ! Select optimal beta-sphere quadrature tier from nuclear charge Z and grid rule order.
  pure integer(i32) function beta_tier_for_atom(nuc_charge, rule_order) result(tier)
    real(dp),     intent(in) :: nuc_charge
    integer(i32), intent(in) :: rule_order
    if (rule_order >= 5_i32) then
      if (nuc_charge <= 2.5_dp) then
        tier = BETA_TIER_STANDARD
      else
        tier = BETA_TIER_TIGHT
      end if
    else
      if (nuc_charge <= 2.5_dp) then
        tier = BETA_TIER_LIGHT
      else
        tier = BETA_TIER_STANDARD
      end if
    end if
  end function beta_tier_for_atom

  pure integer(i32) function beta_tier_npts(tier) result(npts)
    integer(i32), intent(in) :: tier
    select case (tier)
    case (BETA_TIER_LIGHT);    npts = 5_i32 * 8_i32  * 38_i32  ! 1520
    case (BETA_TIER_TIGHT);    npts = 6_i32 * 10_i32 * 86_i32  ! 5160
    case default;              npts = 6_i32 * 10_i32 * 50_i32  ! 3000
    end select
  end function beta_tier_npts

  pure integer(i32) function beta_tier_from_npts(npts) result(tier)
    integer(i32), intent(in) :: npts
    if (npts == 1520_i32) then
      tier = BETA_TIER_LIGHT
    else if (npts == 3000_i32) then
      tier = BETA_TIER_STANDARD
    else if (npts == 5160_i32) then
      tier = BETA_TIER_TIGHT
    else
      tier = 0_i32
    end if
  end function beta_tier_from_npts

  pure subroutine tier_dims(tier, n_pan, p_gl, n_ang, lmax)
    integer(i32), intent(in)  :: tier
    integer(i32), intent(out) :: n_pan, p_gl, n_ang, lmax
    select case (tier)
    case (BETA_TIER_LIGHT)
      n_pan = 5_i32; p_gl = 8_i32;  n_ang = 38_i32; lmax = 4_i32
    case (BETA_TIER_TIGHT)
      n_pan = 6_i32; p_gl = 10_i32; n_ang = 86_i32; lmax = 7_i32
    case default
      n_pan = 6_i32; p_gl = 10_i32; n_ang = 50_i32; lmax = 5_i32
    end select
  end subroutine tier_dims

  ! Smooth flat-top C^4 radial polynomial partition-of-unity bump chi(s):
  !   chi(s) = 1                                                      for s <= s0
  !   chi(s) = (1 - u)^5 * (1 + 5u + 15u^2 + 35u^3 + 70u^4)           for s0 < s < 1
  !            where u = (s^2 - s0^2) / (1 - s0^2) in (0, 1)
  !   chi(s) = 0                                                      for s >= 1
  ! Properties:
  !   - chi == 1 identically on r <= s0 * R_beta => 1 - chi == 0 (all inner octree cubes dropped!)
  !   - C^4 smooth at BOTH s = s0 and s = 1 (dchi/du = -630 u^4 (1-u)^4)
  !   - Exact polynomial in r^2 on [s0, 1]; s0 matches radial panel boundary t = 0.86 exactly!
  pure real(dp) function beta_pou_chi(s) result(chi)
    real(dp), intent(in) :: s
    real(dp) :: u, omu, omu2
    if (s <= BETA_POU_S0) then
      chi = 1.0_dp
    else if (s >= 1.0_dp) then
      chi = 0.0_dp
    else
      u    = (s * s - BETA_POU_S02) * BETA_POU_INV_SPAN2
      omu  = 1.0_dp - u
      omu2 = omu * omu
      chi  = (omu2 * omu2 * omu) * (1.0_dp + u * (5.0_dp + u * (15.0_dp + u * (35.0_dp + 70.0_dp * u))))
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

  ! Append octahedral orbit of type A1 (6 pts): permutations of (+/-1, 0, 0)
  pure subroutine add_orbit_a1(w, dirs, wts, idx)
    real(dp),     intent(in)    :: w
    real(dp),     intent(inout) :: dirs(:,:), wts(:)
    integer(i32), intent(inout) :: idx
    integer(i32) :: ax, s
    do ax = 1_i32, 3_i32
      do s = -1_i32, 1_i32, 2_i32
        idx = idx + 1_i32
        dirs(:, idx) = 0.0_dp
        dirs(ax, idx) = real(s, dp)
        wts(idx) = w
      end do
    end do
  end subroutine add_orbit_a1

  ! Append octahedral orbit of type A2 (12 pts): permutations of (+/-1/sqrt2, +/-1/sqrt2, 0)
  pure subroutine add_orbit_a2(w, dirs, wts, idx)
    real(dp),     intent(in)    :: w
    real(dp),     intent(inout) :: dirs(:,:), wts(:)
    integer(i32), intent(inout) :: idx
    real(dp), parameter :: S2 = sqrt(0.5_dp)
    integer(i32) :: ax, s1, s2i
    do ax = 1_i32, 3_i32
      do s1 = -1_i32, 1_i32, 2_i32
        do s2i = -1_i32, 1_i32, 2_i32
          idx = idx + 1_i32
          dirs(:, idx) = 0.0_dp
          if (ax == 1_i32) then
            dirs(2, idx) = real(s1, dp) * S2; dirs(3, idx) = real(s2i, dp) * S2
          else if (ax == 2_i32) then
            dirs(1, idx) = real(s1, dp) * S2; dirs(3, idx) = real(s2i, dp) * S2
          else
            dirs(1, idx) = real(s1, dp) * S2; dirs(2, idx) = real(s2i, dp) * S2
          end if
          wts(idx) = w
        end do
      end do
    end do
  end subroutine add_orbit_a2

  ! Append octahedral orbit of type A3 (8 pts): (+/-1/sqrt3, +/-1/sqrt3, +/-1/sqrt3)
  pure subroutine add_orbit_a3(w, dirs, wts, idx)
    real(dp),     intent(in)    :: w
    real(dp),     intent(inout) :: dirs(:,:), wts(:)
    integer(i32), intent(inout) :: idx
    real(dp), parameter :: S3 = sqrt(1.0_dp / 3.0_dp)
    integer(i32) :: sx, sy, sz
    do sz = -1_i32, 1_i32, 2_i32
      do sy = -1_i32, 1_i32, 2_i32
        do sx = -1_i32, 1_i32, 2_i32
          idx = idx + 1_i32
          dirs(:, idx) = [real(sx, dp) * S3, real(sy, dp) * S3, real(sz, dp) * S3]
          wts(idx) = w
        end do
      end do
    end do
  end subroutine add_orbit_a3

  ! Append octahedral orbit of type B (24 pts): permutations of (+/-l, +/-l, +/-m), m = sqrt(1 - 2*l^2)
  pure subroutine add_orbit_b(l_val, w, dirs, wts, idx)
    real(dp),     intent(in)    :: l_val, w
    real(dp),     intent(inout) :: dirs(:,:), wts(:)
    integer(i32), intent(inout) :: idx
    real(dp) :: m_val
    integer(i32) :: ax, sx, sy, sz
    m_val = sqrt(max(0.0_dp, 1.0_dp - 2.0_dp * l_val * l_val))
    do ax = 1_i32, 3_i32
      do sz = -1_i32, 1_i32, 2_i32
        do sy = -1_i32, 1_i32, 2_i32
          do sx = -1_i32, 1_i32, 2_i32
            idx = idx + 1_i32
            dirs(:, idx) = [real(sx, dp) * l_val, real(sy, dp) * l_val, real(sz, dp) * l_val]
            if (ax == 1_i32) then
              dirs(1, idx) = real(sx, dp) * m_val
            else if (ax == 2_i32) then
              dirs(2, idx) = real(sy, dp) * m_val
            else
              dirs(3, idx) = real(sz, dp) * m_val
            end if
            wts(idx) = w
          end do
        end do
      end do
    end do
  end subroutine add_orbit_b

  ! Append octahedral orbit of type C (24 pts): permutations of (+/-p, +/-q, 0), q = sqrt(1 - p^2)
  pure subroutine add_orbit_c(p_val, w, dirs, wts, idx)
    real(dp),     intent(in)    :: p_val, w
    real(dp),     intent(inout) :: dirs(:,:), wts(:)
    integer(i32), intent(inout) :: idx
    real(dp) :: q_val
    integer(i32) :: i, j, s1, s2
    q_val = sqrt(max(0.0_dp, 1.0_dp - p_val * p_val))
    do i = 1_i32, 3_i32
      do j = 1_i32, 3_i32
        if (i == j) cycle
        do s1 = -1_i32, 1_i32, 2_i32
          do s2 = -1_i32, 1_i32, 2_i32
            idx = idx + 1_i32
            dirs(:, idx) = 0.0_dp
            dirs(i, idx) = real(s1, dp) * p_val
            dirs(j, idx) = real(s2, dp) * q_val
            wts(idx) = w
          end do
        end do
      end do
    end do
  end subroutine add_orbit_c

  ! Exact algebraic 38-point positive-weight Lebedev-Laikov rule on S^2 (exact to degree 9, L<=4)
  pure subroutine lebedev_38_rule(dirs, wts)
    real(dp), intent(out) :: dirs(3, 38), wts(38)
    real(dp), parameter :: A1 = FOUR_PI / 105.0_dp
    real(dp), parameter :: A3 = FOUR_PI * (9.0_dp / 280.0_dp)
    real(dp), parameter :: C1 = FOUR_PI / 35.0_dp
    real(dp), parameter :: P1 = sqrt(0.5_dp * (1.0_dp - sqrt(1.0_dp / 3.0_dp)))
    integer(i32) :: idx
    idx = 0_i32
    call add_orbit_a1(A1, dirs, wts, idx)
    call add_orbit_a3(A3, dirs, wts, idx)
    call add_orbit_c(P1, C1, dirs, wts, idx)
  end subroutine lebedev_38_rule

  ! Exact algebraic 50-point positive-weight Lebedev-Laikov rule on S^2 (exact to degree 11, L<=5)
  pure subroutine lebedev_50_rule(dirs, wts)
    real(dp), intent(out) :: dirs(3, 50), wts(50)
    real(dp), parameter :: A1 = FOUR_PI * (4.0_dp / 315.0_dp)
    real(dp), parameter :: A2 = FOUR_PI * (64.0_dp / 2835.0_dp)
    real(dp), parameter :: A3 = FOUR_PI * (27.0_dp / 1280.0_dp)
    real(dp), parameter :: B1 = FOUR_PI * (14641.0_dp / 725760.0_dp)
    real(dp), parameter :: L1 = sqrt(1.0_dp / 11.0_dp)
    integer(i32) :: idx
    idx = 0_i32
    call add_orbit_a1(A1, dirs, wts, idx)
    call add_orbit_a2(A2, dirs, wts, idx)
    call add_orbit_a3(A3, dirs, wts, idx)
    call add_orbit_b(L1, B1, dirs, wts, idx)
  end subroutine lebedev_50_rule

  ! Exact 86-point strictly-positive-weight Lebedev-Laikov rule on S^2 (exact to degree 15, L<=7)
  pure subroutine lebedev_86_rule(dirs, wts)
    real(dp), intent(out) :: dirs(3, 86), wts(86)
    real(dp), parameter :: A1 = FOUR_PI * 1.15440115440115405e-02_dp
    real(dp), parameter :: A3 = FOUR_PI * 1.19439090858562795e-02_dp
    real(dp), parameter :: C1 = FOUR_PI * 1.18123037469044807e-02_dp
    real(dp), parameter :: B1 = FOUR_PI * 1.18765012945371406e-02_dp
    real(dp), parameter :: B2 = FOUR_PI * 1.11105557106034002e-02_dp
    real(dp), parameter :: P1 = 3.74243039090341179e-01_dp
    real(dp), parameter :: L1 = 6.94354006602666440e-01_dp
    real(dp), parameter :: L2 = 3.69602846454150202e-01_dp
    integer(i32) :: idx
    idx = 0_i32
    call add_orbit_a1(A1, dirs, wts, idx)
    call add_orbit_a3(A3, dirs, wts, idx)
    call add_orbit_c(P1, C1, dirs, wts, idx)
    call add_orbit_b(L1, B1, dirs, wts, idx)
    call add_orbit_b(L2, B2, dirs, wts, idx)
  end subroutine lebedev_86_rule

  ! General orthonormal real spherical harmonics Y_{lm}(u) for 0 <= l <= lmax (lmax <= 7) on unit vector u.
  ! Satisfies sum_{m=-l}^l Y_{lm}(u1) Y_{lm}(u2) = ((2l+1)/(4*pi)) P_l(u1.u2).
  pure subroutine eval_real_ylm(lmax, u, ylm)
    integer(i32), intent(in)  :: lmax
    real(dp),     intent(in)  :: u(3)
    real(dp),     intent(out) :: ylm((lmax + 1_i32)**2)

    real(dp), parameter :: FACT(0:14) = [ &
      1.0_dp, 1.0_dp, 2.0_dp, 6.0_dp, 24.0_dp, 120.0_dp, 720.0_dp, 5040.0_dp, &
      40320.0_dp, 362880.0_dp, 3628800.0_dp, 39916800.0_dp, 479001600.0_dp, &
      6227020800.0_dp, 87178291200.0_dp ]
    real(dp), parameter :: SQRT2 = sqrt(2.0_dp)
    complex(dp) :: reg(0:BETA_MAX_L, 0:BETA_MAX_L), xiy
    real(dp) :: z, nrm
    integer(i32) :: l, m, l2, idx, ll

    ll  = min(max(0_i32, lmax), BETA_MAX_L)
    xiy = cmplx(u(1), u(2), kind=dp)
    z   = u(3)
    reg = (0.0_dp, 0.0_dp)
    reg(0, 0) = (1.0_dp, 0.0_dp)
    do l = 1_i32, ll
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
    do l = 0_i32, ll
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
  end subroutine eval_real_ylm

  pure subroutine eval_real_ylm_l5(u, ylm)
    real(dp), intent(in)  :: u(3)
    real(dp), intent(out) :: ylm(BETA_NYLM)
    call eval_real_ylm(BETA_LMAX, u, ylm)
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

  ! Precompute scale-invariant beta-sphere spherical-harmonic Coulomb kernel (~1 ms per tier).
  subroutine beta_coulomb_kernel_init(bk, tier_in)
    type(beta_coulomb_kernel_t), intent(out) :: bk
    integer(i32), intent(in), optional :: tier_in

    integer(i32), parameter :: N_Q = 14_i32
    real(dp) :: xq(N_Q), wq(N_Q)
    real(dp), allocatable :: xg(:), wg(:), la(:), lb(:), ylm(:)
    real(dp) :: dt, ta, tb, t1, t2, u1, u2, r1, r2, w1, w2, ratio, fac
    integer(i32) :: tier, n_pan, p_gl, n_rad, n_ang, lmax, nylm
    integer(i32) :: j, l, m, idx, ip, ig, i1, i2, a, b

    tier = BETA_TIER_STANDARD
    if (present(tier_in)) tier = tier_in
    call tier_dims(tier, n_pan, p_gl, n_ang, lmax)
    n_rad = n_pan * p_gl
    nylm  = (lmax + 1_i32)**2

    bk%tier  = tier
    bk%n_pan = n_pan
    bk%p_gl  = p_gl
    bk%n_rad = n_rad
    bk%n_ang = n_ang
    bk%npts  = n_rad * n_ang
    bk%lmax  = lmax
    bk%nylm  = nylm

    allocate(bk%t_pan(0:n_pan), bk%ang_dirs(3, n_ang), bk%ang_wts(n_ang), &
             bk%ylm_w(nylm, n_ang), bk%r_unit(n_rad), bk%w_unit(n_rad), &
             bk%xg_gl(p_gl), bk%k_self(p_gl, p_gl, n_pan, 0:lmax), &
             bk%lm_l(nylm), bk%l_fac(0:lmax), &
             xg(p_gl), wg(p_gl), la(p_gl), lb(p_gl), ylm(nylm))

    if (n_pan == 5_i32) then
      bk%t_pan = BETA_T_PAN_5
    else
      bk%t_pan = BETA_T_PAN_6
    end if

    select case (n_ang)
    case (38_i32); call lebedev_38_rule(bk%ang_dirs, bk%ang_wts)
    case (86_i32); call lebedev_86_rule(bk%ang_dirs, bk%ang_wts)
    case default;  call lebedev_50_rule(bk%ang_dirs, bk%ang_wts)
    end select

    do j = 1_i32, n_ang
      call eval_real_ylm(lmax, bk%ang_dirs(:, j), ylm)
      bk%ylm_w(:, j) = bk%ang_wts(j) * ylm
    end do

    idx = 0_i32
    do l = 0_i32, lmax
      bk%l_fac(l) = FOUR_PI / real(2_i32 * l + 1_i32, dp)
      idx = idx + 1_i32; bk%lm_l(idx) = l
      do m = 1_i32, l
        idx = idx + 1_i32; bk%lm_l(idx) = l
        idx = idx + 1_i32; bk%lm_l(idx) = l
      end do
    end do

    call gauss_legendre_01(p_gl, xg, wg)
    call gauss_legendre_01(N_Q, xq, wq)
    call gauss_legendre_01(BETA_INT_Q, bk%xq_in, bk%wq_in)
    bk%xg_gl = xg

    idx = 0_i32
    do ip = 1_i32, n_pan
      ta = bk%t_pan(ip - 1_i32)
      dt = bk%t_pan(ip) - ta
      do ig = 1_i32, p_gl
        idx = idx + 1_i32
        t1 = ta + xg(ig) * dt
        r1 = exp_r_of_t(t1)
        bk%r_unit(idx) = r1
        bk%w_unit(idx) = wg(ig) * dt * exp_dr_dt(t1) * (r1 * r1)
      end do
    end do

    ! Exact kink-split self-panel Laplace matrices K_self(a, b, ip, l) on unit ball R = 1
    bk%k_self = 0.0_dp
    do ip = 1_i32, n_pan
      ta = bk%t_pan(ip - 1_i32)
      tb = bk%t_pan(ip)
      dt = tb - ta
      do i1 = 1_i32, N_Q
        u1 = xq(i1); t1 = ta + u1 * dt; r1 = exp_r_of_t(t1)
        w1 = wq(i1) * dt * exp_dr_dt(t1) * (r1 * r1)
        call lagrange_eval(p_gl, xg, u1, la)

        do i2 = 1_i32, N_Q
          t2 = ta + xq(i2) * (t1 - ta); u2 = (t2 - ta) / dt; r2 = exp_r_of_t(t2)
          w2 = wq(i2) * (t1 - ta) * exp_dr_dt(t2) * (r2 * r2)
          call lagrange_eval(p_gl, xg, u2, lb)
          ratio = r2 / r1
          fac   = w1 * w2 / r1
          do l = 0_i32, lmax
            do b = 1_i32, p_gl
              do a = 1_i32, p_gl
                bk%k_self(a, b, ip, l) = bk%k_self(a, b, ip, l) + fac * la(a) * lb(b)
              end do
            end do
            fac = fac * ratio
          end do
        end do

        do i2 = 1_i32, N_Q
          t2 = t1 + xq(i2) * (tb - t1); u2 = (t2 - ta) / dt; r2 = exp_r_of_t(t2)
          w2 = wq(i2) * (tb - t1) * exp_dr_dt(t2) * (r2 * r2)
          call lagrange_eval(p_gl, xg, u2, lb)
          ratio = r1 / r2
          fac   = w1 * w2 / r2
          do l = 0_i32, lmax
            do b = 1_i32, p_gl
              do a = 1_i32, p_gl
                bk%k_self(a, b, ip, l) = bk%k_self(a, b, ip, l) + fac * la(a) * lb(b)
              end do
            end do
            fac = fac * ratio
          end do
        end do
      end do
    end do

    deallocate(xg, wg, la, lb, ylm)
    bk%ready = .true.
  end subroutine beta_coulomb_kernel_init

  ! Certified atomic-core beta-sphere quadrature on ball B(center, r_beta).
  ! Supports Z- and quality-tiered rules via optional tier_in (default: BETA_TIER_STANDARD).
  subroutine build_beta_sphere_rule(center, r_beta, n_rad_hint, npts, pts, wts, tier_in)
    real(dp),     intent(in)  :: center(3), r_beta
    integer(i32), intent(in)  :: n_rad_hint
    integer(i32), intent(out) :: npts
    real(dp),     allocatable, intent(out) :: pts(:,:), wts(:)
    integer(i32), intent(in), optional :: tier_in

    real(dp), allocatable :: ang_dirs(:,:), ang_wts(:), xg(:), wg(:), t_pan(:)
    real(dp) :: dt, ta, t, r, w_rad
    integer(i32) :: tier, n_pan, p_gl, n_ang, lmax, ip, ig, ia, idx

    if (n_rad_hint < 0_i32) continue
    tier = BETA_TIER_STANDARD
    if (present(tier_in)) tier = tier_in
    call tier_dims(tier, n_pan, p_gl, n_ang, lmax)

    npts = n_pan * p_gl * n_ang
    allocate(pts(3, npts), wts(npts), ang_dirs(3, n_ang), ang_wts(n_ang), &
             xg(p_gl), wg(p_gl), t_pan(0:n_pan))
    if (n_pan == 5_i32) then
      t_pan = BETA_T_PAN_5
    else
      t_pan = BETA_T_PAN_6
    end if
    call gauss_legendre_01(p_gl, xg, wg)
    select case (n_ang)
    case (38_i32); call lebedev_38_rule(ang_dirs, ang_wts)
    case (86_i32); call lebedev_86_rule(ang_dirs, ang_wts)
    case default;  call lebedev_50_rule(ang_dirs, ang_wts)
    end select

    idx = 0_i32
    do ip = 1_i32, n_pan
      ta = t_pan(ip - 1_i32)
      dt = t_pan(ip) - ta
      do ig = 1_i32, p_gl
        t     = ta + xg(ig) * dt
        r     = r_beta * exp_r_of_t(t)
        w_rad = wg(ig) * dt * (r_beta * exp_dr_dt(t)) * (r * r)
        do ia = 1_i32, n_ang
          idx = idx + 1_i32
          pts(:, idx) = center + r * ang_dirs(:, ia)
          wts(idx)    = w_rad * ang_wts(ia)
        end do
      end do
    end do
    deallocate(ang_dirs, ang_wts, xg, wg, t_pan)
  end subroutine build_beta_sphere_rule

  ! Exact O(N_rad * L^2) continuous self-Coulomb integral on a beta-sphere via Laplace expansion:
  !   I = int_{B} dr1 int_{B} dr2 f(r1) g(r2) / |r1 - r2|
  pure real(dp) function beta_sphere_self_coulomb_cont(bk, r_beta, f_vals, g_vals) result(val)
    type(beta_coulomb_kernel_t), intent(in) :: bk
    real(dp),                    intent(in) :: r_beta
    real(dp),                    intent(in) :: f_vals(:), g_vals(:)

    real(dp) :: flm(bk%nylm, bk%n_rad), glm(bk%nylm, bk%n_rad)
    real(dp) :: pf(bk%n_pan), pg(bk%n_pan), qf(bk%n_pan), qg(bk%n_pan)
    real(dp) :: rl, rinv, acc, s_lm, pref_f, pref_g, tmp(bk%p_gl), r5
    integer(i32) :: ir, lm, l, ip, ig, a, b, off, n_ang

    n_ang = bk%n_ang
    do ir = 1_i32, bk%n_rad
      off = (ir - 1_i32) * n_ang
      flm(:, ir) = matmul(bk%ylm_w, f_vals(off + 1_i32 : off + n_ang))
      glm(:, ir) = matmul(bk%ylm_w, g_vals(off + 1_i32 : off + n_ang))
    end do

    acc = 0.0_dp
    do lm = 1_i32, bk%nylm
      l    = bk%lm_l(lm)
      s_lm = 0.0_dp
      do ip = 1_i32, bk%n_pan
        off = (ip - 1_i32) * bk%p_gl
        do a = 1_i32, bk%p_gl
          tmp(a) = 0.0_dp
          do b = 1_i32, bk%p_gl
            tmp(a) = tmp(a) + bk%k_self(a, b, ip, l) * glm(lm, off + b)
          end do
          s_lm = s_lm + flm(lm, off + a) * tmp(a)
        end do
        pf(ip) = 0.0_dp; pg(ip) = 0.0_dp; qf(ip) = 0.0_dp; qg(ip) = 0.0_dp
        do ig = 1_i32, bk%p_gl
          ir   = off + ig
          rl   = bk%r_unit(ir)**l
          rinv = 1.0_dp / (rl * bk%r_unit(ir))
          pf(ip) = pf(ip) + bk%w_unit(ir) * rl   * flm(lm, ir)
          pg(ip) = pg(ip) + bk%w_unit(ir) * rl   * glm(lm, ir)
          qf(ip) = qf(ip) + bk%w_unit(ir) * rinv * flm(lm, ir)
          qg(ip) = qg(ip) + bk%w_unit(ir) * rinv * glm(lm, ir)
        end do
      end do
      pref_f = pf(1); pref_g = pg(1)
      do ip = 2_i32, bk%n_pan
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
    real(dp),                    intent(in) :: x_pts(:,:), w_pts(:), f_vals(:), g_vals(:)

    real(dp) :: cont, disc, wf(bk%npts), wg(bk%npts), dx, dy, dz, r, wfi, wgi
    integer(i32) :: i, j, n

    n    = bk%npts
    cont = beta_sphere_self_coulomb_cont(bk, r_beta, f_vals(1:n), g_vals(1:n))
    wf   = w_pts(1:n) * f_vals(1:n)
    wg   = w_pts(1:n) * g_vals(1:n)
    disc = 0.0_dp
    do i = 1_i32, n - 1_i32
      wfi = wf(i); wgi = wg(i)
      do j = i + 1_i32, n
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
    real(dp),                    intent(in) :: x_pts(:,:), w_pts(:)
    integer(i32),                intent(in) :: k_act
    real(dp),                    intent(in) :: f_mat(:,:), w_act(k_act)

    real(dp) :: cont, disc, wf(bk%npts, k_act), dx, dy, dz, r, acc
    integer(i32) :: i, j, k, n

    n    = bk%npts
    cont = 0.0_dp
    do k = 1_i32, k_act
      cont = cont + w_act(k) * beta_sphere_self_coulomb_cont(bk, r_beta, f_mat(1:n, k), f_mat(1:n, k))
      wf(:, k) = w_pts(1:n) * f_mat(1:n, k)
    end do

    disc = 0.0_dp
    do i = 1_i32, n - 1_i32
      do j = i + 1_i32, n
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

  ! Precompute spherical-harmonic radial expansion flm(nylm, n_rad), panel prefix/suffix inner/outer
  ! moments on unit ball R=1, and total exterior multipole moments mom_ext(nylm) for beta-sphere density f_b.
  pure subroutine beta_prep_potential(bk, r_beta, f_b, flm, pref_in, suff_out, mom_ext)
    type(beta_coulomb_kernel_t), intent(in)  :: bk
    real(dp),                    intent(in)  :: r_beta, f_b(:)
    real(dp),                    intent(out) :: flm(bk%nylm, bk%n_rad)
    real(dp),                    intent(out) :: pref_in(bk%nylm, bk%n_pan)
    real(dp),                    intent(out) :: suff_out(bk%nylm, bk%n_pan)
    real(dp),                    intent(out) :: mom_ext(bk%nylm)

    real(dp) :: p_in(bk%nylm, bk%n_pan), p_out(bk%nylm, bk%n_pan)
    real(dp) :: r_in(0:bk%lmax), r_out(0:bk%lmax), rb_pow(0:bk%lmax), ru
    integer(i32) :: ip, ig, ir, off, lm, l, n_ang

    n_ang = bk%n_ang
    p_in  = 0.0_dp
    p_out = 0.0_dp
    do ip = 1_i32, bk%n_pan
      do ig = 1_i32, bk%p_gl
        ir   = (ip - 1_i32) * bk%p_gl + ig
        off  = (ir - 1_i32) * n_ang
        flm(:, ir) = matmul(bk%ylm_w, f_b(off + 1_i32 : off + n_ang))
        ru = bk%r_unit(ir)
        r_in(0)  = bk%w_unit(ir)
        r_out(0) = bk%w_unit(ir) / ru
        do l = 1_i32, bk%lmax
          r_in(l)  = r_in(l - 1_i32) * ru
          r_out(l) = r_out(l - 1_i32) / ru
        end do
        do lm = 1_i32, bk%nylm
          l = bk%lm_l(lm)
          p_in(lm, ip)  = p_in(lm, ip)  + r_in(l)  * flm(lm, ir)
          p_out(lm, ip) = p_out(lm, ip) + r_out(l) * flm(lm, ir)
        end do
      end do
    end do

    pref_in(:, 1) = 0.0_dp
    do ip = 2_i32, bk%n_pan
      pref_in(:, ip) = pref_in(:, ip - 1_i32) + p_in(:, ip - 1_i32)
    end do
    suff_out(:, bk%n_pan) = 0.0_dp
    do ip = bk%n_pan - 1_i32, 1_i32, -1_i32
      suff_out(:, ip) = suff_out(:, ip + 1_i32) + p_out(:, ip + 1_i32)
    end do

    rb_pow(0) = r_beta * r_beta * r_beta
    do l = 1_i32, bk%lmax
      rb_pow(l) = rb_pow(l - 1_i32) * r_beta
    end do
    do lm = 1_i32, bk%nylm
      l = bk%lm_l(lm)
      mom_ext(lm) = (pref_in(lm, bk%n_pan) + p_in(lm, bk%n_pan)) * rb_pow(l) * bk%l_fac(l)
    end do
  end subroutine beta_prep_potential

  ! Exact unit-ball Lagrange panel-split weights w_in(a, l) for [ta, tp] and w_out(a, l) for [tp, tb]
  ! at normalized radius s = d / r_beta in (0, 1).
  pure subroutine beta_interior_panel_weights(bk, s, ip_hit, w_in, w_out)
    type(beta_coulomb_kernel_t), intent(in)  :: bk
    real(dp),                    intent(in)  :: s
    integer(i32),                intent(out) :: ip_hit
    real(dp),                    intent(out) :: w_in(bk%p_gl, 0:bk%lmax), w_out(bk%p_gl, 0:bk%lmax)

    real(dp) :: tp, ta, tb, dt, tq, uq, rq, wq, l_val(bk%p_gl), r_in(0:bk%lmax), r_out(0:bk%lmax)
    integer(i32) :: ip, iq, l, a

    tp = exp_t_of_r(s)
    ip_hit = bk%n_pan
    do ip = 1_i32, bk%n_pan
      if (tp <= bk%t_pan(ip)) then
        ip_hit = ip; exit
      end if
    end do
    ta = bk%t_pan(ip_hit - 1_i32)
    tb = bk%t_pan(ip_hit)
    dt = tb - ta
    w_in  = 0.0_dp
    w_out = 0.0_dp

    if (tp > ta + 1.0e-15_dp) then
      do iq = 1_i32, BETA_INT_Q
        tq = ta + bk%xq_in(iq) * (tp - ta)
        uq = (tq - ta) / dt
        rq = exp_r_of_t(tq)
        wq = bk%wq_in(iq) * (tp - ta) * exp_dr_dt(tq) * (rq * rq)
        call lagrange_eval(bk%p_gl, bk%xg_gl, uq, l_val)
        r_in(0) = wq
        do l = 1_i32, bk%lmax
          r_in(l) = r_in(l - 1_i32) * rq
        end do
        do l = 0_i32, bk%lmax
          do a = 1_i32, bk%p_gl
            w_in(a, l) = w_in(a, l) + r_in(l) * l_val(a)
          end do
        end do
      end do
    end if

    if (tb > tp + 1.0e-15_dp) then
      do iq = 1_i32, BETA_INT_Q
        tq = tp + bk%xq_in(iq) * (tb - tp)
        uq = (tq - ta) / dt
        rq = exp_r_of_t(tq)
        wq = bk%wq_in(iq) * (tb - tp) * exp_dr_dt(tq) * (rq * rq)
        call lagrange_eval(bk%p_gl, bk%xg_gl, uq, l_val)
        r_out(0) = wq / rq
        do l = 1_i32, bk%lmax
          r_out(l) = r_out(l - 1_i32) / rq
        end do
        do l = 0_i32, bk%lmax
          do a = 1_i32, bk%p_gl
            w_out(a, l) = w_out(a, l) + r_out(l) * l_val(a)
          end do
        end do
      end do
    end if
  end subroutine beta_interior_panel_weights

  ! Evaluate exact beta-sphere potential V(r_ext) at an interior point 0 < d < r_beta
  pure real(dp) function eval_beta_pot_interior(bk, r_beta, s, ylm, ip_hit, w_in, w_out, &
                                                flm, pref_in, suff_out) result(pot)
    type(beta_coulomb_kernel_t), intent(in) :: bk
    real(dp),                    intent(in) :: r_beta, s, ylm(bk%nylm)
    integer(i32),                intent(in) :: ip_hit
    real(dp),                    intent(in) :: w_in(bk%p_gl, 0:bk%lmax), w_out(bk%p_gl, 0:bk%lmax)
    real(dp),                    intent(in) :: flm(bk%nylm, bk%n_rad)
    real(dp),                    intent(in) :: pref_in(bk%nylm, bk%n_pan), suff_out(bk%nylm, bk%n_pan)

    real(dp) :: s_pow(0:bk%lmax), s_inv(0:bk%lmax), m_in, m_out, acc
    integer(i32) :: lm, l, off, a

    s_pow(0) = 1.0_dp
    s_inv(0) = 1.0_dp / s
    do l = 1_i32, bk%lmax
      s_pow(l) = s_pow(l - 1_i32) * s
      s_inv(l) = s_inv(l - 1_i32) / s
    end do

    off = (ip_hit - 1_i32) * bk%p_gl
    acc = 0.0_dp
    do lm = 1_i32, bk%nylm
      l     = bk%lm_l(lm)
      m_in  = pref_in(lm, ip_hit)
      m_out = suff_out(lm, ip_hit)
      do a = 1_i32, bk%p_gl
        m_in  = m_in  + w_in(a, l)  * flm(lm, off + a)
        m_out = m_out + w_out(a, l) * flm(lm, off + a)
      end do
      acc = acc + bk%l_fac(l) * ylm(lm) * (s_inv(l) * m_in + s_pow(l) * m_out)
    end do
    pot = (r_beta * r_beta) * acc
  end function eval_beta_pot_interior

  ! Batched continuous self-Coulomb sum_k w_k * I_cont(B, B; f_k, f_k)
  pure real(dp) function beta_sphere_self_coulomb_cont_batch(bk, r_beta, k_act, f_mat, w_act) result(val)
    type(beta_coulomb_kernel_t), intent(in) :: bk
    real(dp),                    intent(in) :: r_beta
    integer(i32),                intent(in) :: k_act
    real(dp),                    intent(in) :: f_mat(:,:), w_act(k_act)
    integer(i32) :: k, n
    n   = bk%npts
    val = 0.0_dp
    do k = 1_i32, k_act
      val = val + w_act(k) * beta_sphere_self_coulomb_cont(bk, r_beta, f_mat(1:n, k), f_mat(1:n, k))
    end do
  end function beta_sphere_self_coulomb_cont_batch

  ! Exact Coulomb integral (continuous, interior + exterior) between beta-sphere
  ! and any other cell/cloud for K symmetric pair densities.
  pure subroutine beta_sphere_ext_coulomb_cont_batch(bk, center, r_beta, n_ext, x_e, w_e, &
                                                     slot_e, sb_slot, k_act, fb_mat, fe_mat, &
                                                     w_act, j_mat)
    type(beta_coulomb_kernel_t), intent(in)    :: bk
    real(dp),                    intent(in)    :: center(3), r_beta
    integer(i32),                intent(in)    :: n_ext, slot_e(n_ext), sb_slot, k_act
    real(dp),                    intent(in)    :: x_e(3, n_ext), w_e(n_ext)
    real(dp),                    intent(in)    :: fb_mat(:,:), fe_mat(n_ext, k_act), w_act(k_act)
    real(dp),                    intent(inout) :: j_mat(:,:)

    real(dp) :: flm(bk%nylm, bk%n_rad, k_act)
    real(dp) :: pref_in(bk%nylm, bk%n_pan, k_act), suff_out(bk%nylm, bk%n_pan, k_act)
    real(dp) :: mom(bk%nylm, k_act), ylm(bk%nylm)
    real(dp) :: w_in(bk%p_gl, 0:bk%lmax), w_out(bk%p_gl, 0:bk%lmax)
    real(dp) :: d(3), rr, inv_r, r_pow(0:bk%lmax), vb_k(k_act), term
    integer(i32) :: j, k, lm, l, se, ip_hit, n

    n = bk%npts
    do k = 1_i32, k_act
      call beta_prep_potential(bk, r_beta, fb_mat(1:n, k), flm(:, :, k), &
                               pref_in(:, :, k), suff_out(:, :, k), mom(:, k))
    end do

    do j = 1_i32, n_ext
      se = slot_e(j)
      if (se <= 0_i32 .or. abs(w_e(j)) <= 1.0e-30_dp) cycle
      d  = x_e(:, j) - center
      rr = sqrt(d(1)*d(1) + d(2)*d(2) + d(3)*d(3))
      if (rr <= 1.0e-15_dp) cycle
      inv_r = 1.0_dp / rr
      call eval_real_ylm(bk%lmax, d * inv_r, ylm)
      if (rr >= r_beta) then
        r_pow(0) = inv_r
        do l = 1_i32, bk%lmax
          r_pow(l) = r_pow(l - 1_i32) * inv_r
        end do
        vb_k = 0.0_dp
        do lm = 1_i32, bk%nylm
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

  ! Exact Coulomb integral (Direct, interior + exterior) between beta-sphere and any cell
  pure subroutine beta_sphere_ext_coulomb_mat(bk, center, r_beta, f_b, g_b, &
                                              n_ext, x_e, w_e, f_e, g_e, slot_e, sb_slot, j_mat)
    type(beta_coulomb_kernel_t), intent(in)    :: bk
    real(dp),                    intent(in)    :: center(3), r_beta, f_b(:), g_b(:)
    integer(i32),                intent(in)    :: n_ext, slot_e(n_ext), sb_slot
    real(dp),                    intent(in)    :: x_e(3, n_ext), w_e(n_ext), f_e(n_ext), g_e(n_ext)
    real(dp),                    intent(inout) :: j_mat(:,:)

    real(dp) :: flm_f(bk%nylm, bk%n_rad), flm_g(bk%nylm, bk%n_rad)
    real(dp) :: pf_in(bk%nylm, bk%n_pan), pf_out(bk%nylm, bk%n_pan)
    real(dp) :: pg_in(bk%nylm, bk%n_pan), pg_out(bk%nylm, bk%n_pan)
    real(dp) :: mf(bk%nylm), mg(bk%nylm), ylm(bk%nylm)
    real(dp) :: w_in(bk%p_gl, 0:bk%lmax), w_out(bk%p_gl, 0:bk%lmax)
    real(dp) :: d(3), rr, inv_r, r_pow(0:bk%lmax), vb_f, vb_g
    integer(i32) :: j, lm, l, se, ip_hit, n

    n = bk%npts
    call beta_prep_potential(bk, r_beta, f_b(1:n), flm_f, pf_in, pf_out, mf)
    call beta_prep_potential(bk, r_beta, g_b(1:n), flm_g, pg_in, pg_out, mg)

    do j = 1_i32, n_ext
      se = slot_e(j)
      if (se <= 0_i32 .or. abs(w_e(j)) <= 1.0e-30_dp) cycle
      d  = x_e(:, j) - center
      rr = sqrt(d(1)*d(1) + d(2)*d(2) + d(3)*d(3))
      if (rr <= 1.0e-15_dp) cycle
      inv_r = 1.0_dp / rr
      call eval_real_ylm(bk%lmax, d * inv_r, ylm)
      if (rr >= r_beta) then
        r_pow(0) = inv_r
        do l = 1_i32, bk%lmax
          r_pow(l) = r_pow(l - 1_i32) * inv_r
        end do
        vb_f = 0.0_dp; vb_g = 0.0_dp
        do lm = 1_i32, bk%nylm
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
    real(dp),                    intent(in)    :: x_b(:,:), w_b(:), f_b(:), g_b(:)
    integer(i32),                intent(in)    :: n_ext, slot_e(n_ext), sb_slot
    real(dp),                    intent(in)    :: x_e(3, n_ext), w_e(n_ext), f_e(n_ext), g_e(n_ext)
    real(dp),                    intent(inout) :: j_mat(:,:)

    real(dp) :: flm_f(bk%nylm, bk%n_rad), flm_g(bk%nylm, bk%n_rad)
    real(dp) :: pf_in(bk%nylm, bk%n_pan), pf_out(bk%nylm, bk%n_pan)
    real(dp) :: pg_in(bk%nylm, bk%n_pan), pg_out(bk%nylm, bk%n_pan)
    real(dp) :: mf(bk%nylm), mg(bk%nylm), ylm(bk%nylm), wf_b(bk%npts), wg_b(bk%npts)
    real(dp) :: w_in(bk%p_gl, 0:bk%lmax), w_out(bk%p_gl, 0:bk%lmax)
    real(dp) :: d(3), rr, inv_r, r_pow(0:bk%lmax), vb_f, vb_g, disc_f, disc_g, dx, dy, dz, r
    integer(i32) :: i, j, lm, l, se, ip_hit, n

    n = bk%npts
    call beta_prep_potential(bk, r_beta, f_b(1:n), flm_f, pf_in, pf_out, mf)
    call beta_prep_potential(bk, r_beta, g_b(1:n), flm_g, pg_in, pg_out, mg)
    wf_b = w_b(1:n) * f_b(1:n)
    wg_b = w_b(1:n) * g_b(1:n)

    do j = 1_i32, n_ext
      se = slot_e(j)
      if (se <= 0_i32 .or. abs(w_e(j)) <= 1.0e-30_dp) cycle
      d  = x_e(:, j) - center
      rr = sqrt(d(1)*d(1) + d(2)*d(2) + d(3)*d(3))
      if (rr <= 1.0e-15_dp) cycle
      inv_r = 1.0_dp / rr
      call eval_real_ylm(bk%lmax, d * inv_r, ylm)
      if (rr >= r_beta) then
        r_pow(0) = inv_r
        do l = 1_i32, bk%lmax
          r_pow(l) = r_pow(l - 1_i32) * inv_r
        end do
        vb_f = 0.0_dp; vb_g = 0.0_dp
        do lm = 1_i32, bk%nylm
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
      do i = 1_i32, n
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
    real(dp),                    intent(in)    :: x_b(:,:), w_b(:)
    integer(i32),                intent(in)    :: n_ext, slot_e(n_ext), sb_slot, k_act
    real(dp),                    intent(in)    :: x_e(3, n_ext), w_e(n_ext)
    real(dp),                    intent(in)    :: fb_mat(:,:), fe_mat(n_ext, k_act), w_act(k_act)
    real(dp),                    intent(inout) :: j_mat(:,:)

    real(dp) :: flm(bk%nylm, bk%n_rad, k_act)
    real(dp) :: pref_in(bk%nylm, bk%n_pan, k_act), suff_out(bk%nylm, bk%n_pan, k_act)
    real(dp) :: mom(bk%nylm, k_act), wf_b(bk%npts, k_act), ylm(bk%nylm)
    real(dp) :: w_in(bk%p_gl, 0:bk%lmax), w_out(bk%p_gl, 0:bk%lmax)
    real(dp) :: d(3), rr, inv_r, r_pow(0:bk%lmax), vb_k(k_act), disc_k(k_act), dx, dy, dz, r, term
    integer(i32) :: i, j, k, lm, l, se, ip_hit, n

    n = bk%npts
    do k = 1_i32, k_act
      call beta_prep_potential(bk, r_beta, fb_mat(1:n, k), flm(:, :, k), &
                               pref_in(:, :, k), suff_out(:, :, k), mom(:, k))
      wf_b(:, k) = w_b(1:n) * fb_mat(1:n, k)
    end do

    do j = 1_i32, n_ext
      se = slot_e(j)
      if (se <= 0_i32 .or. abs(w_e(j)) <= 1.0e-30_dp) cycle
      d  = x_e(:, j) - center
      rr = sqrt(d(1)*d(1) + d(2)*d(2) + d(3)*d(3))
      if (rr <= 1.0e-15_dp) cycle
      inv_r = 1.0_dp / rr
      call eval_real_ylm(bk%lmax, d * inv_r, ylm)
      if (rr >= r_beta) then
        r_pow(0) = inv_r
        do l = 1_i32, bk%lmax
          r_pow(l) = r_pow(l - 1_i32) * inv_r
        end do
        vb_k = 0.0_dp
        do lm = 1_i32, bk%nylm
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
      do i = 1_i32, n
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
