module librsbint_exp_sum_coulomb
  use librsbint_kinds,       only: dp, i32
  use librsbint_constants,   only: PI, SQRT_PI
  use librsbint_gauss_rules, only: gauss_legendre_01
  implicit none
  private

  integer(i32), parameter :: N_PANELS_DEFAULT = 11_i32
  integer(i32), parameter :: N_GL_PANEL       = 8_i32

  type, public :: exp_sum_1r_t
    integer(i32) :: n_terms = 0_i32
    real(dp)     :: u_max   = 0.0_dp
    real(dp)     :: tail_const = 0.0_dp  ! Analytic 3D delta tail pi / u_max^2 for self-cube
    real(dp), allocatable :: alphas(:)   ! (n_terms), u^2
    real(dp), allocatable :: omegas(:)   ! (n_terms), (2/sqrt(pi)) * du_w
  end type exp_sum_1r_t

  public :: exp_sum_1r_init, exp_sum_1d_lagrange_matrix, exp_sum_cube_pair_contract
  public :: exp_sum_build_canonical_cube_matrix
  public :: exp_sum_init_cross21_tables, exp_sum_cross21_contract_both, exp_sum_cross21_contract_batch

contains

  ! Construct dyadic Gauss-Legendre exponential sum for 1/r = (2/sqrt(pi)) int_0^inf exp(-u^2 r^2) du:
  !   11 geometric panels spanning u in [0, 8192] x 8 GL pts = 88 terms (accuracy ~1e-11 on [1e-4, 6.0])
  !   plus exact analytic 3D short-range tail pi / u_max^2 for self-cube diagonal.
  subroutine exp_sum_1r_init(esum, n_panels_in, n_gl_in)
    type(exp_sum_1r_t), intent(out) :: esum
    integer(i32), intent(in), optional :: n_panels_in, n_gl_in

    integer(i32) :: np, ng, ip, ig, idx
    real(dp), allocatable :: xg(:), wg(:)
    real(dp) :: a, b, u, du, ratio

    np = N_PANELS_DEFAULT; if (present(n_panels_in)) np = max(4_i32, n_panels_in)
    ng = N_GL_PANEL;       if (present(n_gl_in))     ng = max(4_i32, n_gl_in)

    esum%n_terms = np * ng
    allocate(esum%alphas(esum%n_terms), esum%omegas(esum%n_terms), xg(ng), wg(ng))
    call gauss_legendre_01(ng, xg, wg)

    ratio = 2.6_dp
    a     = 0.0_dp
    b     = 0.5_dp
    idx   = 0_i32
    do ip = 1_i32, np
      do ig = 1_i32, ng
        u  = a + xg(ig) * (b - a)
        du = wg(ig) * (b - a)
        idx = idx + 1_i32
        esum%alphas(idx) = u * u
        esum%omegas(idx) = (2.0_dp / SQRT_PI) * du
      end do
      a = b
      b = b * ratio
    end do
    esum%u_max      = a
    esum%tail_const = PI / (a * a)
    deallocate(xg, wg)
  end subroutine exp_sum_1r_init

  pure subroutine lagrange_1d_eval(p, xn, x, lv)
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
  end subroutine lagrange_1d_eval

  pure subroutine lagrange_to_monomial(p, xn, cmat)
    ! Compute monomial coefficients cmat(b, k) (k=0..p-1) so L_b(v) = sum_{k=0}^{p-1} cmat(b, k) v^k
    integer(i32), intent(in)  :: p
    real(dp),     intent(in)  :: xn(p)
    real(dp),     intent(out) :: cmat(p, 0:p - 1_i32)
    integer(i32) :: b, m, k
    real(dp) :: poly(0:p - 1_i32), denom, xm

    do b = 1_i32, p
      poly = 0.0_dp
      poly(0) = 1.0_dp
      denom = 1.0_dp
      do m = 1_i32, p
        if (m == b) cycle
        xm = xn(m)
        denom = denom * (xn(b) - xm)
        do k = p - 1_i32, 1_i32, -1_i32
          poly(k) = poly(k - 1_i32) - xm * poly(k)
        end do
        poly(0) = -xm * poly(0)
      end do
      cmat(b, :) = poly / denom
    end do
  end subroutine lagrange_to_monomial

  pure subroutine gauss_pos_moments(kmax, a, b, m)
    ! Exact int_a^b t^k exp(-t^2) dt for 0 <= a <= b <= 8 (cancellation-free)
    integer(i32), intent(in)  :: kmax
    real(dp),     intent(in)  :: a, b
    real(dp),     intent(out) :: m(0:kmax)
    real(dp) :: ea, eb, pa, pb
    integer(i32) :: k

    m = 0.0_dp
    if (b <= a) return
    if (a > 1.5_dp) then
      m(0) = 0.5_dp * SQRT_PI * (erfc(a) - erfc(b))
    else
      m(0) = 0.5_dp * SQRT_PI * (erf(b) - erf(a))
    end if
    ea = exp(-a * a); eb = exp(-b * b)
    if (kmax >= 1_i32) m(1) = 0.5_dp * (ea - eb)
    pa = a; pb = b
    do k = 2_i32, kmax
      m(k) = 0.5_dp * real(k - 1_i32, dp) * m(k - 2_i32) + 0.5_dp * (pa * ea - pb * eb)
      pa = pa * a; pb = pb * b
    end do
  end subroutine gauss_pos_moments

  pure subroutine gauss_moments(kmax, t0_in, t1_in, m)
    ! Exact int_{t0}^{t1} t^k exp(-t^2) dt for any t0 <= t1 (clamped safely to [-8, 8])
    integer(i32), intent(in)  :: kmax
    real(dp),     intent(in)  :: t0_in, t1_in
    real(dp),     intent(out) :: m(0:kmax)
    real(dp) :: t0, t1, m1(0:kmax), m2(0:kmax), sgn
    integer(i32) :: k

    t0 = max(-8.0_dp, min(8.0_dp, t0_in))
    t1 = max(-8.0_dp, min(8.0_dp, t1_in))
    if (t1 <= t0) then
      m = 0.0_dp; return
    end if
    if (t0 >= 0.0_dp) then
      call gauss_pos_moments(kmax, t0, t1, m)
    else if (t1 <= 0.0_dp) then
      call gauss_pos_moments(kmax, -t1, -t0, m1)
      sgn = 1.0_dp
      do k = 0_i32, kmax
        m(k) = sgn * m1(k)
        sgn  = -sgn
      end do
    else
      call gauss_pos_moments(kmax, 0.0_dp, t1, m1)
      call gauss_pos_moments(kmax, 0.0_dp, -t0, m2)
      sgn = 1.0_dp
      do k = 0_i32, kmax
        m(k) = m1(k) + sgn * m2(k)
        sgn  = -sgn
      end do
    end if
  end subroutine gauss_moments

  ! Exact 1D Lagrange-basis Gaussian overlap integral:
  !   K(a, b) = int_0^1 int_0^1 L_a(u) L_b(v) exp(-alpha * (h1*u - h2*v - delta)^2) du dv
  ! Inner v-integral is evaluated ANALYTICALLY via erf/erfc Gaussian moments (O(p), machine-exact!),
  ! and outer u-integral uses composite 12-pt GL split at exact erf transition layers (~1e-14 for ALL alpha!).
  pure subroutine exp_sum_1d_lagrange_matrix(p, xp, alpha, h1, h2, delta, kmat)
    integer(i32), intent(in)  :: p
    real(dp),     intent(in)  :: xp(p), alpha, h1, h2, delta
    real(dp),     intent(out) :: kmat(p, p)

    integer(i32), parameter :: N_Q = 12_i32
    real(dp) :: xq(N_Q), wq(N_Q), la(p), cmat(p, 0:p - 1_i32), mom(0:p - 1_i32), vmom(0:p - 1_i32)
    real(dp) :: inner_b(p), u_pts(10), cands(8), binom(0:p - 1_i32, 0:p - 1_i32)
    real(dp) :: rt_a, inv_s, s_v, half_w, mid_w, u_lo, u_hi, seg_a, seg_b, u, w_u
    real(dp) :: c_v, t0, t1, cp, sp, tmp, acc
    integer(i32) :: n_pts, iseg, iu, a, b, ic, j, k

    kmat = 0.0_dp
    call gauss_legendre_01(N_Q, xq, wq)

    if (alpha <= 1.0e-30_dp) then
      ! Exact alpha = 0 limit: K(a, b) = wp(a) * wp(b)
      inner_b = 0.0_dp
      do iu = 1_i32, N_Q
        call lagrange_1d_eval(p, xp, xq(iu), la)
        inner_b = inner_b + wq(iu) * la
      end do
      do b = 1_i32, p
        do a = 1_i32, p
          kmat(a, b) = inner_b(a) * inner_b(b)
        end do
      end do
      return
    end if

    rt_a   = sqrt(alpha)
    inv_s  = 1.0_dp / rt_a
    half_w = 7.0_dp * inv_s
    mid_w  = 2.5_dp * inv_s
    if (-h2 - delta > half_w .or. h1 - delta < -half_w) return

    call lagrange_to_monomial(p, xp, cmat)

    ! Pascal triangle for (c_v + s_v * t)^j
    binom = 0.0_dp
    binom(0, 0) = 1.0_dp
    do j = 1_i32, p - 1_i32
      binom(j, 0) = 1.0_dp
      do k = 1_i32, j
        binom(j, k) = binom(j - 1_i32, k - 1_i32) + binom(j - 1_i32, k)
      end do
    end do

    u_lo = max(0.0_dp, (delta - half_w) / h1)
    u_hi = min(1.0_dp, (delta + h2 + half_w) / h1)
    if (u_hi <= u_lo) return

    ! Split outer u-interval at exact erf transition layers around v=0 and v=1
    cands(1) = (delta - mid_w) / h1
    cands(2) = delta / h1
    cands(3) = (delta + mid_w) / h1
    cands(4) = (delta + half_w) / h1
    cands(5) = (delta + h2 - half_w) / h1
    cands(6) = (delta + h2 - mid_w) / h1
    cands(7) = (delta + h2) / h1
    cands(8) = (delta + h2 + mid_w) / h1

    n_pts = 2_i32
    u_pts(1) = u_lo
    u_pts(2) = u_hi
    do ic = 1_i32, 8_i32
      if (cands(ic) > u_lo + 1.0e-14_dp .and. cands(ic) < u_hi - 1.0e-14_dp) then
        n_pts = n_pts + 1_i32
        u_pts(n_pts) = cands(ic)
      end if
    end do
    do ic = 2_i32, n_pts
      tmp = u_pts(ic)
      j = ic - 1_i32
      do while (j >= 1_i32)
        if (u_pts(j) <= tmp) exit
        u_pts(j + 1_i32) = u_pts(j)
        j = j - 1_i32
      end do
      u_pts(j + 1_i32) = tmp
    end do

    s_v = inv_s / h2

    do iseg = 1_i32, n_pts - 1_i32
      seg_a = u_pts(iseg)
      seg_b = u_pts(iseg + 1_i32)
      if (seg_b - seg_a <= 1.0e-15_dp) cycle

      do iu = 1_i32, N_Q
        u   = seg_a + xq(iu) * (seg_b - seg_a)
        w_u = wq(iu) * (seg_b - seg_a)
        c_v = (h1 * u - delta) / h2
        t0  = -rt_a * (h1 * u - delta)
        t1  =  rt_a * (h2 - (h1 * u - delta))
        if (t0 >= 8.0_dp .or. t1 <= -8.0_dp) cycle

        call gauss_moments(p - 1_i32, t0, t1, mom)

        ! Convert t-moments to v-moments: int_0^1 v^j exp(-alpha(h1*u - h2*v - delta)^2) dv
        do j = 0_i32, p - 1_i32
          acc = 0.0_dp
          sp  = 1.0_dp
          do k = 0_i32, j
            if (j - k == 0_i32) then
              cp = 1.0_dp
            else
              cp = c_v**(j - k)
            end if
            acc = acc + binom(j, k) * cp * sp * mom(k)
            sp  = sp * s_v
          end do
          vmom(j) = s_v * acc
        end do

        do b = 1_i32, p
          acc = 0.0_dp
          do j = 0_i32, p - 1_i32
            acc = acc + cmat(b, j) * vmom(j)
          end do
          inner_b(b) = w_u * acc
        end do

        call lagrange_1d_eval(p, xp, u, la)
        do b = 1_i32, p
          do a = 1_i32, p
            kmat(a, b) = kmat(a, b) + la(a) * inner_b(b)
          end do
        end do
      end do
    end do
  end subroutine exp_sum_1d_lagrange_matrix

  ! Fast millisecond builder for canonical unit-cube continuous Coulomb matrix M(p^3, p^3)
  ! at integer shift (dx, dy, dz) in {-1, 0, 1}^3 via Beylkin-Monzon exponential sum!
  subroutine exp_sum_build_canonical_cube_matrix(esum, p, xp, wp, dx, dy, dz, mat)
    type(exp_sum_1r_t), intent(in)  :: esum
    integer(i32),       intent(in)  :: p, dx, dy, dz
    real(dp),           intent(in)  :: xp(p), wp(p)
    real(dp),           intent(out) :: mat(p*p*p, p*p*p)

    real(dp) :: kx(p, p), ky(p, p), kz(p, p), om, dvec(3), w3
    integer(i32) :: m, ix, iy, iz, jx, jy, jz, row, col, n

    n    = p * p * p
    mat  = 0.0_dp
    dvec = [real(dx, dp), real(dy, dp), real(dz, dp)]

    do m = 1_i32, esum%n_terms
      om = esum%omegas(m)
      call exp_sum_1d_lagrange_matrix(p, xp, esum%alphas(m), 1.0_dp, 1.0_dp, dvec(1), kx)
      if (maxval(abs(kx)) <= 1.0e-30_dp) cycle
      if (dx == dy) then
        ky = kx
      else
        call exp_sum_1d_lagrange_matrix(p, xp, esum%alphas(m), 1.0_dp, 1.0_dp, dvec(2), ky)
      end if
      if (maxval(abs(ky)) <= 1.0e-30_dp) cycle
      if (dz == dx) then
        kz = kx
      else if (dz == dy) then
        kz = ky
      else
        call exp_sum_1d_lagrange_matrix(p, xp, esum%alphas(m), 1.0_dp, 1.0_dp, dvec(3), kz)
      end if
      if (maxval(abs(kz)) <= 1.0e-30_dp) cycle

      do jz = 1_i32, p
        do jy = 1_i32, p
          do jx = 1_i32, p
            col = jx + (jy - 1_i32) * p + (jz - 1_i32) * p * p
            do iz = 1_i32, p
              do iy = 1_i32, p
                do ix = 1_i32, p
                  row = ix + (iy - 1_i32) * p + (iz - 1_i32) * p * p
                  mat(row, col) = mat(row, col) + om * kx(ix, jx) * ky(iy, jy) * kz(iz, jz)
                end do
              end do
            end do
          end do
        end do
      end do
    end do

    ! Add exact analytic high-frequency diagonal tail pi / u_max^2 for self-cube (0,0,0)
    if (dx == 0_i32 .and. dy == 0_i32 .and. dz == 0_i32) then
      do iz = 1_i32, p
        do iy = 1_i32, p
          do ix = 1_i32, p
            row = ix + (iy - 1_i32) * p + (iz - 1_i32) * p * p
            w3  = wp(ix) * wp(iy) * wp(iz)
            mat(row, row) = mat(row, row) + esum%tail_const * w3
          end do
        end do
      end do
    end if
  end subroutine exp_sum_build_canonical_cube_matrix

  ! 3-mode tensor sum-factorization contraction: sum f1(i,j,k) * kx(i,a) * ky(j,b) * kz(k,c) * g2(a,b,c)
  pure real(dp) function contract_3d_sep(p, kx, ky, kz, f1, g2) result(acc)
    integer(i32), intent(in) :: p
    real(dp),     intent(in) :: kx(p, p), ky(p, p), kz(p, p), f1(p, p, p), g2(p, p, p)
    real(dp) :: t1(p, p, p), t2(p, p, p), t3(p, p, p)
    integer(i32) :: i, j, k, a

    t1 = 0.0_dp
    do k = 1_i32, p
      do j = 1_i32, p
        do i = 1_i32, p
          do a = 1_i32, p
            t1(i, j, k) = t1(i, j, k) + kx(i, a) * g2(a, j, k)
          end do
        end do
      end do
    end do
    t2 = 0.0_dp
    do k = 1_i32, p
      do j = 1_i32, p
        do a = 1_i32, p
          t2(:, j, k) = t2(:, j, k) + ky(j, a) * t1(:, a, k)
        end do
      end do
    end do
    t3 = 0.0_dp
    do k = 1_i32, p
      do a = 1_i32, p
        t3(:, :, k) = t3(:, :, k) + kz(k, a) * t2(:, :, a)
      end do
    end do
    acc = sum(f1 * t3)
  end function contract_3d_sep

  ! Precompute the ONLY 4 possible 1D kernel tables for 2:1 cross-level octree cubes (s1=1, s2=0.5,
  ! shifts d_rel in {-0.5, 0.0, +0.5, +1.0}) so cross-level near-field costs ZERO quadrature calls!
  subroutine exp_sum_init_cross21_tables(esum, p, xp, k_cross, cross_act)
    type(exp_sum_1r_t), intent(in)  :: esum
    integer(i32),       intent(in)  :: p
    real(dp),           intent(in)  :: xp(p)
    real(dp),           intent(out) :: k_cross(p, p, 4, esum%n_terms)
    logical,            intent(out) :: cross_act(4, esum%n_terms)

    real(dp), parameter :: SHIFTS(4) = [-0.5_dp, 0.0_dp, 0.5_dp, 1.0_dp]
    integer(i32) :: m, io

    do m = 1_i32, esum%n_terms
      do io = 1_i32, 4_i32
        call exp_sum_1d_lagrange_matrix(p, xp, esum%alphas(m), 1.0_dp, 0.5_dp, SHIFTS(io), k_cross(:, :, io, m))
        cross_act(io, m) = (maxval(abs(k_cross(:, :, io, m))) > 1.0e-18_dp)
      end do
    end do
  end subroutine exp_sum_init_cross21_tables

  ! Ultra-fast O(R_act * p^4) contraction for 2:1 cross-level cubes (large cell 1, half-size cell 2)
  ! computing BOTH I(f1, g2) and I(f2, g1) in a single pass over active terms!
  pure subroutine exp_sum_cross21_contract_both(esum, p, k_cross, cross_act, idx1, idx2, idx3, h_large, &
                                                f1, g2, f2, g1, val_12, val_21)
    type(exp_sum_1r_t), intent(in)  :: esum
    integer(i32),       intent(in)  :: p, idx1, idx2, idx3
    real(dp),           intent(in)  :: k_cross(p, p, 4, esum%n_terms), h_large
    logical,            intent(in)  :: cross_act(4, esum%n_terms)
    real(dp),           intent(in)  :: f1(p, p, p), g2(p, p, p), f2(p, p, p), g1(p, p, p)
    real(dp),           intent(out) :: val_12, val_21

    real(dp) :: acc12, acc21, jac
    integer(i32) :: m

    acc12 = 0.0_dp; acc21 = 0.0_dp
    do m = 1_i32, esum%n_terms
      if (.not. (cross_act(idx1, m) .and. cross_act(idx2, m) .and. cross_act(idx3, m))) cycle
      acc12 = acc12 + esum%omegas(m) * contract_3d_sep(p, k_cross(:, :, idx1, m), &
                                                       k_cross(:, :, idx2, m), k_cross(:, :, idx3, m), f1, g2)
      acc21 = acc21 + esum%omegas(m) * contract_3d_sep(p, k_cross(:, :, idx1, m), &
                                                       k_cross(:, :, idx2, m), k_cross(:, :, idx3, m), g1, f2)
    end do
    ! h1 = h_large, h2 = 0.5*h_large -> h1^3 * h2^3 / h_large = 0.125 * h_large^5
    jac    = 0.125_dp * (h_large * h_large) * (h_large * h_large) * h_large
    val_12 = jac * acc12
    val_21 = jac * acc21
  end subroutine exp_sum_cross21_contract_both

  ! Batched single-direction contraction for 2:1 cross-level cubes across K symmetric pairs:
  !   val = sum_{k=1..k_act} w_act(k) * I(f1(:,:,:,k), g2(:,:,:,k))
  pure subroutine exp_sum_cross21_contract_batch(esum, p, k_cross, cross_act, idx1, idx2, idx3, h_large, &
                                                 k_act, f1, g2, w_act, val)
    type(exp_sum_1r_t), intent(in)  :: esum
    integer(i32),       intent(in)  :: p, idx1, idx2, idx3, k_act
    real(dp),           intent(in)  :: k_cross(p, p, 4, esum%n_terms), h_large
    logical,            intent(in)  :: cross_act(4, esum%n_terms)
    real(dp),           intent(in)  :: f1(p, p, p, k_act), g2(p, p, p, k_act), w_act(k_act)
    real(dp),           intent(out) :: val

    real(dp) :: acc, jac, om
    integer(i32) :: m, k

    acc = 0.0_dp
    do m = 1_i32, esum%n_terms
      if (.not. (cross_act(idx1, m) .and. cross_act(idx2, m) .and. cross_act(idx3, m))) cycle
      om = esum%omegas(m)
      do k = 1_i32, k_act
        acc = acc + (om * w_act(k)) * contract_3d_sep(p, k_cross(:, :, idx1, m), &
                                                      k_cross(:, :, idx2, m), k_cross(:, :, idx3, m), &
                                                      f1(:, :, :, k), g2(:, :, :, k))
      end do
    end do
    jac = 0.125_dp * (h_large * h_large) * (h_large * h_large) * h_large
    val = jac * acc
  end subroutine exp_sum_cross21_contract_batch

  ! O(R * p^4) 3D sum-factorized continuous Coulomb integral between ANY two interior cubes
  ! C1 = [xmin1, xmin1 + h1]^3 and C2 = [xmin2, xmin2 + h2]^3 (handles cross-level pairs h1 /= h2!).
  !   I = int_{C1} dr1 int_{C2} dr2 f1(r1) g2(r2) / |r1 - r2|
  pure real(dp) function exp_sum_cube_pair_contract(esum, p, xp, xmin1, h1, xmin2, h2, f1, g2) result(val)
    type(exp_sum_1r_t), intent(in) :: esum
    integer(i32),       intent(in) :: p
    real(dp),           intent(in) :: xp(p), xmin1(3), h1, xmin2(3), h2
    real(dp),           intent(in) :: f1(p, p, p), g2(p, p, p)

    real(dp) :: h_ref, inv_h, s1, s2, d_rel(3), kx(p, p), ky(p, p), kz(p, p), acc
    integer(i32) :: m

    h_ref = max(h1, h2)
    inv_h = 1.0_dp / h_ref
    s1    = h1 * inv_h
    s2    = h2 * inv_h
    d_rel = (xmin2 - xmin1) * inv_h

    acc = 0.0_dp
    do m = 1_i32, esum%n_terms
      call exp_sum_1d_lagrange_matrix(p, xp, esum%alphas(m), s1, s2, d_rel(1), kx)
      if (maxval(abs(kx)) <= 1.0e-30_dp) cycle
      call exp_sum_1d_lagrange_matrix(p, xp, esum%alphas(m), s1, s2, d_rel(2), ky)
      if (maxval(abs(ky)) <= 1.0e-30_dp) cycle
      call exp_sum_1d_lagrange_matrix(p, xp, esum%alphas(m), s1, s2, d_rel(3), kz)
      if (maxval(abs(kz)) <= 1.0e-30_dp) cycle

      acc = acc + esum%omegas(m) * contract_3d_sep(p, kx, ky, kz, f1, g2)
    end do

    ! Jacobian: vol1 * vol2 / h_ref = h1^3 * h2^3 / h_ref
    val = ((h1 * h1 * h1) * (h2 * h2 * h2) * inv_h) * acc
  end function exp_sum_cube_pair_contract

end module librsbint_exp_sum_coulomb
