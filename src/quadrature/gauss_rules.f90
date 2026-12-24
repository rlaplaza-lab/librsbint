module librsbint_gauss_rules
  use librsbint_kinds,     only: dp, i32
  use librsbint_constants, only: PI
  implicit none
  private

  public :: gauss_legendre_1d, gauss_legendre_01
  public :: box_tensor_rule, box_duffy_point_rule

contains

  ! Compute n-point 1D Gauss-Legendre nodes & weights on [-1, 1] to full double precision
  ! via Newton-Raphson on P_n(x) = 0 with cosine initial guesses.
  pure subroutine gauss_legendre_1d(n, x, w)
    integer(i32), intent(in)  :: n
    real(dp),     intent(out) :: x(n), w(n)
    integer(i32) :: m, i, j, iter
    real(dp) :: z, z1, p1, p2, p3, pp

    m = (n + 1_i32) / 2_i32
    do i = 1_i32, m
      z = cos(PI * (real(i, dp) - 0.25_dp) / (real(n, dp) + 0.5_dp))
      do iter = 1_i32, 30_i32
        p1 = 1.0_dp
        p2 = 0.0_dp
        do j = 1_i32, n
          p3 = p2
          p2 = p1
          p1 = (real(2_i32 * j - 1_i32, dp) * z * p2 - real(j - 1_i32, dp) * p3) / real(j, dp)
        end do
        pp = real(n, dp) * (z * p1 - p2) / (z * z - 1.0_dp)
        z1 = z
        z  = z1 - p1 / pp
        if (abs(z - z1) <= 1.0e-15_dp) exit
      end do
      x(i)          = -z
      x(n + 1 - i)  =  z
      w(i)          = 2.0_dp / ((1.0_dp - z * z) * pp * pp)
      w(n + 1 - i)  = w(i)
    end do
  end subroutine gauss_legendre_1d

  ! Gauss-Legendre rule mapped onto [0, 1]
  pure subroutine gauss_legendre_01(n, x, w)
    integer(i32), intent(in)  :: n
    real(dp),     intent(out) :: x(n), w(n)
    call gauss_legendre_1d(n, x, w)
    x = 0.5_dp * (x + 1.0_dp)
    w = 0.5_dp * w
  end subroutine gauss_legendre_01

  ! 3D tensor-product Gauss-Legendre rule on box [xmin, xmax]
  pure subroutine box_tensor_rule(xmin, xmax, order, pts, wts)
    real(dp),     intent(in)  :: xmin(3), xmax(3)
    integer(i32), intent(in)  :: order
    real(dp),     intent(out) :: pts(3, order*order*order), wts(order*order*order)
    real(dp) :: x1(order), w1(order), span(3), wx, wy, wz, xx, yy, zz
    integer(i32) :: ix, iy, iz, idx

    call gauss_legendre_01(order, x1, w1)
    span = xmax - xmin
    idx  = 0_i32
    do iz = 1_i32, order
      zz = xmin(3) + x1(iz) * span(3)
      wz = w1(iz) * span(3)
      do iy = 1_i32, order
        yy = xmin(2) + x1(iy) * span(2)
        wy = w1(iy) * span(2) * wz
        do ix = 1_i32, order
          xx = xmin(1) + x1(ix) * span(1)
          wx = w1(ix) * span(1) * wy
          idx = idx + 1_i32
          pts(1, idx) = xx
          pts(2, idx) = yy
          pts(3, idx) = zz
          wts(idx)    = wx
        end do
      end do
    end do
  end subroutine box_tensor_rule

  ! 6-pyramid Duffy coordinate transformation on box [xmin, xmax] with singular apex r0 inside/on box.
  ! On each non-degenerate pyramid, Jacobian = u^2 * H * base_area analytically cancels 1/|r - r0|.
  ! Returns npts (<= 6 * order^3), pts(3, npts), and standard volume weights wts(npts).
  subroutine box_duffy_point_rule(xmin, xmax, r0, order, npts, pts, wts)
    real(dp),     intent(in)  :: xmin(3), xmax(3), r0(3)
    integer(i32), intent(in)  :: order
    integer(i32), intent(out) :: npts
    real(dp),     allocatable, intent(out) :: pts(:,:), wts(:)

    real(dp) :: x1(order), w1(order), p0(3), h_face, area, u, s, t, wu, ws, wt
    real(dp) :: b_a1, b_b1, b_a2, b_b2, d1, d2, d_axis
    integer(i32) :: face, iu, is, it, max_pts, idx, a0, a1, a2
    real(dp), parameter :: H_TOL = 1.0e-13_dp

    ! Clamp apex into box to guarantee non-negative pyramid heights
    p0 = max(xmin, min(xmax, r0))
    call gauss_legendre_01(order, x1, w1)

    max_pts = 6_i32 * order * order * order
    allocate(pts(3, max_pts), wts(max_pts))
    idx = 0_i32

    ! 6 faces: (-x, +x, -y, +y, -z, +z)
    do face = 1_i32, 6_i32
      a0 = (face + 1_i32) / 2_i32       ! normal axis: 1, 2, or 3
      a1 = mod(a0, 3_i32) + 1_i32       ! tangent axis 1
      a2 = mod(a0 + 1_i32, 3_i32) + 1_i32 ! tangent axis 2

      if (mod(face, 2_i32) == 1_i32) then
        d_axis = xmin(a0) - p0(a0)      ! negative direction
      else
        d_axis = xmax(a0) - p0(a0)      ! positive direction
      end if
      h_face = abs(d_axis)
      if (h_face <= H_TOL) cycle

      b_a1 = xmin(a1); b_b1 = xmax(a1)
      b_a2 = xmin(a2); b_b2 = xmax(a2)
      area = (b_b1 - b_a1) * (b_b2 - b_a2)
      if (area <= 0.0_dp) cycle

      do iu = 1_i32, order
        u  = x1(iu)
        wu = w1(iu) * u * u * h_face * area
        do is = 1_i32, order
          s  = x1(is)
          ws = w1(is) * wu
          d1 = (b_a1 + s * (b_b1 - b_a1)) - p0(a1)
          do it = 1_i32, order
            t  = x1(it)
            wt = w1(it) * ws
            d2 = (b_a2 + t * (b_b2 - b_a2)) - p0(a2)
            idx = idx + 1_i32
            pts(a0, idx) = p0(a0) + u * d_axis
            pts(a1, idx) = p0(a1) + u * d1
            pts(a2, idx) = p0(a2) + u * d2
            wts(idx)     = wt
          end do
        end do
      end do
    end do

    npts = idx
  end subroutine box_duffy_point_rule

end module librsbint_gauss_rules
