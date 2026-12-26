module librsbint_gauss_rules
  use librsbint_kinds,     only: dp, i32
  use librsbint_constants, only: PI
  implicit none
  private

  real(dp), parameter :: GL1_X(1) = [0.5_dp]
  real(dp), parameter :: GL1_W(1) = [1.0_dp]
  real(dp), parameter :: GL2_X(2) = [2.11324865405187134e-01_dp, 7.88675134594812866e-01_dp]
  real(dp), parameter :: GL2_W(2) = [0.5_dp, 0.5_dp]
  real(dp), parameter :: GL3_X(3) = [1.12701665379258298e-01_dp, 0.5_dp, 8.87298334620741702e-01_dp]
  real(dp), parameter :: GL3_W(3) = [2.77777777777777846e-01_dp, 4.44444444444444420e-01_dp, 2.77777777777777846e-01_dp]
  real(dp), parameter :: GL4_X(4) = [6.94318442029737137e-02_dp, 3.30009478207571871e-01_dp, &
                                     6.69990521792428129e-01_dp, 9.30568155797026231e-01_dp]
  real(dp), parameter :: GL4_W(4) = [1.73927422568726786e-01_dp, 3.26072577431273214e-01_dp, &
                                     3.26072577431273214e-01_dp, 1.73927422568726786e-01_dp]
  real(dp), parameter :: GL5_X(5) = [4.69100770306680181e-02_dp, 2.30765344947158446e-01_dp, 0.5_dp, &
                                     7.69234655052841498e-01_dp, 9.53089922969331926e-01_dp]
  real(dp), parameter :: GL5_W(5) = [1.18463442528094640e-01_dp, 2.39314335249683152e-01_dp, 2.84444444444444333e-01_dp, &
                                     2.39314335249683152e-01_dp, 1.18463442528094640e-01_dp]
  real(dp), parameter :: GL6_X(6) = [3.37652428984240305e-02_dp, 1.69395306766867759e-01_dp, &
                                     3.80690406958401562e-01_dp, 6.19309593041598494e-01_dp, &
                                     8.30604693233132241e-01_dp, 9.66234757101575914e-01_dp]
  real(dp), parameter :: GL6_W(6) = [8.56622461895851367e-02_dp, 1.80380786524069359e-01_dp, &
                                     2.33956967286345519e-01_dp, 2.33956967286345519e-01_dp, &
                                     1.80380786524069359e-01_dp, 8.56622461895851367e-02_dp]

  public :: gauss_legendre_01, box_tensor_rule, box_duffy_point_rule

contains

  pure subroutine gauss_legendre_1d(n, x, w)
    integer(i32), intent(in)  :: n
    real(dp),     intent(out) :: x(n), w(n)
    integer(i32), parameter :: MAX_NR_ITER = 30_i32
    real(dp),     parameter :: NR_TOL      = 1.0e-15_dp
    integer(i32) :: m, i, j, iter
    real(dp) :: z, z1, p1, p2, p3, pp

    m = (n + 1_i32) / 2_i32
    do i = 1_i32, m
      z = cos(PI * (real(i, dp) - 0.25_dp) / (real(n, dp) + 0.5_dp))
      do iter = 1_i32, MAX_NR_ITER
        p1 = 1.0_dp
        p2 = 0.0_dp
        do j = 1_i32, n
          p3 = p2; p2 = p1
          p1 = (real(2_i32 * j - 1_i32, dp) * z * p2 - real(j - 1_i32, dp) * p3) / real(j, dp)
        end do
        pp = real(n, dp) * (z * p1 - p2) / (z * z - 1.0_dp)
        z1 = z
        z  = z1 - p1 / pp
        if (abs(z - z1) <= NR_TOL) exit
      end do
      x(i)         = -z
      x(n + 1 - i) =  z
      w(i)         = 2.0_dp / ((1.0_dp - z * z) * pp * pp)
      w(n + 1 - i) = w(i)
    end do
  end subroutine gauss_legendre_1d

  ! Gauss-Legendre rule mapped onto [0, 1] (fast pure lookup table for common orders 1..6)
  pure subroutine gauss_legendre_01(n, x, w)
    integer(i32), intent(in)  :: n
    real(dp),     intent(out) :: x(n), w(n)
    select case (n)
    case (1_i32); x = GL1_X; w = GL1_W
    case (2_i32); x = GL2_X; w = GL2_W
    case (3_i32); x = GL3_X; w = GL3_W
    case (4_i32); x = GL4_X; w = GL4_W
    case (5_i32); x = GL5_X; w = GL5_W
    case (6_i32); x = GL6_X; w = GL6_W
    case default
      call gauss_legendre_1d(n, x, w)
      x = 0.5_dp * (x + 1.0_dp)
      w = 0.5_dp * w
    end select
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
  subroutine box_duffy_point_rule(xmin, xmax, r0, order, npts, pts, wts)
    real(dp),     intent(in)  :: xmin(3), xmax(3), r0(3)
    integer(i32), intent(in)  :: order
    integer(i32), intent(out) :: npts
    real(dp),     allocatable, intent(out) :: pts(:,:), wts(:)

    real(dp), allocatable :: x1(:), w1(:)
    real(dp) :: p0(3), h_face, area, u, s, t, wu, ws, wt
    real(dp) :: b_a1, b_b1, b_a2, b_b2, d1, d2, d_axis
    integer(i32) :: face, iu, is, it, max_pts, idx, a0, a1, a2, istat
    real(dp), parameter :: H_TOL = 1.0e-13_dp

    npts = 0_i32
    if (order <= 0_i32) then
      allocate(pts(3, 1), wts(1))
      pts = 0.0_dp; wts = 0.0_dp
      return
    end if

    max_pts = 6_i32 * order * order * order
    allocate(x1(order), w1(order), pts(3, max_pts), wts(max_pts), stat=istat)
    if (istat /= 0) then
      if (allocated(x1))  deallocate(x1)
      if (allocated(w1))  deallocate(w1)
      if (allocated(pts)) deallocate(pts)
      if (allocated(wts)) deallocate(wts)
      allocate(pts(3, 1), wts(1))
      pts = 0.0_dp; wts = 0.0_dp
      return
    end if

    p0 = max(xmin, min(xmax, r0))
    call gauss_legendre_01(order, x1, w1)
    idx = 0_i32

    do face = 1_i32, 6_i32
      a0 = (face + 1_i32) / 2_i32
      a1 = mod(a0, 3_i32) + 1_i32
      a2 = mod(a0 + 1_i32, 3_i32) + 1_i32

      if (mod(face, 2_i32) == 1_i32) then
        d_axis = xmin(a0) - p0(a0)
      else
        d_axis = xmax(a0) - p0(a0)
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
    if (npts < max_pts) then
      pts(:, npts + 1_i32:max_pts) = 0.0_dp
      wts(npts + 1_i32:max_pts)    = 0.0_dp
    end if
    deallocate(x1, w1)
  end subroutine box_duffy_point_rule

end module librsbint_gauss_rules
