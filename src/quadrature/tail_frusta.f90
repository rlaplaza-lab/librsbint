module librsbint_tail_frusta
  use librsbint_kinds,       only: dp, i32
  use librsbint_gauss_rules, only: gauss_legendre_01
  implicit none
  private

  public :: build_exterior_frusta_rule

contains

  ! Exact inverted-coordinate quadrature over all of R^3 \ [root_min, root_min + root_side]^3
  ! using the 6 semi-infinite pyramidal frusta attached to the 6 faces of the root cube:
  !   u in (0, 1], s in [-1, 1], t in [-1, 1]
  !   x_a = c_a +/- L / u,  x_b = c_b + s * L / u,  x_c = c_c + t * L / u
  !   Jacobian |J| = L^3 / u^4 (smoothly killed by Gaussian/Slater exponential decay as u -> 0+).
  subroutine build_exterior_frusta_rule(root_min, root_side, n_u, n_ang, npts, pts, wts)
    real(dp),     intent(in)  :: root_min(3), root_side
    integer(i32), intent(in)  :: n_u, n_ang
    integer(i32), intent(out) :: npts
    real(dp),     allocatable, intent(out) :: pts(:,:), wts(:)

    real(dp), allocatable :: xu(:), wu(:), xa(:), wa(:)
    real(dp) :: ctr(3), half_l, l3, u, s, t, inv_u, jac_u, w_us, sgn, r_loc(3)
    integer(i32) :: face, a0, a1, a2, iu, is, it, idx

    npts = 6_i32 * n_u * n_ang * n_ang
    allocate(xu(n_u), wu(n_u), xa(n_ang), wa(n_ang), pts(3, npts), wts(npts))
    call gauss_legendre_01(n_u,   xu, wu)
    call gauss_legendre_01(n_ang, xa, wa)

    half_l = 0.5_dp * root_side
    ctr    = root_min + half_l
    l3     = half_l * half_l * half_l

    idx = 0_i32
    do face = 1_i32, 6_i32
      a0  = (face + 1_i32) / 2_i32
      a1  = mod(a0, 3_i32) + 1_i32
      a2  = mod(a0 + 1_i32, 3_i32) + 1_i32
      sgn = merge(-1.0_dp, 1.0_dp, mod(face, 2_i32) == 1_i32)

      do iu = 1_i32, n_u
        ! Smooth logarithmic map v = 1/u = 1 - ln(t) in [1, inf), dv/dt = -1/t, |J| = L^3 * v^2 / t
        u     = xu(iu)
        inv_u = 1.0_dp - log(u)
        ! Map s, t from [0,1] -> [-1,1] adds factor 2*2 = 4
        jac_u = wu(iu) * 4.0_dp * l3 * (inv_u * inv_u / u)
        do is = 1_i32, n_ang
          s    = -1.0_dp + 2.0_dp * xa(is)
          w_us = jac_u * wa(is)
          do it = 1_i32, n_ang
            t = -1.0_dp + 2.0_dp * xa(it)
            r_loc(a0) = ctr(a0) + sgn * half_l * inv_u
            r_loc(a1) = ctr(a1) + s   * half_l * inv_u
            r_loc(a2) = ctr(a2) + t   * half_l * inv_u
            idx = idx + 1_i32
            pts(:, idx) = r_loc
            wts(idx)    = w_us * wa(it)
          end do
        end do
      end do
    end do

    deallocate(xu, wu, xa, wa)
  end subroutine build_exterior_frusta_rule

end module librsbint_tail_frusta
