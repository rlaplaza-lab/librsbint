module librsbint_multipole_basins
  use librsbint_kinds, only: dp, i32
  implicit none
  private

  public :: eval_regular_solid_harmonics, eval_irregular_solid_harmonics

contains

  ! Regular complex solid harmonics R_{l,m}(r) = r^l P_l^m(cos th) e^{i m phi} / (l+m)!
  pure subroutine eval_regular_solid_harmonics(r, lmax, reg)
    real(dp),     intent(in)  :: r(3)
    integer(i32), intent(in)  :: lmax
    complex(dp),  intent(out) :: reg(0:lmax, -lmax:lmax)

    real(dp) :: x, y, z, r2
    complex(dp) :: xiy
    integer(i32) :: l, m, l2

    reg = (0.0_dp, 0.0_dp)
    x = r(1); y = r(2); z = r(3)
    r2 = x*x + y*y + z*z
    xiy = cmplx(x, y, kind=dp)

    reg(0, 0) = (1.0_dp, 0.0_dp)
    do l = 1_i32, lmax
      reg(l, l) = -(xiy / real(2_i32 * l, dp)) * reg(l - 1_i32, l - 1_i32)
      reg(l, l - 1_i32) = z * reg(l - 1_i32, l - 1_i32)
      l2 = l - 2_i32
      if (l2 >= 0_i32) then
        do m = 0_i32, l2
          reg(l, m) = (real(2_i32 * l - 1_i32, dp) * z * reg(l - 1_i32, m) - &
                       r2 * reg(l2, m)) / real((l - m) * (l + m), dp)
        end do
      end if
      do m = 1_i32, l
        reg(l, -m) = merge(-1.0_dp, 1.0_dp, mod(m, 2_i32) == 1_i32) * conjg(reg(l, m))
      end do
    end do
  end subroutine eval_regular_solid_harmonics

  ! Irregular complex solid harmonics I_{l,m}(R) = (l-m)! P_l^m(cos Th) e^{i m Phi} / R^(l+1)
  pure subroutine eval_irregular_solid_harmonics(r, lmax, irr)
    real(dp),     intent(in)  :: r(3)
    integer(i32), intent(in)  :: lmax
    complex(dp),  intent(out) :: irr(0:lmax, -lmax:lmax)

    real(dp) :: x, y, z, r2, inv_r2, rr
    complex(dp) :: xiy
    integer(i32) :: l, m, l2

    irr = (0.0_dp, 0.0_dp)
    x = r(1); y = r(2); z = r(3)
    r2 = x*x + y*y + z*z
    if (r2 <= 1.0e-30_dp) return
    rr = sqrt(r2)
    inv_r2 = 1.0_dp / r2
    xiy = cmplx(x, y, kind=dp)

    irr(0, 0) = cmplx(1.0_dp / rr, 0.0_dp, kind=dp)
    do l = 1_i32, lmax
      irr(l, l) = -real(2_i32 * l - 1_i32, dp) * xiy * inv_r2 * irr(l - 1_i32, l - 1_i32)
      irr(l, l - 1_i32) = real(2_i32 * l - 1_i32, dp) * z * inv_r2 * irr(l - 1_i32, l - 1_i32)
      l2 = l - 2_i32
      if (l2 >= 0_i32) then
        do m = 0_i32, l2
          irr(l, m) = (real(2_i32 * l - 1_i32, dp) * z * irr(l - 1_i32, m) - &
                       real((l - 1_i32)**2 - m*m, dp) * irr(l2, m)) * inv_r2
        end do
      end if
      do m = 1_i32, l
        irr(l, -m) = merge(-1.0_dp, 1.0_dp, mod(m, 2_i32) == 1_i32) * conjg(irr(l, m))
      end do
    end do
  end subroutine eval_irregular_solid_harmonics

end module librsbint_multipole_basins
