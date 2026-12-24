module librsbint_derivatives
  use librsbint_kinds, only: dp, i32
  implicit none
  private

  public :: hess6_to_mat3, kinetic_lap_from_tau

contains

  ! Unpack symmetric 6-vector (xx, xy, xz, yy, yz, zz) into 3x3 matrix
  pure subroutine hess6_to_mat3(h6, h3)
    real(dp), intent(in)  :: h6(6)
    real(dp), intent(out) :: h3(3, 3)
    h3(1, 1) = h6(1)
    h3(1, 2) = h6(2); h3(2, 1) = h6(2)
    h3(1, 3) = h6(3); h3(3, 1) = h6(3)
    h3(2, 2) = h6(4)
    h3(2, 3) = h6(5); h3(3, 2) = h6(5)
    h3(3, 3) = h6(6)
  end subroutine hess6_to_mat3

  ! Exact relation between Laplacian kinetic energy density K(r) and positive-definite tau(r):
  !   K(r) = -(1/2) sum D_{mu,nu} chi_mu (lap chi_nu) = tau(r) - (1/4) lap(rho(r))
  pure elemental real(dp) function kinetic_lap_from_tau(tau, lap_rho) result(k_dens)
    real(dp), intent(in) :: tau, lap_rho
    k_dens = tau - 0.25_dp * lap_rho
  end function kinetic_lap_from_tau

end module librsbint_derivatives
