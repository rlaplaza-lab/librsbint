module librsbint_constants
  use librsbint_kinds, only: dp
  implicit none
  private

  real(dp), parameter, public :: PI          = 3.141592653589793238462643383279502884_dp
  real(dp), parameter, public :: TWO_PI      = 2.0_dp * PI
  real(dp), parameter, public :: FOUR_PI     = 4.0_dp * PI
  real(dp), parameter, public :: SQRT_PI     = 1.772453850905516027298167483341145183_dp
  real(dp), parameter, public :: INV_FOUR_PI = 1.0_dp / FOUR_PI

  ! Uniform electron gas kinetic-energy density prefactor:
  ! D_sigma^0 = (3/10) * (6 * pi^2)^(2/3) * rho_sigma^(5/3)
  ! (consistent with positive-definite tau_sigma = (1/2) sum_i |grad phi_i,sigma|^2)
  real(dp), parameter, public :: CF_SPIN_UEG = 0.3_dp * (6.0_dp * PI * PI)**(2.0_dp / 3.0_dp)

  ! CODATA 2018 conversion factors (internal units are always bohr, hartree, e)
  real(dp), parameter, public :: BOHR_TO_ANGSTROM   = 0.529177210903_dp
  real(dp), parameter, public :: ANGSTROM_TO_BOHR   = 1.0_dp / BOHR_TO_ANGSTROM
  real(dp), parameter, public :: HARTREE_TO_KCALMOL = 627.5094740631_dp

  ! Default target octree cell side around nuclei when basis exponent scale is unavailable (bohr)
  real(dp), parameter, public :: DEFAULT_NUC_H_TARGET = 0.35_dp
end module librsbint_constants
