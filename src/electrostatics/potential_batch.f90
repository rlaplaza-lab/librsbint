module librsbint_potential_batch
  use librsbint_kinds,     only: dp, i32, i64
  use librsbint_errors,    only: error_t
  use librsbint_labels,    only: CLASS_OK
  use librsbint_adaptive,  only: quadrature_t
  use librsbint_nearfield, only: UNIT_CUBE_COULOMB_CONST
  implicit none
  private

  public :: eval_electrostatic_potential_batch

contains

  ! Direct electrostatic potential at arbitrary target points:
  !   V(r_t) = integral rho(r_s) / |r_t - r_s| dr_s
  ! Uses continuous sub-cube self-potential estimate if r_t coincides with a quadrature node.
  subroutine eval_electrostatic_potential_batch(quad, rho_vals, targets, pot, err)
    type(quadrature_t), intent(in)  :: quad
    real(dp),           intent(in)  :: rho_vals(:)
    real(dp),           intent(in)  :: targets(:,:)  ! (3, ntarg)
    real(dp),           intent(out) :: pot(:)        ! (ntarg)
    type(error_t),      intent(inout) :: err

    integer(i32) :: ntarg, t
    integer(i64) :: q
    real(dp) :: dx, dy, dz, r, acc, h_eq

    ntarg = size(targets, 2, kind=i32)
    pot   = 0.0_dp
    if (ntarg <= 0_i32 .or. quad%nq <= 0_i64) then
      call err%clear(); return
    end if

    !$omp parallel do default(none) shared(quad, rho_vals, targets, pot, ntarg) &
    !$omp private(t, q, dx, dy, dz, r, acc, h_eq) schedule(static)
    do t = 1_i32, ntarg
      acc = 0.0_dp
      do q = 1_i64, quad%nq
        if (quad%status(q) /= CLASS_OK .or. quad%basin_id(q) <= 0_i64) cycle
        dx = targets(1, t) - quad%x(1, q)
        dy = targets(2, t) - quad%x(2, q)
        dz = targets(3, t) - quad%x(3, q)
        r = sqrt(dx*dx + dy*dy + dz*dz)
        h_eq = quad%w(q)**(1.0_dp / 3.0_dp)
        if (r > 0.25_dp * h_eq) then
          acc = acc + quad%w(q) * rho_vals(q) / r
        else
          ! Continuous average self-potential of sub-cube of volume w_q
          acc = acc + UNIT_CUBE_COULOMB_CONST * (quad%w(q)**(2.0_dp / 3.0_dp)) * rho_vals(q)
        end if
      end do
      pot(t) = acc
    end do
    !$omp end parallel do

    call err%clear()
  end subroutine eval_electrostatic_potential_batch

end module librsbint_potential_batch
