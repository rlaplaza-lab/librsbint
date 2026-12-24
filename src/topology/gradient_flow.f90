module librsbint_gradient_flow
  use librsbint_kinds,     only: dp, i32, i64
  use librsbint_errors,    only: error_t
  use librsbint_labels,    only: CLASS_OK, CLASS_OUTSIDE, CLASS_AMBIGUOUS, CLASS_INVALID, &
                                 BASIN_OUTSIDE, BASIN_AMBIGUOUS, BASIN_INVALID
  use librsbint_field_api, only: field_t, field_eval_point
  use librsbint_partition, only: partition_t, PART_KIND_ELF
  implicit none
  private

  public :: trace_gradient_ascent

contains

  ! Normalized steepest-ascent RHS: dr/ds = grad(F) / ||grad(F)||
  subroutine eval_unit_grad(fld, r, fval, ugrad, gnorm, err)
    type(field_t), intent(in)  :: fld
    real(dp),      intent(in)  :: r(3)
    real(dp),      intent(out) :: fval, ugrad(3), gnorm
    type(error_t), intent(inout) :: err
    real(dp) :: g(3)

    call field_eval_point(fld, r, fval, grad=g, err=err)
    if (.not. err%is_ok()) then
      ugrad = 0.0_dp; gnorm = 0.0_dp; return
    end if
    gnorm = sqrt(g(1)**2 + g(2)**2 + g(3)**2)
    if (gnorm > 1.0e-30_dp) then
      ugrad = g / gnorm
    else
      ugrad = 0.0_dp
    end if
  end subroutine eval_unit_grad

  ! Adaptive Dormand-Prince RK45 (DOPRI5) steepest-ascent trajectory integrator
  subroutine trace_gradient_ascent(part, r0, basin_id, confidence, status, err, nsteps_out)
    type(partition_t), intent(in)  :: part
    real(dp),          intent(in)  :: r0(3)
    integer(i64),      intent(out) :: basin_id
    real(dp),          intent(out) :: confidence
    integer(i32),      intent(out) :: status
    type(error_t),     intent(inout) :: err
    integer(i32),      intent(out), optional :: nsteps_out

    ! Dormand-Prince 5(4) coefficients
    real(dp), parameter :: A21 = 1.0_dp / 5.0_dp
    real(dp), parameter :: A31 = 3.0_dp / 40.0_dp,       A32 = 9.0_dp / 40.0_dp
    real(dp), parameter :: A41 = 44.0_dp / 45.0_dp,      A42 = -56.0_dp / 15.0_dp,     A43 = 32.0_dp / 9.0_dp
    real(dp), parameter :: A51 = 19372.0_dp / 6561.0_dp, A52 = -25360.0_dp / 2187.0_dp
    real(dp), parameter :: A53 = 64448.0_dp / 6561.0_dp, A54 = -212.0_dp / 729.0_dp
    real(dp), parameter :: A61 = 9017.0_dp / 3168.0_dp,  A62 = -355.0_dp / 33.0_dp
    real(dp), parameter :: A63 = 46732.0_dp / 5247.0_dp, A64 = 49.0_dp / 176.0_dp,     A65 = -5103.0_dp / 18656.0_dp
    real(dp), parameter :: B1  = 35.0_dp / 384.0_dp,     B3  = 500.0_dp / 1113.0_dp
    real(dp), parameter :: B4  = 125.0_dp / 192.0_dp,    B5  = -2187.0_dp / 6784.0_dp, B6  = 11.0_dp / 84.0_dp
    real(dp), parameter :: E1  = 71.0_dp / 57600.0_dp,   E3  = -71.0_dp / 16695.0_dp
    real(dp), parameter :: E4  = 71.0_dp / 1920.0_dp,    E5  = -17253.0_dp / 339200.0_dp
    real(dp), parameter :: E6  = 22.0_dp / 525.0_dp,     E7  = -1.0_dp / 40.0_dp

    real(dp) :: r(3), r_next(3), k1(3), k2(3), k3(3), k4(3), k5(3), k6(3), k7(3)
    real(dp) :: f0, f_try, gn, gn_try, h, err_rk, tol_rk, dmin, dot_to_attr
    real(dp) :: bmin_pad(3), bmax_pad(3), cap2, rcap
    integer(i32) :: step, best_k, stall_cnt

    basin_id   = BASIN_AMBIGUOUS
    confidence = 0.0_dp
    status     = CLASS_AMBIGUOUS
    if (present(nsteps_out)) nsteps_out = 0_i32

    if (.not. associated(part%field) .or. part%nbasins <= 0_i32) then
      basin_id = BASIN_INVALID; status = CLASS_INVALID
      call err%clear(); return
    end if

    r = r0
    rcap = part%capture_radius
    cap2 = rcap * rcap
    bmin_pad = min(part%bbox_min, r0) - 4.0_dp
    bmax_pad = max(part%bbox_max, r0) + 4.0_dp
    tol_rk   = 1.0e-4_dp

    ! Fast check if already inside an attractor capture ball
    call eval_unit_grad(part%field, r, f0, k1, gn, err)
    if (.not. err%is_ok()) return

    if (f0 < part%min_field_val .and. gn < part%grad_tol) then
      basin_id = BASIN_OUTSIDE; status = CLASS_OUTSIDE; confidence = 1.0_dp
      call err%clear(); return
    end if

    call nearest_attractor(part, r, best_k, dmin)
    if (dmin <= 0.5_dp * rcap) then
      basin_id = part%basins(best_k)%id; status = CLASS_OK; confidence = 1.0_dp
      call err%clear(); return
    end if

    h = min(part%step_max, max(part%step_min, 0.25_dp * dmin))
    stall_cnt = 0_i32

    do step = 1_i32, part%max_steps
      if (present(nsteps_out)) nsteps_out = step

      ! Check domain exit
      if (any(r < bmin_pad) .or. any(r > bmax_pad)) then
        basin_id = BASIN_OUTSIDE; status = CLASS_OUTSIDE; confidence = 1.0_dp
        call err%clear(); return
      end if

      ! Check capture into attractor (verify approaching maximum, not stuck at saddle)
      call nearest_attractor(part, r, best_k, dmin)
      if (dmin * dmin <= cap2) then
        dot_to_attr = dot_product(part%basins(best_k)%attractor_pos - r, k1)
        if (dmin <= 0.35_dp * rcap .or. dot_to_attr > 0.2_dp * dmin) then
          basin_id   = part%basins(best_k)%id
          status     = CLASS_OK
          confidence = 1.0_dp
          call err%clear(); return
        end if
      end if

      ! Zero gradient away from any attractor => saddle / separatrix => AMBIGUOUS,
      ! EXCEPT on a saturated single-pair ELF plateau (ELF > 0.999 with tiny gradient
      ! is never a separatrix — basin boundaries sit at ELF saddle minima well below 0.99)
      if (part%kind == PART_KIND_ELF .and. f0 > 0.999_dp .and. gn < 1.0e-6_dp) then
        call nearest_attractor(part, r, best_k, dmin)
        basin_id = part%basins(best_k)%id; status = CLASS_OK; confidence = 0.9_dp
        call err%clear(); return
      end if

      if (gn < part%grad_tol) then
        if (f0 < part%min_field_val) then
          basin_id = BASIN_OUTSIDE; status = CLASS_OUTSIDE; confidence = 0.5_dp
        else if (part%kind == PART_KIND_ELF .and. f0 > 0.99_dp) then
          call nearest_attractor(part, r, best_k, dmin)
          basin_id = part%basins(best_k)%id; status = CLASS_OK; confidence = 0.9_dp
        else
          basin_id = BASIN_AMBIGUOUS; status = CLASS_AMBIGUOUS; confidence = 0.0_dp
        end if
        call err%clear(); return
      end if

      ! Cap step to avoid overshooting nearest attractor
      h = min(h, part%step_max, max(part%step_min, 0.5_dp * dmin))

      ! Dormand-Prince stages
      call eval_unit_grad(part%field, r + h * A21 * k1, f_try, k2, gn_try, err)
      call eval_unit_grad(part%field, r + h * (A31*k1 + A32*k2), f_try, k3, gn_try, err)
      call eval_unit_grad(part%field, r + h * (A41*k1 + A42*k2 + A43*k3), f_try, k4, gn_try, err)
      call eval_unit_grad(part%field, r + h * (A51*k1 + A52*k2 + A53*k3 + A54*k4), f_try, k5, gn_try, err)
      call eval_unit_grad(part%field, r + h * (A61*k1 + A62*k2 + A63*k3 + A64*k4 + A65*k5), f_try, k6, gn_try, err)

      r_next = r + h * (B1*k1 + B3*k3 + B4*k4 + B5*k5 + B6*k6)
      call eval_unit_grad(part%field, r_next, f_try, k7, gn_try, err)
      if (.not. err%is_ok()) return

      err_rk = h * sqrt(sum((E1*k1 + E3*k3 + E4*k4 + E5*k5 + E6*k6 + E7*k7)**2))

      ! Accept step only if RK error is controlled and field does not drop significantly
      if ((err_rk <= tol_rk .and. f_try >= f0 - 1.0e-12_dp * max(1.0_dp, abs(f0))) .or. h <= part%step_min) then
        if (f_try < f0 - 1.0e-10_dp * max(1.0_dp, abs(f0))) then
          ! Downhill even at step_min -> fallback tiny Euler step along k1
          r_next = r + part%step_min * k1
          call eval_unit_grad(part%field, r_next, f_try, k7, gn_try, err)
          if (f_try <= f0) then
            stall_cnt = stall_cnt + 1_i32
            if (stall_cnt >= 5_i32) then
              ! Re-check proximity to any attractor before marking ambiguous
              call nearest_attractor(part, r, best_k, dmin)
              if (dmin <= 1.5_dp * rcap) then
                basin_id = part%basins(best_k)%id; status = CLASS_OK; confidence = 0.8_dp
              else
                basin_id = BASIN_AMBIGUOUS; status = CLASS_AMBIGUOUS; confidence = 0.0_dp
              end if
              call err%clear(); return
            end if
          else
            stall_cnt = 0_i32
          end if
        else
          stall_cnt = 0_i32
        end if

        r  = r_next
        f0 = f_try
        k1 = k7
        gn = gn_try

        ! Step growth controller
        if (err_rk < 0.1_dp * tol_rk) then
          h = min(part%step_max, h * 1.5_dp)
        else
          h = min(part%step_max, h * max(0.5_dp, min(1.5_dp, 0.9_dp * (tol_rk / max(err_rk, 1.0e-30_dp))**0.2_dp)))
        end if
      else
        h = max(part%step_min, h * max(0.2_dp, min(0.5_dp, 0.9_dp * (tol_rk / max(err_rk, 1.0e-30_dp))**0.25_dp)))
      end if
    end do

    ! Max steps reached without capture => AMBIGUOUS
    basin_id   = BASIN_AMBIGUOUS
    status     = CLASS_AMBIGUOUS
    confidence = 0.0_dp
    call err%clear()
  end subroutine trace_gradient_ascent

  pure subroutine nearest_attractor(part, r, best_k, dmin)
    type(partition_t), intent(in)  :: part
    real(dp),          intent(in)  :: r(3)
    integer(i32),      intent(out) :: best_k
    real(dp),          intent(out) :: dmin
    integer(i32) :: k
    real(dp) :: d2, best2

    best_k = 1_i32
    best2  = huge(1.0_dp)
    do k = 1_i32, part%nbasins
      d2 = sum((r - part%basins(k)%attractor_pos)**2)
      if (d2 < best2) then
        best2  = d2
        best_k = k
      end if
    end do
    dmin = sqrt(best2)
  end subroutine nearest_attractor

end module librsbint_gradient_flow
