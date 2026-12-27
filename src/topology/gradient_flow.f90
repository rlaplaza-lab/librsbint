module librsbint_gradient_flow
  use librsbint_kinds,     only: dp, i32, i64
  use librsbint_errors,    only: error_t, LIBRSBINT_ERR_ALLOC
  use librsbint_labels,    only: CLASS_OK, CLASS_OUTSIDE, CLASS_AMBIGUOUS, CLASS_INVALID, &
                                 BASIN_OUTSIDE, BASIN_AMBIGUOUS, BASIN_INVALID
  use librsbint_cell,      only: octree_lookup_t, octree_lookup_interior_basin
  use librsbint_field_api, only: field_t, field_eval_flow_batch
  use librsbint_partition, only: partition_t, PART_KIND_ELF
  implicit none
  private

  real(dp), parameter :: GRAD_ZERO_EPS   = 1.0e-30_dp
  real(dp), parameter :: RK45_TOL        = 1.0e-4_dp
  real(dp), parameter :: BBOX_ESCAPE_PAD = 4.0_dp
  integer(i32), parameter :: MAX_STALL_STEPS = 5_i32

  public :: trace_gradient_ascent_batch

contains

  subroutine eval_unit_flow_grad_batch(fld, pts, npts, fvals, pvals, ugrads, gnorms, err)
    type(field_t), intent(in)  :: fld
    integer(i32),  intent(in)  :: npts
    real(dp),      intent(in)  :: pts(3, npts)
    real(dp),      intent(out) :: fvals(npts), pvals(npts), ugrads(3, npts), gnorms(npts)
    type(error_t), intent(inout) :: err
    real(dp), allocatable :: g(:,:)
    real(dp) :: gn
    integer(i32) :: q

    allocate(g(3, npts))
    call field_eval_flow_batch(fld, pts, fvals, flow_grad=g, phys_val=pvals, err=err)
    if (.not. err%is_ok()) then
      ugrads = 0.0_dp; gnorms = 0.0_dp; pvals = 0.0_dp
      deallocate(g)
      return
    end if
    do q = 1_i32, npts
      gn = sqrt(g(1, q)**2 + g(2, q)**2 + g(3, q)**2)
      gnorms(q) = gn
      if (gn > GRAD_ZERO_EPS) then
        ugrads(:, q) = g(:, q) / gn
      else
        ugrads(:, q) = 0.0_dp
      end if
    end do
    deallocate(g)
  end subroutine eval_unit_flow_grad_batch

  ! Vectorized batch Dormand-Prince RK45 steepest-ascent integrator on the monotone-conditioned
  ! flow field (ln rho for QTAIM, -asinh(chi) for ELF), with certified trapping-ball capture
  ! and optional O(log N) octree interior-cell short-circuiting.
  subroutine trace_gradient_ascent_batch(part, pts, npts, basin_ids, confidences, statuses, err, &
                                         nsteps_out, lut)
    type(partition_t),     intent(in)    :: part
    integer(i32),          intent(in)    :: npts
    real(dp),              intent(in)    :: pts(3, npts)
    integer(i64),          intent(out)   :: basin_ids(npts)
    real(dp),              intent(out)   :: confidences(npts)
    integer(i32),          intent(out)   :: statuses(npts)
    type(error_t),         intent(inout) :: err
    integer(i32),          intent(out), optional :: nsteps_out(npts)
    type(octree_lookup_t), intent(in),  optional :: lut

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

    integer(i32) :: n_act, n_next, ia, q, step, best_k, istat
    integer(i64) :: lut_bid
    real(dp) :: rcap, cap2, dmin, rtrap, dot_to_attr, err_rk, gnm
    real(dp) :: p_eu(3, 1), f_eu(1), pv_eu(1), k_eu(3, 1), gn_eu(1)
    real(dp),     allocatable :: r(:,:), k1(:,:), f0(:), p0(:), gn(:), h(:), bmin_pad(:,:), bmax_pad(:,:)
    integer(i32), allocatable :: stall_cnt(:), act(:), next_act(:)
    real(dp),     allocatable :: p_stage(:,:), v_stage(:), pv_stage(:), g_stage(:,:)
    real(dp),     allocatable :: k2(:,:), k3(:,:), k4(:,:), k5(:,:), k6(:,:), k7(:,:), r_next(:,:), f_try(:), p_try(:), gn_try(:)
    logical :: use_lut, lut_hit

    basin_ids   = BASIN_AMBIGUOUS
    confidences = 0.0_dp
    statuses    = CLASS_AMBIGUOUS
    if (present(nsteps_out)) nsteps_out = 0_i32
    if (npts <= 0_i32) then
      call err%clear(); return
    end if
    if (.not. associated(part%field) .or. part%nbasins <= 0_i32) then
      basin_ids = BASIN_INVALID; statuses = CLASS_INVALID
      call err%clear(); return
    end if

    use_lut = .false.
    if (present(lut)) use_lut = lut%ready

    rcap = part%capture_radius
    cap2 = rcap * rcap

    allocate(r(3, npts), k1(3, npts), f0(npts), p0(npts), gn(npts), h(npts), &
             bmin_pad(3, npts), bmax_pad(3, npts), &
             stall_cnt(npts), act(npts), next_act(npts), &
             p_stage(3, npts), v_stage(npts), pv_stage(npts), g_stage(3, npts), &
             k2(3, npts), k3(3, npts), k4(3, npts), k5(3, npts), k6(3, npts), k7(3, npts), &
             r_next(3, npts), f_try(npts), p_try(npts), gn_try(npts), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate RK45 gradient flow workspace")
      return
    end if
    r         = pts
    stall_cnt = 0_i32

    ! Pre-filter points already inside a certified interior octree cell or certified trapping ball
    n_act = 0_i32
    do q = 1_i32, npts
      if (use_lut) then
        call octree_lookup_interior_basin(lut, r(:, q), lut_hit, lut_bid)
        if (lut_hit) then
          basin_ids(q) = lut_bid; statuses(q) = CLASS_OK; confidences(q) = 1.0_dp
          cycle
        end if
      end if
      call nearest_attractor(part, r(:, q), best_k, dmin)
      rtrap = max(0.5_dp * rcap, part%basins(best_k)%trap_radius)
      if (dmin <= rtrap) then
        basin_ids(q) = part%basins(best_k)%id; statuses(q) = CLASS_OK; confidences(q) = 1.0_dp
        cycle
      end if
      n_act = n_act + 1_i32
      act(n_act) = q
      p_stage(:, n_act) = r(:, q)
    end do

    if (n_act == 0_i32) then
      deallocate(r, k1, f0, p0, gn, h, bmin_pad, bmax_pad, stall_cnt, act, next_act, &
                 p_stage, v_stage, pv_stage, g_stage, k2, k3, k4, k5, k6, k7, r_next, f_try, p_try, gn_try)
      call err%clear(); return
    end if

    call field_eval_flow_batch(part%field, p_stage(:, 1:n_act), v_stage(1:n_act), &
                               flow_grad=g_stage(:, 1:n_act), phys_val=pv_stage(1:n_act), err=err)
    if (.not. err%is_ok()) then
      deallocate(r, k1, f0, p0, gn, h, bmin_pad, bmax_pad, stall_cnt, act, next_act, &
                 p_stage, v_stage, pv_stage, g_stage, k2, k3, k4, k5, k6, k7, r_next, f_try, p_try, gn_try)
      return
    end if

    n_next = 0_i32
    do ia = 1_i32, n_act
      q = act(ia)
      bmin_pad(:, q) = min(part%bbox_min, pts(:, q)) - BBOX_ESCAPE_PAD
      bmax_pad(:, q) = max(part%bbox_max, pts(:, q)) + BBOX_ESCAPE_PAD
      f0(q) = v_stage(ia)
      p0(q) = pv_stage(ia)
      gnm   = sqrt(g_stage(1, ia)**2 + g_stage(2, ia)**2 + g_stage(3, ia)**2)
      gn(q) = gnm
      if (gnm > GRAD_ZERO_EPS) then
        k1(:, q) = g_stage(:, ia) / gnm
      else
        k1(:, q) = 0.0_dp
      end if

      if (p0(q) < part%min_field_val .and. gn(q) < part%grad_tol) then
        basin_ids(q) = BASIN_OUTSIDE; statuses(q) = CLASS_OUTSIDE; confidences(q) = 1.0_dp
        cycle
      end if
      call nearest_attractor(part, r(:, q), best_k, dmin)
      h(q) = min(part%step_max, max(part%step_min, 0.25_dp * dmin))
      n_next = n_next + 1_i32
      next_act(n_next) = q
    end do
    n_act = n_next
    if (n_act > 0_i32) act(1:n_act) = next_act(1:n_act)

    do step = 1_i32, part%max_steps
      if (n_act == 0_i32) exit

      n_next = 0_i32
      do ia = 1_i32, n_act
        q = act(ia)
        if (present(nsteps_out)) nsteps_out(q) = step
        if (any(r(:, q) < bmin_pad(:, q)) .or. any(r(:, q) > bmax_pad(:, q))) then
          basin_ids(q) = BASIN_OUTSIDE; statuses(q) = CLASS_OUTSIDE; confidences(q) = 1.0_dp
          cycle
        end if

        if (use_lut .and. step > 1_i32) then
          call octree_lookup_interior_basin(lut, r(:, q), lut_hit, lut_bid)
          if (lut_hit) then
            basin_ids(q) = lut_bid; statuses(q) = CLASS_OK; confidences(q) = 1.0_dp
            cycle
          end if
        end if

        call nearest_attractor(part, r(:, q), best_k, dmin)
        rtrap = part%basins(best_k)%trap_radius
        if (rtrap > 0.0_dp .and. dmin <= rtrap) then
          basin_ids(q) = part%basins(best_k)%id; statuses(q) = CLASS_OK; confidences(q) = 1.0_dp
          cycle
        end if
        if (dmin * dmin <= cap2) then
          dot_to_attr = dot_product(part%basins(best_k)%attractor_pos - r(:, q), k1(:, q))
          if (dmin <= 0.35_dp * rcap .or. dot_to_attr > 0.2_dp * dmin) then
            basin_ids(q) = part%basins(best_k)%id; statuses(q) = CLASS_OK; confidences(q) = 1.0_dp
            cycle
          end if
        end if

        if (part%kind == PART_KIND_ELF .and. p0(q) > 0.99999_dp .and. gn(q) < 1.0e-5_dp) then
          basin_ids(q) = part%basins(best_k)%id; statuses(q) = CLASS_OK; confidences(q) = 0.9_dp
          cycle
        end if

        if (gn(q) < part%grad_tol) then
          if (p0(q) < part%min_field_val) then
            basin_ids(q) = BASIN_OUTSIDE; statuses(q) = CLASS_OUTSIDE; confidences(q) = 0.5_dp
          else if (part%kind == PART_KIND_ELF .and. p0(q) > 0.9999_dp) then
            basin_ids(q) = part%basins(best_k)%id; statuses(q) = CLASS_OK; confidences(q) = 0.9_dp
          else
            basin_ids(q) = BASIN_AMBIGUOUS; statuses(q) = CLASS_AMBIGUOUS; confidences(q) = 0.0_dp
          end if
          cycle
        end if

        h(q) = min(h(q), part%step_max, max(part%step_min, 0.5_dp * dmin))
        n_next = n_next + 1_i32
        next_act(n_next) = q
      end do
      n_act = n_next
      if (n_act == 0_i32) exit
      act(1:n_act) = next_act(1:n_act)

      do ia = 1_i32, n_act
        q = act(ia)
        p_stage(:, ia) = r(:, q) + h(q) * A21 * k1(:, q)
      end do
      call eval_unit_flow_grad_batch(part%field, p_stage(:, 1:n_act), n_act, &
                                     v_stage(1:n_act), pv_stage(1:n_act), k2(:, 1:n_act), gn_try(1:n_act), err)
      if (.not. err%is_ok()) exit

      do ia = 1_i32, n_act
        q = act(ia)
        p_stage(:, ia) = r(:, q) + h(q) * (A31 * k1(:, q) + A32 * k2(:, ia))
      end do
      call eval_unit_flow_grad_batch(part%field, p_stage(:, 1:n_act), n_act, &
                                     v_stage(1:n_act), pv_stage(1:n_act), k3(:, 1:n_act), gn_try(1:n_act), err)
      if (.not. err%is_ok()) exit

      do ia = 1_i32, n_act
        q = act(ia)
        p_stage(:, ia) = r(:, q) + h(q) * (A41 * k1(:, q) + A42 * k2(:, ia) + A43 * k3(:, ia))
      end do
      call eval_unit_flow_grad_batch(part%field, p_stage(:, 1:n_act), n_act, &
                                     v_stage(1:n_act), pv_stage(1:n_act), k4(:, 1:n_act), gn_try(1:n_act), err)
      if (.not. err%is_ok()) exit

      do ia = 1_i32, n_act
        q = act(ia)
        p_stage(:, ia) = r(:, q) + h(q) * (A51 * k1(:, q) + A52 * k2(:, ia) + A53 * k3(:, ia) + A54 * k4(:, ia))
      end do
      call eval_unit_flow_grad_batch(part%field, p_stage(:, 1:n_act), n_act, &
                                     v_stage(1:n_act), pv_stage(1:n_act), k5(:, 1:n_act), gn_try(1:n_act), err)
      if (.not. err%is_ok()) exit

      do ia = 1_i32, n_act
        q = act(ia)
        p_stage(:, ia) = r(:, q) + h(q) * (A61 * k1(:, q) + A62 * k2(:, ia) + A63 * k3(:, ia) + &
                                           A64 * k4(:, ia) + A65 * k5(:, ia))
      end do
      call eval_unit_flow_grad_batch(part%field, p_stage(:, 1:n_act), n_act, &
                                     v_stage(1:n_act), pv_stage(1:n_act), k6(:, 1:n_act), gn_try(1:n_act), err)
      if (.not. err%is_ok()) exit

      do ia = 1_i32, n_act
        q = act(ia)
        r_next(:, ia) = r(:, q) + h(q) * (B1 * k1(:, q) + B3 * k3(:, ia) + B4 * k4(:, ia) + &
                                          B5 * k5(:, ia) + B6 * k6(:, ia))
      end do
      call eval_unit_flow_grad_batch(part%field, r_next(:, 1:n_act), n_act, &
                                     f_try(1:n_act), p_try(1:n_act), k7(:, 1:n_act), gn_try(1:n_act), err)
      if (.not. err%is_ok()) exit

      n_next = 0_i32
      do ia = 1_i32, n_act
        q = act(ia)
        err_rk = h(q) * sqrt(sum((E1 * k1(:, q) + E3 * k3(:, ia) + E4 * k4(:, ia) + &
                                  E5 * k5(:, ia) + E6 * k6(:, ia) + E7 * k7(:, ia))**2))
        if ((err_rk <= RK45_TOL .and. f_try(ia) >= f0(q) - 1.0e-12_dp * max(1.0_dp, abs(f0(q)))) .or. &
            h(q) <= part%step_min) then
          if (f_try(ia) < f0(q) - 1.0e-10_dp * max(1.0_dp, abs(f0(q)))) then
            p_eu(:, 1) = r(:, q) + part%step_min * k1(:, q)
            r_next(:, ia) = p_eu(:, 1)
            call eval_unit_flow_grad_batch(part%field, p_eu, 1_i32, f_eu, pv_eu, k_eu, gn_eu, err)
            if (.not. err%is_ok()) exit
            f_try(ia)  = f_eu(1)
            p_try(ia)  = pv_eu(1)
            k7(:, ia)  = k_eu(:, 1)
            gn_try(ia) = gn_eu(1)
            if (f_try(ia) <= f0(q)) then
              stall_cnt(q) = stall_cnt(q) + 1_i32
              if (stall_cnt(q) >= MAX_STALL_STEPS) then
                call nearest_attractor(part, r(:, q), best_k, dmin)
                if (dmin <= max(1.5_dp * rcap, part%basins(best_k)%trap_radius) .or. &
                    (part%kind == PART_KIND_ELF .and. p0(q) > 0.999_dp)) then
                  basin_ids(q) = part%basins(best_k)%id; statuses(q) = CLASS_OK; confidences(q) = 0.8_dp
                else
                  basin_ids(q) = BASIN_AMBIGUOUS; statuses(q) = CLASS_AMBIGUOUS; confidences(q) = 0.0_dp
                end if
                cycle
              end if
            else
              stall_cnt(q) = 0_i32
            end if
          else
            stall_cnt(q) = 0_i32
          end if

          r(:, q)  = r_next(:, ia)
          f0(q)    = f_try(ia)
          p0(q)    = p_try(ia)
          k1(:, q) = k7(:, ia)
          gn(q)    = gn_try(ia)

          if (err_rk < 0.1_dp * RK45_TOL) then
            h(q) = min(part%step_max, h(q) * 1.5_dp)
          else
            h(q) = min(part%step_max, h(q) * max(0.5_dp, min(1.5_dp, &
                       0.9_dp * (RK45_TOL / max(err_rk, GRAD_ZERO_EPS))**0.2_dp)))
          end if
        else
          h(q) = max(part%step_min, h(q) * max(0.2_dp, min(0.5_dp, &
                     0.9_dp * (RK45_TOL / max(err_rk, GRAD_ZERO_EPS))**0.25_dp)))
        end if

        n_next = n_next + 1_i32
        next_act(n_next) = q
      end do
      if (.not. err%is_ok()) exit
      n_act = n_next
      act(1:n_act) = next_act(1:n_act)
    end do

    ! Capture trajectories that finished inside an ELF eta > 0.999 valence plateau
    if (part%kind == PART_KIND_ELF .and. n_act > 0_i32) then
      do ia = 1_i32, n_act
        q = act(ia)
        if (p0(q) > 0.999_dp) then
          call nearest_attractor(part, r(:, q), best_k, dmin)
          basin_ids(q) = part%basins(best_k)%id; statuses(q) = CLASS_OK; confidences(q) = 0.8_dp
        end if
      end do
    end if

    deallocate(r, k1, f0, p0, gn, h, bmin_pad, bmax_pad, stall_cnt, act, next_act, &
               p_stage, v_stage, pv_stage, g_stage, k2, k3, k4, k5, k6, k7, r_next, f_try, p_try, gn_try)
    if (err%is_ok()) call err%clear()
  end subroutine trace_gradient_ascent_batch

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
