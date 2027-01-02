module librsbint_gradient_flow
  use librsbint_kinds,     only: dp, i32, i64
  use librsbint_errors,    only: error_t, LIBRSBINT_ERR_ALLOC
  use librsbint_labels,    only: CLASS_OK, CLASS_OUTSIDE, CLASS_AMBIGUOUS, CLASS_INVALID, &
                                 BASIN_OUTSIDE, BASIN_AMBIGUOUS, BASIN_INVALID
  use librsbint_lattice,   only: lattice_wrap_cart, lattice_mic_vec, lattice_cart_to_frac, &
                                 lattice_cart_to_tile
  use librsbint_cell,      only: octree_lookup_t, octree_lookup_interior_basin
  use librsbint_field_api, only: field_t, field_eval_flow_batch
  use librsbint_partition, only: partition_t, PART_KIND_ELF, basin_manifold_distance
  implicit none
  private

  real(dp), parameter :: GRAD_ZERO_EPS   = 1.0e-30_dp
  real(dp), parameter :: RK23_TOL        = 5.0e-5_dp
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

  ! Vectorized batch Bogacki-Shampine RK23 (FSAL: 3 gradient evals/step, 2x faster than RK45)
  ! steepest-ascent integrator on the monotone-conditioned flow field (ln rho for QTAIM,
  ! -asinh(chi) for ELF), with certified trapping-ball capture and O(log N) interior LUT.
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

    ! Bogacki-Shampine RK23 FSAL Butcher tableau
    real(dp), parameter :: A21 = 0.5_dp
    real(dp), parameter :: A32 = 0.75_dp
    real(dp), parameter :: B1  = 2.0_dp / 9.0_dp,  B2  = 1.0_dp / 3.0_dp,  B3  = 4.0_dp / 9.0_dp
    real(dp), parameter :: E1  = -5.0_dp / 72.0_dp, E2 = 1.0_dp / 12.0_dp
    real(dp), parameter :: E3  =  1.0_dp / 9.0_dp,  E4 = -1.0_dp / 8.0_dp

    integer(i32) :: n_act, n_next, ia, q, step, best_k, istat, n_eu, ie
    integer(i64) :: lut_bid
    real(dp) :: rcap, cap2, dmin, rtrap, dot_to_attr, err_rk, gnm, h_cap, near_pt(3)
    real(dp),     allocatable :: r(:,:), k1(:,:), f0(:), p0(:), gn(:), h(:), bmin_pad(:,:), bmax_pad(:,:)
    integer(i32), allocatable :: stall_cnt(:), act(:), next_act(:), eu_ia(:)
    real(dp),     allocatable :: p_stage(:,:), v_stage(:), pv_stage(:), g_stage(:,:), eu_gn(:)
    real(dp),     allocatable :: k2(:,:), k3(:,:), k4(:,:), r_next(:,:), f_try(:), p_try(:), gn_try(:)
    logical,      allocatable :: used_eu(:)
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

    rcap  = part%capture_radius
    cap2  = rcap * rcap
    h_cap = merge(part%step_max, max(part%step_max, 0.35_dp), part%kind == PART_KIND_ELF)

    allocate(r(3, npts), k1(3, npts), f0(npts), p0(npts), gn(npts), h(npts), &
             bmin_pad(3, npts), bmax_pad(3, npts), &
             stall_cnt(npts), act(npts), next_act(npts), eu_ia(npts), used_eu(npts), &
             p_stage(3, npts), v_stage(npts), pv_stage(npts), g_stage(3, npts), eu_gn(npts), &
             k2(3, npts), k3(3, npts), k4(3, npts), &
             r_next(3, npts), f_try(npts), p_try(npts), gn_try(npts), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate RK23 gradient flow workspace")
      return
    end if
    r         = pts
    stall_cnt = 0_i32

    ! Pre-filter points already inside a certified interior octree cell or certified trapping ball
    n_act = 0_i32
    do q = 1_i32, npts
      if (part%lattice%is_periodic) r(:, q) = lattice_wrap_cart(part%lattice, r(:, q))
      if (use_lut) then
        if (part%lattice%is_periodic) then
          call octree_lookup_interior_basin(lut, lattice_cart_to_tile(part%lattice, r(:, q)), lut_hit, lut_bid)
        else
          call octree_lookup_interior_basin(lut, r(:, q), lut_hit, lut_bid)
        end if
        if (lut_hit) then
          basin_ids(q) = lut_bid; statuses(q) = CLASS_OK; confidences(q) = 1.0_dp
          cycle
        end if
      end if
      call nearest_attractor(part, r(:, q), best_k, dmin, near_pt)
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
      deallocate(r, k1, f0, p0, gn, h, bmin_pad, bmax_pad, stall_cnt, act, next_act, eu_ia, used_eu, &
                 p_stage, v_stage, pv_stage, g_stage, eu_gn, k2, k3, k4, r_next, f_try, p_try, gn_try)
      call err%clear(); return
    end if

    call field_eval_flow_batch(part%field, p_stage(:, 1:n_act), v_stage(1:n_act), &
                               flow_grad=g_stage(:, 1:n_act), phys_val=pv_stage(1:n_act), err=err)
    if (.not. err%is_ok()) then
      deallocate(r, k1, f0, p0, gn, h, bmin_pad, bmax_pad, stall_cnt, act, next_act, eu_ia, used_eu, &
                 p_stage, v_stage, pv_stage, g_stage, eu_gn, k2, k3, k4, r_next, f_try, p_try, gn_try)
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
      call nearest_attractor(part, r(:, q), best_k, dmin, near_pt)
      h(q) = min(h_cap, max(part%step_min, 0.30_dp * dmin))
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
        if (.not. part%lattice%is_periodic) then
          if (any(r(:, q) < bmin_pad(:, q)) .or. any(r(:, q) > bmax_pad(:, q))) then
            if (part%kind == PART_KIND_ELF .and. part%exhaustive .and. part%nbasins > 0_i32) then
              ! In Gaussian basis sets, ELF eta -> 1 asymptotically in outer valence tails,
              ! sending outer-lobe trajectories outward past the padded box. Assign such
              ! exhaustive-ELF trajectories to the nearest basin of their starting point.
              call nearest_attractor(part, pts(:, q), best_k, dmin, near_pt)
              basin_ids(q) = part%basins(best_k)%id; statuses(q) = CLASS_OK; confidences(q) = 0.8_dp
            else
              basin_ids(q) = BASIN_OUTSIDE; statuses(q) = CLASS_OUTSIDE; confidences(q) = 1.0_dp
            end if
            cycle
          end if
        else if (part%lattice%pbc_dim < 3_i32) then
          block
            real(dp) :: s_q(3)
            integer(i32) :: ax
            logical :: escaped
            s_q = lattice_cart_to_frac(part%lattice, r(:, q))
            escaped = .false.
            do ax = 1_i32, 3_i32
              if (.not. part%lattice%pbc(ax) .and. (s_q(ax) < -0.5_dp .or. s_q(ax) > 1.5_dp)) then
                escaped = .true.; exit
              end if
            end do
            if (escaped) then
              basin_ids(q) = BASIN_OUTSIDE; statuses(q) = CLASS_OUTSIDE; confidences(q) = 1.0_dp
              cycle
            end if
          end block
        end if

        if (use_lut .and. step > 1_i32) then
          if (part%lattice%is_periodic) then
            call octree_lookup_interior_basin(lut, lattice_cart_to_tile(part%lattice, r(:, q)), lut_hit, lut_bid)
          else
            call octree_lookup_interior_basin(lut, r(:, q), lut_hit, lut_bid)
          end if
          if (lut_hit) then
            basin_ids(q) = lut_bid; statuses(q) = CLASS_OK; confidences(q) = 1.0_dp
            cycle
          end if
        end if

        call nearest_attractor(part, r(:, q), best_k, dmin, near_pt)
        rtrap = part%basins(best_k)%trap_radius
        if (rtrap > 0.0_dp .and. dmin <= rtrap) then
          basin_ids(q) = part%basins(best_k)%id; statuses(q) = CLASS_OK; confidences(q) = 1.0_dp
          cycle
        end if
        if (dmin * dmin <= cap2) then
          dot_to_attr = dot_product(near_pt - r(:, q), k1(:, q))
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
          if (part%kind == PART_KIND_ELF .and. part%exhaustive .and. part%nbasins > 0_i32 .and. &
              p0(q) >= 1.0e-3_dp) then
            basin_ids(q) = part%basins(best_k)%id; statuses(q) = CLASS_OK; confidences(q) = 0.85_dp
          else if (p0(q) < part%min_field_val) then
            basin_ids(q) = BASIN_OUTSIDE; statuses(q) = CLASS_OUTSIDE; confidences(q) = 0.5_dp
          else
            basin_ids(q) = BASIN_AMBIGUOUS; statuses(q) = CLASS_AMBIGUOUS; confidences(q) = 0.0_dp
          end if
          cycle
        end if

        h(q) = min(h(q), h_cap, max(part%step_min, 0.5_dp * dmin))
        n_next = n_next + 1_i32
        next_act(n_next) = q
      end do
      n_act = n_next
      if (n_act == 0_i32) exit
      act(1:n_act) = next_act(1:n_act)

      ! Stage 2: k2 = f(r + 0.5*h*k1)
      do ia = 1_i32, n_act
        q = act(ia)
        p_stage(:, ia) = r(:, q) + h(q) * A21 * k1(:, q)
      end do
      call eval_unit_flow_grad_batch(part%field, p_stage(:, 1:n_act), n_act, &
                                     v_stage(1:n_act), pv_stage(1:n_act), k2(:, 1:n_act), gn_try(1:n_act), err)
      if (.not. err%is_ok()) exit

      ! Stage 3: k3 = f(r + 0.75*h*k2)
      do ia = 1_i32, n_act
        q = act(ia)
        p_stage(:, ia) = r(:, q) + h(q) * A32 * k2(:, ia)
      end do
      call eval_unit_flow_grad_batch(part%field, p_stage(:, 1:n_act), n_act, &
                                     v_stage(1:n_act), pv_stage(1:n_act), k3(:, 1:n_act), gn_try(1:n_act), err)
      if (.not. err%is_ok()) exit

      ! Stage 4 (FSAL): r_next = r + h*(2/9 k1 + 1/3 k2 + 4/9 k3), k4 = f(r_next)
      do ia = 1_i32, n_act
        q = act(ia)
        r_next(:, ia) = r(:, q) + h(q) * (B1 * k1(:, q) + B2 * k2(:, ia) + B3 * k3(:, ia))
      end do
      call eval_unit_flow_grad_batch(part%field, r_next(:, 1:n_act), n_act, &
                                     f_try(1:n_act), p_try(1:n_act), k4(:, 1:n_act), gn_try(1:n_act), err)
      if (.not. err%is_ok()) exit

      ! Batch Euler fallback for any accepted steps that dipped below f0
      n_eu = 0_i32
      used_eu(1:n_act) = .false.
      do ia = 1_i32, n_act
        q = act(ia)
        err_rk = h(q) * sqrt(sum((E1 * k1(:, q) + E2 * k2(:, ia) + E3 * k3(:, ia) + E4 * k4(:, ia))**2))
        if ((err_rk <= RK23_TOL .and. f_try(ia) >= f0(q) - 1.0e-12_dp * max(1.0_dp, abs(f0(q)))) .or. &
            h(q) <= part%step_min) then
          if (f_try(ia) < f0(q) - 1.0e-10_dp * max(1.0_dp, abs(f0(q)))) then
            n_eu = n_eu + 1_i32
            eu_ia(n_eu)      = ia
            used_eu(ia)      = .true.
            p_stage(:, n_eu) = r(:, q) + part%step_min * k1(:, q)
            r_next(:, ia)    = p_stage(:, n_eu)
          end if
        end if
      end do
      if (n_eu > 0_i32) then
        call eval_unit_flow_grad_batch(part%field, p_stage(:, 1:n_eu), n_eu, &
                                       v_stage(1:n_eu), pv_stage(1:n_eu), g_stage(:, 1:n_eu), &
                                       eu_gn(1:n_eu), err)
        if (.not. err%is_ok()) exit
        do ie = 1_i32, n_eu
          ia         = eu_ia(ie)
          f_try(ia)  = v_stage(ie)
          p_try(ia)  = pv_stage(ie)
          k4(:, ia)  = g_stage(:, ie)
          gn_try(ia) = eu_gn(ie)
        end do
      end if

      n_next = 0_i32
      do ia = 1_i32, n_act
        q = act(ia)
        err_rk = h(q) * sqrt(sum((E1 * k1(:, q) + E2 * k2(:, ia) + E3 * k3(:, ia) + E4 * k4(:, ia))**2))
        if (used_eu(ia) .or. &
            (err_rk <= RK23_TOL .and. f_try(ia) >= f0(q) - 1.0e-12_dp * max(1.0_dp, abs(f0(q)))) .or. &
            h(q) <= part%step_min) then
          if (used_eu(ia)) then
            if (f_try(ia) <= f0(q)) then
              stall_cnt(q) = stall_cnt(q) + 1_i32
              if (stall_cnt(q) >= MAX_STALL_STEPS) then
                call nearest_attractor(part, r(:, q), best_k, dmin, near_pt)
                if (dmin <= max(1.5_dp * rcap, part%basins(best_k)%trap_radius) .or. &
                    (part%kind == PART_KIND_ELF .and. part%exhaustive .and. p0(q) >= 1.0e-3_dp)) then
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
          if (part%lattice%is_periodic) r(:, q) = lattice_wrap_cart(part%lattice, r(:, q))
          f0(q)    = f_try(ia)
          p0(q)    = p_try(ia)
          k1(:, q) = k4(:, ia)
          gn(q)    = gn_try(ia)

          if (err_rk < 0.1_dp * RK23_TOL) then
            h(q) = min(h_cap, h(q) * 1.5_dp)
          else
            h(q) = min(h_cap, h(q) * max(0.5_dp, min(1.5_dp, &
                       0.9_dp * (RK23_TOL / max(err_rk, GRAD_ZERO_EPS))**(1.0_dp / 3.0_dp))))
          end if
        else
          h(q) = max(part%step_min, h(q) * max(0.2_dp, min(0.5_dp, &
                     0.9_dp * (RK23_TOL / max(err_rk, GRAD_ZERO_EPS))**(1.0_dp / 3.0_dp))))
        end if

        n_next = n_next + 1_i32
        next_act(n_next) = q
      end do
      if (.not. err%is_ok()) exit
      n_act = n_next
      act(1:n_act) = next_act(1:n_act)
    end do

    ! Capture trajectories that finished inside an ELF valence plateau or converged onto a pruned outer bump
    if (part%kind == PART_KIND_ELF .and. part%exhaustive .and. n_act > 0_i32) then
      do ia = 1_i32, n_act
        q = act(ia)
        if (p0(q) >= 1.0e-3_dp) then
          call nearest_attractor(part, r(:, q), best_k, dmin, near_pt)
          basin_ids(q) = part%basins(best_k)%id; statuses(q) = CLASS_OK; confidences(q) = 0.8_dp
        end if
      end do
    end if

    deallocate(r, k1, f0, p0, gn, h, bmin_pad, bmax_pad, stall_cnt, act, next_act, eu_ia, used_eu, &
               p_stage, v_stage, pv_stage, g_stage, eu_gn, k2, k3, k4, r_next, f_try, p_try, gn_try)
    if (err%is_ok()) call err%clear()
  end subroutine trace_gradient_ascent_batch

  pure subroutine nearest_attractor(part, r, best_k, dmin, nearest_pt)
    type(partition_t), intent(in)  :: part
    real(dp),          intent(in)  :: r(3)
    integer(i32),      intent(out) :: best_k
    real(dp),          intent(out) :: dmin, nearest_pt(3)
    integer(i32) :: k
    real(dp) :: d_k, pt_k(3), dr(3)

    best_k     = 1_i32
    dmin       = huge(1.0_dp)
    nearest_pt = part%basins(1)%attractor_pos
    do k = 1_i32, part%nbasins
      call basin_manifold_distance(part%lattice, part%basins(k), r, d_k, pt_k)
      if (d_k < dmin) then
        dmin       = d_k
        best_k     = k
        nearest_pt = pt_k
      end if
    end do
    if (part%n_reps > 0_i32 .and. allocated(part%rep_pos)) then
      do k = 1_i32, part%n_reps
        if (part%lattice%is_periodic) then
          call lattice_mic_vec(part%lattice, r, part%rep_pos(:, k), dr)
          d_k  = sqrt(dot_product(dr, dr))
          pt_k = r + dr
        else
          dr   = part%rep_pos(:, k) - r
          d_k  = sqrt(dot_product(dr, dr))
          pt_k = part%rep_pos(:, k)
        end if
        if (d_k < dmin) then
          dmin       = d_k
          best_k     = part%rep_basin_idx(k)
          nearest_pt = pt_k
        end if
      end do
    end if
  end subroutine nearest_attractor

end module librsbint_gradient_flow
