module librsbint_cell_rules
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_config,         only: RULE_FAMILY_TENSOR_GL, RULE_FAMILY_MINIMAL, &
                                      CUTCELL_MODE_OFF, CUTCELL_MODE_ALL
  use librsbint_errors,         only: error_t
  use librsbint_labels,         only: CLASS_OK, BASIN_OUTSIDE, BASIN_AMBIGUOUS
  use librsbint_lattice,        only: lattice_t, lattice_map_tile_pts_wts, lattice_mic_vec
  use librsbint_cell,           only: octree_cell_t, octree_lookup_t, CELL_STATE_INTERIOR, &
                                      CELL_STATE_EXTERIOR, CELL_STATE_BOUNDARY, CELL_STATE_AMBIGUOUS
  use librsbint_partition,      only: partition_t, PART_KIND_QTAIM, PART_KIND_ELF, PART_KIND_GRADIENT_FIELD
  use librsbint_classifier,     only: classify_points_cell_batch
  use librsbint_field_api,      only: field_t, field_eval_batch
  use librsbint_gauss_rules,    only: box_tensor_rule, box_gk5_nested_rule, &
                                      box_minimal_cube_rule, box_minimal_cube_npts
  use librsbint_cutcell_algoim, only: local_quad_phi_t, algoim_fit_gradient_flow_phi, &
                                      algoim_quad_phi_cell_rule
  use librsbint_beta_sphere,    only: beta_pou_chi
  implicit none
  private

  integer(i32), parameter :: MAX_CELL_BASINS = 16_i32

  public :: eval_cell_rule_scalar, eval_cell_points_classified, eval_cell_error_pair

contains

  ! Generate classified quadrature points on a single octree leaf cell.
  ! On INTERIOR cells, zero classifier calls are made!
  subroutine eval_cell_points_classified(cell, part, order, npts, pts, wts, bids, statuses, err, &
                                         lut, rule_family)
    type(octree_cell_t),   intent(in)    :: cell
    type(partition_t),     intent(in)    :: part
    integer(i32),          intent(in)    :: order
    integer(i32),          intent(out)   :: npts
    real(dp),              intent(out)   :: pts(:,:), wts(:)
    integer(i64),          intent(out)   :: bids(:)
    integer(i32),          intent(out)   :: statuses(:)
    type(error_t),         intent(inout) :: err
    type(octree_lookup_t), intent(in), optional :: lut
    integer(i32),          intent(in), optional :: rule_family

    real(dp), allocatable :: confs(:)
    integer(i32) :: rfam

    if (cell%state == CELL_STATE_EXTERIOR) then
      npts = 0_i32
      call err%clear()
      return
    end if

    rfam = RULE_FAMILY_TENSOR_GL
    if (present(rule_family)) rfam = rule_family

    if (cell%state == CELL_STATE_INTERIOR .and. cell%basin_id > 0_i64) then
      if (rfam == RULE_FAMILY_MINIMAL) then
        call box_minimal_cube_rule(cell%xmin, cell%xmax, order, npts, pts, wts)
      else
        npts = order * order * order
        call box_tensor_rule(cell%xmin, cell%xmax, order, pts(:, 1:npts), wts(1:npts))
      end if
      if (part%lattice%is_periodic) then
        call lattice_map_tile_pts_wts(part%lattice, npts, pts(:, 1:npts), wts(1:npts))
      end if
      bids(1:npts)     = cell%basin_id
      statuses(1:npts) = CLASS_OK
      call err%clear()
      return
    end if

    npts = order * order * order
    call box_tensor_rule(cell%xmin, cell%xmax, order, pts(:, 1:npts), wts(1:npts))
    if (part%lattice%is_periodic) then
      call lattice_map_tile_pts_wts(part%lattice, npts, pts(:, 1:npts), wts(1:npts))
    end if

    allocate(confs(npts))
    call classify_points_cell_batch(part, pts(:, 1:npts), bids(1:npts), confs(1:npts), &
                                    statuses(1:npts), err, lut=lut)
    deallocate(confs)
    if (.not. err%is_ok()) return
    call err%clear()
  end subroutine eval_cell_points_classified

  ! Integrate a scalar integrand (or constant 1.0 if fld is absent) over a single cell
  ! returning total positive-basin mass, absolute integrand norm, and unassigned/ambiguous mass.
  subroutine eval_cell_rule_scalar(cell, part, order, integral_val, abs_integral, &
                                   ambiguous_val, err, fld, lut)
    type(octree_cell_t),   intent(in)    :: cell
    type(partition_t),     intent(in)    :: part
    integer(i32),          intent(in)    :: order
    real(dp),              intent(out)   :: integral_val, abs_integral, ambiguous_val
    type(error_t),         intent(inout) :: err
    type(field_t),         intent(in), optional :: fld
    type(octree_lookup_t), intent(in), optional :: lut

    integer(i32) :: npts, q
    real(dp) :: pts(3, order*order*order), wts(order*order*order), fvals(order*order*order)
    integer(i64) :: bids(order*order*order)
    integer(i32) :: sts(order*order*order)

    integral_val  = 0.0_dp
    abs_integral  = 0.0_dp
    ambiguous_val = 0.0_dp

    call eval_cell_points_classified(cell, part, order, npts, pts, wts, bids, sts, err, lut=lut)
    if (.not. err%is_ok() .or. npts == 0_i32) return

    if (present(fld)) then
      call field_eval_batch(fld, pts(:, 1:npts), fvals(1:npts), err=err)
      if (.not. err%is_ok()) return
    else
      fvals(1:npts) = 1.0_dp
    end if

    do q = 1_i32, npts
      if (sts(q) == CLASS_OK .and. bids(q) > 0_i64) then
        integral_val = integral_val + wts(q) * fvals(q)
        abs_integral = abs_integral + wts(q) * abs(fvals(q))
      else if (bids(q) == BASIN_AMBIGUOUS) then
        ambiguous_val = ambiguous_val + wts(q) * abs(fvals(q))
      end if
    end do
    call err%clear()
  end subroutine eval_cell_rule_scalar

  ! Apply smooth C^infty octree partition-of-unity weight (1 - sum_k chi_k) to integrand values
  pure subroutine apply_octree_pou_weights(npts, pts, n_beta, beta_centers, beta_radii, fvals, lat)
    integer(i32), intent(in)    :: npts, n_beta
    real(dp),     intent(in)    :: pts(3, npts), beta_centers(:,:), beta_radii(:)
    real(dp),     intent(inout) :: fvals(npts)
    type(lattice_t), intent(in), optional :: lat
    integer(i32) :: q, kb
    real(dp) :: dx, dy, dz, r_b, w_oct, dr_m(3)
    logical :: per
    per = .false.; if (present(lat)) per = lat%is_periodic
    do q = 1_i32, npts
      w_oct = 1.0_dp
      do kb = 1_i32, n_beta
        if (per) then
          call lattice_mic_vec(lat, beta_centers(:, kb), pts(:, q), dr_m)
          r_b = sqrt(dot_product(dr_m, dr_m))
        else
          dx = pts(1, q) - beta_centers(1, kb)
          dy = pts(2, q) - beta_centers(2, kb)
          dz = pts(3, q) - beta_centers(3, kb)
          r_b = sqrt(dx*dx + dy*dy + dz*dz)
        end if
        if (r_b < beta_radii(kb)) w_oct = w_oct - beta_pou_chi(r_b / beta_radii(kb))
      end do
      fvals(q) = fvals(q) * max(0.0_dp, w_oct)
    end do
  end subroutine apply_octree_pou_weights

  ! Basin-resolved cell error estimator:
  !   - On INTERIOR cells with order_hi >= 5: single-pass nested Gauss-Kronrod (G2, K5)
  !   - On INTERIOR cells with order_hi <= 4: minimal 14-pt deg-5 vs order_hi rule
  !   - On BOUNDARY cells: computes PER-BASIN differences sum_A |I_hi(A) - I_lo(A)| + amb_hi
  !     so smooth total densities across interatomic surfaces still accurately measure boundary error!
  subroutine eval_cell_error_pair(cell, part, order_lo, order_hi, integral_hi, abs_hi, &
                                  smooth_diff, basin_diff, amb_hi, err, fld, lut, &
                                  n_beta, beta_centers, beta_radii, cutcell_mode, used_cutcell)
    type(octree_cell_t),   intent(in)    :: cell
    type(partition_t),     intent(in)    :: part
    integer(i32),          intent(in)    :: order_lo, order_hi
    real(dp),              intent(out)   :: integral_hi, abs_hi, smooth_diff, basin_diff, amb_hi
    type(error_t),         intent(inout) :: err
    type(field_t),         intent(in),  optional :: fld
    type(octree_lookup_t), intent(in),  optional :: lut
    integer(i32),          intent(in),  optional :: n_beta, cutcell_mode
    real(dp),              intent(in),  optional :: beta_centers(:,:), beta_radii(:)
    logical,               intent(out), optional :: used_cutcell

    integer(i32) :: n_lo, n_hi, q, nb_loc, k, slot, nb_exc, cmode
    real(dp) :: i_lo, i_hi_tot, s1_lo, s2_lo, s1_hi, s2_hi
    real(dp) :: pts_gk(3, 125), w_hi_gk(125), w_lo_gk(125), fv_gk(125)
    real(dp),     allocatable :: pts_lo(:,:), w_lo(:), f_lo(:), pts_hi(:,:), w_hi(:), f_hi(:)
    integer(i64), allocatable :: b_lo(:), b_hi(:)
    integer(i32), allocatable :: s_lo(:), s_hi(:)
    integer(i64) :: seen_bids(MAX_CELL_BASINS), b1_a, b2_a
    real(dp)     :: sum_lo(MAX_CELL_BASINS), sum_hi(MAX_CELL_BASINS)
    type(local_quad_phi_t) :: qphi
    logical :: ok_fit, is_grad

    nb_exc = 0_i32
    if (present(n_beta) .and. present(beta_centers) .and. present(beta_radii)) nb_exc = n_beta
    cmode = CUTCELL_MODE_OFF
    if (present(cutcell_mode)) cmode = cutcell_mode
    if (present(used_cutcell)) used_cutcell = .false.

    integral_hi = 0.0_dp; abs_hi = 0.0_dp; smooth_diff = 0.0_dp; basin_diff = 0.0_dp; amb_hi = 0.0_dp
    if (cell%state == CELL_STATE_EXTERIOR) then
      call err%clear(); return
    end if

    ! Fast path for INTERIOR cells: single basin, zero classification calls
    if (cell%state == CELL_STATE_INTERIOR .and. cell%basin_id > 0_i64) then
      if (order_hi == 5_i32 .and. order_lo <= 3_i32) then
        call box_gk5_nested_rule(cell%xmin, cell%xmax, pts_gk, w_hi_gk, w_lo_gk)
        if (part%lattice%is_periodic) then
          call lattice_map_tile_pts_wts(part%lattice, 125_i32, pts_gk, w_hi_gk)
          w_lo_gk = w_lo_gk * part%lattice%tile_jac
        end if
        if (present(fld)) then
          call field_eval_batch(fld, pts_gk, fv_gk, err=err)
          if (.not. err%is_ok()) return
        else
          fv_gk = 1.0_dp
        end if
        if (nb_exc > 0_i32) call apply_octree_pou_weights(125_i32, pts_gk, nb_exc, &
                                                          beta_centers, beta_radii, fv_gk, lat=part%lattice)
        i_hi_tot = sum(w_hi_gk * fv_gk)
        i_lo     = sum(w_lo_gk * fv_gk)
        abs_hi   = sum(w_hi_gk * abs(fv_gk))
        integral_hi = i_hi_tot
        smooth_diff = abs(i_hi_tot - i_lo)
        basin_diff  = smooth_diff
        call err%clear(); return
      end if

      n_lo = order_lo * order_lo * order_lo
      n_hi = order_hi * order_hi * order_hi
      allocate(pts_lo(3, n_lo), w_lo(n_lo), f_lo(n_lo), pts_hi(3, n_hi), w_hi(n_hi), f_hi(n_hi))
      call box_tensor_rule(cell%xmin, cell%xmax, order_lo, pts_lo, w_lo)
      call box_tensor_rule(cell%xmin, cell%xmax, order_hi, pts_hi, w_hi)
      if (part%lattice%is_periodic) then
        call lattice_map_tile_pts_wts(part%lattice, n_lo, pts_lo, w_lo)
        call lattice_map_tile_pts_wts(part%lattice, n_hi, pts_hi, w_hi)
      end if
      if (present(fld)) then
        call field_eval_batch(fld, pts_lo, f_lo, err=err)
        if (.not. err%is_ok()) then; deallocate(pts_lo, w_lo, f_lo, pts_hi, w_hi, f_hi); return; end if
        call field_eval_batch(fld, pts_hi, f_hi, err=err)
        if (.not. err%is_ok()) then; deallocate(pts_lo, w_lo, f_lo, pts_hi, w_hi, f_hi); return; end if
      else
        f_lo = 1.0_dp; f_hi = 1.0_dp
      end if
      if (nb_exc > 0_i32) then
        call apply_octree_pou_weights(n_lo, pts_lo, nb_exc, beta_centers, beta_radii, f_lo, lat=part%lattice)
        call apply_octree_pou_weights(n_hi, pts_hi, nb_exc, beta_centers, beta_radii, f_hi, lat=part%lattice)
      end if
      i_lo        = sum(w_lo * f_lo)
      integral_hi = sum(w_hi * f_hi)
      abs_hi      = sum(w_hi * abs(f_hi))
      smooth_diff = abs(integral_hi - i_lo)
      basin_diff  = smooth_diff
      deallocate(pts_lo, w_lo, f_lo, pts_hi, w_hi, f_hi)
      call err%clear(); return
    end if

    ! High-order Algoim cut-cell error estimator on 2-basin gradient-flow boundary cells:
    ! fits the local IAS phi(u)=0 once and compares order_lo vs order_hi Algoim rules (O(h^{2p})!).
    is_grad = (part%kind == PART_KIND_QTAIM .or. part%kind == PART_KIND_ELF .or. &
               part%kind == PART_KIND_GRADIENT_FIELD)
    if (cmode == CUTCELL_MODE_ALL .and. is_grad .and. cell%state == CELL_STATE_BOUNDARY .and. &
        .not. part%lattice%is_periodic) then
      call algoim_fit_gradient_flow_phi(cell, part, qphi, b1_a, b2_a, ok_fit, err, lut=lut)
      if (.not. err%is_ok()) return
      if (ok_fit) then
        call algoim_quad_phi_cell_rule(cell%xmin, cell%xmax, qphi, b1_a, b2_a, .true., order_lo, &
                                       n_lo, pts_lo, w_lo, b_lo, err)
        if (.not. err%is_ok()) return
        call algoim_quad_phi_cell_rule(cell%xmin, cell%xmax, qphi, b1_a, b2_a, .true., order_hi, &
                                       n_hi, pts_hi, w_hi, b_hi, err)
        if (.not. err%is_ok()) then
          if (allocated(pts_lo)) deallocate(pts_lo, w_lo, b_lo)
          return
        end if
        if (n_lo > 0_i32 .and. n_hi > 0_i32) then
          allocate(f_lo(n_lo), f_hi(n_hi))
          if (present(fld)) then
            call field_eval_batch(fld, pts_lo(:, 1:n_lo), f_lo, err=err)
            if (err%is_ok()) call field_eval_batch(fld, pts_hi(:, 1:n_hi), f_hi, err=err)
            if (.not. err%is_ok()) then
              deallocate(pts_lo, w_lo, b_lo, f_lo, pts_hi, w_hi, b_hi, f_hi); return
            end if
          else
            f_lo = 1.0_dp; f_hi = 1.0_dp
          end if
          if (nb_exc > 0_i32) then
            call apply_octree_pou_weights(n_lo, pts_lo(:, 1:n_lo), nb_exc, beta_centers, beta_radii, f_lo)
            call apply_octree_pou_weights(n_hi, pts_hi(:, 1:n_hi), nb_exc, beta_centers, beta_radii, f_hi)
          end if
          s1_lo = 0.0_dp; s2_lo = 0.0_dp
          do q = 1_i32, n_lo
            if (b_lo(q) == b1_a) then
              s1_lo = s1_lo + w_lo(q) * f_lo(q)
            else
              s2_lo = s2_lo + w_lo(q) * f_lo(q)
            end if
          end do
          s1_hi = 0.0_dp; s2_hi = 0.0_dp
          do q = 1_i32, n_hi
            abs_hi = abs_hi + w_hi(q) * abs(f_hi(q))
            if (b_hi(q) == b1_a) then
              s1_hi = s1_hi + w_hi(q) * f_hi(q)
            else
              s2_hi = s2_hi + w_hi(q) * f_hi(q)
            end if
          end do
          integral_hi = s1_hi + s2_hi
          smooth_diff = abs(integral_hi - (s1_lo + s2_lo))
          basin_diff  = abs(s1_hi - s1_lo) + abs(s2_hi - s2_lo)
          if (present(used_cutcell)) used_cutcell = .true.
          deallocate(pts_lo, w_lo, b_lo, f_lo, pts_hi, w_hi, b_hi, f_hi)
          call err%clear(); return
        end if
        if (allocated(pts_lo)) deallocate(pts_lo, w_lo, b_lo)
        if (allocated(pts_hi)) deallocate(pts_hi, w_hi, b_hi)
      end if
    end if

    ! BOUNDARY or AMBIGUOUS cell: basin-resolved L1 difference sum_A |I_hi(A) - I_lo(A)|
    n_lo = order_lo * order_lo * order_lo
    n_hi = order_hi * order_hi * order_hi
    allocate(pts_lo(3, n_lo), w_lo(n_lo), f_lo(n_lo), b_lo(n_lo), s_lo(n_lo), &
             pts_hi(3, n_hi), w_hi(n_hi), f_hi(n_hi), b_hi(n_hi), s_hi(n_hi))

    call eval_cell_points_classified(cell, part, order_lo, n_lo, pts_lo, w_lo, b_lo, s_lo, err, lut=lut)
    if (.not. err%is_ok()) then
      deallocate(pts_lo, w_lo, f_lo, b_lo, s_lo, pts_hi, w_hi, f_hi, b_hi, s_hi); return
    end if
    call eval_cell_points_classified(cell, part, order_hi, n_hi, pts_hi, w_hi, b_hi, s_hi, err, lut=lut)
    if (.not. err%is_ok()) then
      deallocate(pts_lo, w_lo, f_lo, b_lo, s_lo, pts_hi, w_hi, f_hi, b_hi, s_hi); return
    end if

    if (present(fld)) then
      call field_eval_batch(fld, pts_lo, f_lo, err=err)
      if (.not. err%is_ok()) then
        deallocate(pts_lo, w_lo, f_lo, b_lo, s_lo, pts_hi, w_hi, f_hi, b_hi, s_hi); return
      end if
      call field_eval_batch(fld, pts_hi, f_hi, err=err)
      if (.not. err%is_ok()) then
        deallocate(pts_lo, w_lo, f_lo, b_lo, s_lo, pts_hi, w_hi, f_hi, b_hi, s_hi); return
      end if
    else
      f_lo = 1.0_dp; f_hi = 1.0_dp
    end if
    if (nb_exc > 0_i32) then
      call apply_octree_pou_weights(n_lo, pts_lo, nb_exc, beta_centers, beta_radii, f_lo, lat=part%lattice)
      call apply_octree_pou_weights(n_hi, pts_hi, nb_exc, beta_centers, beta_radii, f_hi, lat=part%lattice)
    end if

    nb_loc = 0_i32; sum_lo = 0.0_dp; sum_hi = 0.0_dp
    do q = 1_i32, n_lo
      if (s_lo(q) == CLASS_OK .and. b_lo(q) > 0_i64) then
        slot = 0_i32
        do k = 1_i32, nb_loc
          if (seen_bids(k) == b_lo(q)) then; slot = k; exit; end if
        end do
        if (slot == 0_i32 .and. nb_loc < MAX_CELL_BASINS) then
          nb_loc = nb_loc + 1_i32
          seen_bids(nb_loc) = b_lo(q)
          slot = nb_loc
        end if
        if (slot > 0_i32) sum_lo(slot) = sum_lo(slot) + w_lo(q) * f_lo(q)
      end if
    end do

    do q = 1_i32, n_hi
      if (s_hi(q) == CLASS_OK .and. b_hi(q) > 0_i64) then
        integral_hi = integral_hi + w_hi(q) * f_hi(q)
        abs_hi      = abs_hi      + w_hi(q) * abs(f_hi(q))
        slot = 0_i32
        do k = 1_i32, nb_loc
          if (seen_bids(k) == b_hi(q)) then; slot = k; exit; end if
        end do
        if (slot == 0_i32 .and. nb_loc < MAX_CELL_BASINS) then
          nb_loc = nb_loc + 1_i32
          seen_bids(nb_loc) = b_hi(q)
          slot = nb_loc
        end if
        if (slot > 0_i32) sum_hi(slot) = sum_hi(slot) + w_hi(q) * f_hi(q)
      else if (b_hi(q) == BASIN_AMBIGUOUS) then
        amb_hi = amb_hi + w_hi(q) * abs(f_hi(q))
      end if
    end do

    basin_diff = 0.0_dp
    do k = 1_i32, nb_loc
      basin_diff = basin_diff + abs(sum_hi(k) - sum_lo(k))
    end do
    ! Smooth total-integrand error on the full cell (independent of basin boundary)
    smooth_diff = abs(sum(w_hi * f_hi) - sum(w_lo * f_lo))

    deallocate(pts_lo, w_lo, f_lo, b_lo, s_lo, pts_hi, w_hi, f_hi, b_hi, s_hi)
    call err%clear()
  end subroutine eval_cell_error_pair

end module librsbint_cell_rules
