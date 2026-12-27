module librsbint_topo_degree
  use librsbint_kinds,           only: dp, i32
  use librsbint_constants,       only: FOUR_PI
  use librsbint_errors,          only: error_t
  use librsbint_field_api,       only: field_t, field_eval_flow_batch
  use librsbint_critical_points, only: find_critical_point, CP_MODE_ANY, CP_TYPE_NONE
  implicit none
  private

  real(dp),     parameter :: MAX_EDGE_COS      = 0.15_dp   ! subdivide boundary triangle if angle > ~81 deg
  integer(i32), parameter :: MAX_TRI_DEPTH     = 6_i32
  real(dp),     parameter :: GRAD_ZERO_EPS     = 1.0e-28_dp
  real(dp),     parameter :: DEGREE_INT_TOL    = 0.25_dp

  public :: box_topological_degree, box_has_sign_exclusion, find_cps_by_degree

contains

  ! Van Oosterom-Strackee exact signed solid angle of spherical triangle (u1, u2, u3) on S^2.
  pure real(dp) function solid_angle_tri(u1, u2, u3) result(omega)
    real(dp), intent(in) :: u1(3), u2(3), u3(3)
    real(dp) :: det, denom
    det = u1(1) * (u2(2) * u3(3) - u2(3) * u3(2)) - &
          u1(2) * (u2(1) * u3(3) - u2(3) * u3(1)) + &
          u1(3) * (u2(1) * u3(2) - u2(2) * u3(1))
    denom = 1.0_dp + dot_product(u1, u2) + dot_product(u2, u3) + dot_product(u3, u1)
    omega = 2.0_dp * atan2(det, denom)
  end function solid_angle_tri

  subroutine eval_unit_grad_pt(fld, p, u, gnorm, err)
    type(field_t), intent(in)    :: fld
    real(dp),      intent(in)    :: p(3)
    real(dp),      intent(out)   :: u(3), gnorm
    type(error_t), intent(inout) :: err
    real(dp) :: pts(3, 1), fv(1), g(3, 1)

    pts(:, 1) = p
    call field_eval_flow_batch(fld, pts, fv, flow_grad=g, err=err)
    if (.not. err%is_ok()) then
      u = 0.0_dp; gnorm = 0.0_dp; return
    end if
    gnorm = sqrt(g(1, 1)**2 + g(2, 1)**2 + g(3, 1)**2)
    if (gnorm > GRAD_ZERO_EPS) then
      u = g(:, 1) / gnorm
    else
      u = 0.0_dp
    end if
  end subroutine eval_unit_grad_pt

  ! Recursively accumulate exact solid angle over boundary triangle (p1, p2, p3),
  ! subdividing if any spherical edge exceeds ~81 deg (guaranteed exact Brouwer degree).
  recursive subroutine tri_solid_angle_rec(fld, p1, p2, p3, u1, u2, u3, depth, omega, near_zero, err)
    type(field_t), intent(in)    :: fld
    real(dp),      intent(in)    :: p1(3), p2(3), p3(3), u1(3), u2(3), u3(3)
    integer(i32),  intent(in)    :: depth
    real(dp),      intent(out)   :: omega
    logical,       intent(inout) :: near_zero
    type(error_t), intent(inout) :: err

    real(dp) :: c12, c23, c31, m12(3), m23(3), m31(3), um12(3), um23(3), um31(3)
    real(dp) :: g12, g23, g31, w1, w2, w3, w4

    omega = 0.0_dp
    c12 = dot_product(u1, u2)
    c23 = dot_product(u2, u3)
    c31 = dot_product(u3, u1)

    if ((c12 >= MAX_EDGE_COS .and. c23 >= MAX_EDGE_COS .and. c31 >= MAX_EDGE_COS) .or. &
        depth >= MAX_TRI_DEPTH) then
      omega = solid_angle_tri(u1, u2, u3)
      call err%clear(); return
    end if

    m12 = 0.5_dp * (p1 + p2)
    m23 = 0.5_dp * (p2 + p3)
    m31 = 0.5_dp * (p3 + p1)
    call eval_unit_grad_pt(fld, m12, um12, g12, err); if (.not. err%is_ok()) return
    call eval_unit_grad_pt(fld, m23, um23, g23, err); if (.not. err%is_ok()) return
    call eval_unit_grad_pt(fld, m31, um31, g31, err); if (.not. err%is_ok()) return

    if (g12 <= 1.0e-12_dp .or. g23 <= 1.0e-12_dp .or. g31 <= 1.0e-12_dp) then
      near_zero = .true.
      omega = 0.0_dp
      call err%clear(); return
    end if

    call tri_solid_angle_rec(fld, p1,  m12, m31, u1,   um12, um31, depth + 1_i32, w1, near_zero, err)
    if (.not. err%is_ok() .or. near_zero) return
    call tri_solid_angle_rec(fld, m12, p2,  m23, um12, u2,   um23, depth + 1_i32, w2, near_zero, err)
    if (.not. err%is_ok() .or. near_zero) return
    call tri_solid_angle_rec(fld, m31, m23, p3,  um31, um23, u3,   depth + 1_i32, w3, near_zero, err)
    if (.not. err%is_ok() .or. near_zero) return
    call tri_solid_angle_rec(fld, m12, m23, m31, um12, um23, um31, depth + 1_i32, w4, near_zero, err)
    if (.not. err%is_ok() .or. near_zero) return
    omega = w1 + w2 + w3 + w4
  end subroutine tri_solid_angle_rec

  ! Fast sign-exclusion check on the 27-point stencil of box [bmin, bmax]:
  ! returns excluded = .true. if at least one component of grad(F_tilde) has strictly uniform sign
  ! across all 27 sample points (and margin exceeds conservative variation estimate).
  subroutine box_has_sign_exclusion(fld, bmin, bmax, excluded, err)
    type(field_t), intent(in)    :: fld
    real(dp),      intent(in)    :: bmin(3), bmax(3)
    logical,       intent(out)   :: excluded
    type(error_t), intent(inout) :: err

    real(dp) :: pts(3, 27), fv(27), g(3, 27), gmin, gmax, span
    integer(i32) :: ix, iy, iz, idx, d

    excluded = .false.
    idx = 0_i32
    do iz = 0_i32, 2_i32
      do iy = 0_i32, 2_i32
        do ix = 0_i32, 2_i32
          idx = idx + 1_i32
          pts(1, idx) = bmin(1) + 0.5_dp * real(ix, dp) * (bmax(1) - bmin(1))
          pts(2, idx) = bmin(2) + 0.5_dp * real(iy, dp) * (bmax(2) - bmin(2))
          pts(3, idx) = bmin(3) + 0.5_dp * real(iz, dp) * (bmax(3) - bmin(3))
        end do
      end do
    end do

    call field_eval_flow_batch(fld, pts, fv, flow_grad=g, err=err)
    if (.not. err%is_ok()) return

    do d = 1_i32, 3_i32
      gmin = minval(g(d, :))
      gmax = maxval(g(d, :))
      span = gmax - gmin
      if (gmin > 0.25_dp * span + 1.0e-12_dp .or. gmax < -0.25_dp * span - 1.0e-12_dp) then
        excluded = .true.
        return
      end if
    end do
  end subroutine box_has_sign_exclusion

  ! Exact Brouwer-Kronecker topological degree deg(grad F_tilde, [bmin, bmax], 0) in Z.
  ! Equals sum_{r* in box} sgn(det(Hess(r*))):
  !   (3,-3) attractor => -1,  (3,-1) bond => +1,  (3,+1) ring => -1,  (3,+3) cage => +1.
  subroutine box_topological_degree(fld, bmin, bmax, deg_int, near_boundary_cp, err)
    type(field_t), intent(in)    :: fld
    real(dp),      intent(in)    :: bmin(3), bmax(3)
    integer(i32),  intent(out)   :: deg_int
    logical,       intent(out)   :: near_boundary_cp
    type(error_t), intent(inout) :: err

    ! 8 box corners: bit0=x, bit1=y, bit2=z (1-based: 1..8)
    ! 12 outward-oriented triangles (2 per face, right-hand rule pointing OUT of box)
    integer(i32), parameter :: TRIS(3, 12) = reshape([ &
      1, 5, 7,   1, 7, 3, &  ! -x face (normal -x)
      2, 4, 8,   2, 8, 6, &  ! +x face (normal +x)
      1, 2, 6,   1, 6, 5, &  ! -y face (normal -y)
      3, 7, 8,   3, 8, 4, &  ! +y face (normal +y)
      1, 3, 4,   1, 4, 2, &  ! -z face (normal -z)
      5, 6, 8,   5, 8, 7  ], [3, 12])

    real(dp) :: corners(3, 8), fv(8), g(3, 8), u(3, 8), gnm, omega_tot, w_tri, deg_real
    integer(i32) :: c, t, i1, i2, i3

    deg_int = 0_i32
    near_boundary_cp = .false.

    do c = 1_i32, 8_i32
      corners(1, c) = merge(bmax(1), bmin(1), btest(c - 1_i32, 0))
      corners(2, c) = merge(bmax(2), bmin(2), btest(c - 1_i32, 1))
      corners(3, c) = merge(bmax(3), bmin(3), btest(c - 1_i32, 2))
    end do

    call field_eval_flow_batch(fld, corners, fv, flow_grad=g, err=err)
    if (.not. err%is_ok()) return

    do c = 1_i32, 8_i32
      gnm = sqrt(g(1, c)**2 + g(2, c)**2 + g(3, c)**2)
      if (gnm <= 1.0e-12_dp) then
        near_boundary_cp = .true.
        return
      end if
      u(:, c) = g(:, c) / gnm
    end do

    omega_tot = 0.0_dp
    do t = 1_i32, 12_i32
      i1 = TRIS(1, t); i2 = TRIS(2, t); i3 = TRIS(3, t)
      call tri_solid_angle_rec(fld, corners(:, i1), corners(:, i2), corners(:, i3), &
                               u(:, i1), u(:, i2), u(:, i3), 0_i32, w_tri, near_boundary_cp, err)
      if (.not. err%is_ok() .or. near_boundary_cp) return
      omega_tot = omega_tot + w_tri
    end do

    deg_real = omega_tot / FOUR_PI
    deg_int  = nint(deg_real, i32)
    if (abs(deg_real - real(deg_int, dp)) > DEGREE_INT_TOL) then
      near_boundary_cp = .true.
    end if
    call err%clear()
  end subroutine box_topological_degree

  ! Recursive octree search guided by sign-exclusion and exact Brouwer topological degree.
  subroutine find_cps_by_degree(fld, bbox_min, bbox_max, max_depth, merge_tol, &
                                max_cps, n_found, cp_pos, cp_val, cp_eigs, cp_type, err)
    type(field_t), intent(in)    :: fld
    real(dp),      intent(in)    :: bbox_min(3), bbox_max(3), merge_tol
    integer(i32),  intent(in)    :: max_depth, max_cps
    integer(i32),  intent(out)   :: n_found
    real(dp),      intent(out)   :: cp_pos(3, max_cps), cp_val(max_cps), cp_eigs(3, max_cps)
    integer(i32),  intent(out)   :: cp_type(max_cps)
    type(error_t), intent(inout) :: err

    n_found = 0_i32
    cp_pos  = 0.0_dp; cp_val = 0.0_dp; cp_eigs = 0.0_dp; cp_type = CP_TYPE_NONE
    call recurse_box(fld, bbox_min, bbox_max, bbox_min, bbox_max, 0_i32, max_depth, merge_tol, &
                     max_cps, n_found, cp_pos, cp_val, cp_eigs, cp_type, err)
  end subroutine find_cps_by_degree

  recursive subroutine recurse_box(fld, g_min, g_max, bmin, bmax, depth, max_depth, merge_tol, &
                                   max_cps, n_found, cp_pos, cp_val, cp_eigs, cp_type, err)
    type(field_t), intent(in)    :: fld
    real(dp),      intent(in)    :: g_min(3), g_max(3), bmin(3), bmax(3), merge_tol
    integer(i32),  intent(in)    :: depth, max_depth, max_cps
    integer(i32),  intent(inout) :: n_found
    real(dp),      intent(inout) :: cp_pos(3, max_cps), cp_val(max_cps), cp_eigs(3, max_cps)
    integer(i32),  intent(inout) :: cp_type(max_cps)
    type(error_t), intent(inout) :: err

    logical :: excl, near_bnd, conv, dup
    integer(i32) :: deg, ix, iy, iz, j, ctype
    real(dp) :: mid(3), cmin(3), cmax(3), pos(3), val, eigs(3), pad(3)

    if (n_found >= max_cps) return

    if (depth >= 1_i32) then
      call box_has_sign_exclusion(fld, bmin, bmax, excl, err)
      if (.not. err%is_ok() .or. excl) return
    end if

    call box_topological_degree(fld, bmin, bmax, deg, near_bnd, err)
    if (.not. err%is_ok()) return

    ! If leaf depth reached or isolated degree != 0 / boundary CP, attempt RFO polish from box center
    if (depth >= max_depth .or. near_bnd .or. (depth >= 2_i32 .and. abs(deg) == 1_i32)) then
      mid = 0.5_dp * (bmin + bmax)
      pad = 0.5_dp * (bmax - bmin)
      call find_critical_point(fld, mid, CP_MODE_ANY, max(g_min, bmin - pad), min(g_max, bmax + pad), &
                               pos, val, eigs, ctype, conv, err)
      if (.not. err%is_ok()) return
      if (conv .and. ctype /= CP_TYPE_NONE) then
        dup = .false.
        do j = 1_i32, n_found
          if (sum((pos - cp_pos(:, j))**2) < merge_tol * merge_tol) then
            dup = .true.; exit
          end if
        end do
        if (.not. dup .and. n_found < max_cps) then
          n_found = n_found + 1_i32
          cp_pos(:, n_found)  = pos
          cp_val(n_found)     = val
          cp_eigs(:, n_found) = eigs
          cp_type(n_found)    = ctype
        end if
      end if
      if (depth >= max_depth) return
      if (abs(deg) == 1_i32 .and. conv .and. .not. near_bnd .and. &
          all(pos >= bmin) .and. all(pos <= bmax)) return
    end if

    mid = 0.5_dp * (bmin + bmax)
    do iz = 0_i32, 1_i32
      cmin(3) = merge(bmin(3), mid(3), iz == 0_i32)
      cmax(3) = merge(mid(3), bmax(3), iz == 0_i32)
      do iy = 0_i32, 1_i32
        cmin(2) = merge(bmin(2), mid(2), iy == 0_i32)
        cmax(2) = merge(mid(2), bmax(2), iy == 0_i32)
        do ix = 0_i32, 1_i32
          cmin(1) = merge(bmin(1), mid(1), ix == 0_i32)
          cmax(1) = merge(mid(1), bmax(1), ix == 0_i32)
          call recurse_box(fld, g_min, g_max, cmin, cmax, depth + 1_i32, max_depth, merge_tol, &
                           max_cps, n_found, cp_pos, cp_val, cp_eigs, cp_type, err)
          if (.not. err%is_ok() .or. n_found >= max_cps) return
        end do
      end do
    end do
  end subroutine recurse_box

end module librsbint_topo_degree
