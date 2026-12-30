module librsbint_cutcell_algoim
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_errors,      only: error_t, LIBRSBINT_ERR_ALLOC
  use librsbint_utils,       only: dgels
  use librsbint_labels,      only: CLASS_OK
  use librsbint_cell,        only: octree_cell_t, octree_lookup_t
  use librsbint_partition,   only: partition_t, PART_KIND_IMPLICIT, IMPLICIT_CUBE, implicit_signed_distance
  use librsbint_field_api,   only: field_eval_flow_batch
  use librsbint_classifier,  only: classify_points_cell_batch
  use librsbint_gauss_rules, only: gauss_legendre_01, box_tensor_rule
  implicit none
  private

  integer(i32), parameter :: MAX_ALGOIM_DEPTH = 4_i32
  integer(i32), parameter :: MAX_2D_DEPTH     = 4_i32
  real(dp),     parameter :: ROOT_TOL         = 1.0e-12_dp
  real(dp),     parameter :: MONO_GRAD_FRAC   = 0.25_dp

  ! Local quadratic level-set polynomial on cell [xmin, xmax]:
  !   u = (r - xmin) / (xmax - xmin) in [0, 1]^3
  !   phi(u) = c(1) + c(2)*u1 + c(3)*u2 + c(4)*u3
  !          + c(5)*u1^2 + c(6)*u1*u2 + c(7)*u1*u3 + c(8)*u2^2 + c(9)*u2*u3 + c(10)*u3^2
  type, public :: local_quad_phi_t
    real(dp) :: xmin(3)   = 0.0_dp
    real(dp) :: inv_h(3)  = 1.0_dp
    real(dp) :: coef(10)  = 0.0_dp
    logical  :: is_linear = .true.
  end type local_quad_phi_t

  public :: algoim_implicit_cell_rule, algoim_sphere_excision_rule
  public :: algoim_fit_gradient_flow_phi, algoim_gradient_flow_cutcell_rule, algoim_quad_phi_cell_rule
  public :: eval_local_quad_phi

contains

  pure real(dp) function eval_local_quad_phi(qphi, r) result(val)
    type(local_quad_phi_t), intent(in) :: qphi
    real(dp),               intent(in) :: r(3)
    real(dp) :: u(3)
    u = (r - qphi%xmin) * qphi%inv_h
    val = qphi%coef(1) + qphi%coef(2) * u(1) + qphi%coef(3) * u(2) + qphi%coef(4) * u(3)
    if (.not. qphi%is_linear) then
      val = val + qphi%coef(5) * u(1) * u(1) + qphi%coef(6) * u(1) * u(2) + &
                  qphi%coef(7) * u(1) * u(3) + qphi%coef(8) * u(2) * u(2) + &
                  qphi%coef(9) * u(2) * u(3) + qphi%coef(10) * u(3) * u(3)
    end if
  end function eval_local_quad_phi

  pure subroutine eval_phi_and_grad(mode, part, qphi, sph_ctr, sph_rad, r, val, grad)
    integer(i32),           intent(in)  :: mode  ! 1=implicit part, 2=local_quad_phi, 3=sphere exterior (r_beta - |r-c| <= 0)
    type(partition_t),      intent(in)  :: part
    type(local_quad_phi_t), intent(in)  :: qphi
    real(dp),               intent(in)  :: sph_ctr(3), sph_rad, r(3)
    real(dp),               intent(out) :: val, grad(3)
    real(dp) :: u(3), d(3), dist, h_fd, rp(3), rm(3)
    integer(i32) :: ax

    if (mode == 2_i32) then
      u   = (r - qphi%xmin) * qphi%inv_h
      val = eval_local_quad_phi(qphi, r)
      if (qphi%is_linear) then
        grad(1) = qphi%coef(2) * qphi%inv_h(1)
        grad(2) = qphi%coef(3) * qphi%inv_h(2)
        grad(3) = qphi%coef(4) * qphi%inv_h(3)
      else
        grad(1) = (qphi%coef(2) + 2.0_dp * qphi%coef(5) * u(1) + qphi%coef(6) * u(2) + qphi%coef(7) * u(3)) * qphi%inv_h(1)
        grad(2) = (qphi%coef(3) + qphi%coef(6) * u(1) + 2.0_dp * qphi%coef(8) * u(2) + qphi%coef(9) * u(3)) * qphi%inv_h(2)
        grad(3) = (qphi%coef(4) + qphi%coef(7) * u(1) + qphi%coef(9) * u(2) + 2.0_dp * qphi%coef(10) * u(3)) * qphi%inv_h(3)
      end if
    else if (mode == 3_i32) then
      ! Keep exterior of sphere B(sph_ctr, sph_rad): phi(r) = sph_rad - |r - sph_ctr| <= 0
      d    = r - sph_ctr
      dist = sqrt(d(1)**2 + d(2)**2 + d(3)**2)
      val  = sph_rad - dist
      if (dist > 1.0e-14_dp) then
        grad = -d / dist
      else
        grad = [0.0_dp, 0.0_dp, -1.0_dp]
      end if
    else
      val  = implicit_signed_distance(part, r)
      h_fd = 1.0e-6_dp
      do ax = 1_i32, 3_i32
        rp = r; rp(ax) = r(ax) + h_fd
        rm = r; rm(ax) = r(ax) - h_fd
        grad(ax) = (implicit_signed_distance(part, rp) - implicit_signed_distance(part, rm)) / (2.0_dp * h_fd)
      end do
    end if
  end subroutine eval_phi_and_grad

  pure real(dp) function eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r) result(val)
    integer(i32),           intent(in) :: mode
    type(partition_t),      intent(in) :: part
    type(local_quad_phi_t), intent(in) :: qphi
    real(dp),               intent(in) :: sph_ctr(3), sph_rad, r(3)
    real(dp) :: d(3)

    if (mode == 2_i32) then
      val = eval_local_quad_phi(qphi, r)
    else if (mode == 3_i32) then
      d   = r - sph_ctr
      val = sph_rad - sqrt(d(1)**2 + d(2)**2 + d(3)**2)
    else
      val = implicit_signed_distance(part, r)
    end if
  end function eval_phi_only

  ! Bracketed 1D root finder for phi(r(t)) = 0 along axis k in [a, b] where phi(a)*phi(b) <= 0.
  pure real(dp) function find_root_1d(mode, part, qphi, sph_ctr, sph_rad, r_base, ax, a, b, fa, fb) result(root)
    integer(i32),           intent(in) :: mode, ax
    type(partition_t),      intent(in) :: part
    type(local_quad_phi_t), intent(in) :: qphi
    real(dp),               intent(in) :: sph_ctr(3), sph_rad, r_base(3), a, b, fa, fb
    real(dp) :: lo, hi, flo, fhi, x, fx, gx(3), r_pt(3), x_new, tol
    integer(i32) :: it

    if (abs(fa) <= 1.0e-15_dp) then; root = a; return; end if
    if (abs(fb) <= 1.0e-15_dp) then; root = b; return; end if

    lo = a; hi = b; flo = fa; fhi = fb
    tol = ROOT_TOL * max(1.0_dp, abs(b - a))
    x = lo + (hi - lo) * abs(flo) / max(abs(flo) + abs(fhi), 1.0e-30_dp)

    do it = 1_i32, 32_i32
      if (abs(hi - lo) <= tol) exit
      r_pt     = r_base
      r_pt(ax) = x
      call eval_phi_and_grad(mode, part, qphi, sph_ctr, sph_rad, r_pt, fx, gx)
      if (abs(fx) <= 1.0e-14_dp) then
        root = x
        return
      end if

      if ((flo < 0.0_dp .and. fx < 0.0_dp) .or. (flo > 0.0_dp .and. fx > 0.0_dp)) then
        lo  = x; flo = fx
      else
        hi  = x; fhi = fx
      end if

      if (abs(gx(ax)) > 1.0e-14_dp) then
        x_new = x - fx / gx(ax)
      else
        x_new = 0.5_dp * (lo + hi)
      end if
      if (x_new <= lo .or. x_new >= hi) x_new = 0.5_dp * (lo + hi)
      x = x_new
    end do
    root = 0.5_dp * (lo + hi)
  end function find_root_1d

  ! Append a point to dynamic output buffers (doubling capacity as needed)
  subroutine append_pt(x, w, bid, npts, cap, pts, wts, bids)
    real(dp),     intent(in)    :: x(3), w
    integer(i64), intent(in)    :: bid
    integer(i32), intent(inout) :: npts, cap
    real(dp),     allocatable, intent(inout) :: pts(:,:), wts(:)
    integer(i64), allocatable, intent(inout) :: bids(:)
    real(dp),     allocatable :: p2(:,:), w2(:)
    integer(i64), allocatable :: b2(:)
    integer(i32) :: new_cap

    if (w <= 0.0_dp) return
    if (npts == cap) then
      new_cap = max(64_i32, 2_i32 * cap)
      allocate(p2(3, new_cap), w2(new_cap), b2(new_cap))
      if (npts > 0_i32) then
        p2(:, 1:npts) = pts(:, 1:npts)
        w2(1:npts)    = wts(1:npts)
        b2(1:npts)    = bids(1:npts)
      end if
      call move_alloc(p2, pts)
      call move_alloc(w2, wts)
      call move_alloc(b2, bids)
      cap = new_cap
    end if
    npts = npts + 1_i32
    pts(:, npts) = x
    wts(npts)    = w
    bids(npts)   = bid
  end subroutine append_pt

  ! Emit 1D Gauss-Legendre points on a single smooth segment [seg_a, seg_a + seg_len]
  subroutine emit_1d_segment(r_base, ax, seg_a, seg_len, h_col, w2d, order, x1, w1, ord_lo, x1l, w1l, &
                             bid, npts, cap, pts, wts, bids)
    real(dp),     intent(in)    :: r_base(3), seg_a, seg_len, h_col, w2d
    integer(i32), intent(in)    :: ax, order, ord_lo
    real(dp),     intent(in)    :: x1(order), w1(order), x1l(ord_lo), w1l(ord_lo)
    integer(i64), intent(in)    :: bid
    integer(i32), intent(inout) :: npts, cap
    real(dp),     allocatable, intent(inout) :: pts(:,:), wts(:)
    integer(i64), allocatable, intent(inout) :: bids(:)
    real(dp) :: r_pt(3)
    integer(i32) :: q

    if (seg_len <= 1.0e-14_dp) return
    if (seg_len > 0.30_dp * h_col .or. ord_lo == order) then
      do q = 1_i32, order
        r_pt = r_base; r_pt(ax) = seg_a + x1(q) * seg_len
        call append_pt(r_pt, w2d * w1(q) * seg_len, bid, npts, cap, pts, wts, bids)
      end do
    else
      do q = 1_i32, ord_lo
        r_pt = r_base; r_pt(ax) = seg_a + x1l(q) * seg_len
        call append_pt(r_pt, w2d * w1l(q) * seg_len, bid, npts, cap, pts, wts, bids)
      end do
    end if
  end subroutine emit_1d_segment

  ! Emit 1D Gauss-Legendre points along axis k on the smooth sub-intervals of [ak, bk]
  ! split by the unique root (if phi changes sign between ak and bk).
  subroutine emit_1d_column(mode, part, qphi, sph_ctr, sph_rad, r_base, ax, ak, bk, w2d, &
                            order, x1, w1, ord_lo, x1l, w1l, bid_neg, bid_pos, emit_pos, &
                            npts, cap, pts, wts, bids)
    integer(i32),           intent(in)    :: mode, ax, order, ord_lo
    type(partition_t),      intent(in)    :: part
    type(local_quad_phi_t), intent(in)    :: qphi
    real(dp),               intent(in)    :: sph_ctr(3), sph_rad, r_base(3), ak, bk, w2d
    real(dp),               intent(in)    :: x1(order), w1(order), x1l(ord_lo), w1l(ord_lo)
    integer(i64),           intent(in)    :: bid_neg, bid_pos
    logical,                intent(in)    :: emit_pos
    integer(i32),           intent(inout) :: npts, cap
    real(dp),     allocatable, intent(inout) :: pts(:,:), wts(:)
    integer(i64), allocatable, intent(inout) :: bids(:)

    real(dp) :: r_a(3), r_b(3), fa, fb, root, len1, len2, h_col

    r_a = r_base; r_a(ax) = ak
    r_b = r_base; r_b(ax) = bk
    fa  = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_a)
    fb  = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_b)
    h_col = bk - ak

    if (fa <= 0.0_dp .and. fb <= 0.0_dp) then
      call emit_1d_segment(r_base, ax, ak, h_col, h_col, w2d, order, x1, w1, ord_lo, x1l, w1l, &
                           bid_neg, npts, cap, pts, wts, bids)
    else if (fa > 0.0_dp .and. fb > 0.0_dp) then
      if (emit_pos) then
        call emit_1d_segment(r_base, ax, ak, h_col, h_col, w2d, order, x1, w1, ord_lo, x1l, w1l, &
                             bid_pos, npts, cap, pts, wts, bids)
      end if
    else
      root = find_root_1d(mode, part, qphi, sph_ctr, sph_rad, r_base, ax, ak, bk, fa, fb)
      len1 = root - ak
      len2 = bk - root
      if (fa <= 0.0_dp) then
        call emit_1d_segment(r_base, ax, ak,   len1, h_col, w2d, order, x1, w1, ord_lo, x1l, w1l, &
                             bid_neg, npts, cap, pts, wts, bids)
        if (emit_pos) call emit_1d_segment(r_base, ax, root, len2, h_col, w2d, order, x1, w1, &
                                           ord_lo, x1l, w1l, bid_pos, npts, cap, pts, wts, bids)
      else
        if (emit_pos) call emit_1d_segment(r_base, ax, ak,   len1, h_col, w2d, order, x1, w1, &
                                           ord_lo, x1l, w1l, bid_pos, npts, cap, pts, wts, bids)
        call emit_1d_segment(r_base, ax, root, len2, h_col, w2d, order, x1, w1, ord_lo, x1l, w1l, &
                             bid_neg, npts, cap, pts, wts, bids)
      end if
    end if
  end subroutine emit_1d_column

  ! 2D Algoim splitter on rectangle [u0, u1] x [v0, v1] for projected face curves phi(r, z_bot)=0
  ! and phi(r, z_top)=0: splits along whichever axis (u or v) has non-vanishing face gradient,
  ! then calls emit_1d_column at every generated 2D Gauss-Legendre node so the height function z*(u,v)
  ! is C^infty smooth on every sub-panel (achieving high-order O(h^{2p}) accuracy!).
  recursive subroutine algoim_2d_face_rec(mode, part, qphi, sph_ctr, sph_rad, &
                                          ax, a1, a2, ak, bk, u0, u1, v0, v1, depth, &
                                          order, x1, w1, ord_lo, x1l, w1l, bid_neg, bid_pos, emit_pos, &
                                          npts, cap, pts, wts, bids)
    integer(i32),           intent(in)    :: mode, ax, a1, a2, depth, order, ord_lo
    type(partition_t),      intent(in)    :: part
    type(local_quad_phi_t), intent(in)    :: qphi
    real(dp),               intent(in)    :: sph_ctr(3), sph_rad, ak, bk, u0, u1, v0, v1
    real(dp),               intent(in)    :: x1(order), w1(order), x1l(ord_lo), w1l(ord_lo)
    integer(i64),           intent(in)    :: bid_neg, bid_pos
    logical,                intent(in)    :: emit_pos
    integer(i32),           intent(inout) :: npts, cap
    real(dp),     allocatable, intent(inout) :: pts(:,:), wts(:)
    integer(i64), allocatable, intent(inout) :: bids(:)

    real(dp) :: r_pt(3), f_bot, f_top, g_bot(3), g_top(3), fb_min, fb_max, ft_min, ft_max
    real(dp) :: du, dv, diag2, sgn_bu, sgn_bv, sgn_tu, sgn_tv, gn2, u_val, v_val, cut_margin
    real(dp) :: r_lo(3), r_hi(3), f1, f2, cuts(4), bcuts(6), seg_len, b_len, b0, b1, h0, h1, b_val, h_val
    real(dp) :: wb_q, wh_q
    integer(i32) :: iu, iv, b_ax, h_ax, n_cuts, n_bcuts, iseg, ibseg, q1, q2, ob, oh
    logical :: bot_cuts, top_cuts, mono_u, mono_v, is_lin_phi

    is_lin_phi = (mode == 2_i32 .and. qphi%is_linear)
    fb_min =  huge(1.0_dp); fb_max = -huge(1.0_dp)
    ft_min =  huge(1.0_dp); ft_max = -huge(1.0_dp)
    du = u1 - u0; dv = v1 - v0; diag2 = hypot(du, dv)
    if (is_lin_phi) then
      do iv = 0_i32, 1_i32
        do iu = 0_i32, 1_i32
          r_pt(a1) = merge(u0, u1, iu == 0_i32)
          r_pt(a2) = merge(v0, v1, iv == 0_i32)
          r_pt(ax) = ak
          f_bot = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_pt)
          fb_min = min(fb_min, f_bot); fb_max = max(fb_max, f_bot)
          r_pt(ax) = bk
          f_top = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_pt)
          ft_min = min(ft_min, f_top); ft_max = max(ft_max, f_top)
        end do
      end do
      bot_cuts = (fb_min <= 0.0_dp .and. fb_max >= 0.0_dp)
      top_cuts = (ft_min <= 0.0_dp .and. ft_max >= 0.0_dp)
    else
      do iv = 0_i32, 2_i32
        do iu = 0_i32, 2_i32
          r_pt(a1) = u0 + 0.5_dp * real(iu, dp) * du
          r_pt(a2) = v0 + 0.5_dp * real(iv, dp) * dv
          r_pt(ax) = ak
          f_bot = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_pt)
          fb_min = min(fb_min, f_bot); fb_max = max(fb_max, f_bot)
          r_pt(ax) = bk
          f_top = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_pt)
          ft_min = min(ft_min, f_top); ft_max = max(ft_max, f_top)
        end do
      end do
      cut_margin = merge(0.05_dp, 0.15_dp, mode == 3_i32) * diag2
      bot_cuts = (fb_min <= cut_margin .and. fb_max >= -cut_margin)
      top_cuts = (ft_min <= cut_margin .and. ft_max >= -cut_margin)
    end if

    ! If neither bottom nor top face curve enters [u0,u1]x[v0,v1], height function is smooth across all of it!
    if (.not. bot_cuts .and. .not. top_cuts) then
      do q2 = 1_i32, order
        v_val = v0 + x1(q2) * dv
        do q1 = 1_i32, order
          u_val = u0 + x1(q1) * du
          r_pt(a1) = u_val; r_pt(a2) = v_val; r_pt(ax) = ak
          call emit_1d_column(mode, part, qphi, sph_ctr, sph_rad, r_pt, ax, ak, bk, &
                              w1(q1) * du * w1(q2) * dv, order, x1, w1, ord_lo, x1l, w1l, &
                              bid_neg, bid_pos, emit_pos, npts, cap, pts, wts, bids)
        end do
      end do
      return
    end if

    ! Determine if face curve(s) are strictly monotone (uniform sign!) across the ENTIRE 2D rectangle
    r_pt(a1) = 0.5_dp * (u0 + u1); r_pt(a2) = 0.5_dp * (v0 + v1)
    r_pt(ax) = ak; call eval_phi_and_grad(mode, part, qphi, sph_ctr, sph_rad, r_pt, f_bot, g_bot)
    r_pt(ax) = bk; call eval_phi_and_grad(mode, part, qphi, sph_ctr, sph_rad, r_pt, f_top, g_top)
    if (is_lin_phi) then
      gn2    = hypot(g_bot(a1), g_bot(a2))
      mono_v = (abs(g_bot(a2)) > 0.25_dp * gn2 + 1.0e-12_dp)
      mono_u = (abs(g_bot(a1)) > 0.25_dp * gn2 + 1.0e-12_dp)
    else
      sgn_bu = merge(1.0_dp, -1.0_dp, g_bot(a1) >= 0.0_dp)
      sgn_bv = merge(1.0_dp, -1.0_dp, g_bot(a2) >= 0.0_dp)
      sgn_tu = merge(1.0_dp, -1.0_dp, g_top(a1) >= 0.0_dp)
      sgn_tv = merge(1.0_dp, -1.0_dp, g_top(a2) >= 0.0_dp)

      mono_v = .true.; mono_u = .true.
      do iv = 0_i32, 2_i32
        do iu = 0_i32, 2_i32
          r_pt(a1) = u0 + 0.5_dp * real(iu, dp) * du
          r_pt(a2) = v0 + 0.5_dp * real(iv, dp) * dv
          if (bot_cuts) then
            r_pt(ax) = ak
            call eval_phi_and_grad(mode, part, qphi, sph_ctr, sph_rad, r_pt, f_bot, g_bot)
            gn2 = hypot(g_bot(a1), g_bot(a2))
            if (sgn_bv * g_bot(a2) <= 0.25_dp * gn2 + 1.0e-12_dp) mono_v = .false.
            if (sgn_bu * g_bot(a1) <= 0.25_dp * gn2 + 1.0e-12_dp) mono_u = .false.
          end if
          if (top_cuts) then
            r_pt(ax) = bk
            call eval_phi_and_grad(mode, part, qphi, sph_ctr, sph_rad, r_pt, f_top, g_top)
            gn2 = hypot(g_top(a1), g_top(a2))
            if (sgn_tv * g_top(a2) <= 0.25_dp * gn2 + 1.0e-12_dp) mono_v = .false.
            if (sgn_tu * g_top(a1) <= 0.25_dp * gn2 + 1.0e-12_dp) mono_u = .false.
          end if
        end do
      end do
    end if

    if (.not. mono_v .and. .not. mono_u .and. depth < merge(2_i32, MAX_2D_DEPTH, mode >= 2_i32)) then
      ! Subdivide 2D rectangle into 2 halves along longer edge
      if (du >= dv) then
        call algoim_2d_face_rec(mode, part, qphi, sph_ctr, sph_rad, ax, a1, a2, ak, bk, &
                                u0, 0.5_dp * (u0 + u1), v0, v1, depth + 1_i32, order, x1, w1, &
                                ord_lo, x1l, w1l, bid_neg, bid_pos, emit_pos, npts, cap, pts, wts, bids)
        call algoim_2d_face_rec(mode, part, qphi, sph_ctr, sph_rad, ax, a1, a2, ak, bk, &
                                0.5_dp * (u0 + u1), u1, v0, v1, depth + 1_i32, order, x1, w1, &
                                ord_lo, x1l, w1l, bid_neg, bid_pos, emit_pos, npts, cap, pts, wts, bids)
      else
        call algoim_2d_face_rec(mode, part, qphi, sph_ctr, sph_rad, ax, a1, a2, ak, bk, &
                                u0, u1, v0, 0.5_dp * (v0 + v1), depth + 1_i32, order, x1, w1, &
                                ord_lo, x1l, w1l, bid_neg, bid_pos, emit_pos, npts, cap, pts, wts, bids)
        call algoim_2d_face_rec(mode, part, qphi, sph_ctr, sph_rad, ax, a1, a2, ak, bk, &
                                u0, u1, 0.5_dp * (v0 + v1), v1, depth + 1_i32, order, x1, w1, &
                                ord_lo, x1l, w1l, bid_neg, bid_pos, emit_pos, npts, cap, pts, wts, bids)
      end if
      return
    end if

    ! Split along chosen height axis h_ax (base axis b_ax): unified Saye 2D->1D pass
    if (mono_v .or. (.not. mono_u)) then
      b_ax = a1; h_ax = a2; b0 = u0; b1 = u1; h0 = v0; h1 = v1
    else
      b_ax = a2; h_ax = a1; b0 = v0; b1 = v1; h0 = u0; h1 = u1
    end if

    ! Find all roots of phi_bot=0 and phi_top=0 along edges h=h0 and h=h1 to partition base axis [b0, b1]
    n_bcuts = 2_i32; bcuts(1) = b0; bcuts(2) = b1
    do iv = 0_i32, 1_i32
      h_val = merge(h0, h1, iv == 0_i32)
      if (bot_cuts) then
        r_lo(b_ax) = b0; r_lo(h_ax) = h_val; r_lo(ax) = ak
        r_hi(b_ax) = b1; r_hi(h_ax) = h_val; r_hi(ax) = ak
        f1 = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_lo)
        f2 = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_hi)
        if (f1 * f2 < 0.0_dp .and. n_bcuts < 6_i32) then
          n_bcuts = n_bcuts + 1_i32
          bcuts(n_bcuts) = find_root_1d(mode, part, qphi, sph_ctr, sph_rad, r_lo, b_ax, b0, b1, f1, f2)
        end if
      end if
      if (top_cuts) then
        r_lo(b_ax) = b0; r_lo(h_ax) = h_val; r_lo(ax) = bk
        r_hi(b_ax) = b1; r_hi(h_ax) = h_val; r_hi(ax) = bk
        f1 = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_lo)
        f2 = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_hi)
        if (f1 * f2 < 0.0_dp .and. n_bcuts < 6_i32) then
          n_bcuts = n_bcuts + 1_i32
          bcuts(n_bcuts) = find_root_1d(mode, part, qphi, sph_ctr, sph_rad, r_lo, b_ax, b0, b1, f1, f2)
        end if
      end if
    end do
    call sort_dp_small(bcuts, n_bcuts)

    do ibseg = 1_i32, n_bcuts - 1_i32
      b_len = bcuts(ibseg + 1_i32) - bcuts(ibseg)
      if (b_len <= 1.0e-13_dp) cycle
      ob = merge(order, ord_lo, b_len > 0.30_dp * (b1 - b0) .or. ord_lo == order)
      do q1 = 1_i32, ob
        if (ob == order) then
          b_val = bcuts(ibseg) + x1(q1) * b_len
          wb_q  = w1(q1) * b_len
        else
          b_val = bcuts(ibseg) + x1l(q1) * b_len
          wb_q  = w1l(q1) * b_len
        end if
        n_cuts = 2_i32; cuts(1) = h0; cuts(2) = h1

        if (bot_cuts) then
          r_lo(b_ax) = b_val; r_lo(h_ax) = h0; r_lo(ax) = ak
          r_hi(b_ax) = b_val; r_hi(h_ax) = h1; r_hi(ax) = ak
          f1 = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_lo)
          f2 = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_hi)
          if (f1 * f2 < 0.0_dp) then
            n_cuts = n_cuts + 1_i32
            cuts(n_cuts) = find_root_1d(mode, part, qphi, sph_ctr, sph_rad, r_lo, h_ax, h0, h1, f1, f2)
          end if
        end if
        if (top_cuts) then
          r_lo(b_ax) = b_val; r_lo(h_ax) = h0; r_lo(ax) = bk
          r_hi(b_ax) = b_val; r_hi(h_ax) = h1; r_hi(ax) = bk
          f1 = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_lo)
          f2 = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_hi)
          if (f1 * f2 < 0.0_dp) then
            n_cuts = n_cuts + 1_i32
            cuts(n_cuts) = find_root_1d(mode, part, qphi, sph_ctr, sph_rad, r_lo, h_ax, h0, h1, f1, f2)
          end if
        end if
        call sort_dp_small(cuts, n_cuts)

        do iseg = 1_i32, n_cuts - 1_i32
          seg_len = cuts(iseg + 1_i32) - cuts(iseg)
          if (seg_len <= 1.0e-13_dp) cycle
          oh = merge(order, ord_lo, seg_len > 0.30_dp * (h1 - h0) .or. ord_lo == order)
          do q2 = 1_i32, oh
            if (oh == order) then
              h_val = cuts(iseg) + x1(q2) * seg_len
              wh_q  = w1(q2) * seg_len
            else
              h_val = cuts(iseg) + x1l(q2) * seg_len
              wh_q  = w1l(q2) * seg_len
            end if
            r_pt(b_ax) = b_val; r_pt(h_ax) = h_val; r_pt(ax) = ak
            call emit_1d_column(mode, part, qphi, sph_ctr, sph_rad, r_pt, ax, ak, bk, &
                                wb_q * wh_q, order, x1, w1, ord_lo, x1l, w1l, &
                                bid_neg, bid_pos, emit_pos, npts, cap, pts, wts, bids)
          end do
        end do
      end do
    end do
  end subroutine algoim_2d_face_rec

  pure subroutine sort_dp_small(arr, n)
    real(dp),     intent(inout) :: arr(:)
    integer(i32), intent(in)    :: n
    integer(i32) :: i, j
    real(dp) :: t
    do i = 1_i32, n - 1_i32
      do j = i + 1_i32, n
        if (arr(j) < arr(i)) then
          t = arr(i); arr(i) = arr(j); arr(j) = t
        end if
      end do
    end do
  end subroutine sort_dp_small

  ! Core 3D Saye (Algoim) recursive dimension reduction on box [bmin, bmax].
  recursive subroutine algoim_3d_rec(mode, part, qphi, sph_ctr, sph_rad, bmin, bmax, depth, &
                                     order, x1, w1, ord_lo, x1l, w1l, bid_neg, bid_pos, emit_pos, &
                                     npts, cap, pts, wts, bids)
    integer(i32),           intent(in)    :: mode, depth, order, ord_lo
    type(partition_t),      intent(in)    :: part
    type(local_quad_phi_t), intent(in)    :: qphi
    real(dp),               intent(in)    :: sph_ctr(3), sph_rad, bmin(3), bmax(3)
    real(dp),               intent(in)    :: x1(order), w1(order), x1l(ord_lo), w1l(ord_lo)
    integer(i64),           intent(in)    :: bid_neg, bid_pos
    logical,                intent(in)    :: emit_pos
    integer(i32),           intent(inout) :: npts, cap
    real(dp),     allocatable, intent(inout) :: pts(:,:), wts(:)
    integer(i64), allocatable, intent(inout) :: bids(:)

    real(dp) :: span(3), ctr(3), fc, gc(3), r_pt(3), fv, gv(3), fmin, fmax, gnorm, sgn_k
    real(dp) :: gk_min, gk_max, t_pts(3, order*order*order), t_wts(order*order*order), mid
    real(dp) :: c1_min(3), c1_max(3), c2_min(3), c2_max(3), d_near(3), d_far(3), dmin2, dmax2
    integer(i32) :: ix, iy, iz, ax, a1, a2, split_d, q, nt
    logical :: is_mono

    span = bmax - bmin
    ctr  = 0.5_dp * (bmin + bmax)

    ! Exact closed-form box-sphere cull for sphere excision (mode==3): avoids unnecessary recursion
    if (mode == 3_i32) then
      d_near = max(0.0_dp, max(bmin - sph_ctr, sph_ctr - bmax))
      dmin2  = d_near(1)**2 + d_near(2)**2 + d_near(3)**2
      if (dmin2 >= sph_rad * sph_rad) then
        call box_tensor_rule(bmin, bmax, order, t_pts, t_wts)
        nt = order * order * order
        do q = 1_i32, nt
          call append_pt(t_pts(:, q), t_wts(q), bid_neg, npts, cap, pts, wts, bids)
        end do
        return
      end if
      d_far = max(abs(bmin - sph_ctr), abs(bmax - sph_ctr))
      dmax2 = d_far(1)**2 + d_far(2)**2 + d_far(3)**2
      if (dmax2 <= sph_rad * sph_rad) return
    end if

    call eval_phi_and_grad(mode, part, qphi, sph_ctr, sph_rad, ctr, fc, gc)

    ! Pick candidate height axis k maximizing |d_k phi(ctr)|
    ax = 1_i32
    if (abs(gc(2)) > abs(gc(ax))) ax = 2_i32
    if (abs(gc(3)) > abs(gc(ax))) ax = 3_i32
    sgn_k = merge(1.0_dp, -1.0_dp, gc(ax) >= 0.0_dp)

    if (mode == 2_i32 .and. qphi%is_linear) then
      is_mono = .true.
      fmin =  huge(1.0_dp); fmax = -huge(1.0_dp)
      do iz = 0_i32, 1_i32
        do iy = 0_i32, 1_i32
          do ix = 0_i32, 1_i32
            r_pt(1) = merge(bmin(1), bmax(1), ix == 0_i32)
            r_pt(2) = merge(bmin(2), bmax(2), iy == 0_i32)
            r_pt(3) = merge(bmin(3), bmax(3), iz == 0_i32)
            fv = eval_phi_only(mode, part, qphi, sph_ctr, sph_rad, r_pt)
            fmin = min(fmin, fv); fmax = max(fmax, fv)
          end do
        end do
      end do
      if (fmax <= 0.0_dp) then
        call box_tensor_rule(bmin, bmax, order, t_pts, t_wts)
        nt = order * order * order
        do q = 1_i32, nt
          call append_pt(t_pts(:, q), t_wts(q), bid_neg, npts, cap, pts, wts, bids)
        end do
        return
      else if (fmin >= 0.0_dp) then
        if (emit_pos) then
          call box_tensor_rule(bmin, bmax, order, t_pts, t_wts)
          nt = order * order * order
          do q = 1_i32, nt
            call append_pt(t_pts(:, q), t_wts(q), bid_pos, npts, cap, pts, wts, bids)
          end do
        end if
        return
      end if
    else
      fmin   =  huge(1.0_dp); fmax   = -huge(1.0_dp)
      gk_min =  huge(1.0_dp); gk_max = -huge(1.0_dp)
      is_mono = .true.

      do iz = 0_i32, 2_i32
        do iy = 0_i32, 2_i32
          do ix = 0_i32, 2_i32
            r_pt(1) = bmin(1) + 0.5_dp * real(ix, dp) * span(1)
            r_pt(2) = bmin(2) + 0.5_dp * real(iy, dp) * span(2)
            r_pt(3) = bmin(3) + 0.5_dp * real(iz, dp) * span(3)
            call eval_phi_and_grad(mode, part, qphi, sph_ctr, sph_rad, r_pt, fv, gv)
            fmin = min(fmin, fv); fmax = max(fmax, fv)
            gnorm = sqrt(gv(1)**2 + gv(2)**2 + gv(3)**2)
            gk_min = min(gk_min, sgn_k * gv(ax))
            gk_max = max(gk_max, sgn_k * gv(ax))
            if (sgn_k * gv(ax) <= MONO_GRAD_FRAC * gnorm + 1.0e-12_dp) is_mono = .false.
          end do
        end do
      end do

      ! Fast exit ONLY when strictly certified inside/outside with full half-step Lipschitz margin (0.3*diag)
      if (fmax < -0.3_dp * sqrt(sum(span**2))) then
        call box_tensor_rule(bmin, bmax, order, t_pts, t_wts)
        nt = order * order * order
        do q = 1_i32, nt
          call append_pt(t_pts(:, q), t_wts(q), bid_neg, npts, cap, pts, wts, bids)
        end do
        return
      else if (fmin > 0.3_dp * sqrt(sum(span**2))) then
        if (emit_pos) then
          call box_tensor_rule(bmin, bmax, order, t_pts, t_wts)
          nt = order * order * order
          do q = 1_i32, nt
            call append_pt(t_pts(:, q), t_wts(q), bid_pos, npts, cap, pts, wts, bids)
          end do
        end if
        return
      end if
    end if

    if (.not. is_mono .and. depth < merge(3_i32, MAX_ALGOIM_DEPTH, mode >= 2_i32)) then
      split_d = 1_i32
      if (span(2) > span(split_d)) split_d = 2_i32
      if (span(3) > span(split_d)) split_d = 3_i32
      mid = 0.5_dp * (bmin(split_d) + bmax(split_d))
      c1_min = bmin; c1_max = bmax; c1_max(split_d) = mid
      c2_min = bmin; c2_max = bmax; c2_min(split_d) = mid
      call algoim_3d_rec(mode, part, qphi, sph_ctr, sph_rad, c1_min, c1_max, depth + 1_i32, &
                         order, x1, w1, ord_lo, x1l, w1l, bid_neg, bid_pos, emit_pos, npts, cap, pts, wts, bids)
      call algoim_3d_rec(mode, part, qphi, sph_ctr, sph_rad, c2_min, c2_max, depth + 1_i32, &
                         order, x1, w1, ord_lo, x1l, w1l, bid_neg, bid_pos, emit_pos, npts, cap, pts, wts, bids)
      return
    end if

    a1 = mod(ax, 3_i32) + 1_i32
    a2 = mod(ax + 1_i32, 3_i32) + 1_i32
    call algoim_2d_face_rec(mode, part, qphi, sph_ctr, sph_rad, ax, a1, a2, &
                            bmin(ax), bmax(ax), bmin(a1), bmax(a1), bmin(a2), bmax(a2), &
                            0_i32, order, x1, w1, ord_lo, x1l, w1l, bid_neg, bid_pos, emit_pos, &
                            npts, cap, pts, wts, bids)
  end subroutine algoim_3d_rec

  ! Public entry 1: High-order Saye (Algoim) quadrature for an analytic implicit domain cell
  subroutine algoim_implicit_cell_rule(cell, part, order, npts, pts, wts, bids, err)
    type(octree_cell_t), intent(in)  :: cell
    type(partition_t),   intent(in)  :: part
    integer(i32),        intent(in)  :: order
    integer(i32),        intent(out) :: npts
    real(dp),     allocatable, intent(out) :: pts(:,:), wts(:)
    integer(i64), allocatable, intent(out) :: bids(:)
    type(error_t),       intent(inout) :: err

    type(local_quad_phi_t) :: dummy_phi
    real(dp) :: x1(order), w1(order), z3(3), lo(3), hi(3)
    real(dp), allocatable :: x1l(:), w1l(:)
    integer(i32) :: cap, ord_lo

    ! Axis-aligned IMPLICIT_CUBE: exact box-box intersection avoids recursing on sharp corners!
    if (part%implicit_kind == IMPLICIT_CUBE) then
      lo = max(cell%xmin, part%center1 - part%radii)
      hi = min(cell%xmax, part%center1 + part%radii)
      if (any(hi <= lo + 1.0e-14_dp)) then
        npts = 0_i32
        allocate(pts(3, 1), wts(1), bids(1))
      else
        npts = order * order * order
        allocate(pts(3, npts), wts(npts), bids(npts))
        call box_tensor_rule(lo, hi, order, pts, wts)
        bids = part%implicit_basin_id
      end if
      call err%clear(); return
    end if

    npts = 0_i32; cap = max(64_i32, 2_i32 * order * order * order)
    allocate(pts(3, cap), wts(cap), bids(cap))
    z3 = 0.0_dp
    ord_lo = max(2_i32, order - 1_i32)
    allocate(x1l(ord_lo), w1l(ord_lo))
    call gauss_legendre_01(order, x1, w1)
    call gauss_legendre_01(ord_lo, x1l, w1l)
    call algoim_3d_rec(1_i32, part, dummy_phi, z3, 0.0_dp, cell%xmin, cell%xmax, 0_i32, &
                       order, x1, w1, ord_lo, x1l, w1l, part%implicit_basin_id, 0_i64, .false., &
                       npts, cap, pts, wts, bids)
    deallocate(x1l, w1l)
    call err%clear()
  end subroutine algoim_implicit_cell_rule

  ! Public entry 2: Exact analytic trig-mapped Gauss-Legendre rule for box [xmin, xmax] \ B(sph_ctr, sph_rad).
  ! Uses x - cx = R*sin(phi) and y - cy = r_x*sin(theta) inside the equatorial disk so every
  ! sqrt(R^2 - dx^2 - dy^2) singularity vanishes analytically (exact for 0, 1, or 2 sphere crossings!).
  subroutine algoim_sphere_excision_rule(xmin, xmax, sph_ctr, sph_rad, basin_id, order, &
                                         npts, pts, wts, bids, err)
    real(dp),      intent(in)    :: xmin(3), xmax(3), sph_ctr(3), sph_rad
    integer(i64),  intent(in)    :: basin_id
    integer(i32),  intent(in)    :: order
    integer(i32),  intent(out)   :: npts
    real(dp),      allocatable, intent(out) :: pts(:,:), wts(:)
    integer(i64),  allocatable, intent(out) :: bids(:)
    type(error_t), intent(inout) :: err

    integer(i32) :: cap, ord_hi, ord_lo, ox, oy, oz, n_r2, n_xc, n_xu, n_yc, n_yu, ix, iy, qx, qy, qz, k, nz_seg, iseg
    real(dp), allocatable :: x1h(:), w1h(:), x1l(:), w1l(:), x_nodes(:), x_wts(:), y_nodes(:), y_wts(:)
    real(dp) :: x0, y0, z0, x1b, y1b, z1b, lx, ly, lz, cx, cy, cz, r2, rr, dz, dy, dx, xv, yv, zv, wx, wxy
    real(dp) :: r2_list(3), xcuts(24), xu(24), ycuts(12), yu(12), zseg_a(2), zseg_b(2)
    real(dp) :: xa, xb, ya, yb, pa, pb, ta, tb, dx2, rx2, rx, rem, zm, zp, dz_seg, pt3(3)

    x0 = xmin(1); y0 = xmin(2); z0 = xmin(3)
    x1b = xmax(1); y1b = xmax(2); z1b = xmax(3)
    lx = x1b - x0; ly = y1b - y0; lz = z1b - z0
    cx = sph_ctr(1); cy = sph_ctr(2); cz = sph_ctr(3)
    r2 = sph_rad * sph_rad

    ord_hi = max(2_i32, order)
    ord_lo = max(2_i32, order - 1_i32)
    npts = 0_i32; cap = max(64_i32, 4_i32 * ord_hi * ord_hi * ord_hi)
    allocate(pts(3, cap), wts(cap), bids(cap), &
             x1h(ord_hi), w1h(ord_hi), x1l(ord_lo), w1l(ord_lo), &
             x_nodes(ord_hi), x_wts(ord_hi), y_nodes(ord_hi), y_wts(ord_hi))
    call gauss_legendre_01(ord_hi, x1h, w1h)
    call gauss_legendre_01(ord_lo, x1l, w1l)

    ! Radii squared of equator (R^2) and bottom/top face circles (z = z0, z1b)
    n_r2 = 1_i32
    r2_list(1) = r2
    dz = z0 - cz
    if (r2 > dz * dz) then
      n_r2 = n_r2 + 1_i32; r2_list(n_r2) = r2 - dz * dz
    end if
    dz = z1b - cz
    if (r2 > dz * dz) then
      n_r2 = n_r2 + 1_i32; r2_list(n_r2) = r2 - dz * dz
    end if

    ! Exact x-breakpoints: box edges, cx, circle extrema, and circle intersections with y = y0, y1b
    n_xc = 2_i32; xcuts(1) = x0; xcuts(2) = x1b
    if (cx > x0 .and. cx < x1b) then
      n_xc = n_xc + 1_i32; xcuts(n_xc) = cx
    end if
    do k = 1_i32, n_r2
      rr = sqrt(r2_list(k))
      if (cx - rr > x0 .and. cx - rr < x1b) then
        n_xc = n_xc + 1_i32; xcuts(n_xc) = cx - rr
      end if
      if (cx + rr > x0 .and. cx + rr < x1b) then
        n_xc = n_xc + 1_i32; xcuts(n_xc) = cx + rr
      end if
      do iseg = 1_i32, 2_i32
        dy = merge(y0, y1b, iseg == 1_i32) - cy
        if (r2_list(k) > dy * dy) then
          dx = sqrt(r2_list(k) - dy * dy)
          if (cx - dx > x0 .and. cx - dx < x1b) then
            n_xc = n_xc + 1_i32; xcuts(n_xc) = cx - dx
          end if
          if (cx + dx > x0 .and. cx + dx < x1b) then
            n_xc = n_xc + 1_i32; xcuts(n_xc) = cx + dx
          end if
        end if
      end do
    end do
    call sort_dp_small(xcuts, n_xc)
    n_xu = 1_i32; xu(1) = xcuts(1)
    do k = 2_i32, n_xc
      if (xcuts(k) - xu(n_xu) > 1.0e-13_dp) then
        n_xu = n_xu + 1_i32; xu(n_xu) = xcuts(k)
      end if
    end do

    do ix = 1_i32, n_xu - 1_i32
      xa = xu(ix); xb = xu(ix + 1_i32)
      ox = merge(ord_hi, ord_lo, (xb - xa) > 0.25_dp * lx)
      if (xa >= cx - sph_rad - 1.0e-13_dp .and. xb <= cx + sph_rad + 1.0e-13_dp .and. sph_rad > 1.0e-14_dp) then
        pa = asin(max(-1.0_dp, min(1.0_dp, (xa - cx) / sph_rad)))
        pb = asin(max(-1.0_dp, min(1.0_dp, (xb - cx) / sph_rad)))
        if (ox == ord_hi) then
          do qx = 1_i32, ox
            x_nodes(qx) = cx + sph_rad * sin(pa + x1h(qx) * (pb - pa))
            x_wts(qx)   = w1h(qx) * (pb - pa) * sph_rad * cos(pa + x1h(qx) * (pb - pa))
          end do
        else
          do qx = 1_i32, ox
            x_nodes(qx) = cx + sph_rad * sin(pa + x1l(qx) * (pb - pa))
            x_wts(qx)   = w1l(qx) * (pb - pa) * sph_rad * cos(pa + x1l(qx) * (pb - pa))
          end do
        end if
      else
        if (ox == ord_hi) then
          do qx = 1_i32, ox
            x_nodes(qx) = xa + x1h(qx) * (xb - xa)
            x_wts(qx)   = w1h(qx) * (xb - xa)
          end do
        else
          do qx = 1_i32, ox
            x_nodes(qx) = xa + x1l(qx) * (xb - xa)
            x_wts(qx)   = w1l(qx) * (xb - xa)
          end do
        end if
      end if

      do qx = 1_i32, ox
        xv = x_nodes(qx); wx = x_wts(qx)
        dx2 = (xv - cx) * (xv - cx)
        rx2 = r2 - dx2
        rx  = merge(sqrt(max(0.0_dp, rx2)), 0.0_dp, rx2 > 0.0_dp)

        n_yc = 2_i32; ycuts(1) = y0; ycuts(2) = y1b
        if (rx > 0.0_dp .and. cy > y0 .and. cy < y1b) then
          n_yc = n_yc + 1_i32; ycuts(n_yc) = cy
        end if
        do k = 1_i32, n_r2
          if (r2_list(k) > dx2) then
            dy = sqrt(r2_list(k) - dx2)
            if (cy - dy > y0 .and. cy - dy < y1b) then
              n_yc = n_yc + 1_i32; ycuts(n_yc) = cy - dy
            end if
            if (cy + dy > y0 .and. cy + dy < y1b) then
              n_yc = n_yc + 1_i32; ycuts(n_yc) = cy + dy
            end if
          end if
        end do
        call sort_dp_small(ycuts, n_yc)
        n_yu = 1_i32; yu(1) = ycuts(1)
        do k = 2_i32, n_yc
          if (ycuts(k) - yu(n_yu) > 1.0e-13_dp) then
            n_yu = n_yu + 1_i32; yu(n_yu) = ycuts(k)
          end if
        end do

        do iy = 1_i32, n_yu - 1_i32
          ya = yu(iy); yb = yu(iy + 1_i32)
          oy = merge(ord_hi, ord_lo, (yb - ya) > 0.25_dp * ly)
          if (rx > 1.0e-14_dp .and. ya >= cy - rx - 1.0e-13_dp .and. yb <= cy + rx + 1.0e-13_dp) then
            ta = asin(max(-1.0_dp, min(1.0_dp, (ya - cy) / rx)))
            tb = asin(max(-1.0_dp, min(1.0_dp, (yb - cy) / rx)))
            if (oy == ord_hi) then
              do qy = 1_i32, oy
                y_nodes(qy) = cy + rx * sin(ta + x1h(qy) * (tb - ta))
                y_wts(qy)   = w1h(qy) * (tb - ta) * rx * cos(ta + x1h(qy) * (tb - ta))
              end do
            else
              do qy = 1_i32, oy
                y_nodes(qy) = cy + rx * sin(ta + x1l(qy) * (tb - ta))
                y_wts(qy)   = w1l(qy) * (tb - ta) * rx * cos(ta + x1l(qy) * (tb - ta))
              end do
            end if
          else
            if (oy == ord_hi) then
              do qy = 1_i32, oy
                y_nodes(qy) = ya + x1h(qy) * (yb - ya)
                y_wts(qy)   = w1h(qy) * (yb - ya)
              end do
            else
              do qy = 1_i32, oy
                y_nodes(qy) = ya + x1l(qy) * (yb - ya)
                y_wts(qy)   = w1l(qy) * (yb - ya)
              end do
            end if
          end if

          do qy = 1_i32, oy
            yv  = y_nodes(qy)
            wxy = wx * y_wts(qy)
            rem = rx2 - (yv - cy) * (yv - cy)
            if (rem <= 0.0_dp) then
              nz_seg = 1_i32; zseg_a(1) = z0; zseg_b(1) = z1b
            else
              dz = sqrt(rem)
              zm = cz - dz; zp = cz + dz
              nz_seg = 0_i32
              if (zm > z0 + 1.0e-14_dp) then
                nz_seg = nz_seg + 1_i32; zseg_a(nz_seg) = z0; zseg_b(nz_seg) = min(z1b, zm)
              end if
              if (zp < z1b - 1.0e-14_dp) then
                nz_seg = nz_seg + 1_i32; zseg_a(nz_seg) = max(z0, zp); zseg_b(nz_seg) = z1b
              end if
            end if

            do iseg = 1_i32, nz_seg
              dz_seg = zseg_b(iseg) - zseg_a(iseg)
              if (dz_seg <= 1.0e-14_dp) cycle
              oz = merge(ord_hi, ord_lo, dz_seg > 0.25_dp * lz)
              if (oz == ord_hi) then
                do qz = 1_i32, oz
                  zv = zseg_a(iseg) + x1h(qz) * dz_seg
                  pt3 = [xv, yv, zv]
                  call append_pt(pt3, wxy * w1h(qz) * dz_seg, basin_id, npts, cap, pts, wts, bids)
                end do
              else
                do qz = 1_i32, oz
                  zv = zseg_a(iseg) + x1l(qz) * dz_seg
                  pt3 = [xv, yv, zv]
                  call append_pt(pt3, wxy * w1l(qz) * dz_seg, basin_id, npts, cap, pts, wts, bids)
                end do
              end if
            end do
          end do
        end do
      end do
    end do
    deallocate(x1h, w1h, x1l, w1l, x_nodes, x_wts, y_nodes, y_wts)
    call err%clear()
  end subroutine algoim_sphere_excision_rule

  ! Public entry 3: Direct Algoim rule from a pre-fitted local quadratic level-set polynomial
  subroutine algoim_quad_phi_cell_rule(xmin, xmax, qphi, bid_neg, bid_pos, emit_pos, order, &
                                       npts, pts, wts, bids, err)
    real(dp),               intent(in)    :: xmin(3), xmax(3)
    type(local_quad_phi_t), intent(in)    :: qphi
    integer(i64),           intent(in)    :: bid_neg, bid_pos
    logical,                intent(in)    :: emit_pos
    integer(i32),           intent(in)    :: order
    integer(i32),           intent(out)   :: npts
    real(dp),     allocatable, intent(out) :: pts(:,:), wts(:)
    integer(i64), allocatable, intent(out) :: bids(:)
    type(error_t),          intent(inout) :: err

    type(partition_t) :: dummy_part
    real(dp) :: x1(order), w1(order), z3(3)
    real(dp), allocatable :: x1l(:), w1l(:)
    integer(i32) :: cap, ord_lo

    npts = 0_i32; cap = max(64_i32, 2_i32 * order * order * order)
    allocate(pts(3, cap), wts(cap), bids(cap))
    z3 = 0.0_dp
    ord_lo = max(2_i32, order - 1_i32)
    allocate(x1l(ord_lo), w1l(ord_lo))
    call gauss_legendre_01(order, x1, w1)
    call gauss_legendre_01(ord_lo, x1l, w1l)
    call algoim_3d_rec(2_i32, dummy_part, qphi, z3, 0.0_dp, xmin, xmax, 0_i32, &
                       order, x1, w1, ord_lo, x1l, w1l, bid_neg, bid_pos, emit_pos, npts, cap, pts, wts, bids)
    deallocate(x1l, w1l)
    call err%clear()
  end subroutine algoim_quad_phi_cell_rule

  ! Fit local linear/quadratic zero-flux level-set phi(u) = 0 on a 2-basin gradient-flow cell.
  ! Checks 8 corners + center first (9 pts) to reject non-2-basin cells fast, runs vectorized
  ! batched edge bisection across all sign-changing edges, fits DGELS with zero-flux tangency
  ! grad(phi).grad(F_tilde) = 0, and validates sign agreement on all 27 stencil points.
  subroutine algoim_fit_gradient_flow_phi(cell, part, qphi, b1, b2, ok_fit, err, lut)
    type(octree_cell_t),    intent(in)    :: cell
    type(partition_t),      intent(in)    :: part
    type(local_quad_phi_t), intent(out)   :: qphi
    integer(i64),           intent(out)   :: b1, b2
    logical,                intent(out)   :: ok_fit
    type(error_t),          intent(inout) :: err
    type(octree_lookup_t),  intent(in), optional :: lut

    integer(i32), parameter :: EDGES(2, 12) = reshape([ &
      1,2,  3,4,  5,6,  7,8,  1,3,  2,4,  5,7,  6,8,  1,5,  2,6,  3,7,  4,8 ], [2, 12])
    integer(i32), parameter :: ST_CORNERS(8) = [1, 3, 7, 9, 19, 21, 25, 27]
    integer(i32), parameter :: C9_IDX(9)     = [1, 3, 7, 9, 19, 21, 25, 27, 14]
    integer(i32), parameter :: E18_IDX(18)   = [2, 4, 5, 6, 8, 10, 11, 12, 13, 15, 16, 17, 18, 20, 22, 23, 24, 26]

    real(dp) :: st_pts(3, 27), c9_pts(3, 9), c9_confs(9), e18_pts(3, 18), e18_confs(18)
    real(dp) :: cross_u(3, 12), cross_g(3, 12), gn, u(3), phi_v
    real(dp) :: a_mat(64, 10), b_rhs(64, 1), work(256), w_eq, w_tan, w_sgn, g_norm_c
    integer(i64) :: st_bids(27), c9_bids(9), e18_bids(18)
    integer(i32) :: st_sts(27), c9_sts(9), e18_sts(18), ix, iy, iz, idx, e, c1, c2, it, n_cross, n_rows, n_col
    integer :: info, lwork
    logical :: ok_sign

    b1 = 0_i64; b2 = 0_i64; ok_fit = .false.
    if (.not. associated(part%field)) then
      call err%clear(); return
    end if

    idx = 0_i32
    do iz = 0_i32, 2_i32
      do iy = 0_i32, 2_i32
        do ix = 0_i32, 2_i32
          idx = idx + 1_i32
          st_pts(1, idx) = cell%xmin(1) + 0.5_dp * real(ix, dp) * cell%side
          st_pts(2, idx) = cell%xmin(2) + 0.5_dp * real(iy, dp) * cell%side
          st_pts(3, idx) = cell%xmin(3) + 0.5_dp * real(iz, dp) * cell%side
        end do
      end do
    end do

    ! Fast 9-point pre-check (8 corners + center) before classifying remaining 18 points
    do idx = 1_i32, 9_i32
      c9_pts(:, idx) = st_pts(:, C9_IDX(idx))
    end do
    call classify_points_cell_batch(part, c9_pts, c9_bids, c9_confs, c9_sts, err, lut=lut)
    if (.not. err%is_ok()) return

    do idx = 1_i32, 9_i32
      st_bids(C9_IDX(idx)) = c9_bids(idx)
      st_sts(C9_IDX(idx))  = c9_sts(idx)
      if (c9_sts(idx) /= CLASS_OK .or. c9_bids(idx) <= 0_i64) return
      if (b1 == 0_i64) then
        b1 = c9_bids(idx)
      else if (c9_bids(idx) /= b1) then
        if (b2 == 0_i64) then
          b2 = c9_bids(idx)
        else if (c9_bids(idx) /= b2) then
          return
        end if
      end if
    end do
    if (b1 == 0_i64 .or. b2 == 0_i64) return

    ! 2. Locate exact zero-flux crossings on ALL sign-changing edges in vectorized batches (10x faster!)
    block
      integer(i32) :: act_edges(12), n_act_e, ie, k_e
      real(dp) :: elo(3, 12), ehi(3, 12), emid(3, 12), econf(12), egrad(3, 12), efval(12)
      integer(i64) :: ebid(12)
      integer(i32) :: est(12)
      logical :: active_e(12)

      n_cross = 0_i32
      n_act_e = 0_i32
      do e = 1_i32, 12_i32
        c1 = ST_CORNERS(EDGES(1, e))
        c2 = ST_CORNERS(EDGES(2, e))
        if (st_bids(c1) == st_bids(c2)) cycle
        n_act_e = n_act_e + 1_i32
        act_edges(n_act_e) = e
        if (st_bids(c1) == b1) then
          elo(:, n_act_e) = st_pts(:, c1); ehi(:, n_act_e) = st_pts(:, c2)
        else
          elo(:, n_act_e) = st_pts(:, c2); ehi(:, n_act_e) = st_pts(:, c1)
        end if
        active_e(n_act_e) = .true.
      end do

      if (n_act_e < 3_i32) return

      do it = 1_i32, 9_i32
        k_e = 0_i32
        do ie = 1_i32, n_act_e
          if (.not. active_e(ie)) cycle
          k_e = k_e + 1_i32
          emid(:, k_e) = 0.5_dp * (elo(:, ie) + ehi(:, ie))
        end do
        if (k_e == 0_i32) exit
        call classify_points_cell_batch(part, emid(:, 1:k_e), ebid(1:k_e), econf(1:k_e), est(1:k_e), err, lut=lut)
        if (.not. err%is_ok()) return
        k_e = 0_i32
        do ie = 1_i32, n_act_e
          if (.not. active_e(ie)) cycle
          k_e = k_e + 1_i32
          if (est(k_e) == CLASS_OK .and. ebid(k_e) == b1) then
            elo(:, ie) = emid(:, k_e)
          else if (est(k_e) == CLASS_OK .and. ebid(k_e) == b2) then
            ehi(:, ie) = emid(:, k_e)
          else
            active_e(ie) = .false.
          end if
        end do
      end do

      n_cross = n_act_e
      do ie = 1_i32, n_cross
        emid(:, ie) = 0.5_dp * (elo(:, ie) + ehi(:, ie))
        cross_u(:, ie) = (emid(:, ie) - cell%xmin) / cell%side
      end do
      call field_eval_flow_batch(part%field, emid(:, 1:n_cross), efval(1:n_cross), &
                                 flow_grad=egrad(:, 1:n_cross), err=err)
      if (.not. err%is_ok()) return
      do ie = 1_i32, n_cross
        gn = sqrt(egrad(1, ie)**2 + egrad(2, ie)**2 + egrad(3, ie)**2)
        if (gn > 1.0e-12_dp) then
          cross_g(:, ie) = egrad(:, ie) / gn
        else
          cross_g(:, ie) = 0.0_dp
        end if
      end do
    end block

    ! 3. Fit local linear (if < 6 crossings) or quadratic (if >= 6 crossings) level-set phi(u)
    qphi%xmin      = cell%xmin
    qphi%inv_h     = 1.0_dp / cell%side
    qphi%coef      = 0.0_dp
    qphi%is_linear = (n_cross < 6_i32)
    n_col          = merge(4_i32, 10_i32, qphi%is_linear)

    a_mat = 0.0_dp; b_rhs = 0.0_dp; n_rows = 0_i32
    w_eq  = 200.0_dp
    w_tan = 20.0_dp
    w_sgn = 0.5_dp

    do e = 1_i32, n_cross
      u = cross_u(:, e)
      n_rows = n_rows + 1_i32
      a_mat(n_rows, 1:4) = w_eq * [1.0_dp, u(1), u(2), u(3)]
      if (.not. qphi%is_linear) then
        a_mat(n_rows, 5:10) = w_eq * [u(1)*u(1), u(1)*u(2), u(1)*u(3), u(2)*u(2), u(2)*u(3), u(3)*u(3)]
      end if
      b_rhs(n_rows, 1) = 0.0_dp

      if (sum(cross_g(:, e)**2) > 0.5_dp) then
        n_rows = n_rows + 1_i32
        a_mat(n_rows, 2:4) = w_tan * cross_g(:, e)
        if (.not. qphi%is_linear) then
          a_mat(n_rows, 5)  = w_tan * 2.0_dp * u(1) * cross_g(1, e)
          a_mat(n_rows, 6)  = w_tan * (u(2) * cross_g(1, e) + u(1) * cross_g(2, e))
          a_mat(n_rows, 7)  = w_tan * (u(3) * cross_g(1, e) + u(1) * cross_g(3, e))
          a_mat(n_rows, 8)  = w_tan * 2.0_dp * u(2) * cross_g(2, e)
          a_mat(n_rows, 9)  = w_tan * (u(3) * cross_g(2, e) + u(2) * cross_g(3, e))
          a_mat(n_rows, 10) = w_tan * 2.0_dp * u(3) * cross_g(3, e)
        end if
        b_rhs(n_rows, 1) = 0.0_dp
      end if
    end do

    do idx = 1_i32, 8_i32
      c1 = ST_CORNERS(idx)
      u  = (st_pts(:, c1) - cell%xmin) / cell%side
      n_rows = n_rows + 1_i32
      a_mat(n_rows, 1:4) = w_sgn * [1.0_dp, u(1), u(2), u(3)]
      if (.not. qphi%is_linear) then
        a_mat(n_rows, 5:10) = w_sgn * [u(1)*u(1), u(1)*u(2), u(1)*u(3), u(2)*u(2), u(2)*u(3), u(3)*u(3)]
      end if
      b_rhs(n_rows, 1) = merge(-w_sgn, w_sgn, st_bids(c1) == b1)
    end do

    lwork = 256
    call dgels('N', int(n_rows), int(n_col), 1, a_mat, 64, b_rhs, 64, work, lwork, info)
    if (info /= 0) return

    qphi%coef(1:n_col) = b_rhs(1:n_col, 1)
    ! Normalize to physical signed-distance units (|grad_r phi(center)| = 1)
    if (qphi%is_linear) then
      g_norm_c = sqrt(qphi%coef(2)**2 + qphi%coef(3)**2 + qphi%coef(4)**2)
    else
      g_norm_c = sqrt((qphi%coef(2) + qphi%coef(5) + 0.5_dp * (qphi%coef(6) + qphi%coef(7)))**2 + &
                      (qphi%coef(3) + qphi%coef(8) + 0.5_dp * (qphi%coef(6) + qphi%coef(9)))**2 + &
                      (qphi%coef(4) + qphi%coef(10) + 0.5_dp * (qphi%coef(7) + qphi%coef(9)))**2)
    end if
    if (g_norm_c < 1.0e-8_dp) return
    qphi%coef(1:n_col) = qphi%coef(1:n_col) * (cell%side / g_norm_c)

    ! 4. Validate remaining 18 edge/face stencil points for strict 2-basin sign agreement
    do idx = 1_i32, 18_i32
      e18_pts(:, idx) = st_pts(:, E18_IDX(idx))
    end do
    call classify_points_cell_batch(part, e18_pts, e18_bids, e18_confs, e18_sts, err, lut=lut)
    if (.not. err%is_ok()) return
    do idx = 1_i32, 18_i32
      if (e18_sts(idx) /= CLASS_OK .or. (e18_bids(idx) /= b1 .and. e18_bids(idx) /= b2)) return
      st_bids(E18_IDX(idx)) = e18_bids(idx)
    end do

    ok_sign = .true.
    do idx = 1_i32, 27_i32
      phi_v = eval_local_quad_phi(qphi, st_pts(:, idx)) / cell%side
      if (st_bids(idx) == b1 .and. phi_v >  0.03_dp) ok_sign = .false.
      if (st_bids(idx) == b2 .and. phi_v < -0.03_dp) ok_sign = .false.
    end do
    ok_fit = ok_sign
  end subroutine algoim_fit_gradient_flow_phi

  ! Public entry 4: High-order Saye (Algoim) cut-cell quadrature for a 2-basin gradient-flow cell.
  subroutine algoim_gradient_flow_cutcell_rule(cell, part, order, npts, pts, wts, bids, &
                                               used_algoim, err, lut)
    type(octree_cell_t),   intent(in)    :: cell
    type(partition_t),     intent(in)    :: part
    integer(i32),          intent(in)    :: order
    integer(i32),          intent(out)   :: npts
    real(dp),     allocatable, intent(out) :: pts(:,:), wts(:)
    integer(i64), allocatable, intent(out) :: bids(:)
    logical,               intent(out)   :: used_algoim
    type(error_t),         intent(inout) :: err
    type(octree_lookup_t), intent(in), optional :: lut

    type(local_quad_phi_t) :: qphi
    integer(i64) :: b1, b2
    logical :: ok_fit

    npts = 0_i32
    used_algoim = .false.
    call algoim_fit_gradient_flow_phi(cell, part, qphi, b1, b2, ok_fit, err, lut=lut)
    if (.not. err%is_ok() .or. .not. ok_fit) return

    call algoim_quad_phi_cell_rule(cell%xmin, cell%xmax, qphi, b1, b2, .true., order, &
                                   npts, pts, wts, bids, err)
    if (err%is_ok() .and. npts > 0_i32) used_algoim = .true.
  end subroutine algoim_gradient_flow_cutcell_rule

end module librsbint_cutcell_algoim
