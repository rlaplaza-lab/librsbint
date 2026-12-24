module librsbint_nearfield
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_errors,      only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_labels,      only: CLASS_OK
  use librsbint_cell,        only: octree_cell_t, CELL_STATE_INTERIOR
  use librsbint_gauss_rules, only: gauss_legendre_01, box_duffy_point_rule
  use librsbint_adaptive,    only: quadrature_t
  implicit none
  private

  ! Exact unit-cube self-Coulomb constant: int_{[0,1]^3 x [0,1]^3} 1/|u1 - u2| du1 du2
  real(dp), parameter, public :: UNIT_CUBE_COULOMB_CONST = 1.8823126443896598_dp

  type, public :: nearfield_kernel_t
    integer(i32) :: order = 0_i32
    integer(i32) :: npts  = 0_i32    ! order^3
    logical      :: ready = .false.
    ! Precomputed canonical continuous Coulomb interaction matrices on [0,1]^3:
    !   I = h^5 * sum_{i,j} f_i * M(i, j) * g_j
    real(dp), allocatable :: m_self(:,:) ! offset (0, 0, 0)
    real(dp), allocatable :: m_face(:,:) ! offset (1, 0, 0)
    real(dp), allocatable :: m_edge(:,:) ! offset (1, 1, 0)
    real(dp), allocatable :: m_vert(:,:) ! offset (1, 1, 1)
  end type nearfield_kernel_t

  public :: nearfield_kernel_init, cells_are_near
  public :: eval_canonical_cube_pair, eval_nearfield_pair, eval_nearfield_discrete_pair

contains

  ! Evaluate 1D Lagrange basis polynomials L_k(x) at point x given nodes x_nodes(1:p)
  pure subroutine lagrange_1d(p, x_nodes, x, vals)
    integer(i32), intent(in)  :: p
    real(dp),     intent(in)  :: x_nodes(p), x
    real(dp),     intent(out) :: vals(p)
    integer(i32) :: k, m
    real(dp) :: prod

    do k = 1_i32, p
      prod = 1.0_dp
      do m = 1_i32, p
        if (m /= k) prod = prod * (x - x_nodes(m)) / (x_nodes(k) - x_nodes(m))
      end do
      vals(k) = prod
    end do
  end subroutine lagrange_1d

  ! Evaluate 3D tensor-product Lagrange basis L_{ix,iy,iz}(u) for all p^3 nodes on [0,1]^3
  pure subroutine lagrange_3d(p, x_nodes, u, lvals)
    integer(i32), intent(in)  :: p
    real(dp),     intent(in)  :: x_nodes(p), u(3)
    real(dp),     intent(out) :: lvals(p*p*p)
    real(dp) :: lx(p), ly(p), lz(p)
    integer(i32) :: ix, iy, iz, idx

    call lagrange_1d(p, x_nodes, u(1), lx)
    call lagrange_1d(p, x_nodes, u(2), ly)
    call lagrange_1d(p, x_nodes, u(3), lz)
    idx = 0_i32
    do iz = 1_i32, p
      do iy = 1_i32, p
        do ix = 1_i32, p
          idx = idx + 1_i32
          lvals(idx) = lx(ix) * ly(iy) * lz(iz)
        end do
      end do
    end do
  end subroutine lagrange_3d

  ! Precompute the 4 canonical cubic near-field continuous Coulomb matrices ONCE for Gauss order p:
  !   (0,0,0) self-cube via outer GL + inner 6-pyramid Duffy (analytically canceling 1/r!)
  !   (1,0,0) face neighbor, (1,1,0) edge neighbor, (1,1,1) vertex neighbor via upsampled GL
  subroutine nearfield_kernel_init(order, kern, err)
    integer(i32), intent(in) :: order
    type(nearfield_kernel_t), intent(out) :: kern
    type(error_t), intent(inout) :: err

    integer(i32) :: n, n_out_1d, n_duffy_1d, n_nbr_1d, istat
    integer(i32) :: ix, iy, iz, q, n_dpts, a_idx, b_idx
    real(dp), allocatable :: xp(:), wp(:), xo(:), wo(:), xn(:), wn(:)
    real(dp), allocatable :: l_a(:), l_b(:), phi_j(:), dpts(:,:), dwts(:)
    real(dp), allocatable :: u_out(:,:), w_out(:), lag_out(:,:)
    real(dp), allocatable :: ms(:,:), mf(:,:), me(:,:), mv(:,:)
    real(dp) :: u1(3), u2(3), d1, d2, d3, inv_r, w1, w2
    real(dp) :: shift_f(3), shift_e(3), shift_v(3)
    integer(i32) :: n_out_tot

    if (order < 2_i32 .or. order > 6_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "nearfield kernel supports order in [2, 6]")
      return
    end if

    n = order * order * order
    kern%order = order
    kern%npts  = n
    allocate(kern%m_self(n, n), kern%m_face(n, n), kern%m_edge(n, n), kern%m_vert(n, n), &
             ms(n, n), mf(n, n), me(n, n), mv(n, n), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate nearfield kernel matrices")
      return
    end if
    ms = 0.0_dp; mf = 0.0_dp; me = 0.0_dp; mv = 0.0_dp

    ! Quadrature orders for reference kernel precomputation (computed once per order)
    n_out_1d   = max(order + 2_i32, 6_i32)
    n_duffy_1d = 5_i32
    n_nbr_1d   = max(order + 2_i32, 6_i32)

    allocate(xp(order), wp(order), xo(n_out_1d), wo(n_out_1d), xn(n_nbr_1d), wn(n_nbr_1d))
    call gauss_legendre_01(order,    xp, wp)
    call gauss_legendre_01(n_out_1d, xo, wo)
    call gauss_legendre_01(n_nbr_1d, xn, wn)

    n_out_tot = n_out_1d * n_out_1d * n_out_1d
    allocate(u_out(3, n_out_tot), w_out(n_out_tot), lag_out(n, n_out_tot))

    a_idx = 0_i32
    do iz = 1_i32, n_out_1d
      do iy = 1_i32, n_out_1d
        do ix = 1_i32, n_out_1d
          a_idx = a_idx + 1_i32
          u_out(:, a_idx) = [xo(ix), xo(iy), xo(iz)]
          w_out(a_idx)    = wo(ix) * wo(iy) * wo(iz)
          call lagrange_3d(order, xp, u_out(:, a_idx), lag_out(:, a_idx))
        end do
      end do
    end do

    ! 1. Self-cube matrix M_self(i, j) = int_{[0,1]^3} L_i(u1) [int_{[0,1]^3} L_j(u2)/|u1-u2| du2] du1
    !    Split [0,1]^3 at u1 into 8 sub-boxes so u1 is a corner of every sub-box:
    !    each 3-pyramid corner Duffy rule analytically cancels 1/|u1 - u2| AND clusters GL nodes at peak!
    !$omp parallel default(none) shared(ms, u_out, w_out, lag_out, n_out_tot, order, xp, n, n_duffy_1d) &
    !$omp private(a_idx, u1, w1, n_dpts, dpts, dwts, phi_j, l_b, q, d1, d2, d3, inv_r, b_idx, ix, iy, iz)
    allocate(phi_j(n), l_b(n))
    !$omp do schedule(dynamic, 4) reduction(+:ms)
    do a_idx = 1_i32, n_out_tot
      u1 = u_out(:, a_idx)
      w1 = w_out(a_idx)
      phi_j = 0.0_dp
      do iz = 0_i32, 1_i32
        do iy = 0_i32, 1_i32
          do ix = 0_i32, 1_i32
            call box_duffy_point_rule( &
              [merge(0.0_dp, u1(1), ix == 0_i32), merge(0.0_dp, u1(2), iy == 0_i32), merge(0.0_dp, u1(3), iz == 0_i32)], &
              [merge(u1(1), 1.0_dp, ix == 0_i32), merge(u1(2), 1.0_dp, iy == 0_i32), merge(u1(3), 1.0_dp, iz == 0_i32)], &
              u1, n_duffy_1d, n_dpts, dpts, dwts)
            do q = 1_i32, n_dpts
              d1 = dpts(1, q) - u1(1)
              d2 = dpts(2, q) - u1(2)
              d3 = dpts(3, q) - u1(3)
              inv_r = dwts(q) / sqrt(d1*d1 + d2*d2 + d3*d3)
              call lagrange_3d(order, xp, dpts(:, q), l_b)
              phi_j = phi_j + inv_r * l_b
            end do
            deallocate(dpts, dwts)
          end do
        end do
      end do

      do b_idx = 1_i32, n
        ms(:, b_idx) = ms(:, b_idx) + (w1 * phi_j(b_idx)) * lag_out(:, a_idx)
      end do
    end do
    !$omp end do
    deallocate(phi_j, l_b)
    !$omp end parallel

    ! Enforce exact symmetry on M_self
    kern%m_self = 0.5_dp * (ms + transpose(ms))

    ! 2. Face (1,0,0), Edge (1,1,0), and Vertex (1,1,1) canonical neighbor matrices
    shift_f = [1.0_dp, 0.0_dp, 0.0_dp]
    shift_e = [1.0_dp, 1.0_dp, 0.0_dp]
    shift_v = [1.0_dp, 1.0_dp, 1.0_dp]

    !$omp parallel default(none) &
    !$omp shared(mf, me, mv, u_out, w_out, lag_out, n_out_tot, order, xp, n, n_nbr_1d, xn, wn, shift_f, shift_e, shift_v) &
    !$omp private(a_idx, u1, w1, ix, iy, iz, u2, w2, l_b, d1, d2, d3, inv_r, b_idx, phi_j, l_a)
    allocate(l_b(n), phi_j(n), l_a(n))
    !$omp do schedule(dynamic, 4) reduction(+:mf, me, mv)
    do a_idx = 1_i32, n_out_tot
      u1 = u_out(:, a_idx)
      w1 = w_out(a_idx)
      l_a = lag_out(:, a_idx)

      ! Face neighbor
      phi_j = 0.0_dp
      do iz = 1_i32, n_nbr_1d
        do iy = 1_i32, n_nbr_1d
          do ix = 1_i32, n_nbr_1d
            u2 = [xn(ix), xn(iy), xn(iz)]
            w2 = wn(ix) * wn(iy) * wn(iz)
            call lagrange_3d(order, xp, u2, l_b)
            d1 = (u2(1) + shift_f(1)) - u1(1)
            d2 = (u2(2) + shift_f(2)) - u1(2)
            d3 = (u2(3) + shift_f(3)) - u1(3)
            inv_r = w2 / sqrt(d1*d1 + d2*d2 + d3*d3)
            phi_j = phi_j + inv_r * l_b
          end do
        end do
      end do
      do b_idx = 1_i32, n
        mf(:, b_idx) = mf(:, b_idx) + (w1 * phi_j(b_idx)) * l_a
      end do

      ! Edge neighbor
      phi_j = 0.0_dp
      do iz = 1_i32, n_nbr_1d
        do iy = 1_i32, n_nbr_1d
          do ix = 1_i32, n_nbr_1d
            u2 = [xn(ix), xn(iy), xn(iz)]
            w2 = wn(ix) * wn(iy) * wn(iz)
            call lagrange_3d(order, xp, u2, l_b)
            d1 = (u2(1) + shift_e(1)) - u1(1)
            d2 = (u2(2) + shift_e(2)) - u1(2)
            d3 = (u2(3) + shift_e(3)) - u1(3)
            inv_r = w2 / sqrt(d1*d1 + d2*d2 + d3*d3)
            phi_j = phi_j + inv_r * l_b
          end do
        end do
      end do
      do b_idx = 1_i32, n
        me(:, b_idx) = me(:, b_idx) + (w1 * phi_j(b_idx)) * l_a
      end do

      ! Vertex neighbor
      phi_j = 0.0_dp
      do iz = 1_i32, n_nbr_1d
        do iy = 1_i32, n_nbr_1d
          do ix = 1_i32, n_nbr_1d
            u2 = [xn(ix), xn(iy), xn(iz)]
            w2 = wn(ix) * wn(iy) * wn(iz)
            call lagrange_3d(order, xp, u2, l_b)
            d1 = (u2(1) + shift_v(1)) - u1(1)
            d2 = (u2(2) + shift_v(2)) - u1(2)
            d3 = (u2(3) + shift_v(3)) - u1(3)
            inv_r = w2 / sqrt(d1*d1 + d2*d2 + d3*d3)
            phi_j = phi_j + inv_r * l_b
          end do
        end do
      end do
      do b_idx = 1_i32, n
        mv(:, b_idx) = mv(:, b_idx) + (w1 * phi_j(b_idx)) * l_a
      end do
    end do
    !$omp end do
    deallocate(l_b, phi_j, l_a)
    !$omp end parallel

    kern%m_face = mf
    kern%m_edge = me
    kern%m_vert = mv
    deallocate(xp, wp, xo, wo, xn, wn, u_out, w_out, lag_out, ms, mf, me, mv)
    kern%ready = .true.
    call err%clear()
  end subroutine nearfield_kernel_init

  ! True when two octree leaves are the same cell or share a face, edge, or vertex
  pure logical function cells_are_near(ca, cb) result(is_near)
    type(octree_cell_t), intent(in) :: ca, cb
    real(dp) :: tol
    tol = 1.0e-5_dp * max(ca%side, cb%side)
    is_near = (ca%xmin(1) <= cb%xmax(1) + tol .and. cb%xmin(1) <= ca%xmax(1) + tol) .and. &
              (ca%xmin(2) <= cb%xmax(2) + tol .and. cb%xmin(2) <= ca%xmax(2) + tol) .and. &
              (ca%xmin(3) <= cb%xmax(3) + tol .and. cb%xmin(3) <= ca%xmax(3) + tol)
  end function cells_are_near

  ! Permute/reflect a p^3 cell value array to map any integer neighbor offset (dx,dy,dz) in {-1,0,1}^3
  ! onto one of the 4 canonical offsets: (0,0,0), (1,0,0), (1,1,0), or (1,1,1).
  pure real(dp) function eval_canonical_cube_pair(kern, dx, dy, dz, f_a, g_b, h) result(val)
    type(nearfield_kernel_t), intent(in) :: kern
    integer(i32), intent(in) :: dx, dy, dz
    real(dp),     intent(in) :: f_a(:), g_b(:), h

    integer(i32) :: p, n, n_nz, perm(3), sgn(3), dvec(3), k, p_nz, p_z
    integer(i32) :: ix, iy, iz, old_c(3), new_c(3), src_idx, dst_idx
    real(dp) :: fa_p(kern%npts), gb_p(kern%npts), h5

    p = kern%order
    n = kern%npts
    h5 = (h * h) * (h * h) * h

    dvec = [dx, dy, dz]
    n_nz = count(dvec /= 0_i32)

    if (n_nz == 0_i32) then
      val = h5 * dot_product(f_a(1:n), matmul(kern%m_self, g_b(1:n)))
      return
    end if

    ! Build axis permutation sending non-zero offset axes first, with sign reflection making them +1
    p_nz = 0_i32
    p_z  = n_nz
    do k = 1_i32, 3_i32
      if (dvec(k) /= 0_i32) then
        p_nz = p_nz + 1_i32
        perm(p_nz) = k
        sgn(p_nz)  = merge(1_i32, -1_i32, dvec(k) > 0_i32)
      else
        p_z = p_z + 1_i32
        perm(p_z) = k
        sgn(p_z)  = 1_i32
      end if
    end do

    ! Map original tensor-product index (ix,iy,iz) -> canonical index new_c(1:3)
    do iz = 1_i32, p
      do iy = 1_i32, p
        do ix = 1_i32, p
          old_c = [ix, iy, iz]
          src_idx = ix + (iy - 1_i32) * p + (iz - 1_i32) * p * p
          do k = 1_i32, 3_i32
            if (sgn(k) > 0_i32) then
              new_c(k) = old_c(perm(k))
            else
              new_c(k) = p + 1_i32 - old_c(perm(k))
            end if
          end do
          dst_idx = new_c(1) + (new_c(2) - 1_i32) * p + (new_c(3) - 1_i32) * p * p
          fa_p(dst_idx) = f_a(src_idx)
          gb_p(dst_idx) = g_b(src_idx)
        end do
      end do
    end do

    select case (n_nz)
    case (1_i32)
      val = h5 * dot_product(fa_p, matmul(kern%m_face, gb_p))
    case (2_i32)
      val = h5 * dot_product(fa_p, matmul(kern%m_edge, gb_p))
    case default
      val = h5 * dot_product(fa_p, matmul(kern%m_vert, gb_p))
    end select
  end function eval_canonical_cube_pair

  ! Evaluate continuous near-field Coulomb contribution for cell pair (ic, jc) with ic <= jc
  ! Accumulates into symmetric raw ordered matrix j_mat(nb, nb).
  subroutine eval_nearfield_pair(kern, quad, ic, jc, f_vals, g_vals, slot_of_pt, j_mat)
    type(nearfield_kernel_t), intent(in) :: kern
    type(quadrature_t),       intent(in) :: quad
    integer(i32),             intent(in) :: ic, jc
    real(dp),                 intent(in) :: f_vals(:), g_vals(:)
    integer(i32),             intent(in) :: slot_of_pt(:)
    real(dp),                 intent(inout) :: j_mat(:,:)

    integer(i64) :: p0, p1, q0, q1, i, j
    integer(i32) :: sa, sb, dx, dy, dz
    real(dp) :: val, dx_r, dy_r, dz_r, r, wi, wj, term

    p0 = quad%cell_offsets(ic)
    p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
    q0 = quad%cell_offsets(jc)
    q1 = quad%cell_offsets(jc + 1_i32) - 1_i64

    ! Fast exact path: both cells INTERIOR, same level, matching kernel order
    if (kern%ready .and. &
        quad%cells(ic)%state == CELL_STATE_INTERIOR .and. &
        quad%cells(jc)%state == CELL_STATE_INTERIOR .and. &
        quad%cells(ic)%level == quad%cells(jc)%level .and. &
        int(p1 - p0 + 1_i64, i32) == kern%npts .and. &
        int(q1 - q0 + 1_i64, i32) == kern%npts) then

      sa = slot_of_pt(p0)
      sb = slot_of_pt(q0)
      if (sa <= 0_i32 .or. sb <= 0_i32) return

      dx = quad%cells(jc)%ix - quad%cells(ic)%ix
      dy = quad%cells(jc)%iy - quad%cells(ic)%iy
      dz = quad%cells(jc)%iz - quad%cells(ic)%iz

      if (abs(dx) <= 1_i32 .and. abs(dy) <= 1_i32 .and. abs(dz) <= 1_i32) then
        val = eval_canonical_cube_pair(kern, dx, dy, dz, f_vals(p0:p1), g_vals(q0:q1), quad%cells(ic)%side)
        if (ic == jc) then
          j_mat(sa, sb) = j_mat(sa, sb) + val
        else
          j_mat(sa, sb) = j_mat(sa, sb) + val
          ! Add transpose pair (jc, ic) using f(jc)*g(ic)
          val = eval_canonical_cube_pair(kern, -dx, -dy, -dz, f_vals(q0:q1), g_vals(p0:p1), quad%cells(ic)%side)
          j_mat(sb, sa) = j_mat(sb, sa) + val
        end if
        return
      end if
    end if

    ! General path: boundary cells or unequal-level touching cells
    ! Preserves strict basin separation (no smearing across discontinuous indicator chi_A)
    ! and includes exact continuous self-subvolume diagonal C_cube * w_i^(5/3) * f_i * g_i (never 1/0!).
    if (ic == jc) then
      do i = p0, p1
        sa = slot_of_pt(i)
        if (sa <= 0_i32) cycle
        wi = quad%w(i)
        ! Exact continuous self-subcube integral for local subvolume w_i
        j_mat(sa, sa) = j_mat(sa, sa) + UNIT_CUBE_COULOMB_CONST * (wi**(5.0_dp / 3.0_dp)) * f_vals(i) * g_vals(i)
        do j = i + 1_i64, p1
          sb = slot_of_pt(j)
          if (sb <= 0_i32) cycle
          dx_r = quad%x(1, i) - quad%x(1, j)
          dy_r = quad%x(2, i) - quad%x(2, j)
          dz_r = quad%x(3, i) - quad%x(3, j)
          r = sqrt(dx_r*dx_r + dy_r*dy_r + dz_r*dz_r)
          if (r <= 1.0e-15_dp) cycle
          wj = quad%w(j)
          j_mat(sa, sb) = j_mat(sa, sb) + (wi * f_vals(i)) * (wj * g_vals(j)) / r
          j_mat(sb, sa) = j_mat(sb, sa) + (wj * f_vals(j)) * (wi * g_vals(i)) / r
        end do
      end do
    else
      do i = p0, p1
        sa = slot_of_pt(i)
        if (sa <= 0_i32) cycle
        wi = quad%w(i)
        do j = q0, q1
          sb = slot_of_pt(j)
          if (sb <= 0_i32) cycle
          dx_r = quad%x(1, i) - quad%x(1, j)
          dy_r = quad%x(2, i) - quad%x(2, j)
          dz_r = quad%x(3, i) - quad%x(3, j)
          r = sqrt(dx_r*dx_r + dy_r*dy_r + dz_r*dz_r)
          if (r <= 1.0e-15_dp) cycle
          wj = quad%w(j)
          term = (wi * f_vals(i)) * (wj * g_vals(j)) / r
          j_mat(sa, sb) = j_mat(sa, sb) + term
          term = (wj * f_vals(j)) * (wi * g_vals(i)) / r
          j_mat(sb, sa) = j_mat(sb, sa) + term
        end do
      end do
    end if
  end subroutine eval_nearfield_pair

  ! Exact discrete point-pair sum (omitting i == j) on a near-field pair (ic, jc) with ic <= jc.
  ! Used in M5 to subtract FMM3D raw discrete near-field before adding eval_nearfield_pair.
  subroutine eval_nearfield_discrete_pair(quad, ic, jc, f_vals, g_vals, slot_of_pt, j_disc)
    type(quadrature_t), intent(in) :: quad
    integer(i32),       intent(in) :: ic, jc
    real(dp),           intent(in) :: f_vals(:), g_vals(:)
    integer(i32),       intent(in) :: slot_of_pt(:)
    real(dp),           intent(inout) :: j_disc(:,:)

    integer(i64) :: p0, p1, q0, q1, i, j
    integer(i32) :: sa, sb
    real(dp) :: dx, dy, dz, r, wi, wj

    p0 = quad%cell_offsets(ic)
    p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
    q0 = quad%cell_offsets(jc)
    q1 = quad%cell_offsets(jc + 1_i32) - 1_i64

    if (ic == jc) then
      do i = p0, p1
        sa = slot_of_pt(i)
        if (sa <= 0_i32) cycle
        wi = quad%w(i)
        do j = i + 1_i64, p1
          sb = slot_of_pt(j)
          if (sb <= 0_i32) cycle
          dx = quad%x(1, i) - quad%x(1, j)
          dy = quad%x(2, i) - quad%x(2, j)
          dz = quad%x(3, i) - quad%x(3, j)
          r = sqrt(dx*dx + dy*dy + dz*dz)
          if (r <= 1.0e-15_dp) cycle
          wj = quad%w(j)
          j_disc(sa, sb) = j_disc(sa, sb) + (wi * f_vals(i)) * (wj * g_vals(j)) / r
          j_disc(sb, sa) = j_disc(sb, sa) + (wj * f_vals(j)) * (wi * g_vals(i)) / r
        end do
      end do
    else
      do i = p0, p1
        sa = slot_of_pt(i)
        if (sa <= 0_i32) cycle
        wi = quad%w(i)
        do j = q0, q1
          sb = slot_of_pt(j)
          if (sb <= 0_i32) cycle
          dx = quad%x(1, i) - quad%x(1, j)
          dy = quad%x(2, i) - quad%x(2, j)
          dz = quad%x(3, i) - quad%x(3, j)
          r = sqrt(dx*dx + dy*dy + dz*dz)
          if (r <= 1.0e-15_dp) cycle
          wj = quad%w(j)
          j_disc(sa, sb) = j_disc(sa, sb) + (wi * f_vals(i)) * (wj * g_vals(j)) / r
          j_disc(sb, sa) = j_disc(sb, sa) + (wj * f_vals(j)) * (wi * g_vals(i)) / r
        end do
      end do
    end if
  end subroutine eval_nearfield_discrete_pair

end module librsbint_nearfield
