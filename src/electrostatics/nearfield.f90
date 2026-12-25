module librsbint_nearfield
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_errors,      only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_labels,      only: CLASS_OK
  use librsbint_cell,        only: octree_cell_t, CELL_STATE_INTERIOR, OCTREE_MAX_LEVEL
  use librsbint_gauss_rules, only: gauss_legendre_01, box_duffy_point_rule
  use librsbint_adaptive,    only: quadrature_t
  use librsbint_omp_utils,   only: omp_max_threads_safe, omp_thread_num_safe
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
    ! Precomputed fused (continuous - discrete) difference matrices for FMM near-field correction:
    real(dp), allocatable :: m_self_diff(:,:)
    real(dp), allocatable :: m_face_diff(:,:)
    real(dp), allocatable :: m_edge_diff(:,:)
    real(dp), allocatable :: m_vert_diff(:,:)
    ! Precomputed gather permutation maps for all 27 neighbor offsets oid in 1..27:
    !   fa_p(d) = f_a(perm_src(d, oid))
    integer(i32), allocatable :: perm_src(:,:)  ! (npts, 27)
    integer(i32) :: kind_of_oid(27) = 0_i32     ! 0=self, 1=face, 2=edge, 3=vert
    integer(i32) :: neg_oid(27)     = 14_i32    ! oid for (-dx, -dy, -dz)
  end type nearfield_kernel_t

  ! Precomputed O(ncells) touching-cell adjacency graph (replaces O(ncells^2) nested loops)
  type, public :: nearfield_graph_t
    integer(i32) :: ncells      = 0_i32
    integer(i32) :: n_same_int  = 0_i32 ! same-level INTERIOR touching pairs (ic <= jc)
    integer(i32) :: n_gen_pairs = 0_i32 ! all other touching pairs (boundary or mixed level, ic <= jc)
    integer(i32) :: n_nonint_self = 0_i32 ! non-interior cells (for FMM self-subcube diagonal diff)
    logical      :: ready       = .false.

    integer(i32), allocatable :: int_ic(:), int_jc(:), int_oid(:)
    integer(i32), allocatable :: gen_ic(:), gen_jc(:)
    integer(i32), allocatable :: nonint_cells(:)
  end type nearfield_graph_t

  interface
    subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
      import :: dp
      character(len=1), intent(in) :: transa, transb
      integer, intent(in) :: m, n, k, lda, ldb, ldc
      real(dp), intent(in) :: alpha, beta
      real(dp), intent(in) :: a(lda, *), b(ldb, *)
      real(dp), intent(inout) :: c(ldc, *)
    end subroutine dgemm
  end interface

  public :: nearfield_kernel_init, nearfield_graph_build, cells_are_near, offset_to_oid
  public :: eval_canonical_cube_pair, eval_nearfield_pair, eval_nearfield_discrete_pair
  public :: eval_nearfield_diff_single, eval_nearfield_diff_batch

contains

  pure integer(i32) function offset_to_oid(dx, dy, dz) result(oid)
    integer(i32), intent(in) :: dx, dy, dz
    oid = (dx + 1_i32) + 3_i32 * (dy + 1_i32) + 9_i32 * (dz + 1_i32) + 1_i32
  end function offset_to_oid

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

  ! Precompute the 4 canonical cubic near-field continuous Coulomb matrices, their discrete
  ! counterparts, fused (cont - disc) difference matrices, and 27 neighbor permutation tables.
  subroutine nearfield_kernel_init(order, kern, err)
    integer(i32), intent(in) :: order
    type(nearfield_kernel_t), intent(out) :: kern
    type(error_t), intent(inout) :: err

    integer(i32) :: n, n_out_1d, n_duffy_1d, n_nbr_1d, istat
    integer(i32) :: ix, iy, iz, q, n_dpts, a_idx, b_idx, dx, dy, dz, oid, k
    integer(i32) :: dvec(3), n_nz, perm(3), sgn(3), p_nz, p_z, old_c(3), new_c(3), src_idx, dst_idx
    real(dp), allocatable :: xp(:), wp(:), xo(:), wo(:), xn(:), wn(:)
    real(dp), allocatable :: l_a(:), l_b(:), phi_j(:), dpts(:,:), dwts(:)
    real(dp), allocatable :: u_out(:,:), w_out(:), lag_out(:,:), u_p(:,:), w_p(:)
    real(dp), allocatable :: ms(:,:), mf(:,:), me(:,:), mv(:,:)
    real(dp), allocatable :: ds(:,:), df(:,:), de(:,:), dv(:,:)
    real(dp) :: u1(3), u2(3), d1, d2, d3, inv_r, w1, w2, dist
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
             kern%m_self_diff(n, n), kern%m_face_diff(n, n), kern%m_edge_diff(n, n), kern%m_vert_diff(n, n), &
             kern%perm_src(n, 27), &
             ms(n, n), mf(n, n), me(n, n), mv(n, n), &
             ds(n, n), df(n, n), de(n, n), dv(n, n), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate nearfield kernel matrices")
      return
    end if
    ms = 0.0_dp; mf = 0.0_dp; me = 0.0_dp; mv = 0.0_dp
    ds = 0.0_dp; df = 0.0_dp; de = 0.0_dp; dv = 0.0_dp

    n_out_1d   = max(order + 2_i32, 6_i32)
    n_duffy_1d = 5_i32
    n_nbr_1d   = max(order + 2_i32, 6_i32)

    allocate(xp(order), wp(order), xo(n_out_1d), wo(n_out_1d), xn(n_nbr_1d), wn(n_nbr_1d))
    call gauss_legendre_01(order,    xp, wp)
    call gauss_legendre_01(n_out_1d, xo, wo)
    call gauss_legendre_01(n_nbr_1d, xn, wn)

    n_out_tot = n_out_1d * n_out_1d * n_out_1d
    allocate(u_out(3, n_out_tot), w_out(n_out_tot), lag_out(n, n_out_tot), u_p(3, n), w_p(n))

    a_idx = 0_i32
    do iz = 1_i32, order
      do iy = 1_i32, order
        do ix = 1_i32, order
          a_idx = a_idx + 1_i32
          u_p(:, a_idx) = [xp(ix), xp(iy), xp(iz)]
          w_p(a_idx)    = wp(ix) * wp(iy) * wp(iz)
        end do
      end do
    end do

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

    ! 1. Self-cube matrix M_self via outer GL + 8-corner Duffy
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

    ! 3. Exact discrete point-pair matrices on [0,1]^3 and fused diff = cont - disc
    do b_idx = 1_i32, n
      do a_idx = 1_i32, n
        if (a_idx /= b_idx) then
          d1 = u_p(1, a_idx) - u_p(1, b_idx)
          d2 = u_p(2, a_idx) - u_p(2, b_idx)
          d3 = u_p(3, a_idx) - u_p(3, b_idx)
          dist = sqrt(d1*d1 + d2*d2 + d3*d3)
          ds(a_idx, b_idx) = w_p(a_idx) * w_p(b_idx) / dist
        end if

        d1 = u_p(1, a_idx) - (u_p(1, b_idx) + shift_f(1))
        d2 = u_p(2, a_idx) - (u_p(2, b_idx) + shift_f(2))
        d3 = u_p(3, a_idx) - (u_p(3, b_idx) + shift_f(3))
        df(a_idx, b_idx) = w_p(a_idx) * w_p(b_idx) / sqrt(d1*d1 + d2*d2 + d3*d3)

        d1 = u_p(1, a_idx) - (u_p(1, b_idx) + shift_e(1))
        d2 = u_p(2, a_idx) - (u_p(2, b_idx) + shift_e(2))
        d3 = u_p(3, a_idx) - (u_p(3, b_idx) + shift_e(3))
        de(a_idx, b_idx) = w_p(a_idx) * w_p(b_idx) / sqrt(d1*d1 + d2*d2 + d3*d3)

        d1 = u_p(1, a_idx) - (u_p(1, b_idx) + shift_v(1))
        d2 = u_p(2, a_idx) - (u_p(2, b_idx) + shift_v(2))
        d3 = u_p(3, a_idx) - (u_p(3, b_idx) + shift_v(3))
        dv(a_idx, b_idx) = w_p(a_idx) * w_p(b_idx) / sqrt(d1*d1 + d2*d2 + d3*d3)
      end do
    end do

    kern%m_self_diff = kern%m_self - ds
    kern%m_face_diff = kern%m_face - df
    kern%m_edge_diff = kern%m_edge - de
    kern%m_vert_diff = kern%m_vert - dv

    ! 4. Precompute gather permutation table for all 27 offsets in {-1, 0, 1}^3
    do dz = -1_i32, 1_i32
      do dy = -1_i32, 1_i32
        do dx = -1_i32, 1_i32
          oid = offset_to_oid(dx, dy, dz)
          kern%neg_oid(oid) = offset_to_oid(-dx, -dy, -dz)
          dvec = [dx, dy, dz]
          n_nz = count(dvec /= 0_i32)
          kern%kind_of_oid(oid) = n_nz

          if (n_nz == 0_i32) then
            do a_idx = 1_i32, n
              kern%perm_src(a_idx, oid) = a_idx
            end do
            cycle
          end if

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

          do iz = 1_i32, order
            do iy = 1_i32, order
              do ix = 1_i32, order
                old_c = [ix, iy, iz]
                src_idx = ix + (iy - 1_i32) * order + (iz - 1_i32) * order * order
                do k = 1_i32, 3_i32
                  if (sgn(k) > 0_i32) then
                    new_c(k) = old_c(perm(k))
                  else
                    new_c(k) = order + 1_i32 - old_c(perm(k))
                  end if
                end do
                dst_idx = new_c(1) + (new_c(2) - 1_i32) * order + (new_c(3) - 1_i32) * order * order
                kern%perm_src(dst_idx, oid) = src_idx
              end do
            end do
          end do
        end do
      end do
    end do

    deallocate(xp, wp, xo, wo, xn, wn, u_out, w_out, lag_out, u_p, w_p, ms, mf, me, mv, ds, df, de, dv)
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

  ! Pack (ix, iy, iz) into a unique 60-bit key (each coordinate < 2^20)
  pure integer(i64) function pack_ijk(ix, iy, iz) result(key)
    integer(i32), intent(in) :: ix, iy, iz
    key = int(ix, i64) + ishft(int(iy, i64), 20) + ishft(int(iz, i64), 40)
  end function pack_ijk

  pure subroutine sort_keys_i64(keys, vals, n)
    integer(i32), intent(in)    :: n
    integer(i64), intent(inout) :: keys(n)
    integer(i32), intent(inout) :: vals(n)
    integer(i32) :: i, tv
    integer(i64) :: tk

    if (n <= 1_i32) return
    do i = n / 2_i32, 1_i32, -1_i32
      call sift_key(keys, vals, i, n)
    end do
    do i = n, 2_i32, -1_i32
      tk = keys(1); keys(1) = keys(i); keys(i) = tk
      tv = vals(1); vals(1) = vals(i); vals(i) = tv
      call sift_key(keys, vals, 1_i32, i - 1_i32)
    end do
  end subroutine sort_keys_i64

  pure subroutine sift_key(keys, vals, s, e)
    integer(i64), intent(inout) :: keys(:)
    integer(i32), intent(inout) :: vals(:)
    integer(i32), intent(in)    :: s, e
    integer(i32) :: root, child, sw, tv
    integer(i64) :: tk

    root = s
    do while (2_i32 * root <= e)
      child = 2_i32 * root
      sw    = root
      if (keys(sw) < keys(child)) sw = child
      if (child + 1_i32 <= e) then
        if (keys(sw) < keys(child + 1_i32)) sw = child + 1_i32
      end if
      if (sw == root) exit
      tk = keys(root); keys(root) = keys(sw); keys(sw) = tk
      tv = vals(root); vals(root) = vals(sw); vals(sw) = tv
      root = sw
    end do
  end subroutine sift_key

  pure integer(i32) function find_key_i64(keys, n, target_key) result(pos)
    integer(i32), intent(in) :: n
    integer(i64), intent(in) :: keys(n), target_key
    integer(i32) :: lo, hi, mid
    pos = 0_i32
    lo = 1_i32; hi = n
    do while (lo <= hi)
      mid = (lo + hi) / 2_i32
      if (keys(mid) == target_key) then
        pos = mid; return
      else if (keys(mid) < target_key) then
        lo = mid + 1_i32
      else
        hi = mid - 1_i32
      end if
    end do
  end function find_key_i64

  ! Build exact touching-cell adjacency graph in O(ncells * max_level * log(ncells)).
  ! Separates same-level INTERIOR pairs (eligible for fused canonical kernels) from general pairs.
  subroutine nearfield_graph_build(quad, graph, err)
    type(quadrature_t),      intent(in)    :: quad
    type(nearfield_graph_t), intent(out)   :: graph
    type(error_t),           intent(inout) :: err

    integer(i32) :: nc, npts_rule, ic, jc, lvl, lc, max_lvl, dx, dy, dz
    integer(i32) :: nx, ny, nz, lim, cx, cy, cz, pos, istat, shift
    integer(i32) :: lvl_cnt(0:OCTREE_MAX_LEVEL), lvl_off(0:OCTREE_MAX_LEVEL + 1)
    integer(i32) :: lvl_cur(0:OCTREE_MAX_LEVEL)
    integer(i64), allocatable :: lvl_keys(:)
    integer(i32), allocatable :: lvl_cells(:)
    integer(i32) :: n_int, cap_int, n_gen, cap_gen, n_nonint, i_lo, i_hi
    integer(i32), allocatable :: tmp_ic(:), tmp_jc(:), tmp_oid(:), g_ic(:), g_jc(:), buf(:)
    integer(i64) :: key, p0, p1, q0, q1
    logical :: is_int_i, is_int_j

    nc = quad%ncells
    graph%ncells        = nc
    graph%n_same_int    = 0_i32
    graph%n_gen_pairs   = 0_i32
    graph%n_nonint_self = 0_i32
    graph%ready         = .false.

    if (nc <= 0_i32) then
      allocate(graph%int_ic(1), graph%int_jc(1), graph%int_oid(1), &
               graph%gen_ic(1), graph%gen_jc(1), graph%nonint_cells(1))
      graph%ready = .true.
      call err%clear(); return
    end if

    npts_rule = quad%rule_order * quad%rule_order * quad%rule_order

    ! 1. Group cells by octree level and sort each level by packed (ix, iy, iz)
    lvl_cnt = 0_i32
    max_lvl = 0_i32
    do ic = 1_i32, nc
      lvl = quad%cells(ic)%level
      if (lvl < 0_i32 .or. lvl > OCTREE_MAX_LEVEL) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Cell level out of bounds in nearfield_graph_build")
        return
      end if
      lvl_cnt(lvl) = lvl_cnt(lvl) + 1_i32
      if (lvl > max_lvl) max_lvl = lvl
    end do

    lvl_off(0) = 1_i32
    do lvl = 0_i32, OCTREE_MAX_LEVEL
      lvl_off(lvl + 1_i32) = lvl_off(lvl) + lvl_cnt(lvl)
    end do
    lvl_cur = lvl_off(0:OCTREE_MAX_LEVEL)

    allocate(lvl_keys(nc), lvl_cells(nc), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate level lookup tables")
      return
    end if

    do ic = 1_i32, nc
      lvl = quad%cells(ic)%level
      pos = lvl_cur(lvl)
      lvl_keys(pos)  = pack_ijk(quad%cells(ic)%ix, quad%cells(ic)%iy, quad%cells(ic)%iz)
      lvl_cells(pos) = ic
      lvl_cur(lvl)   = pos + 1_i32
    end do

    do lvl = 0_i32, max_lvl
      if (lvl_cnt(lvl) > 1_i32) then
        call sort_keys_i64(lvl_keys(lvl_off(lvl):lvl_off(lvl + 1_i32) - 1_i32), &
                           lvl_cells(lvl_off(lvl):lvl_off(lvl + 1_i32) - 1_i32), lvl_cnt(lvl))
      end if
    end do

    ! 2. Collect touching pairs via exact O(1) neighbor coordinate probes per level
    cap_int = max(32_i32, 16_i32 * nc)
    cap_gen = max(32_i32, 8_i32 * nc)
    allocate(tmp_ic(cap_int), tmp_jc(cap_int), tmp_oid(cap_int), &
             g_ic(cap_gen), g_jc(cap_gen), graph%nonint_cells(nc), stat=istat)
    if (istat /= 0) then
      deallocate(lvl_keys, lvl_cells)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate nearfield graph buffers")
      return
    end if
    n_int    = 0_i32
    n_gen    = 0_i32
    n_nonint = 0_i32

    do ic = 1_i32, nc
      lvl = quad%cells(ic)%level
      p0  = quad%cell_offsets(ic)
      p1  = quad%cell_offsets(ic + 1_i32) - 1_i64
      is_int_i = (quad%cells(ic)%state == CELL_STATE_INTERIOR .and. &
                  int(p1 - p0 + 1_i64, i32) == npts_rule)
      if (.not. is_int_i) then
        n_nonint = n_nonint + 1_i32
        graph%nonint_cells(n_nonint) = ic
      end if

      ! 2a. Same-level 27-neighbor probes (keep jc >= ic)
      lim = ishft(1_i32, lvl)
      do dz = -1_i32, 1_i32
        nz = quad%cells(ic)%iz + dz
        if (nz < 0_i32 .or. nz >= lim) cycle
        do dy = -1_i32, 1_i32
          ny = quad%cells(ic)%iy + dy
          if (ny < 0_i32 .or. ny >= lim) cycle
          do dx = -1_i32, 1_i32
            nx = quad%cells(ic)%ix + dx
            if (nx < 0_i32 .or. nx >= lim) cycle
            key = pack_ijk(nx, ny, nz)
            pos = find_key_i64(lvl_keys(lvl_off(lvl):lvl_off(lvl + 1_i32) - 1_i32), lvl_cnt(lvl), key)
            if (pos <= 0_i32) cycle
            jc = lvl_cells(lvl_off(lvl) + pos - 1_i32)
            if (jc < ic) cycle

            q0 = quad%cell_offsets(jc)
            q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
            is_int_j = (quad%cells(jc)%state == CELL_STATE_INTERIOR .and. &
                        int(q1 - q0 + 1_i64, i32) == npts_rule)

            if (is_int_i .and. is_int_j) then
              if (n_int == cap_int) then
                call grow_i32(tmp_ic, cap_int, 2_i32 * cap_int)
                call grow_i32(tmp_jc, cap_int, 2_i32 * cap_int)
                call grow_i32(tmp_oid, cap_int, 2_i32 * cap_int)
                cap_int = 2_i32 * cap_int
              end if
              n_int = n_int + 1_i32
              tmp_ic(n_int)  = ic
              tmp_jc(n_int)  = jc
              tmp_oid(n_int) = offset_to_oid(dx, dy, dz)
            else
              if (n_gen == cap_gen) then
                call grow_i32(g_ic, cap_gen, 2_i32 * cap_gen)
                call grow_i32(g_jc, cap_gen, 2_i32 * cap_gen)
                cap_gen = 2_i32 * cap_gen
              end if
              n_gen = n_gen + 1_i32
              g_ic(n_gen) = ic
              g_jc(n_gen) = jc
            end if
          end do
        end do
      end do

      ! 2b. Cross-level probes from strictly finer ic -> strictly coarser lc
      do lc = 0_i32, lvl - 1_i32
        if (lvl_cnt(lc) == 0_i32) cycle
        shift = lvl - lc
        cx    = ishft(quad%cells(ic)%ix, -shift)
        cy    = ishft(quad%cells(ic)%iy, -shift)
        cz    = ishft(quad%cells(ic)%iz, -shift)
        lim   = ishft(1_i32, lc)
        do dz = -1_i32, 1_i32
          nz = cz + dz
          if (nz < 0_i32 .or. nz >= lim) cycle
          do dy = -1_i32, 1_i32
            ny = cy + dy
            if (ny < 0_i32 .or. ny >= lim) cycle
            do dx = -1_i32, 1_i32
              nx = cx + dx
              if (nx < 0_i32 .or. nx >= lim) cycle
              key = pack_ijk(nx, ny, nz)
              pos = find_key_i64(lvl_keys(lvl_off(lc):lvl_off(lc + 1_i32) - 1_i32), lvl_cnt(lc), key)
              if (pos <= 0_i32) cycle
              jc = lvl_cells(lvl_off(lc) + pos - 1_i32)
              if (.not. cells_are_near(quad%cells(ic), quad%cells(jc))) cycle

              i_lo = min(ic, jc)
              i_hi = max(ic, jc)
              if (n_gen == cap_gen) then
                call grow_i32(g_ic, cap_gen, 2_i32 * cap_gen)
                call grow_i32(g_jc, cap_gen, 2_i32 * cap_gen)
                cap_gen = 2_i32 * cap_gen
              end if
              n_gen = n_gen + 1_i32
              g_ic(n_gen) = i_lo
              g_jc(n_gen) = i_hi
            end do
          end do
        end do
      end do
    end do

    graph%n_same_int    = n_int
    graph%n_gen_pairs   = n_gen
    graph%n_nonint_self = n_nonint

    allocate(graph%int_ic(max(1_i32, n_int)), graph%int_jc(max(1_i32, n_int)), &
             graph%int_oid(max(1_i32, n_int)), &
             graph%gen_ic(max(1_i32, n_gen)), graph%gen_jc(max(1_i32, n_gen)), stat=istat)
    if (istat /= 0) then
      deallocate(lvl_keys, lvl_cells, tmp_ic, tmp_jc, tmp_oid, g_ic, g_jc)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate compact nearfield graph arrays")
      return
    end if
    if (n_int > 0_i32) then
      graph%int_ic(1:n_int)  = tmp_ic(1:n_int)
      graph%int_jc(1:n_int)  = tmp_jc(1:n_int)
      graph%int_oid(1:n_int) = tmp_oid(1:n_int)
    end if
    if (n_gen > 0_i32) then
      graph%gen_ic(1:n_gen) = g_ic(1:n_gen)
      graph%gen_jc(1:n_gen) = g_jc(1:n_gen)
    end if
    if (n_nonint < nc) then
      allocate(buf(max(1_i32, n_nonint)))
      if (n_nonint > 0_i32) buf(1:n_nonint) = graph%nonint_cells(1:n_nonint)
      call move_alloc(buf, graph%nonint_cells)
    end if

    deallocate(lvl_keys, lvl_cells, tmp_ic, tmp_jc, tmp_oid, g_ic, g_jc)
    graph%ready = .true.
    call err%clear()
  end subroutine nearfield_graph_build

  subroutine grow_i32(arr, old_n, new_n)
    integer(i32), allocatable, intent(inout) :: arr(:)
    integer(i32), intent(in) :: old_n, new_n
    integer(i32), allocatable :: tmp(:)
    allocate(tmp(new_n))
    tmp(1:old_n) = arr(1:old_n)
    call move_alloc(tmp, arr)
  end subroutine grow_i32

  ! Permute/reflect a p^3 cell value array to map any integer neighbor offset (dx,dy,dz) in {-1,0,1}^3
  ! onto one of the 4 canonical offsets using precomputed perm_src table.
  pure real(dp) function eval_canonical_cube_pair(kern, dx, dy, dz, f_a, g_b, h) result(val)
    type(nearfield_kernel_t), intent(in) :: kern
    integer(i32), intent(in) :: dx, dy, dz
    real(dp),     intent(in) :: f_a(:), g_b(:), h

    integer(i32) :: n, oid, kind_id, d
    real(dp) :: fa_p(kern%npts), gb_p(kern%npts), h5

    n  = kern%npts
    h5 = (h * h) * (h * h) * h
    oid     = offset_to_oid(dx, dy, dz)
    kind_id = kern%kind_of_oid(oid)

    if (kind_id == 0_i32) then
      val = h5 * dot_product(f_a(1:n), matmul(kern%m_self, g_b(1:n)))
      return
    end if

    do d = 1_i32, n
      fa_p(d) = f_a(kern%perm_src(d, oid))
      gb_p(d) = g_b(kern%perm_src(d, oid))
    end do

    select case (kind_id)
    case (1_i32)
      val = h5 * dot_product(fa_p, matmul(kern%m_face, gb_p))
    case (2_i32)
      val = h5 * dot_product(fa_p, matmul(kern%m_edge, gb_p))
    case default
      val = h5 * dot_product(fa_p, matmul(kern%m_vert, gb_p))
    end select
  end function eval_canonical_cube_pair

  ! Fused (continuous - discrete) near-field correction for a single density pair (f_vals, g_vals)
  ! using the precomputed CSR graph (O(ncells) total work!). Supports optional MPI rank striding.
  subroutine eval_nearfield_diff_single(kern, graph, quad, f_vals, g_vals, slot_of_pt, &
                                        cell_active, nb, j_diff, rank_in, nprocs_in)
    type(nearfield_kernel_t), intent(in)    :: kern
    type(nearfield_graph_t),  intent(in)    :: graph
    type(quadrature_t),       intent(in)    :: quad
    real(dp),                 intent(in)    :: f_vals(:), g_vals(:)
    integer(i32),             intent(in)    :: slot_of_pt(:), nb
    logical,                  intent(in)    :: cell_active(:)
    real(dp),                 intent(inout) :: j_diff(nb, nb)
    integer(i32),             intent(in), optional :: rank_in, nprocs_in

    integer(i32) :: nt, tid, ip, ic, jc, oid, neg_o, kind_id, sa, sb, n, d, rank, nprocs
    integer(i64) :: p0, p1, q0, q1, i
    real(dp) :: h, h5, val, wi
    real(dp), allocatable :: j_tl(:,:,:), fa_p(:), gb_p(:), fb_p(:), ga_p(:)

    rank   = 0_i32; if (present(rank_in))   rank   = rank_in
    nprocs = 1_i32; if (present(nprocs_in)) nprocs = max(1_i32, nprocs_in)

    n  = kern%npts
    nt = max(1_i32, omp_max_threads_safe())
    allocate(j_tl(nb, nb, nt))
    j_tl = 0.0_dp

    ! 1. Same-level interior touching pairs: fused m_*_diff matrices
    !$omp parallel default(none) &
    !$omp shared(kern, graph, quad, f_vals, g_vals, slot_of_pt, cell_active, j_tl, n, rank, nprocs) &
    !$omp private(tid, ip, ic, jc, oid, neg_o, kind_id, p0, p1, q0, q1, sa, sb, h, h5, d, val, &
    !$omp         fa_p, gb_p, fb_p, ga_p)
    tid = omp_thread_num_safe() + 1_i32
    allocate(fa_p(n), gb_p(n), fb_p(n), ga_p(n))
    !$omp do schedule(dynamic, 32)
    do ip = rank + 1_i32, graph%n_same_int, nprocs
      ic = graph%int_ic(ip)
      jc = graph%int_jc(ip)
      if (.not. cell_active(ic) .or. .not. cell_active(jc)) cycle

      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
      sa = slot_of_pt(p0); sb = slot_of_pt(q0)
      if (sa <= 0_i32 .or. sb <= 0_i32) cycle

      h  = quad%cells(ic)%side
      h5 = (h * h) * (h * h) * h
      oid     = graph%int_oid(ip)
      kind_id = kern%kind_of_oid(oid)

      if (kind_id == 0_i32) then
        val = h5 * dot_product(f_vals(p0:p1), matmul(kern%m_self_diff, g_vals(q0:q1)))
        j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + val
      else
        do d = 1_i32, n
          fa_p(d) = f_vals(p0 + int(kern%perm_src(d, oid) - 1_i32, i64))
          gb_p(d) = g_vals(q0 + int(kern%perm_src(d, oid) - 1_i32, i64))
        end do
        neg_o = kern%neg_oid(oid)
        do d = 1_i32, n
          fb_p(d) = f_vals(q0 + int(kern%perm_src(d, neg_o) - 1_i32, i64))
          ga_p(d) = g_vals(p0 + int(kern%perm_src(d, neg_o) - 1_i32, i64))
        end do
        select case (kind_id)
        case (1_i32)
          j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + h5 * dot_product(fa_p, matmul(kern%m_face_diff, gb_p))
          j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + h5 * dot_product(fb_p, matmul(kern%m_face_diff, ga_p))
        case (2_i32)
          j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + h5 * dot_product(fa_p, matmul(kern%m_edge_diff, gb_p))
          j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + h5 * dot_product(fb_p, matmul(kern%m_edge_diff, ga_p))
        case default
          j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + h5 * dot_product(fa_p, matmul(kern%m_vert_diff, gb_p))
          j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + h5 * dot_product(fb_p, matmul(kern%m_vert_diff, ga_p))
        end select
      end if
    end do
    !$omp end do
    deallocate(fa_p, gb_p, fb_p, ga_p)
    !$omp end parallel

    ! 2. Non-interior cells: all off-diagonal/cross-cell discrete sums cancel identically,
    !    leaving ONLY the O(npts) continuous self-subcube diagonal!
    !$omp parallel default(none) &
    !$omp shared(graph, quad, f_vals, g_vals, slot_of_pt, cell_active, j_tl, rank, nprocs) &
    !$omp private(tid, ip, ic, p0, p1, i, sa, wi)
    tid = omp_thread_num_safe() + 1_i32
    !$omp do schedule(dynamic, 16)
    do ip = rank + 1_i32, graph%n_nonint_self, nprocs
      ic = graph%nonint_cells(ip)
      if (.not. cell_active(ic)) cycle
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      do i = p0, p1
        sa = slot_of_pt(i)
        if (sa <= 0_i32) cycle
        wi = quad%w(i)
        j_tl(sa, sa, tid) = j_tl(sa, sa, tid) + &
          UNIT_CUBE_COULOMB_CONST * (wi**(5.0_dp / 3.0_dp)) * f_vals(i) * g_vals(i)
      end do
    end do
    !$omp end do
    !$omp end parallel

    do tid = 1_i32, nt
      j_diff = j_diff + j_tl(:, :, tid)
    end do
    deallocate(j_tl)
  end subroutine eval_nearfield_diff_single

  ! Batched fused (continuous - discrete) near-field correction for K symmetric pair densities:
  !   out_mat(A, B) += sum_{k=1}^{K} pair_w(k) * (J_near_cont(p_k, p_k) - J_near_disc(p_k, p_k))
  ! Contracts active pairs per touching cell pair simultaneously via BLAS DGEMM!
  subroutine eval_nearfield_diff_batch(kern, graph, quad, n_pairs, pair_vals, pair_w, &
                                       cell_active_mask, slot_of_pt, nb, out_mat)
    type(nearfield_kernel_t), intent(in)    :: kern
    type(nearfield_graph_t),  intent(in)    :: graph
    type(quadrature_t),       intent(in)    :: quad
    integer(i32),             intent(in)    :: n_pairs, nb
    real(dp),                 intent(in)    :: pair_vals(quad%nq, n_pairs), pair_w(n_pairs)
    logical,                  intent(in)    :: cell_active_mask(quad%ncells, n_pairs)
    integer(i32),             intent(in)    :: slot_of_pt(:)
    real(dp),                 intent(inout) :: out_mat(nb, nb)

    integer(i32) :: nt, tid, ip, ic, jc, oid, neg_o, kind_id, sa, sb, n, d, k, k_act
    integer(i64) :: p0, p1, q0, q1, i
    real(dp) :: h, h5, acc, acc_t, wi, term
    real(dp), allocatable :: j_tl(:,:,:), f_mat(:,:), g_mat(:,:), h_mat(:,:), w_act(:)
    integer(i32), allocatable :: k_list(:)

    if (n_pairs <= 0_i32 .or. nb <= 0_i32) return
    n  = kern%npts
    nt = max(1_i32, omp_max_threads_safe())
    allocate(j_tl(nb, nb, nt))
    j_tl = 0.0_dp

    ! 1. Same-level interior touching pairs with batched DGEMM over active pairs
    !$omp parallel default(none) &
    !$omp shared(kern, graph, quad, n_pairs, pair_vals, pair_w, cell_active_mask, slot_of_pt, j_tl, n) &
    !$omp private(tid, ip, ic, jc, oid, neg_o, kind_id, p0, p1, q0, q1, sa, sb, h, h5, d, k, k_act, &
    !$omp         acc, acc_t, f_mat, g_mat, h_mat, w_act, k_list)
    tid = omp_thread_num_safe() + 1_i32
    allocate(f_mat(n, n_pairs), g_mat(n, n_pairs), h_mat(n, n_pairs), w_act(n_pairs), k_list(n_pairs))

    !$omp do schedule(dynamic, 32)
    do ip = 1_i32, graph%n_same_int
      ic = graph%int_ic(ip)
      jc = graph%int_jc(ip)
      k_act = 0_i32
      do k = 1_i32, n_pairs
        if (cell_active_mask(ic, k) .and. cell_active_mask(jc, k)) then
          k_act = k_act + 1_i32
          k_list(k_act) = k
          w_act(k_act)  = pair_w(k)
        end if
      end do
      if (k_act == 0_i32) cycle

      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
      sa = slot_of_pt(p0); sb = slot_of_pt(q0)
      if (sa <= 0_i32 .or. sb <= 0_i32) cycle

      h  = quad%cells(ic)%side
      h5 = (h * h) * (h * h) * h
      oid     = graph%int_oid(ip)
      kind_id = kern%kind_of_oid(oid)

      if (kind_id == 0_i32) then
        do k = 1_i32, k_act
          f_mat(1:n, k) = pair_vals(p0:p1, k_list(k))
        end do
        call dgemm('N', 'N', int(n), int(k_act), int(n), 1.0_dp, &
                   kern%m_self_diff, int(n), f_mat, int(n), 0.0_dp, h_mat, int(n))
        acc = 0.0_dp
        do k = 1_i32, k_act
          acc = acc + w_act(k) * dot_product(f_mat(1:n, k), h_mat(1:n, k))
        end do
        j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + h5 * acc
      else
        ! Forward (ic, jc)
        do k = 1_i32, k_act
          do d = 1_i32, n
            f_mat(d, k) = pair_vals(p0 + int(kern%perm_src(d, oid) - 1_i32, i64), k_list(k))
            g_mat(d, k) = pair_vals(q0 + int(kern%perm_src(d, oid) - 1_i32, i64), k_list(k))
          end do
        end do
        select case (kind_id)
        case (1_i32)
          call dgemm('N', 'N', int(n), int(k_act), int(n), 1.0_dp, &
                     kern%m_face_diff, int(n), g_mat, int(n), 0.0_dp, h_mat, int(n))
        case (2_i32)
          call dgemm('N', 'N', int(n), int(k_act), int(n), 1.0_dp, &
                     kern%m_edge_diff, int(n), g_mat, int(n), 0.0_dp, h_mat, int(n))
        case default
          call dgemm('N', 'N', int(n), int(k_act), int(n), 1.0_dp, &
                     kern%m_vert_diff, int(n), g_mat, int(n), 0.0_dp, h_mat, int(n))
        end select
        acc = 0.0_dp
        do k = 1_i32, k_act
          acc = acc + w_act(k) * dot_product(f_mat(1:n, k), h_mat(1:n, k))
        end do

        ! Symmetric transpose pair (jc, ic) for symmetric f == g
        neg_o = kern%neg_oid(oid)
        do k = 1_i32, k_act
          do d = 1_i32, n
            f_mat(d, k) = pair_vals(q0 + int(kern%perm_src(d, neg_o) - 1_i32, i64), k_list(k))
            g_mat(d, k) = pair_vals(p0 + int(kern%perm_src(d, neg_o) - 1_i32, i64), k_list(k))
          end do
        end do
        select case (kind_id)
        case (1_i32)
          call dgemm('N', 'N', int(n), int(k_act), int(n), 1.0_dp, &
                     kern%m_face_diff, int(n), g_mat, int(n), 0.0_dp, h_mat, int(n))
        case (2_i32)
          call dgemm('N', 'N', int(n), int(k_act), int(n), 1.0_dp, &
                     kern%m_edge_diff, int(n), g_mat, int(n), 0.0_dp, h_mat, int(n))
        case default
          call dgemm('N', 'N', int(n), int(k_act), int(n), 1.0_dp, &
                     kern%m_vert_diff, int(n), g_mat, int(n), 0.0_dp, h_mat, int(n))
        end select
        acc_t = 0.0_dp
        do k = 1_i32, k_act
          acc_t = acc_t + w_act(k) * dot_product(f_mat(1:n, k), h_mat(1:n, k))
        end do

        j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + h5 * acc
        j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + h5 * acc_t
      end if
    end do
    !$omp end do
    deallocate(f_mat, g_mat, h_mat, w_act, k_list)
    !$omp end parallel

    ! 2. Non-interior self-subcube diagonal (only surviving diff term on boundary/mixed cells)
    !$omp parallel default(none) &
    !$omp shared(graph, quad, n_pairs, pair_vals, pair_w, cell_active_mask, slot_of_pt, j_tl) &
    !$omp private(tid, ip, ic, p0, p1, i, sa, wi, k, term)
    tid = omp_thread_num_safe() + 1_i32
    !$omp do schedule(dynamic, 16)
    do ip = 1_i32, graph%n_nonint_self
      ic = graph%nonint_cells(ip)
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      do i = p0, p1
        sa = slot_of_pt(i)
        if (sa <= 0_i32) cycle
        wi = quad%w(i)
        term = 0.0_dp
        do k = 1_i32, n_pairs
          if (cell_active_mask(ic, k)) then
            term = term + pair_w(k) * pair_vals(i, k) * pair_vals(i, k)
          end if
        end do
        j_tl(sa, sa, tid) = j_tl(sa, sa, tid) + &
          UNIT_CUBE_COULOMB_CONST * (wi**(5.0_dp / 3.0_dp)) * term
      end do
    end do
    !$omp end do
    !$omp end parallel

    do tid = 1_i32, nt
      out_mat = out_mat + j_tl(:, :, tid)
    end do
    deallocate(j_tl)
  end subroutine eval_nearfield_diff_batch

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
          val = eval_canonical_cube_pair(kern, -dx, -dy, -dz, f_vals(q0:q1), g_vals(p0:p1), quad%cells(ic)%side)
          j_mat(sb, sa) = j_mat(sb, sa) + val
        end if
        return
      end if
    end if

    if (ic == jc) then
      do i = p0, p1
        sa = slot_of_pt(i)
        if (sa <= 0_i32) cycle
        wi = quad%w(i)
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
