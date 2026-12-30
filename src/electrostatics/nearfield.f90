module librsbint_nearfield
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_errors,      only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_utils,       only: dgemm
  use librsbint_cell,            only: octree_cell_t, CELL_STATE_INTERIOR, CELL_KIND_CUBE, &
                                       CELL_KIND_BETA_SPHERE, CELL_KIND_CUBE_EXCISED, OCTREE_MAX_LEVEL
  use librsbint_gauss_rules,     only: gauss_legendre_01
  use librsbint_exp_sum_coulomb, only: exp_sum_1r_t, exp_sum_1r_init, &
                                       exp_sum_build_canonical_cube_matrix, exp_sum_cube_pair_contract, &
                                       exp_sum_init_cross21_tables, exp_sum_cross21_contract_both
  use librsbint_beta_sphere,     only: BETA_N_TIERS, BETA_TIER_STANDARD, beta_tier_from_npts, &
                                       beta_coulomb_kernel_t, beta_coulomb_kernel_init, &
                                       beta_sphere_self_coulomb_cont, beta_sphere_self_coulomb_diff, &
                                       beta_sphere_self_coulomb_diff_batch, beta_sphere_ext_coulomb_mat, &
                                       beta_sphere_ext_coulomb_diff_mat, beta_sphere_ext_coulomb_diff_batch
  use librsbint_adaptive,        only: quadrature_t
  use librsbint_omp_utils,   only: omp_max_threads_safe, omp_thread_num_safe
  use librsbint_symmetry,        only: symmetry_build_cell_rep_mask
  implicit none
  private

  ! Exact unit-cube self-Coulomb constant: int_{[0,1]^3 x [0,1]^3} 1/|u1 - u2| du1 du2
  real(dp), parameter, public :: UNIT_CUBE_COULOMB_CONST = 1.8823126443896598_dp
  ! Gaussian sub-cell width matching exact Robbins self-Coulomb: 1 / (sqrt(pi) * UNIT_CUBE_COULOMB_CONST)
  real(dp), parameter         :: EXCISED_SIGMA_COEF      = 0.2997207403283015_dp
  real(dp), parameter         :: EXCISED_ERF_CUTOFF      = 4.5_dp
  real(dp), parameter         :: CELL_NEAR_REL_TOL       = 1.0e-5_dp
  real(dp), parameter         :: DIST_ZERO_TOL           = 1.0e-15_dp

  type, public :: nearfield_kernel_t
    integer(i32) :: order = 0_i32
    integer(i32) :: npts  = 0_i32
    logical      :: ready = .false.
    type(exp_sum_1r_t) :: esum
    type(beta_coulomb_kernel_t) :: beta_kerns(BETA_N_TIERS)
    type(beta_coulomb_kernel_t) :: beta_kern
    real(dp), allocatable :: xp(:)
    real(dp), allocatable :: w_cube(:)            ! (npts) unit-cube tensor GL weights
    real(dp), allocatable :: k_cross_1d(:,:,:,:)  ! (order, order, 4, n_terms) for 2:1 cross-level cubes
    logical,  allocatable :: cross_act(:,:)       ! (4, n_terms)
    real(dp), allocatable :: m_self(:,:), m_face(:,:), m_edge(:,:), m_vert(:,:)
    real(dp), allocatable :: m_self_diff(:,:), m_face_diff(:,:), m_edge_diff(:,:), m_vert_diff(:,:)
    integer(i32), allocatable :: perm_src(:,:)  ! (npts, 27)
    integer(i32) :: kind_of_oid(27) = 0_i32
    integer(i32) :: neg_oid(27)     = 14_i32
  end type nearfield_kernel_t

  type, public :: nearfield_graph_t
    integer(i32) :: ncells        = 0_i32
    integer(i32) :: n_same_int    = 0_i32
    integer(i32) :: n_gen_pairs   = 0_i32
    integer(i32) :: n_nonint_self = 0_i32
    logical      :: ready         = .false.

    integer(i32), allocatable :: int_ic(:), int_jc(:), int_oid(:)
    integer(i32), allocatable :: gen_ic(:), gen_jc(:)
    integer(i32), allocatable :: nonint_cells(:)
  end type nearfield_graph_t

  public :: nearfield_kernel_init, nearfield_graph_build, cells_are_near, offset_to_oid
  public :: eval_canonical_cube_pair, eval_nearfield_pair, eval_nearfield_discrete_pair
  public :: eval_nearfield_diff_single, eval_nearfield_diff_batch
  public :: eval_cross_level_cont_both, accum_cube_pair_multibasin, accum_cube_pair_multibasin_batch
  public :: eval_excised_pair_cont_single, eval_excised_pair_cont_batch

contains

  pure integer(i32) function offset_to_oid(dx, dy, dz) result(oid)
    integer(i32), intent(in) :: dx, dy, dz
    oid = (dx + 1_i32) + 3_i32 * (dy + 1_i32) + 9_i32 * (dz + 1_i32) + 1_i32
  end function offset_to_oid

  ! Precompute the 4 canonical cubic near-field continuous Coulomb matrices via Beylkin-Monzon
  ! exponential sums (millisecond setup, ~1e-12 accuracy on Robbins constant), their discrete
  ! counterparts, fused (cont - disc) difference matrices, and 27 neighbor permutation tables.
  subroutine nearfield_kernel_init(order, kern, err)
    integer(i32), intent(in) :: order
    type(nearfield_kernel_t), intent(out) :: kern
    type(error_t), intent(inout) :: err

    integer(i32) :: n, istat
    integer(i32) :: ix, iy, iz, a_idx, b_idx, dx, dy, dz, oid, k
    integer(i32) :: dvec(3), n_nz, perm(3), sgn(3), p_nz, p_z, old_c(3), new_c(3), src_idx, dst_idx
    real(dp), allocatable :: xp(:), wp(:), u_p(:,:), w_p(:)
    real(dp), allocatable :: ds(:,:), df(:,:), de(:,:), dv(:,:)
    real(dp) :: d1, d2, d3, dist

    if (order < 2_i32 .or. order > 6_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "nearfield kernel supports order in [2, 6]")
      return
    end if

    n          = order * order * order
    kern%order = order
    kern%npts  = n
    allocate(kern%xp(order), kern%w_cube(n), &
             kern%m_self(n, n), kern%m_face(n, n), kern%m_edge(n, n), kern%m_vert(n, n), &
             kern%m_self_diff(n, n), kern%m_face_diff(n, n), kern%m_edge_diff(n, n), kern%m_vert_diff(n, n), &
             kern%perm_src(n, 27), &
             ds(n, n), df(n, n), de(n, n), dv(n, n), &
             xp(order), wp(order), u_p(3, n), w_p(n), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate nearfield kernel matrices")
      return
    end if
    ds = 0.0_dp; df = 0.0_dp; de = 0.0_dp; dv = 0.0_dp

    call gauss_legendre_01(order, xp, wp)
    kern%xp = xp
    call exp_sum_1r_init(kern%esum)
    allocate(kern%k_cross_1d(order, order, 4, kern%esum%n_terms), &
             kern%cross_act(4, kern%esum%n_terms))
    call exp_sum_init_cross21_tables(kern%esum, order, xp, kern%k_cross_1d, kern%cross_act)
    do k = 1_i32, BETA_N_TIERS
      call beta_coulomb_kernel_init(kern%beta_kerns(k), tier_in=k)
    end do
    kern%beta_kern = kern%beta_kerns(BETA_TIER_STANDARD)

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
    kern%w_cube = w_p

    ! 1 & 2. Exact continuous Self, Face (1,0,0), Edge (1,1,0), Vertex (1,1,1) matrices via 1D exp-sum
    call exp_sum_build_canonical_cube_matrix(kern%esum, order, xp, wp, 0_i32, 0_i32, 0_i32, kern%m_self)
    call exp_sum_build_canonical_cube_matrix(kern%esum, order, xp, wp, 1_i32, 0_i32, 0_i32, kern%m_face)
    call exp_sum_build_canonical_cube_matrix(kern%esum, order, xp, wp, 1_i32, 1_i32, 0_i32, kern%m_edge)
    call exp_sum_build_canonical_cube_matrix(kern%esum, order, xp, wp, 1_i32, 1_i32, 1_i32, kern%m_vert)
    kern%m_self = 0.5_dp * (kern%m_self + transpose(kern%m_self))

    ! 3. Exact discrete point-pair matrices on [0,1]^3 and fused diff = cont - disc
    do b_idx = 1_i32, n
      do a_idx = 1_i32, n
        d1 = u_p(1, a_idx) - u_p(1, b_idx)
        d2 = u_p(2, a_idx) - u_p(2, b_idx)
        d3 = u_p(3, a_idx) - u_p(3, b_idx)
        if (a_idx /= b_idx) then
          dist = sqrt(d1*d1 + d2*d2 + d3*d3)
          ds(a_idx, b_idx) = w_p(a_idx) * w_p(b_idx) / dist
        end if
        df(a_idx, b_idx) = w_p(a_idx) * w_p(b_idx) / sqrt((d1 - 1.0_dp)**2 + d2*d2 + d3*d3)
        de(a_idx, b_idx) = w_p(a_idx) * w_p(b_idx) / sqrt((d1 - 1.0_dp)**2 + (d2 - 1.0_dp)**2 + d3*d3)
        dv(a_idx, b_idx) = w_p(a_idx) * w_p(b_idx) / sqrt((d1 - 1.0_dp)**2 + (d2 - 1.0_dp)**2 + (d3 - 1.0_dp)**2)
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

    deallocate(xp, wp, u_p, w_p, ds, df, de, dv)
    kern%ready = .true.
    call err%clear()
  end subroutine nearfield_kernel_init

  pure logical function cells_are_near(ca, cb) result(is_near)
    type(octree_cell_t), intent(in) :: ca, cb
    real(dp) :: tol
    tol = CELL_NEAR_REL_TOL * max(ca%side, cb%side)
    is_near = (ca%xmin(1) <= cb%xmax(1) + tol .and. cb%xmin(1) <= ca%xmax(1) + tol) .and. &
              (ca%xmin(2) <= cb%xmax(2) + tol .and. cb%xmin(2) <= ca%xmax(2) + tol) .and. &
              (ca%xmin(3) <= cb%xmax(3) + tol .and. cb%xmin(3) <= ca%xmax(3) + tol)
  end function cells_are_near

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
    pos = 0_i32; lo = 1_i32; hi = n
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

    lvl_cnt = 0_i32; max_lvl = 0_i32
    do ic = 1_i32, nc
      if (quad%cells(ic)%cell_kind /= CELL_KIND_CUBE .and. &
          quad%cells(ic)%cell_kind /= CELL_KIND_CUBE_EXCISED) cycle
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

    allocate(lvl_keys(max(1_i32, nc)), lvl_cells(max(1_i32, nc)), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate level lookup tables")
      return
    end if

    do ic = 1_i32, nc
      if (quad%cells(ic)%cell_kind /= CELL_KIND_CUBE .and. &
          quad%cells(ic)%cell_kind /= CELL_KIND_CUBE_EXCISED) cycle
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

    cap_int = max(32_i32, 16_i32 * nc)
    cap_gen = max(32_i32, 8_i32 * nc)
    allocate(tmp_ic(cap_int), tmp_jc(cap_int), tmp_oid(cap_int), &
             g_ic(cap_gen), g_jc(cap_gen), graph%nonint_cells(nc), stat=istat)
    if (istat /= 0) then
      deallocate(lvl_keys, lvl_cells)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate nearfield graph buffers")
      return
    end if
    n_int = 0_i32; n_gen = 0_i32; n_nonint = 0_i32

    do ic = 1_i32, nc
      lvl = quad%cells(ic)%level
      p0  = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      is_int_i = (quad%cells(ic)%cell_kind == CELL_KIND_CUBE .and. &
                  int(p1 - p0 + 1_i64, i32) == npts_rule)
      if (.not. is_int_i) then
        n_nonint = n_nonint + 1_i32
        graph%nonint_cells(n_nonint) = ic
      end if
      if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
        do jc = 1_i32, nc
          if (quad%cells(jc)%cell_kind == CELL_KIND_BETA_SPHERE .and. jc < ic) cycle
          if (.not. cells_are_near(quad%cells(ic), quad%cells(jc))) cycle
          i_lo = min(ic, jc); i_hi = max(ic, jc)
          if (n_gen == cap_gen) then
            call grow_i32(g_ic, cap_gen, 2_i32 * cap_gen)
            call grow_i32(g_jc, cap_gen, 2_i32 * cap_gen)
            cap_gen = 2_i32 * cap_gen
          end if
          n_gen = n_gen + 1_i32
          g_ic(n_gen) = i_lo; g_jc(n_gen) = i_hi
        end do
        cycle
      end if
      if (quad%cells(ic)%cell_kind /= CELL_KIND_CUBE .and. &
          quad%cells(ic)%cell_kind /= CELL_KIND_CUBE_EXCISED) cycle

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

            q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
            is_int_j = (quad%cells(jc)%cell_kind == CELL_KIND_CUBE .and. &
                        int(q1 - q0 + 1_i64, i32) == npts_rule)

            if (is_int_i .and. is_int_j) then
              if (n_int == cap_int) then
                call grow_i32(tmp_ic, cap_int, 2_i32 * cap_int)
                call grow_i32(tmp_jc, cap_int, 2_i32 * cap_int)
                call grow_i32(tmp_oid, cap_int, 2_i32 * cap_int)
                cap_int = 2_i32 * cap_int
              end if
              n_int = n_int + 1_i32
              tmp_ic(n_int) = ic; tmp_jc(n_int) = jc; tmp_oid(n_int) = offset_to_oid(dx, dy, dz)
            else
              if (n_gen == cap_gen) then
                call grow_i32(g_ic, cap_gen, 2_i32 * cap_gen)
                call grow_i32(g_jc, cap_gen, 2_i32 * cap_gen)
                cap_gen = 2_i32 * cap_gen
              end if
              n_gen = n_gen + 1_i32
              g_ic(n_gen) = ic; g_jc(n_gen) = jc
            end if
          end do
        end do
      end do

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

              i_lo = min(ic, jc); i_hi = max(ic, jc)
              if (n_gen == cap_gen) then
                call grow_i32(g_ic, cap_gen, 2_i32 * cap_gen)
                call grow_i32(g_jc, cap_gen, 2_i32 * cap_gen)
                cap_gen = 2_i32 * cap_gen
              end if
              n_gen = n_gen + 1_i32
              g_ic(n_gen) = i_lo; g_jc(n_gen) = i_hi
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

  pure real(dp) function eval_canonical_cube_pair(kern, dx, dy, dz, f_a, g_b, h) result(val)
    type(nearfield_kernel_t), intent(in) :: kern
    integer(i32), intent(in) :: dx, dy, dz
    real(dp),     intent(in) :: f_a(:), g_b(:), h
    integer(i32) :: n, oid, kind_id, d
    real(dp) :: fa_p(kern%npts), gb_p(kern%npts), h5

    n       = kern%npts
    h5      = (h * h) * (h * h) * h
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
    case (1_i32); val = h5 * dot_product(fa_p, matmul(kern%m_face, gb_p))
    case (2_i32); val = h5 * dot_product(fa_p, matmul(kern%m_edge, gb_p))
    case default; val = h5 * dot_product(fa_p, matmul(kern%m_vert, gb_p))
    end select
  end function eval_canonical_cube_pair

  pure subroutine accum_cube_pair_multibasin(n, m_mat, h5, perm, fa, gb, slot_a, slot_b, j_mat)
    integer(i32), intent(in)    :: n, perm(n), slot_a(n), slot_b(n)
    real(dp),     intent(in)    :: m_mat(n, n), h5, fa(n), gb(n)
    real(dp),     intent(inout) :: j_mat(:,:)
    integer(i32) :: a, b, sa, sb, pa, pb
    real(dp) :: g_b

    do b = 1_i32, n
      pb = perm(b); sb = slot_b(pb)
      if (sb <= 0_i32) cycle
      g_b = h5 * gb(pb)
      do a = 1_i32, n
        pa = perm(a); sa = slot_a(pa)
        if (sa <= 0_i32) cycle
        j_mat(sa, sb) = j_mat(sa, sb) + (fa(pa) * g_b) * m_mat(a, b)
      end do
    end do
  end subroutine accum_cube_pair_multibasin

  pure subroutine accum_cube_pair_multibasin_batch(n, m_mat, h5, perm, k_act, f_mat, g_mat, w_act, &
                                                   slot_a, slot_b, is_self, j_mat)
    integer(i32), intent(in)    :: n, perm(n), k_act, slot_a(n), slot_b(n)
    real(dp),     intent(in)    :: m_mat(n, n), h5, f_mat(n, k_act), g_mat(n, k_act), w_act(k_act)
    logical,      intent(in)    :: is_self
    real(dp),     intent(inout) :: j_mat(:,:)
    integer(i32) :: a, b, k, sa, sb
    real(dp) :: c_ab

    do b = 1_i32, n
      sb = slot_b(perm(b))
      if (sb <= 0_i32) cycle
      do a = 1_i32, n
        sa = slot_a(perm(a))
        if (sa <= 0_i32) cycle
        c_ab = 0.0_dp
        do k = 1_i32, k_act
          c_ab = c_ab + w_act(k) * f_mat(a, k) * g_mat(b, k)
        end do
        c_ab = h5 * m_mat(a, b) * c_ab
        j_mat(sa, sb) = j_mat(sa, sb) + c_ab
        if (.not. is_self) j_mat(sb, sa) = j_mat(sb, sa) + c_ab
      end do
    end do
  end subroutine accum_cube_pair_multibasin_batch

  subroutine eval_nearfield_diff_single(kern, graph, quad, f_vals, g_vals, slot_of_pt, &
                                        cell_active, nb, j_diff, rank_in, nprocs_in, src_basin_mask)
    type(nearfield_kernel_t), intent(in)    :: kern
    type(nearfield_graph_t),  intent(in)    :: graph
    type(quadrature_t),       intent(in)    :: quad
    real(dp),                 intent(in)    :: f_vals(:), g_vals(:)
    integer(i32),             intent(in)    :: slot_of_pt(:), nb
    logical,                  intent(in)    :: cell_active(:)
    real(dp),                 intent(inout) :: j_diff(nb, nb)
    integer(i32),             intent(in), optional :: rank_in, nprocs_in
    logical,                  intent(in), optional :: src_basin_mask(:)

    integer(i32) :: nt, tid, ip, ic, jc, oid, neg_o, kind_id, sa, sb, n, d, rank, nprocs, ib, ie, n_ext, bt, n_b
    integer(i64) :: p0, p1, q0, q1, i, b0, b1, e0, e1
    real(dp) :: h, h5, val, wi, b_ctr(3), b_rad
    real(dp), allocatable :: j_tl(:,:,:), fa_p(:), gb_p(:), fb_p(:), ga_p(:), f_eff(:), g_eff(:)
    logical,  allocatable :: cell_has_rep(:)
    logical :: both_int, has_pou

    rank   = 0_i32; if (present(rank_in))   rank   = rank_in
    nprocs = 1_i32; if (present(nprocs_in)) nprocs = max(1_i32, nprocs_in)

    n  = kern%npts
    nt = max(1_i32, omp_max_threads_safe())
    has_pou = allocated(quad%pou_w)
    allocate(j_tl(nb, nb, nt), f_eff(quad%nq), g_eff(quad%nq), cell_has_rep(quad%ncells))
    call symmetry_build_cell_rep_mask(quad%ncells, quad%cell_offsets, slot_of_pt, nb, &
                                      cell_has_rep, src_basin_mask)
    j_tl = 0.0_dp
    if (has_pou) then
      f_eff = f_vals(1:quad%nq) * quad%pou_w(1:quad%nq)
      g_eff = g_vals(1:quad%nq) * quad%pou_w(1:quad%nq)
    else
      f_eff = f_vals(1:quad%nq)
      g_eff = g_vals(1:quad%nq)
    end if

    !$omp parallel default(none) &
    !$omp shared(kern, graph, quad, f_eff, g_eff, slot_of_pt, cell_active, cell_has_rep, j_tl, n, rank, nprocs) &
    !$omp private(tid, ip, ic, jc, oid, neg_o, kind_id, p0, p1, q0, q1, sa, sb, h, h5, d, val, &
    !$omp         fa_p, gb_p, fb_p, ga_p, both_int)
    tid = omp_thread_num_safe() + 1_i32
    allocate(fa_p(n), gb_p(n), fb_p(n), ga_p(n))
    !$omp do schedule(dynamic, 32)
    do ip = rank + 1_i32, graph%n_same_int, nprocs
      ic = graph%int_ic(ip); jc = graph%int_jc(ip)
      if (.not. cell_active(ic) .or. .not. cell_active(jc)) cycle
      if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle

      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
      h  = quad%cells(ic)%side; h5 = (h * h) * (h * h) * h
      oid = graph%int_oid(ip); kind_id = kern%kind_of_oid(oid)
      both_int = (quad%cells(ic)%state == CELL_STATE_INTERIOR .and. &
                  quad%cells(jc)%state == CELL_STATE_INTERIOR)

      if (both_int) then
        sa = slot_of_pt(p0); sb = slot_of_pt(q0)
        if (sa <= 0_i32 .or. sb <= 0_i32) cycle
        if (kind_id == 0_i32) then
          val = h5 * dot_product(f_eff(p0:p1), matmul(kern%m_self_diff, g_eff(q0:q1)))
          j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + val
        else
          neg_o = kern%neg_oid(oid)
          do d = 1_i32, n
            fa_p(d) = f_eff(p0 + int(kern%perm_src(d, oid) - 1_i32, i64))
            gb_p(d) = g_eff(q0 + int(kern%perm_src(d, oid) - 1_i32, i64))
            fb_p(d) = f_eff(q0 + int(kern%perm_src(d, neg_o) - 1_i32, i64))
            ga_p(d) = g_eff(p0 + int(kern%perm_src(d, neg_o) - 1_i32, i64))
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
      else
        ! Intact tensor-product boundary cube(s): accumulate exact continuous-minus-discrete kernel per node!
        if (kind_id == 0_i32) then
          call accum_cube_pair_multibasin(n, kern%m_self_diff, h5, kern%perm_src(:, oid), &
                                          f_eff(p0:p1), g_eff(q0:q1), &
                                          slot_of_pt(p0:p1), slot_of_pt(q0:q1), j_tl(:, :, tid))
        else
          neg_o = kern%neg_oid(oid)
          select case (kind_id)
          case (1_i32)
            call accum_cube_pair_multibasin(n, kern%m_face_diff, h5, kern%perm_src(:, oid), &
                                            f_eff(p0:p1), g_eff(q0:q1), &
                                            slot_of_pt(p0:p1), slot_of_pt(q0:q1), j_tl(:, :, tid))
            call accum_cube_pair_multibasin(n, kern%m_face_diff, h5, kern%perm_src(:, neg_o), &
                                            f_eff(q0:q1), g_eff(p0:p1), &
                                            slot_of_pt(q0:q1), slot_of_pt(p0:p1), j_tl(:, :, tid))
          case (2_i32)
            call accum_cube_pair_multibasin(n, kern%m_edge_diff, h5, kern%perm_src(:, oid), &
                                            f_eff(p0:p1), g_eff(q0:q1), &
                                            slot_of_pt(p0:p1), slot_of_pt(q0:q1), j_tl(:, :, tid))
            call accum_cube_pair_multibasin(n, kern%m_edge_diff, h5, kern%perm_src(:, neg_o), &
                                            f_eff(q0:q1), g_eff(p0:p1), &
                                            slot_of_pt(q0:q1), slot_of_pt(p0:p1), j_tl(:, :, tid))
          case default
            call accum_cube_pair_multibasin(n, kern%m_vert_diff, h5, kern%perm_src(:, oid), &
                                            f_eff(p0:p1), g_eff(q0:q1), &
                                            slot_of_pt(p0:p1), slot_of_pt(q0:q1), j_tl(:, :, tid))
            call accum_cube_pair_multibasin(n, kern%m_vert_diff, h5, kern%perm_src(:, neg_o), &
                                            f_eff(q0:q1), g_eff(p0:p1), &
                                            slot_of_pt(q0:q1), slot_of_pt(p0:p1), j_tl(:, :, tid))
          end select
        end if
      end if
    end do
    !$omp end do
    deallocate(fa_p, gb_p, fb_p, ga_p)
    !$omp end parallel

    !$omp parallel default(none) &
    !$omp shared(kern, graph, quad, f_vals, g_vals, f_eff, g_eff, slot_of_pt, cell_active, cell_has_rep, j_tl, rank, nprocs) &
    !$omp private(tid, ip, ic, jc, p0, p1, q0, q1, i, sa, sb, wi, val, ib, ie, b0, b1, e0, e1, n_ext, b_ctr, b_rad, bt, n_b)
    tid = omp_thread_num_safe() + 1_i32
    !$omp do schedule(dynamic, 4)
    do ip = rank + 1_i32, graph%n_nonint_self, nprocs
      ic = graph%nonint_cells(ip)
      if (.not. cell_active(ic) .or. .not. cell_has_rep(ic)) cycle
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
        n_b = int(p1 - p0 + 1_i64, i32)
        bt  = beta_tier_from_npts(n_b)
        if (bt >= 1_i32 .and. bt <= BETA_N_TIERS) then
          if (kern%beta_kerns(bt)%ready) then
            sa = slot_of_pt(p0)
            if (sa > 0_i32) then
              val = beta_sphere_self_coulomb_diff(kern%beta_kerns(bt), 0.5_dp * quad%cells(ic)%side, &
                                                  quad%x(:, p0:p1), quad%w(p0:p1), &
                                                  f_vals(p0:p1), g_vals(p0:p1))
              j_tl(sa, sa, tid) = j_tl(sa, sa, tid) + val
            end if
            cycle
          end if
        end if
      end if
      do i = p0, p1
        sa = slot_of_pt(i)
        if (sa <= 0_i32) cycle
        wi = quad%w(i)
        j_tl(sa, sa, tid) = j_tl(sa, sa, tid) + &
          UNIT_CUBE_COULOMB_CONST * (wi**(5.0_dp / 3.0_dp)) * f_vals(i) * g_vals(i)
      end do
      if (quad%cells(ic)%cell_kind == CELL_KIND_CUBE_EXCISED) then
        call accum_excised_pair_diff_single(quad, ic, ic, f_vals, g_vals, slot_of_pt, j_tl(:, :, tid))
      end if
    end do
    !$omp end do

    ! Exact cross-level interior cubes + beta-sphere <-> touching cell multipole near-field + excised close pairs
    !$omp do schedule(dynamic, 4)
    do ip = rank + 1_i32, graph%n_gen_pairs, nprocs
      ic = graph%gen_ic(ip); jc = graph%gen_jc(ip)
      if (ic == jc .or. .not. cell_active(ic) .or. .not. cell_active(jc)) cycle
      if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle

      if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE .neqv. &
          quad%cells(jc)%cell_kind == CELL_KIND_BETA_SPHERE) then
        if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
          ib = ic; ie = jc
        else
          ib = jc; ie = ic
        end if
        b0 = quad%cell_offsets(ib); b1 = quad%cell_offsets(ib + 1_i32) - 1_i64
        e0 = quad%cell_offsets(ie); e1 = quad%cell_offsets(ie + 1_i32) - 1_i64
        n_b   = int(b1 - b0 + 1_i64, i32)
        bt    = beta_tier_from_npts(n_b)
        n_ext = int(e1 - e0 + 1_i64, i32)
        if (bt >= 1_i32 .and. bt <= BETA_N_TIERS .and. n_ext > 0_i32) then
          if (kern%beta_kerns(bt)%ready) then
            sa = slot_of_pt(b0)
            if (sa > 0_i32) then
              b_ctr = 0.5_dp * (quad%cells(ib)%xmin + quad%cells(ib)%xmax)
              b_rad = 0.5_dp * quad%cells(ib)%side
              call beta_sphere_ext_coulomb_diff_mat(kern%beta_kerns(bt), b_ctr, b_rad, &
                                                    quad%x(:, b0:b1), quad%w(b0:b1), &
                                                    f_vals(b0:b1), g_vals(b0:b1), &
                                                    n_ext, quad%x(:, e0:e1), quad%w(e0:e1), &
                                                    f_vals(e0:e1), g_vals(e0:e1), &
                                                    slot_of_pt(e0:e1), sa, j_tl(:, :, tid))
            end if
          end if
        end if
        cycle
      end if

      if (quad%cells(ic)%cell_kind == CELL_KIND_CUBE_EXCISED .or. &
          quad%cells(jc)%cell_kind == CELL_KIND_CUBE_EXCISED) then
        call accum_excised_pair_diff_single(quad, ic, jc, f_vals, g_vals, slot_of_pt, j_tl(:, :, tid))
        cycle
      end if

      if (quad%cells(ic)%cell_kind /= CELL_KIND_CUBE .or. quad%cells(jc)%cell_kind /= CELL_KIND_CUBE) cycle
      if (quad%cells(ic)%state /= CELL_STATE_INTERIOR .or. quad%cells(jc)%state /= CELL_STATE_INTERIOR) cycle
      if (quad%cells(ic)%level == quad%cells(jc)%level) cycle
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
      if (int(p1 - p0 + 1_i64, i32) /= kern%npts .or. int(q1 - q0 + 1_i64, i32) /= kern%npts) cycle
      sa = slot_of_pt(p0); sb = slot_of_pt(q0)
      if (sa <= 0_i32 .or. sb <= 0_i32) cycle

      call eval_cross_level_diff_both(kern, quad, ic, jc, f_eff(p0:p1), g_eff(q0:q1), &
                                      f_eff(q0:q1), g_eff(p0:p1), val, wi)
      j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + val
      j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + wi
    end do
    !$omp end do
    !$omp end parallel

    do tid = 1_i32, nt
      j_diff = j_diff + j_tl(:, :, tid)
    end do
    deallocate(j_tl, f_eff, g_eff, cell_has_rep)
  end subroutine eval_nearfield_diff_single

  ! Batched fused (continuous - discrete) near-field correction for K symmetric pair densities:
  ! Exploits symmetry I(ic, jc; p_k, p_k) == I(jc, ic; p_k, p_k) to halve DGEMM work!
  subroutine eval_nearfield_diff_batch(kern, graph, quad, n_pairs, pair_vals, pair_w, &
                                       cell_active_mask, slot_of_pt, nb, out_mat, src_basin_mask)
    type(nearfield_kernel_t), intent(in)    :: kern
    type(nearfield_graph_t),  intent(in)    :: graph
    type(quadrature_t),       intent(in)    :: quad
    integer(i32),             intent(in)    :: n_pairs, nb
    real(dp),                 intent(in)    :: pair_vals(quad%nq, n_pairs), pair_w(n_pairs)
    logical,                  intent(in)    :: cell_active_mask(quad%ncells, n_pairs)
    integer(i32),             intent(in)    :: slot_of_pt(:)
    real(dp),                 intent(inout) :: out_mat(nb, nb)
    logical,                  intent(in), optional :: src_basin_mask(:)

    integer(i32) :: nt, tid, ip, ic, jc, oid, kind_id, sa, sb, n, d, k, k_act, ib, ie, n_ext, bt, n_b
    integer(i64) :: p0, p1, q0, q1, i, b0, b1, e0, e1
    real(dp) :: h, h5, acc, wi, term, term1, term2, d12, d21, b_ctr(3), b_rad
    real(dp), allocatable :: j_tl(:,:,:), f_mat(:,:), g_mat(:,:), h_mat(:,:), w_act(:)
    real(dp), allocatable :: fb_mat(:,:), fe_mat(:,:), fa_c(:), gb_c(:)
    integer(i32), allocatable :: k_list(:)
    logical,      allocatable :: cell_has_rep(:)
    logical :: both_int, has_pou

    if (n_pairs <= 0_i32 .or. nb <= 0_i32) return
    n  = kern%npts
    nt = max(1_i32, omp_max_threads_safe())
    has_pou = allocated(quad%pou_w)
    allocate(j_tl(nb, nb, nt), cell_has_rep(quad%ncells))
    call symmetry_build_cell_rep_mask(quad%ncells, quad%cell_offsets, slot_of_pt, nb, &
                                      cell_has_rep, src_basin_mask)
    j_tl = 0.0_dp

    !$omp parallel default(none) &
    !$omp shared(kern, graph, quad, n_pairs, pair_vals, pair_w, cell_active_mask, cell_has_rep, slot_of_pt, j_tl, n, has_pou) &
    !$omp private(tid, ip, ic, jc, oid, kind_id, p0, p1, q0, q1, sa, sb, h, h5, d, k, k_act, &
    !$omp         acc, f_mat, g_mat, h_mat, w_act, k_list, both_int)
    tid = omp_thread_num_safe() + 1_i32
    allocate(f_mat(n, n_pairs), g_mat(n, n_pairs), h_mat(n, n_pairs), w_act(n_pairs), k_list(n_pairs))

    !$omp do schedule(dynamic, 32)
    do ip = 1_i32, graph%n_same_int
      ic = graph%int_ic(ip); jc = graph%int_jc(ip)
      if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle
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
      h  = quad%cells(ic)%side; h5 = (h * h) * (h * h) * h
      oid = graph%int_oid(ip); kind_id = kern%kind_of_oid(oid)
      both_int = (quad%cells(ic)%state == CELL_STATE_INTERIOR .and. &
                  quad%cells(jc)%state == CELL_STATE_INTERIOR)

      if (both_int) then
        sa = slot_of_pt(p0); sb = slot_of_pt(q0)
        if (sa <= 0_i32 .or. sb <= 0_i32) cycle
        if (kind_id == 0_i32) then
          do k = 1_i32, k_act
            if (has_pou) then
              f_mat(1:n, k) = pair_vals(p0:p1, k_list(k)) * quad%pou_w(p0:p1)
            else
              f_mat(1:n, k) = pair_vals(p0:p1, k_list(k))
            end if
          end do
          call dgemm('N', 'N', int(n), int(k_act), int(n), 1.0_dp, &
                     kern%m_self_diff, int(n), f_mat, int(n), 0.0_dp, h_mat, int(n))
          acc = 0.0_dp
          do k = 1_i32, k_act
            acc = acc + w_act(k) * dot_product(f_mat(1:n, k), h_mat(1:n, k))
          end do
          j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + h5 * acc
        else
          do k = 1_i32, k_act
            if (has_pou) then
              do d = 1_i32, n
                f_mat(d, k) = pair_vals(p0 + int(kern%perm_src(d, oid) - 1_i32, i64), k_list(k)) * &
                              quad%pou_w(p0 + int(kern%perm_src(d, oid) - 1_i32, i64))
                g_mat(d, k) = pair_vals(q0 + int(kern%perm_src(d, oid) - 1_i32, i64), k_list(k)) * &
                              quad%pou_w(q0 + int(kern%perm_src(d, oid) - 1_i32, i64))
              end do
            else
              do d = 1_i32, n
                f_mat(d, k) = pair_vals(p0 + int(kern%perm_src(d, oid) - 1_i32, i64), k_list(k))
                g_mat(d, k) = pair_vals(q0 + int(kern%perm_src(d, oid) - 1_i32, i64), k_list(k))
              end do
            end if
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
          j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + h5 * acc
          j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + h5 * acc
        end if
      else
        if (kind_id == 0_i32) then
          do k = 1_i32, k_act
            if (has_pou) then
              f_mat(1:n, k) = pair_vals(p0:p1, k_list(k)) * quad%pou_w(p0:p1)
            else
              f_mat(1:n, k) = pair_vals(p0:p1, k_list(k))
            end if
          end do
          call accum_cube_pair_multibasin_batch(n, kern%m_self_diff, h5, kern%perm_src(:, oid), &
                                                k_act, f_mat(:, 1:k_act), f_mat(:, 1:k_act), &
                                                w_act(1:k_act), slot_of_pt(p0:p1), slot_of_pt(q0:q1), &
                                                .true., j_tl(:, :, tid))
        else
          do k = 1_i32, k_act
            if (has_pou) then
              do d = 1_i32, n
                f_mat(d, k) = pair_vals(p0 + int(kern%perm_src(d, oid) - 1_i32, i64), k_list(k)) * &
                              quad%pou_w(p0 + int(kern%perm_src(d, oid) - 1_i32, i64))
                g_mat(d, k) = pair_vals(q0 + int(kern%perm_src(d, oid) - 1_i32, i64), k_list(k)) * &
                              quad%pou_w(q0 + int(kern%perm_src(d, oid) - 1_i32, i64))
              end do
            else
              do d = 1_i32, n
                f_mat(d, k) = pair_vals(p0 + int(kern%perm_src(d, oid) - 1_i32, i64), k_list(k))
                g_mat(d, k) = pair_vals(q0 + int(kern%perm_src(d, oid) - 1_i32, i64), k_list(k))
              end do
            end if
          end do
          select case (kind_id)
          case (1_i32)
            call accum_cube_pair_multibasin_batch(n, kern%m_face_diff, h5, kern%perm_src(:, oid), &
                                                  k_act, f_mat(:, 1:k_act), g_mat(:, 1:k_act), &
                                                  w_act(1:k_act), slot_of_pt(p0:p1), slot_of_pt(q0:q1), &
                                                  .false., j_tl(:, :, tid))
          case (2_i32)
            call accum_cube_pair_multibasin_batch(n, kern%m_edge_diff, h5, kern%perm_src(:, oid), &
                                                  k_act, f_mat(:, 1:k_act), g_mat(:, 1:k_act), &
                                                  w_act(1:k_act), slot_of_pt(p0:p1), slot_of_pt(q0:q1), &
                                                  .false., j_tl(:, :, tid))
          case default
            call accum_cube_pair_multibasin_batch(n, kern%m_vert_diff, h5, kern%perm_src(:, oid), &
                                                  k_act, f_mat(:, 1:k_act), g_mat(:, 1:k_act), &
                                                  w_act(1:k_act), slot_of_pt(p0:p1), slot_of_pt(q0:q1), &
                                                  .false., j_tl(:, :, tid))
          end select
        end if
      end if
    end do
    !$omp end do
    deallocate(f_mat, g_mat, h_mat, w_act, k_list)
    !$omp end parallel

    !$omp parallel default(none) &
    !$omp shared(kern, graph, quad, n_pairs, pair_vals, pair_w, cell_active_mask, cell_has_rep, slot_of_pt, j_tl, has_pou, n) &
    !$omp private(tid, ip, ic, jc, p0, p1, q0, q1, i, sa, sb, wi, k, k_act, term, term1, term2, d12, d21, &
    !$omp         ib, ie, b0, b1, e0, e1, n_ext, b_ctr, b_rad, fb_mat, fe_mat, w_act, k_list, fa_c, gb_c, bt, n_b)
    tid = omp_thread_num_safe() + 1_i32
    allocate(w_act(n_pairs), k_list(n_pairs), fa_c(n), gb_c(n))
    !$omp do schedule(dynamic, 4)
    do ip = 1_i32, graph%n_nonint_self
      ic = graph%nonint_cells(ip)
      if (.not. cell_has_rep(ic)) cycle
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
        n_b = int(p1 - p0 + 1_i64, i32)
        bt  = beta_tier_from_npts(n_b)
        if (bt >= 1_i32 .and. bt <= BETA_N_TIERS) then
          if (kern%beta_kerns(bt)%ready) then
            sa = slot_of_pt(p0)
            if (sa > 0_i32) then
              k_act = 0_i32
              do k = 1_i32, n_pairs
                if (cell_active_mask(ic, k)) then
                  k_act = k_act + 1_i32; k_list(k_act) = k; w_act(k_act) = pair_w(k)
                end if
              end do
              if (k_act > 0_i32) then
                allocate(fb_mat(n_b, k_act))
                do k = 1_i32, k_act
                  fb_mat(:, k) = pair_vals(p0:p1, k_list(k))
                end do
                term = beta_sphere_self_coulomb_diff_batch(kern%beta_kerns(bt), 0.5_dp * quad%cells(ic)%side, &
                                                           quad%x(:, p0:p1), quad%w(p0:p1), &
                                                           k_act, fb_mat, w_act(1:k_act))
                j_tl(sa, sa, tid) = j_tl(sa, sa, tid) + term
                deallocate(fb_mat)
              end if
            end if
            cycle
          end if
        end if
      end if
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
      if (quad%cells(ic)%cell_kind == CELL_KIND_CUBE_EXCISED) then
        k_act = 0_i32
        do k = 1_i32, n_pairs
          if (cell_active_mask(ic, k)) then
            k_act = k_act + 1_i32; k_list(k_act) = k; w_act(k_act) = pair_w(k)
          end if
        end do
        if (k_act > 0_i32) then
          call accum_excised_pair_diff_batch(quad, ic, ic, n_pairs, pair_vals, k_act, &
                                             k_list(1:k_act), w_act(1:k_act), slot_of_pt, j_tl(:, :, tid))
        end if
      end if
    end do
    !$omp end do

    ! Exact cross-level interior cubes + beta-sphere <-> touching cell multipole near-field + excised close pairs
    !$omp do schedule(dynamic, 4)
    do ip = 1_i32, graph%n_gen_pairs
      ic = graph%gen_ic(ip); jc = graph%gen_jc(ip)
      if (ic == jc) cycle
      if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle

      if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE .neqv. &
          quad%cells(jc)%cell_kind == CELL_KIND_BETA_SPHERE) then
        if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
          ib = ic; ie = jc
        else
          ib = jc; ie = ic
        end if
        b0 = quad%cell_offsets(ib); b1 = quad%cell_offsets(ib + 1_i32) - 1_i64
        e0 = quad%cell_offsets(ie); e1 = quad%cell_offsets(ie + 1_i32) - 1_i64
        n_b   = int(b1 - b0 + 1_i64, i32)
        bt    = beta_tier_from_npts(n_b)
        n_ext = int(e1 - e0 + 1_i64, i32)
        if (bt >= 1_i32 .and. bt <= BETA_N_TIERS .and. n_ext > 0_i32) then
          if (kern%beta_kerns(bt)%ready) then
            sa = slot_of_pt(b0)
            if (sa > 0_i32) then
              k_act = 0_i32
              do k = 1_i32, n_pairs
                if (cell_active_mask(ib, k) .and. cell_active_mask(ie, k)) then
                  k_act = k_act + 1_i32; k_list(k_act) = k; w_act(k_act) = pair_w(k)
                end if
              end do
              if (k_act > 0_i32) then
                b_ctr = 0.5_dp * (quad%cells(ib)%xmin + quad%cells(ib)%xmax)
                b_rad = 0.5_dp * quad%cells(ib)%side
                allocate(fb_mat(n_b, k_act), fe_mat(n_ext, k_act))
                do k = 1_i32, k_act
                  fb_mat(:, k) = pair_vals(b0:b1, k_list(k))
                  fe_mat(:, k) = pair_vals(e0:e1, k_list(k))
                end do
                call beta_sphere_ext_coulomb_diff_batch(kern%beta_kerns(bt), b_ctr, b_rad, &
                                                        quad%x(:, b0:b1), quad%w(b0:b1), &
                                                        n_ext, quad%x(:, e0:e1), quad%w(e0:e1), &
                                                        slot_of_pt(e0:e1), sa, k_act, &
                                                        fb_mat, fe_mat, w_act(1:k_act), j_tl(:, :, tid))
                deallocate(fb_mat, fe_mat)
              end if
            end if
          end if
        end if
        cycle
      end if

      if (quad%cells(ic)%cell_kind == CELL_KIND_CUBE_EXCISED .or. &
          quad%cells(jc)%cell_kind == CELL_KIND_CUBE_EXCISED) then
        k_act = 0_i32
        do k = 1_i32, n_pairs
          if (cell_active_mask(ic, k) .and. cell_active_mask(jc, k)) then
            k_act = k_act + 1_i32; k_list(k_act) = k; w_act(k_act) = pair_w(k)
          end if
        end do
        if (k_act > 0_i32) then
          call accum_excised_pair_diff_batch(quad, ic, jc, n_pairs, pair_vals, k_act, &
                                             k_list(1:k_act), w_act(1:k_act), slot_of_pt, j_tl(:, :, tid))
        end if
        cycle
      end if

      if (quad%cells(ic)%cell_kind /= CELL_KIND_CUBE .or. quad%cells(jc)%cell_kind /= CELL_KIND_CUBE) cycle
      if (quad%cells(ic)%state /= CELL_STATE_INTERIOR .or. quad%cells(jc)%state /= CELL_STATE_INTERIOR) cycle
      if (quad%cells(ic)%level == quad%cells(jc)%level) cycle
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
      if (int(p1 - p0 + 1_i64, i32) /= kern%npts .or. int(q1 - q0 + 1_i64, i32) /= kern%npts) cycle
      sa = slot_of_pt(p0); sb = slot_of_pt(q0)
      if (sa <= 0_i32 .or. sb <= 0_i32) cycle

      term1 = 0.0_dp; term2 = 0.0_dp
      do k = 1_i32, n_pairs
        if (cell_active_mask(ic, k) .and. cell_active_mask(jc, k)) then
          if (has_pou) then
            fa_c = pair_vals(p0:p1, k) * quad%pou_w(p0:p1)
            gb_c = pair_vals(q0:q1, k) * quad%pou_w(q0:q1)
          else
            fa_c = pair_vals(p0:p1, k)
            gb_c = pair_vals(q0:q1, k)
          end if
          call eval_cross_level_diff_both(kern, quad, ic, jc, fa_c, gb_c, gb_c, fa_c, d12, d21)
          term1 = term1 + pair_w(k) * d12
          term2 = term2 + pair_w(k) * d21
        end if
      end do
      j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + term1
      j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + term2
    end do
    !$omp end do
    deallocate(w_act, k_list, fa_c, gb_c)
    !$omp end parallel

    do tid = 1_i32, nt
      out_mat = out_mat + j_tl(:, :, tid)
    end do
    deallocate(j_tl, cell_has_rep)
  end subroutine eval_nearfield_diff_batch

  ! Smooth Gaussian-subcell erf regularization for close pairs in Algoim cut-cells (CELL_KIND_CUBE_EXCISED):
  ! prevents 1/r overshoot across close cross-interface nodes while matching Robbins constant at r -> 0
  ! and reverting to exact 1/r for r >= 4.5 * s_ij.
  pure subroutine accum_excised_pair_diff_single(quad, ic, jc, f_vals, g_vals, slot_of_pt, j_mat)
    type(quadrature_t), intent(in)    :: quad
    integer(i32),       intent(in)    :: ic, jc
    real(dp),           intent(in)    :: f_vals(:), g_vals(:)
    integer(i32),       intent(in)    :: slot_of_pt(:)
    real(dp),           intent(inout) :: j_mat(:,:)

    integer(i64) :: p0, p1, q0, q1, i, j, j_start
    integer(i32) :: sa, sb
    real(dp) :: wi, wj, sig_i2, sig_j2, s_ij, dx, dy, dz, r, corr

    p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
    q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64

    do i = p0, p1
      sa = slot_of_pt(i)
      if (sa <= 0_i32) cycle
      wi = quad%w(i)
      if (wi <= 0.0_dp) cycle
      sig_i2 = (EXCISED_SIGMA_COEF * (wi**(1.0_dp / 3.0_dp)))**2
      j_start = merge(i + 1_i64, q0, ic == jc)
      do j = j_start, q1
        sb = slot_of_pt(j)
        if (sb <= 0_i32) cycle
        wj = quad%w(j)
        if (wj <= 0.0_dp) cycle
        dx = quad%x(1, i) - quad%x(1, j)
        dy = quad%x(2, i) - quad%x(2, j)
        dz = quad%x(3, i) - quad%x(3, j)
        r  = sqrt(dx*dx + dy*dy + dz*dz)
        if (r <= DIST_ZERO_TOL) cycle
        sig_j2 = (EXCISED_SIGMA_COEF * (wj**(1.0_dp / 3.0_dp)))**2
        s_ij   = sqrt(2.0_dp * (sig_i2 + sig_j2))
        if (r < EXCISED_ERF_CUTOFF * s_ij) then
          corr = -erfc(r / s_ij) / r
          j_mat(sa, sb) = j_mat(sa, sb) + (wi * f_vals(i)) * (wj * g_vals(j)) * corr
          j_mat(sb, sa) = j_mat(sb, sa) + (wj * f_vals(j)) * (wi * g_vals(i)) * corr
        end if
      end do
    end do
  end subroutine accum_excised_pair_diff_single

  pure subroutine accum_excised_pair_diff_batch(quad, ic, jc, n_pairs, pair_vals, k_act, k_list, &
                                                w_act, slot_of_pt, j_mat)
    type(quadrature_t), intent(in)    :: quad
    integer(i32),       intent(in)    :: ic, jc, n_pairs, k_act, k_list(k_act)
    real(dp),           intent(in)    :: pair_vals(quad%nq, n_pairs), w_act(k_act)
    integer(i32),       intent(in)    :: slot_of_pt(:)
    real(dp),           intent(inout) :: j_mat(:,:)

    integer(i64) :: p0, p1, q0, q1, i, j, j_start
    integer(i32) :: sa, sb, k, kk
    real(dp) :: wi, wj, sig_i2, sig_j2, s_ij, dx, dy, dz, r, corr, acc

    p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
    q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64

    do i = p0, p1
      sa = slot_of_pt(i)
      if (sa <= 0_i32) cycle
      wi = quad%w(i)
      if (wi <= 0.0_dp) cycle
      sig_i2 = (EXCISED_SIGMA_COEF * (wi**(1.0_dp / 3.0_dp)))**2
      j_start = merge(i + 1_i64, q0, ic == jc)
      do j = j_start, q1
        sb = slot_of_pt(j)
        if (sb <= 0_i32) cycle
        wj = quad%w(j)
        if (wj <= 0.0_dp) cycle
        dx = quad%x(1, i) - quad%x(1, j)
        dy = quad%x(2, i) - quad%x(2, j)
        dz = quad%x(3, i) - quad%x(3, j)
        r  = sqrt(dx*dx + dy*dy + dz*dz)
        if (r <= DIST_ZERO_TOL) cycle
        sig_j2 = (EXCISED_SIGMA_COEF * (wj**(1.0_dp / 3.0_dp)))**2
        s_ij   = sqrt(2.0_dp * (sig_i2 + sig_j2))
        if (r < EXCISED_ERF_CUTOFF * s_ij) then
          corr = -(wi * wj) * erfc(r / s_ij) / r
          acc  = 0.0_dp
          do k = 1_i32, k_act
            kk  = k_list(k)
            acc = acc + w_act(k) * pair_vals(i, kk) * pair_vals(j, kk)
          end do
          j_mat(sa, sb) = j_mat(sa, sb) + corr * acc
          j_mat(sb, sa) = j_mat(sb, sa) + corr * acc
        end if
      end do
    end do
  end subroutine accum_excised_pair_diff_batch

  ! Pure continuous erf-regularized interaction for Algoim cut-cell pairs (used by cell_fmm & direct)
  subroutine eval_excised_pair_cont_single(quad, ic, jc, f_vals, g_vals, slot_of_pt, j_mat)
    type(quadrature_t), intent(in)    :: quad
    integer(i32),       intent(in)    :: ic, jc
    real(dp),           intent(in)    :: f_vals(:), g_vals(:)
    integer(i32),       intent(in)    :: slot_of_pt(:)
    real(dp),           intent(inout) :: j_mat(:,:)
    call eval_discrete_pair_impl(quad, ic, jc, f_vals, g_vals, slot_of_pt, .true., j_mat)
  end subroutine eval_excised_pair_cont_single

  subroutine eval_excised_pair_cont_batch(quad, ic, jc, n_pairs, pair_vals, k_act, k_list, &
                                          w_act, slot_of_pt, j_mat)
    type(quadrature_t), intent(in)    :: quad
    integer(i32),       intent(in)    :: ic, jc, n_pairs, k_act, k_list(k_act)
    real(dp),           intent(in)    :: pair_vals(quad%nq, n_pairs), w_act(k_act)
    integer(i32),       intent(in)    :: slot_of_pt(:)
    real(dp),           intent(inout) :: j_mat(:,:)

    integer(i64) :: p0, p1, q0, q1, i, j, j_start
    integer(i32) :: sa, sb, k, kk
    real(dp) :: wi, wj, sig_i2, sig_j2, s_ij, dx, dy, dz, r, kern_v, acc
    logical :: reg_close

    p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
    q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
    reg_close = (quad%cells(ic)%cell_kind == CELL_KIND_CUBE_EXCISED .or. &
                 quad%cells(jc)%cell_kind == CELL_KIND_CUBE_EXCISED)

    do i = p0, p1
      sa = slot_of_pt(i)
      if (sa <= 0_i32) cycle
      wi = quad%w(i)
      if (wi <= 0.0_dp) cycle
      if (ic == jc) then
        acc = 0.0_dp
        do k = 1_i32, k_act
          kk  = k_list(k)
          acc = acc + w_act(k) * pair_vals(i, kk) * pair_vals(i, kk)
        end do
        j_mat(sa, sa) = j_mat(sa, sa) + UNIT_CUBE_COULOMB_CONST * (wi**(5.0_dp / 3.0_dp)) * acc
      end if
      sig_i2 = (EXCISED_SIGMA_COEF * (wi**(1.0_dp / 3.0_dp)))**2
      j_start = merge(i + 1_i64, q0, ic == jc)
      do j = j_start, q1
        sb = slot_of_pt(j)
        if (sb <= 0_i32) cycle
        wj = quad%w(j)
        if (wj <= 0.0_dp) cycle
        dx = quad%x(1, i) - quad%x(1, j)
        dy = quad%x(2, i) - quad%x(2, j)
        dz = quad%x(3, i) - quad%x(3, j)
        r  = sqrt(dx*dx + dy*dy + dz*dz)
        if (r <= DIST_ZERO_TOL) cycle
        if (reg_close) then
          sig_j2 = (EXCISED_SIGMA_COEF * (wj**(1.0_dp / 3.0_dp)))**2
          s_ij   = sqrt(2.0_dp * (sig_i2 + sig_j2))
          if (r < EXCISED_ERF_CUTOFF * s_ij) then
            kern_v = (wi * wj) * erf(r / s_ij) / r
          else
            kern_v = (wi * wj) / r
          end if
        else
          kern_v = (wi * wj) / r
        end if
        acc = 0.0_dp
        do k = 1_i32, k_act
          kk  = k_list(k)
          acc = acc + w_act(k) * pair_vals(i, kk) * pair_vals(j, kk)
        end do
        j_mat(sa, sb) = j_mat(sa, sb) + kern_v * acc
        j_mat(sb, sa) = j_mat(sb, sa) + kern_v * acc
      end do
    end do
  end subroutine eval_excised_pair_cont_batch

  subroutine eval_discrete_pair_impl(quad, ic, jc, f_vals, g_vals, slot_of_pt, add_self_diag, j_mat)
    type(quadrature_t), intent(in) :: quad
    integer(i32),       intent(in) :: ic, jc
    real(dp),           intent(in) :: f_vals(:), g_vals(:)
    integer(i32),       intent(in) :: slot_of_pt(:)
    logical,            intent(in) :: add_self_diag
    real(dp),           intent(inout) :: j_mat(:,:)

    integer(i64) :: p0, p1, q0, q1, i, j, j_start
    integer(i32) :: sa, sb
    real(dp) :: dx, dy, dz, r, wi, wj, sig_i2, sig_j2, s_ij, inv_r
    logical :: reg_close

    p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
    q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
    reg_close = add_self_diag .and. (quad%cells(ic)%cell_kind == CELL_KIND_CUBE_EXCISED .or. &
                                     quad%cells(jc)%cell_kind == CELL_KIND_CUBE_EXCISED)

    do i = p0, p1
      sa = slot_of_pt(i)
      if (sa <= 0_i32) cycle
      wi = quad%w(i)
      if (ic == jc .and. add_self_diag) then
        j_mat(sa, sa) = j_mat(sa, sa) + &
          UNIT_CUBE_COULOMB_CONST * (wi**(5.0_dp / 3.0_dp)) * f_vals(i) * g_vals(i)
      end if
      sig_i2 = (EXCISED_SIGMA_COEF * (max(0.0_dp, wi)**(1.0_dp / 3.0_dp)))**2
      j_start = merge(i + 1_i64, q0, ic == jc)
      do j = j_start, q1
        sb = slot_of_pt(j)
        if (sb <= 0_i32) cycle
        dx = quad%x(1, i) - quad%x(1, j)
        dy = quad%x(2, i) - quad%x(2, j)
        dz = quad%x(3, i) - quad%x(3, j)
        r  = sqrt(dx*dx + dy*dy + dz*dz)
        if (r <= DIST_ZERO_TOL) cycle
        wj = quad%w(j)
        if (reg_close .and. wi > 0.0_dp .and. wj > 0.0_dp) then
          sig_j2 = (EXCISED_SIGMA_COEF * (wj**(1.0_dp / 3.0_dp)))**2
          s_ij   = sqrt(2.0_dp * (sig_i2 + sig_j2))
          if (r < EXCISED_ERF_CUTOFF * s_ij) then
            inv_r = erf(r / s_ij) / r
          else
            inv_r = 1.0_dp / r
          end if
        else
          inv_r = 1.0_dp / r
        end if
        j_mat(sa, sb) = j_mat(sa, sb) + (wi * f_vals(i)) * (wj * g_vals(j)) * inv_r
        j_mat(sb, sa) = j_mat(sb, sa) + (wj * f_vals(j)) * (wi * g_vals(i)) * inv_r
      end do
    end do
  end subroutine eval_discrete_pair_impl

  subroutine eval_nearfield_pair(kern, quad, ic, jc, f_vals, g_vals, slot_of_pt, j_mat)
    type(nearfield_kernel_t), intent(in) :: kern
    type(quadrature_t),       intent(in) :: quad
    integer(i32),             intent(in) :: ic, jc
    real(dp),                 intent(in) :: f_vals(:), g_vals(:)
    integer(i32),             intent(in) :: slot_of_pt(:)
    real(dp),                 intent(inout) :: j_mat(:,:)

    integer(i64) :: p0, p1, q0, q1, b0, b1, e0, e1
    integer(i32) :: sa, sb, dx, dy, dz, oid, neg_o, kind_id, n, ib, ie, n_ext, bt, n_b
    real(dp) :: val, val2, h, h5, b_ctr(3), b_rad
    real(dp), allocatable :: fb_eff(:), gb_eff(:), fa_c(:), gb_c(:), fb_c(:), ga_c(:)
    logical :: both_int, has_pou

    p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
    q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
    has_pou = allocated(quad%pou_w)

    ! Beta-sphere self and beta-sphere <-> any other cell via exact tiered Laplace expansion
    if (ic == jc .and. quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
      n_b = int(p1 - p0 + 1_i64, i32)
      bt  = beta_tier_from_npts(n_b)
      if (bt >= 1_i32 .and. bt <= BETA_N_TIERS) then
        if (kern%beta_kerns(bt)%ready) then
          sa = slot_of_pt(p0)
          if (sa > 0_i32) then
            allocate(fb_eff(n_b), gb_eff(n_b))
            if (has_pou) then
              fb_eff = f_vals(p0:p1) * quad%pou_w(p0:p1)
              gb_eff = g_vals(p0:p1) * quad%pou_w(p0:p1)
            else
              fb_eff = f_vals(p0:p1)
              gb_eff = g_vals(p0:p1)
            end if
            j_mat(sa, sa) = j_mat(sa, sa) + beta_sphere_self_coulomb_cont( &
              kern%beta_kerns(bt), 0.5_dp * quad%cells(ic)%side, fb_eff, gb_eff)
            deallocate(fb_eff, gb_eff)
          end if
          return
        end if
      end if
    end if
    if (ic /= jc .and. (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE .or. &
                        quad%cells(jc)%cell_kind == CELL_KIND_BETA_SPHERE)) then
      if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
        ib = ic; ie = jc
      else
        ib = jc; ie = ic
      end if
      b0 = quad%cell_offsets(ib); b1 = quad%cell_offsets(ib + 1_i32) - 1_i64
      e0 = quad%cell_offsets(ie); e1 = quad%cell_offsets(ie + 1_i32) - 1_i64
      n_b   = int(b1 - b0 + 1_i64, i32)
      bt    = beta_tier_from_npts(n_b)
      n_ext = int(e1 - e0 + 1_i64, i32)
      if (bt >= 1_i32 .and. bt <= BETA_N_TIERS .and. n_ext > 0_i32) then
        if (kern%beta_kerns(bt)%ready) then
          sa = slot_of_pt(b0)
          if (sa > 0_i32) then
            b_ctr = 0.5_dp * (quad%cells(ib)%xmin + quad%cells(ib)%xmax)
            b_rad = 0.5_dp * quad%cells(ib)%side
            allocate(fb_eff(n_b), gb_eff(n_b))
            if (has_pou) then
              fb_eff = f_vals(b0:b1) * quad%pou_w(b0:b1)
              gb_eff = g_vals(b0:b1) * quad%pou_w(b0:b1)
            else
              fb_eff = f_vals(b0:b1)
              gb_eff = g_vals(b0:b1)
            end if
            call beta_sphere_ext_coulomb_mat(kern%beta_kerns(bt), b_ctr, b_rad, &
                                             fb_eff, gb_eff, &
                                             n_ext, quad%x(:, e0:e1), quad%w(e0:e1), &
                                             f_vals(e0:e1), g_vals(e0:e1), &
                                             slot_of_pt(e0:e1), sa, j_mat)
            deallocate(fb_eff, gb_eff)
          end if
          return
        end if
      end if
    end if

    if (kern%ready .and. &
        quad%cells(ic)%cell_kind == CELL_KIND_CUBE .and. &
        quad%cells(jc)%cell_kind == CELL_KIND_CUBE .and. &
        int(p1 - p0 + 1_i64, i32) == kern%npts .and. &
        int(q1 - q0 + 1_i64, i32) == kern%npts) then
      both_int = (quad%cells(ic)%state == CELL_STATE_INTERIOR .and. &
                  quad%cells(jc)%state == CELL_STATE_INTERIOR)
      n = kern%npts
      allocate(fa_c(n), gb_c(n), fb_c(n), ga_c(n))
      if (has_pou) then
        fa_c = f_vals(p0:p1) * quad%pou_w(p0:p1)
        ga_c = g_vals(p0:p1) * quad%pou_w(p0:p1)
        fb_c = f_vals(q0:q1) * quad%pou_w(q0:q1)
        gb_c = g_vals(q0:q1) * quad%pou_w(q0:q1)
      else
        fa_c = f_vals(p0:p1); ga_c = g_vals(p0:p1)
        fb_c = f_vals(q0:q1); gb_c = g_vals(q0:q1)
      end if
      if (quad%cells(ic)%level == quad%cells(jc)%level) then
        dx = quad%cells(jc)%ix - quad%cells(ic)%ix
        dy = quad%cells(jc)%iy - quad%cells(ic)%iy
        dz = quad%cells(jc)%iz - quad%cells(ic)%iz
        if (abs(dx) <= 1_i32 .and. abs(dy) <= 1_i32 .and. abs(dz) <= 1_i32) then
          if (both_int) then
            sa = slot_of_pt(p0); sb = slot_of_pt(q0)
            if (sa <= 0_i32 .or. sb <= 0_i32) then
              deallocate(fa_c, gb_c, fb_c, ga_c); return
            end if
            val = eval_canonical_cube_pair(kern, dx, dy, dz, fa_c, gb_c, quad%cells(ic)%side)
            j_mat(sa, sb) = j_mat(sa, sb) + val
            if (ic /= jc) then
              val = eval_canonical_cube_pair(kern, -dx, -dy, -dz, fb_c, ga_c, quad%cells(ic)%side)
              j_mat(sb, sa) = j_mat(sb, sa) + val
            end if
          else
            h  = quad%cells(ic)%side; h5 = (h * h) * (h * h) * h
            oid = offset_to_oid(dx, dy, dz); kind_id = kern%kind_of_oid(oid)
            if (kind_id == 0_i32) then
              call accum_cube_pair_multibasin(n, kern%m_self, h5, kern%perm_src(:, oid), &
                                              fa_c, gb_c, &
                                              slot_of_pt(p0:p1), slot_of_pt(q0:q1), j_mat)
            else
              neg_o = kern%neg_oid(oid)
              select case (kind_id)
              case (1_i32)
                call accum_cube_pair_multibasin(n, kern%m_face, h5, kern%perm_src(:, oid), &
                                                fa_c, gb_c, &
                                                slot_of_pt(p0:p1), slot_of_pt(q0:q1), j_mat)
                call accum_cube_pair_multibasin(n, kern%m_face, h5, kern%perm_src(:, neg_o), &
                                                fb_c, ga_c, &
                                                slot_of_pt(q0:q1), slot_of_pt(p0:p1), j_mat)
              case (2_i32)
                call accum_cube_pair_multibasin(n, kern%m_edge, h5, kern%perm_src(:, oid), &
                                                fa_c, gb_c, &
                                                slot_of_pt(p0:p1), slot_of_pt(q0:q1), j_mat)
                call accum_cube_pair_multibasin(n, kern%m_edge, h5, kern%perm_src(:, neg_o), &
                                                fb_c, ga_c, &
                                                slot_of_pt(q0:q1), slot_of_pt(p0:p1), j_mat)
              case default
                call accum_cube_pair_multibasin(n, kern%m_vert, h5, kern%perm_src(:, oid), &
                                                fa_c, gb_c, &
                                                slot_of_pt(p0:p1), slot_of_pt(q0:q1), j_mat)
                call accum_cube_pair_multibasin(n, kern%m_vert, h5, kern%perm_src(:, neg_o), &
                                                fb_c, ga_c, &
                                                slot_of_pt(q0:q1), slot_of_pt(p0:p1), j_mat)
              end select
            end if
          end if
          deallocate(fa_c, gb_c, fb_c, ga_c)
          return
        end if
      else if (both_int) then
        sa = slot_of_pt(p0); sb = slot_of_pt(q0)
        if (sa <= 0_i32 .or. sb <= 0_i32) then
          deallocate(fa_c, gb_c, fb_c, ga_c); return
        end if
        call eval_cross_level_cont_both(kern, quad, ic, jc, fa_c, gb_c, fb_c, ga_c, val, val2)
        j_mat(sa, sb) = j_mat(sa, sb) + val
        j_mat(sb, sa) = j_mat(sb, sa) + val2
        deallocate(fa_c, gb_c, fb_c, ga_c)
        return
      end if
      deallocate(fa_c, gb_c, fb_c, ga_c)
    end if
    call eval_discrete_pair_impl(quad, ic, jc, f_vals, g_vals, slot_of_pt, .true., j_mat)
  end subroutine eval_nearfield_pair

  pure subroutine eval_cross_level_cont_both(kern, quad, ic, jc, fa, gb, fb, ga, val_ab, val_ba)
    type(nearfield_kernel_t), intent(in)  :: kern
    type(quadrature_t),       intent(in)  :: quad
    integer(i32),             intent(in)  :: ic, jc
    real(dp),                 intent(in)  :: fa(kern%npts), gb(kern%npts), fb(kern%npts), ga(kern%npts)
    real(dp),                 intent(out) :: val_ab, val_ba
    integer(i32) :: p, il, is, idx(3), ax
    real(dp) :: hl, d_rel(3)
    logical :: is_21

    p = kern%order
    is_21 = (abs(quad%cells(ic)%level - quad%cells(jc)%level) == 1_i32)
    if (is_21) then
      if (quad%cells(ic)%level < quad%cells(jc)%level) then
        il = ic; is = jc
      else
        il = jc; is = ic
      end if
      hl    = quad%cells(il)%side
      d_rel = (quad%cells(is)%xmin - quad%cells(il)%xmin) / hl
      do ax = 1_i32, 3_i32
        idx(ax) = nint(2.0_dp * d_rel(ax), i32) + 2_i32
        if (idx(ax) < 1_i32 .or. idx(ax) > 4_i32 .or. &
            abs(2.0_dp * d_rel(ax) - real(idx(ax) - 2_i32, dp)) > 1.0e-6_dp) then
          is_21 = .false.; exit
        end if
      end do
      if (is_21) then
        if (il == ic) then
          call exp_sum_cross21_contract_both(kern%esum, p, kern%k_cross_1d, kern%cross_act, &
                                             idx(1), idx(2), idx(3), hl, &
                                             reshape(fa, [p, p, p]), reshape(gb, [p, p, p]), &
                                             reshape(fb, [p, p, p]), reshape(ga, [p, p, p]), &
                                             val_ab, val_ba)
        else
          call exp_sum_cross21_contract_both(kern%esum, p, kern%k_cross_1d, kern%cross_act, &
                                             idx(1), idx(2), idx(3), hl, &
                                             reshape(fb, [p, p, p]), reshape(ga, [p, p, p]), &
                                             reshape(fa, [p, p, p]), reshape(gb, [p, p, p]), &
                                             val_ba, val_ab)
        end if
        return
      end if
    end if
    val_ab = exp_sum_cube_pair_contract(kern%esum, p, kern%xp, &
                                        quad%cells(ic)%xmin, quad%cells(ic)%side, &
                                        quad%cells(jc)%xmin, quad%cells(jc)%side, &
                                        reshape(fa, [p, p, p]), reshape(gb, [p, p, p]))
    val_ba = exp_sum_cube_pair_contract(kern%esum, p, kern%xp, &
                                        quad%cells(jc)%xmin, quad%cells(jc)%side, &
                                        quad%cells(ic)%xmin, quad%cells(ic)%side, &
                                        reshape(fb, [p, p, p]), reshape(ga, [p, p, p]))
  end subroutine eval_cross_level_cont_both

  pure subroutine eval_cross_level_diff_both(kern, quad, ic, jc, fa, gb, fb, ga, diff_ab, diff_ba)
    type(nearfield_kernel_t), intent(in)  :: kern
    type(quadrature_t),       intent(in)  :: quad
    integer(i32),             intent(in)  :: ic, jc
    real(dp),                 intent(in)  :: fa(kern%npts), gb(kern%npts), fb(kern%npts), ga(kern%npts)
    real(dp),                 intent(out) :: diff_ab, diff_ba
    integer(i64) :: p0, q0, i, j
    integer(i32) :: a, b
    real(dp) :: cont_ab, cont_ba, disc_ab, disc_ba, dx, dy, dz, r, inv_r, wi, wj

    call eval_cross_level_cont_both(kern, quad, ic, jc, fa, gb, fb, ga, cont_ab, cont_ba)
    p0 = quad%cell_offsets(ic); q0 = quad%cell_offsets(jc)
    disc_ab = 0.0_dp; disc_ba = 0.0_dp
    do a = 1_i32, kern%npts
      i  = p0 + int(a - 1_i32, i64)
      wi = (quad%cells(ic)%side**3) * kern%w_cube(a)
      do b = 1_i32, kern%npts
        j  = q0 + int(b - 1_i32, i64)
        dx = quad%x(1, i) - quad%x(1, j)
        dy = quad%x(2, i) - quad%x(2, j)
        dz = quad%x(3, i) - quad%x(3, j)
        r  = sqrt(dx*dx + dy*dy + dz*dz)
        if (r > DIST_ZERO_TOL) then
          wj = (quad%cells(jc)%side**3) * kern%w_cube(b)
          inv_r = (wi * wj) / r
          disc_ab = disc_ab + (fa(a) * gb(b)) * inv_r
          disc_ba = disc_ba + (fb(b) * ga(a)) * inv_r
        end if
      end do
    end do
    diff_ab = cont_ab - disc_ab
    diff_ba = cont_ba - disc_ba
  end subroutine eval_cross_level_diff_both

  subroutine eval_nearfield_discrete_pair(quad, ic, jc, f_vals, g_vals, slot_of_pt, j_disc)
    type(quadrature_t), intent(in) :: quad
    integer(i32),       intent(in) :: ic, jc
    real(dp),           intent(in) :: f_vals(:), g_vals(:)
    integer(i32),       intent(in) :: slot_of_pt(:)
    real(dp),           intent(inout) :: j_disc(:,:)
    call eval_discrete_pair_impl(quad, ic, jc, f_vals, g_vals, slot_of_pt, .false., j_disc)
  end subroutine eval_nearfield_discrete_pair

end module librsbint_nearfield
