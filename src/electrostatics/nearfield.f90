module librsbint_nearfield
  use librsbint_kinds,           only: dp, i32, i64
  use librsbint_errors,          only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_utils,           only: dgemm
  use librsbint_cell,            only: octree_cell_t, CELL_STATE_INTERIOR, CELL_KIND_CUBE, &
                                       CELL_KIND_BETA_SPHERE, CELL_KIND_CUBE_EXCISED
  use librsbint_gauss_rules,     only: gauss_legendre_01
  use librsbint_exp_sum_coulomb, only: exp_sum_1r_t, exp_sum_1r_init, &
                                       exp_sum_build_canonical_cube_matrix, exp_sum_cube_pair_contract, &
                                       exp_sum_init_cross21_tables, exp_sum_cross21_contract_both, &
                                       exp_sum_cross21_contract_batch
  use librsbint_beta_sphere,     only: BETA_N_TIERS, beta_tier_from_npts, &
                                       beta_coulomb_kernel_t, beta_coulomb_kernel_init, &
                                       beta_sphere_self_coulomb_cont, beta_sphere_ext_coulomb_mat
  use librsbint_adaptive,        only: quadrature_t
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
    real(dp), allocatable :: xp(:)
    real(dp), allocatable :: w_cube(:)            ! (npts) unit-cube tensor GL weights
    real(dp), allocatable :: k_cross_1d(:,:,:,:)  ! (order, order, 4, n_terms) for 2:1 cross-level cubes
    logical,  allocatable :: cross_act(:,:)       ! (4, n_terms)
    real(dp), allocatable :: m_self(:,:), m_face(:,:), m_edge(:,:), m_vert(:,:)
    integer(i32), allocatable :: perm_src(:,:)  ! (npts, 27)
    integer(i32) :: kind_of_oid(27) = 0_i32
    integer(i32) :: neg_oid(27)     = 14_i32
  end type nearfield_kernel_t

  public :: nearfield_kernel_init, cells_are_near, offset_to_oid
  public :: eval_canonical_cube_pair, eval_nearfield_pair
  public :: eval_cross_level_cont_both, eval_cross_level_cont_batch
  public :: accum_cube_pair_multibasin, accum_cube_pair_multibasin_batch
  public :: eval_excised_pair_cont_single, eval_excised_pair_cont_batch

contains

  pure integer(i32) function offset_to_oid(dx, dy, dz) result(oid)
    integer(i32), intent(in) :: dx, dy, dz
    oid = (dx + 1_i32) + 3_i32 * (dy + 1_i32) + 9_i32 * (dz + 1_i32) + 1_i32
  end function offset_to_oid

  ! Precompute the 4 canonical cubic near-field continuous Coulomb matrices via Beylkin-Monzon
  ! exponential sums (~1e-12 accuracy on Robbins constant) and 27 neighbor permutation tables.
  subroutine nearfield_kernel_init(order, kern, err)
    integer(i32), intent(in) :: order
    type(nearfield_kernel_t), intent(out) :: kern
    type(error_t), intent(inout) :: err

    integer(i32) :: n, istat
    integer(i32) :: ix, iy, iz, a_idx, dx, dy, dz, oid, k
    integer(i32) :: dvec(3), n_nz, perm(3), sgn(3), p_nz, p_z, old_c(3), new_c(3), src_idx, dst_idx
    real(dp), allocatable :: xp(:), wp(:), w_p(:)

    if (order < 2_i32 .or. order > 6_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "nearfield kernel supports order in [2, 6]")
      return
    end if

    n          = order * order * order
    kern%order = order
    kern%npts  = n
    allocate(kern%xp(order), kern%w_cube(n), &
             kern%m_self(n, n), kern%m_face(n, n), kern%m_edge(n, n), kern%m_vert(n, n), &
             kern%perm_src(n, 27), xp(order), wp(order), w_p(n), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate nearfield kernel matrices")
      return
    end if

    call gauss_legendre_01(order, xp, wp)
    kern%xp = xp
    call exp_sum_1r_init(kern%esum)
    allocate(kern%k_cross_1d(order, order, 4, kern%esum%n_terms), &
             kern%cross_act(4, kern%esum%n_terms))
    call exp_sum_init_cross21_tables(kern%esum, order, xp, kern%k_cross_1d, kern%cross_act)
    do k = 1_i32, BETA_N_TIERS
      call beta_coulomb_kernel_init(kern%beta_kerns(k), tier_in=k)
    end do

    a_idx = 0_i32
    do iz = 1_i32, order
      do iy = 1_i32, order
        do ix = 1_i32, order
          a_idx = a_idx + 1_i32
          w_p(a_idx) = wp(ix) * wp(iy) * wp(iz)
        end do
      end do
    end do
    kern%w_cube = w_p

    ! Exact continuous Self, Face (1,0,0), Edge (1,1,0), Vertex (1,1,1) matrices via 1D exp-sum
    call exp_sum_build_canonical_cube_matrix(kern%esum, order, xp, wp, 0_i32, 0_i32, 0_i32, kern%m_self)
    call exp_sum_build_canonical_cube_matrix(kern%esum, order, xp, wp, 1_i32, 0_i32, 0_i32, kern%m_face)
    call exp_sum_build_canonical_cube_matrix(kern%esum, order, xp, wp, 1_i32, 1_i32, 0_i32, kern%m_edge)
    call exp_sum_build_canonical_cube_matrix(kern%esum, order, xp, wp, 1_i32, 1_i32, 1_i32, kern%m_vert)
    kern%m_self = 0.5_dp * (kern%m_self + transpose(kern%m_self))

    ! Precompute gather permutation table for all 27 offsets in {-1, 0, 1}^3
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

    deallocate(xp, wp, w_p)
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

  subroutine accum_cube_pair_multibasin_batch(n, m_mat, h5, perm, k_act, f_mat, g_mat, w_act, &
                                              slot_a, slot_b, is_self, j_mat)
    integer(i32), intent(in)    :: n, perm(n), k_act, slot_a(n), slot_b(n)
    real(dp),     intent(in)    :: m_mat(n, n), h5, f_mat(n, k_act), g_mat(n, k_act), w_act(k_act)
    logical,      intent(in)    :: is_self
    real(dp),     intent(inout) :: j_mat(:,:)
    integer(i32) :: a, b, k, sa, sb, sa_p(n), sb_p(n)
    real(dp) :: c_ab, fw_mat(n, k_act), c_mat(n, n)

    do a = 1_i32, n
      sa_p(a) = slot_a(perm(a))
      sb_p(a) = slot_b(perm(a))
    end do

    if (k_act >= 4_i32) then
      do k = 1_i32, k_act
        fw_mat(:, k) = w_act(k) * f_mat(:, k)
      end do
      call dgemm('N', 'T', int(n), int(n), int(k_act), h5, &
                 fw_mat, int(n), g_mat, int(n), 0.0_dp, c_mat, int(n))
      do b = 1_i32, n
        sb = sb_p(b)
        if (sb <= 0_i32) cycle
        do a = 1_i32, n
          sa = sa_p(a)
          if (sa <= 0_i32) cycle
          c_ab = m_mat(a, b) * c_mat(a, b)
          j_mat(sa, sb) = j_mat(sa, sb) + c_ab
          if (.not. is_self) j_mat(sb, sa) = j_mat(sb, sa) + c_ab
        end do
      end do
    else
      do b = 1_i32, n
        sb = sb_p(b)
        if (sb <= 0_i32) cycle
        do a = 1_i32, n
          sa = sa_p(a)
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
    end if
  end subroutine accum_cube_pair_multibasin_batch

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

    integer(i64) :: p0, p1, q0, q1, i, j
    integer(i32) :: ni, nj, ai, bj, bj_start, sa, sb, k, kk
    real(dp) :: wi, wj, sig_i2, s_ij, dx, dy, dz, r, kern_v, acc
    logical :: reg_close
    integer(i32), allocatable :: si_a(:), sj_b(:)
    integer(i64), allocatable :: pi_a(:), pj_b(:)
    real(dp),     allocatable :: wi_a(:), wj_b(:), sig_i2_a(:), sig_j2_b(:)
    real(dp),     allocatable :: xi_a(:,:), xj_b(:,:), fi_w(:,:), gj(:,:), c_mat(:,:)

    p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
    q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
    if (p1 < p0 .or. q1 < q0 .or. k_act <= 0_i32) return
    reg_close = (quad%cells(ic)%cell_kind == CELL_KIND_CUBE_EXCISED .or. &
                 quad%cells(jc)%cell_kind == CELL_KIND_CUBE_EXCISED)

    ni = int(p1 - p0 + 1_i64, i32)
    nj = int(q1 - q0 + 1_i64, i32)
    allocate(pi_a(ni), si_a(ni), wi_a(ni), sig_i2_a(ni), xi_a(3, ni), &
             pj_b(nj), sj_b(nj), wj_b(nj), sig_j2_b(nj), xj_b(3, nj))

    ni = 0_i32
    do i = p0, p1
      sa = slot_of_pt(i)
      wi = quad%w(i)
      if (sa <= 0_i32 .or. wi <= 0.0_dp) cycle
      ni = ni + 1_i32
      pi_a(ni)     = i
      si_a(ni)     = sa
      wi_a(ni)     = wi
      xi_a(:, ni)  = quad%x(:, i)
      sig_i2_a(ni) = (EXCISED_SIGMA_COEF * (wi**(1.0_dp / 3.0_dp)))**2
    end do
    if (ni == 0_i32) then
      deallocate(pi_a, si_a, wi_a, sig_i2_a, xi_a, pj_b, sj_b, wj_b, sig_j2_b, xj_b)
      return
    end if

    if (ic == jc) then
      nj = ni
      pj_b(1:nj)     = pi_a(1:ni)
      sj_b(1:nj)     = si_a(1:ni)
      wj_b(1:nj)     = wi_a(1:ni)
      xj_b(:, 1:nj)  = xi_a(:, 1:ni)
      sig_j2_b(1:nj) = sig_i2_a(1:ni)
    else
      nj = 0_i32
      do j = q0, q1
        sb = slot_of_pt(j)
        wj = quad%w(j)
        if (sb <= 0_i32 .or. wj <= 0.0_dp) cycle
        nj = nj + 1_i32
        pj_b(nj)     = j
        sj_b(nj)     = sb
        wj_b(nj)     = wj
        xj_b(:, nj)  = quad%x(:, j)
        sig_j2_b(nj) = (EXCISED_SIGMA_COEF * (wj**(1.0_dp / 3.0_dp)))**2
      end do
      if (nj == 0_i32) then
        deallocate(pi_a, si_a, wi_a, sig_i2_a, xi_a, pj_b, sj_b, wj_b, sig_j2_b, xj_b)
        return
      end if
    end if

    allocate(fi_w(ni, k_act), gj(nj, k_act), c_mat(ni, nj))
    do k = 1_i32, k_act
      kk = k_list(k)
      do ai = 1_i32, ni
        fi_w(ai, k) = w_act(k) * pair_vals(pi_a(ai), kk)
      end do
      if (ic == jc) then
        do ai = 1_i32, ni
          gj(ai, k) = pair_vals(pi_a(ai), kk)
        end do
      else
        do bj = 1_i32, nj
          gj(bj, k) = pair_vals(pj_b(bj), kk)
        end do
      end if
    end do
    call dgemm('N', 'T', int(ni), int(nj), int(k_act), 1.0_dp, &
               fi_w, int(ni), gj, int(nj), 0.0_dp, c_mat, int(ni))

    do ai = 1_i32, ni
      sa     = si_a(ai)
      wi     = wi_a(ai)
      sig_i2 = sig_i2_a(ai)
      if (ic == jc) then
        j_mat(sa, sa) = j_mat(sa, sa) + &
          UNIT_CUBE_COULOMB_CONST * (wi**(5.0_dp / 3.0_dp)) * c_mat(ai, ai)
      end if
      bj_start = merge(ai + 1_i32, 1_i32, ic == jc)
      do bj = bj_start, nj
        dx = xi_a(1, ai) - xj_b(1, bj)
        dy = xi_a(2, ai) - xj_b(2, bj)
        dz = xi_a(3, ai) - xj_b(3, bj)
        r  = sqrt(dx*dx + dy*dy + dz*dz)
        if (r <= DIST_ZERO_TOL) cycle
        wj = wj_b(bj)
        if (reg_close) then
          s_ij = sqrt(2.0_dp * (sig_i2 + sig_j2_b(bj)))
          if (r < EXCISED_ERF_CUTOFF * s_ij) then
            kern_v = (wi * wj) * erf(r / s_ij) / r
          else
            kern_v = (wi * wj) / r
          end if
        else
          kern_v = (wi * wj) / r
        end if
        acc = kern_v * c_mat(ai, bj)
        sb  = sj_b(bj)
        j_mat(sa, sb) = j_mat(sa, sb) + acc
        j_mat(sb, sa) = j_mat(sb, sa) + acc
      end do
    end do

    deallocate(pi_a, si_a, wi_a, sig_i2_a, xi_a, pj_b, sj_b, wj_b, sig_j2_b, xj_b, &
               fi_w, gj, c_mat)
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

  pure subroutine eval_cross_level_cont_batch(kern, quad, ic, jc, k_act, fa, gb, w_act, val)
    type(nearfield_kernel_t), intent(in)  :: kern
    type(quadrature_t),       intent(in)  :: quad
    integer(i32),             intent(in)  :: ic, jc, k_act
    real(dp),                 intent(in)  :: fa(kern%npts, k_act), gb(kern%npts, k_act), w_act(k_act)
    real(dp),                 intent(out) :: val
    integer(i32) :: p, il, is, idx(3), ax, k
    real(dp) :: hl, d_rel(3)
    logical :: is_21

    p     = kern%order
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
          call exp_sum_cross21_contract_batch(kern%esum, p, kern%k_cross_1d, kern%cross_act, &
                                              idx(1), idx(2), idx(3), hl, k_act, &
                                              reshape(fa, [p, p, p, k_act]), &
                                              reshape(gb, [p, p, p, k_act]), w_act, val)
        else
          call exp_sum_cross21_contract_batch(kern%esum, p, kern%k_cross_1d, kern%cross_act, &
                                              idx(1), idx(2), idx(3), hl, k_act, &
                                              reshape(gb, [p, p, p, k_act]), &
                                              reshape(fa, [p, p, p, k_act]), w_act, val)
        end if
        return
      end if
    end if
    val = 0.0_dp
    do k = 1_i32, k_act
      val = val + w_act(k) * exp_sum_cube_pair_contract(kern%esum, p, kern%xp, &
                                                        quad%cells(ic)%xmin, quad%cells(ic)%side, &
                                                        quad%cells(jc)%xmin, quad%cells(jc)%side, &
                                                        reshape(fa(:, k), [p, p, p]), &
                                                        reshape(gb(:, k), [p, p, p]))
    end do
  end subroutine eval_cross_level_cont_batch

end module librsbint_nearfield
