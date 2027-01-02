module librsbint_cell_fmm
  use librsbint_kinds,            only: dp, i32, i64
  use librsbint_errors,           only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_utils,            only: dgemm, build_point_slot_map, grow_i32
  use librsbint_cell,             only: octree_cell_t, CELL_STATE_INTERIOR, CELL_KIND_CUBE, &
                                        CELL_KIND_BETA_SPHERE, CELL_KIND_CUBE_EXCISED
  use librsbint_gauss_rules,      only: gauss_legendre_01
  use librsbint_beta_sphere,      only: BETA_N_TIERS, beta_tier_from_npts, &
                                        beta_prep_potential, beta_prep_potential_batch, &
                                        beta_sphere_self_coulomb_cont, &
                                        beta_sphere_self_coulomb_prepped_batch, &
                                        beta_sphere_ext_coulomb_prepped_single, &
                                        beta_sphere_ext_coulomb_prepped_batch
  use librsbint_adaptive,         only: quadrature_t
  use librsbint_multipole_basins, only: eval_regular_solid_harmonics
  use librsbint_nearfield,        only: nearfield_kernel_t, nearfield_kernel_init, cells_are_near, &
                                        offset_to_oid, eval_cross_level_cont_both, &
                                        eval_cross_level_cont_batch, &
                                        accum_cube_pair_multibasin, accum_cube_pair_multibasin_batch, &
                                        eval_excised_pair_cont_single, eval_excised_pair_cont_batch
  use librsbint_omp_utils,        only: omp_max_threads_safe, omp_thread_num_safe
  use librsbint_mpi_context,      only: mpi_context_t, mpi_allreduce_sum_2d_dp, mpi_allreduce_max_i32
  use librsbint_symmetry,         only: symmetry_build_cell_rep_mask
  use librsbint_timers,           only: perf_counters_t, wall_time_sec
  implicit none
  private

  integer(i32), parameter :: MAX_TREE_DEPTH       = 16_i32
  integer(i32), parameter :: DEFAULT_VEC_BATCH    = 48_i32
  real(dp),     parameter :: DEFAULT_SCREEN_TOL   = 1.0e-16_dp
  real(dp),     parameter :: DIST_ZERO_TOL        = 1.0e-15_dp

  type, public :: cell_fmm_tree_t
    logical      :: ready         = .false.
    integer(i32) :: ncells        = 0_i32
    integer(i32) :: n_nodes       = 0_i32
    integer(i32) :: rule_order    = 0_i32
    integer(i32) :: npts_cube     = 0_i32
    integer(i32) :: lmax          = 8_i32
    integer(i32) :: lsum          = 11_i32
    integer(i32) :: n_lm_pos      = 0_i32
    integer(i32) :: n_lm_full     = 0_i32
    real(dp)     :: theta         = 0.58_dp

    ! Spatial octree hierarchy over quad%cells(1:ncells)
    integer(i32), allocatable :: perm_cells(:)     ! (ncells)
    integer(i32), allocatable :: node_nchild(:)    ! (n_nodes)
    integer(i32), allocatable :: node_child(:,:)   ! (8, n_nodes)
    integer(i32), allocatable :: node_cstart(:)    ! (n_nodes)
    integer(i32), allocatable :: node_cend(:)      ! (n_nodes)
    logical,      allocatable :: node_is_leaf(:)   ! (n_nodes)
    real(dp),     allocatable :: node_ctr(:,:)     ! (3, n_nodes)
    real(dp),     allocatable :: node_rad(:)       ! (n_nodes)
    integer(i32), allocatable :: bfs_order(:)      ! (n_nodes)
    integer(i32), allocatable :: level_off(:)      ! (n_levels + 1) BFS level ranges
    integer(i32)              :: n_levels = 0_i32
    integer(i32), allocatable :: leaf_nodes(:)     ! (n_leaves)
    integer(i32)              :: n_leaves = 0_i32

    ! Per-cell geometry flags
    logical,      allocatable :: cell_is_intact(:) ! (ncells)
    real(dp),     allocatable :: cell_ctr(:,:)     ! (3, ncells)
    real(dp),     allocatable :: cell_rad(:)       ! (ncells)

    ! 6 exact disjoint cell/node interaction lists covering all 1 <= ic <= jc <= ncells
    integer(i32) :: n_far_dir   = 0_i32
    integer(i32) :: n_near_same = 0_i32
    integer(i32) :: n_near_beta = 0_i32
    integer(i32) :: n_near_gen  = 0_i32
    integer(i32) :: n_mid_d2    = 0_i32
    integer(i32) :: n_mid_gen   = 0_i32

    integer(i32), allocatable :: far_off(:)        ! (n_nodes + 1) CSR by target node
    integer(i32), allocatable :: far_src(:)        ! (n_far_dir) source node ids
    integer(i32), allocatable :: near_same_ic(:), near_same_jc(:), near_same_oid(:)
    integer(i32), allocatable :: near_beta_ib(:), near_beta_ie(:)
    integer(i32), allocatable :: near_gen_ic(:),  near_gen_jc(:)
    integer(i32), allocatable :: mid_d2_ic(:), mid_d2_jc(:), mid_d2_kind(:), mid_d2_oid(:)
    integer(i32), allocatable :: mid_gen_ic(:), mid_gen_jc(:)

    ! Precomputed dimensionless unit-cube P2M and 6 canonical distance-2 1/r tables
    complex(dp),  allocatable :: p2m_unit(:,:)     ! (n_lm_pos, npts_cube)
    integer(i32), allocatable :: lm_pos_l(:)       ! (n_lm_pos)
    real(dp),     allocatable :: m_d2_invr(:,:,:)  ! (npts_cube, npts_cube, 6)
    integer(i32), allocatable :: perm_d2(:,:)      ! (npts_cube, 125)
    integer(i32)              :: d2_kind_of_oid(125) = 0_i32

    ! Precomputed O(p^3) Z-axis coaxial rotation M2L tables
    real(dp), allocatable :: scale_pos(:)          ! (n_lm_pos): sqrt((l+m)!(l-m)!)
    real(dp), allocatable :: coax_c(:,:,:)         ! (0:lmax, 0:lmax, 0:lmax)
    real(dp), allocatable :: w_sqrt_binom(:,:)     ! (1:lmax, -lmax:lmax)
    real(dp), allocatable :: w_c0(:,:,:)           ! (1:lmax, 0:lmax, -lmax:lmax)
    real(dp), allocatable :: w_cm(:,:,:)           ! (1:lmax, 0:lmax, -lmax:lmax)
    real(dp), allocatable :: w_cp(:,:,:)           ! (1:lmax, 0:lmax, -lmax:lmax)
  end type cell_fmm_tree_t

  type :: beta_prep_cache_t
    integer(i32) :: tier = 0_i32
    real(dp), allocatable :: flm(:,:,:), pref_in(:,:,:), suff_out(:,:,:), mom(:,:)
    real(dp), allocatable :: flm_g(:,:), pref_in_g(:,:), suff_out_g(:,:), mom_g(:)
  end type beta_prep_cache_t

  public :: cell_fmm_tree_build, cell_fmm_tree_destroy
  public :: compute_cell_fmm_coulomb_matrix, compute_cell_fmm_pair_batch_coulomb

contains

  pure integer(i32) function flat_pos(l, m) result(idx)
    integer(i32), intent(in) :: l, m
    idx = (l * (l + 1_i32)) / 2_i32 + m + 1_i32
  end function flat_pos

  pure integer(i32) function flat_full(l, m) result(idx)
    integer(i32), intent(in) :: l, m
    idx = l * l + l + m + 1_i32
  end function flat_full

  pure integer(i32) function offset_d2_to_oid(dx, dy, dz) result(oid)
    integer(i32), intent(in) :: dx, dy, dz
    oid = (dx + 2_i32) + 5_i32 * (dy + 2_i32) + 25_i32 * (dz + 2_i32) + 1_i32
  end function offset_d2_to_oid

  subroutine init_coaxial_m2l_tables(lmax, lsum, scale_pos, coax_c, w_sqrt_binom, w_c0, w_cm, w_cp)
    integer(i32), intent(in) :: lmax, lsum
    real(dp), allocatable, intent(out) :: scale_pos(:), coax_c(:,:,:)
    real(dp), allocatable, intent(out) :: w_sqrt_binom(:,:), w_c0(:,:,:), w_cm(:,:,:), w_cp(:,:,:)

    integer(i32) :: n_pos, max_f, i, l, m, j, k, idx
    real(dp) :: sgn, denom, num_c
    real(dp), allocatable :: fact(:), sfact(:)

    n_pos = (lmax + 1_i32) * (lmax + 2_i32) / 2_i32
    max_f = max(2_i32 * lmax, lsum)
    allocate(fact(0:max_f), sfact(0:max_f), &
             scale_pos(n_pos), coax_c(0:lmax, 0:lmax, 0:lmax), &
             w_sqrt_binom(1:lmax, -lmax:lmax), &
             w_c0(1:lmax, 0:lmax, -lmax:lmax), &
             w_cm(1:lmax, 0:lmax, -lmax:lmax), &
             w_cp(1:lmax, 0:lmax, -lmax:lmax))

    fact(0) = 1.0_dp
    do i = 1_i32, max_f
      fact(i) = fact(i - 1_i32) * real(i, dp)
    end do
    sfact = sqrt(fact)

    idx = 0_i32
    do l = 0_i32, lmax
      do m = 0_i32, l
        idx = idx + 1_i32
        scale_pos(idx) = sfact(l + m) * sfact(l - m)
      end do
    end do

    coax_c = 0.0_dp
    do l = 0_i32, lmax
      do j = 0_i32, min(lmax, lsum - l)
        do m = 0_i32, min(l, j)
          sgn = merge(-1.0_dp, 1.0_dp, mod(j + m, 2_i32) == 1_i32)
          num_c = fact(l + j) / (sfact(l + m) * sfact(l - m) * sfact(j + m) * sfact(j - m))
          coax_c(l, j, m) = sgn * num_c
        end do
      end do
    end do

    w_sqrt_binom = 0.0_dp
    w_c0 = 0.0_dp
    w_cm = 0.0_dp
    w_cp = 0.0_dp
    do l = 1_i32, lmax
      do k = -l, l
        w_sqrt_binom(l, k) = sfact(2_i32 * l) / (sfact(l + k) * sfact(l - k))
      end do
      do m = 0_i32, l - 1_i32
        denom = sqrt(real((l + m) * (l - m), dp))
        do k = -l, l
          if (abs(k) < l) then
            w_c0(l, m, k) = sqrt(real((l + k) * (l - k), dp)) / denom
          end if
          if (l + k >= 2_i32) then
            w_cm(l, m, k) = -0.5_dp * sqrt(real((l + k) * (l + k - 1_i32), dp)) / denom
          end if
          if (l - k >= 2_i32) then
            w_cp(l, m, k) =  0.5_dp * sqrt(real((l - k) * (l - k - 1_i32), dp)) / denom
          end if
        end do
      end do
    end do

    deallocate(fact, sfact)
  end subroutine init_coaxial_m2l_tables

  subroutine choose_fmm_params(eps_fmm, lmax, lsum, theta)
    real(dp),     intent(in)  :: eps_fmm
    integer(i32), intent(out) :: lmax, lsum
    real(dp),     intent(out) :: theta
    if (eps_fmm >= 4.0e-6_dp) then
      lmax  = 8_i32
      lsum  = 12_i32
      theta = 0.56_dp
    else if (eps_fmm >= 4.0e-8_dp) then
      lmax  = 10_i32
      lsum  = 13_i32
      theta = 0.58_dp
    else
      lmax  = 13_i32
      lsum  = 17_i32
      theta = 0.55_dp
    end if
  end subroutine choose_fmm_params

  subroutine cell_fmm_tree_destroy(tree)
    type(cell_fmm_tree_t), intent(inout) :: tree
    tree%ready = .false.
    tree%ncells = 0_i32; tree%n_nodes = 0_i32; tree%n_leaves = 0_i32; tree%n_levels = 0_i32
    tree%n_far_dir = 0_i32; tree%n_near_same = 0_i32; tree%n_near_beta = 0_i32
    tree%n_near_gen = 0_i32; tree%n_mid_d2 = 0_i32; tree%n_mid_gen = 0_i32
    if (allocated(tree%perm_cells))     deallocate(tree%perm_cells)
    if (allocated(tree%node_nchild))    deallocate(tree%node_nchild)
    if (allocated(tree%node_child))     deallocate(tree%node_child)
    if (allocated(tree%node_cstart))    deallocate(tree%node_cstart)
    if (allocated(tree%node_cend))      deallocate(tree%node_cend)
    if (allocated(tree%node_is_leaf))   deallocate(tree%node_is_leaf)
    if (allocated(tree%node_ctr))       deallocate(tree%node_ctr)
    if (allocated(tree%node_rad))       deallocate(tree%node_rad)
    if (allocated(tree%bfs_order))      deallocate(tree%bfs_order)
    if (allocated(tree%level_off))      deallocate(tree%level_off)
    if (allocated(tree%leaf_nodes))     deallocate(tree%leaf_nodes)
    if (allocated(tree%cell_is_intact)) deallocate(tree%cell_is_intact)
    if (allocated(tree%cell_ctr))       deallocate(tree%cell_ctr)
    if (allocated(tree%cell_rad))       deallocate(tree%cell_rad)
    if (allocated(tree%far_off))        deallocate(tree%far_off)
    if (allocated(tree%far_src))        deallocate(tree%far_src)
    if (allocated(tree%near_same_ic))   deallocate(tree%near_same_ic)
    if (allocated(tree%near_same_jc))   deallocate(tree%near_same_jc)
    if (allocated(tree%near_same_oid))  deallocate(tree%near_same_oid)
    if (allocated(tree%near_beta_ib))   deallocate(tree%near_beta_ib)
    if (allocated(tree%near_beta_ie))   deallocate(tree%near_beta_ie)
    if (allocated(tree%near_gen_ic))    deallocate(tree%near_gen_ic)
    if (allocated(tree%near_gen_jc))    deallocate(tree%near_gen_jc)
    if (allocated(tree%mid_d2_ic))      deallocate(tree%mid_d2_ic)
    if (allocated(tree%mid_d2_jc))      deallocate(tree%mid_d2_jc)
    if (allocated(tree%mid_d2_kind))    deallocate(tree%mid_d2_kind)
    if (allocated(tree%mid_d2_oid))     deallocate(tree%mid_d2_oid)
    if (allocated(tree%mid_gen_ic))     deallocate(tree%mid_gen_ic)
    if (allocated(tree%mid_gen_jc))     deallocate(tree%mid_gen_jc)
    if (allocated(tree%p2m_unit))       deallocate(tree%p2m_unit)
    if (allocated(tree%lm_pos_l))       deallocate(tree%lm_pos_l)
    if (allocated(tree%m_d2_invr))      deallocate(tree%m_d2_invr)
    if (allocated(tree%perm_d2))        deallocate(tree%perm_d2)
    if (allocated(tree%scale_pos))      deallocate(tree%scale_pos)
    if (allocated(tree%coax_c))         deallocate(tree%coax_c)
    if (allocated(tree%w_sqrt_binom))   deallocate(tree%w_sqrt_binom)
    if (allocated(tree%w_c0))           deallocate(tree%w_c0)
    if (allocated(tree%w_cm))           deallocate(tree%w_cm)
    if (allocated(tree%w_cp))           deallocate(tree%w_cp)
  end subroutine cell_fmm_tree_destroy

  subroutine init_unit_cube_tables(order, lmax, p2m_unit, lm_pos_l, m_d2_invr, perm_d2, d2_kind_of_oid)
    integer(i32), intent(in)  :: order, lmax
    complex(dp),  allocatable, intent(out) :: p2m_unit(:,:)
    integer(i32), allocatable, intent(out) :: lm_pos_l(:)
    real(dp),     allocatable, intent(out) :: m_d2_invr(:,:,:)
    integer(i32), allocatable, intent(out) :: perm_d2(:,:)
    integer(i32), intent(out) :: d2_kind_of_oid(125)

    integer(i32), parameter :: CANON_D2(3, 6) = reshape([ &
      2,0,0,  2,1,0,  2,1,1,  2,2,0,  2,2,1,  2,2,2 ], [3, 6])

    integer(i32) :: npts, n_pos, ix, iy, iz, a, b, l, m, idx, k, dx, dy, dz, oid
    integer(i32) :: av(3), perm(3), sgn(3), dvec(3), tmp, old_c(3), new_c(3), src_idx, dst_idx
    real(dp) :: xp(order), wp(order), u_p(3, order*order*order), d1, d2, d3, dv(3)
    complex(dp) :: reg(0:lmax, -lmax:lmax)

    npts  = order * order * order
    n_pos = (lmax + 1_i32) * (lmax + 2_i32) / 2_i32
    allocate(p2m_unit(n_pos, npts), lm_pos_l(n_pos), m_d2_invr(npts, npts, 6), perm_d2(npts, 125))
    d2_kind_of_oid = 0_i32
    perm_d2        = 1_i32

    call gauss_legendre_01(order, xp, wp)
    a = 0_i32
    do iz = 1_i32, order
      do iy = 1_i32, order
        do ix = 1_i32, order
          a = a + 1_i32
          u_p(:, a) = [xp(ix), xp(iy), xp(iz)]
        end do
      end do
    end do

    idx = 0_i32
    do l = 0_i32, lmax
      do m = 0_i32, l
        idx = idx + 1_i32
        lm_pos_l(idx) = l
      end do
    end do

    do a = 1_i32, npts
      call eval_regular_solid_harmonics(u_p(:, a) - 0.5_dp, lmax, reg)
      idx = 0_i32
      do l = 0_i32, lmax
        do m = 0_i32, l
          idx = idx + 1_i32
          p2m_unit(idx, a) = reg(l, m)
        end do
      end do
    end do

    do k = 1_i32, 6_i32
      dv = real(CANON_D2(:, k), dp)
      do b = 1_i32, npts
        do a = 1_i32, npts
          d1 = u_p(1, a) - (u_p(1, b) + dv(1))
          d2 = u_p(2, a) - (u_p(2, b) + dv(2))
          d3 = u_p(3, a) - (u_p(3, b) + dv(3))
          m_d2_invr(a, b, k) = 1.0_dp / sqrt(d1*d1 + d2*d2 + d3*d3)
        end do
      end do
    end do

    do dz = -2_i32, 2_i32
      do dy = -2_i32, 2_i32
        do dx = -2_i32, 2_i32
          if (max(abs(dx), abs(dy), abs(dz)) /= 2_i32) cycle
          oid  = offset_d2_to_oid(dx, dy, dz)
          dvec = [dx, dy, dz]
          av   = abs(dvec)
          perm = [1_i32, 2_i32, 3_i32]
          ! Sort axes so av(perm(1)) >= av(perm(2)) >= av(perm(3))
          if (av(perm(2)) > av(perm(1))) then; tmp = perm(1); perm(1) = perm(2); perm(2) = tmp; end if
          if (av(perm(3)) > av(perm(2))) then; tmp = perm(2); perm(2) = perm(3); perm(3) = tmp; end if
          if (av(perm(2)) > av(perm(1))) then; tmp = perm(1); perm(1) = perm(2); perm(2) = tmp; end if

          do k = 1_i32, 3_i32
            sgn(k) = merge(1_i32, -1_i32, dvec(perm(k)) >= 0_i32)
          end do

          do k = 1_i32, 6_i32
            if (av(perm(1)) == CANON_D2(1, k) .and. &
                av(perm(2)) == CANON_D2(2, k) .and. &
                av(perm(3)) == CANON_D2(3, k)) then
              d2_kind_of_oid(oid) = k
              exit
            end if
          end do

          do iz = 1_i32, order
            do iy = 1_i32, order
              do ix = 1_i32, order
                old_c   = [ix, iy, iz]
                src_idx = ix + (iy - 1_i32) * order + (iz - 1_i32) * order * order
                do k = 1_i32, 3_i32
                  if (sgn(k) > 0_i32) then
                    new_c(k) = old_c(perm(k))
                  else
                    new_c(k) = order + 1_i32 - old_c(perm(k))
                  end if
                end do
                dst_idx = new_c(1) + (new_c(2) - 1_i32) * order + (new_c(3) - 1_i32) * order * order
                perm_d2(dst_idx, oid) = src_idx
              end do
            end do
          end do
        end do
      end do
    end do
  end subroutine init_unit_cube_tables

  ! Build the cell-level octree and all 6 exact disjoint interaction lists ONCE per quadrature_t.
  subroutine cell_fmm_tree_build(quad, eps_fmm, tree, err)
    type(quadrature_t),    intent(in)    :: quad
    real(dp),              intent(in)    :: eps_fmm
    type(cell_fmm_tree_t), intent(out)   :: tree
    type(error_t),         intent(inout) :: err

    integer(i32) :: nc, ic, npts_c, cap_nodes, nn, head, tail, lvl_end, nd, c_idx, ch, nl
    integer(i32) :: cap_far, n_far, cap_ns, cap_nb, cap_ng, cap_d2, cap_mg, ip, na, nb
    integer(i64) :: p0, p1, q
    real(dp) :: pmin(3), pmax(3), ctr(3), r2, d2
    integer(i32), allocatable :: n_nchild(:), n_child(:,:), n_cs(:), n_ce(:)
    logical,      allocatable :: n_leaf(:)
    real(dp),     allocatable :: n_ctr(:,:), n_rad(:)
    integer(i32), allocatable :: far_u(:), far_v(:), deg(:), cur(:)
    integer(i32), allocatable :: ns_ic(:), ns_jc(:), ns_oid(:), nb_ib(:), nb_ie(:)
    integer(i32), allocatable :: ng_ic(:), ng_jc(:), d2_ic(:), d2_jc(:), d2_k(:), d2_o(:)
    integer(i32), allocatable :: mg_ic(:), mg_jc(:)

    call cell_fmm_tree_destroy(tree)
    nc = quad%ncells
    tree%ncells     = nc
    tree%rule_order = quad%rule_order
    tree%npts_cube  = quad%rule_order**3
    call choose_fmm_params(eps_fmm, tree%lmax, tree%lsum, tree%theta)
    tree%n_lm_pos   = (tree%lmax + 1_i32) * (tree%lmax + 2_i32) / 2_i32
    tree%n_lm_full  = (tree%lmax + 1_i32)**2

    if (nc <= 0_i32) then
      tree%ready = .true.
      call err%clear(); return
    end if

    call init_unit_cube_tables(tree%rule_order, tree%lmax, tree%p2m_unit, tree%lm_pos_l, &
                               tree%m_d2_invr, tree%perm_d2, tree%d2_kind_of_oid)
    call init_coaxial_m2l_tables(tree%lmax, tree%lsum, tree%scale_pos, tree%coax_c, &
                                 tree%w_sqrt_binom, tree%w_c0, tree%w_cm, tree%w_cp)

    allocate(tree%cell_is_intact(nc), tree%cell_ctr(3, nc), tree%cell_rad(nc), tree%perm_cells(nc))
    do ic = 1_i32, nc
      tree%perm_cells(ic) = ic
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      npts_c = int(p1 - p0 + 1_i64, i32)
      tree%cell_is_intact(ic) = (quad%cells(ic)%cell_kind == CELL_KIND_CUBE .and. npts_c == tree%npts_cube)

      if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
        tree%cell_ctr(:, ic) = 0.5_dp * (quad%cells(ic)%xmin + quad%cells(ic)%xmax)
        tree%cell_rad(ic)    = 0.5_dp * quad%cells(ic)%side
      else if (tree%cell_is_intact(ic)) then
        ctr = 0.5_dp * (quad%cells(ic)%xmin + quad%cells(ic)%xmax)
        r2  = 0.0_dp
        do q = p0, p1
          d2 = sum((quad%x(:, q) - ctr)**2)
          if (d2 > r2) r2 = d2
        end do
        tree%cell_ctr(:, ic) = ctr
        tree%cell_rad(ic)    = sqrt(r2)
      else if (npts_c > 0_i32) then
        pmin = quad%x(:, p0); pmax = quad%x(:, p0)
        do q = p0 + 1_i64, p1
          pmin = min(pmin, quad%x(:, q))
          pmax = max(pmax, quad%x(:, q))
        end do
        ctr = 0.5_dp * (pmin + pmax)
        r2  = 0.0_dp
        do q = p0, p1
          d2 = sum((quad%x(:, q) - ctr)**2)
          if (d2 > r2) r2 = d2
        end do
        tree%cell_ctr(:, ic) = ctr
        tree%cell_rad(ic)    = sqrt(r2)
      else
        tree%cell_ctr(:, ic) = 0.5_dp * (quad%cells(ic)%xmin + quad%cells(ic)%xmax)
        tree%cell_rad(ic)    = 0.0_dp
      end if
    end do

    ! 1. Build recursive spatial octree over quad%cells
    cap_nodes = max(16_i32, 4_i32 * nc)
    allocate(n_nchild(cap_nodes), n_child(8, cap_nodes), &
             n_cs(cap_nodes), n_ce(cap_nodes), n_leaf(cap_nodes), &
             n_ctr(3, cap_nodes), n_rad(cap_nodes))
    nn = 1_i32
    call build_node_rec(1_i32, 1_i32, nc, 0_i32)

    tree%n_nodes = nn
    allocate(tree%node_nchild(nn), tree%node_child(8, nn), &
             tree%node_cstart(nn), tree%node_cend(nn), tree%node_is_leaf(nn), &
             tree%node_ctr(3, nn), tree%node_rad(nn), tree%bfs_order(nn))
    tree%node_nchild  = n_nchild(1:nn)
    tree%node_child   = n_child(:, 1:nn)
    tree%node_cstart  = n_cs(1:nn)
    tree%node_cend    = n_ce(1:nn)
    tree%node_is_leaf = n_leaf(1:nn)
    tree%node_ctr     = n_ctr(:, 1:nn)
    tree%node_rad     = n_rad(1:nn)
    deallocate(n_nchild, n_child, n_cs, n_ce, n_leaf, n_ctr, n_rad)

    ! BFS topological ordering by tree level & leaf list
    allocate(tree%level_off(MAX_TREE_DEPTH + 3_i32))
    head = 1_i32; tail = 1_i32
    tree%bfs_order(1) = 1_i32
    tree%n_levels = 0_i32
    nl = 0_i32
    do while (head <= tail)
      tree%n_levels = tree%n_levels + 1_i32
      tree%level_off(tree%n_levels) = head
      lvl_end = tail
      do while (head <= lvl_end)
        nd = tree%bfs_order(head); head = head + 1_i32
        if (tree%node_is_leaf(nd)) then
          nl = nl + 1_i32
        else
          do c_idx = 1_i32, tree%node_nchild(nd)
            ch = tree%node_child(c_idx, nd)
            tail = tail + 1_i32
            tree%bfs_order(tail) = ch
          end do
        end if
      end do
    end do
    tree%level_off(tree%n_levels + 1_i32) = tail + 1_i32
    tree%n_leaves = nl
    allocate(tree%leaf_nodes(max(1_i32, nl)))
    nl = 0_i32
    do ip = 1_i32, nn
      nd = tree%bfs_order(ip)
      if (tree%node_is_leaf(nd)) then
        nl = nl + 1_i32
        tree%leaf_nodes(nl) = nd
      end if
    end do

    ! 2. Dual-tree traversal building the 6 exact disjoint interaction lists
    cap_far = max(64_i32, 16_i32 * nn); n_far = 0_i32
    cap_ns  = max(64_i32, 16_i32 * nc); tree%n_near_same = 0_i32
    cap_nb  = max(32_i32, 4_i32  * nc); tree%n_near_beta = 0_i32
    cap_ng  = max(32_i32, 4_i32  * nc); tree%n_near_gen  = 0_i32
    cap_d2  = max(64_i32, 16_i32 * nc); tree%n_mid_d2    = 0_i32
    cap_mg  = max(32_i32, 4_i32  * nc); tree%n_mid_gen   = 0_i32
    allocate(far_u(cap_far), far_v(cap_far), &
             ns_ic(cap_ns), ns_jc(cap_ns), ns_oid(cap_ns), &
             nb_ib(cap_nb), nb_ie(cap_nb), &
             ng_ic(cap_ng), ng_jc(cap_ng), &
             d2_ic(cap_d2), d2_jc(cap_d2), d2_k(cap_d2), d2_o(cap_d2), &
             mg_ic(cap_mg), mg_jc(cap_mg))

    call traverse_dual_rec(1_i32, 1_i32)

    ! Convert undirected far pairs into target-indexed CSR adjacency
    tree%n_far_dir = 2_i32 * n_far
    allocate(tree%far_off(nn + 1_i32), tree%far_src(max(1_i32, tree%n_far_dir)), deg(nn), cur(nn))
    deg = 0_i32
    do ip = 1_i32, n_far
      deg(far_u(ip)) = deg(far_u(ip)) + 1_i32
      deg(far_v(ip)) = deg(far_v(ip)) + 1_i32
    end do
    tree%far_off(1) = 1_i32
    do nd = 1_i32, nn
      tree%far_off(nd + 1_i32) = tree%far_off(nd) + deg(nd)
    end do
    cur = tree%far_off(1:nn)
    do ip = 1_i32, n_far
      na = far_u(ip); nb = far_v(ip)
      tree%far_src(cur(na)) = nb; cur(na) = cur(na) + 1_i32
      tree%far_src(cur(nb)) = na; cur(nb) = cur(nb) + 1_i32
    end do
    deallocate(far_u, far_v, deg, cur)

    ! Compact the 5 near/mid lists
    allocate(tree%near_same_ic(max(1_i32, tree%n_near_same)), &
             tree%near_same_jc(max(1_i32, tree%n_near_same)), &
             tree%near_same_oid(max(1_i32, tree%n_near_same)), &
             tree%near_beta_ib(max(1_i32, tree%n_near_beta)), &
             tree%near_beta_ie(max(1_i32, tree%n_near_beta)), &
             tree%near_gen_ic(max(1_i32, tree%n_near_gen)), &
             tree%near_gen_jc(max(1_i32, tree%n_near_gen)), &
             tree%mid_d2_ic(max(1_i32, tree%n_mid_d2)), &
             tree%mid_d2_jc(max(1_i32, tree%n_mid_d2)), &
             tree%mid_d2_kind(max(1_i32, tree%n_mid_d2)), &
             tree%mid_d2_oid(max(1_i32, tree%n_mid_d2)), &
             tree%mid_gen_ic(max(1_i32, tree%n_mid_gen)), &
             tree%mid_gen_jc(max(1_i32, tree%n_mid_gen)))

    if (tree%n_near_same > 0_i32) then
      tree%near_same_ic(1:tree%n_near_same)  = ns_ic(1:tree%n_near_same)
      tree%near_same_jc(1:tree%n_near_same)  = ns_jc(1:tree%n_near_same)
      tree%near_same_oid(1:tree%n_near_same) = ns_oid(1:tree%n_near_same)
    end if
    if (tree%n_near_beta > 0_i32) then
      tree%near_beta_ib(1:tree%n_near_beta) = nb_ib(1:tree%n_near_beta)
      tree%near_beta_ie(1:tree%n_near_beta) = nb_ie(1:tree%n_near_beta)
    end if
    if (tree%n_near_gen > 0_i32) then
      tree%near_gen_ic(1:tree%n_near_gen) = ng_ic(1:tree%n_near_gen)
      tree%near_gen_jc(1:tree%n_near_gen) = ng_jc(1:tree%n_near_gen)
    end if
    if (tree%n_mid_d2 > 0_i32) then
      tree%mid_d2_ic(1:tree%n_mid_d2)   = d2_ic(1:tree%n_mid_d2)
      tree%mid_d2_jc(1:tree%n_mid_d2)   = d2_jc(1:tree%n_mid_d2)
      tree%mid_d2_kind(1:tree%n_mid_d2) = d2_k(1:tree%n_mid_d2)
      tree%mid_d2_oid(1:tree%n_mid_d2)  = d2_o(1:tree%n_mid_d2)
    end if
    if (tree%n_mid_gen > 0_i32) then
      tree%mid_gen_ic(1:tree%n_mid_gen) = mg_ic(1:tree%n_mid_gen)
      tree%mid_gen_jc(1:tree%n_mid_gen) = mg_jc(1:tree%n_mid_gen)
    end if

    deallocate(ns_ic, ns_jc, ns_oid, nb_ib, nb_ie, ng_ic, ng_jc, d2_ic, d2_jc, d2_k, d2_o, mg_ic, mg_jc)
    tree%ready = .true.
    call err%clear()

  contains

    subroutine ensure_node_cap(req)
      integer(i32), intent(in) :: req
      integer(i32) :: new_cap
      integer(i32), allocatable :: tc(:,:)
      logical,      allocatable :: tl(:)
      real(dp),     allocatable :: tr1(:), tr2(:,:)
      if (req <= cap_nodes) return
      new_cap = max(req, 2_i32 * cap_nodes)
      call grow_i32(n_nchild, nn, new_cap)
      call grow_i32(n_cs, nn, new_cap)
      call grow_i32(n_ce, nn, new_cap)
      allocate(tc(8, new_cap)); tc(:, 1:nn) = n_child(:, 1:nn); call move_alloc(tc, n_child)
      allocate(tl(new_cap));     tl(1:nn)    = n_leaf(1:nn);     call move_alloc(tl, n_leaf)
      allocate(tr2(3, new_cap)); tr2(:, 1:nn) = n_ctr(:, 1:nn);  call move_alloc(tr2, n_ctr)
      allocate(tr1(new_cap));    tr1(1:nn)    = n_rad(1:nn);     call move_alloc(tr1, n_rad)
      cap_nodes = new_cap
    end subroutine ensure_node_cap

    recursive subroutine build_node_rec(id, cs, ce, depth)
      integer(i32), intent(in) :: id, cs, ce, depth
      integer(i32) :: cnt, k, c_id, oct, n_nonempty, off_b(8), cnt_b(8), cur_b(8), ch_id
      integer(i32), allocatable :: buf(:)
      real(dp) :: bmin(3), bmax(3), mid(3), c_ctr(3), r_max, dist_c

      n_cs(id)     = cs
      n_ce(id)     = ce
      n_nchild(id) = 0_i32
      n_child(:, id) = 0_i32
      cnt = ce - cs + 1_i32

      if (cnt == 1_i32) then
        c_id = tree%perm_cells(cs)
        n_ctr(:, id) = tree%cell_ctr(:, c_id)
        n_rad(id)    = tree%cell_rad(c_id)
        n_leaf(id)   = .true.
        return
      end if

      ! Rigorous enclosing sphere over all cells in [cs, ce]
      c_id = tree%perm_cells(cs)
      bmin = tree%cell_ctr(:, c_id) - tree%cell_rad(c_id)
      bmax = tree%cell_ctr(:, c_id) + tree%cell_rad(c_id)
      do k = cs + 1_i32, ce
        c_id = tree%perm_cells(k)
        bmin = min(bmin, tree%cell_ctr(:, c_id) - tree%cell_rad(c_id))
        bmax = max(bmax, tree%cell_ctr(:, c_id) + tree%cell_rad(c_id))
      end do
      c_ctr = 0.5_dp * (bmin + bmax)
      r_max = 0.0_dp
      do k = cs, ce
        c_id   = tree%perm_cells(k)
        dist_c = sqrt(sum((tree%cell_ctr(:, c_id) - c_ctr)**2)) + tree%cell_rad(c_id)
        if (dist_c > r_max) r_max = dist_c
      end do
      n_ctr(:, id) = c_ctr
      n_rad(id)    = r_max

      if (depth >= MAX_TREE_DEPTH) then
        n_leaf(id) = .true.
        return
      end if

      ! Partition cells into 8 octants around centroid midpoint of cell centers
      bmin = tree%cell_ctr(:, tree%perm_cells(cs))
      bmax = bmin
      do k = cs + 1_i32, ce
        c_id = tree%perm_cells(k)
        bmin = min(bmin, tree%cell_ctr(:, c_id))
        bmax = max(bmax, tree%cell_ctr(:, c_id))
      end do
      mid = 0.5_dp * (bmin + bmax)

      cnt_b = 0_i32
      do k = cs, ce
        c_id = tree%perm_cells(k)
        oct = 1_i32
        if (tree%cell_ctr(1, c_id) >= mid(1)) oct = oct + 1_i32
        if (tree%cell_ctr(2, c_id) >= mid(2)) oct = oct + 2_i32
        if (tree%cell_ctr(3, c_id) >= mid(3)) oct = oct + 4_i32
        cnt_b(oct) = cnt_b(oct) + 1_i32
      end do

      n_nonempty = count(cnt_b > 0_i32)
      if (n_nonempty <= 1_i32) then
        n_leaf(id) = .true.
        return
      end if

      off_b(1) = cs
      do oct = 2_i32, 8_i32
        off_b(oct) = off_b(oct - 1_i32) + cnt_b(oct - 1_i32)
      end do
      cur_b = off_b
      allocate(buf(cnt))
      do k = cs, ce
        c_id = tree%perm_cells(k)
        oct = 1_i32
        if (tree%cell_ctr(1, c_id) >= mid(1)) oct = oct + 1_i32
        if (tree%cell_ctr(2, c_id) >= mid(2)) oct = oct + 2_i32
        if (tree%cell_ctr(3, c_id) >= mid(3)) oct = oct + 4_i32
        buf(cur_b(oct) - cs + 1_i32) = c_id
        cur_b(oct) = cur_b(oct) + 1_i32
      end do
      tree%perm_cells(cs:ce) = buf
      deallocate(buf)

      n_leaf(id) = .false.
      call ensure_node_cap(nn + n_nonempty)
      do oct = 1_i32, 8_i32
        if (cnt_b(oct) == 0_i32) cycle
        nn = nn + 1_i32
        ch_id = nn
        n_nchild(id) = n_nchild(id) + 1_i32
        n_child(n_nchild(id), id) = ch_id
        call build_node_rec(ch_id, off_b(oct), off_b(oct) + cnt_b(oct) - 1_i32, depth + 1_i32)
      end do
    end subroutine build_node_rec

    subroutine classify_cell_pair(ic_in, jc_in)
      integer(i32), intent(in) :: ic_in, jc_in
      integer(i32) :: i_lo, i_hi, dx, dy, dz, oid, d2_k_id
      logical :: is_b1, is_b2

      i_lo  = min(ic_in, jc_in)
      i_hi  = max(ic_in, jc_in)
      is_b1 = (quad%cells(i_lo)%cell_kind == CELL_KIND_BETA_SPHERE)
      is_b2 = (quad%cells(i_hi)%cell_kind == CELL_KIND_BETA_SPHERE)

      if (is_b1 .or. is_b2) then
        if (tree%n_near_beta == cap_nb) then
          call grow_i32(nb_ib, cap_nb, 2_i32 * cap_nb)
          call grow_i32(nb_ie, cap_nb, 2_i32 * cap_nb)
          cap_nb = 2_i32 * cap_nb
        end if
        tree%n_near_beta = tree%n_near_beta + 1_i32
        if (is_b1) then
          nb_ib(tree%n_near_beta) = i_lo
          nb_ie(tree%n_near_beta) = i_hi
        else
          nb_ib(tree%n_near_beta) = i_hi
          nb_ie(tree%n_near_beta) = i_lo
        end if
        return
      end if

      if (cells_are_near(quad%cells(i_lo), quad%cells(i_hi))) then
        if (tree%cell_is_intact(i_lo) .and. tree%cell_is_intact(i_hi) .and. &
            quad%cells(i_lo)%level == quad%cells(i_hi)%level) then
          dx = quad%cells(i_hi)%ix - quad%cells(i_lo)%ix
          dy = quad%cells(i_hi)%iy - quad%cells(i_lo)%iy
          dz = quad%cells(i_hi)%iz - quad%cells(i_lo)%iz
          if (abs(dx) <= 1_i32 .and. abs(dy) <= 1_i32 .and. abs(dz) <= 1_i32) then
            if (tree%n_near_same == cap_ns) then
              call grow_i32(ns_ic, cap_ns, 2_i32 * cap_ns)
              call grow_i32(ns_jc, cap_ns, 2_i32 * cap_ns)
              call grow_i32(ns_oid, cap_ns, 2_i32 * cap_ns)
              cap_ns = 2_i32 * cap_ns
            end if
            tree%n_near_same = tree%n_near_same + 1_i32
            ns_ic(tree%n_near_same)  = i_lo
            ns_jc(tree%n_near_same)  = i_hi
            ns_oid(tree%n_near_same) = offset_to_oid(dx, dy, dz)
            return
          end if
        end if
        if (tree%n_near_gen == cap_ng) then
          call grow_i32(ng_ic, cap_ng, 2_i32 * cap_ng)
          call grow_i32(ng_jc, cap_ng, 2_i32 * cap_ng)
          cap_ng = 2_i32 * cap_ng
        end if
        tree%n_near_gen = tree%n_near_gen + 1_i32
        ng_ic(tree%n_near_gen) = i_lo
        ng_jc(tree%n_near_gen) = i_hi
        return
      end if

      ! Non-touching, non-well-separated: check canonical distance-2 intact cubes
      if (tree%cell_is_intact(i_lo) .and. tree%cell_is_intact(i_hi) .and. &
          quad%cells(i_lo)%level == quad%cells(i_hi)%level) then
        dx = quad%cells(i_hi)%ix - quad%cells(i_lo)%ix
        dy = quad%cells(i_hi)%iy - quad%cells(i_lo)%iy
        dz = quad%cells(i_hi)%iz - quad%cells(i_lo)%iz
        if (max(abs(dx), abs(dy), abs(dz)) == 2_i32) then
          oid     = offset_d2_to_oid(dx, dy, dz)
          d2_k_id = tree%d2_kind_of_oid(oid)
          if (d2_k_id >= 1_i32 .and. d2_k_id <= 6_i32) then
            if (tree%n_mid_d2 == cap_d2) then
              call grow_i32(d2_ic, cap_d2, 2_i32 * cap_d2)
              call grow_i32(d2_jc, cap_d2, 2_i32 * cap_d2)
              call grow_i32(d2_k,  cap_d2, 2_i32 * cap_d2)
              call grow_i32(d2_o,  cap_d2, 2_i32 * cap_d2)
              cap_d2 = 2_i32 * cap_d2
            end if
            tree%n_mid_d2 = tree%n_mid_d2 + 1_i32
            d2_ic(tree%n_mid_d2) = i_lo
            d2_jc(tree%n_mid_d2) = i_hi
            d2_k(tree%n_mid_d2)  = d2_k_id
            d2_o(tree%n_mid_d2)  = oid
            return
          end if
        end if
      end if

      if (tree%n_mid_gen == cap_mg) then
        call grow_i32(mg_ic, cap_mg, 2_i32 * cap_mg)
        call grow_i32(mg_jc, cap_mg, 2_i32 * cap_mg)
        cap_mg = 2_i32 * cap_mg
      end if
      tree%n_mid_gen = tree%n_mid_gen + 1_i32
      mg_ic(tree%n_mid_gen) = i_lo
      mg_jc(tree%n_mid_gen) = i_hi
    end subroutine classify_cell_pair

    recursive subroutine traverse_dual_rec(a, b)
      integer(i32), intent(in) :: a, b
      real(dp) :: dv(3), dist
      integer(i32) :: ia, ib, c1, c2

      if (a /= b) then
        dv   = tree%node_ctr(:, b) - tree%node_ctr(:, a)
        dist = sqrt(dv(1)*dv(1) + dv(2)*dv(2) + dv(3)*dv(3))
        if (dist > 1.0e-14_dp .and. tree%node_rad(a) + tree%node_rad(b) <= tree%theta * dist) then
          if (n_far == cap_far) then
            call grow_i32(far_u, cap_far, 2_i32 * cap_far)
            call grow_i32(far_v, cap_far, 2_i32 * cap_far)
            cap_far = 2_i32 * cap_far
          end if
          n_far = n_far + 1_i32
          far_u(n_far) = a
          far_v(n_far) = b
          return
        end if
      end if

      if (tree%node_is_leaf(a) .and. tree%node_is_leaf(b)) then
        do ia = tree%node_cstart(a), tree%node_cend(a)
          do ib = tree%node_cstart(b), tree%node_cend(b)
            if (a == b .and. ib < ia) cycle
            call classify_cell_pair(tree%perm_cells(ia), tree%perm_cells(ib))
          end do
        end do
        return
      end if

      if (a == b) then
        do c1 = 1_i32, tree%node_nchild(a)
          do c2 = c1, tree%node_nchild(a)
            call traverse_dual_rec(tree%node_child(c1, a), tree%node_child(c2, a))
          end do
        end do
      else if ((.not. tree%node_is_leaf(a)) .and. &
               (tree%node_is_leaf(b) .or. tree%node_rad(a) >= tree%node_rad(b))) then
        do c1 = 1_i32, tree%node_nchild(a)
          call traverse_dual_rec(tree%node_child(c1, a), b)
        end do
      else
        do c2 = 1_i32, tree%node_nchild(b)
          call traverse_dual_rec(a, tree%node_child(c2, b))
        end do
      end if
    end subroutine traverse_dual_rec
  end subroutine cell_fmm_tree_build

  ! O(p^3) Z-axis coaxial rotation M2L for n_av active vectors simultaneously:
  !   Accumulates into lr(v, 1:n_pos), li(v, 1:n_pos) from pre-scaled mr(v, 1:n_pos, nb), mi(v, 1:n_pos, nb).
  pure subroutine m2l_coaxial_rotate(tree, nv, n_av, v_act, dv, mr_nb, mi_nb, lr, li)
    type(cell_fmm_tree_t), intent(in)    :: tree
    integer(i32),          intent(in)    :: nv, n_av, v_act(nv)
    real(dp),              intent(in)    :: dv(3)
    real(dp),              intent(in)    :: mr_nb(nv, tree%n_lm_pos), mi_nb(nv, tree%n_lm_pos)
    real(dp),              intent(inout) :: lr(nv, tree%n_lm_pos), li(nv, tree%n_lm_pos)

    integer(i32) :: ll, ls, l, m, k, j, j_hi, m_hi, iv, v, idx
    real(dp) :: r2, r, inv_r, rho, cth, sth, cphi, sphi, ch, sh, sgn_k, fac, uval, sc, ss
    real(dp) :: cphi_k(0:tree%lmax), sphi_k(0:tree%lmax), r_inv_pow(0:tree%lsum + 1_i32)
    real(dp) :: ch_pow(0:2_i32 * tree%lmax), sh_pow(0:2_i32 * tree%lmax)
    real(dp) :: w_mat(0:tree%lmax, 0:tree%lmax, -(tree%lmax + 1_i32):(tree%lmax + 1_i32))
    real(dp) :: up(0:tree%lmax, 0:tree%lmax, 1:tree%lmax)
    real(dp) :: um(1:tree%lmax, 1:tree%lmax, 1:tree%lmax)
    real(dp) :: tr(n_av, 0:tree%lmax, 0:tree%lmax), ti(n_av, 1:tree%lmax, 0:tree%lmax)
    real(dp) :: mr_rot(n_av, 0:tree%lmax, 0:tree%lmax), mi_rot(n_av, 1:tree%lmax, 0:tree%lmax)
    real(dp) :: lr_rot(n_av, 0:tree%lmax, 0:tree%lmax), li_rot(n_av, 1:tree%lmax, 0:tree%lmax)
    real(dp) :: ar(n_av), ai(n_av)

    ll = tree%lmax
    ls = tree%lsum
    r2 = dv(1)*dv(1) + dv(2)*dv(2) + dv(3)*dv(3)
    if (r2 <= 1.0e-30_dp) return
    r     = sqrt(r2)
    inv_r = 1.0_dp / r

    r_inv_pow(0) = 1.0_dp
    do l = 1_i32, ls + 1_i32
      r_inv_pow(l) = r_inv_pow(l - 1_i32) * inv_r
    end do

    rho = sqrt(dv(1)*dv(1) + dv(2)*dv(2))

    ! Fast path when dv is aligned with +z (theta = 0: no rotation required!)
    if (rho <= 1.0e-15_dp * r .and. dv(3) >= 0.0_dp) then
      do l = 0_i32, ll
        idx = flat_pos(l, 0_i32)
        do iv = 1_i32, n_av
          mr_rot(iv, 0, l) = mr_nb(v_act(iv), idx)
        end do
        do m = 1_i32, l
          idx = flat_pos(l, m)
          do iv = 1_i32, n_av
            v = v_act(iv)
            mr_rot(iv, m, l) = mr_nb(v, idx)
            mi_rot(iv, m, l) = mi_nb(v, idx)
          end do
        end do
      end do

      do l = 0_i32, ll
        j_hi = min(ll, ls - l)
        ar = 0.0_dp
        do j = 0_i32, j_hi
          fac = tree%coax_c(l, j, 0) * r_inv_pow(l + j + 1_i32)
          do iv = 1_i32, n_av
            ar(iv) = ar(iv) + fac * mr_rot(iv, 0, j)
          end do
        end do
        idx = flat_pos(l, 0_i32)
        sc  = tree%scale_pos(idx)
        do iv = 1_i32, n_av
          v = v_act(iv)
          lr(v, idx) = lr(v, idx) + sc * ar(iv)
        end do

        m_hi = min(l, j_hi)
        do m = 1_i32, m_hi
          ar = 0.0_dp
          ai = 0.0_dp
          do j = m, j_hi
            fac = tree%coax_c(l, j, m) * r_inv_pow(l + j + 1_i32)
            do iv = 1_i32, n_av
              ar(iv) = ar(iv) + fac * mr_rot(iv, m, j)
              ai(iv) = ai(iv) - fac * mi_rot(iv, m, j)
            end do
          end do
          idx = flat_pos(l, m)
          sc  = tree%scale_pos(idx)
          do iv = 1_i32, n_av
            v = v_act(iv)
            lr(v, idx) = lr(v, idx) + sc * ar(iv)
            li(v, idx) = li(v, idx) + sc * ai(iv)
          end do
        end do
      end do
      return
    end if

    if (rho <= 1.0e-15_dp * r) then
      cphi = 1.0_dp; sphi = 0.0_dp
      cth  = -1.0_dp; sth = 0.0_dp
      ch   = 0.0_dp; sh = 1.0_dp
    else
      cphi = dv(1) / rho
      sphi = dv(2) / rho
      cth  = max(-1.0_dp, min(1.0_dp, dv(3) * inv_r))
      sth  = rho * inv_r
      ch   = sqrt(0.5_dp * max(0.0_dp, 1.0_dp + cth))
      sh   = sqrt(0.5_dp * max(0.0_dp, 1.0_dp - cth))
    end if

    cphi_k(0) = 1.0_dp; sphi_k(0) = 0.0_dp
    do k = 1_i32, ll
      cphi_k(k) = cphi_k(k - 1_i32) * cphi - sphi_k(k - 1_i32) * sphi
      sphi_k(k) = sphi_k(k - 1_i32) * cphi + cphi_k(k - 1_i32) * sphi
    end do

    ch_pow(0) = 1.0_dp; sh_pow(0) = 1.0_dp
    do k = 1_i32, 2_i32 * ll
      ch_pow(k) = ch_pow(k - 1_i32) * ch
      sh_pow(k) = sh_pow(k - 1_i32) * sh
    end do

    ! Singularity-free upward recurrence for real polar rotation W^l_{m, k}(theta) = d^l_{k, m}(theta)
    w_mat = 0.0_dp
    w_mat(0, 0, 0) = 1.0_dp
    do l = 1_i32, ll
      do k = -l, l
        w_mat(l, l, k) = tree%w_sqrt_binom(l, k) * ch_pow(l + k) * sh_pow(l - k)
      end do
      do m = 0_i32, l - 1_i32
        do k = -l, l
          w_mat(l, m, k) = cth * tree%w_c0(l, m, k) * w_mat(l - 1_i32, m, k) + &
                           sth * (tree%w_cm(l, m, k) * w_mat(l - 1_i32, m, k - 1_i32) + &
                                  tree%w_cp(l, m, k) * w_mat(l - 1_i32, m, k + 1_i32))
        end do
      end do
    end do

    ! Step A: Azimuthal forward rotation e^{-i k phi}
    do l = 0_i32, ll
      idx = flat_pos(l, 0_i32)
      do iv = 1_i32, n_av
        tr(iv, 0, l) = mr_nb(v_act(iv), idx)
      end do
      do k = 1_i32, l
        idx  = flat_pos(l, k)
        cphi = cphi_k(k)
        sphi = sphi_k(k)
        do iv = 1_i32, n_av
          v = v_act(iv)
          tr(iv, k, l) =  cphi * mr_nb(v, idx) + sphi * mi_nb(v, idx)
          ti(iv, k, l) = -sphi * mr_nb(v, idx) + cphi * mi_nb(v, idx)
        end do
      end do
    end do

    ! Step B: Polar forward rotation W^l(theta) using decoupled real/imag half-matrices U^+, U^-
    mr_rot(:, 0, 0) = tr(:, 0, 0)
    do l = 1_i32, ll
      do m = 0_i32, l
        up(m, 0, l) = w_mat(l, m, 0)
        do k = 1_i32, l
          sgn_k = merge(-1.0_dp, 1.0_dp, mod(k, 2_i32) == 1_i32)
          up(m, k, l) = w_mat(l, m, k) + sgn_k * w_mat(l, m, -k)
        end do
      end do
      do m = 1_i32, l
        do k = 1_i32, l
          sgn_k = merge(-1.0_dp, 1.0_dp, mod(k, 2_i32) == 1_i32)
          um(m, k, l) = w_mat(l, m, k) - sgn_k * w_mat(l, m, -k)
        end do
      end do

      do m = 0_i32, l
        uval = up(m, 0, l)
        do iv = 1_i32, n_av
          mr_rot(iv, m, l) = uval * tr(iv, 0, l)
        end do
        do k = 1_i32, l
          uval = up(m, k, l)
          do iv = 1_i32, n_av
            mr_rot(iv, m, l) = mr_rot(iv, m, l) + uval * tr(iv, k, l)
          end do
        end do
      end do
      do m = 1_i32, l
        mi_rot(:, m, l) = 0.0_dp
        do k = 1_i32, l
          uval = um(m, k, l)
          do iv = 1_i32, n_av
            mi_rot(iv, m, l) = mi_rot(iv, m, l) + uval * ti(iv, k, l)
          end do
        end do
      end do
    end do

    ! Step C: Coaxial z-axis translation along +R z_hat (diagonal in m!)
    do l = 0_i32, ll
      j_hi = min(ll, ls - l)
      lr_rot(:, 0, l) = 0.0_dp
      do j = 0_i32, j_hi
        fac = tree%coax_c(l, j, 0) * r_inv_pow(l + j + 1_i32)
        do iv = 1_i32, n_av
          lr_rot(iv, 0, l) = lr_rot(iv, 0, l) + fac * mr_rot(iv, 0, j)
        end do
      end do

      m_hi = min(l, j_hi)
      do m = 1_i32, m_hi
        lr_rot(:, m, l) = 0.0_dp
        li_rot(:, m, l) = 0.0_dp
        do j = m, j_hi
          fac = tree%coax_c(l, j, m) * r_inv_pow(l + j + 1_i32)
          do iv = 1_i32, n_av
            lr_rot(iv, m, l) = lr_rot(iv, m, l) + fac * mr_rot(iv, m, j)
            li_rot(iv, m, l) = li_rot(iv, m, l) - fac * mi_rot(iv, m, j)
          end do
        end do
      end do
      do m = m_hi + 1_i32, l
        lr_rot(:, m, l) = 0.0_dp
        li_rot(:, m, l) = 0.0_dp
      end do
    end do

    ! Step D: Backward polar rotation (W^l)^T + azimuthal rotation e^{-i k phi} + unscale
    do iv = 1_i32, n_av
      v = v_act(iv)
      lr(v, 1) = lr(v, 1) + lr_rot(iv, 0, 0)
    end do
    do l = 1_i32, ll
      ! k = 0 (real only)
      uval = up(0, 0, l)
      do iv = 1_i32, n_av
        ar(iv) = uval * lr_rot(iv, 0, l)
      end do
      do m = 1_i32, l
        uval = 2.0_dp * up(m, 0, l)
        do iv = 1_i32, n_av
          ar(iv) = ar(iv) + uval * lr_rot(iv, m, l)
        end do
      end do
      idx = flat_pos(l, 0_i32)
      sc  = tree%scale_pos(idx)
      do iv = 1_i32, n_av
        v = v_act(iv)
        lr(v, idx) = lr(v, idx) + sc * ar(iv)
      end do

      ! k = 1..l
      do k = 1_i32, l
        uval = 0.5_dp * up(0, k, l)
        do iv = 1_i32, n_av
          ar(iv) = uval * lr_rot(iv, 0, l)
          ai(iv) = 0.0_dp
        end do
        do m = 1_i32, l
          uval = up(m, k, l)
          fac  = um(m, k, l)
          do iv = 1_i32, n_av
            ar(iv) = ar(iv) + uval * lr_rot(iv, m, l)
            ai(iv) = ai(iv) + fac  * li_rot(iv, m, l)
          end do
        end do
        idx = flat_pos(l, k)
        sc  = tree%scale_pos(idx) * cphi_k(k)
        ss  = tree%scale_pos(idx) * sphi_k(k)
        do iv = 1_i32, n_av
          v = v_act(iv)
          lr(v, idx) = lr(v, idx) + ( sc * ar(iv) + ss * ai(iv))
          li(v, idx) = li(v, idx) + (-ss * ar(iv) + sc * ai(iv))
        end do
      end do
    end do
  end subroutine m2l_coaxial_rotate

  ! Core upward/M2L/downward solid-harmonic FMM pass for nv simultaneous charge vectors:
  !   Input:  m_pos(1:nv, 1:n_lm_pos, 1:n_nodes) populated at leaves (zeroed at internal nodes)
  !           tgt_vec_act(1:nv, 1:n_nodes) optional target-subtree activity mask (exact pruning!)
  !   Output: l_pos(1:nv, 1:n_lm_pos, 1:n_nodes) containing exact far-field local expansions at leaves
  subroutine fmm_upward_m2l_downward(tree, nv, m_pos, l_pos, tgt_vec_act_in)
    type(cell_fmm_tree_t), intent(in)    :: tree
    integer(i32),          intent(in)    :: nv
    complex(dp),           intent(inout) :: m_pos(nv, tree%n_lm_pos, tree%n_nodes)
    complex(dp),           intent(out)   :: l_pos(nv, tree%n_lm_pos, tree%n_nodes)
    logical,               intent(in), optional :: tgt_vec_act_in(nv, tree%n_nodes)

    integer(i32) :: nn, ll, n_pos, n_full, lvl, idx, nd, ch, c_idx, l, m, j, k, n, q_m, p_idx
    integer(i32) :: lm_p, jk_f, na, nb, e0, e1, ie, v, n_av, iv
    real(dp) :: dv(3), sc
    complex(dp) :: coef
    complex(dp), allocatable :: m_full_ch(:,:), l_full_nd(:,:), reg(:,:)
    real(dp),    allocatable :: mr(:,:,:), mi(:,:,:), lr(:,:), li(:,:)
    integer(i32), allocatable :: v_act(:)
    logical,     allocatable :: src_vec_act(:,:), tgt_vec_act(:,:), node_has_m(:), node_has_t(:)

    nn     = tree%n_nodes
    ll     = tree%lmax
    n_pos  = tree%n_lm_pos
    n_full = tree%n_lm_full

    allocate(mr(nv, n_pos, nn), mi(nv, n_pos, nn), &
             src_vec_act(nv, nn), tgt_vec_act(nv, nn), node_has_m(nn), node_has_t(nn))
    l_pos       = (0.0_dp, 0.0_dp)
    src_vec_act = .false.
    node_has_m  = .false.

    if (present(tgt_vec_act_in)) then
      tgt_vec_act = tgt_vec_act_in
    else
      tgt_vec_act = .true.
    end if
    do nd = 1_i32, nn
      node_has_t(nd) = any(tgt_vec_act(:, nd))
    end do

    ! 1. Level-parallel bottom-up M2M with thread-local m_full_ch (2.7x lower peak RAM!)
    !$omp parallel default(none) &
    !$omp shared(tree, ll, nv, n_pos, n_full, m_pos, mr, mi, src_vec_act, node_has_m) &
    !$omp private(lvl, idx, nd, c_idx, ch, n_av, v, iv, dv, reg, m_full_ch, v_act, l, m, lm_p, j, k, coef, jk_f, sc)
    allocate(reg(0:ll, -ll:ll), m_full_ch(nv, n_full), v_act(nv))
    do lvl = tree%n_levels, 1_i32, -1_i32
      !$omp do schedule(dynamic, 4)
      do idx = tree%level_off(lvl), tree%level_off(lvl + 1_i32) - 1_i32
        nd = tree%bfs_order(idx)
        if (.not. tree%node_is_leaf(nd)) then
          m_pos(:, :, nd) = (0.0_dp, 0.0_dp)
          do c_idx = 1_i32, tree%node_nchild(nd)
            ch = tree%node_child(c_idx, nd)
            if (.not. node_has_m(ch)) cycle
            n_av = 0_i32
            do v = 1_i32, nv
              if (src_vec_act(v, ch)) then
                n_av = n_av + 1_i32; v_act(n_av) = v
              end if
            end do
            if (n_av == 0_i32) cycle
            call expand_hermitian_pos_to_full(ll, nv, n_pos, n_full, n_av, v_act, &
                                              m_pos(:, :, ch), m_full_ch)
            dv = tree%node_ctr(:, ch) - tree%node_ctr(:, nd)
            call eval_regular_solid_harmonics(dv, ll, reg)
            do l = 0_i32, ll
              do m = 0_i32, l
                lm_p = flat_pos(l, m)
                do j = 0_i32, l
                  do k = max(-j, m - (l - j)), min(j, m + (l - j))
                    coef = reg(l - j, m - k)
                    jk_f = flat_full(j, k)
                    do iv = 1_i32, n_av
                      v = v_act(iv)
                      m_pos(v, lm_p, nd) = m_pos(v, lm_p, nd) + coef * m_full_ch(v, jk_f)
                    end do
                  end do
                end do
              end do
            end do
          end do
        end if

        n_av = 0_i32
        do v = 1_i32, nv
          if (maxval(abs(m_pos(v, :, nd))) > 1.0e-30_dp) then
            src_vec_act(v, nd) = .true.
            n_av = n_av + 1_i32; v_act(n_av) = v
          end if
        end do
        if (n_av > 0_i32) then
          node_has_m(nd) = .true.
          do lm_p = 1_i32, n_pos
            sc = tree%scale_pos(lm_p)
            do iv = 1_i32, n_av
              v = v_act(iv)
              mr(v, lm_p, nd) = sc * real(m_pos(v, lm_p, nd), dp)
              mi(v, lm_p, nd) = sc * aimag(m_pos(v, lm_p, nd))
            end do
          end do
        end if
      end do
      !$omp end do
    end do
    deallocate(reg, m_full_ch, v_act)
    !$omp end parallel

    ! 2. OpenMP-parallel O(p^3) Z-axis coaxial rotation M2L with exact per-vector src & tgt pruning
    !$omp parallel default(none) &
    !$omp shared(tree, nn, n_pos, nv, mr, mi, l_pos, &
    !$omp        src_vec_act, tgt_vec_act, node_has_m, node_has_t) &
    !$omp private(na, e0, e1, ie, nb, dv, lr, li, v_act, n_av, v)
    allocate(lr(nv, n_pos), li(nv, n_pos), v_act(nv))
    !$omp do schedule(dynamic, 4)
    do na = 1_i32, nn
      if (.not. node_has_t(na)) cycle
      e0 = tree%far_off(na)
      e1 = tree%far_off(na + 1_i32) - 1_i32
      if (e1 < e0) cycle

      lr = 0.0_dp
      li = 0.0_dp
      do ie = e0, e1
        nb = tree%far_src(ie)
        if (.not. node_has_m(nb)) cycle

        n_av = 0_i32
        do v = 1_i32, nv
          if (src_vec_act(v, nb) .and. tgt_vec_act(v, na)) then
            n_av = n_av + 1_i32; v_act(n_av) = v
          end if
        end do
        if (n_av == 0_i32) cycle

        dv = tree%node_ctr(:, nb) - tree%node_ctr(:, na)
        call m2l_coaxial_rotate(tree, nv, n_av, v_act, dv, mr(:, :, nb), mi(:, :, nb), lr, li)
      end do
      l_pos(1:nv, 1:n_pos, na) = cmplx(lr(1:nv, 1:n_pos), li(1:nv, 1:n_pos), kind=dp)
    end do
    !$omp end do
    deallocate(lr, li, v_act)
    !$omp end parallel

    ! 3. Level-parallel top-down L2L with thread-local l_full_nd and exact per-vector pruning
    !$omp parallel default(none) &
    !$omp shared(tree, ll, nv, n_pos, n_full, l_pos, tgt_vec_act, node_has_t) &
    !$omp private(lvl, idx, nd, c_idx, ch, n_av, v, iv, dv, reg, l_full_nd, v_act, l, m, lm_p, n, q_m, p_idx, coef)
    allocate(reg(0:ll, -ll:ll), l_full_nd(nv, n_full), v_act(nv))
    do lvl = 1_i32, tree%n_levels - 1_i32
      !$omp do schedule(dynamic, 4)
      do idx = tree%level_off(lvl), tree%level_off(lvl + 1_i32) - 1_i32
        nd = tree%bfs_order(idx)
        if (tree%node_is_leaf(nd)) cycle
        if (.not. node_has_t(nd)) cycle
        if (maxval(abs(l_pos(:, :, nd))) <= 1.0e-30_dp) cycle

        n_av = 0_i32
        do v = 1_i32, nv
          if (tgt_vec_act(v, nd)) then
            n_av = n_av + 1_i32; v_act(n_av) = v
          end if
        end do
        call expand_hermitian_pos_to_full(ll, nv, n_pos, n_full, n_av, v_act, &
                                          l_pos(:, :, nd), l_full_nd)

        do c_idx = 1_i32, tree%node_nchild(nd)
          ch = tree%node_child(c_idx, nd)
          if (.not. node_has_t(ch)) cycle
          n_av = 0_i32
          do v = 1_i32, nv
            if (tgt_vec_act(v, ch)) then
              n_av = n_av + 1_i32; v_act(n_av) = v
            end if
          end do
          if (n_av == 0_i32) cycle
          dv = tree%node_ctr(:, ch) - tree%node_ctr(:, nd)
          call eval_regular_solid_harmonics(dv, ll, reg)
          do l = 0_i32, ll
            do m = 0_i32, l
              lm_p = flat_pos(l, m)
              do n = 0_i32, ll - l
                do q_m = -n, n
                  p_idx = flat_full(l + n, m + q_m)
                  coef  = reg(n, q_m)
                  do iv = 1_i32, n_av
                    v = v_act(iv)
                    l_pos(v, lm_p, ch) = l_pos(v, lm_p, ch) + coef * l_full_nd(v, p_idx)
                  end do
                end do
              end do
            end do
          end do
        end do
      end do
      !$omp end do
    end do
    deallocate(reg, l_full_nd, v_act)
    !$omp end parallel
    deallocate(mr, mi, src_vec_act, tgt_vec_act, node_has_m, node_has_t)
  end subroutine fmm_upward_m2l_downward

  ! Expand m >= 0 Hermitian solid-harmonic storage into full -l..l storage.
  pure subroutine expand_hermitian_pos_to_full(ll, nv, n_pos, n_full, n_av, v_act, pos_arr, full_arr)
    integer(i32), intent(in)  :: ll, nv, n_pos, n_full, n_av, v_act(nv)
    complex(dp),  intent(in)  :: pos_arr(nv, n_pos)
    complex(dp),  intent(out) :: full_arr(nv, n_full)
    integer(i32) :: l, m, iv, v, lm_p, jk_p, jk_m
    real(dp) :: sgn_m

    do l = 0_i32, ll
      jk_p = flat_full(l, 0_i32)
      lm_p = flat_pos(l, 0_i32)
      do iv = 1_i32, n_av
        v = v_act(iv)
        full_arr(v, jk_p) = pos_arr(v, lm_p)
      end do
      do m = 1_i32, l
        sgn_m = merge(-1.0_dp, 1.0_dp, mod(m, 2_i32) == 1_i32)
        lm_p  = flat_pos(l, m)
        jk_p  = flat_full(l,  m)
        jk_m  = flat_full(l, -m)
        do iv = 1_i32, n_av
          v = v_act(iv)
          full_arr(v, jk_p) = pos_arr(v, lm_p)
          full_arr(v, jk_m) = sgn_m * conjg(pos_arr(v, lm_p))
        end do
      end do
    end do
  end subroutine expand_hermitian_pos_to_full

  ! Collect unique active basin slots in a cell (fast O(1) path for interior/beta-sphere cells).
  pure subroutine collect_cell_slots(cell, slots_c, is_single, n_uniq, uniq_slots, filter_map)
    type(octree_cell_t), intent(in)  :: cell
    integer(i32),        intent(in)  :: slots_c(:)
    logical,             intent(out) :: is_single
    integer(i32),        intent(out) :: n_uniq, uniq_slots(:)
    integer(i32),        intent(in), optional :: filter_map(:)
    integer(i32) :: a, s, iu, max_u
    logical :: found

    n_uniq    = 0_i32
    max_u     = size(uniq_slots, kind=i32)
    is_single = (cell%state == CELL_STATE_INTERIOR .or. cell%cell_kind == CELL_KIND_BETA_SPHERE)
    if (size(slots_c) <= 0 .or. max_u <= 0_i32) return

    if (is_single) then
      s = slots_c(1)
      if (s <= 0_i32) return
      if (present(filter_map)) then
        if (filter_map(s) <= 0_i32) return
      end if
      n_uniq = 1_i32
      uniq_slots(1) = s
    else
      do a = 1_i32, size(slots_c)
        s = slots_c(a)
        if (s <= 0_i32) cycle
        if (present(filter_map)) then
          if (filter_map(s) <= 0_i32) cycle
        end if
        found = .false.
        do iu = 1_i32, n_uniq
          if (uniq_slots(iu) == s) then; found = .true.; exit; end if
        end do
        if (.not. found .and. n_uniq < max_u) then
          n_uniq = n_uniq + 1_i32
          uniq_slots(n_uniq) = s
        end if
      end do
    end if
  end subroutine collect_cell_slots

  ! Filter pair indices active on both cells ic and jc (contiguous column-major access, zero temporaries).
  pure subroutine collect_active_pairs(nc, n_pairs, ic, jc, cell_mask, pair_w, k_act, k_list, w_act)
    integer(i32), intent(in)  :: nc, n_pairs, ic, jc
    logical,      intent(in)  :: cell_mask(nc, n_pairs)
    real(dp),     intent(in)  :: pair_w(n_pairs)
    integer(i32), intent(out) :: k_act, k_list(n_pairs)
    real(dp),     intent(out) :: w_act(n_pairs)
    integer(i32) :: k

    k_act = 0_i32
    do k = 1_i32, n_pairs
      if (cell_mask(ic, k) .and. cell_mask(jc, k)) then
        k_act = k_act + 1_i32
        k_list(k_act) = k
        w_act(k_act)  = pair_w(k)
      end if
    end do
  end subroutine collect_active_pairs

  ! Compute P2M moment vector for a single point cloud slice (p0:p1) centered at ctr:
  ! accumulates into m_out(1:n_lm_pos) for points matching target_slot (or all slots if target_slot==0).
  pure subroutine accum_cell_p2m_single(tree, quad, ic, ctr, wf_cell, slot_cell, target_slot, m_out)
    type(cell_fmm_tree_t), intent(in)    :: tree
    type(quadrature_t),    intent(in)    :: quad
    integer(i32),          intent(in)    :: ic, target_slot
    real(dp),              intent(in)    :: ctr(3), wf_cell(:)
    integer(i32),          intent(in)    :: slot_cell(:)
    complex(dp),           intent(inout) :: m_out(tree%n_lm_pos)

    integer(i64) :: p0, p1, q
    integer(i32) :: a, npts_c, l, m, lm_p, ll
    real(dp) :: h, h_pow(0:tree%lmax), wv
    complex(dp) :: reg(0:tree%lmax, -tree%lmax:tree%lmax), acc

    p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
    npts_c = int(p1 - p0 + 1_i64, i32)
    if (npts_c <= 0_i32) return
    ll = tree%lmax

    if (tree%cell_is_intact(ic) .and. sum((ctr - tree%cell_ctr(:, ic))**2) <= 1.0e-28_dp) then
      h = quad%cells(ic)%side
      h_pow(0) = 1.0_dp
      do l = 1_i32, ll
        h_pow(l) = h_pow(l - 1_i32) * h
      end do
      do lm_p = 1_i32, tree%n_lm_pos
        acc = (0.0_dp, 0.0_dp)
        do a = 1_i32, npts_c
          if (target_slot == 0_i32 .or. slot_cell(a) == target_slot) then
            acc = acc + wf_cell(a) * tree%p2m_unit(lm_p, a)
          end if
        end do
        m_out(lm_p) = m_out(lm_p) + h_pow(tree%lm_pos_l(lm_p)) * acc
      end do
    else
      do a = 1_i32, npts_c
        if (target_slot /= 0_i32 .and. slot_cell(a) /= target_slot) cycle
        wv = wf_cell(a)
        if (abs(wv) <= 1.0e-30_dp) cycle
        q = p0 + int(a - 1_i32, i64)
        call eval_regular_solid_harmonics(quad%x(:, q) - ctr, ll, reg)
        lm_p = 0_i32
        do l = 0_i32, ll
          do m = 0_i32, l
            lm_p = lm_p + 1_i32
            m_out(lm_p) = m_out(lm_p) + wv * reg(l, m)
          end do
        end do
      end do
    end if
  end subroutine accum_cell_p2m_single

  ! Batched P2M moment accumulation over k_cnt active densities on cell ic:
  ! evaluates solid harmonics ONCE per point across all k_cnt densities!
  pure subroutine accum_cell_p2m_batch(tree, quad, ic, ctr, k_cnt, k_idx, wp, &
                                       slot_cell, target_slot, m_out)
    type(cell_fmm_tree_t), intent(in)    :: tree
    type(quadrature_t),    intent(in)    :: quad
    integer(i32),          intent(in)    :: ic, target_slot, k_cnt, k_idx(k_cnt)
    real(dp),              intent(in)    :: ctr(3), wp(:, :)
    integer(i32),          intent(in)    :: slot_cell(:)
    complex(dp),           intent(inout) :: m_out(tree%n_lm_pos, k_cnt)

    integer(i64) :: p0, p1, q
    integer(i32) :: a, npts_c, l, m, lm_p, ll, k, kk
    real(dp) :: h, h_pow(0:tree%lmax), wv, max_wv
    complex(dp) :: reg(0:tree%lmax, -tree%lmax:tree%lmax), reg_pos(tree%n_lm_pos), acc

    p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
    npts_c = int(p1 - p0 + 1_i64, i32)
    if (npts_c <= 0_i32 .or. k_cnt <= 0_i32) return
    ll = tree%lmax

    if (tree%cell_is_intact(ic) .and. sum((ctr - tree%cell_ctr(:, ic))**2) <= 1.0e-28_dp) then
      h = quad%cells(ic)%side
      h_pow(0) = 1.0_dp
      do l = 1_i32, ll
        h_pow(l) = h_pow(l - 1_i32) * h
      end do
      do k = 1_i32, k_cnt
        kk = k_idx(k)
        do lm_p = 1_i32, tree%n_lm_pos
          acc = (0.0_dp, 0.0_dp)
          do a = 1_i32, npts_c
            if (target_slot == 0_i32 .or. slot_cell(a) == target_slot) then
              acc = acc + wp(p0 + int(a - 1_i32, i64), kk) * tree%p2m_unit(lm_p, a)
            end if
          end do
          m_out(lm_p, k) = m_out(lm_p, k) + h_pow(tree%lm_pos_l(lm_p)) * acc
        end do
      end do
    else
      do a = 1_i32, npts_c
        if (target_slot /= 0_i32 .and. slot_cell(a) /= target_slot) cycle
        q = p0 + int(a - 1_i32, i64)
        max_wv = 0.0_dp
        do k = 1_i32, k_cnt
          max_wv = max(max_wv, abs(wp(q, k_idx(k))))
        end do
        if (max_wv <= 1.0e-30_dp) cycle
        call eval_regular_solid_harmonics(quad%x(:, q) - ctr, ll, reg)
        lm_p = 0_i32
        do l = 0_i32, ll
          do m = 0_i32, l
            lm_p = lm_p + 1_i32
            reg_pos(lm_p) = reg(l, m)
          end do
        end do
        do k = 1_i32, k_cnt
          wv = wp(q, k_idx(k))
          if (abs(wv) > 1.0e-30_dp) m_out(:, k) = m_out(:, k) + wv * reg_pos
        end do
      end do
    end if
  end subroutine accum_cell_p2m_batch

  ! Exact real contraction of two Hermitian solid-harmonic expansions (m >= 0 stored):
  !   Re sum_{l, m=-l..l} M_f(l,m) * L(l,m) = sum_l [ Re(M_l0 * L_l0) + 2 sum_{m=1..l} Re(M_lm * L_lm) ]
  pure real(dp) function contract_ml_pos(lmax, n_pos, nv, iv, mf_pos, l_node) result(val)
    integer(i32), intent(in) :: lmax, n_pos, nv, iv
    complex(dp),  intent(in) :: mf_pos(n_pos), l_node(nv, n_pos)
    integer(i32) :: l, m, idx
    real(dp) :: acc

    acc = 0.0_dp
    idx = 0_i32
    do l = 0_i32, lmax
      idx = idx + 1_i32
      acc = acc + real(mf_pos(idx) * l_node(iv, idx), dp)
      do m = 1_i32, l
        idx = idx + 1_i32
        acc = acc + 2.0_dp * real(mf_pos(idx) * l_node(iv, idx), dp)
      end do
    end do
    val = acc
  end function contract_ml_pos

  ! Single-density continuous-cell Coulomb matrix J_AB(f, g) via native Cell-Level Octree FMM.
  subroutine compute_cell_fmm_coulomb_matrix(quad, f_vals, g_vals, basin_ids, nb, j_matrix, err, &
                                             eps_fmm, kern_in, tree_in, max_batch_nd, max_mem_mb, &
                                             perf, slot_of_pt_in, mpi_ctx, src_basin_mask, same_fg)
    type(quadrature_t),       intent(in)    :: quad
    real(dp),                 intent(in)    :: f_vals(:), g_vals(:)
    integer(i64),             intent(in)    :: basin_ids(:)
    integer(i32),             intent(in)    :: nb
    real(dp),                 intent(out)   :: j_matrix(nb, nb)
    type(error_t),            intent(inout) :: err
    real(dp),                 intent(in),    optional :: eps_fmm
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(cell_fmm_tree_t),    target, intent(in), optional :: tree_in
    integer(i32),             intent(in),    optional :: max_batch_nd
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(perf_counters_t),    intent(inout), optional :: perf
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    logical,                  intent(in),    optional :: src_basin_mask(:), same_fg

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(cell_fmm_tree_t),    target  :: local_tree
    type(cell_fmm_tree_t),    pointer :: tree_ptr

    integer(i32) :: nc, nt, tid, rank, nprocs, b_cap, k_src, nb_my, b, b0, b1, d, iv
    integer(i32) :: il, nd, ci, ic, jc, sa, sb, ip, oid, neg_o, kind_id, n_cube, k_d2, n_b, bt, n_ext
    integer(i32) :: n_uniq, iu, tslot, err_loc, err_glob, istat, n_beta_u, ib_u, bs
    integer(i32), allocatable :: uniq_slots(:), beta_slot_of_cell(:), beta_cells(:)
    integer(i64) :: q, p0, p1, q0, q1, i, j, bytes_per_vec
    real(dp) :: eps, t0, t1, max_c, h, h5, inv_h, val1, val2, b_ctr(3), b_rad, dx, dy, dz, r, inv_r
    logical :: has_pou, both_int, is_single, is_same_fg
    integer(i32), allocatable :: slot_of_pt(:), my_basins(:), basin_to_vec(:)
    logical,      allocatable :: cell_active(:), cell_has_rep(:)
    real(dp),     allocatable :: wf(:), wg(:), f_eff(:), g_eff(:), j_tl(:,:,:)
    real(dp),     allocatable :: fa_p(:), gb_p(:), fb_p(:), ga_p(:)
    complex(dp),  allocatable :: m_pos(:,:,:), l_pos(:,:,:), mf_vec(:), mg_vec(:)
    type(beta_prep_cache_t), allocatable :: bcache(:)
    type(error_t) :: sync_err

    j_matrix = 0.0_dp
    if (nb <= 0_i32 .or. quad%nq <= 0_i64 .or. quad%ncells <= 0_i32) then
      call err%clear(); return
    end if
    if (size(f_vals, kind=i64) < quad%nq .or. size(g_vals, kind=i64) < quad%nq) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "f_vals/g_vals shorter than quadrature nq")
      return
    end if

    eps        = 5.0e-6_dp;         if (present(eps_fmm))      eps        = eps_fmm
    b_cap      = DEFAULT_VEC_BATCH; if (present(max_batch_nd)) b_cap      = max(1_i32, max_batch_nd)
    is_same_fg = .false.;           if (present(same_fg))      is_same_fg = same_fg

    rank = 0_i32; nprocs = 1_i32
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank = mpi_ctx%rank; nprocs = mpi_ctx%nprocs
      end if
    end if

    if (present(kern_in)) then
      kern_ptr => kern_in
    else
      call nearfield_kernel_init(quad%rule_order, local_kern, err)
      if (.not. err%is_ok()) return
      kern_ptr => local_kern
    end if

    if (present(tree_in)) then
      tree_ptr => tree_in
    else
      call cell_fmm_tree_build(quad, eps, local_tree, err)
      if (.not. err%is_ok()) return
      tree_ptr => local_tree
    end if

    if (present(max_mem_mb)) then
      if (max_mem_mb > 0_i64) then
        bytes_per_vec = max(1_i64, 48_i64 * int(tree_ptr%n_lm_pos, i64) * int(max(1_i32, tree_ptr%n_nodes), i64))
        b_cap = max(1_i32, min(b_cap, int(max(1_i64, (max_mem_mb * 1024_i64 * 1024_i64) / bytes_per_vec), i32)))
      end if
    end if

    nc = quad%ncells
    nt = max(1_i32, omp_max_threads_safe())
    n_cube  = kern_ptr%npts
    has_pou = allocated(quad%pou_w)

    allocate(slot_of_pt(quad%nq), cell_active(nc), cell_has_rep(nc), &
             wf(quad%nq), wg(quad%nq), f_eff(quad%nq), g_eff(quad%nq), &
             my_basins(nb), basin_to_vec(nb), j_tl(nb, nb, nt), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate cell_fmm workspace")
      return
    end if

    if (present(slot_of_pt_in)) then
      slot_of_pt = slot_of_pt_in(1:quad%nq)
    else
      call build_point_slot_map(quad%nq, quad%basin_id, quad%status, nb, basin_ids, slot_of_pt)
    end if

    !$omp parallel do default(none) shared(quad, wf, wg, f_vals, g_vals, f_eff, g_eff, has_pou) &
    !$omp private(q) schedule(static)
    do q = 1_i64, quad%nq
      wf(q) = quad%w(q) * f_vals(q)
      wg(q) = quad%w(q) * g_vals(q)
      if (has_pou) then
        f_eff(q) = f_vals(q) * quad%pou_w(q)
        g_eff(q) = g_vals(q) * quad%pou_w(q)
      else
        f_eff(q) = f_vals(q)
        g_eff(q) = g_vals(q)
      end if
    end do
    !$omp end parallel do

    !$omp parallel do default(none) shared(quad, nc, slot_of_pt, wf, wg, cell_active) &
    !$omp private(ic, p0, p1, q, max_c) schedule(static)
    do ic = 1_i32, nc
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      max_c = 0.0_dp
      do q = p0, p1
        if (slot_of_pt(q) > 0_i32) max_c = max(max_c, abs(wf(q)), abs(wg(q)))
      end do
      cell_active(ic) = (max_c > DEFAULT_SCREEN_TOL)
    end do
    !$omp end parallel do

    call symmetry_build_cell_rep_mask(nc, quad%cell_offsets, slot_of_pt, nb, &
                                      cell_has_rep, src_basin_mask)

    nb_my = 0_i32; k_src = 0_i32
    do b = 1_i32, nb
      if (present(src_basin_mask)) then
        if (.not. src_basin_mask(b)) cycle
      end if
      k_src = k_src + 1_i32
      if (mod(k_src - 1_i32, nprocs) == rank) then
        nb_my = nb_my + 1_i32
        my_basins(nb_my) = b
      end if
    end do

    j_tl = 0.0_dp

    ! =========================================================================
    ! 1. FAR-FIELD (list_far): Batched Cell-Level Solid-Harmonic FMM
    ! =========================================================================
    t0 = wall_time_sec()
    if (tree_ptr%n_far_dir > 0_i32 .and. nb_my > 0_i32) then
      b0 = 1_i32
      do while (b0 <= nb_my)
        b1 = min(nb_my, b0 + b_cap - 1_i32)
        d  = b1 - b0 + 1_i32
        basin_to_vec = 0_i32
        do iv = 1_i32, d
          basin_to_vec(my_basins(b0 + iv - 1_i32)) = iv
        end do

        allocate(m_pos(d, tree_ptr%n_lm_pos, tree_ptr%n_nodes), &
                 l_pos(d, tree_ptr%n_lm_pos, tree_ptr%n_nodes))
        m_pos = (0.0_dp, 0.0_dp)

        ! Leaf P2M for source density wg
        !$omp parallel default(none) &
        !$omp shared(tree_ptr, quad, wg, slot_of_pt, cell_active, basin_to_vec, d, nb, m_pos) &
        !$omp private(il, nd, ci, ic, p0, p1, sb, iv, n_uniq, iu, uniq_slots, is_single, tslot, mg_vec)
        allocate(mg_vec(tree_ptr%n_lm_pos), uniq_slots(nb))
        !$omp do schedule(dynamic, 16)
        do il = 1_i32, tree_ptr%n_leaves
          nd = tree_ptr%leaf_nodes(il)
          do ci = tree_ptr%node_cstart(nd), tree_ptr%node_cend(nd)
            ic = tree_ptr%perm_cells(ci)
            if (.not. cell_active(ic)) cycle
            p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
            if (p1 < p0) cycle

            call collect_cell_slots(quad%cells(ic), slot_of_pt(p0:p1), is_single, n_uniq, uniq_slots, basin_to_vec)
            do iu = 1_i32, n_uniq
              sb = uniq_slots(iu)
              iv = basin_to_vec(sb)
              tslot = merge(0_i32, sb, is_single)
              mg_vec = (0.0_dp, 0.0_dp)
              call accum_cell_p2m_single(tree_ptr, quad, ic, tree_ptr%node_ctr(:, nd), &
                                         wg(p0:p1), slot_of_pt(p0:p1), tslot, mg_vec)
              m_pos(iv, :, nd) = m_pos(iv, :, nd) + mg_vec
            end do
          end do
        end do
        !$omp end do
        deallocate(mg_vec, uniq_slots)
        !$omp end parallel

        call fmm_upward_m2l_downward(tree_ptr, d, m_pos, l_pos)
        if (present(perf)) perf%n_fmm_calls = perf%n_fmm_calls + 1_i64

        ! Leaf contraction against target density wf
        !$omp parallel default(none) &
        !$omp shared(tree_ptr, quad, wf, slot_of_pt, cell_active, my_basins, b0, d, nb, l_pos, j_tl) &
        !$omp private(tid, il, nd, ci, ic, p0, p1, sa, iv, b, n_uniq, iu, uniq_slots, is_single, tslot, mf_vec, val1)
        tid = omp_thread_num_safe() + 1_i32
        allocate(mf_vec(tree_ptr%n_lm_pos), uniq_slots(nb))
        !$omp do schedule(dynamic, 16)
        do il = 1_i32, tree_ptr%n_leaves
          nd = tree_ptr%leaf_nodes(il)
          do ci = tree_ptr%node_cstart(nd), tree_ptr%node_cend(nd)
            ic = tree_ptr%perm_cells(ci)
            if (.not. cell_active(ic)) cycle
            p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
            if (p1 < p0) cycle

            call collect_cell_slots(quad%cells(ic), slot_of_pt(p0:p1), is_single, n_uniq, uniq_slots)
            do iu = 1_i32, n_uniq
              sa = uniq_slots(iu)
              tslot = merge(0_i32, sa, is_single)
              mf_vec = (0.0_dp, 0.0_dp)
              call accum_cell_p2m_single(tree_ptr, quad, ic, tree_ptr%node_ctr(:, nd), &
                                         wf(p0:p1), slot_of_pt(p0:p1), tslot, mf_vec)
              do iv = 1_i32, d
                b = my_basins(b0 + iv - 1_i32)
                val1 = contract_ml_pos(tree_ptr%lmax, tree_ptr%n_lm_pos, d, iv, mf_vec, l_pos(:, :, nd))
                j_tl(sa, b, tid) = j_tl(sa, b, tid) + val1
              end do
            end do
          end do
        end do
        !$omp end do
        deallocate(mf_vec, uniq_slots)
        !$omp end parallel

        deallocate(m_pos, l_pos)
        b0 = b1 + 1_i32
      end do
    end if
    t1 = wall_time_sec()
    if (present(perf)) perf%t_fmm_solve = perf%t_fmm_solve + (t1 - t0)

    ! =========================================================================
    ! 2. PURE CONTINUOUS NEAR-FIELD + MID-FIELD (ZERO discrete subtraction!)
    ! =========================================================================
    t0 = wall_time_sec()

    ! Precompute spherical-harmonic expansions ONCE per unique beta-sphere cell
    allocate(beta_slot_of_cell(nc))
    beta_slot_of_cell = 0_i32
    n_beta_u = 0_i32
    do ip = 1_i32, tree_ptr%n_near_beta
      ic = tree_ptr%near_beta_ib(ip)
      if (beta_slot_of_cell(ic) == 0_i32 .and. cell_active(ic)) then
        n_beta_u = n_beta_u + 1_i32
        beta_slot_of_cell(ic) = n_beta_u
      end if
    end do
    allocate(beta_cells(max(1_i32, n_beta_u)), bcache(max(1_i32, n_beta_u)))
    if (n_beta_u > 0_i32) then
      do ic = 1_i32, nc
        if (beta_slot_of_cell(ic) > 0_i32) beta_cells(beta_slot_of_cell(ic)) = ic
      end do
      !$omp parallel do default(none) shared(n_beta_u, beta_cells, quad, kern_ptr, f_eff, g_eff, is_same_fg, bcache) &
      !$omp private(ib_u, ic, p0, p1, n_b, bt, b_rad) schedule(dynamic, 1)
      do ib_u = 1_i32, n_beta_u
        ic = beta_cells(ib_u)
        p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
        n_b = int(p1 - p0 + 1_i64, i32)
        bt  = beta_tier_from_npts(n_b)
        bcache(ib_u)%tier = 0_i32
        if (bt < 1_i32 .or. bt > BETA_N_TIERS) cycle
        if (.not. kern_ptr%beta_kerns(bt)%ready) cycle
        bcache(ib_u)%tier = bt
        b_rad = 0.5_dp * quad%cells(ic)%side
        allocate(bcache(ib_u)%flm(kern_ptr%beta_kerns(bt)%nylm, kern_ptr%beta_kerns(bt)%n_rad, 1), &
                 bcache(ib_u)%pref_in(kern_ptr%beta_kerns(bt)%nylm, kern_ptr%beta_kerns(bt)%n_pan, 1), &
                 bcache(ib_u)%suff_out(kern_ptr%beta_kerns(bt)%nylm, kern_ptr%beta_kerns(bt)%n_pan, 1), &
                 bcache(ib_u)%mom(kern_ptr%beta_kerns(bt)%nylm, 1))
        call beta_prep_potential(kern_ptr%beta_kerns(bt), b_rad, f_eff(p0:p1), &
                                 bcache(ib_u)%flm(:, :, 1), bcache(ib_u)%pref_in(:, :, 1), &
                                 bcache(ib_u)%suff_out(:, :, 1), bcache(ib_u)%mom(:, 1))
        if (.not. is_same_fg) then
          allocate(bcache(ib_u)%flm_g(kern_ptr%beta_kerns(bt)%nylm, kern_ptr%beta_kerns(bt)%n_rad), &
                   bcache(ib_u)%pref_in_g(kern_ptr%beta_kerns(bt)%nylm, kern_ptr%beta_kerns(bt)%n_pan), &
                   bcache(ib_u)%suff_out_g(kern_ptr%beta_kerns(bt)%nylm, kern_ptr%beta_kerns(bt)%n_pan), &
                   bcache(ib_u)%mom_g(kern_ptr%beta_kerns(bt)%nylm))
          call beta_prep_potential(kern_ptr%beta_kerns(bt), b_rad, g_eff(p0:p1), &
                                   bcache(ib_u)%flm_g, bcache(ib_u)%pref_in_g, &
                                   bcache(ib_u)%suff_out_g, bcache(ib_u)%mom_g)
        end if
      end do
      !$omp end parallel do
    end if

    !$omp parallel default(none) &
    !$omp shared(kern_ptr, tree_ptr, quad, f_vals, g_vals, wf, wg, f_eff, g_eff, slot_of_pt, &
    !$omp        cell_active, cell_has_rep, beta_slot_of_cell, bcache, j_tl, n_cube, rank, nprocs, is_same_fg) &
    !$omp private(tid, ip, ic, jc, oid, neg_o, kind_id, k_d2, p0, p1, q0, q1, sa, sb, h, h5, inv_h, &
    !$omp         d, val1, val2, fa_p, gb_p, fb_p, ga_p, both_int, bs, bt, n_ext, &
    !$omp         b_ctr, b_rad, i, j, dx, dy, dz, r, inv_r)
    tid = omp_thread_num_safe() + 1_i32
    allocate(fa_p(n_cube), gb_p(n_cube), fb_p(n_cube), ga_p(n_cube))

    ! 2a. Same-level touching intact cubes (exact exp_sum m_self, m_face, m_edge, m_vert)
    !$omp do schedule(dynamic, 32)
    do ip = rank + 1_i32, tree_ptr%n_near_same, nprocs
      ic = tree_ptr%near_same_ic(ip); jc = tree_ptr%near_same_jc(ip)
      if (.not. cell_active(ic) .or. .not. cell_active(jc)) cycle
      if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
      h  = quad%cells(ic)%side; h5 = (h * h) * (h * h) * h
      oid = tree_ptr%near_same_oid(ip); kind_id = kern_ptr%kind_of_oid(oid)
      both_int = (quad%cells(ic)%state == CELL_STATE_INTERIOR .and. &
                  quad%cells(jc)%state == CELL_STATE_INTERIOR)

      if (both_int) then
        sa = slot_of_pt(p0); sb = slot_of_pt(q0)
        if (sa <= 0_i32 .or. sb <= 0_i32) cycle
        if (kind_id == 0_i32) then
          j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + h5 * dot_product(f_eff(p0:p1), matmul(kern_ptr%m_self, g_eff(q0:q1)))
        else if (is_same_fg) then
          do d = 1_i32, n_cube
            fa_p(d) = f_eff(p0 + int(kern_ptr%perm_src(d, oid) - 1_i32, i64))
            gb_p(d) = f_eff(q0 + int(kern_ptr%perm_src(d, oid) - 1_i32, i64))
          end do
          select case (kind_id)
          case (1_i32); val1 = h5 * dot_product(fa_p, matmul(kern_ptr%m_face, gb_p))
          case (2_i32); val1 = h5 * dot_product(fa_p, matmul(kern_ptr%m_edge, gb_p))
          case default; val1 = h5 * dot_product(fa_p, matmul(kern_ptr%m_vert, gb_p))
          end select
          j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + val1
          j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + val1
        else
          neg_o = kern_ptr%neg_oid(oid)
          do d = 1_i32, n_cube
            fa_p(d) = f_eff(p0 + int(kern_ptr%perm_src(d, oid) - 1_i32, i64))
            gb_p(d) = g_eff(q0 + int(kern_ptr%perm_src(d, oid) - 1_i32, i64))
            fb_p(d) = f_eff(q0 + int(kern_ptr%perm_src(d, neg_o) - 1_i32, i64))
            ga_p(d) = g_eff(p0 + int(kern_ptr%perm_src(d, neg_o) - 1_i32, i64))
          end do
          select case (kind_id)
          case (1_i32)
            j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + h5 * dot_product(fa_p, matmul(kern_ptr%m_face, gb_p))
            j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + h5 * dot_product(fb_p, matmul(kern_ptr%m_face, ga_p))
          case (2_i32)
            j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + h5 * dot_product(fa_p, matmul(kern_ptr%m_edge, gb_p))
            j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + h5 * dot_product(fb_p, matmul(kern_ptr%m_edge, ga_p))
          case default
            j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + h5 * dot_product(fa_p, matmul(kern_ptr%m_vert, gb_p))
            j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + h5 * dot_product(fb_p, matmul(kern_ptr%m_vert, ga_p))
          end select
        end if
      else
        if (kind_id == 0_i32) then
          call accum_cube_pair_multibasin(n_cube, kern_ptr%m_self, h5, kern_ptr%perm_src(:, oid), &
                                          f_eff(p0:p1), g_eff(q0:q1), &
                                          slot_of_pt(p0:p1), slot_of_pt(q0:q1), j_tl(:, :, tid))
        else
          neg_o = kern_ptr%neg_oid(oid)
          select case (kind_id)
          case (1_i32)
            call accum_cube_pair_multibasin(n_cube, kern_ptr%m_face, h5, kern_ptr%perm_src(:, oid), &
                                            f_eff(p0:p1), g_eff(q0:q1), &
                                            slot_of_pt(p0:p1), slot_of_pt(q0:q1), j_tl(:, :, tid))
            call accum_cube_pair_multibasin(n_cube, kern_ptr%m_face, h5, kern_ptr%perm_src(:, neg_o), &
                                            f_eff(q0:q1), g_eff(p0:p1), &
                                            slot_of_pt(q0:q1), slot_of_pt(p0:p1), j_tl(:, :, tid))
          case (2_i32)
            call accum_cube_pair_multibasin(n_cube, kern_ptr%m_edge, h5, kern_ptr%perm_src(:, oid), &
                                            f_eff(p0:p1), g_eff(q0:q1), &
                                            slot_of_pt(p0:p1), slot_of_pt(q0:q1), j_tl(:, :, tid))
            call accum_cube_pair_multibasin(n_cube, kern_ptr%m_edge, h5, kern_ptr%perm_src(:, neg_o), &
                                            f_eff(q0:q1), g_eff(p0:p1), &
                                            slot_of_pt(q0:q1), slot_of_pt(p0:p1), j_tl(:, :, tid))
          case default
            call accum_cube_pair_multibasin(n_cube, kern_ptr%m_vert, h5, kern_ptr%perm_src(:, oid), &
                                            f_eff(p0:p1), g_eff(q0:q1), &
                                            slot_of_pt(p0:p1), slot_of_pt(q0:q1), j_tl(:, :, tid))
            call accum_cube_pair_multibasin(n_cube, kern_ptr%m_vert, h5, kern_ptr%perm_src(:, neg_o), &
                                            f_eff(q0:q1), g_eff(p0:p1), &
                                            slot_of_pt(q0:q1), slot_of_pt(p0:p1), j_tl(:, :, tid))
          end select
        end if
      end if
    end do
    !$omp end do

    ! 2b. Non-far beta-sphere pairs (using precomputed per-beta-sphere expansions!)
    !$omp do schedule(dynamic, 4)
    do ip = rank + 1_i32, tree_ptr%n_near_beta, nprocs
      ic = tree_ptr%near_beta_ib(ip); jc = tree_ptr%near_beta_ie(ip)
      if (.not. cell_active(ic) .or. .not. cell_active(jc)) cycle
      if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle
      bs = beta_slot_of_cell(ic)
      if (bs <= 0_i32) cycle
      bt = bcache(bs)%tier
      if (bt < 1_i32 .or. bt > BETA_N_TIERS) cycle
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      sa = slot_of_pt(p0)
      if (sa <= 0_i32) cycle
      b_ctr = 0.5_dp * (quad%cells(ic)%xmin + quad%cells(ic)%xmax)
      b_rad = 0.5_dp * quad%cells(ic)%side
      if (ic == jc) then
        j_tl(sa, sa, tid) = j_tl(sa, sa, tid) + &
          beta_sphere_self_coulomb_cont(kern_ptr%beta_kerns(bt), b_rad, f_eff(p0:p1), g_eff(p0:p1))
      else
        q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
        n_ext = int(q1 - q0 + 1_i64, i32)
        if (n_ext > 0_i32) then
          if (is_same_fg) then
            call beta_sphere_ext_coulomb_prepped_single(kern_ptr%beta_kerns(bt), b_ctr, b_rad, &
                                                        bcache(bs)%flm(:, :, 1), bcache(bs)%pref_in(:, :, 1), &
                                                        bcache(bs)%suff_out(:, :, 1), bcache(bs)%mom(:, 1), &
                                                        bcache(bs)%flm(:, :, 1), bcache(bs)%pref_in(:, :, 1), &
                                                        bcache(bs)%suff_out(:, :, 1), bcache(bs)%mom(:, 1), &
                                                        n_ext, quad%x(:, q0:q1), quad%w(q0:q1), &
                                                        f_vals(q0:q1), g_vals(q0:q1), &
                                                        slot_of_pt(q0:q1), sa, j_tl(:, :, tid))
          else
            call beta_sphere_ext_coulomb_prepped_single(kern_ptr%beta_kerns(bt), b_ctr, b_rad, &
                                                        bcache(bs)%flm(:, :, 1), bcache(bs)%pref_in(:, :, 1), &
                                                        bcache(bs)%suff_out(:, :, 1), bcache(bs)%mom(:, 1), &
                                                        bcache(bs)%flm_g, bcache(bs)%pref_in_g, &
                                                        bcache(bs)%suff_out_g, bcache(bs)%mom_g, &
                                                        n_ext, quad%x(:, q0:q1), quad%w(q0:q1), &
                                                        f_vals(q0:q1), g_vals(q0:q1), &
                                                        slot_of_pt(q0:q1), sa, j_tl(:, :, tid))
          end if
        end if
      end if
    end do
    !$omp end do

    ! 2c. Remaining touching pairs: cross-level cubes + Algoim excised cut-cells
    !$omp do schedule(dynamic, 4)
    do ip = rank + 1_i32, tree_ptr%n_near_gen, nprocs
      ic = tree_ptr%near_gen_ic(ip); jc = tree_ptr%near_gen_jc(ip)
      if (.not. cell_active(ic) .or. .not. cell_active(jc)) cycle
      if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle
      if (tree_ptr%cell_is_intact(ic) .and. tree_ptr%cell_is_intact(jc) .and. &
          quad%cells(ic)%state == CELL_STATE_INTERIOR .and. &
          quad%cells(jc)%state == CELL_STATE_INTERIOR .and. ic /= jc) then
        p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
        q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
        sa = slot_of_pt(p0); sb = slot_of_pt(q0)
        if (sa > 0_i32 .and. sb > 0_i32) then
          call eval_cross_level_cont_both(kern_ptr, quad, ic, jc, f_eff(p0:p1), g_eff(q0:q1), &
                                          f_eff(q0:q1), g_eff(p0:p1), val1, val2)
          j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + val1
          j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + val2
        end if
      else
        call eval_excised_pair_cont_single(quad, ic, jc, f_vals, g_vals, slot_of_pt, j_tl(:, :, tid))
      end if
    end do
    !$omp end do

    ! 2d. Mid-field canonical distance-2 intact cubes (ZERO sqrt/1/r evaluation!)
    !$omp do schedule(dynamic, 32)
    do ip = rank + 1_i32, tree_ptr%n_mid_d2, nprocs
      ic = tree_ptr%mid_d2_ic(ip); jc = tree_ptr%mid_d2_jc(ip)
      if (.not. cell_active(ic) .or. .not. cell_active(jc)) cycle
      if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
      inv_h = 1.0_dp / quad%cells(ic)%side
      k_d2  = tree_ptr%mid_d2_kind(ip)
      oid   = tree_ptr%mid_d2_oid(ip)
      both_int = (quad%cells(ic)%state == CELL_STATE_INTERIOR .and. &
                  quad%cells(jc)%state == CELL_STATE_INTERIOR)

      if (both_int) then
        sa = slot_of_pt(p0); sb = slot_of_pt(q0)
        if (sa <= 0_i32 .or. sb <= 0_i32) cycle
        if (is_same_fg) then
          do d = 1_i32, n_cube
            fa_p(d) = wf(p0 + int(tree_ptr%perm_d2(d, oid) - 1_i32, i64))
            gb_p(d) = wf(q0 + int(tree_ptr%perm_d2(d, oid) - 1_i32, i64))
          end do
          val1 = inv_h * dot_product(fa_p, matmul(tree_ptr%m_d2_invr(:, :, k_d2), gb_p))
          j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + val1
          j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + val1
        else
          do d = 1_i32, n_cube
            fa_p(d) = wf(p0 + int(tree_ptr%perm_d2(d, oid) - 1_i32, i64))
            ga_p(d) = wg(p0 + int(tree_ptr%perm_d2(d, oid) - 1_i32, i64))
            fb_p(d) = wf(q0 + int(tree_ptr%perm_d2(d, oid) - 1_i32, i64))
            gb_p(d) = wg(q0 + int(tree_ptr%perm_d2(d, oid) - 1_i32, i64))
          end do
          j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + inv_h * dot_product(fa_p, matmul(tree_ptr%m_d2_invr(:, :, k_d2), gb_p))
          j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + inv_h * dot_product(ga_p, matmul(tree_ptr%m_d2_invr(:, :, k_d2), fb_p))
        end if
      else
        call accum_cube_pair_multibasin(n_cube, tree_ptr%m_d2_invr(:, :, k_d2), inv_h, &
                                        tree_ptr%perm_d2(:, oid), wf(p0:p1), wg(q0:q1), &
                                        slot_of_pt(p0:p1), slot_of_pt(q0:q1), j_tl(:, :, tid))
        block
          integer(i32) :: a_d, b_d, pa_d, pb_d, sa_d, sb_d
          real(dp) :: f_b
          do b_d = 1_i32, n_cube
            pb_d = tree_ptr%perm_d2(b_d, oid); sb_d = slot_of_pt(q0 + int(pb_d - 1_i32, i64))
            if (sb_d <= 0_i32) cycle
            f_b = inv_h * wf(q0 + int(pb_d - 1_i32, i64))
            do a_d = 1_i32, n_cube
              pa_d = tree_ptr%perm_d2(a_d, oid); sa_d = slot_of_pt(p0 + int(pa_d - 1_i32, i64))
              if (sa_d <= 0_i32) cycle
              j_tl(sb_d, sa_d, tid) = j_tl(sb_d, sa_d, tid) + &
                (f_b * wg(p0 + int(pa_d - 1_i32, i64))) * tree_ptr%m_d2_invr(a_d, b_d, k_d2)
            end do
          end do
        end block
      end if
    end do
    !$omp end do

    ! 2e. Rare remaining non-touching mid-field pairs (SoA SIMD-vectorized for interior cubes!)
    !$omp do schedule(dynamic, 8)
    do ip = rank + 1_i32, tree_ptr%n_mid_gen, nprocs
      ic = tree_ptr%mid_gen_ic(ip); jc = tree_ptr%mid_gen_jc(ip)
      if (.not. cell_active(ic) .or. .not. cell_active(jc)) cycle
      if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
      both_int = (quad%cells(ic)%state == CELL_STATE_INTERIOR .and. &
                  quad%cells(jc)%state == CELL_STATE_INTERIOR)
      if (both_int) then
        sa = slot_of_pt(p0); sb = slot_of_pt(q0)
        if (sa <= 0_i32 .or. sb <= 0_i32) cycle
        block
          integer(i32) :: ni_m, a_m
          real(dp), allocatable :: xi_m(:), yi_m(:), zi_m(:), wfi_m(:), wgi_m(:)
          real(dp) :: xj, yj, zj, wfj, wgj, s1, s2
          ni_m = int(p1 - p0 + 1_i64, i32)
          allocate(xi_m(ni_m), yi_m(ni_m), zi_m(ni_m), wfi_m(ni_m), wgi_m(ni_m))
          do a_m = 1_i32, ni_m
            xi_m(a_m)  = quad%x(1, p0 + int(a_m - 1_i32, i64))
            yi_m(a_m)  = quad%x(2, p0 + int(a_m - 1_i32, i64))
            zi_m(a_m)  = quad%x(3, p0 + int(a_m - 1_i32, i64))
            wfi_m(a_m) = wf(p0 + int(a_m - 1_i32, i64))
            wgi_m(a_m) = wg(p0 + int(a_m - 1_i32, i64))
          end do
          val1 = 0.0_dp; val2 = 0.0_dp
          do j = q0, q1
            xj = quad%x(1, j); yj = quad%x(2, j); zj = quad%x(3, j)
            wfj = wf(j); wgj = wg(j)
            s1 = 0.0_dp; s2 = 0.0_dp
            do a_m = 1_i32, ni_m
              dx = xi_m(a_m) - xj; dy = yi_m(a_m) - yj; dz = zi_m(a_m) - zj
              inv_r = 1.0_dp / sqrt(dx*dx + dy*dy + dz*dz)
              s1 = s1 + wfi_m(a_m) * inv_r
              s2 = s2 + wgi_m(a_m) * inv_r
            end do
            val1 = val1 + wgj * s1
            val2 = val2 + wfj * s2
          end do
          j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + val1
          j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + val2
          deallocate(xi_m, yi_m, zi_m, wfi_m, wgi_m)
        end block
      else
        do i = p0, p1
          sa = slot_of_pt(i)
          if (sa <= 0_i32) cycle
          do j = q0, q1
            sb = slot_of_pt(j)
            if (sb <= 0_i32) cycle
            dx = quad%x(1, i) - quad%x(1, j)
            dy = quad%x(2, i) - quad%x(2, j)
            dz = quad%x(3, i) - quad%x(3, j)
            r  = sqrt(dx*dx + dy*dy + dz*dz)
            if (r > DIST_ZERO_TOL) then
              inv_r = 1.0_dp / r
              j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + wf(i) * wg(j) * inv_r
              j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + wf(j) * wg(i) * inv_r
            end if
          end do
        end do
      end if
    end do
    !$omp end do

    deallocate(fa_p, gb_p, fb_p, ga_p)
    !$omp end parallel
    t1 = wall_time_sec()
    if (present(perf)) perf%t_nearfield = perf%t_nearfield + (t1 - t0)

    do tid = 1_i32, nt
      j_matrix = j_matrix + j_tl(:, :, tid)
    end do

    if (nprocs > 1_i32) then
      err_loc = merge(0_i32, 1_i32, err%is_ok())
      call mpi_allreduce_max_i32(mpi_ctx, err_loc, err_glob, sync_err)
      if (err_glob == 0_i32 .and. sync_err%is_ok()) then
        call mpi_allreduce_sum_2d_dp(mpi_ctx, j_matrix, err)
      end if
    end if

    deallocate(slot_of_pt, cell_active, cell_has_rep, beta_slot_of_cell, beta_cells, bcache, &
               wf, wg, f_eff, g_eff, my_basins, basin_to_vec, j_tl)
    if (.not. present(tree_in)) call cell_fmm_tree_destroy(local_tree)
    call err%clear()
  end subroutine compute_cell_fmm_coulomb_matrix

  ! Batched multi-density continuous-cell Coulomb solver for K symmetric pair densities:
  !   out_mat(A, B) += sum_{k=1..K} pair_w(k) * int_A dr1 int_B dr2 p_k(r1) p_k(r2) / |r1 - r2|
  ! Shares ONE cell_fmm_tree_t, batches FMM across (basin, pair) vectors, and uses DGEMM across
  ! all active pairs simultaneously in near_same, mid_d2, and mid_gen!
  subroutine compute_cell_fmm_pair_batch_coulomb(quad, n_pairs, pair_vals, pair_w, basin_ids, nb, &
                                                 out_mat, err, eps_fmm, kern_in, tree_in, &
                                                 cell_mask_in, max_batch_nd, max_mem_mb, &
                                                 perf, slot_of_pt_in, src_basin_mask)
    type(quadrature_t),       intent(in)    :: quad
    integer(i32),             intent(in)    :: n_pairs, nb
    real(dp), target,         intent(in)    :: pair_vals(quad%nq, n_pairs)
    real(dp),                 intent(in)    :: pair_w(n_pairs)
    integer(i64),             intent(in)    :: basin_ids(:)
    real(dp),                 intent(inout) :: out_mat(nb, nb)
    type(error_t),            intent(inout) :: err
    real(dp),                 intent(in),    optional :: eps_fmm
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(cell_fmm_tree_t),    target, intent(in), optional :: tree_in
    logical,                  intent(in),    optional :: cell_mask_in(quad%ncells, n_pairs)
    integer(i32),             intent(in),    optional :: max_batch_nd
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(perf_counters_t),    intent(inout), optional :: perf
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    logical,                  intent(in),    optional :: src_basin_mask(:)

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(cell_fmm_tree_t),    target  :: local_tree
    type(cell_fmm_tree_t),    pointer :: tree_ptr

    integer(i32) :: nc, nt, tid, n_cube, b_cap, n_src, b, k, kk, k0, k1, nk, b0, b1, nbc, nv, iv
    integer(i32) :: il, nd, ci, ic, jc, sa, sb, ip, oid, kind_id, k_d2, d, k_act, n_b, bt, n_ext
    integer(i32) :: ni, nj, n_uniq, iu, tslot, istat, n_beta_u, ib_u, bs, kc_act
    integer(i32), allocatable :: uniq_slots(:), beta_slot_of_cell(:), beta_cells(:), kc_list(:)
    integer(i64) :: q, p0, p1, q0, q1, i, j, bytes_per_vec
    real(dp) :: eps, t0, t1, max_c, h, h5, inv_h, acc, val1, b_ctr(3), b_rad, dx, dy, dz, r
    logical :: has_pou, both_int, is_single
    integer(i32), allocatable :: slot_of_pt(:), src_basins(:), basin_to_loc(:), k_list(:)
    logical,      allocatable :: cell_mask(:,:), cell_has_rep(:), tgt_act(:,:)
    real(dp),     allocatable :: wp(:,:), j_tl(:,:,:), f_mat(:,:), g_mat(:,:), h_mat(:,:), w_act(:)
    real(dp),     allocatable, target :: f_eff_buf(:,:)
    real(dp),     pointer :: f_eff_ptr(:,:)
    real(dp),     allocatable :: fb_mat(:,:), fe_mat(:,:), g_invr(:,:), wf_i(:,:), wg_j(:,:)
    complex(dp),  allocatable :: m_pos(:,:,:), l_pos(:,:,:), m_cell(:,:)
    type(beta_prep_cache_t), allocatable :: bcache(:)

    if (n_pairs <= 0_i32 .or. nb <= 0_i32 .or. quad%nq <= 0_i64 .or. quad%ncells <= 0_i32) then
      call err%clear(); return
    end if

    eps   = 5.0e-6_dp;         if (present(eps_fmm))      eps   = eps_fmm
    b_cap = DEFAULT_VEC_BATCH; if (present(max_batch_nd)) b_cap = max(8_i32, max_batch_nd)

    if (present(kern_in)) then
      kern_ptr => kern_in
    else
      call nearfield_kernel_init(quad%rule_order, local_kern, err)
      if (.not. err%is_ok()) return
      kern_ptr => local_kern
    end if

    if (present(tree_in)) then
      tree_ptr => tree_in
    else
      call cell_fmm_tree_build(quad, eps, local_tree, err)
      if (.not. err%is_ok()) return
      tree_ptr => local_tree
    end if

    if (present(max_mem_mb)) then
      if (max_mem_mb > 0_i64) then
        bytes_per_vec = max(1_i64, 48_i64 * int(tree_ptr%n_lm_pos, i64) * int(max(1_i32, tree_ptr%n_nodes), i64))
        b_cap = max(1_i32, min(b_cap, int(max(1_i64, (max_mem_mb * 1024_i64 * 1024_i64) / bytes_per_vec), i32)))
      end if
    end if

    nc = quad%ncells
    nt = max(1_i32, omp_max_threads_safe())
    n_cube  = kern_ptr%npts
    has_pou = allocated(quad%pou_w)

    allocate(slot_of_pt(quad%nq), cell_mask(nc, n_pairs), cell_has_rep(nc), &
             wp(quad%nq, n_pairs), src_basins(nb), basin_to_loc(nb), j_tl(nb, nb, nt), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate cell_fmm batch workspace")
      return
    end if

    if (present(slot_of_pt_in)) then
      slot_of_pt = slot_of_pt_in(1:quad%nq)
    else
      call build_point_slot_map(quad%nq, quad%basin_id, quad%status, nb, basin_ids, slot_of_pt)
    end if

    if (has_pou) then
      allocate(f_eff_buf(quad%nq, n_pairs), stat=istat)
      if (istat /= 0) then
        deallocate(slot_of_pt, cell_mask, cell_has_rep, wp, src_basins, basin_to_loc, j_tl)
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate cell_fmm f_eff workspace")
        return
      end if
      !$omp parallel do default(none) shared(quad, n_pairs, pair_vals, wp, f_eff_buf) private(k, q) schedule(static)
      do k = 1_i32, n_pairs
        do q = 1_i64, quad%nq
          wp(q, k)        = quad%w(q) * pair_vals(q, k)
          f_eff_buf(q, k) = pair_vals(q, k) * quad%pou_w(q)
        end do
      end do
      !$omp end parallel do
      f_eff_ptr => f_eff_buf
    else
      !$omp parallel do default(none) shared(quad, n_pairs, pair_vals, wp) private(k, q) schedule(static)
      do k = 1_i32, n_pairs
        do q = 1_i64, quad%nq
          wp(q, k) = quad%w(q) * pair_vals(q, k)
        end do
      end do
      !$omp end parallel do
      f_eff_ptr => pair_vals
    end if

    if (present(cell_mask_in)) then
      cell_mask = cell_mask_in
    else
      !$omp parallel do default(none) shared(quad, nc, n_pairs, slot_of_pt, wp, cell_mask) &
      !$omp private(k, ic, p0, p1, q, max_c) schedule(static)
      do k = 1_i32, n_pairs
        do ic = 1_i32, nc
          p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
          max_c = 0.0_dp
          do q = p0, p1
            if (slot_of_pt(q) > 0_i32) max_c = max(max_c, abs(wp(q, k)))
          end do
          cell_mask(ic, k) = (max_c > DEFAULT_SCREEN_TOL)
        end do
      end do
      !$omp end parallel do
    end if

    call symmetry_build_cell_rep_mask(nc, quad%cell_offsets, slot_of_pt, nb, &
                                      cell_has_rep, src_basin_mask)

    n_src = 0_i32
    do b = 1_i32, nb
      if (present(src_basin_mask)) then
        if (.not. src_basin_mask(b)) cycle
      end if
      n_src = n_src + 1_i32
      src_basins(n_src) = b
    end do

    j_tl = 0.0_dp

    ! =========================================================================
    ! 1. FAR-FIELD (list_far): Batched across (pair, src_basin) vectors
    ! =========================================================================
    t0 = wall_time_sec()
    if (tree_ptr%n_far_dir > 0_i32 .and. n_src > 0_i32) then
      nk = max(1_i32, b_cap / max(1_i32, n_src))
      k0 = 1_i32
      do while (k0 <= n_pairs)
        k1 = min(n_pairs, k0 + nk - 1_i32)
        b0 = 1_i32
        do while (b0 <= n_src)
          b1  = min(n_src, b0 + max(1_i32, b_cap / (k1 - k0 + 1_i32)) - 1_i32)
          nbc = b1 - b0 + 1_i32
          nv  = nbc * (k1 - k0 + 1_i32)

          basin_to_loc = 0_i32
          do b = 1_i32, nbc
            basin_to_loc(src_basins(b0 + b - 1_i32)) = b
          end do

          allocate(m_pos(nv, tree_ptr%n_lm_pos, tree_ptr%n_nodes), &
                   l_pos(nv, tree_ptr%n_lm_pos, tree_ptr%n_nodes), &
                   tgt_act(nv, tree_ptr%n_nodes))
          m_pos   = (0.0_dp, 0.0_dp)
          tgt_act = .false.

          ! Propagate exact per-pair target subtree activity mask bottom-up (skips empty target nodes!)
          block
            integer(i32) :: idx_t, nd_t, ch_t, c_t, ci_t, ic_t
            do idx_t = tree_ptr%n_nodes, 1_i32, -1_i32
              nd_t = tree_ptr%bfs_order(idx_t)
              if (tree_ptr%node_is_leaf(nd_t)) then
                do ci_t = tree_ptr%node_cstart(nd_t), tree_ptr%node_cend(nd_t)
                  ic_t = tree_ptr%perm_cells(ci_t)
                  do kk = k0, k1
                    if (cell_mask(ic_t, kk)) then
                      k = kk - k0 + 1_i32
                      tgt_act((k - 1_i32) * nbc + 1_i32 : k * nbc, nd_t) = .true.
                    end if
                  end do
                end do
              else
                do c_t = 1_i32, tree_ptr%node_nchild(nd_t)
                  ch_t = tree_ptr%node_child(c_t, nd_t)
                  tgt_act(:, nd_t) = tgt_act(:, nd_t) .or. tgt_act(:, ch_t)
                end do
              end if
            end do
          end block

          ! Leaf P2M for all (k in k0..k1, b in b0..b1) evaluating solid harmonics ONCE per point!
          !$omp parallel default(none) &
          !$omp shared(tree_ptr, quad, wp, slot_of_pt, cell_mask, basin_to_loc, k0, k1, nbc, nb, m_pos) &
          !$omp private(il, nd, ci, ic, p0, p1, sb, b, k, kk, iv, n_uniq, iu, uniq_slots, is_single, &
          !$omp         tslot, m_cell, kc_act, kc_list)
          allocate(m_cell(tree_ptr%n_lm_pos, k1 - k0 + 1_i32), uniq_slots(nb), kc_list(k1 - k0 + 1_i32))
          !$omp do schedule(dynamic, 16)
          do il = 1_i32, tree_ptr%n_leaves
            nd = tree_ptr%leaf_nodes(il)
            do ci = tree_ptr%node_cstart(nd), tree_ptr%node_cend(nd)
              ic = tree_ptr%perm_cells(ci)
              p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
              if (p1 < p0) cycle

              kc_act = 0_i32
              do kk = k0, k1
                if (cell_mask(ic, kk)) then
                  kc_act = kc_act + 1_i32
                  kc_list(kc_act) = kk
                end if
              end do
              if (kc_act == 0_i32) cycle

              call collect_cell_slots(quad%cells(ic), slot_of_pt(p0:p1), is_single, n_uniq, uniq_slots, basin_to_loc)
              do iu = 1_i32, n_uniq
                sb    = uniq_slots(iu)
                b     = basin_to_loc(sb)
                tslot = merge(0_i32, sb, is_single)
                m_cell(:, 1:kc_act) = (0.0_dp, 0.0_dp)
                call accum_cell_p2m_batch(tree_ptr, quad, ic, tree_ptr%node_ctr(:, nd), &
                                          kc_act, kc_list(1:kc_act), wp, slot_of_pt(p0:p1), &
                                          tslot, m_cell(:, 1:kc_act))
                do k = 1_i32, kc_act
                  kk = kc_list(k)
                  iv = b + (kk - k0) * nbc
                  m_pos(iv, :, nd) = m_pos(iv, :, nd) + m_cell(:, k)
                end do
              end do
            end do
          end do
          !$omp end do
          deallocate(m_cell, uniq_slots, kc_list)
          !$omp end parallel

          call fmm_upward_m2l_downward(tree_ptr, nv, m_pos, l_pos, tgt_vec_act_in=tgt_act)
          if (present(perf)) perf%n_fmm_calls = perf%n_fmm_calls + 1_i64

          ! Leaf contraction: J(sa, sb) += sum_{kk=k0..k1} pair_w(kk) * Re(dot(M(sa, kk), L(sb, kk)))
          !$omp parallel default(none) &
          !$omp shared(tree_ptr, quad, wp, pair_w, slot_of_pt, cell_mask, src_basins, b0, nbc, nb, nv, k0, k1, l_pos, j_tl) &
          !$omp private(tid, il, nd, ci, ic, p0, p1, sa, sb, b, k, kk, iv, n_uniq, iu, uniq_slots, is_single, &
          !$omp         tslot, m_cell, kc_act, kc_list, val1)
          tid = omp_thread_num_safe() + 1_i32
          allocate(m_cell(tree_ptr%n_lm_pos, k1 - k0 + 1_i32), uniq_slots(nb), kc_list(k1 - k0 + 1_i32))
          !$omp do schedule(dynamic, 16)
          do il = 1_i32, tree_ptr%n_leaves
            nd = tree_ptr%leaf_nodes(il)
            do ci = tree_ptr%node_cstart(nd), tree_ptr%node_cend(nd)
              ic = tree_ptr%perm_cells(ci)
              p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
              if (p1 < p0) cycle

              kc_act = 0_i32
              do kk = k0, k1
                if (cell_mask(ic, kk)) then
                  kc_act = kc_act + 1_i32
                  kc_list(kc_act) = kk
                end if
              end do
              if (kc_act == 0_i32) cycle

              call collect_cell_slots(quad%cells(ic), slot_of_pt(p0:p1), is_single, n_uniq, uniq_slots)
              do iu = 1_i32, n_uniq
                sa    = uniq_slots(iu)
                tslot = merge(0_i32, sa, is_single)
                m_cell(:, 1:kc_act) = (0.0_dp, 0.0_dp)
                call accum_cell_p2m_batch(tree_ptr, quad, ic, tree_ptr%node_ctr(:, nd), &
                                          kc_act, kc_list(1:kc_act), wp, slot_of_pt(p0:p1), &
                                          tslot, m_cell(:, 1:kc_act))
                do k = 1_i32, kc_act
                  kk = kc_list(k)
                  do b = 1_i32, nbc
                    sb = src_basins(b0 + b - 1_i32)
                    iv = b + (kk - k0) * nbc
                    val1 = contract_ml_pos(tree_ptr%lmax, tree_ptr%n_lm_pos, nv, iv, m_cell(:, k), l_pos(:, :, nd))
                    j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + pair_w(kk) * val1
                  end do
                end do
              end do
            end do
          end do
          !$omp end do
          deallocate(m_cell, uniq_slots, kc_list)
          !$omp end parallel

          deallocate(m_pos, l_pos, tgt_act)
          b0 = b1 + 1_i32
        end do
        k0 = k1 + 1_i32
      end do
    end if
    t1 = wall_time_sec()
    if (present(perf)) perf%t_fmm_solve = perf%t_fmm_solve + (t1 - t0)

    ! =========================================================================
    ! 2. PURE CONTINUOUS BATCHED NEAR-FIELD + MID-FIELD (DGEMM across all K pairs!)
    ! =========================================================================
    t0 = wall_time_sec()

    ! Precompute spherical-harmonic expansions ONCE per unique beta-sphere cell across all n_pairs!
    allocate(beta_slot_of_cell(nc))
    beta_slot_of_cell = 0_i32
    n_beta_u = 0_i32
    do ip = 1_i32, tree_ptr%n_near_beta
      ic = tree_ptr%near_beta_ib(ip)
      if (beta_slot_of_cell(ic) == 0_i32) then
        n_beta_u = n_beta_u + 1_i32
        beta_slot_of_cell(ic) = n_beta_u
      end if
    end do
    allocate(beta_cells(max(1_i32, n_beta_u)), bcache(max(1_i32, n_beta_u)))
    if (n_beta_u > 0_i32) then
      do ic = 1_i32, nc
        if (beta_slot_of_cell(ic) > 0_i32) beta_cells(beta_slot_of_cell(ic)) = ic
      end do
      !$omp parallel do default(none) shared(n_beta_u, beta_cells, quad, kern_ptr, n_pairs, f_eff_ptr, bcache) &
      !$omp private(ib_u, ic, p0, p1, n_b, bt, b_rad, fb_mat) schedule(dynamic, 1)
      do ib_u = 1_i32, n_beta_u
        ic = beta_cells(ib_u)
        p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
        n_b = int(p1 - p0 + 1_i64, i32)
        bt  = beta_tier_from_npts(n_b)
        bcache(ib_u)%tier = 0_i32
        if (bt < 1_i32 .or. bt > BETA_N_TIERS) cycle
        if (.not. kern_ptr%beta_kerns(bt)%ready) cycle
        bcache(ib_u)%tier = bt
        b_rad = 0.5_dp * quad%cells(ic)%side
        allocate(fb_mat(n_b, n_pairs), &
                 bcache(ib_u)%flm(kern_ptr%beta_kerns(bt)%nylm, kern_ptr%beta_kerns(bt)%n_rad, n_pairs), &
                 bcache(ib_u)%pref_in(kern_ptr%beta_kerns(bt)%nylm, kern_ptr%beta_kerns(bt)%n_pan, n_pairs), &
                 bcache(ib_u)%suff_out(kern_ptr%beta_kerns(bt)%nylm, kern_ptr%beta_kerns(bt)%n_pan, n_pairs), &
                 bcache(ib_u)%mom(kern_ptr%beta_kerns(bt)%nylm, n_pairs))
        fb_mat = f_eff_ptr(p0:p1, 1:n_pairs)
        call beta_prep_potential_batch(kern_ptr%beta_kerns(bt), b_rad, n_pairs, fb_mat, &
                                       bcache(ib_u)%flm, bcache(ib_u)%pref_in, &
                                       bcache(ib_u)%suff_out, bcache(ib_u)%mom)
        deallocate(fb_mat)
      end do
      !$omp end parallel do
    end if

    !$omp parallel default(none) &
    !$omp shared(kern_ptr, tree_ptr, quad, nc, n_pairs, pair_vals, f_eff_ptr, pair_w, wp, &
    !$omp        cell_mask, cell_has_rep, beta_slot_of_cell, bcache, slot_of_pt, j_tl, n_cube) &
    !$omp private(tid, ip, ic, jc, oid, kind_id, k_d2, p0, p1, q0, q1, sa, sb, h, h5, inv_h, d, k, kk, &
    !$omp         k_act, acc, val1, both_int, f_mat, g_mat, h_mat, w_act, k_list, &
    !$omp         fe_mat, bs, bt, n_ext, b_ctr, b_rad, ni, nj, i, j, dx, dy, dz, r, g_invr, wf_i, wg_j)
    tid = omp_thread_num_safe() + 1_i32
    allocate(f_mat(n_cube, n_pairs), g_mat(n_cube, n_pairs), h_mat(n_cube, n_pairs), &
             w_act(n_pairs), k_list(n_pairs))

    ! 2a. Same-level touching intact cubes (batched DGEMM!)
    !$omp do schedule(dynamic, 32)
    do ip = 1_i32, tree_ptr%n_near_same
      ic = tree_ptr%near_same_ic(ip); jc = tree_ptr%near_same_jc(ip)
      if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle
      call collect_active_pairs(nc, n_pairs, ic, jc, cell_mask, pair_w, k_act, k_list, w_act)
      if (k_act == 0_i32) cycle

      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
      h  = quad%cells(ic)%side; h5 = (h * h) * (h * h) * h
      oid = tree_ptr%near_same_oid(ip); kind_id = kern_ptr%kind_of_oid(oid)
      both_int = (quad%cells(ic)%state == CELL_STATE_INTERIOR .and. &
                  quad%cells(jc)%state == CELL_STATE_INTERIOR)

      if (kind_id == 0_i32) then
        do k = 1_i32, k_act
          f_mat(1:n_cube, k) = f_eff_ptr(p0:p1, k_list(k))
        end do
        if (both_int) then
          sa = slot_of_pt(p0); sb = slot_of_pt(q0)
          if (sa > 0_i32 .and. sb > 0_i32) then
            call dgemm('N', 'N', int(n_cube), int(k_act), int(n_cube), 1.0_dp, &
                       kern_ptr%m_self, int(n_cube), f_mat, int(n_cube), 0.0_dp, h_mat, int(n_cube))
            acc = 0.0_dp
            do k = 1_i32, k_act
              acc = acc + w_act(k) * dot_product(f_mat(1:n_cube, k), h_mat(1:n_cube, k))
            end do
            j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + h5 * acc
          end if
        else
          call accum_cube_pair_multibasin_batch(n_cube, kern_ptr%m_self, h5, kern_ptr%perm_src(:, oid), &
                                                k_act, f_mat(:, 1:k_act), f_mat(:, 1:k_act), &
                                                w_act(1:k_act), slot_of_pt(p0:p1), slot_of_pt(q0:q1), &
                                                .true., j_tl(:, :, tid))
        end if
      else
        do k = 1_i32, k_act
          kk = k_list(k)
          do d = 1_i32, n_cube
            f_mat(d, k) = f_eff_ptr(p0 + int(kern_ptr%perm_src(d, oid) - 1_i32, i64), kk)
            g_mat(d, k) = f_eff_ptr(q0 + int(kern_ptr%perm_src(d, oid) - 1_i32, i64), kk)
          end do
        end do
        if (both_int) then
          sa = slot_of_pt(p0); sb = slot_of_pt(q0)
          if (sa > 0_i32 .and. sb > 0_i32) then
            select case (kind_id)
            case (1_i32)
              call dgemm('N', 'N', int(n_cube), int(k_act), int(n_cube), 1.0_dp, &
                         kern_ptr%m_face, int(n_cube), g_mat, int(n_cube), 0.0_dp, h_mat, int(n_cube))
            case (2_i32)
              call dgemm('N', 'N', int(n_cube), int(k_act), int(n_cube), 1.0_dp, &
                         kern_ptr%m_edge, int(n_cube), g_mat, int(n_cube), 0.0_dp, h_mat, int(n_cube))
            case default
              call dgemm('N', 'N', int(n_cube), int(k_act), int(n_cube), 1.0_dp, &
                         kern_ptr%m_vert, int(n_cube), g_mat, int(n_cube), 0.0_dp, h_mat, int(n_cube))
            end select
            acc = 0.0_dp
            do k = 1_i32, k_act
              acc = acc + w_act(k) * dot_product(f_mat(1:n_cube, k), h_mat(1:n_cube, k))
            end do
            j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + h5 * acc
            j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + h5 * acc
          end if
        else
          select case (kind_id)
          case (1_i32)
            call accum_cube_pair_multibasin_batch(n_cube, kern_ptr%m_face, h5, kern_ptr%perm_src(:, oid), &
                                                  k_act, f_mat(:, 1:k_act), g_mat(:, 1:k_act), &
                                                  w_act(1:k_act), slot_of_pt(p0:p1), slot_of_pt(q0:q1), &
                                                  .false., j_tl(:, :, tid))
          case (2_i32)
            call accum_cube_pair_multibasin_batch(n_cube, kern_ptr%m_edge, h5, kern_ptr%perm_src(:, oid), &
                                                  k_act, f_mat(:, 1:k_act), g_mat(:, 1:k_act), &
                                                  w_act(1:k_act), slot_of_pt(p0:p1), slot_of_pt(q0:q1), &
                                                  .false., j_tl(:, :, tid))
          case default
            call accum_cube_pair_multibasin_batch(n_cube, kern_ptr%m_vert, h5, kern_ptr%perm_src(:, oid), &
                                                  k_act, f_mat(:, 1:k_act), g_mat(:, 1:k_act), &
                                                  w_act(1:k_act), slot_of_pt(p0:p1), slot_of_pt(q0:q1), &
                                                  .false., j_tl(:, :, tid))
          end select
        end if
      end if
    end do
    !$omp end do

    ! 2b. Non-far beta-sphere pairs (using precomputed per-beta-sphere expansions + BLAS-3 DGEMM!)
    !$omp do schedule(dynamic, 4)
    do ip = 1_i32, tree_ptr%n_near_beta
      ic = tree_ptr%near_beta_ib(ip); jc = tree_ptr%near_beta_ie(ip)
      if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle
      call collect_active_pairs(nc, n_pairs, ic, jc, cell_mask, pair_w, k_act, k_list, w_act)
      if (k_act == 0_i32) cycle
      bs = beta_slot_of_cell(ic)
      if (bs <= 0_i32) cycle
      bt = bcache(bs)%tier
      if (bt < 1_i32 .or. bt > BETA_N_TIERS) cycle
      p0 = quad%cell_offsets(ic)
      sa = slot_of_pt(p0)
      if (sa <= 0_i32) cycle
      b_ctr = 0.5_dp * (quad%cells(ic)%xmin + quad%cells(ic)%xmax)
      b_rad = 0.5_dp * quad%cells(ic)%side
      if (ic == jc) then
        j_tl(sa, sa, tid) = j_tl(sa, sa, tid) + &
          beta_sphere_self_coulomb_prepped_batch(kern_ptr%beta_kerns(bt), b_rad, k_act, &
                                                 k_list(1:k_act), bcache(bs)%flm, w_act(1:k_act))
      else
        q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
        n_ext = int(q1 - q0 + 1_i64, i32)
        if (n_ext > 0_i32) then
          allocate(fe_mat(n_ext, k_act))
          do k = 1_i32, k_act
            fe_mat(:, k) = pair_vals(q0:q1, k_list(k))
          end do
          call beta_sphere_ext_coulomb_prepped_batch(kern_ptr%beta_kerns(bt), b_ctr, b_rad, n_ext, &
                                                     quad%x(:, q0:q1), quad%w(q0:q1), &
                                                     slot_of_pt(q0:q1), sa, k_act, k_list(1:k_act), &
                                                     bcache(bs)%flm, bcache(bs)%pref_in, &
                                                     bcache(bs)%suff_out, bcache(bs)%mom, &
                                                     fe_mat, w_act(1:k_act), j_tl(:, :, tid))
          deallocate(fe_mat)
        end if
      end if
    end do
    !$omp end do

    ! 2c. Remaining touching pairs (cross-level cubes + excised cut-cells)
    !$omp do schedule(dynamic, 4)
    do ip = 1_i32, tree_ptr%n_near_gen
      ic = tree_ptr%near_gen_ic(ip); jc = tree_ptr%near_gen_jc(ip)
      if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle
      call collect_active_pairs(nc, n_pairs, ic, jc, cell_mask, pair_w, k_act, k_list, w_act)
      if (k_act == 0_i32) cycle

      if (tree_ptr%cell_is_intact(ic) .and. tree_ptr%cell_is_intact(jc) .and. &
          quad%cells(ic)%state == CELL_STATE_INTERIOR .and. &
          quad%cells(jc)%state == CELL_STATE_INTERIOR .and. ic /= jc) then
        p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
        q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
        sa = slot_of_pt(p0); sb = slot_of_pt(q0)
        if (sa > 0_i32 .and. sb > 0_i32) then
          do k = 1_i32, k_act
            kk = k_list(k)
            f_mat(1:n_cube, k) = f_eff_ptr(p0:p1, kk)
            g_mat(1:n_cube, k) = f_eff_ptr(q0:q1, kk)
          end do
          call eval_cross_level_cont_batch(kern_ptr, quad, ic, jc, k_act, &
                                           f_mat(:, 1:k_act), g_mat(:, 1:k_act), w_act(1:k_act), acc)
          j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + acc
          j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + acc
        end if
      else
        call eval_excised_pair_cont_batch(quad, ic, jc, n_pairs, pair_vals, k_act, &
                                          k_list(1:k_act), w_act(1:k_act), slot_of_pt, j_tl(:, :, tid))
      end if
    end do
    !$omp end do

    ! 2d. Mid-field canonical distance-2 intact cubes (batched DGEMM across all active pairs!)
    !$omp do schedule(dynamic, 32)
    do ip = 1_i32, tree_ptr%n_mid_d2
      ic = tree_ptr%mid_d2_ic(ip); jc = tree_ptr%mid_d2_jc(ip)
      if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle
      call collect_active_pairs(nc, n_pairs, ic, jc, cell_mask, pair_w, k_act, k_list, w_act)
      if (k_act == 0_i32) cycle

      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
      inv_h = 1.0_dp / quad%cells(ic)%side
      k_d2  = tree_ptr%mid_d2_kind(ip)
      oid   = tree_ptr%mid_d2_oid(ip)
      both_int = (quad%cells(ic)%state == CELL_STATE_INTERIOR .and. &
                  quad%cells(jc)%state == CELL_STATE_INTERIOR)

      do k = 1_i32, k_act
        kk = k_list(k)
        do d = 1_i32, n_cube
          f_mat(d, k) = wp(p0 + int(tree_ptr%perm_d2(d, oid) - 1_i32, i64), kk)
          g_mat(d, k) = wp(q0 + int(tree_ptr%perm_d2(d, oid) - 1_i32, i64), kk)
        end do
      end do
      if (both_int) then
        sa = slot_of_pt(p0); sb = slot_of_pt(q0)
        if (sa > 0_i32 .and. sb > 0_i32) then
          call dgemm('N', 'N', int(n_cube), int(k_act), int(n_cube), 1.0_dp, &
                     tree_ptr%m_d2_invr(:, :, k_d2), int(n_cube), g_mat, int(n_cube), 0.0_dp, h_mat, int(n_cube))
          acc = 0.0_dp
          do k = 1_i32, k_act
            acc = acc + w_act(k) * dot_product(f_mat(1:n_cube, k), h_mat(1:n_cube, k))
          end do
          j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + inv_h * acc
          j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + inv_h * acc
        end if
      else
        call accum_cube_pair_multibasin_batch(n_cube, tree_ptr%m_d2_invr(:, :, k_d2), inv_h, &
                                              tree_ptr%perm_d2(:, oid), k_act, &
                                              f_mat(:, 1:k_act), g_mat(:, 1:k_act), &
                                              w_act(1:k_act), slot_of_pt(p0:p1), slot_of_pt(q0:q1), &
                                              .false., j_tl(:, :, tid))
      end if
    end do
    !$omp end do

    ! 2e. Rare remaining non-touching mid-field pairs: compute 1/r matrix ONCE and contract all K pairs via DGEMM!
    !$omp do schedule(dynamic, 8)
    do ip = 1_i32, tree_ptr%n_mid_gen
      ic = tree_ptr%mid_gen_ic(ip); jc = tree_ptr%mid_gen_jc(ip)
      if (.not. cell_has_rep(ic) .and. .not. cell_has_rep(jc)) cycle
      call collect_active_pairs(nc, n_pairs, ic, jc, cell_mask, pair_w, k_act, k_list, w_act)
      if (k_act == 0_i32) cycle
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      q0 = quad%cell_offsets(jc); q1 = quad%cell_offsets(jc + 1_i32) - 1_i64
      ni = int(p1 - p0 + 1_i64, i32)
      nj = int(q1 - q0 + 1_i64, i32)
      if (ni <= 0_i32 .or. nj <= 0_i32) cycle

      both_int = (quad%cells(ic)%state == CELL_STATE_INTERIOR .and. &
                  quad%cells(jc)%state == CELL_STATE_INTERIOR)
      if (both_int) then
        sa = slot_of_pt(p0); sb = slot_of_pt(q0)
        if (sa <= 0_i32 .or. sb <= 0_i32) cycle
        allocate(g_invr(ni, nj), wf_i(ni, k_act), wg_j(nj, k_act))
        block
          integer(i32) :: a_m, b_m
          real(dp) :: xi_m(ni), yi_m(ni), zi_m(ni), xj, yj, zj
          do a_m = 1_i32, ni
            xi_m(a_m) = quad%x(1, p0 + int(a_m - 1_i32, i64))
            yi_m(a_m) = quad%x(2, p0 + int(a_m - 1_i32, i64))
            zi_m(a_m) = quad%x(3, p0 + int(a_m - 1_i32, i64))
          end do
          do b_m = 1_i32, nj
            xj = quad%x(1, q0 + int(b_m - 1_i32, i64))
            yj = quad%x(2, q0 + int(b_m - 1_i32, i64))
            zj = quad%x(3, q0 + int(b_m - 1_i32, i64))
            do a_m = 1_i32, ni
              dx = xi_m(a_m) - xj; dy = yi_m(a_m) - yj; dz = zi_m(a_m) - zj
              g_invr(a_m, b_m) = 1.0_dp / sqrt(dx*dx + dy*dy + dz*dz)
            end do
          end do
        end block
        do k = 1_i32, k_act
          wg_j(:, k) = wp(q0:q1, k_list(k))
        end do
        call dgemm('N', 'N', int(ni), int(k_act), int(nj), 1.0_dp, &
                   g_invr, int(ni), wg_j, int(nj), 0.0_dp, wf_i, int(ni))
        acc = 0.0_dp
        do k = 1_i32, k_act
          acc = acc + w_act(k) * dot_product(wp(p0:p1, k_list(k)), wf_i(:, k))
        end do
        j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + acc
        j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + acc
        deallocate(g_invr, wf_i, wg_j)
      else
        block
          integer(i32) :: a_m, b_m, ni_a, nj_b
          integer(i32) :: si_a(ni), sj_b(nj)
          real(dp) :: xi_m(ni), yi_m(ni), zi_m(ni), xj_m(nj), yj_m(nj), zj_m(nj)
          integer(i64) :: pi_a(ni), pj_b(nj)
          ni_a = 0_i32
          do i = p0, p1
            sa = slot_of_pt(i)
            if (sa <= 0_i32) cycle
            ni_a = ni_a + 1_i32
            pi_a(ni_a) = i; si_a(ni_a) = sa
            xi_m(ni_a) = quad%x(1, i); yi_m(ni_a) = quad%x(2, i); zi_m(ni_a) = quad%x(3, i)
          end do
          nj_b = 0_i32
          do j = q0, q1
            sb = slot_of_pt(j)
            if (sb <= 0_i32) cycle
            nj_b = nj_b + 1_i32
            pj_b(nj_b) = j; sj_b(nj_b) = sb
            xj_m(nj_b) = quad%x(1, j); yj_m(nj_b) = quad%x(2, j); zj_m(nj_b) = quad%x(3, j)
          end do
          if (ni_a > 0_i32 .and. nj_b > 0_i32) then
            allocate(wf_i(ni_a, k_act), wg_j(nj_b, k_act), g_invr(ni_a, nj_b))
            do k = 1_i32, k_act
              kk = k_list(k)
              do a_m = 1_i32, ni_a
                wf_i(a_m, k) = w_act(k) * wp(pi_a(a_m), kk)
              end do
              do b_m = 1_i32, nj_b
                wg_j(b_m, k) = wp(pj_b(b_m), kk)
              end do
            end do
            call dgemm('N', 'T', int(ni_a), int(nj_b), int(k_act), 1.0_dp, &
                       wf_i, int(ni_a), wg_j, int(nj_b), 0.0_dp, g_invr, int(ni_a))
            do b_m = 1_i32, nj_b
              sb = sj_b(b_m)
              do a_m = 1_i32, ni_a
                dx = xi_m(a_m) - xj_m(b_m)
                dy = yi_m(a_m) - yj_m(b_m)
                dz = zi_m(a_m) - zj_m(b_m)
                r  = sqrt(dx*dx + dy*dy + dz*dz)
                if (r <= DIST_ZERO_TOL) cycle
                acc = g_invr(a_m, b_m) / r
                sa  = si_a(a_m)
                j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + acc
                j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + acc
              end do
            end do
            deallocate(wf_i, wg_j, g_invr)
          end if
        end block
      end if
    end do
    !$omp end do

    deallocate(f_mat, g_mat, h_mat, w_act, k_list)
    !$omp end parallel
    t1 = wall_time_sec()
    if (present(perf)) perf%t_nearfield = perf%t_nearfield + (t1 - t0)

    do tid = 1_i32, nt
      out_mat = out_mat + j_tl(:, :, tid)
    end do

    if (allocated(f_eff_buf)) deallocate(f_eff_buf)
    deallocate(slot_of_pt, cell_mask, cell_has_rep, beta_slot_of_cell, beta_cells, bcache, &
               wp, src_basins, basin_to_loc, j_tl)
    if (.not. present(tree_in)) call cell_fmm_tree_destroy(local_tree)
    call err%clear()
  end subroutine compute_cell_fmm_pair_batch_coulomb

end module librsbint_cell_fmm
