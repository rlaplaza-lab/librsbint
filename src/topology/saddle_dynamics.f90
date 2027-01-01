module librsbint_saddle_dynamics
  use librsbint_kinds,           only: dp, i32
  use librsbint_errors,          only: error_t, LIBRSBINT_ERR_ALLOC
  use librsbint_lattice,         only: lattice_t, lattice_wrap_cart, lattice_mic_vec, lattice_frac_to_cart
  use librsbint_field_api,       only: field_t, field_eval_flow_point
  use librsbint_critical_points, only: find_critical_point, hessian_eigen3, &
                                       CP_MODE_MAXIMUM, CP_MODE_BOND, CP_MODE_RING, CP_MODE_CAGE, &
                                       CP_TYPE_ATTRACTOR, CP_TYPE_BOND, CP_TYPE_RING, CP_TYPE_CAGE, &
                                       CP_TYPE_NONE
  use librsbint_topo_degree,     only: find_cps_by_degree
  implicit none
  private

  type, public :: critical_point_t
    real(dp)     :: pos(3)       = 0.0_dp
    real(dp)     :: val          = 0.0_dp
    real(dp)     :: hess_eigs(3) = 0.0_dp
    integer(i32) :: cp_type      = CP_TYPE_NONE
    integer(i32) :: bond_attr(2) = 0_i32  ! For (3,-1) BCP: 1-based indices of bonded attractors
  end type critical_point_t

  type, public :: cp_network_t
    integer(i32) :: n_cps        = 0_i32
    integer(i32) :: n_attractors = 0_i32
    integer(i32) :: n_bonds      = 0_i32
    integer(i32) :: n_rings      = 0_i32
    integer(i32) :: n_cages      = 0_i32
    integer(i32) :: poincare_hopf_residual = 0_i32 ! n_attr - n_bond + n_ring - n_cage - 1
    type(critical_point_t), allocatable :: cps(:)
  end type cp_network_t

  public :: run_hisd_to_saddle, discover_all_critical_points

contains

  ! High-Index Saddle Dynamics (HiSD, Yin-Zhang-Zhang 2019) for target Morse index k in {1, 2, 3}:
  !   dr/dt = (I - 2 * sum_{j=1}^k u_j u_j^T) grad F_tilde(r)
  ! where u_1..u_k are the eigenvectors of the k LARGEST eigenvalues of Hess(F_tilde).
  ! Flows directly into the basin of attraction of an index-k saddle, then polishes with Partitioned RFO.
  subroutine run_hisd_to_saddle(fld, seed, target_index, bbox_min, bbox_max, &
                                cp_pos, cp_val, hess_eigs, cp_type, converged, err, &
                                max_hisd_steps, step_init)
    type(field_t), intent(in)    :: fld
    real(dp),      intent(in)    :: seed(3), bbox_min(3), bbox_max(3)
    integer(i32),  intent(in)    :: target_index
    real(dp),      intent(out)   :: cp_pos(3), cp_val, hess_eigs(3)
    integer(i32),  intent(out)   :: cp_type
    logical,       intent(out)   :: converged
    type(error_t), intent(inout) :: err
    integer(i32),  intent(in), optional :: max_hisd_steps
    real(dp),      intent(in), optional :: step_init

    integer(i32) :: nsteps, it, j, k_idx, rfo_mode
    real(dp) :: r(3), fval, g(3), h6(6), eigs(3), vecs(3, 3), v_hisd(3), gnorm, vnorm, dt, proj
    logical :: ok_eig

    nsteps = 120_i32; if (present(max_hisd_steps)) nsteps = max_hisd_steps
    dt     = 0.08_dp; if (present(step_init))      dt     = step_init

    select case (target_index)
    case (1_i32); rfo_mode = CP_MODE_BOND
    case (2_i32); rfo_mode = CP_MODE_RING
    case (3_i32); rfo_mode = CP_MODE_CAGE
    case default; rfo_mode = CP_MODE_MAXIMUM
    end select

    r = seed
    cp_pos = seed; cp_val = 0.0_dp; hess_eigs = 0.0_dp
    cp_type = CP_TYPE_NONE; converged = .false.

    do it = 1_i32, nsteps
      call field_eval_flow_point(fld, r, fval, flow_grad=g, flow_hess=h6, err=err)
      if (.not. err%is_ok()) return
      gnorm = sqrt(g(1)**2 + g(2)**2 + g(3)**2)
      if (gnorm < 1.0e-3_dp) exit

      call hessian_eigen3(h6, eigs, vecs, ok_eig)
      if (.not. ok_eig) exit

      ! Reflect gradient along the k largest-eigenvalue directions (indices 4-k .. 3 in ascending DSYEV)
      v_hisd = g
      do j = 1_i32, target_index
        k_idx  = 4_i32 - j
        proj   = dot_product(vecs(:, k_idx), g)
        v_hisd = v_hisd - 2.0_dp * proj * vecs(:, k_idx)
      end do
      vnorm = sqrt(v_hisd(1)**2 + v_hisd(2)**2 + v_hisd(3)**2)
      if (vnorm < 1.0e-14_dp) exit

      r = r + min(dt, 0.15_dp / max(1.0_dp, vnorm)) * (v_hisd / vnorm) * min(1.0_dp, vnorm)
      if (fld%lattice%is_periodic) then
        r = lattice_wrap_cart(fld%lattice, r)
      else if (any(r < bbox_min) .or. any(r > bbox_max)) then
        exit
      end if
    end do

    call find_critical_point(fld, r, rfo_mode, bbox_min, bbox_max, &
                             cp_pos, cp_val, hess_eigs, cp_type, converged, err)
  end subroutine run_hisd_to_saddle

  ! Trace steepest ascent from r0 on the monotone flow field until reaching one of attr_pos(:, 1:n_attr).
  subroutine trace_bond_path_endpoint(fld, r0, n_attr, attr_pos, bbox_min, bbox_max, attr_idx, err)
    type(field_t), intent(in)    :: fld
    integer(i32),  intent(in)    :: n_attr
    real(dp),      intent(in)    :: r0(3), attr_pos(3, n_attr), bbox_min(3), bbox_max(3)
    integer(i32),  intent(out)   :: attr_idx
    type(error_t), intent(inout) :: err

    integer(i32) :: step, k, best_k
    real(dp) :: r(3), fval, g(3), gnorm, dmin, d2, h

    attr_idx = 0_i32
    r = r0
    do step = 1_i32, 400_i32
      best_k = 1_i32; dmin = huge(1.0_dp)
      do k = 1_i32, n_attr
        if (fld%lattice%is_periodic) then
          block
            real(dp) :: dr_m(3)
            call lattice_mic_vec(fld%lattice, r, attr_pos(:, k), dr_m)
            d2 = dot_product(dr_m, dr_m)
          end block
        else
          d2 = sum((r - attr_pos(:, k))**2)
        end if
        if (d2 < dmin) then
          dmin = d2; best_k = k
        end if
      end do
      dmin = sqrt(dmin)
      if (dmin <= 0.06_dp) then
        attr_idx = best_k; call err%clear(); return
      end if
      if (.not. fld%lattice%is_periodic .and. (any(r < bbox_min) .or. any(r > bbox_max))) exit

      call field_eval_flow_point(fld, r, fval, flow_grad=g, err=err)
      if (.not. err%is_ok()) return
      gnorm = sqrt(g(1)**2 + g(2)**2 + g(3)**2)
      if (gnorm < 1.0e-12_dp) exit
      h = min(0.08_dp, 0.4_dp * dmin)
      r = r + h * (g / gnorm)
      if (fld%lattice%is_periodic) r = lattice_wrap_cart(fld%lattice, r)
    end do
    call err%clear()
  end subroutine trace_bond_path_endpoint

  ! Complete critical-point & molecular-graph finder combining:
  !   1. Known attractors (3,-3)
  !   2. 1-HiSD + RFO from attractor pairs => (3,-1) BCPs + certified bond-path endpoints
  !   3. 2-HiSD + RFO from BCPs / triangles => (3,+1) RCPs
  !   4. 3-HiSD + RFO from RCPs / tetrahedra => (3,+3) CCPs
  !   5. Poincare-Hopf check (n_-3 - n_-1 + n_+1 - n_+3 = 1); if non-zero, runs exact
  !      Brouwer-Kronecker topological degree octree search to recover any missing CPs!
  subroutine discover_all_critical_points(fld, n_attr, attr_pos, attr_val, attr_eigs, &
                                          bbox_min, bbox_max, net, err, &
                                          merge_tol, min_val, degree_fallback_depth)
    type(field_t),      intent(in)    :: fld
    integer(i32),       intent(in)    :: n_attr
    real(dp),           intent(in)    :: attr_pos(3, n_attr), attr_val(n_attr), attr_eigs(3, n_attr)
    real(dp),           intent(in)    :: bbox_min(3), bbox_max(3)
    type(cp_network_t), intent(out)   :: net
    type(error_t),      intent(inout) :: err
    real(dp),           intent(in), optional :: merge_tol, min_val
    integer(i32),       intent(in), optional :: degree_fallback_depth

    integer(i32), parameter :: MAX_CPS = 512_i32
    real(dp) :: mtol, fmin, seed(3), pos(3), val, eigs(3), h6(6), vecs(3, 3), fval_dummy
    real(dp) :: b_pos(3, MAX_CPS), r_pos(3, MAX_CPS), deg_pos(3, MAX_CPS), deg_val(MAX_CPS), deg_eigs(3, MAX_CPS)
    integer(i32) :: deg_type(MAX_CPS), deg_depth, n_deg
    integer(i32) :: i, j, k, l, n_tot, nb, nr, nc, ctype, istat, ep1, ep2
    logical :: conv, ok_eig
    type(critical_point_t), allocatable :: buf(:)

    mtol      = 0.08_dp;  if (present(merge_tol))             mtol      = merge_tol
    fmin      = 1.0e-7_dp; if (present(min_val))              fmin      = min_val
    deg_depth = 3_i32;    if (present(degree_fallback_depth)) deg_depth = degree_fallback_depth

    allocate(buf(MAX_CPS), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate critical point buffer")
      return
    end if
    n_tot = 0_i32

    ! 1. Seed with known attractors (3,-3)
    do i = 1_i32, min(n_attr, MAX_CPS)
      n_tot = n_tot + 1_i32
      buf(n_tot)%pos       = attr_pos(:, i)
      buf(n_tot)%val       = attr_val(i)
      buf(n_tot)%hess_eigs = attr_eigs(:, i)
      buf(n_tot)%cp_type   = CP_TYPE_ATTRACTOR
    end do

    ! 2. Search (3,-1) BCPs via 1-HiSD from pairwise midpoints (and periodic images in PBC!)
    nb = 0_i32
    if (fld%lattice%is_periodic) then
      block
        integer(i32) :: sx, sy, sz, lim(3)
        real(dp) :: sh_v(3), dr_v(3)
        lim = merge(1_i32, 0_i32, fld%lattice%pbc)
        do i = 1_i32, n_attr
          do j = i, n_attr
            do sz = -lim(3), lim(3)
              do sy = -lim(2), lim(2)
                do sx = -lim(1), lim(1)
                  if (i == j .and. sx == 0_i32 .and. sy == 0_i32 .and. sz == 0_i32) cycle
                  if (i == j .and. (sz < 0_i32 .or. (sz == 0_i32 .and. sy < 0_i32) .or. &
                      (sz == 0_i32 .and. sy == 0_i32 .and. sx < 0_i32))) cycle
                  sh_v = real(sx, dp)*fld%lattice%a(:,1) + real(sy, dp)*fld%lattice%a(:,2) + &
                         real(sz, dp)*fld%lattice%a(:,3)
                  dr_v = (attr_pos(:, j) + sh_v) - attr_pos(:, i)
                  if (dot_product(dr_v, dr_v) > 64.0_dp) cycle
                  seed = lattice_wrap_cart(fld%lattice, attr_pos(:, i) + 0.5_dp * dr_v)
                  call run_hisd_to_saddle(fld, seed, 1_i32, bbox_min, bbox_max, pos, val, eigs, ctype, conv, err)
                  if (.not. err%is_ok()) then; deallocate(buf); return; end if
                  if (conv .and. ctype == CP_TYPE_BOND .and. val >= fmin) then
                    pos = lattice_wrap_cart(fld%lattice, pos)
                    call append_unique_cp(buf, n_tot, MAX_CPS, pos, val, eigs, ctype, mtol, &
                                          list_pos=b_pos, n_list=nb, lat=fld%lattice)
                  end if
                end do
              end do
            end do
          end do
        end do
      end block
    else
      do i = 1_i32, n_attr - 1_i32
        do j = i + 1_i32, n_attr
          if (sum((attr_pos(:, i) - attr_pos(:, j))**2) > 64.0_dp) cycle
          seed = 0.5_dp * (attr_pos(:, i) + attr_pos(:, j))
          call run_hisd_to_saddle(fld, seed, 1_i32, bbox_min, bbox_max, pos, val, eigs, ctype, conv, err)
          if (.not. err%is_ok()) then; deallocate(buf); return; end if
          if (conv .and. ctype == CP_TYPE_BOND .and. val >= fmin) then
            call append_unique_cp(buf, n_tot, MAX_CPS, pos, val, eigs, ctype, mtol, &
                                  list_pos=b_pos, n_list=nb)
          end if
        end do
      end do
    end if

    ! 3. Search (3,+1) RCPs via 2-HiSD from attractor-triplet centroids, BCP pairs, and periodic grid seeds
    nr = 0_i32
    if (fld%lattice%is_periodic) then
      block
        integer(i32) :: sx, sy, sz
        real(dp) :: dr_v(3)
        do i = 1_i32, nb
          do j = i + 1_i32, nb
            call lattice_mic_vec(fld%lattice, b_pos(:, i), b_pos(:, j), dr_v)
            if (dot_product(dr_v, dr_v) > 36.0_dp) cycle
            seed = lattice_wrap_cart(fld%lattice, b_pos(:, i) + 0.5_dp * dr_v)
            call run_hisd_to_saddle(fld, seed, 2_i32, bbox_min, bbox_max, pos, val, eigs, ctype, conv, err)
            if (.not. err%is_ok()) then; deallocate(buf); return; end if
            if (conv .and. ctype == CP_TYPE_RING .and. val >= fmin) then
              pos = lattice_wrap_cart(fld%lattice, pos)
              call append_unique_cp(buf, n_tot, MAX_CPS, pos, val, eigs, ctype, mtol, &
                                    list_pos=r_pos, n_list=nr, lat=fld%lattice)
            end if
          end do
        end do
        ! Uniform 4x4x4 fractional seed pass catches high-symmetry rings/cages in small primitive cells
        do sz = 0_i32, 3_i32
          do sy = 0_i32, 3_i32
            do sx = 0_i32, 3_i32
              seed = lattice_frac_to_cart(fld%lattice, &
                       [(real(sx, dp) + 0.25_dp)/4.0_dp, (real(sy, dp) + 0.25_dp)/4.0_dp, &
                        (real(sz, dp) + 0.25_dp)/4.0_dp])
              call run_hisd_to_saddle(fld, seed, 2_i32, bbox_min, bbox_max, pos, val, eigs, ctype, conv, err)
              if (.not. err%is_ok()) then; deallocate(buf); return; end if
              if (conv .and. ctype == CP_TYPE_RING .and. val >= fmin) then
                pos = lattice_wrap_cart(fld%lattice, pos)
                call append_unique_cp(buf, n_tot, MAX_CPS, pos, val, eigs, ctype, mtol, &
                                      list_pos=r_pos, n_list=nr, lat=fld%lattice)
              end if
              call run_hisd_to_saddle(fld, seed, 3_i32, bbox_min, bbox_max, pos, val, eigs, ctype, conv, err)
              if (.not. err%is_ok()) then; deallocate(buf); return; end if
              if (conv .and. ctype == CP_TYPE_CAGE .and. val >= fmin) then
                pos = lattice_wrap_cart(fld%lattice, pos)
                call append_unique_cp(buf, n_tot, MAX_CPS, pos, val, eigs, ctype, mtol, lat=fld%lattice)
              end if
            end do
          end do
        end do
      end block
    else
      do i = 1_i32, n_attr - 2_i32
        do j = i + 1_i32, n_attr - 1_i32
          if (sum((attr_pos(:, i) - attr_pos(:, j))**2) > 49.0_dp) cycle
          do k = j + 1_i32, n_attr
            if (sum((attr_pos(:, i) - attr_pos(:, k))**2) > 49.0_dp) cycle
            if (sum((attr_pos(:, j) - attr_pos(:, k))**2) > 49.0_dp) cycle
            seed = (attr_pos(:, i) + attr_pos(:, j) + attr_pos(:, k)) / 3.0_dp
            call run_hisd_to_saddle(fld, seed, 2_i32, bbox_min, bbox_max, pos, val, eigs, ctype, conv, err)
            if (.not. err%is_ok()) then; deallocate(buf); return; end if
            if (conv .and. ctype == CP_TYPE_RING .and. val >= fmin) then
              call append_unique_cp(buf, n_tot, MAX_CPS, pos, val, eigs, ctype, mtol, &
                                    list_pos=r_pos, n_list=nr)
            end if
          end do
        end do
      end do
      do i = 1_i32, nb - 1_i32
        do j = i + 1_i32, nb
          if (sum((b_pos(:, i) - b_pos(:, j))**2) > 36.0_dp) cycle
          seed = 0.5_dp * (b_pos(:, i) + b_pos(:, j))
          call run_hisd_to_saddle(fld, seed, 2_i32, bbox_min, bbox_max, pos, val, eigs, ctype, conv, err)
          if (.not. err%is_ok()) then; deallocate(buf); return; end if
          if (conv .and. ctype == CP_TYPE_RING .and. val >= fmin) then
            call append_unique_cp(buf, n_tot, MAX_CPS, pos, val, eigs, ctype, mtol, &
                                  list_pos=r_pos, n_list=nr)
          end if
        end do
      end do
    end if

    ! 4. Search (3,+3) CCPs via 3-HiSD from RCP pairs and close attractor quadruplets
    nc = 0_i32
    do i = 1_i32, nr - 1_i32
      do j = i + 1_i32, nr
        if (fld%lattice%is_periodic) then
          block
            real(dp) :: dr_v(3)
            call lattice_mic_vec(fld%lattice, r_pos(:, i), r_pos(:, j), dr_v)
            if (dot_product(dr_v, dr_v) > 36.0_dp) cycle
            seed = lattice_wrap_cart(fld%lattice, r_pos(:, i) + 0.5_dp * dr_v)
          end block
        else
          if (sum((r_pos(:, i) - r_pos(:, j))**2) > 36.0_dp) cycle
          seed = 0.5_dp * (r_pos(:, i) + r_pos(:, j))
        end if
        call run_hisd_to_saddle(fld, seed, 3_i32, bbox_min, bbox_max, pos, val, eigs, ctype, conv, err)
        if (.not. err%is_ok()) then; deallocate(buf); return; end if
        if (conv .and. ctype == CP_TYPE_CAGE .and. val >= fmin) then
          if (fld%lattice%is_periodic) then
            pos = lattice_wrap_cart(fld%lattice, pos)
            call append_unique_cp(buf, n_tot, MAX_CPS, pos, val, eigs, ctype, mtol, lat=fld%lattice)
          else
            call append_unique_cp(buf, n_tot, MAX_CPS, pos, val, eigs, ctype, mtol)
          end if
        end if
      end do
    end do
    if (.not. fld%lattice%is_periodic .and. n_attr >= 4_i32 .and. n_attr <= 24_i32) then
      do i = 1_i32, n_attr - 3_i32
        do j = i + 1_i32, n_attr - 2_i32
          if (sum((attr_pos(:, i) - attr_pos(:, j))**2) > 36.0_dp) cycle
          do k = j + 1_i32, n_attr - 1_i32
            if (sum((attr_pos(:, i) - attr_pos(:, k))**2) > 36.0_dp) cycle
            do l = k + 1_i32, n_attr
              if (sum((attr_pos(:, i) - attr_pos(:, l))**2) > 36.0_dp) cycle
              seed = 0.25_dp * (attr_pos(:, i) + attr_pos(:, j) + attr_pos(:, k) + attr_pos(:, l))
              call run_hisd_to_saddle(fld, seed, 3_i32, bbox_min, bbox_max, pos, val, eigs, ctype, conv, err)
              if (.not. err%is_ok()) then; deallocate(buf); return; end if
              if (conv .and. ctype == CP_TYPE_CAGE .and. val >= fmin) then
                call append_unique_cp(buf, n_tot, MAX_CPS, pos, val, eigs, ctype, mtol)
              end if
            end do
          end do
        end do
      end do
    end if

    ! 5. Unified Poincare-Hopf / Morse audit: chi = 1 (0D molecule), chi = 0 (1D/2D/3D periodic!)
    call tally_network_counts(buf, n_tot, net%n_attractors, net%n_bonds, net%n_rings, net%n_cages)
    net%poincare_hopf_residual = net%n_attractors - net%n_bonds + net%n_rings - net%n_cages - &
                                 merge(0_i32, 1_i32, fld%lattice%is_periodic)
    if (net%poincare_hopf_residual /= 0_i32 .and. deg_depth > 0_i32 .and. .not. fld%lattice%is_periodic) then
      call find_cps_by_degree(fld, bbox_min, bbox_max, deg_depth, mtol, &
                              MAX_CPS, n_deg, deg_pos, deg_val, deg_eigs, deg_type, err)
      if (.not. err%is_ok()) then; deallocate(buf); return; end if
      do i = 1_i32, n_deg
        if (deg_val(i) >= fmin .and. deg_type(i) /= CP_TYPE_NONE) then
          call append_unique_cp(buf, n_tot, MAX_CPS, deg_pos(:, i), deg_val(i), &
                                deg_eigs(:, i), deg_type(i), mtol)
        end if
      end do
      call tally_network_counts(buf, n_tot, net%n_attractors, net%n_bonds, net%n_rings, net%n_cages)
      net%poincare_hopf_residual = net%n_attractors - net%n_bonds + net%n_rings - net%n_cages - 1_i32
    end if

    ! 6. Trace certified bond paths from every (3,-1) BCP along +/- u_3 (unique positive eigenvector)
    if (n_attr > 0_i32) then
      do i = 1_i32, n_tot
        if (buf(i)%cp_type /= CP_TYPE_BOND) cycle
        call field_eval_flow_point(fld, buf(i)%pos, fval_dummy, flow_hess=h6, err=err)
        if (.not. err%is_ok()) then; deallocate(buf); return; end if
        call hessian_eigen3(h6, eigs, vecs, ok_eig)
        if (.not. ok_eig) cycle
        call trace_bond_path_endpoint(fld, buf(i)%pos + 0.02_dp * vecs(:, 3), n_attr, attr_pos, &
                                      bbox_min, bbox_max, ep1, err)
        if (.not. err%is_ok()) then; deallocate(buf); return; end if
        call trace_bond_path_endpoint(fld, buf(i)%pos - 0.02_dp * vecs(:, 3), n_attr, attr_pos, &
                                      bbox_min, bbox_max, ep2, err)
        if (.not. err%is_ok()) then; deallocate(buf); return; end if
        buf(i)%bond_attr = [min(ep1, ep2), max(ep1, ep2)]
      end do
    end if

    net%n_cps = n_tot
    allocate(net%cps(max(1_i32, n_tot)))
    if (n_tot > 0_i32) net%cps(1:n_tot) = buf(1:n_tot)
    deallocate(buf)
    call err%clear()
  end subroutine discover_all_critical_points

  pure subroutine append_unique_cp(buf, n_tot, cap, pos, val, eigs, ctype, mtol, &
                                   list_pos, n_list, lat)
    integer(i32),           intent(in)    :: cap, ctype
    type(critical_point_t), intent(inout) :: buf(cap)
    integer(i32),           intent(inout) :: n_tot
    real(dp),               intent(in)    :: pos(3), val, eigs(3), mtol
    real(dp),               intent(inout), optional :: list_pos(3, cap)
    integer(i32),           intent(inout), optional :: n_list
    type(lattice_t),        intent(in),    optional :: lat
    integer(i32) :: j
    real(dp) :: dr_m(3), d2

    do j = 1_i32, n_tot
      if (present(lat)) then
        if (lat%is_periodic) then
          call lattice_mic_vec(lat, pos, buf(j)%pos, dr_m)
          d2 = dot_product(dr_m, dr_m)
        else
          d2 = sum((pos - buf(j)%pos)**2)
        end if
      else
        d2 = sum((pos - buf(j)%pos)**2)
      end if
      if (d2 < mtol * mtol) return
    end do
    if (n_tot >= cap) return
    n_tot = n_tot + 1_i32
    buf(n_tot)%pos       = pos
    buf(n_tot)%val       = val
    buf(n_tot)%hess_eigs = eigs
    buf(n_tot)%cp_type   = ctype
    if (present(list_pos) .and. present(n_list)) then
      if (n_list < cap) then
        n_list = n_list + 1_i32
        list_pos(:, n_list) = pos
      end if
    end if
  end subroutine append_unique_cp

  pure subroutine tally_network_counts(buf, n_tot, na, nb, nr, nc)
    type(critical_point_t), intent(in)  :: buf(:)
    integer(i32),           intent(in)  :: n_tot
    integer(i32),           intent(out) :: na, nb, nr, nc
    integer(i32) :: i
    na = 0_i32; nb = 0_i32; nr = 0_i32; nc = 0_i32
    do i = 1_i32, n_tot
      select case (buf(i)%cp_type)
      case (CP_TYPE_ATTRACTOR); na = na + 1_i32
      case (CP_TYPE_BOND);      nb = nb + 1_i32
      case (CP_TYPE_RING);      nr = nr + 1_i32
      case (CP_TYPE_CAGE);      nc = nc + 1_i32
      case default
        cycle
      end select
    end do
  end subroutine tally_network_counts

end module librsbint_saddle_dynamics
