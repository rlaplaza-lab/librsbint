module librsbint_fmm_adapter
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_constants,   only: FOUR_PI
  use librsbint_errors,      only: error_t, LIBRSBINT_ERR_NOT_BUILT, LIBRSBINT_ERR_INVALID_ARG, &
                                   LIBRSBINT_ERR_ALLOC, LIBRSBINT_ERR_INTERNAL
  use librsbint_build_info,  only: LIBRSBINT_HAS_FMM3D
  use librsbint_utils,       only: build_point_slot_map
  use librsbint_cell,        only: CELL_KIND_BETA_SPHERE
  use librsbint_beta_sphere, only: BETA_N_TIERS, beta_tier_from_npts, beta_coulomb_kernel_t, &
                                   beta_sphere_self_coulomb_cont, beta_sphere_ext_coulomb_mat, &
                                   beta_sphere_self_coulomb_cont_batch, beta_sphere_ext_coulomb_cont_batch
  use librsbint_adaptive,    only: quadrature_t
  use librsbint_nearfield,   only: nearfield_kernel_t, nearfield_kernel_init, &
                                   nearfield_graph_t, nearfield_graph_build, &
                                   eval_nearfield_diff_single, eval_nearfield_diff_batch
  use librsbint_multipole_basins, only: basin_multipoles_t, build_basin_multipoles, &
                                   basins_are_well_separated, eval_multipole_pair_energy, &
                                   MULTIPOLE_MAX_L, MULTIPOLE_DEFAULT_THETA
  use librsbint_omp_utils,   only: omp_max_threads_safe, omp_thread_num_safe
  use librsbint_mpi_context, only: mpi_context_t, mpi_allreduce_sum_2d_dp, mpi_allreduce_max_i32
  use librsbint_symmetry,    only: symmetry_build_cell_rep_mask
  use librsbint_timers,      only: perf_counters_t, wall_time_sec, choose_fmm_batch_nd
  implicit none
  private

  integer(i64), parameter, public :: SMALL_SUPPORT_DIRECT_CUTOFF = 4096_i64
  real(dp),     parameter         :: DEFAULT_CHARGE_SCREEN       = 1.0e-16_dp
  real(dp),     parameter         :: FMM_EPS_MIN                 = 1.0e-14_dp
  real(dp),     parameter         :: FMM_EPS_MAX                 = 1.0e-1_dp

#ifdef HAVE_FMM3D
  interface
    subroutine lfmm3d_s_c_p_vec(nd, eps, nsource, source, charge, pot, ier)
      import :: dp, i64
      integer(i64), intent(in)  :: nd, nsource
      real(dp),     intent(in)  :: eps
      real(dp),     intent(in)  :: source(3, nsource)
      real(dp),     intent(in)  :: charge(nd, nsource)
      real(dp),     intent(out) :: pot(nd, nsource)
      integer(i64), intent(out) :: ier
    end subroutine lfmm3d_s_c_p_vec
  end interface
#endif

  public :: fmm3d_is_available, fmm3d_check_available
  public :: fmm_eval_potentials_vec
  public :: compute_fmm_coulomb_matrix, compute_fmm_pair_batch_coulomb
  public :: compute_fmm_pair_sparse_coulomb

contains

  pure logical function fmm3d_is_available()
    fmm3d_is_available = LIBRSBINT_HAS_FMM3D
  end function fmm3d_is_available

  subroutine fmm3d_check_available(err)
    type(error_t), intent(inout) :: err
    if (.not. LIBRSBINT_HAS_FMM3D) then
      call err%set(LIBRSBINT_ERR_NOT_BUILT, &
        "FMM3D backend not built; use direct Coulomb mode or rebuild with FMM3D_ROOT")
    else
      call err%clear()
    end if
  end subroutine fmm3d_check_available

  ! Evaluate atomic-unit Coulomb potentials (WITHOUT 1/(4*pi)) for nd simultaneous charge vectors:
  !   pot(d, i) = sum_{j /= i} charge(d, j) / |coords(:, i) - coords(:, j)|
  subroutine fmm_eval_potentials_vec(nq, coords, nd, charges, eps, pots, err)
    integer(i64), intent(in)  :: nq
    real(dp),     intent(in)  :: coords(3, nq)
    integer(i32), intent(in)  :: nd
    real(dp),     intent(in)  :: charges(nd, nq)
    real(dp),     intent(in)  :: eps
    real(dp),     intent(out) :: pots(nd, nq)
    type(error_t), intent(inout) :: err
#ifdef HAVE_FMM3D
    integer(i64) :: nd64, ier
    real(dp)     :: eps_clamped

    if (nq <= 0_i64 .or. nd <= 0_i32) then
      pots = 0.0_dp
      call err%clear(); return
    end if
    nd64 = int(nd, i64)
    eps_clamped = max(FMM_EPS_MIN, min(eps, FMM_EPS_MAX))
    ier = 0_i64
    call lfmm3d_s_c_p_vec(nd64, eps_clamped, nq, coords, charges, pots, ier)
    if (ier /= 0_i64) then
      call err%set(LIBRSBINT_ERR_INTERNAL, "FMM3D lfmm3d_s_c_p_vec returned non-zero error code")
      return
    end if
    pots = FOUR_PI * pots
    call err%clear()
#else
    pots = 0.0_dp
    call fmm3d_check_available(err)
#endif
  end subroutine fmm_eval_potentials_vec

  ! Shared single-density batched FMM scatter/solve/contract across source basins src_basins(1:n_src).
  ! Uses O(1) basin_to_vec(1:nb) lookup table for charge scattering.
  subroutine fmm_contract_single_density(nq, coords, wf, wg, pt_slot, nb, n_src, src_basins, &
                                         scale_fac, eps, b_cap, mem_mb, out_mat, err, perf, pair_skip)
    integer(i64), intent(in)    :: nq, mem_mb
    real(dp),     intent(in)    :: coords(3, nq), wf(nq), wg(nq), scale_fac, eps
    integer(i32), intent(in)    :: pt_slot(nq), nb, n_src, src_basins(n_src), b_cap
    real(dp),     intent(inout) :: out_mat(nb, nb)
    type(error_t), intent(inout) :: err
    type(perf_counters_t), intent(inout), optional :: perf
    logical,               intent(in),    optional :: pair_skip(nb, nb)

    integer(i32) :: nt, nd, b0, b1, d, iv, tid, sa, b, istat
    integer(i64) :: q
    integer(i32), allocatable :: basin_to_vec(:)
    real(dp),     allocatable :: charges(:,:), pots(:,:), j_tl(:,:,:)
    real(dp) :: t0, t1
    logical :: has_skip

    if (n_src <= 0_i32 .or. nq <= 0_i64) then
      call err%clear(); return
    end if
    has_skip = present(pair_skip)
    nt = max(1_i32, omp_max_threads_safe())
    nd = choose_fmm_batch_nd(nq, n_src, mem_mb, b_cap)
    allocate(charges(nd, nq), pots(nd, nq), j_tl(nb, nb, nt), basin_to_vec(nb), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate FMM batch charge/pot buffers")
      return
    end if

    t0 = wall_time_sec()
    b0 = 1_i32
    do while (b0 <= n_src)
      b1 = min(n_src, b0 + nd - 1_i32)
      d  = b1 - b0 + 1_i32

      basin_to_vec = 0_i32
      do iv = 1_i32, d
        basin_to_vec(src_basins(b0 + iv - 1_i32)) = iv
      end do

      !$omp parallel do default(none) shared(nq, charges, pt_slot, wg, basin_to_vec, d) &
      !$omp private(q, sa, iv) schedule(static)
      do q = 1_i64, nq
        charges(1:d, q) = 0.0_dp
        sa = pt_slot(q)
        if (sa > 0_i32) then
          iv = basin_to_vec(sa)
          if (iv > 0_i32) charges(iv, q) = wg(q)
        end if
      end do
      !$omp end parallel do

      call fmm_eval_potentials_vec(nq, coords, d, charges(1:d, :), eps, pots(1:d, :), err)
      if (.not. err%is_ok()) then
        deallocate(charges, pots, j_tl, basin_to_vec); return
      end if
      if (present(perf)) perf%n_fmm_calls = perf%n_fmm_calls + 1_i64

      j_tl = 0.0_dp
      !$omp parallel default(none) &
      !$omp shared(nq, pt_slot, wf, pots, src_basins, b0, d, scale_fac, j_tl, has_skip, pair_skip) &
      !$omp private(tid, q, sa, iv, b)
      tid = omp_thread_num_safe() + 1_i32
      !$omp do schedule(static)
      do q = 1_i64, nq
        sa = pt_slot(q)
        if (sa > 0_i32) then
          do iv = 1_i32, d
            b = src_basins(b0 + iv - 1_i32)
            if (has_skip) then
              if (pair_skip(sa, b)) cycle
            end if
            j_tl(sa, b, tid) = j_tl(sa, b, tid) + scale_fac * wf(q) * pots(iv, q)
          end do
        end if
      end do
      !$omp end do
      !$omp end parallel

      do tid = 1_i32, nt
        out_mat = out_mat + j_tl(:, :, tid)
      end do
      b0 = b1 + 1_i32
    end do
    t1 = wall_time_sec()
    if (present(perf)) perf%t_fmm_solve = perf%t_fmm_solve + (t1 - t0)

    deallocate(charges, pots, j_tl, basin_to_vec)
    call err%clear()
  end subroutine fmm_contract_single_density

  ! Add exact continuous tiered beta-sphere self + exterior (octree & other beta-spheres) Coulomb terms.
  ! Keeps all exponentially-clustered nuclear beta-sphere nodes OUT of FMM3D for 3-5x speedup!
  subroutine add_beta_sphere_coulomb_single(bks, quad, f_vals, g_vals, slot_of_pt, cell_active, &
                                            nb, scale_fac, out_mat, rank_in, nprocs_in, pair_skip, &
                                            src_basin_mask)
    type(beta_coulomb_kernel_t), intent(in)    :: bks(BETA_N_TIERS)
    type(quadrature_t),          intent(in)    :: quad
    real(dp),                    intent(in)    :: f_vals(:), g_vals(:), scale_fac
    integer(i32),                intent(in)    :: slot_of_pt(:), nb
    logical,                     intent(in)    :: cell_active(:)
    real(dp),                    intent(inout) :: out_mat(nb, nb)
    integer(i32),                intent(in), optional :: rank_in, nprocs_in
    logical,                     intent(in), optional :: pair_skip(nb, nb)
    logical,                     intent(in), optional :: src_basin_mask(:)

    integer(i32) :: nc, nt, tid, ib, ie, sa, n_ext, rank, nprocs, k_b, a, b, bt, n_b
    integer(i64) :: b0, b1, e0, e1
    real(dp) :: b_ctr(3), b_rad, val
    real(dp), allocatable :: j_beta(:,:), j_tl(:,:,:), fb_eff(:), gb_eff(:)
    logical,  allocatable :: cell_has_rep(:)
    logical :: has_pou, sa_is_rep

    if (nb <= 0_i32 .or. quad%ncells <= 0_i32) return
    rank   = 0_i32; if (present(rank_in))   rank   = rank_in
    nprocs = 1_i32; if (present(nprocs_in)) nprocs = max(1_i32, nprocs_in)
    has_pou = allocated(quad%pou_w)

    nc = quad%ncells
    nt = max(1_i32, omp_max_threads_safe())
    allocate(j_beta(nb, nb), j_tl(nb, nb, nt), cell_has_rep(nc))
    call symmetry_build_cell_rep_mask(nc, quad%cell_offsets, slot_of_pt, nb, &
                                      cell_has_rep, src_basin_mask)
    j_beta = 0.0_dp

    k_b = 0_i32
    do ib = 1_i32, nc
      if (quad%cells(ib)%cell_kind /= CELL_KIND_BETA_SPHERE) cycle
      k_b = k_b + 1_i32
      if (mod(k_b - 1_i32, nprocs) /= rank) cycle
      if (.not. cell_active(ib)) cycle
      b0 = quad%cell_offsets(ib); b1 = quad%cell_offsets(ib + 1_i32) - 1_i64
      n_b = int(b1 - b0 + 1_i64, i32)
      bt  = beta_tier_from_npts(n_b)
      if (bt < 1_i32 .or. bt > BETA_N_TIERS) cycle
      if (.not. bks(bt)%ready) cycle
      sa = slot_of_pt(b0)
      if (sa <= 0_i32 .or. sa > nb) cycle
      sa_is_rep = cell_has_rep(ib)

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
      if (sa_is_rep) then
        val = beta_sphere_self_coulomb_cont(bks(bt), b_rad, fb_eff, gb_eff)
        j_beta(sa, sa) = j_beta(sa, sa) + val
      end if

      j_tl = 0.0_dp
      !$omp parallel default(none) &
      !$omp shared(bks, bt, quad, f_vals, g_vals, fb_eff, gb_eff, slot_of_pt, cell_active, cell_has_rep, &
      !$omp        sa_is_rep, nc, ib, b_ctr, b_rad, sa, j_tl) &
      !$omp private(tid, ie, e0, e1, n_ext)
      tid = omp_thread_num_safe() + 1_i32
      !$omp do schedule(dynamic, 8)
      do ie = 1_i32, nc
        if (ie == ib .or. .not. cell_active(ie)) cycle
        if (quad%cells(ie)%cell_kind == CELL_KIND_BETA_SPHERE .and. ie < ib) cycle
        if (.not. sa_is_rep .and. .not. cell_has_rep(ie)) cycle
        e0 = quad%cell_offsets(ie); e1 = quad%cell_offsets(ie + 1_i32) - 1_i64
        n_ext = int(e1 - e0 + 1_i64, i32)
        if (n_ext <= 0_i32) cycle
        call beta_sphere_ext_coulomb_mat(bks(bt), b_ctr, b_rad, fb_eff, gb_eff, &
                                         n_ext, quad%x(:, e0:e1), quad%w(e0:e1), &
                                         f_vals(e0:e1), g_vals(e0:e1), &
                                         slot_of_pt(e0:e1), sa, j_tl(:, :, tid))
      end do
      !$omp end do
      !$omp end parallel

      do tid = 1_i32, nt
        j_beta = j_beta + j_tl(:, :, tid)
      end do
      deallocate(fb_eff, gb_eff)
    end do

    if (present(pair_skip)) then
      do b = 1_i32, nb
        do a = 1_i32, nb
          if (.not. pair_skip(a, b)) out_mat(a, b) = out_mat(a, b) + scale_fac * j_beta(a, b)
        end do
      end do
    else
      out_mat = out_mat + scale_fac * j_beta
    end if
    deallocate(j_beta, j_tl, cell_has_rep)
  end subroutine add_beta_sphere_coulomb_single

  ! Batched exact continuous tiered beta-sphere self + exterior Coulomb for K symmetric pair densities.
  subroutine add_beta_sphere_coulomb_batch(bks, quad, n_pairs, pair_vals, pair_w, cell_mask, &
                                           slot_of_pt, nb, out_mat, src_basin_mask)
    type(beta_coulomb_kernel_t), intent(in)    :: bks(BETA_N_TIERS)
    type(quadrature_t),          intent(in)    :: quad
    integer(i32),                intent(in)    :: n_pairs, nb
    real(dp),                    intent(in)    :: pair_vals(quad%nq, n_pairs), pair_w(n_pairs)
    logical,                     intent(in)    :: cell_mask(quad%ncells, n_pairs)
    integer(i32),                intent(in)    :: slot_of_pt(:)
    real(dp),                    intent(inout) :: out_mat(nb, nb)
    logical,                     intent(in), optional :: src_basin_mask(:)

    integer(i32) :: nc, nt, tid, ib, ie, sa, n_ext, k, k_act, bt, n_b
    integer(i64) :: b0, b1, e0, e1
    real(dp) :: b_ctr(3), b_rad, val
    integer(i32), allocatable :: k_list(:)
    real(dp),     allocatable :: j_tl(:,:,:), fb_mat(:,:), fe_mat(:,:), w_act(:)
    logical,      allocatable :: cell_has_rep(:)
    logical :: sa_is_rep

    if (n_pairs <= 0_i32 .or. nb <= 0_i32 .or. quad%ncells <= 0_i32) return
    nc = quad%ncells
    nt = max(1_i32, omp_max_threads_safe())
    allocate(j_tl(nb, nb, nt), k_list(n_pairs), w_act(n_pairs), cell_has_rep(nc))
    call symmetry_build_cell_rep_mask(nc, quad%cell_offsets, slot_of_pt, nb, &
                                      cell_has_rep, src_basin_mask)

    do ib = 1_i32, nc
      if (quad%cells(ib)%cell_kind /= CELL_KIND_BETA_SPHERE) cycle
      b0 = quad%cell_offsets(ib); b1 = quad%cell_offsets(ib + 1_i32) - 1_i64
      n_b = int(b1 - b0 + 1_i64, i32)
      bt  = beta_tier_from_npts(n_b)
      if (bt < 1_i32 .or. bt > BETA_N_TIERS) cycle
      if (.not. bks(bt)%ready) cycle
      sa = slot_of_pt(b0)
      if (sa <= 0_i32 .or. sa > nb) cycle
      sa_is_rep = cell_has_rep(ib)

      k_act = 0_i32
      do k = 1_i32, n_pairs
        if (cell_mask(ib, k)) then
          k_act = k_act + 1_i32; k_list(k_act) = k; w_act(k_act) = pair_w(k)
        end if
      end do
      if (k_act == 0_i32) cycle

      b_ctr = 0.5_dp * (quad%cells(ib)%xmin + quad%cells(ib)%xmax)
      b_rad = 0.5_dp * quad%cells(ib)%side
      allocate(fb_mat(n_b, k_act))
      do k = 1_i32, k_act
        if (allocated(quad%pou_w)) then
          fb_mat(:, k) = pair_vals(b0:b1, k_list(k)) * quad%pou_w(b0:b1)
        else
          fb_mat(:, k) = pair_vals(b0:b1, k_list(k))
        end if
      end do
      if (sa_is_rep) then
        val = beta_sphere_self_coulomb_cont_batch(bks(bt), b_rad, k_act, fb_mat, w_act(1:k_act))
        out_mat(sa, sa) = out_mat(sa, sa) + val
      end if

      j_tl = 0.0_dp
      !$omp parallel default(none) &
      !$omp shared(bks, bt, quad, pair_vals, cell_mask, cell_has_rep, sa_is_rep, slot_of_pt, nc, ib, b_ctr, b_rad, sa, &
      !$omp        k_act, k_list, w_act, fb_mat, j_tl) &
      !$omp private(tid, ie, e0, e1, n_ext, k, fe_mat)
      tid = omp_thread_num_safe() + 1_i32
      !$omp do schedule(dynamic, 8)
      do ie = 1_i32, nc
        if (ie == ib) cycle
        if (quad%cells(ie)%cell_kind == CELL_KIND_BETA_SPHERE .and. ie < ib) cycle
        if (.not. sa_is_rep .and. .not. cell_has_rep(ie)) cycle
        if (.not. any(cell_mask(ie, k_list(1:k_act)))) cycle
        e0 = quad%cell_offsets(ie); e1 = quad%cell_offsets(ie + 1_i32) - 1_i64
        n_ext = int(e1 - e0 + 1_i64, i32)
        if (n_ext <= 0_i32) cycle
        allocate(fe_mat(n_ext, k_act))
        do k = 1_i32, k_act
          if (cell_mask(ie, k_list(k))) then
            fe_mat(:, k) = pair_vals(e0:e1, k_list(k))
          else
            fe_mat(:, k) = 0.0_dp
          end if
        end do
        call beta_sphere_ext_coulomb_cont_batch(bks(bt), b_ctr, b_rad, n_ext, &
                                                quad%x(:, e0:e1), quad%w(e0:e1), &
                                                slot_of_pt(e0:e1), sa, k_act, &
                                                fb_mat, fe_mat, w_act(1:k_act), j_tl(:, :, tid))
        deallocate(fe_mat)
      end do
      !$omp end do
      !$omp end parallel

      do tid = 1_i32, nt
        out_mat = out_mat + j_tl(:, :, tid)
      end do
      deallocate(fb_mat)
    end do

    deallocate(j_tl, k_list, w_act, cell_has_rep)
  end subroutine add_beta_sphere_coulomb_batch

  ! Compute continuous-cell Coulomb matrix J_AB(f, g) using FMM3D for far-field + fused CSR near-field.
  subroutine compute_fmm_coulomb_matrix(quad, f_vals, g_vals, basin_ids, nb, j_matrix, err, &
                                        eps_fmm, kern_in, graph_in, max_batch_nd, max_mem_mb, &
                                        perf, slot_of_pt_in, mpi_ctx, use_multipoles, multipole_theta, &
                                        src_basin_mask)
    type(quadrature_t),       intent(in)    :: quad
    real(dp),                 intent(in)    :: f_vals(:), g_vals(:)
    integer(i64),             intent(in)    :: basin_ids(:)
    integer(i32),             intent(in)    :: nb
    real(dp),                 intent(out)   :: j_matrix(nb, nb)
    type(error_t),            intent(inout) :: err
    real(dp),                 intent(in),    optional :: eps_fmm, multipole_theta
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(nearfield_graph_t),  target, intent(in), optional :: graph_in
    integer(i32),             intent(in),    optional :: max_batch_nd
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(perf_counters_t),    intent(inout), optional :: perf
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx
    logical,                  intent(in),    optional :: use_multipoles
    logical,                  intent(in),    optional :: src_basin_mask(:)

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(nearfield_graph_t),  target  :: local_graph
    type(nearfield_graph_t),  pointer :: graph_ptr
    type(basin_multipoles_t) :: mp
    integer(i32), allocatable :: slot_of_pt(:), my_basins(:), slot_oct(:)
    logical,      allocatable :: cell_active(:), cell_active_oct(:), pair_skip(:,:)
    real(dp),     allocatable :: wf(:), wg(:), x_oct(:,:), wf_oct(:), wg_oct(:)
    real(dp) :: eps, t0, t1, max_c, mp_theta
    integer(i32) :: nc, ic, a, b, nb_my, b_cap, istat, rank, nprocs, err_loc, err_glob, k_src
    integer(i64) :: q, p0, p1, mem_mb, n_oct, idx_o
    logical :: do_mp, has_beta
    type(error_t) :: sync_err

    j_matrix = 0.0_dp
    call fmm3d_check_available(err)
    if (.not. err%is_ok()) return

    if (nb <= 0_i32 .or. quad%nq <= 0_i64 .or. quad%ncells <= 0_i32) then
      call err%clear(); return
    end if
    if (size(f_vals, kind=i64) < quad%nq .or. size(g_vals, kind=i64) < quad%nq) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "f_vals/g_vals shorter than quadrature nq")
      return
    end if

    eps      = 1.0e-7_dp;             if (present(eps_fmm))         eps      = eps_fmm
    b_cap    = 32_i32;                if (present(max_batch_nd))    b_cap    = max(1_i32, max_batch_nd)
    mem_mb   = 4096_i64;              if (present(max_mem_mb))      mem_mb   = max(64_i64, max_mem_mb)
    do_mp    = .false.;               if (present(use_multipoles))  do_mp    = use_multipoles
    mp_theta = MULTIPOLE_DEFAULT_THETA; if (present(multipole_theta)) mp_theta = multipole_theta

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
    if (present(graph_in)) then
      graph_ptr => graph_in
    else
      call nearfield_graph_build(quad, local_graph, err)
      if (.not. err%is_ok()) return
      graph_ptr => local_graph
    end if

    nc = quad%ncells
    allocate(slot_of_pt(quad%nq), cell_active(nc), wf(quad%nq), wg(quad%nq), my_basins(nb), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate FMM Coulomb workspace")
      return
    end if

    if (present(slot_of_pt_in)) then
      slot_of_pt = slot_of_pt_in(1:quad%nq)
    else
      call build_point_slot_map(quad%nq, quad%basin_id, quad%status, nb, basin_ids, slot_of_pt)
    end if

    !$omp parallel do default(none) shared(quad, wf, wg, f_vals, g_vals) private(q) schedule(static)
    do q = 1_i64, quad%nq
      wf(q) = quad%w(q) * f_vals(q)
      wg(q) = quad%w(q) * g_vals(q)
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
      cell_active(ic) = (max_c > DEFAULT_CHARGE_SCREEN)
    end do
    !$omp end parallel do

    nb_my = 0_i32
    k_src = 0_i32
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

    ! Exclude clustered beta-sphere points from FMM3D (evaluated analytically in <10 ms via l<=5 multipoles!)
    has_beta = .false.
    n_oct = 0_i64
    do ic = 1_i32, nc
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
        has_beta = .true.
      else
        n_oct = n_oct + (p1 - p0 + 1_i64)
      end if
    end do

    allocate(cell_active_oct(nc))
    cell_active_oct = cell_active
    if (has_beta) then
      do ic = 1_i32, nc
        if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) cell_active_oct(ic) = .false.
      end do
      allocate(x_oct(3, max(1_i64, n_oct)), wf_oct(max(1_i64, n_oct)), &
               wg_oct(max(1_i64, n_oct)), slot_oct(max(1_i64, n_oct)))
      idx_o = 0_i64
      do ic = 1_i32, nc
        if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) cycle
        p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
        do q = p0, p1
          idx_o = idx_o + 1_i64
          x_oct(:, idx_o) = quad%x(:, q)
          wf_oct(idx_o)   = wf(q)
          wg_oct(idx_o)   = wg(q)
          slot_oct(idx_o) = slot_of_pt(q)
        end do
      end do
    end if

    if (do_mp .and. nb >= 2_i32) then
      allocate(pair_skip(nb, nb))
      pair_skip = .false.
      call build_basin_multipoles(quad%nq, quad%x(:, 1:quad%nq), wf, wg, slot_of_pt, nb, &
                                  MULTIPOLE_MAX_L, mp)
      do b = 1_i32, nb
        if (present(src_basin_mask)) then
          if (.not. src_basin_mask(b)) cycle
        end if
        do a = 1_i32, nb
          if (basins_are_well_separated(mp, a, b, mp_theta)) then
            pair_skip(a, b) = .true.
            if (rank == 0_i32) j_matrix(a, b) = eval_multipole_pair_energy(mp, a, b)
          end if
        end do
      end do
      if (has_beta) then
        if (n_oct > 0_i64) then
          call fmm_contract_single_density(n_oct, x_oct(:, 1:n_oct), wf_oct(1:n_oct), wg_oct(1:n_oct), &
                                           slot_oct(1:n_oct), nb, nb_my, my_basins(1:max(1_i32, nb_my)), &
                                           1.0_dp, eps, b_cap, mem_mb, j_matrix, err, perf=perf, &
                                           pair_skip=pair_skip)
        end if
        if (err%is_ok()) then
          t0 = wall_time_sec()
          call add_beta_sphere_coulomb_single(kern_ptr%beta_kerns, quad, f_vals, g_vals, slot_of_pt, &
                                              cell_active, nb, 1.0_dp, j_matrix, &
                                              rank_in=rank, nprocs_in=nprocs, pair_skip=pair_skip, &
                                              src_basin_mask=src_basin_mask)
          t1 = wall_time_sec()
          if (present(perf)) perf%t_nearfield = perf%t_nearfield + (t1 - t0)
        end if
      else
        call fmm_contract_single_density(quad%nq, quad%x(:, 1:quad%nq), wf, wg, slot_of_pt, nb, &
                                         nb_my, my_basins(1:max(1_i32, nb_my)), 1.0_dp, eps, &
                                         b_cap, mem_mb, j_matrix, err, perf=perf, pair_skip=pair_skip)
      end if
      deallocate(pair_skip)
    else
      if (has_beta) then
        if (n_oct > 0_i64) then
          call fmm_contract_single_density(n_oct, x_oct(:, 1:n_oct), wf_oct(1:n_oct), wg_oct(1:n_oct), &
                                           slot_oct(1:n_oct), nb, nb_my, my_basins(1:max(1_i32, nb_my)), &
                                           1.0_dp, eps, b_cap, mem_mb, j_matrix, err, perf=perf)
        end if
        if (err%is_ok()) then
          t0 = wall_time_sec()
          call add_beta_sphere_coulomb_single(kern_ptr%beta_kerns, quad, f_vals, g_vals, slot_of_pt, &
                                              cell_active, nb, 1.0_dp, j_matrix, &
                                              rank_in=rank, nprocs_in=nprocs, &
                                              src_basin_mask=src_basin_mask)
          t1 = wall_time_sec()
          if (present(perf)) perf%t_nearfield = perf%t_nearfield + (t1 - t0)
        end if
      else
        call fmm_contract_single_density(quad%nq, quad%x(:, 1:quad%nq), wf, wg, slot_of_pt, nb, &
                                         nb_my, my_basins(1:max(1_i32, nb_my)), 1.0_dp, eps, &
                                         b_cap, mem_mb, j_matrix, err, perf=perf)
      end if
    end if
    if (allocated(x_oct)) deallocate(x_oct, wf_oct, wg_oct, slot_oct)

    if (err%is_ok()) then
      t0 = wall_time_sec()
      call eval_nearfield_diff_single(kern_ptr, graph_ptr, quad, f_vals, g_vals, &
                                      slot_of_pt, cell_active_oct, nb, j_matrix, &
                                      rank_in=rank, nprocs_in=nprocs, &
                                      src_basin_mask=src_basin_mask)
      t1 = wall_time_sec()
      if (present(perf)) perf%t_nearfield = perf%t_nearfield + (t1 - t0)
    end if
    deallocate(cell_active_oct)

    if (present(mpi_ctx)) then
      err_loc = merge(0_i32, 1_i32, err%is_ok())
      call mpi_allreduce_max_i32(mpi_ctx, err_loc, err_glob, sync_err)
      if (err_glob /= 0_i32) then
        if (err%is_ok()) call err%set(LIBRSBINT_ERR_INTERNAL, "Remote MPI rank failed in FMM Coulomb")
      else if (sync_err%is_ok()) then
        call mpi_allreduce_sum_2d_dp(mpi_ctx, j_matrix, err)
      else
        err = sync_err
      end if
    end if

    deallocate(slot_of_pt, cell_active, wf, wg, my_basins)
  end subroutine compute_fmm_coulomb_matrix

  ! Support-sparse sub-domain FMM3D (or direct small-support fast path) for a SINGLE symmetric pair density
  subroutine compute_fmm_pair_sparse_coulomb(quad, p_vals, pair_weight, cell_active, &
                                             slot_of_pt, nb, out_mat, err, &
                                             eps_fmm, basin_rel_tol, kern_in, graph_in, &
                                             do_nearfield, max_batch_nd, max_mem_mb, perf, &
                                             src_basin_mask)
    type(quadrature_t),       intent(in)    :: quad
    real(dp),                 intent(in)    :: p_vals(quad%nq), pair_weight
    logical,                  intent(in)    :: cell_active(quad%ncells)
    integer(i32),             intent(in)    :: slot_of_pt(quad%nq), nb
    real(dp),                 intent(inout) :: out_mat(nb, nb)
    type(error_t),            intent(inout) :: err
    real(dp),                 intent(in),    optional :: eps_fmm, basin_rel_tol
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(nearfield_graph_t),  target, intent(in), optional :: graph_in
    logical,                  intent(in),    optional :: do_nearfield
    integer(i32),             intent(in),    optional :: max_batch_nd
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(perf_counters_t),    intent(inout), optional :: perf
    logical,                  intent(in),    optional :: src_basin_mask(:)

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(nearfield_graph_t),  target  :: local_graph
    type(nearfield_graph_t),  pointer :: graph_ptr
    integer(i32) :: ic, sa, sb, b, nb_act, nb_src, b_cap, nt, tid, istat
    integer(i64) :: p0, p1, q, nq_sub, idx, i, j, mem_mb
    integer(i32), allocatable :: b_act(:), b_src(:), b_to_loc(:), sub_slot(:), slot_masked(:)
    logical,      allocatable :: cell_active_oct(:)
    real(dp),     allocatable :: q_basin(:), x_sub(:,:), wp_sub(:), j_tl(:,:,:)
    real(dp) :: eps, btol_rel, q_tot, b_cut, t0, t1, dx, dy, dz, r, term
    logical :: run_nf, has_beta

    call fmm3d_check_available(err)
    if (.not. err%is_ok()) return
    if (nb <= 0_i32 .or. quad%nq <= 0_i64 .or. abs(pair_weight) <= 0.0_dp) then
      call err%clear(); return
    end if

    eps      = 1.0e-7_dp; if (present(eps_fmm))       eps      = eps_fmm
    btol_rel = 0.0_dp;    if (present(basin_rel_tol)) btol_rel = max(0.0_dp, basin_rel_tol)
    run_nf   = .true.;    if (present(do_nearfield))  run_nf   = do_nearfield
    b_cap    = 32_i32;    if (present(max_batch_nd))  b_cap    = max(1_i32, max_batch_nd)
    mem_mb   = 4096_i64;  if (present(max_mem_mb))    mem_mb   = max(64_i64, max_mem_mb)

    allocate(q_basin(nb), b_act(nb), b_src(nb), b_to_loc(nb), cell_active_oct(quad%ncells))
    cell_active_oct = cell_active
    has_beta = .false.
    q_basin = 0.0_dp; nq_sub = 0_i64
    do ic = 1_i32, quad%ncells
      if (.not. cell_active(ic)) cycle
      if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
        has_beta = .true.
        cell_active_oct(ic) = .false.
      end if
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      do q = p0, p1
        sa = slot_of_pt(q)
        if (sa > 0_i32 .and. sa <= nb) then
          q_basin(sa) = q_basin(sa) + abs(quad%w(q) * p_vals(q))
          if (quad%cells(ic)%cell_kind /= CELL_KIND_BETA_SPHERE) nq_sub = nq_sub + 1_i64
        end if
      end do
    end do

    q_tot = sum(q_basin)
    if (q_tot <= 0.0_dp .or. (nq_sub <= 0_i64 .and. .not. has_beta)) then
      deallocate(q_basin, b_act, b_src, b_to_loc, cell_active_oct); call err%clear(); return
    end if

    b_cut = btol_rel * q_tot
    nb_act = 0_i32; nb_src = 0_i32; b_to_loc = 0_i32
    do b = 1_i32, nb
      if (q_basin(b) > b_cut) then
        nb_act = nb_act + 1_i32
        b_act(nb_act) = b
        b_to_loc(b)   = nb_act
        if (present(src_basin_mask)) then
          if (src_basin_mask(b)) then
            nb_src = nb_src + 1_i32
            b_src(nb_src) = b
          end if
        else
          nb_src = nb_src + 1_i32
          b_src(nb_src) = b
        end if
      end if
    end do
    if (nb_act <= 0_i32 .or. nb_src <= 0_i32) then
      deallocate(q_basin, b_act, b_src, b_to_loc, cell_active_oct); call err%clear(); return
    end if

    if (nq_sub > 0_i64) then
      allocate(x_sub(3, nq_sub), wp_sub(nq_sub), sub_slot(nq_sub), stat=istat)
      if (istat /= 0) then
        deallocate(q_basin, b_act, b_src, b_to_loc, cell_active_oct)
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate sparse sub-domain arrays")
        return
      end if

      idx = 0_i64
      do ic = 1_i32, quad%ncells
        if (.not. cell_active_oct(ic)) cycle
        p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
        do q = p0, p1
          sa = slot_of_pt(q)
          if (sa > 0_i32 .and. sa <= nb) then
            if (b_to_loc(sa) > 0_i32) then
              idx = idx + 1_i64
              x_sub(:, idx) = quad%x(:, q)
              wp_sub(idx)   = quad%w(q) * p_vals(q)
              sub_slot(idx) = sa
            end if
          end if
        end do
      end do
      nq_sub = idx
    end if

    if (nq_sub > 0_i64) then
      if (nq_sub <= SMALL_SUPPORT_DIRECT_CUTOFF) then
        t0 = wall_time_sec()
        nt = max(1_i32, omp_max_threads_safe())
        allocate(j_tl(nb, nb, nt))
        j_tl = 0.0_dp
        !$omp parallel default(none) shared(nq_sub, x_sub, wp_sub, sub_slot, pair_weight, j_tl) &
        !$omp private(tid, i, j, sa, sb, dx, dy, dz, r, term)
        tid = omp_thread_num_safe() + 1_i32
        !$omp do schedule(dynamic, 16)
        do i = 1_i64, nq_sub
          sa = sub_slot(i)
          do j = i + 1_i64, nq_sub
            sb = sub_slot(j)
            dx = x_sub(1, i) - x_sub(1, j)
            dy = x_sub(2, i) - x_sub(2, j)
            dz = x_sub(3, i) - x_sub(3, j)
            r  = sqrt(dx*dx + dy*dy + dz*dz)
            if (r <= 1.0e-15_dp) cycle
            term = pair_weight * wp_sub(i) * wp_sub(j) / r
            j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + term
            j_tl(sb, sa, tid) = j_tl(sb, sa, tid) + term
          end do
        end do
        !$omp end do
        !$omp end parallel
        do tid = 1_i32, nt
          out_mat = out_mat + j_tl(:, :, tid)
        end do
        deallocate(j_tl)
        t1 = wall_time_sec()
        if (present(perf)) perf%t_fmm_solve = perf%t_fmm_solve + (t1 - t0)
      else
        call fmm_contract_single_density(nq_sub, x_sub(:, 1:nq_sub), wp_sub(1:nq_sub), wp_sub(1:nq_sub), &
                                         sub_slot(1:nq_sub), nb, nb_src, b_src(1:nb_src), &
                                         pair_weight, eps, b_cap, mem_mb, out_mat, err, perf=perf)
        if (.not. err%is_ok()) then
          deallocate(q_basin, b_act, b_src, b_to_loc, cell_active_oct, x_sub, wp_sub, sub_slot); return
        end if
      end if
    end if
    if (allocated(x_sub)) deallocate(x_sub, wp_sub, sub_slot)

    if (run_nf .or. has_beta) then
      if (present(kern_in)) then
        kern_ptr => kern_in
      else
        call nearfield_kernel_init(quad%rule_order, local_kern, err)
        if (.not. err%is_ok()) then; deallocate(q_basin, b_act, b_src, b_to_loc, cell_active_oct); return; end if
        kern_ptr => local_kern
      end if
      if (present(graph_in)) then
        graph_ptr => graph_in
      else
        call nearfield_graph_build(quad, local_graph, err)
        if (.not. err%is_ok()) then; deallocate(q_basin, b_act, b_src, b_to_loc, cell_active_oct); return; end if
        graph_ptr => local_graph
      end if

      t0 = wall_time_sec()
      allocate(j_tl(nb, nb, 1))
      j_tl = 0.0_dp
      if (nb_act < nb) then
        allocate(slot_masked(quad%nq))
        !$omp parallel do default(none) shared(quad, slot_of_pt, b_to_loc, nb, slot_masked) &
        !$omp private(q, sa) schedule(static)
        do q = 1_i64, quad%nq
          sa = slot_of_pt(q)
          if (sa > 0_i32 .and. sa <= nb) then
            slot_masked(q) = merge(sa, 0_i32, b_to_loc(sa) > 0_i32)
          else
            slot_masked(q) = 0_i32
          end if
        end do
        !$omp end parallel do
        if (has_beta) call add_beta_sphere_coulomb_single(kern_ptr%beta_kerns, quad, p_vals, p_vals, &
                                                          slot_masked, cell_active, nb, 1.0_dp, j_tl(:, :, 1), &
                                                          src_basin_mask=src_basin_mask)
        if (run_nf) call eval_nearfield_diff_single(kern_ptr, graph_ptr, quad, p_vals, p_vals, &
                                                    slot_masked, cell_active_oct, nb, j_tl(:, :, 1), &
                                                    src_basin_mask=src_basin_mask)
        deallocate(slot_masked)
      else
        if (has_beta) call add_beta_sphere_coulomb_single(kern_ptr%beta_kerns, quad, p_vals, p_vals, &
                                                          slot_of_pt, cell_active, nb, 1.0_dp, j_tl(:, :, 1), &
                                                          src_basin_mask=src_basin_mask)
        if (run_nf) call eval_nearfield_diff_single(kern_ptr, graph_ptr, quad, p_vals, p_vals, &
                                                    slot_of_pt, cell_active_oct, nb, j_tl(:, :, 1), &
                                                    src_basin_mask=src_basin_mask)
      end if
      out_mat = out_mat + pair_weight * j_tl(:, :, 1)
      deallocate(j_tl)
      t1 = wall_time_sec()
      if (present(perf)) perf%t_nearfield = perf%t_nearfield + (t1 - t0)
    end if

    deallocate(q_basin, b_act, b_src, b_to_loc, cell_active_oct)
    call err%clear()
  end subroutine compute_fmm_pair_sparse_coulomb

  ! Multi-pair FMM3D batch solver using wide batches + fused DGEMM CSR near-field correction.
  subroutine compute_fmm_pair_batch_coulomb(quad, n_pairs, pair_vals, pair_weights, &
                                            basin_ids, nb, out_mat, err, &
                                            eps_fmm, kern_in, graph_in, max_batch_nd, max_mem_mb, &
                                            perf, slot_of_pt_in, basin_rel_tol, src_basin_mask)
    type(quadrature_t),       intent(in)    :: quad
    integer(i32),             intent(in)    :: n_pairs, nb
    real(dp),                 intent(in)    :: pair_vals(quad%nq, n_pairs)
    real(dp),                 intent(in)    :: pair_weights(n_pairs)
    integer(i64),             intent(in)    :: basin_ids(:)
    real(dp),                 intent(inout) :: out_mat(nb, nb)
    type(error_t),            intent(inout) :: err
    real(dp),                 intent(in),    optional :: eps_fmm, basin_rel_tol
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(nearfield_graph_t),  target, intent(in), optional :: graph_in
    integer(i32),             intent(in),    optional :: max_batch_nd
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(perf_counters_t),    intent(inout), optional :: perf
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    logical,                  intent(in),    optional :: src_basin_mask(:)

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(nearfield_graph_t),  target  :: local_graph
    type(nearfield_graph_t),  pointer :: graph_ptr
    integer(i32), allocatable :: slot_of_pt(:), vec_pair(:), vec_basin(:)
    integer(i64), allocatable :: oct_idx(:)
    logical,      allocatable :: cell_mask(:,:)
    real(dp),     allocatable :: charges(:,:), pots(:,:), j_tl(:,:,:), q_b(:,:), x_oct(:,:)
    real(dp) :: eps, btol, q_tot, t0, t1, w_k, w_q, max_c
    integer(i32) :: nc, nt, tid, ic, sa, k, b, total_vecs, nd, v0, v1, d, iv, b_cap, istat
    integer(i64) :: q, qg, p0, p1, mem_mb, n_oct, idx_o
    logical :: has_beta

    call fmm3d_check_available(err)
    if (.not. err%is_ok()) return
    if (n_pairs <= 0_i32 .or. nb <= 0_i32 .or. quad%nq <= 0_i64) then
      call err%clear(); return
    end if

    eps    = 1.0e-7_dp;  if (present(eps_fmm))       eps    = eps_fmm
    btol   = 0.0_dp;     if (present(basin_rel_tol)) btol   = max(0.0_dp, basin_rel_tol)
    b_cap  = 32_i32;     if (present(max_batch_nd))  b_cap  = max(1_i32, max_batch_nd)
    mem_mb = 4096_i64;   if (present(max_mem_mb))    mem_mb = max(64_i64, max_mem_mb)

    if (present(kern_in)) then
      kern_ptr => kern_in
    else
      call nearfield_kernel_init(quad%rule_order, local_kern, err)
      if (.not. err%is_ok()) return
      kern_ptr => local_kern
    end if
    if (present(graph_in)) then
      graph_ptr => graph_in
    else
      call nearfield_graph_build(quad, local_graph, err)
      if (.not. err%is_ok()) return
      graph_ptr => local_graph
    end if

    nc = quad%ncells
    nt = max(1_i32, omp_max_threads_safe())

    allocate(slot_of_pt(quad%nq), vec_pair(n_pairs * nb), vec_basin(n_pairs * nb), &
             cell_mask(nc, n_pairs), j_tl(nb, nb, nt), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate FMM pair-batch workspace")
      return
    end if

    if (present(slot_of_pt_in)) then
      slot_of_pt = slot_of_pt_in(1:quad%nq)
    else
      call build_point_slot_map(quad%nq, quad%basin_id, quad%status, nb, basin_ids, slot_of_pt)
    end if

    iv = 0_i32
    if (btol > 0.0_dp) then
      allocate(q_b(nb, n_pairs))
      q_b = 0.0_dp
      !$omp parallel do default(none) shared(quad, n_pairs, nb, slot_of_pt, pair_vals, q_b) &
      !$omp private(k, q, sa) schedule(static)
      do k = 1_i32, n_pairs
        do q = 1_i64, quad%nq
          sa = slot_of_pt(q)
          if (sa > 0_i32 .and. sa <= nb) q_b(sa, k) = q_b(sa, k) + abs(quad%w(q) * pair_vals(q, k))
        end do
      end do
      !$omp end parallel do
      do k = 1_i32, n_pairs
        q_tot = sum(q_b(:, k))
        do b = 1_i32, nb
          if (present(src_basin_mask)) then
            if (.not. src_basin_mask(b)) cycle
          end if
          if (q_b(b, k) > btol * q_tot) then
            iv = iv + 1_i32; vec_pair(iv) = k; vec_basin(iv) = b
          end if
        end do
      end do
      deallocate(q_b)
    else
      do k = 1_i32, n_pairs
        do b = 1_i32, nb
          if (present(src_basin_mask)) then
            if (.not. src_basin_mask(b)) cycle
          end if
          iv = iv + 1_i32; vec_pair(iv) = k; vec_basin(iv) = b
        end do
      end do
    end if

    total_vecs = iv
    if (total_vecs <= 0_i32) then
      deallocate(slot_of_pt, vec_pair, vec_basin, cell_mask, j_tl)
      call err%clear(); return
    end if

    has_beta = .false.
    n_oct = 0_i64
    do ic = 1_i32, nc
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
        has_beta = .true.
      else
        n_oct = n_oct + (p1 - p0 + 1_i64)
      end if
    end do

    if (has_beta .and. n_oct > 0_i64) then
      allocate(oct_idx(n_oct), x_oct(3, n_oct), stat=istat)
      if (istat /= 0) then
        deallocate(slot_of_pt, vec_pair, vec_basin, cell_mask, j_tl)
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate octree FMM index buffers")
        return
      end if
      idx_o = 0_i64
      do ic = 1_i32, nc
        if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) cycle
        p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
        do q = p0, p1
          idx_o = idx_o + 1_i64
          oct_idx(idx_o)  = q
          x_oct(:, idx_o) = quad%x(:, q)
        end do
      end do
    end if

    if (n_oct > 0_i64) then
      nd = choose_fmm_batch_nd(n_oct, total_vecs, mem_mb, b_cap)
      allocate(charges(nd, n_oct), pots(nd, n_oct), stat=istat)
      if (istat /= 0) then
        if (allocated(oct_idx)) deallocate(oct_idx, x_oct)
        deallocate(slot_of_pt, vec_pair, vec_basin, cell_mask, j_tl)
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate FMM pair-batch charge/pot buffers")
        return
      end if

      t0 = wall_time_sec()
      v0 = 1_i32
      do while (v0 <= total_vecs)
        v1 = min(total_vecs, v0 + nd - 1_i32)
        d  = v1 - v0 + 1_i32

        if (has_beta) then
          !$omp parallel do default(none) shared(n_oct, oct_idx, quad, charges, slot_of_pt, pair_vals, vec_pair, vec_basin, v0, d) &
          !$omp private(q, qg, sa, iv, k, b) schedule(static)
          do q = 1_i64, n_oct
            qg = oct_idx(q)
            sa = slot_of_pt(qg)
            do iv = 1_i32, d
              b = vec_basin(v0 + iv - 1_i32)
              if (sa == b) then
                k = vec_pair(v0 + iv - 1_i32)
                charges(iv, q) = quad%w(qg) * pair_vals(qg, k)
              else
                charges(iv, q) = 0.0_dp
              end if
            end do
          end do
          !$omp end parallel do
          call fmm_eval_potentials_vec(n_oct, x_oct, d, charges(1:d, :), eps, pots(1:d, :), err)
        else
          !$omp parallel do default(none) shared(quad, charges, slot_of_pt, pair_vals, vec_pair, vec_basin, v0, d) &
          !$omp private(q, sa, iv, k, b) schedule(static)
          do q = 1_i64, quad%nq
            sa = slot_of_pt(q)
            do iv = 1_i32, d
              b = vec_basin(v0 + iv - 1_i32)
              if (sa == b) then
                k = vec_pair(v0 + iv - 1_i32)
                charges(iv, q) = quad%w(q) * pair_vals(q, k)
              else
                charges(iv, q) = 0.0_dp
              end if
            end do
          end do
          !$omp end parallel do
          call fmm_eval_potentials_vec(quad%nq, quad%x(:, 1:quad%nq), d, &
                                       charges(1:d, :), eps, pots(1:d, :), err)
        end if
        if (.not. err%is_ok()) then
          if (allocated(oct_idx)) deallocate(oct_idx, x_oct)
          deallocate(slot_of_pt, vec_pair, vec_basin, charges, pots, cell_mask, j_tl)
          return
        end if
        if (present(perf)) perf%n_fmm_calls = perf%n_fmm_calls + 1_i64

        j_tl = 0.0_dp
        if (has_beta) then
          !$omp parallel default(none) &
          !$omp shared(n_oct, oct_idx, quad, slot_of_pt, pair_vals, pair_weights, pots, vec_pair, vec_basin, v0, d, j_tl) &
          !$omp private(tid, q, qg, sa, iv, k, b, w_k, w_q)
          tid = omp_thread_num_safe() + 1_i32
          !$omp do schedule(static)
          do q = 1_i64, n_oct
            qg = oct_idx(q)
            sa = slot_of_pt(qg)
            if (sa > 0_i32) then
              do iv = 1_i32, d
                k   = vec_pair(v0 + iv - 1_i32)
                b   = vec_basin(v0 + iv - 1_i32)
                w_k = pair_weights(k)
                w_q = quad%w(qg) * pair_vals(qg, k)
                j_tl(sa, b, tid) = j_tl(sa, b, tid) + w_k * w_q * pots(iv, q)
              end do
            end if
          end do
          !$omp end do
          !$omp end parallel
        else
          !$omp parallel default(none) &
          !$omp shared(quad, slot_of_pt, pair_vals, pair_weights, pots, vec_pair, vec_basin, v0, d, j_tl) &
          !$omp private(tid, q, sa, iv, k, b, w_k, w_q)
          tid = omp_thread_num_safe() + 1_i32
          !$omp do schedule(static)
          do q = 1_i64, quad%nq
            sa = slot_of_pt(q)
            if (sa > 0_i32) then
              do iv = 1_i32, d
                k   = vec_pair(v0 + iv - 1_i32)
                b   = vec_basin(v0 + iv - 1_i32)
                w_k = pair_weights(k)
                w_q = quad%w(q) * pair_vals(q, k)
                j_tl(sa, b, tid) = j_tl(sa, b, tid) + w_k * w_q * pots(iv, q)
              end do
            end if
          end do
          !$omp end do
          !$omp end parallel
        end if

        do tid = 1_i32, nt
          out_mat = out_mat + j_tl(:, :, tid)
        end do
        v0 = v1 + 1_i32
      end do
      t1 = wall_time_sec()
      if (present(perf)) perf%t_fmm_solve = perf%t_fmm_solve + (t1 - t0)
      deallocate(charges, pots)
    end if
    if (allocated(oct_idx)) deallocate(oct_idx, x_oct)

    t0 = wall_time_sec()
    !$omp parallel do default(none) shared(quad, nc, n_pairs, pair_vals, slot_of_pt, cell_mask) &
    !$omp private(ic, k, p0, p1, q, max_c) schedule(static)
    do ic = 1_i32, nc
      p0 = quad%cell_offsets(ic); p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      do k = 1_i32, n_pairs
        max_c = 0.0_dp
        do q = p0, p1
          if (slot_of_pt(q) > 0_i32) max_c = max(max_c, abs(quad%w(q) * pair_vals(q, k)))
        end do
        cell_mask(ic, k) = (max_c > DEFAULT_CHARGE_SCREEN)
      end do
    end do
    !$omp end parallel do

    if (has_beta) then
      call add_beta_sphere_coulomb_batch(kern_ptr%beta_kerns, quad, n_pairs, pair_vals, &
                                         pair_weights, cell_mask, slot_of_pt, nb, out_mat, &
                                         src_basin_mask=src_basin_mask)
      do ic = 1_i32, nc
        if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) cell_mask(ic, :) = .false.
      end do
    end if

    call eval_nearfield_diff_batch(kern_ptr, graph_ptr, quad, n_pairs, pair_vals, &
                                   pair_weights, cell_mask, slot_of_pt, nb, out_mat, &
                                   src_basin_mask=src_basin_mask)
    t1 = wall_time_sec()
    if (present(perf)) perf%t_nearfield = perf%t_nearfield + (t1 - t0)

    deallocate(slot_of_pt, vec_pair, vec_basin, cell_mask, j_tl)
    call err%clear()
  end subroutine compute_fmm_pair_batch_coulomb

end module librsbint_fmm_adapter
