module librsbint_fmm_adapter
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_constants,   only: FOUR_PI
  use librsbint_errors,      only: error_t, LIBRSBINT_ERR_NOT_BUILT, LIBRSBINT_ERR_INVALID_ARG, &
                                   LIBRSBINT_ERR_ALLOC, LIBRSBINT_ERR_INTERNAL
  use librsbint_build_info,  only: LIBRSBINT_HAS_FMM3D
  use librsbint_labels,      only: CLASS_OK
  use librsbint_adaptive,    only: quadrature_t
  use librsbint_nearfield,   only: nearfield_kernel_t, nearfield_kernel_init, &
                                   nearfield_graph_t, nearfield_graph_build, &
                                   eval_nearfield_diff_single, eval_nearfield_diff_batch
  use librsbint_omp_utils,   only: omp_max_threads_safe, omp_thread_num_safe
  use librsbint_mpi_context, only: mpi_context_t, mpi_allreduce_sum_2d_dp
  use librsbint_timers,      only: perf_counters_t, wall_time_sec, choose_fmm_batch_nd
  implicit none
  private

  integer(i64), parameter :: SMALL_SUPPORT_DIRECT_CUTOFF = 1024_i64

#ifdef HAVE_FMM3D
  interface
    ! FMM3D vectorized source-to-source Laplace potential (integer*8 dimensions)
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

  pure integer(i32) function find_slot(basin_ids, nb, bid) result(s)
    integer(i64), intent(in) :: basin_ids(:), bid
    integer(i32), intent(in) :: nb
    integer(i32) :: lo, hi, mid
    s = 0_i32; lo = 1_i32; hi = nb
    do while (lo <= hi)
      mid = (lo + hi) / 2_i32
      if (basin_ids(mid) == bid) then
        s = mid; return
      else if (basin_ids(mid) < bid) then
        lo = mid + 1_i32
      else
        hi = mid - 1_i32
      end if
    end do
  end function find_slot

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
      call err%clear()
      return
    end if

    nd64 = int(nd, i64)
    eps_clamped = max(1.0e-14_dp, min(eps, 1.0e-1_dp))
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

  ! Compute continuous-cell Coulomb matrix J_AB(f, g) using FMM3D for far-field + fused CSR near-field:
  !   J_AB = J_AB^{FMM-raw} + (J_AB^{near,continuous} - J_AB^{near,discrete})
  ! Supports MPI rank distribution over source basins and CSR near-field pairs.
  subroutine compute_fmm_coulomb_matrix(quad, f_vals, g_vals, basin_ids, nb, j_matrix, err, &
                                        eps_fmm, kern_in, graph_in, max_batch_nd, max_mem_mb, &
                                        perf, slot_of_pt_in, mpi_ctx)
    type(quadrature_t),       intent(in)    :: quad
    real(dp),                 intent(in)    :: f_vals(:), g_vals(:)
    integer(i64),             intent(in)    :: basin_ids(:)
    integer(i32),             intent(in)    :: nb
    real(dp),                 intent(out)   :: j_matrix(nb, nb)
    type(error_t),            intent(inout) :: err
    real(dp),                 intent(in),    optional :: eps_fmm
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    type(nearfield_graph_t),  target, intent(in), optional :: graph_in
    integer(i32),             intent(in),    optional :: max_batch_nd
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(perf_counters_t),    intent(inout), optional :: perf
    integer(i32),             intent(in),    optional :: slot_of_pt_in(:)
    type(mpi_context_t),      intent(in),    optional :: mpi_ctx

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(nearfield_graph_t),  target  :: local_graph
    type(nearfield_graph_t),  pointer :: graph_ptr
    integer(i32), allocatable :: slot_of_pt(:), my_basins(:)
    logical,      allocatable :: cell_active(:)
    real(dp),     allocatable :: wf(:), wg(:), charges(:,:), pots(:,:), j_tl(:,:,:)
    real(dp) :: eps, t0, t1, max_c
    integer(i32) :: nc, nt, tid, ic, sa, b, nb_my, b0, b1, nd, d, iv, b_cap, istat
    integer(i32) :: rank, nprocs
    integer(i64) :: q, p0, p1, mem_mb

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

    eps    = 1.0e-7_dp;  if (present(eps_fmm))      eps    = eps_fmm
    b_cap  = 32_i32;     if (present(max_batch_nd)) b_cap  = max(1_i32, max_batch_nd)
    mem_mb = 4096_i64;   if (present(max_mem_mb))   mem_mb = max(64_i64, max_mem_mb)

    rank   = 0_i32
    nprocs = 1_i32
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank   = mpi_ctx%rank
        nprocs = mpi_ctx%nprocs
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
    nt = max(1_i32, omp_max_threads_safe())
    allocate(slot_of_pt(quad%nq), cell_active(nc), wf(quad%nq), wg(quad%nq), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate FMM Coulomb workspace")
      return
    end if

    if (present(slot_of_pt_in)) then
      !$omp parallel do default(none) &
      !$omp shared(quad, slot_of_pt, slot_of_pt_in, wf, wg, f_vals, g_vals) &
      !$omp private(q) schedule(static)
      do q = 1_i64, quad%nq
        slot_of_pt(q) = slot_of_pt_in(q)
        wf(q) = quad%w(q) * f_vals(q)
        wg(q) = quad%w(q) * g_vals(q)
      end do
      !$omp end parallel do
    else
      !$omp parallel do default(none) &
      !$omp shared(quad, basin_ids, nb, slot_of_pt, wf, wg, f_vals, g_vals) &
      !$omp private(q) schedule(static)
      do q = 1_i64, quad%nq
        if (quad%status(q) == CLASS_OK .and. quad%basin_id(q) > 0_i64) then
          slot_of_pt(q) = find_slot(basin_ids, nb, quad%basin_id(q))
        else
          slot_of_pt(q) = 0_i32
        end if
        wf(q) = quad%w(q) * f_vals(q)
        wg(q) = quad%w(q) * g_vals(q)
      end do
      !$omp end parallel do
    end if

    !$omp parallel do default(none) &
    !$omp shared(quad, nc, slot_of_pt, wf, wg, cell_active) &
    !$omp private(ic, p0, p1, q, max_c) schedule(static)
    do ic = 1_i32, nc
      p0 = quad%cell_offsets(ic)
      p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      max_c = 0.0_dp
      do q = p0, p1
        if (slot_of_pt(q) > 0_i32) max_c = max(max_c, abs(wf(q)), abs(wg(q)))
      end do
      cell_active(ic) = (max_c > 1.0e-16_dp)
    end do
    !$omp end parallel do

    ! Build assigned source basins for this MPI rank
    nb_my = 0_i32
    allocate(my_basins(nb))
    do b = rank + 1_i32, nb, nprocs
      nb_my = nb_my + 1_i32
      my_basins(nb_my) = b
    end do

    ! 1. Batched multi-density FMM3D solve over assigned source basins B
    if (nb_my > 0_i32) then
      nd = choose_fmm_batch_nd(quad%nq, nb_my, mem_mb, b_cap)
      allocate(charges(nd, quad%nq), pots(nd, quad%nq), j_tl(nb, nb, nt), stat=istat)
      if (istat /= 0) then
        deallocate(slot_of_pt, cell_active, wf, wg, my_basins)
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate FMM batch charge/pot buffers")
        return
      end if

      t0 = wall_time_sec()
      b0 = 1_i32
      do while (b0 <= nb_my)
        b1 = min(nb_my, b0 + nd - 1_i32)
        d  = b1 - b0 + 1_i32

        !$omp parallel do default(none) &
        !$omp shared(quad, charges, slot_of_pt, wg, my_basins, b0, d) &
        !$omp private(q, sa, iv) schedule(static)
        do q = 1_i64, quad%nq
          charges(1:d, q) = 0.0_dp
          sa = slot_of_pt(q)
          if (sa > 0_i32) then
            do iv = 1_i32, d
              if (my_basins(b0 + iv - 1_i32) == sa) then
                charges(iv, q) = wg(q)
                exit
              end if
            end do
          end if
        end do
        !$omp end parallel do

        call fmm_eval_potentials_vec(quad%nq, quad%x(:, 1:quad%nq), d, &
                                     charges(1:d, :), eps, pots(1:d, :), err)
        if (.not. err%is_ok()) then
          deallocate(charges, pots, j_tl, slot_of_pt, cell_active, wf, wg, my_basins)
          return
        end if
        if (present(perf)) perf%n_fmm_calls = perf%n_fmm_calls + 1_i64

        ! OpenMP-parallel contraction of target potentials into J(A, B)
        j_tl = 0.0_dp
        !$omp parallel default(none) shared(quad, slot_of_pt, wf, pots, my_basins, b0, d, j_tl) &
        !$omp private(tid, q, sa, iv, b)
        tid = omp_thread_num_safe() + 1_i32
        !$omp do schedule(static)
        do q = 1_i64, quad%nq
          sa = slot_of_pt(q)
          if (sa > 0_i32) then
            do iv = 1_i32, d
              b = my_basins(b0 + iv - 1_i32)
              j_tl(sa, b, tid) = j_tl(sa, b, tid) + wf(q) * pots(iv, q)
            end do
          end if
        end do
        !$omp end do
        !$omp end parallel

        do tid = 1_i32, nt
          j_matrix = j_matrix + j_tl(:, :, tid)
        end do
        b0 = b1 + 1_i32
      end do
      t1 = wall_time_sec()
      if (present(perf)) perf%t_fmm_solve = perf%t_fmm_solve + (t1 - t0)
      deallocate(charges, pots, j_tl)
    end if
    deallocate(my_basins)

    ! 2. Fused CSR near-field (cont - disc) correction in O(ncells)
    t0 = wall_time_sec()
    call eval_nearfield_diff_single(kern_ptr, graph_ptr, quad, f_vals, g_vals, &
                                    slot_of_pt, cell_active, nb, j_matrix, &
                                    rank_in=rank, nprocs_in=nprocs)
    t1 = wall_time_sec()
    if (present(perf)) perf%t_nearfield = perf%t_nearfield + (t1 - t0)

    if (present(mpi_ctx)) then
      call mpi_allreduce_sum_2d_dp(mpi_ctx, j_matrix, err)
      if (.not. err%is_ok()) then
        deallocate(slot_of_pt, cell_active, wf, wg)
        return
      end if
    end if

    deallocate(slot_of_pt, cell_active, wf, wg)
    call err%clear()
  end subroutine compute_fmm_coulomb_matrix

  ! Support-sparse sub-domain FMM3D (or direct small-support fast path) for a SINGLE symmetric
  ! pair density p_vals(1:nq) with active-cell mask cell_active(1:ncells).
  ! Accumulates ONLY the raw discrete far+near sum into out_mat(nb, nb) when do_nearfield=.false.
  ! (so callers can batch near-field diffs via DGEMM), or includes fused CSR near-field diff when .true.
  subroutine compute_fmm_pair_sparse_coulomb(quad, p_vals, pair_weight, cell_active, &
                                             slot_of_pt, nb, out_mat, err, &
                                             eps_fmm, basin_rel_tol, kern_in, graph_in, &
                                             do_nearfield, max_batch_nd, max_mem_mb, perf)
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

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(nearfield_graph_t),  target  :: local_graph
    type(nearfield_graph_t),  pointer :: graph_ptr
    integer(i32) :: ic, sa, sb, b, nb_act, b0, b1, d, iv, nd, b_cap, nt, tid, istat
    integer(i64) :: p0, p1, q, nq_sub, idx, i, j, mem_mb
    integer(i32), allocatable :: b_act(:), b_to_loc(:), sub_slot(:), slot_masked(:)
    real(dp),     allocatable :: q_basin(:), x_sub(:,:), wp_sub(:), charges(:,:), pots(:,:), j_tl(:,:,:)
    real(dp) :: eps, btol_rel, q_tot, b_cut, t0, t1, dx, dy, dz, r, term
    logical :: run_nf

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

    ! 1. Count active points and compute per-basin L1 weight on active cells
    allocate(q_basin(nb), b_act(nb), b_to_loc(nb))
    q_basin = 0.0_dp
    nq_sub  = 0_i64
    do ic = 1_i32, quad%ncells
      if (.not. cell_active(ic)) cycle
      p0 = quad%cell_offsets(ic)
      p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      do q = p0, p1
        sa = slot_of_pt(q)
        if (sa > 0_i32 .and. sa <= nb) then
          q_basin(sa) = q_basin(sa) + abs(quad%w(q) * p_vals(q))
          nq_sub = nq_sub + 1_i64
        end if
      end do
    end do

    q_tot = sum(q_basin)
    if (nq_sub <= 0_i64 .or. q_tot <= 0.0_dp) then
      deallocate(q_basin, b_act, b_to_loc)
      call err%clear(); return
    end if

    b_cut  = btol_rel * q_tot
    nb_act = 0_i32
    b_to_loc = 0_i32
    do b = 1_i32, nb
      if (q_basin(b) > b_cut) then
        nb_act = nb_act + 1_i32
        b_act(nb_act) = b
        b_to_loc(b)   = nb_act
      end if
    end do
    if (nb_act <= 0_i32) then
      deallocate(q_basin, b_act, b_to_loc)
      call err%clear(); return
    end if

    ! 2. Gather compact sub-domain points (only active cells and active basins)
    allocate(x_sub(3, nq_sub), wp_sub(nq_sub), sub_slot(nq_sub), stat=istat)
    if (istat /= 0) then
      deallocate(q_basin, b_act, b_to_loc)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate sparse sub-domain arrays")
      return
    end if

    idx = 0_i64
    do ic = 1_i32, quad%ncells
      if (.not. cell_active(ic)) cycle
      p0 = quad%cell_offsets(ic)
      p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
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

    if (nq_sub <= 0_i64) then
      deallocate(q_basin, b_act, b_to_loc, x_sub, wp_sub, sub_slot)
      call err%clear(); return
    end if

    nt = max(1_i32, omp_max_threads_safe())
    allocate(j_tl(nb, nb, nt))

    ! 3. Evaluate discrete sub-domain Coulomb sum (direct for tiny supports, FMM3D otherwise)
    t0 = wall_time_sec()
    if (nq_sub <= SMALL_SUPPORT_DIRECT_CUTOFF) then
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
    else
      nd = choose_fmm_batch_nd(nq_sub, nb_act, mem_mb, b_cap)
      allocate(charges(nd, nq_sub), pots(nd, nq_sub), stat=istat)
      if (istat /= 0) then
        deallocate(q_basin, b_act, b_to_loc, x_sub, wp_sub, sub_slot, j_tl)
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate sub-domain FMM charge/pot buffers")
        return
      end if

      b0 = 1_i32
      do while (b0 <= nb_act)
        b1 = min(nb_act, b0 + nd - 1_i32)
        d  = b1 - b0 + 1_i32

        !$omp parallel do default(none) &
        !$omp shared(nq_sub, charges, sub_slot, b_to_loc, wp_sub, b0, b1, d) &
        !$omp private(q, sa, iv) schedule(static)
        do q = 1_i64, nq_sub
          charges(1:d, q) = 0.0_dp
          sa = b_to_loc(sub_slot(q))
          if (sa >= b0 .and. sa <= b1) then
            iv = sa - b0 + 1_i32
            charges(iv, q) = wp_sub(q)
          end if
        end do
        !$omp end parallel do

        call fmm_eval_potentials_vec(nq_sub, x_sub(:, 1:nq_sub), d, &
                                     charges(1:d, :), eps, pots(1:d, :), err)
        if (.not. err%is_ok()) then
          deallocate(charges, pots, q_basin, b_act, b_to_loc, x_sub, wp_sub, sub_slot, j_tl)
          return
        end if
        if (present(perf)) perf%n_fmm_calls = perf%n_fmm_calls + 1_i64

        j_tl = 0.0_dp
        !$omp parallel default(none) shared(nq_sub, sub_slot, wp_sub, pots, b_act, b0, d, pair_weight, j_tl) &
        !$omp private(tid, q, sa, iv, sb)
        tid = omp_thread_num_safe() + 1_i32
        !$omp do schedule(static)
        do q = 1_i64, nq_sub
          sa = sub_slot(q)
          do iv = 1_i32, d
            sb = b_act(b0 + iv - 1_i32)
            j_tl(sa, sb, tid) = j_tl(sa, sb, tid) + pair_weight * wp_sub(q) * pots(iv, q)
          end do
        end do
        !$omp end do
        !$omp end parallel

        do tid = 1_i32, nt
          out_mat = out_mat + j_tl(:, :, tid)
        end do
        b0 = b1 + 1_i32
      end do
      deallocate(charges, pots)
    end if
    t1 = wall_time_sec()
    if (present(perf)) perf%t_fmm_solve = perf%t_fmm_solve + (t1 - t0)

    deallocate(x_sub, wp_sub, sub_slot, j_tl)

    ! 4. Optional fused CSR near-field correction (matched exactly to active basins + active cells)
    if (run_nf) then
      if (present(kern_in)) then
        kern_ptr => kern_in
      else
        call nearfield_kernel_init(quad%rule_order, local_kern, err)
        if (.not. err%is_ok()) then
          deallocate(q_basin, b_act, b_to_loc); return
        end if
        kern_ptr => local_kern
      end if
      if (present(graph_in)) then
        graph_ptr => graph_in
      else
        call nearfield_graph_build(quad, local_graph, err)
        if (.not. err%is_ok()) then
          deallocate(q_basin, b_act, b_to_loc); return
        end if
        graph_ptr => local_graph
      end if

      t0 = wall_time_sec()
      allocate(j_tl(nb, nb, 1))
      j_tl = 0.0_dp
      if (nb_act < nb) then
        allocate(slot_masked(quad%nq))
        !$omp parallel do default(none) &
        !$omp shared(quad, slot_of_pt, b_to_loc, nb, slot_masked) &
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
        call eval_nearfield_diff_single(kern_ptr, graph_ptr, quad, p_vals, p_vals, &
                                        slot_masked, cell_active, nb, j_tl(:, :, 1))
        deallocate(slot_masked)
      else
        call eval_nearfield_diff_single(kern_ptr, graph_ptr, quad, p_vals, p_vals, &
                                        slot_of_pt, cell_active, nb, j_tl(:, :, 1))
      end if
      out_mat = out_mat + pair_weight * j_tl(:, :, 1)
      deallocate(j_tl)
      t1 = wall_time_sec()
      if (present(perf)) perf%t_nearfield = perf%t_nearfield + (t1 - t0)
    end if

    deallocate(q_basin, b_act, b_to_loc)
    call err%clear()
  end subroutine compute_fmm_pair_sparse_coulomb

  ! Multi-pair FMM3D batch solver using wide batches + fused DGEMM CSR near-field correction.
  ! Optional basin_rel_tol skips zero/negligible (pair, basin) source vectors.
  subroutine compute_fmm_pair_batch_coulomb(quad, n_pairs, pair_vals, pair_weights, &
                                            basin_ids, nb, out_mat, err, &
                                            eps_fmm, kern_in, graph_in, max_batch_nd, max_mem_mb, &
                                            perf, slot_of_pt_in, basin_rel_tol)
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

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    type(nearfield_graph_t),  target  :: local_graph
    type(nearfield_graph_t),  pointer :: graph_ptr
    integer(i32), allocatable :: slot_of_pt(:), vec_pair(:), vec_basin(:)
    logical,      allocatable :: cell_mask(:,:)
    real(dp),     allocatable :: charges(:,:), pots(:,:), j_tl(:,:,:), q_b(:)
    real(dp) :: eps, btol, q_tot, t0, t1, w_k, w_q, max_c
    integer(i32) :: nc, nt, tid, ic, sa, k, b, total_vecs, nd, v0, v1, d, iv, b_cap, istat
    integer(i64) :: q, p0, p1, mem_mb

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
             cell_mask(nc, n_pairs), j_tl(nb, nb, nt), q_b(nb), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate FMM pair-batch workspace")
      return
    end if

    if (present(slot_of_pt_in)) then
      slot_of_pt = slot_of_pt_in(1:quad%nq)
    else
      !$omp parallel do default(none) shared(quad, basin_ids, nb, slot_of_pt) private(q) schedule(static)
      do q = 1_i64, quad%nq
        if (quad%status(q) == CLASS_OK .and. quad%basin_id(q) > 0_i64) then
          slot_of_pt(q) = find_slot(basin_ids, nb, quad%basin_id(q))
        else
          slot_of_pt(q) = 0_i32
        end if
      end do
      !$omp end parallel do
    end if

    ! Pack only active (pair, basin) source vectors
    iv = 0_i32
    do k = 1_i32, n_pairs
      if (btol > 0.0_dp) then
        q_b = 0.0_dp
        do q = 1_i64, quad%nq
          sa = slot_of_pt(q)
          if (sa > 0_i32 .and. sa <= nb) q_b(sa) = q_b(sa) + abs(quad%w(q) * pair_vals(q, k))
        end do
        q_tot = sum(q_b)
        do b = 1_i32, nb
          if (q_b(b) > btol * q_tot) then
            iv = iv + 1_i32
            vec_pair(iv)  = k
            vec_basin(iv) = b
          end if
        end do
      else
        do b = 1_i32, nb
          iv = iv + 1_i32
          vec_pair(iv)  = k
          vec_basin(iv) = b
        end do
      end if
    end do
    deallocate(q_b)

    total_vecs = iv
    if (total_vecs <= 0_i32) then
      deallocate(slot_of_pt, vec_pair, vec_basin, cell_mask, j_tl)
      call err%clear(); return
    end if

    nd = choose_fmm_batch_nd(quad%nq, total_vecs, mem_mb, b_cap)
    allocate(charges(nd, quad%nq), pots(nd, quad%nq), stat=istat)
    if (istat /= 0) then
      deallocate(slot_of_pt, vec_pair, vec_basin, cell_mask, j_tl)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate FMM pair-batch charge/pot buffers")
      return
    end if

    ! 1. Multi-density FMM3D across all (pair, basin) vectors in nd-wide batches
    t0 = wall_time_sec()
    v0 = 1_i32
    do while (v0 <= total_vecs)
      v1 = min(total_vecs, v0 + nd - 1_i32)
      d  = v1 - v0 + 1_i32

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
      if (.not. err%is_ok()) then
        deallocate(slot_of_pt, vec_pair, vec_basin, charges, pots, cell_mask, j_tl)
        return
      end if
      if (present(perf)) perf%n_fmm_calls = perf%n_fmm_calls + 1_i64

      j_tl = 0.0_dp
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

      do tid = 1_i32, nt
        out_mat = out_mat + j_tl(:, :, tid)
      end do
      v0 = v1 + 1_i32
    end do
    t1 = wall_time_sec()
    if (present(perf)) perf%t_fmm_solve = perf%t_fmm_solve + (t1 - t0)

    ! 2. Fused DGEMM CSR near-field diff across all pairs in the batch simultaneously
    t0 = wall_time_sec()
    !$omp parallel do default(none) shared(quad, nc, n_pairs, pair_vals, slot_of_pt, cell_mask) &
    !$omp private(ic, k, p0, p1, q, max_c) schedule(static)
    do ic = 1_i32, nc
      p0 = quad%cell_offsets(ic)
      p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      do k = 1_i32, n_pairs
        max_c = 0.0_dp
        do q = p0, p1
          if (slot_of_pt(q) > 0_i32) max_c = max(max_c, abs(quad%w(q) * pair_vals(q, k)))
        end do
        cell_mask(ic, k) = (max_c > 1.0e-16_dp)
      end do
    end do
    !$omp end parallel do

    call eval_nearfield_diff_batch(kern_ptr, graph_ptr, quad, n_pairs, pair_vals, &
                                   pair_weights, cell_mask, slot_of_pt, nb, out_mat)
    t1 = wall_time_sec()
    if (present(perf)) perf%t_nearfield = perf%t_nearfield + (t1 - t0)

    deallocate(slot_of_pt, vec_pair, vec_basin, charges, pots, cell_mask, j_tl)
    call err%clear()
  end subroutine compute_fmm_pair_batch_coulomb

end module librsbint_fmm_adapter
