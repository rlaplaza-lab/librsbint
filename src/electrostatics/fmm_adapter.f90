module librsbint_fmm_adapter
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_constants,   only: FOUR_PI
  use librsbint_errors,      only: error_t, LIBRSBINT_ERR_NOT_BUILT, LIBRSBINT_ERR_INVALID_ARG, &
                                   LIBRSBINT_ERR_ALLOC, LIBRSBINT_ERR_INTERNAL
  use librsbint_build_info,  only: LIBRSBINT_HAS_FMM3D
  use librsbint_labels,      only: CLASS_OK
  use librsbint_adaptive,    only: quadrature_t
  use librsbint_nearfield,   only: nearfield_kernel_t, nearfield_kernel_init, &
                                   cells_are_near, eval_nearfield_pair, eval_nearfield_discrete_pair
  use librsbint_omp_utils,   only: omp_max_threads_safe, omp_thread_num_safe
  use librsbint_timers,      only: perf_counters_t, wall_time_sec, choose_fmm_batch_nd
  implicit none
  private

#ifdef HAVE_FMM3D
  interface
    ! FMM3D vectorized source-to-source Laplace potential:
    !   u_l(x_i) = sum_{j /= i} (1 / (4*pi)) * charge(l, j) / |x_i - x_j|
    ! NOTE: FMM3D uses explicit 64-bit integers (integer*8) for nd, nsource, and ier!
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
    ! FMM3D Laplace kernel includes 1/(4*pi); multiply by 4*pi for atomic-unit 1/r12
    pots = FOUR_PI * pots
    call err%clear()
#else
    pots = 0.0_dp
    call fmm3d_check_available(err)
#endif
  end subroutine fmm_eval_potentials_vec

  ! Compute continuous-cell Coulomb matrix J_AB(f, g) using FMM3D for far-field + exact near-field correction:
  !   J_AB = J_AB^{FMM-raw} - J_AB^{near,discrete} + J_AB^{near,continuous}
  subroutine compute_fmm_coulomb_matrix(quad, f_vals, g_vals, basin_ids, nb, j_matrix, err, &
                                        eps_fmm, kern_in, max_batch_nd, max_mem_mb, perf)
    type(quadrature_t),       intent(in)    :: quad
    real(dp),                 intent(in)    :: f_vals(:), g_vals(:)
    integer(i64),             intent(in)    :: basin_ids(:)
    integer(i32),             intent(in)    :: nb
    real(dp),                 intent(out)   :: j_matrix(nb, nb)
    type(error_t),            intent(inout) :: err
    real(dp),                 intent(in),    optional :: eps_fmm
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    integer(i32),             intent(in),    optional :: max_batch_nd
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(perf_counters_t),    intent(inout), optional :: perf

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    integer(i32), allocatable :: slot_of_pt(:)
    logical,      allocatable :: cell_active(:)
    real(dp),     allocatable :: wf(:), wg(:), charges(:,:), pots(:,:)
    real(dp),     allocatable :: j_fmm(:,:), j_cont_tl(:,:,:), j_disc_tl(:,:,:)
    real(dp) :: eps, t0, t1, max_c
    integer(i32) :: nc, nt, tid, ic, jc, sa, b0, b1, nd, d, b_cap, istat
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
    b_cap  = 6_i32;      if (present(max_batch_nd)) b_cap  = max_batch_nd
    mem_mb = 512_i64;    if (present(max_mem_mb))   mem_mb = max_mem_mb

    if (present(kern_in)) then
      kern_ptr => kern_in
    else
      call nearfield_kernel_init(quad%rule_order, local_kern, err)
      if (.not. err%is_ok()) return
      kern_ptr => local_kern
    end if

    nc = quad%ncells
    nt = max(1_i32, omp_max_threads_safe())
    allocate(slot_of_pt(quad%nq), cell_active(nc), wf(quad%nq), wg(quad%nq), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate FMM Coulomb workspace")
      return
    end if
    allocate(j_fmm(nb, nb), j_cont_tl(nb, nb, nt), j_disc_tl(nb, nb, nt), stat=istat)
    if (istat /= 0) then
      deallocate(slot_of_pt, cell_active, wf, wg)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate FMM Coulomb matrices")
      return
    end if

    do q = 1_i64, quad%nq
      if (quad%status(q) == CLASS_OK .and. quad%basin_id(q) > 0_i64) then
        slot_of_pt(q) = find_slot(basin_ids, nb, quad%basin_id(q))
      else
        slot_of_pt(q) = 0_i32
      end if
      wf(q) = quad%w(q) * f_vals(q)
      wg(q) = quad%w(q) * g_vals(q)
    end do

    do ic = 1_i32, nc
      p0 = quad%cell_offsets(ic)
      p1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      max_c = 0.0_dp
      do q = p0, p1
        if (slot_of_pt(q) > 0_i32) max_c = max(max_c, abs(wf(q)), abs(wg(q)))
      end do
      cell_active(ic) = (max_c > 1.0e-16_dp)
    end do

    ! 1. Batched multi-density FMM3D solve over source basins B (reuses one FMM tree per batch!)
    j_fmm = 0.0_dp
    nd = choose_fmm_batch_nd(quad%nq, nb, mem_mb, b_cap)
    allocate(charges(nd, quad%nq), pots(nd, quad%nq), stat=istat)
    if (istat /= 0) then
      deallocate(slot_of_pt, cell_active, wf, wg, j_fmm, j_cont_tl, j_disc_tl)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate FMM batch charge/pot buffers")
      return
    end if

    t0 = wall_time_sec()
    b0 = 1_i32
    do while (b0 <= nb)
      b1 = min(nb, b0 + nd - 1_i32)
      d  = b1 - b0 + 1_i32
      charges(1:d, :) = 0.0_dp
      do q = 1_i64, quad%nq
        sa = slot_of_pt(q)
        if (sa >= b0 .and. sa <= b1) then
          charges(sa - b0 + 1_i32, q) = wg(q)
        end if
      end do

      call fmm_eval_potentials_vec(quad%nq, quad%x(:, 1:quad%nq), d, &
                                   charges(1:d, :), eps, pots(1:d, :), err)
      if (.not. err%is_ok()) then
        deallocate(charges, pots, slot_of_pt, cell_active, wf, wg, j_fmm, j_cont_tl, j_disc_tl)
        return
      end if
      if (present(perf)) perf%n_fmm_calls = perf%n_fmm_calls + 1_i64

      ! Contract target potentials with w_i * f_i into J_fmm(A, B)
      do q = 1_i64, quad%nq
        sa = slot_of_pt(q)
        if (sa > 0_i32) then
          j_fmm(sa, b0:b1) = j_fmm(sa, b0:b1) + wf(q) * pots(1:d, q)
        end if
      end do
      b0 = b1 + 1_i32
    end do
    t1 = wall_time_sec()
    if (present(perf)) perf%t_fmm_solve = perf%t_fmm_solve + (t1 - t0)
    deallocate(charges, pots)

    ! 2. Exact near-field subtract/add correction over touching octree leaf pairs
    t0 = wall_time_sec()
    j_cont_tl = 0.0_dp
    j_disc_tl = 0.0_dp

    !$omp parallel default(none) &
    !$omp shared(quad, f_vals, g_vals, slot_of_pt, cell_active, nc, j_cont_tl, j_disc_tl, kern_ptr) &
    !$omp private(tid, ic, jc)
    tid = omp_thread_num_safe() + 1_i32
    !$omp do schedule(dynamic, 4)
    do ic = 1_i32, nc
      if (.not. cell_active(ic)) cycle
      do jc = ic, nc
        if (.not. cell_active(jc)) cycle
        if (cells_are_near(quad%cells(ic), quad%cells(jc))) then
          call eval_nearfield_pair(kern_ptr, quad, ic, jc, f_vals, g_vals, slot_of_pt, j_cont_tl(:, :, tid))
          call eval_nearfield_discrete_pair(quad, ic, jc, f_vals, g_vals, slot_of_pt, j_disc_tl(:, :, tid))
        end if
      end do
    end do
    !$omp end do
    !$omp end parallel

    j_matrix = j_fmm
    do tid = 1_i32, nt
      j_matrix = j_matrix - j_disc_tl(:, :, tid) + j_cont_tl(:, :, tid)
    end do
    t1 = wall_time_sec()
    if (present(perf)) perf%t_nearfield = perf%t_nearfield + (t1 - t0)

    deallocate(slot_of_pt, cell_active, wf, wg, j_fmm, j_cont_tl, j_disc_tl)
    call err%clear()
  end subroutine compute_fmm_coulomb_matrix

  ! Specialized multi-pair FMM3D batch solver for M6 HF/KS exchange & M8 factorized pair densities:
  ! Accumulates out_mat(A, B) += sum_{k=1}^{n_pairs} pair_weights(k) * int_A int_B p_k(1) p_k(2) / r12
  ! Packs multiple (pair k, basin B) vectors into a SINGLE FMM3D tree build!
  subroutine compute_fmm_pair_batch_coulomb(quad, n_pairs, pair_vals, pair_weights, &
                                            basin_ids, nb, out_mat, err, &
                                            eps_fmm, kern_in, max_batch_nd, max_mem_mb, perf)
    type(quadrature_t),       intent(in)    :: quad
    integer(i32),             intent(in)    :: n_pairs, nb
    real(dp),                 intent(in)    :: pair_vals(quad%nq, n_pairs)
    real(dp),                 intent(in)    :: pair_weights(n_pairs)
    integer(i64),             intent(in)    :: basin_ids(:)
    real(dp),                 intent(inout) :: out_mat(nb, nb)
    type(error_t),            intent(inout) :: err
    real(dp),                 intent(in),    optional :: eps_fmm
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    integer(i32),             intent(in),    optional :: max_batch_nd
    integer(i64),             intent(in),    optional :: max_mem_mb
    type(perf_counters_t),    intent(inout), optional :: perf

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    integer(i32), allocatable :: slot_of_pt(:), vec_pair(:), vec_basin(:)
    real(dp),     allocatable :: charges(:,:), pots(:,:), j_cont_tl(:,:,:), j_disc_tl(:,:,:)
    real(dp) :: eps, t0, t1, w_k, w_q
    integer(i32) :: nc, nt, tid, ic, jc, sa, k, b, total_vecs, nd, v0, v1, d, iv, b_cap, istat
    integer(i64) :: q, mem_mb

    call fmm3d_check_available(err)
    if (.not. err%is_ok()) return
    if (n_pairs <= 0_i32 .or. nb <= 0_i32 .or. quad%nq <= 0_i64) then
      call err%clear(); return
    end if

    eps    = 1.0e-7_dp;  if (present(eps_fmm))      eps    = eps_fmm
    b_cap  = 6_i32;      if (present(max_batch_nd)) b_cap  = max_batch_nd
    mem_mb = 512_i64;    if (present(max_mem_mb))   mem_mb = max_mem_mb

    if (present(kern_in)) then
      kern_ptr => kern_in
    else
      call nearfield_kernel_init(quad%rule_order, local_kern, err)
      if (.not. err%is_ok()) return
      kern_ptr => local_kern
    end if

    nc = quad%ncells
    nt = max(1_i32, omp_max_threads_safe())
    total_vecs = n_pairs * nb
    nd = choose_fmm_batch_nd(quad%nq, total_vecs, mem_mb, b_cap)

    allocate(slot_of_pt(quad%nq), vec_pair(total_vecs), vec_basin(total_vecs), &
             charges(nd, quad%nq), pots(nd, quad%nq), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate FMM pair-batch workspace")
      return
    end if
    allocate(j_cont_tl(nb, nb, nt), j_disc_tl(nb, nb, nt), stat=istat)
    if (istat /= 0) then
      deallocate(slot_of_pt, vec_pair, vec_basin, charges, pots)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate FMM pair-batch matrices")
      return
    end if

    do q = 1_i64, quad%nq
      if (quad%status(q) == CLASS_OK .and. quad%basin_id(q) > 0_i64) then
        slot_of_pt(q) = find_slot(basin_ids, nb, quad%basin_id(q))
      else
        slot_of_pt(q) = 0_i32
      end if
    end do

    iv = 0_i32
    do k = 1_i32, n_pairs
      do b = 1_i32, nb
        iv = iv + 1_i32
        vec_pair(iv)  = k
        vec_basin(iv) = b
      end do
    end do

    ! 1. Multi-density FMM3D across all (pair, basin) vectors in nd-wide batches
    t0 = wall_time_sec()
    v0 = 1_i32
    do while (v0 <= total_vecs)
      v1 = min(total_vecs, v0 + nd - 1_i32)
      d  = v1 - v0 + 1_i32
      charges(1:d, :) = 0.0_dp
      do iv = 1_i32, d
        k = vec_pair(v0 + iv - 1_i32)
        b = vec_basin(v0 + iv - 1_i32)
        do q = 1_i64, quad%nq
          if (slot_of_pt(q) == b) then
            charges(iv, q) = quad%w(q) * pair_vals(q, k)
          end if
        end do
      end do

      call fmm_eval_potentials_vec(quad%nq, quad%x(:, 1:quad%nq), d, &
                                   charges(1:d, :), eps, pots(1:d, :), err)
      if (.not. err%is_ok()) then
        deallocate(slot_of_pt, vec_pair, vec_basin, charges, pots, j_cont_tl, j_disc_tl)
        return
      end if
      if (present(perf)) perf%n_fmm_calls = perf%n_fmm_calls + 1_i64

      do iv = 1_i32, d
        k   = vec_pair(v0 + iv - 1_i32)
        b   = vec_basin(v0 + iv - 1_i32)
        w_k = pair_weights(k)
        do q = 1_i64, quad%nq
          sa = slot_of_pt(q)
          if (sa > 0_i32) then
            w_q = quad%w(q) * pair_vals(q, k)
            out_mat(sa, b) = out_mat(sa, b) + w_k * w_q * pots(iv, q)
          end if
        end do
      end do
      v0 = v1 + 1_i32
    end do
    t1 = wall_time_sec()
    if (present(perf)) perf%t_fmm_solve = perf%t_fmm_solve + (t1 - t0)

    ! 2. Near-field subtract/add correction for each pair k in the batch
    t0 = wall_time_sec()
    do k = 1_i32, n_pairs
      w_k = pair_weights(k)
      j_cont_tl = 0.0_dp
      j_disc_tl = 0.0_dp
      !$omp parallel default(none) &
      !$omp shared(quad, pair_vals, k, slot_of_pt, nc, j_cont_tl, j_disc_tl, kern_ptr) &
      !$omp private(tid, ic, jc)
      tid = omp_thread_num_safe() + 1_i32
      !$omp do schedule(dynamic, 4)
      do ic = 1_i32, nc
        do jc = ic, nc
          if (cells_are_near(quad%cells(ic), quad%cells(jc))) then
            call eval_nearfield_pair(kern_ptr, quad, ic, jc, &
                                     pair_vals(:, k), pair_vals(:, k), slot_of_pt, j_cont_tl(:, :, tid))
            call eval_nearfield_discrete_pair(quad, ic, jc, &
                                              pair_vals(:, k), pair_vals(:, k), slot_of_pt, j_disc_tl(:, :, tid))
          end if
        end do
      end do
      !$omp end do
      !$omp end parallel

      do tid = 1_i32, nt
        out_mat = out_mat + w_k * (j_cont_tl(:, :, tid) - j_disc_tl(:, :, tid))
      end do
    end do
    t1 = wall_time_sec()
    if (present(perf)) perf%t_nearfield = perf%t_nearfield + (t1 - t0)

    deallocate(slot_of_pt, vec_pair, vec_basin, charges, pots, j_cont_tl, j_disc_tl)
    call err%clear()
  end subroutine compute_fmm_pair_batch_coulomb

end module librsbint_fmm_adapter
