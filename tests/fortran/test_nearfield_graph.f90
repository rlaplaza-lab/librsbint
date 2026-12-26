program test_nearfield_graph
  use librsbint_kinds,     only: dp, i32, i64
  use librsbint_errors,    only: error_t
  use librsbint_labels,    only: CLASS_OK
  use librsbint_partition, only: partition_t, IMPLICIT_SPHERE, partition_make_implicit
  use librsbint_adaptive,  only: quadrature_t, build_adaptive_quadrature
  use librsbint_nearfield, only: nearfield_kernel_t, nearfield_kernel_init, &
                                 nearfield_graph_t, nearfield_graph_build, &
                                 cells_are_near, eval_nearfield_pair, eval_nearfield_discrete_pair, &
                                 eval_nearfield_diff_single, eval_nearfield_diff_batch
  implicit none

  type(partition_t)      :: part
  type(quadrature_t)     :: quad
  type(nearfield_kernel_t) :: kern
  type(nearfield_graph_t)  :: graph
  type(error_t)          :: err

  integer(i32) :: nc, ic, jc, ip, n_brute, n_graph, nb
  integer(i64) :: q
  integer(i32), allocatable :: pair_seen(:,:), slot_of_pt(:)
  logical,      allocatable :: cell_act(:), cell_mask(:,:)
  real(dp),     allocatable :: f1(:), f2(:), pair_vals(:,:), pair_w(:)
  real(dp) :: j_ref(1, 1), j_cont(1, 1), j_disc(1, 1), j_single(1, 1), j_batch(1, 1), j_batch_ref(1, 1)
  real(dp) :: err_s, err_b

  call partition_make_implicit(IMPLICIT_SPHERE, [-2.5_dp, -2.5_dp, -2.5_dp], [2.5_dp, 2.5_dp, 2.5_dp], &
                               [0.0_dp, 0.0_dp, 0.0_dp], [1.6_dp, 1.6_dp, 1.6_dp], part, err, basin_id=1_i64)
  if (.not. err%is_ok()) error stop "partition_make_implicit failed"

  call build_adaptive_quadrature(part, [-2.5_dp, -2.5_dp, -2.5_dp], [2.5_dp, 2.5_dp, 2.5_dp], &
                                 quad, err, atol=2.0e-2_dp, init_level=2_i32, max_depth=4_i32, &
                                 max_points=12000_i64, rule_order=3_i32)
  if (.not. err%is_ok()) error stop "build_adaptive_quadrature failed"

  call nearfield_kernel_init(quad%rule_order, kern, err)
  if (.not. err%is_ok()) error stop "nearfield_kernel_init failed"

  call nearfield_graph_build(quad, graph, err)
  if (.not. err%is_ok()) error stop "nearfield_graph_build failed"

  nc = quad%ncells
  allocate(pair_seen(nc, nc))
  pair_seen = 0_i32

  do ip = 1_i32, graph%n_same_int
    ic = graph%int_ic(ip); jc = graph%int_jc(ip)
    if (ic > jc) error stop "Graph interior pair not ordered ic <= jc"
    pair_seen(ic, jc) = pair_seen(ic, jc) + 1_i32
  end do
  do ip = 1_i32, graph%n_gen_pairs
    ic = graph%gen_ic(ip); jc = graph%gen_jc(ip)
    if (ic > jc) error stop "Graph general pair not ordered ic <= jc"
    pair_seen(ic, jc) = pair_seen(ic, jc) + 1_i32
  end do

  n_brute = 0_i32
  n_graph = graph%n_same_int + graph%n_gen_pairs
  do ic = 1_i32, nc
    do jc = ic, nc
      if (cells_are_near(quad%cells(ic), quad%cells(jc))) then
        n_brute = n_brute + 1_i32
        if (pair_seen(ic, jc) /= 1_i32) then
          write(*, '(A,3I6)') "Graph mismatch for touching pair (ic, jc, count): ", ic, jc, pair_seen(ic, jc)
          error stop "nearfield_graph_build missed or duplicated a touching pair"
        end if
      else if (pair_seen(ic, jc) /= 0_i32) then
        write(*, '(A,3I6)') "Graph included non-touching pair (ic, jc, count): ", ic, jc, pair_seen(ic, jc)
        error stop "nearfield_graph_build included non-touching pair"
      end if
    end do
  end do
  if (n_brute /= n_graph) error stop "Total touching pair count mismatch"

  ! Verify fused diff (single and batched DGEMM) matches reference eval_nearfield_pair - eval_nearfield_discrete_pair
  nb = 1_i32
  allocate(slot_of_pt(quad%nq), cell_act(nc), f1(quad%nq), f2(quad%nq), &
           pair_vals(quad%nq, 2), pair_w(2), cell_mask(nc, 2))
  do q = 1_i64, quad%nq
    if (quad%status(q) == CLASS_OK .and. quad%basin_id(q) > 0_i64) then
      slot_of_pt(q) = 1_i32
    else
      slot_of_pt(q) = 0_i32
    end if
    f1(q) = exp(-0.8_dp * sum(quad%x(:, q)**2))
    f2(q) = (0.5_dp + quad%x(1, q)) * exp(-0.6_dp * sum(quad%x(:, q)**2))
  end do
  cell_act = .true.

  j_cont = 0.0_dp; j_disc = 0.0_dp
  do ic = 1_i32, nc
    do jc = ic, nc
      if (cells_are_near(quad%cells(ic), quad%cells(jc))) then
        call eval_nearfield_pair(kern, quad, ic, jc, f1, f2, slot_of_pt, j_cont)
        call eval_nearfield_discrete_pair(quad, ic, jc, f1, f2, slot_of_pt, j_disc)
      end if
    end do
  end do
  j_ref = j_cont - j_disc

  j_single = 0.0_dp
  call eval_nearfield_diff_single(kern, graph, quad, f1, f2, slot_of_pt, cell_act, nb, j_single)
  err_s = abs(j_single(1, 1) - j_ref(1, 1))
  if (err_s > 1.0e-12_dp) then
    write(*, '(A,ES12.4)') "Fused single nearfield diff mismatch: ", err_s
    error stop "eval_nearfield_diff_single failed"
  end if

  ! Batched DGEMM diff for 2 symmetric pair densities
  pair_vals(:, 1) = f1
  pair_vals(:, 2) = f2
  pair_w = [-2.0_dp, 1.5_dp]
  cell_mask = .true.

  j_batch_ref = 0.0_dp
  j_single = 0.0_dp
  call eval_nearfield_diff_single(kern, graph, quad, f1, f1, slot_of_pt, cell_act, nb, j_single)
  j_batch_ref = j_batch_ref + pair_w(1) * j_single
  j_single = 0.0_dp
  call eval_nearfield_diff_single(kern, graph, quad, f2, f2, slot_of_pt, cell_act, nb, j_single)
  j_batch_ref = j_batch_ref + pair_w(2) * j_single

  j_batch = 0.0_dp
  call eval_nearfield_diff_batch(kern, graph, quad, 2_i32, pair_vals, pair_w, cell_mask, slot_of_pt, nb, j_batch)
  err_b = abs(j_batch(1, 1) - j_batch_ref(1, 1))
  if (err_b > 1.0e-12_dp) then
    write(*, '(A,ES12.4)') "Batched nearfield diff mismatch: ", err_b
    error stop "eval_nearfield_diff_batch failed"
  end if

  deallocate(pair_seen, slot_of_pt, cell_act, f1, f2, pair_vals, pair_w, cell_mask)
  write(*, '(A,I6,A,ES10.2,A,ES10.2,A)') "test_nearfield_graph PASSED (pairs=", n_graph, &
    ", single_err=", err_s, ", batch_err=", err_b, ")"
end program test_nearfield_graph
