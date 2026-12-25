module librsbint_screening
  use librsbint_kinds,     only: dp, i32, i64
  use librsbint_constants, only: PI
  implicit none
  private

  ! Exact Young-splitting Coulomb energy upper bound constant:
  !   int int |f(1)| |f(2)| / r12 <= C_COULOMB_BOUND * ||f||_1^(4/3) * ||f||_2^(2/3)
  ! where C_COULOMB_BOUND = 3 * (pi / 2)^(1/3) = 3.4873420686...
  real(dp), parameter, public :: C_COULOMB_BOUND = 3.0_dp * (0.5_dp * PI)**(1.0_dp / 3.0_dp)

  type, public :: screening_report_t
    integer(i32) :: n_total                 = 0_i32
    integer(i32) :: n_kept                  = 0_i32
    integer(i32) :: n_screened              = 0_i32
    real(dp)     :: energy_budget           = 0.0_dp
    real(dp)     :: total_bound             = 0.0_dp
    real(dp)     :: discarded_energy_bound  = 0.0_dp
  end type screening_report_t

  public :: pair_coulomb_energy_bound
  public :: screen_pairs_by_energy_bound

contains

  ! Rigorous upper bound on 0.5 * |weight| * int int |f(1)| |f(2)| / r12
  ! computed in a single O(nq) pass from weighted L1 and L2 norms.
  pure real(dp) function pair_coulomb_energy_bound(nq, w, f, pair_weight) result(ebound)
    integer(i64), intent(in) :: nq
    real(dp),     intent(in) :: w(nq), f(nq), pair_weight
    real(dp) :: n1, n2_sq, af
    integer(i64) :: q

    n1    = 0.0_dp
    n2_sq = 0.0_dp
    do q = 1_i64, nq
      af = abs(f(q))
      n1    = n1    + w(q) * af
      n2_sq = n2_sq + w(q) * af * af
    end do
    if (n1 <= 0.0_dp .or. n2_sq <= 0.0_dp .or. abs(pair_weight) <= 0.0_dp) then
      ebound = 0.0_dp
    else
      ebound = 0.5_dp * abs(pair_weight) * C_COULOMB_BOUND * (n1**(4.0_dp / 3.0_dp)) * (n2_sq**(1.0_dp / 3.0_dp))
    end if
  end function pair_coulomb_energy_bound

  ! Given per-pair rigorous energy bounds e_bounds(1:n_pairs) and total energy budget eps_budget,
  ! select the largest discardable tail whose cumulative energy bound <= eps_budget.
  ! Guarantees: sum_{not keep(k)} e_bounds(k) <= eps_budget (never silent heuristic dropping).
  subroutine screen_pairs_by_energy_bound(n_pairs, e_bounds, eps_budget, keep_mask, report)
    integer(i32), intent(in)  :: n_pairs
    real(dp),     intent(in)  :: e_bounds(n_pairs), eps_budget
    logical,      intent(out) :: keep_mask(n_pairs)
    type(screening_report_t), intent(out) :: report

    integer(i32), allocatable :: order(:)
    integer(i32) :: i, k
    real(dp) :: cum_drop

    keep_mask = .true.
    report%n_total       = n_pairs
    report%n_kept        = n_pairs
    report%n_screened    = 0_i32
    report%energy_budget = max(0.0_dp, eps_budget)
    report%total_bound   = 0.0_dp
    report%discarded_energy_bound = 0.0_dp

    if (n_pairs <= 0_i32) return
    report%total_bound = sum(e_bounds)

    if (eps_budget <= 0.0_dp) return

    ! Sort indices ascending by energy bound in O(n_pairs log n_pairs) via heapsort
    allocate(order(n_pairs))
    do i = 1_i32, n_pairs
      order(i) = i
    end do
    call sort_indices_asc(order, e_bounds)

    cum_drop = 0.0_dp
    do i = 1_i32, n_pairs
      k = order(i)
      if (cum_drop + e_bounds(k) <= eps_budget) then
        keep_mask(k) = .false.
        cum_drop = cum_drop + e_bounds(k)
        report%n_screened = report%n_screened + 1_i32
      else
        exit
      end if
    end do

    report%n_kept = n_pairs - report%n_screened
    report%discarded_energy_bound = cum_drop
    deallocate(order)
  end subroutine screen_pairs_by_energy_bound

  subroutine sort_indices_asc(idx, vals)
    integer(i32), intent(inout) :: idx(:)
    real(dp),     intent(in)    :: vals(:)
    integer(i32) :: n, i, tmp

    n = size(idx, kind=i32)
    if (n <= 1_i32) return
    do i = n / 2_i32, 1_i32, -1_i32
      call sift_max(idx, vals, i, n)
    end do
    do i = n, 2_i32, -1_i32
      tmp = idx(1); idx(1) = idx(i); idx(i) = tmp
      call sift_max(idx, vals, 1_i32, i - 1_i32)
    end do
  end subroutine sort_indices_asc

  subroutine sift_max(idx, vals, s, e)
    integer(i32), intent(inout) :: idx(:)
    real(dp),     intent(in)    :: vals(:)
    integer(i32), intent(in)    :: s, e
    integer(i32) :: root, child, sw, tmp

    root = s
    do while (2_i32 * root <= e)
      child = 2_i32 * root
      sw    = root
      if (vals(idx(sw)) < vals(idx(child))) sw = child
      if (child + 1_i32 <= e) then
        if (vals(idx(sw)) < vals(idx(child + 1_i32))) sw = child + 1_i32
      end if
      if (sw == root) exit
      tmp = idx(root); idx(root) = idx(sw); idx(sw) = tmp
      root = sw
    end do
  end subroutine sift_max

end module librsbint_screening
