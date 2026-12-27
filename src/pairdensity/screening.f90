module librsbint_screening
  use librsbint_kinds,     only: dp, i32, i64
  use librsbint_constants, only: PI, SQRT_PI
  use librsbint_utils,     only: sort_indices_by_dp
  implicit none
  private

  ! Rigorous Young-splitting L^1-L^2 Coulomb upper bound constant:
  !   int int |f(1)| |f(2)| / r12 <= C_COULOMB_BOUND * ||f||_1^(4/3) * ||f||_2^(2/3)
  real(dp), parameter, public :: C_COULOMB_BOUND = 3.0_dp * (0.5_dp * PI)**(1.0_dp / 3.0_dp)

  ! Lieb (1983) sharp Hardy-Littlewood-Sobolev L^(6/5) Coulomb upper bound constant (n=3, lam=1):
  !   int int |f(1)| |f(2)| / r12 <= C_HLS_BOUND * ||f||_{6/5}^2
  !   C_HLS_BOUND = (4/3) * (4 / sqrt(pi))^(2/3) ~= 2.294010703541599 (scale-invariant, tighter on cusps!)
  real(dp), parameter, public :: C_HLS_BOUND = (4.0_dp / 3.0_dp) * (4.0_dp / SQRT_PI)**(2.0_dp / 3.0_dp)

  type, public :: screening_report_t
    integer(i32) :: n_total                = 0_i32
    integer(i32) :: n_kept                 = 0_i32
    integer(i32) :: n_screened             = 0_i32
    real(dp)     :: energy_budget          = 0.0_dp
    real(dp)     :: total_bound            = 0.0_dp
    real(dp)     :: discarded_energy_bound = 0.0_dp
  end type screening_report_t

  public :: pair_coulomb_energy_bound, pair_product_energy_bound
  public :: pair_hls_energy_bound, screen_pairs_by_energy_bound

contains

  ! Scale-invariant sharp Lieb HLS L^(6/5) upper bound on (1/2)|w| int int |f(1)||f(2)|/r12
  pure real(dp) function pair_hls_energy_bound(nq, w, f, pair_weight) result(ebound)
    integer(i64), intent(in) :: nq
    real(dp),     intent(in) :: w(nq), f(nq), pair_weight
    real(dp) :: n65, af
    integer(i64) :: q

    n65 = 0.0_dp
    do q = 1_i64, nq
      af = abs(f(q))
      if (af > 0.0_dp) n65 = n65 + w(q) * (af**1.2_dp)
    end do
    if (n65 <= 0.0_dp .or. abs(pair_weight) <= 0.0_dp) then
      ebound = 0.0_dp
    else
      ebound = 0.5_dp * abs(pair_weight) * C_HLS_BOUND * (n65**(5.0_dp / 3.0_dp))
    end if
  end function pair_hls_energy_bound

  ! Sharpest rigorous upper bound: min(Young L1-L2, Lieb HLS L^{6/5}) in a single pass!
  pure real(dp) function pair_coulomb_energy_bound(nq, w, f, pair_weight) result(ebound)
    integer(i64), intent(in) :: nq
    real(dp),     intent(in) :: w(nq), f(nq), pair_weight
    real(dp) :: n1, n2_sq, n65, af, e_young, e_hls
    integer(i64) :: q

    n1 = 0.0_dp; n2_sq = 0.0_dp; n65 = 0.0_dp
    do q = 1_i64, nq
      af = abs(f(q))
      if (af <= 0.0_dp) cycle
      n1    = n1    + w(q) * af
      n2_sq = n2_sq + w(q) * af * af
      n65   = n65   + w(q) * (af**1.2_dp)
    end do
    if (n1 <= 0.0_dp .or. n2_sq <= 0.0_dp .or. abs(pair_weight) <= 0.0_dp) then
      ebound = 0.0_dp
    else
      e_young = 0.5_dp * abs(pair_weight) * C_COULOMB_BOUND * (n1**(4.0_dp / 3.0_dp)) * (n2_sq**(1.0_dp / 3.0_dp))
      e_hls   = 0.5_dp * abs(pair_weight) * C_HLS_BOUND * (n65**(5.0_dp / 3.0_dp))
      ebound  = min(e_young, e_hls)
    end if
  end function pair_coulomb_energy_bound

  ! Allocation-free sharpest rigorous upper bound min(Young, Lieb HLS) for f(q) = scale * a(q) * b(q).
  pure real(dp) function pair_product_energy_bound(nq, w, a, b, scale, pair_weight) result(ebound)
    integer(i64), intent(in) :: nq
    real(dp),     intent(in) :: w(nq), a(nq), b(nq), scale, pair_weight
    real(dp) :: n1, n2_sq, n65, af, e_young, e_hls
    integer(i64) :: q

    n1 = 0.0_dp; n2_sq = 0.0_dp; n65 = 0.0_dp
    do q = 1_i64, nq
      af = abs(scale * a(q) * b(q))
      if (af <= 0.0_dp) cycle
      n1    = n1    + w(q) * af
      n2_sq = n2_sq + w(q) * af * af
      n65   = n65   + w(q) * (af**1.2_dp)
    end do
    if (n1 <= 0.0_dp .or. n2_sq <= 0.0_dp .or. abs(pair_weight) <= 0.0_dp) then
      ebound = 0.0_dp
    else
      e_young = 0.5_dp * abs(pair_weight) * C_COULOMB_BOUND * (n1**(4.0_dp / 3.0_dp)) * (n2_sq**(1.0_dp / 3.0_dp))
      e_hls   = 0.5_dp * abs(pair_weight) * C_HLS_BOUND * (n65**(5.0_dp / 3.0_dp))
      ebound  = min(e_young, e_hls)
    end if
  end function pair_product_energy_bound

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

    allocate(order(n_pairs))
    do i = 1_i32, n_pairs
      order(i) = i
    end do
    call sort_indices_by_dp(order, e_bounds, descending=.false.)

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

end module librsbint_screening
