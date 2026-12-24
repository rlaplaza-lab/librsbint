module librsbint_pair_api
  use librsbint_kinds, only: dp, i32, i64
  implicit none
  private

  integer(i32), parameter, public :: PAIR_KIND_NONE      = 0_i32
  integer(i32), parameter, public :: PAIR_KIND_FULL      = 1_i32
  integer(i32), parameter, public :: PAIR_KIND_HARTREE   = 2_i32
  integer(i32), parameter, public :: PAIR_KIND_EXCHANGE  = 3_i32
  integer(i32), parameter, public :: PAIR_KIND_CUMULANT  = 4_i32

  integer(i32), parameter, public :: SPIN_TOTAL = 0_i32
  integer(i32), parameter, public :: SPIN_ALPHA = 1_i32
  integer(i32), parameter, public :: SPIN_BETA  = 2_i32
  integer(i32), parameter, public :: SPIN_MIXED = 3_i32

  ! Canonical factorized pair-density representation (Section 2.7):
  !   P2(r1, r2) = sum_{p=1}^{rank} lambda(p) * f_p(r1) * g_p(r2)
  ! Supports indefinite signed weights lambda(p) (negative for exchange / correlation cumulants).
  type, public :: factorized_pair_t
    integer(i32) :: kind            = PAIR_KIND_NONE
    integer(i32) :: spin_channel    = SPIN_TOTAL
    integer(i32) :: rank            = 0_i32
    logical      :: is_symmetric    = .true.   ! f_p == g_p when .true.
    logical      :: is_complex      = .false.
    real(dp)     :: norm_target     = 0.0_dp   ! e.g. -N for exchange, N(N-1) for full P2
    real(dp), allocatable :: weights(:)        ! (rank), indefinite signed weights lambda_p
    integer(i32), allocatable :: orb_i(:)      ! optional orbital-product metadata (HF/KS)
    integer(i32), allocatable :: orb_j(:)
  end type factorized_pair_t

  public :: factorized_pair_init

contains

  subroutine factorized_pair_init(fp, kind_id, spin_ch, rank, is_sym, norm_target)
    type(factorized_pair_t), intent(out) :: fp
    integer(i32), intent(in) :: kind_id, spin_ch, rank
    logical,      intent(in) :: is_sym
    real(dp),     intent(in) :: norm_target

    fp%kind         = kind_id
    fp%spin_channel = spin_ch
    fp%rank         = rank
    fp%is_symmetric = is_sym
    fp%is_complex   = .false.
    fp%norm_target  = norm_target
    if (rank > 0_i32) then
      allocate(fp%weights(rank), fp%orb_i(rank), fp%orb_j(rank))
      fp%weights = 0.0_dp
      fp%orb_i   = 0_i32
      fp%orb_j   = 0_i32
    end if
  end subroutine factorized_pair_init

end module librsbint_pair_api
