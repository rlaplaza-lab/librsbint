module librsbint_config
  use librsbint_kinds, only: dp, i32, i64
  implicit none
  private

  type, public :: error_budget_t
    real(dp) :: eps_geometry      = 1.0e-5_dp
    real(dp) :: eps_1e            = 1.0e-5_dp
    real(dp) :: eps_near          = 1.0e-6_dp
    real(dp) :: eps_fmm           = 1.0e-7_dp
    real(dp) :: eps_factorization = 1.0e-6_dp
    real(dp) :: eps_tail          = 1.0e-6_dp
    real(dp) :: eps_roundoff      = 1.0e-12_dp
    real(dp) :: rtol              = 1.0e-6_dp
  end type error_budget_t

  type, public :: runtime_config_t
    logical      :: reproducible  = .false.
    logical      :: localize_mos  = .true.
    integer(i32) :: omp_threads   = 0_i32       ! 0 = use runtime default
    integer(i64) :: max_points    = 2000000_i64
    integer(i32) :: max_depth     = 10_i32
    integer(i64) :: max_memory_mb = 4096_i64    ! fat-node friendly default (overrideable)
    integer(i32) :: fmm_batch_cap = 32_i32
    integer(i32) :: ao_batch_size = 1024_i32
    real(dp)     :: eps_screen    = 1.0e-6_dp   ! energy-audited exchange pair screening budget (Eh)
    type(error_budget_t) :: budget
  end type runtime_config_t

  public :: default_config

contains

  pure function default_config() result(cfg)
    type(runtime_config_t) :: cfg
#ifdef LIBRSBINT_REPRODUCIBLE
    cfg%reproducible = .true.
#else
    cfg%reproducible = .false.
#endif
  end function default_config

end module librsbint_config
