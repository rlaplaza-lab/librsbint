module librsbint_config
  use librsbint_kinds, only: dp, i32, i64
  implicit none
  private

  real(dp),     parameter, public :: DEFAULT_QUAD_ATOL       = 1.0e-5_dp
  real(dp),     parameter, public :: DEFAULT_QUAD_RTOL       = 1.0e-6_dp
  integer(i32), parameter, public :: DEFAULT_QUAD_INIT_LEVEL = 2_i32
  integer(i32), parameter, public :: DEFAULT_QUAD_MAX_DEPTH  = 8_i32
  integer(i64), parameter, public :: DEFAULT_QUAD_MAX_POINTS = 500000_i64
  integer(i32), parameter, public :: DEFAULT_QUAD_RULE_ORDER = 4_i32

  ! Advanced algorithmic mode enums
  integer(i32), parameter, public :: CUTCELL_MODE_OFF      = 0_i32
  integer(i32), parameter, public :: CUTCELL_MODE_IMPLICIT = 1_i32
  integer(i32), parameter, public :: CUTCELL_MODE_ALL      = 2_i32

  integer(i32), parameter, public :: RULE_FAMILY_TENSOR_GL = 0_i32
  integer(i32), parameter, public :: RULE_FAMILY_MINIMAL   = 1_i32

  integer(i32), parameter, public :: ISDF_MODE_OFF  = 0_i32
  integer(i32), parameter, public :: ISDF_MODE_AUTO = 1_i32
  integer(i32), parameter, public :: ISDF_MODE_ON   = 2_i32

  type, public :: runtime_config_t
    logical      :: localize_mos           = .true.
    integer(i64) :: max_points             = 2000000_i64
    integer(i32) :: max_depth              = 10_i32
    integer(i64) :: max_memory_mb          = 4096_i64
    integer(i32) :: fmm_batch_cap          = 32_i32
    real(dp)     :: eps_screen             = 1.0e-6_dp
    integer(i32) :: cutcell_mode           = CUTCELL_MODE_IMPLICIT
    logical      :: use_beta_spheres       = .true.
    logical      :: use_tail_frusta        = .false.
    logical      :: use_multipole_farfield = .true.
    logical      :: use_analytic_rowsum    = .false.
    integer(i32) :: isdf_mode              = ISDF_MODE_AUTO
    real(dp)     :: isdf_rank_factor       = 6.0_dp
    integer(i32) :: rule_family            = RULE_FAMILY_TENSOR_GL
  end type runtime_config_t

  public :: default_config

contains

  pure function default_config() result(cfg)
    type(runtime_config_t) :: cfg
    cfg = runtime_config_t()
  end function default_config

end module librsbint_config
