program test_core
  use, intrinsic :: iso_c_binding
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_errors,      only: error_t, LIBRSBINT_OK, LIBRSBINT_ERR_HANDLE, &
                                   LIBRSBINT_ERR_INVALID_ARG, get_last_error
  use librsbint_omp_utils,   only: compensated_sum_dp, pairwise_sum_dp
  use librsbint_provenance,  only: fnv1a_hash_dp, fnv1a_hash_i64
  use librsbint_handles,     only: handle_active_count
  use librsbint_c_api,       only: system_compute_vnn
  implicit none

  interface
    function librsbint_init() bind(C, name="librsbint_init") result(rc)
      import :: c_int32_t
      integer(c_int32_t) :: rc
    end function librsbint_init
    function librsbint_finalize() bind(C, name="librsbint_finalize") result(rc)
      import :: c_int32_t
      integer(c_int32_t) :: rc
    end function librsbint_finalize
    function librsbint_create_system(natom, z, q, coords, chg, mult, h) &
        bind(C, name="librsbint_create_system") result(rc)
      import :: c_int32_t, c_int64_t, c_double
      integer(c_int32_t), value :: natom, mult
      integer(c_int32_t), intent(in) :: z(*)
      real(c_double), intent(in) :: q(*), coords(*)
      real(c_double), value :: chg
      integer(c_int64_t), intent(out) :: h
      integer(c_int32_t) :: rc
    end function librsbint_create_system
    function librsbint_system_nuclear_repulsion(h, vnn) &
        bind(C, name="librsbint_system_nuclear_repulsion") result(rc)
      import :: c_int32_t, c_int64_t, c_double
      integer(c_int64_t), value :: h
      real(c_double), intent(out) :: vnn
      integer(c_int32_t) :: rc
    end function librsbint_system_nuclear_repulsion
    function librsbint_destroy_handle(h) bind(C, name="librsbint_destroy_handle") result(rc)
      import :: c_int32_t, c_int64_t
      integer(c_int64_t), value :: h
      integer(c_int32_t) :: rc
    end function librsbint_destroy_handle
  end interface

  integer(c_int32_t) :: rc, z(2)
  integer(c_int64_t) :: h1, h2
  real(c_double) :: q(2), coords(6), vnn
  real(dp) :: vals(1000), s1, s2, exact_s
  integer :: i
  integer(i64) :: hash1, hash2
  integer(i32) :: err_code
  character(len=256) :: err_msg

  rc = librsbint_init()
  if (rc /= LIBRSBINT_OK) error stop "librsbint_init failed"

  ! 1. Test compensated & pairwise summation accuracy on ill-conditioned sequence
  vals(1) = 1.0e12_dp
  do i = 2, 999
    vals(i) = 1.0e-3_dp
  end do
  vals(1000) = -1.0e12_dp
  exact_s = 998.0_dp * 1.0e-3_dp
  s1 = compensated_sum_dp(vals)
  s2 = pairwise_sum_dp(vals)
  if (abs(s1 - exact_s) > 1.0e-12_dp) error stop "compensated_sum_dp precision failure"
  if (abs(s2 - exact_s) > 1.0e-8_dp)  error stop "pairwise_sum_dp precision failure"

  ! 2. Test deterministic hashing
  hash1 = fnv1a_hash_dp([1.0_dp, 2.0_dp, 3.0_dp])
  hash2 = fnv1a_hash_dp([1.0_dp, 2.0_dp, 3.0_dp])
  if (hash1 /= hash2) error stop "fnv1a_hash_dp not deterministic"
  if (fnv1a_hash_i64([1_i64, 2_i64]) == fnv1a_hash_i64([2_i64, 1_i64])) then
    error stop "fnv1a_hash_i64 order collision"
  end if

  ! 3. Test C ABI system creation, nuclear repulsion, and generation-tagged handle safety
  z = [1_c_int32_t, 1_c_int32_t]
  q = [1.0_c_double, 1.0_c_double]
  coords = [0.0_c_double, 0.0_c_double, -0.7_c_double, &
            0.0_c_double, 0.0_c_double,  0.7_c_double]
  rc = librsbint_create_system(2_c_int32_t, z, q, coords, 0.0_c_double, 1_c_int32_t, h1)
  if (rc /= LIBRSBINT_OK) error stop "create_system H2 failed"
  if (handle_active_count() /= 1_i32) error stop "active handle count mismatch"

  rc = librsbint_system_nuclear_repulsion(h1, vnn)
  if (rc /= LIBRSBINT_OK) error stop "v_nn lookup failed"
  if (abs(vnn - 1.0_dp / 1.4_dp) > 1.0e-14_dp) error stop "H2 nuclear repulsion incorrect"

  rc = librsbint_destroy_handle(h1)
  if (rc /= LIBRSBINT_OK) error stop "destroy_handle failed"
  if (handle_active_count() /= 0_i32) error stop "handle not released"

  ! Use-after-free must fail cleanly with LIBRSBINT_ERR_HANDLE
  rc = librsbint_system_nuclear_repulsion(h1, vnn)
  if (rc /= LIBRSBINT_ERR_HANDLE) error stop "stale handle not rejected"
  call get_last_error(err_code, err_msg)
  if (err_code /= LIBRSBINT_ERR_HANDLE .or. len_trim(err_msg) == 0) then
    error stop "last_error not recorded for stale handle"
  end if

  ! Coincident atoms must fail cleanly with LIBRSBINT_ERR_INVALID_ARG
  coords = [0.0_c_double, 0.0_c_double, 0.0_c_double, &
            0.0_c_double, 0.0_c_double, 0.0_c_double]
  rc = librsbint_create_system(2_c_int32_t, z, q, coords, 0.0_c_double, 1_c_int32_t, h2)
  if (rc /= LIBRSBINT_ERR_INVALID_ARG) error stop "coincident atoms not rejected"

  rc = librsbint_finalize()
  if (rc /= LIBRSBINT_OK) error stop "librsbint_finalize failed"

  write(*, '(A)') "test_core PASSED"
end program test_core
