program test_dft_pendas2016
  use librsbint_kinds,         only: dp, i32
  use librsbint_errors,        only: error_t, LIBRSBINT_ERR_UNSUPPORTED
  use librsbint_partition,     only: PART_KIND_QTAIM, PART_KIND_ELF
  use librsbint_libxc_adapter, only: libxc_is_available, libxc_get_version, xc_functional_t, &
                                     xc_functional_init, xc_functional_destroy, xc_eval_exc_batch, &
                                     XC_ID_LDA_X, XC_ID_LDA_C_VWN, XC_ID_GGA_X_PBE, &
                                     XC_ID_GGA_C_PBE, XC_ID_HYB_GGA_B3LYP, XC_ID_HYB_GGA_PBEH
  use librsbint_pendas_2016,   only: dft_iqa_xc_t, compute_pendas_2016_partition
  use librsbint_test_utils,    only: assert_ok, assert_close
  implicit none

  type(error_t) :: err
  type(xc_functional_t) :: xc
  type(dft_iqa_xc_t) :: dft_xc
  integer(i32) :: mj, mn, mc
  real(dp) :: x_ks(3, 3), exc_semi(3), rho_a(4), rho_b(4), grad_a(3, 4), grad_b(3, 4), eps_xc(4)
  real(dp) :: x2(2, 2), exc2(2), expected_vxc12, expected_vxc11
  real(dp) :: x_ghost(3, 3), exc_ghost(3)

  ! --------------------------------------------------------------------------
  ! 1. Exact algebraic tests of Francisco et al. (2016) equations
  ! --------------------------------------------------------------------------
  ! 1a. Exact HF limit: a_x = 1.0, E_xc^semi = 0 -> lambda_A = 1, V_xc == HF X
  x2 = reshape([ -1.2_dp, -0.35_dp, &
                 -0.35_dp, -0.8_dp ], [2, 2])
  exc2 = [0.0_dp, 0.0_dp]
  call compute_pendas_2016_partition(2_i32, PART_KIND_QTAIM, x2, exc2, 1.0_dp, dft_xc, err)
  if (.not. err%is_ok()) error stop "HF limit partition failed"
  if (maxval(abs(dft_xc%lambda_scale - 1.0_dp)) > 1.0e-14_dp) error stop "HF limit lambda /= 1"
  if (abs(dft_xc%vxc_intra(1) - 0.5_dp * x2(1, 1)) > 1.0e-14_dp) error stop "HF limit intra mismatch"
  if (abs(dft_xc%vxc_inter(1, 2) - x2(1, 2)) > 1.0e-14_dp) error stop "HF limit inter mismatch"
  if (dft_xc%additivity_residual > 1.0e-14_dp) error stop "HF limit additivity failed"

  ! 1b. Hybrid DFT (a_x = 0.25) asymmetric 2-basin analytical check
  ! E_x,1^add = 0.5*(-1.2 - 0.35) = -0.775, E_x,2^add = 0.5*(-0.35 - 0.8) = -0.575
  exc2 = [-0.62_dp, -0.46_dp]
  call compute_pendas_2016_partition(2_i32, PART_KIND_QTAIM, x2, exc2, 0.25_dp, dft_xc, err)
  if (.not. err%is_ok()) error stop "Hybrid Pendás 2016 partition failed"
  expected_vxc11 = dft_xc%lambda_scale(1) * 0.5_dp * x2(1, 1)
  expected_vxc12 = 0.5_dp * (dft_xc%lambda_scale(1) + dft_xc%lambda_scale(2)) * x2(1, 2)
  if (abs(dft_xc%vxc_intra(1) - expected_vxc11) > 1.0e-14_dp) error stop "vxc_intra equation mismatch"
  if (abs(dft_xc%vxc_inter(1, 2) - expected_vxc12) > 1.0e-14_dp) error stop "vxc_inter equation mismatch"
  if (dft_xc%additivity_residual > 1.0e-14_dp) error stop "Hybrid additivity theorem violated"
  if (trim(dft_xc%domain_status) /= "validated_qtaim") error stop "Expected validated_qtaim status"

  ! 1c. 3-basin exact additivity theorem check
  x_ks = reshape([ -2.1_dp, -0.4_dp, -0.1_dp, &
                   -0.4_dp, -1.5_dp, -0.3_dp, &
                   -0.1_dp, -0.3_dp, -0.9_dp ], [3, 3])
  exc_semi = [-1.85_dp, -1.20_dp, -0.75_dp]
  call compute_pendas_2016_partition(3_i32, PART_KIND_QTAIM, x_ks, exc_semi, 0.20_dp, dft_xc, err)
  if (.not. err%is_ok()) error stop "3-basin Pendás 2016 failed"
  if (dft_xc%additivity_residual > 1.0e-13_dp) error stop "3-basin additivity violated"

  ! 1d. Near-zero denominator guard (ghost/empty 3rd basin) preserves exact additivity
  x_ghost = reshape([ -1.0_dp, -0.2_dp, 0.0_dp, &
                      -0.2_dp, -1.0_dp, 0.0_dp, &
                       0.0_dp,  0.0_dp, 0.0_dp ], [3, 3])
  exc_ghost = [-0.9_dp, -0.9_dp, -1.0e-12_dp]
  call compute_pendas_2016_partition(3_i32, PART_KIND_QTAIM, x_ghost, exc_ghost, 0.25_dp, dft_xc, err)
  if (.not. err%is_ok()) error stop "Ghost basin guard failed"
  if (dft_xc%n_guarded_basins /= 1_i32) error stop "Expected exactly 1 guarded basin"
  if (dft_xc%additivity_residual > 1.0e-14_dp) error stop "Guarded additivity violated"

  ! 1e. Non-QTAIM (ELF) partition rejected unless explicitly opted in as experimental
  call compute_pendas_2016_partition(2_i32, PART_KIND_ELF, x2, exc2, 0.0_dp, dft_xc, err)
  if (err%code /= LIBRSBINT_ERR_UNSUPPORTED) error stop "ELF DFT-IQA must reject without experimental opt-in"
  call compute_pendas_2016_partition(2_i32, PART_KIND_ELF, x2, exc2, 0.0_dp, dft_xc, err, &
                                     allow_experimental_non_atomic=.true.)
  if (.not. err%is_ok()) error stop "ELF DFT-IQA with experimental opt-in failed"
  if (trim(dft_xc%domain_status) /= "experimental_non_atomic") error stop "Wrong experimental domain status"

  ! --------------------------------------------------------------------------
  ! 2. Libxc C ABI tests (when built with HAVE_LIBXC)
  ! --------------------------------------------------------------------------
  if (libxc_is_available()) then
    call libxc_get_version(mj, mn, mc, err)
    if (.not. err%is_ok() .or. mj <= 0_i32) error stop "libxc_get_version failed"
    print '(A,I0,A,I0,A,I0)', "  Linked Libxc version: ", mj, ".", mn, ".", mc

    ! LDA (Slater + VWN5)
    call xc_functional_init(2_i32, [XC_ID_LDA_X, XC_ID_LDA_C_VWN], [1.0_dp, 1.0_dp], .false., xc, err)
    call assert_ok(err, "LDA init")
    if (xc%needs_grad .or. abs(xc%hyb_exx_frac) > 1.0e-15_dp) error stop "LDA metadata mismatch"

    ! Evaluate LDA on sample densities; SVWN5 at rho=1 is ~ -0.79835 Ha
    rho_a = [0.5_dp, 0.25_dp, 0.05_dp, 0.0_dp]
    rho_b = rho_a
    call xc_eval_exc_batch(xc, 4_i32, rho_a, rho_b, eps_xc, err)
    call assert_ok(err, "LDA eval")
    call xc_functional_destroy(xc)
    if (eps_xc(1) >= -0.78_dp .or. eps_xc(1) <= -0.82_dp) error stop "Unexpected LDA eps_xc at rho=1"
    if (eps_xc(2) >= eps_xc(3) .or. eps_xc(3) >= 0.0_dp) error stop "LDA eps_xc non-monotonic"
    call assert_close(eps_xc(4), 0.0_dp, 1.0e-15_dp, "LDA vacuum eps_xc")

    ! PBE GGA
    call xc_functional_init(2_i32, [XC_ID_GGA_X_PBE, XC_ID_GGA_C_PBE], [1.0_dp, 1.0_dp], .true., xc, err)
    call assert_ok(err, "PBE init")
    if (.not. xc%needs_grad) error stop "PBE needs_grad should be true"
    grad_a = 0.1_dp; grad_b = 0.05_dp
    call xc_eval_exc_batch(xc, 4_i32, rho_a, rho_b, eps_xc, err, grad_a=grad_a, grad_b=grad_b)
    call assert_ok(err, "PBE polarized eval")
    call xc_functional_destroy(xc)
    if (eps_xc(1) >= -0.70_dp .or. eps_xc(2) >= 0.0_dp .or. eps_xc(3) >= 0.0_dp) then
      error stop "Unexpected PBE eps_xc values"
    end if
    call assert_close(eps_xc(4), 0.0_dp, 1.0e-15_dp, "PBE vacuum eps_xc")

    ! Global hybrid PBE0 (a_x = 0.25) and B3LYP (a_x = 0.20)
    call xc_functional_init(1_i32, [XC_ID_HYB_GGA_PBEH], [1.0_dp], .false., xc, err)
    call assert_ok(err, "PBE0 init")
    call assert_close(xc%hyb_exx_frac, 0.25_dp, 1.0e-12_dp, "PBE0 a_x")
    call xc_functional_destroy(xc)

    call xc_functional_init(1_i32, [XC_ID_HYB_GGA_B3LYP], [1.0_dp], .false., xc, err)
    call assert_ok(err, "B3LYP init")
    call assert_close(xc%hyb_exx_frac, 0.20_dp, 1.0e-12_dp, "B3LYP a_x")
    call xc_functional_destroy(xc)

    ! Reject range-separated hybrid CAM-B3LYP (433) and nonlocal VV10 (255)
    call xc_functional_init(1_i32, [433_i32], [1.0_dp], .false., xc, err)
    if (err%code /= LIBRSBINT_ERR_UNSUPPORTED) error stop "CAM-B3LYP must be rejected as UNSUPPORTED"

    call xc_functional_init(1_i32, [255_i32], [1.0_dp], .false., xc, err)
    if (err%code /= LIBRSBINT_ERR_UNSUPPORTED) error stop "VV10 must be rejected as UNSUPPORTED"
  else
    print '(A)', "  Libxc not built; skipping Libxc C ABI evaluation checks."
    stop 77
  end if

  print '(A)', "test_dft_pendas2016: ALL PASSED"
end program test_dft_pendas2016
