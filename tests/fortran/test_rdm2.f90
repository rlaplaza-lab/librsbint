program test_rdm2
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_errors,      only: error_t, LIBRSBINT_ERR_INVARIANT
  use librsbint_basis,       only: gaussian_basis_t, basis_build, NORM_RAW_UNIT
  use librsbint_orbitals,    only: electronic_state_t, state_build
  use librsbint_partition,   only: partition_t, IMPLICIT_HALFSPACE, partition_make_implicit
  use librsbint_adaptive,    only: quadrature_t, build_adaptive_quadrature
  use librsbint_field_api,   only: field_t, FIELD_RHO, field_make_electronic
  use librsbint_coulomb_direct, only: compute_direct_coulomb_matrix
  use librsbint_exchange_hf, only: compute_hf_exchange_matrix
  use librsbint_density,     only: eval_density_batch
  use librsbint_rdm,         only: RDM_ORDER_CHEMIST, RDM_ORDER_PHYSICIST, &
                                   rdm2_factors_t, rdm2_validate_and_factorize, &
                                   compute_rdm2_basin_matrix
  implicit none

  type(error_t) :: err
  type(rdm2_factors_t) :: f_full, f_phys, f_bad
  real(dp) :: dm1(2, 2), dm2_chem(2, 2, 2, 2), dm2_phys(2, 2, 2, 2), dm2_bad(2, 2, 2, 2)
  integer(i32) :: p, q, r, s

  ! Construct an exact closed-shell 2-electron single-determinant 1-RDM & 2-RDM (nmo=2, occ=[2,0])
  ! Plus a correlated CI-like 2-RDM: |Psi> = c1 |1a 1b> + c2 |2a 2b>, c1^2 + c2^2 = 1
  real(dp) :: c1, c2

  c1 = 0.8_dp
  c2 = -0.6_dp
  dm1 = 0.0_dp
  dm1(1, 1) = 2.0_dp * c1 * c1
  dm1(2, 2) = 2.0_dp * c2 * c2

  dm2_chem = 0.0_dp
  dm2_chem(1, 1, 1, 1) = 2.0_dp * c1 * c1
  dm2_chem(2, 2, 2, 2) = 2.0_dp * c2 * c2
  dm2_chem(1, 2, 1, 2) = 2.0_dp * c1 * c2
  dm2_chem(2, 1, 2, 1) = 2.0_dp * c1 * c2
  dm2_chem(1, 2, 2, 1) = 2.0_dp * c1 * c2
  dm2_chem(2, 1, 1, 2) = 2.0_dp * c1 * c2

  ! 1. Verify exact trace = 2*(2-1) = 2 and contraction = 1 * D1
  call rdm2_validate_and_factorize(2_i32, 2.0_dp, dm1, dm2_chem, RDM_ORDER_CHEMIST, &
                                   .false., 1.0e-12_dp, 1.0e-10_dp, f_full, err)
  if (.not. err%is_ok()) error stop "CI 2-RDM factorization failed"
  if (f_full%diag%trace_err > 1.0e-14_dp) error stop "CI trace_err too large"
  if (f_full%diag%contraction_err > 1.0e-14_dp) error stop "CI contraction_err too large"
  if (f_full%diag%recon_err_max > 1.0e-13_dp) error stop "CI reconstruction err too large"
  ! Must have BOTH positive and negative eigenvalues (indefinite pair density!)
  if (f_full%diag%n_pos_factors == 0_i32 .or. f_full%diag%n_neg_factors == 0_i32) then
    error stop "Expected indefinite signed weights (both positive and negative eigenvalues) for correlated 2-RDM"
  end if
  print '(A,I0,A,I0,A,I0,A,ES10.2)', "  CI 2-RDM rank=", f_full%rank, &
        " (pos=", f_full%diag%n_pos_factors, ", neg=", f_full%diag%n_neg_factors, &
        "), recon_err=", f_full%diag%recon_err_max

  ! 2. Verify physicist ordering gives identical eigenvalues & reconstruction
  do s = 1_i32, 2_i32
    do r = 1_i32, 2_i32
      do q = 1_i32, 2_i32
        do p = 1_i32, 2_i32
          dm2_phys(p, r, q, s) = dm2_chem(p, q, r, s)
        end do
      end do
    end do
  end do
  call rdm2_validate_and_factorize(2_i32, 2.0_dp, dm1, dm2_phys, RDM_ORDER_PHYSICIST, &
                                   .false., 1.0e-12_dp, 1.0e-10_dp, f_phys, err)
  if (.not. err%is_ok()) error stop "Physicist ordering factorization failed"
  if (f_phys%rank /= f_full%rank) error stop "Physicist rank mismatch"
  if (maxval(abs(f_phys%lambda - f_full%lambda)) > 1.0e-13_dp) error stop "Physicist eigenvalues mismatch"

  ! 3. Verify wrong normalization / trace triggers LIBRSBINT_ERR_INVARIANT
  dm2_bad = 0.5_dp * dm2_chem
  call rdm2_validate_and_factorize(2_i32, 2.0_dp, dm1, dm2_bad, RDM_ORDER_CHEMIST, &
                                   .false., 1.0e-12_dp, 1.0e-6_dp, f_bad, err)
  if (err%code /= LIBRSBINT_ERR_INVARIANT) error stop "Wrong 2-RDM normalization must raise LIBRSBINT_ERR_INVARIANT"

  ! 4. Verify Hartree-determinant 2-RDM reproduces exact J_AB + X_AB on real-space quadrature
  call test_hf_2rdm_equivalence()

  print '(A)', "test_rdm2: ALL PASSED"

contains

  subroutine test_hf_2rdm_equivalence()
    ! 2-electron He-like single-exponent s Gaussian: exact analytical overlap S = 1
    type(gaussian_basis_t) :: bas
    type(electronic_state_t) :: st
    type(field_t) :: rho_fld
    type(partition_t) :: part
    type(quadrature_t) :: quad
    type(rdm2_factors_t) :: f_hf_full, f_hf_xc
    real(dp) :: coords(3, 1), exps(1), coeffs(1), s_mat(1, 1), dm_a(1, 1), c1(1, 1), o1(1)
    real(dp) :: dm1_hf(1, 1), dm2_hf(1, 1, 1, 1)
    real(dp) :: j_mat(1, 1), x_mat(1, 1), w_full(1, 1), w_xc(1, 1)
    real(dp), allocatable :: ra(:), rb(:), rtot(:)
    integer(i64) :: bids(1)

    coords(:, 1) = [0.0_dp, 0.0_dp, 0.0_dp]
    exps(1)      = 1.5_dp
    coeffs(1)    = 1.0_dp

    call basis_build(1_i32, coords, 1_i32, [0_i32], [0_i32], [1_i32], [0_i32, 1_i32], &
                     exps, coeffs, NORM_RAW_UNIT, bas, err)
    if (.not. err%is_ok()) error stop "basis_build failed in test_hf_2rdm_equivalence"

    s_mat(1, 1) = 1.0_dp
    dm_a(1, 1)  = 1.0_dp
    c1(1, 1)    = 1.0_dp
    o1(1)       = 1.0_dp
    call state_build(1_i32, s_mat, dm_a, dm_a, 1.0_dp, 1.0_dp, .true., .false., st, err, &
                     mo_coeff_alpha=c1, mo_occ_alpha=o1)
    if (.not. err%is_ok()) error stop "state_build failed"

    call partition_make_implicit(IMPLICIT_HALFSPACE, [-4.0_dp, -4.0_dp, -4.0_dp], &
                                 [4.0_dp, 4.0_dp, 4.0_dp], [0.0_dp, 0.0_dp, 0.0_dp], &
                                 [1.0_dp, 1.0_dp, 1.0_dp], part, err, &
                                 normal=[0.0_dp, 0.0_dp, 1.0_dp], plane_offset=-100.0_dp, basin_id=1_i64)
    if (.not. err%is_ok()) error stop "partition failed"
    call field_make_electronic(FIELD_RHO, bas, st, rho_fld, err)
    call build_adaptive_quadrature(part, [-4.0_dp, -4.0_dp, -4.0_dp], [4.0_dp, 4.0_dp, 4.0_dp], &
                                   quad, err, fld=rho_fld, atol=5.0e-3_dp, init_level=1_i32, &
                                   max_depth=3_i32, max_points=4000_i64, rule_order=4_i32)
    if (.not. err%is_ok()) error stop "quad build failed"

    bids(1) = 1_i64
    allocate(ra(quad%nq), rb(quad%nq), rtot(quad%nq))
    call eval_density_batch(bas, st, quad%x(:, 1:quad%nq), ra, rb)
    rtot = ra + rb
    call compute_direct_coulomb_matrix(quad, rtot, rtot, bids, 1_i32, j_mat, err)
    call compute_hf_exchange_matrix(quad, bas, st, bids, 1_i32, x_mat, err, backend=0_i32)

    dm1_hf(1, 1)       = 2.0_dp
    dm2_hf(1, 1, 1, 1) = 2.0_dp ! 4 - 2 = 2
    call rdm2_validate_and_factorize(1_i32, 2.0_dp, dm1_hf, dm2_hf, RDM_ORDER_CHEMIST, &
                                     .false., 1.0e-12_dp, 1.0e-10_dp, f_hf_full, err)
    call rdm2_validate_and_factorize(1_i32, 2.0_dp, dm1_hf, dm2_hf, RDM_ORDER_CHEMIST, &
                                     .true., 1.0e-12_dp, 1.0e-10_dp, f_hf_xc, err)
    call compute_rdm2_basin_matrix(quad, bas, st, f_hf_full, bids, 1_i32, w_full, err, backend=0_i32)
    call compute_rdm2_basin_matrix(quad, bas, st, f_hf_xc,   bids, 1_i32, w_xc,   err, backend=0_i32)

    if (abs(w_xc(1, 1) - x_mat(1, 1)) > 1.0e-12_dp) error stop "HF 2-RDM W_xc /= HF X_mat"
    if (abs(w_full(1, 1) - (j_mat(1, 1) + x_mat(1, 1))) > 1.0e-12_dp) error stop "HF 2-RDM W_full /= J + X"
    print '(A,ES10.2,A,ES10.2)', "  HF-2RDM identity: |W_xc - X|=", abs(w_xc(1, 1) - x_mat(1, 1)), &
          ", |W_full - (J+X)|=", abs(w_full(1, 1) - (j_mat(1, 1) + x_mat(1, 1)))
    deallocate(ra, rb, rtot)
  end subroutine test_hf_2rdm_equivalence

end program test_rdm2
