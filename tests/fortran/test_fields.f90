program test_fields
  use librsbint_kinds,         only: dp, i32, i64
  use librsbint_constants,     only: PI, CF_SPIN_UEG
  use librsbint_errors,        only: error_t, LIBRSBINT_ERR_UNSUPPORTED, LIBRSBINT_ERR_INVARIANT
  use librsbint_test_utils,    only: assert_ok, assert_close, make_1s_atom_state
  use librsbint_basis,         only: gaussian_basis_t, basis_build, NORM_RAW_UNIT
  use librsbint_gaussian_eval, only: eval_ao_batch
  use librsbint_orbitals,      only: electronic_state_t, state_build
  use librsbint_density,       only: eval_density_batch
  use librsbint_elf,           only: elf_from_spin_ingredients, eval_elf_batch
  implicit none

  type(gaussian_basis_t) :: bas
  type(electronic_state_t) :: st
  type(error_t) :: err
  real(dp) :: coords(3, 1), exps(5), coeffs(5), pt(3), pts(3, 1)
  integer(i32) :: centers(5), lvals(5), is_sph(5), offsets(6)
  real(dp), allocatable :: v0(:,:), g0(:,:,:), lap0(:,:), h0(:,:,:)
  real(dp), allocatable :: vp(:,:), vm(:,:), gp(:,:,:), gm(:,:,:)
  real(dp) :: step, fd_g, fd_lap, fd_h, max_err_g, max_err_lap, max_err_h, lap_from_h
  integer(i32) :: c, d, mu, h_idx
  real(dp) :: s1(1, 1), da(1, 1), db(1, 1), s2(2, 2), d2a(2, 2), d2b(2, 2), c2(3, 2)
  real(dp) :: elf_val(1), elf_g(3, 1), elf_h(6, 1), ep(1), em(1), elf_gp(3, 1), elf_gm(3, 1)
  real(dp) :: elf_g_fd, elf_h_fd, max_elf_g_err, max_elf_h_err, rho_exact
  real(dp) :: ra(1), rb(1), ga(3, 1), gb(3, 1), ta(1), tb(1)
  logical :: masked
  integer(i64) :: nmasked

  ! 1. Build s, p, d, f, g spherical basis at origin and verify gradients, Laplacians, Hessians via FD
  coords(:, 1) = [0.1_dp, -0.2_dp, 0.05_dp]
  centers = [0_i32, 0_i32, 0_i32, 0_i32, 0_i32]
  lvals   = [0_i32, 1_i32, 2_i32, 3_i32, 4_i32]
  is_sph  = [1_i32, 1_i32, 1_i32, 1_i32, 1_i32]
  offsets = [0_i32, 1_i32, 2_i32, 3_i32, 4_i32, 5_i32]
  exps    = [1.4_dp, 1.1_dp, 0.9_dp, 0.7_dp, 0.6_dp]
  coeffs  = [1.0_dp, 1.0_dp, 1.0_dp, 1.0_dp, 1.0_dp]

  call basis_build(1_i32, coords, 5_i32, centers, lvals, is_sph, offsets, exps, coeffs, &
                   NORM_RAW_UNIT, bas, err)
  if (.not. err%is_ok()) error stop "basis_build failed"
  if (bas%nao /= 25_i32) error stop "unexpected nao for s+p+d+f+g spherical"

  pt = [0.42_dp, -0.31_dp, 0.55_dp]
  pts(:, 1) = pt
  allocate(v0(bas%nao, 1), g0(bas%nao, 1, 3), lap0(bas%nao, 1), h0(bas%nao, 1, 6))
  allocate(vp(bas%nao, 1), vm(bas%nao, 1), gp(bas%nao, 1, 3), gm(bas%nao, 1, 3))

  call eval_ao_batch(bas, pts, v0, ao_grad=g0, ao_lap=lap0, ao_hess=h0)

  step = 1.0e-5_dp
  max_err_g   = 0.0_dp
  max_err_lap = 0.0_dp
  max_err_h   = 0.0_dp

  do c = 1_i32, 3_i32
    pts(:, 1) = pt; pts(c, 1) = pt(c) + step
    call eval_ao_batch(bas, pts, vp, ao_grad=gp)
    pts(:, 1) = pt; pts(c, 1) = pt(c) - step
    call eval_ao_batch(bas, pts, vm, ao_grad=gm)

    do mu = 1_i32, bas%nao
      fd_g = (vp(mu, 1) - vm(mu, 1)) / (2.0_dp * step)
      max_err_g = max(max_err_g, abs(fd_g - g0(mu, 1, c)))

      do d = c, 3_i32
        fd_h = (gp(mu, 1, d) - gm(mu, 1, d)) / (2.0_dp * step)
        h_idx = 1_i32
        if (c == 1 .and. d == 1) h_idx = 1
        if (c == 1 .and. d == 2) h_idx = 2
        if (c == 1 .and. d == 3) h_idx = 3
        if (c == 2 .and. d == 2) h_idx = 4
        if (c == 2 .and. d == 3) h_idx = 5
        if (c == 3 .and. d == 3) h_idx = 6
        max_err_h = max(max_err_h, abs(fd_h - h0(mu, 1, h_idx)))
      end do
    end do
  end do

  do mu = 1_i32, bas%nao
    lap_from_h = h0(mu, 1, 1) + h0(mu, 1, 4) + h0(mu, 1, 6)
    fd_lap = abs(lap_from_h - lap0(mu, 1))
    max_err_lap = max(max_err_lap, fd_lap)
  end do

  if (max_err_g   > 1.0e-8_dp) error stop "AO gradient FD check failed"
  if (max_err_h   > 1.0e-7_dp) error stop "AO Hessian FD check failed"
  if (max_err_lap > 1.0e-13_dp) error stop "AO Laplacian != tr(Hessian)"

  ! 2. State validation invariants (complex rejection, Tr(DS)=N failure)
  s1(1, 1) = 1.0_dp; da(1, 1) = 1.0_dp; db(1, 1) = 0.0_dp
  call state_build(1_i32, s1, da, db, 1.0_dp, 0.0_dp, .false., .true., st, err)
  if (err%code /= LIBRSBINT_ERR_UNSUPPORTED) error stop "complex state not rejected"

  call state_build(1_i32, s1, da, db, 2.0_dp, 0.0_dp, .false., .false., st, err)
  if (err%code /= LIBRSBINT_ERR_INVARIANT) error stop "bad electron normalization not rejected"

  ! 3. Exact ELF analytic limits:
  ! (a) Uniform electron gas: grad=0, tau_s = D_s0 => chi=1 => ELF = 0.5
  call elf_from_spin_ingredients(0.25_dp, 0.25_dp, [0.0_dp, 0.0_dp, 0.0_dp], [0.0_dp, 0.0_dp, 0.0_dp], &
                                 CF_SPIN_UEG * 0.25_dp**(5.0_dp/3.0_dp), CF_SPIN_UEG * 0.25_dp**(5.0_dp/3.0_dp), &
                                 1.0e-12_dp, 0.0_dp, elf_val(1), masked)
  if (masked .or. abs(elf_val(1) - 0.5_dp) > 1.0e-14_dp) error stop "UEG ELF != 0.5"

  ! (b) Single 1s orbital (H atom): D_alpha = 0 identically => ELF == 1.0 everywhere inside support
  call make_1s_atom_state(0.8_dp, 1.0_dp, 0.0_dp, .false., bas, st, err)
  call assert_ok(err, "single 1s state")

  pts(:, 1) = [0.3_dp, -0.4_dp, 0.5_dp]
  call eval_density_batch(bas, st, pts, ra, rb, grad_a=ga, grad_b=gb, tau_a=ta, tau_b=tb)
  rho_exact = (1.6_dp / PI)**1.5_dp * exp(-1.6_dp * sum(pts(:, 1)**2))
  call assert_close(ra(1), rho_exact, 1.0e-14_dp, "1s rho_a")
  call assert_close(rb(1), 0.0_dp,    1.0e-15_dp, "1s rho_b")
  call assert_close(ta(1), sum(ga(:, 1)**2) / (8.0_dp * ra(1)), 1.0e-14_dp, "1s Weizsacker tau_a")
  call eval_elf_batch(bas, st, pts, elf_val, elf_grad=elf_g, n_masked=nmasked)
  if (nmasked /= 0_i64 .or. abs(elf_val(1) - 1.0_dp) > 1.0e-13_dp) error stop "1-electron ELF != 1.0"
  if (maxval(abs(elf_g(:, 1))) > 1.0e-8_dp) error stop "1-electron grad(ELF) != 0"

  ! (c) Vacuum safeguard at r = 100 bohr: must mask safely without NaN/FPE
  pts(:, 1) = [100.0_dp, 0.0_dp, 0.0_dp]
  call eval_elf_batch(bas, st, pts, elf_val, n_masked=nmasked)
  if (nmasked /= 1_i64 .or. abs(elf_val(1)) > 1.0e-15_dp) error stop "ELF vacuum guard failed"

  ! (d) Exact analytic grad(ELF) & FD Hessian vs central FD on a non-trivial 2-center s+s state (D > 0)
  c2(:, 1) = [0.0_dp, 0.0_dp, -0.8_dp]
  c2(:, 2) = [0.0_dp, 0.0_dp,  0.8_dp]
  call basis_build(2_i32, c2, 2_i32, [0_i32, 1_i32], [0_i32, 0_i32], [1_i32, 1_i32], &
                   [0_i32, 1_i32, 2_i32], [1.2_dp, 0.7_dp], [1.0_dp, 1.0_dp], NORM_RAW_UNIT, bas, err)
  call assert_ok(err, "2-center basis_build")
  s2(1, 1) = 1.0_dp; s2(2, 2) = 1.0_dp
  s2(1, 2) = (2.0_dp * sqrt(1.2_dp * 0.7_dp) / (1.2_dp + 0.7_dp))**1.5_dp * &
             exp(-(1.2_dp * 0.7_dp / (1.2_dp + 0.7_dp)) * 1.6_dp**2)
  s2(2, 1) = s2(1, 2)
  d2a = reshape([0.9_dp, -0.15_dp, -0.15_dp, 0.8_dp], [2, 2])
  d2b = reshape([0.6_dp,  0.10_dp,  0.10_dp, 0.5_dp], [2, 2])
  call state_build(2_i32, s2, d2a, d2b, sum(d2a * s2), sum(d2b * s2), .false., .false., st, err)
  call assert_ok(err, "2-center state_build")

  pt = [0.35_dp, -0.25_dp, 0.15_dp]
  pts(:, 1) = pt
  call eval_elf_batch(bas, st, pts, elf_val, elf_grad=elf_g, elf_hess=elf_h)
  max_elf_g_err = 0.0_dp
  max_elf_h_err = 0.0_dp
  do c = 1_i32, 3_i32
    pts(:, 1) = pt; pts(c, 1) = pt(c) + step
    call eval_elf_batch(bas, st, pts, ep, elf_grad=elf_gp)
    pts(:, 1) = pt; pts(c, 1) = pt(c) - step
    call eval_elf_batch(bas, st, pts, em, elf_grad=elf_gm)
    elf_g_fd = (ep(1) - em(1)) / (2.0_dp * step)
    max_elf_g_err = max(max_elf_g_err, abs(elf_g_fd - elf_g(c, 1)))
    do d = c, 3_i32
      elf_h_fd = (elf_gp(d, 1) - elf_gm(d, 1)) / (2.0_dp * step)
      if (c == 1 .and. d == 1) h_idx = 1
      if (c == 1 .and. d == 2) h_idx = 2
      if (c == 1 .and. d == 3) h_idx = 3
      if (c == 2 .and. d == 2) h_idx = 4
      if (c == 2 .and. d == 3) h_idx = 5
      if (c == 3 .and. d == 3) h_idx = 6
      max_elf_h_err = max(max_elf_h_err, abs(elf_h_fd - elf_h(h_idx, 1)))
    end do
  end do
  if (max_elf_g_err > 1.0e-8_dp) then
    write(*, '(A,ES12.4)') "Analytic grad(ELF) FD mismatch: ", max_elf_g_err
    error stop "Analytic grad(ELF) FD check failed"
  end if
  if (max_elf_h_err > 1.0e-5_dp) then
    write(*, '(A,ES12.4)') "ELF Hessian FD mismatch: ", max_elf_h_err
    error stop "ELF Hessian FD check failed"
  end if

  write(*, '(A,ES10.2,A,ES10.2,A)') "test_fields PASSED (grad_err=", max_elf_g_err, &
    ", hess_err=", max_elf_h_err, ")"
end program test_fields
