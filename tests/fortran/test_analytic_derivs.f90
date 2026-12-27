program test_analytic_derivs
  use librsbint_kinds,       only: dp, i32
  use librsbint_errors,      only: error_t
  use librsbint_basis,       only: gaussian_basis_t, basis_build, NORM_RAW_UNIT
  use librsbint_orbitals,    only: electronic_state_t, state_build
  use librsbint_elf,         only: eval_elf_batch
  use librsbint_field_api,   only: field_t, FIELD_RHO, FIELD_TAU, FIELD_LAP_RHO, FIELD_ELF, &
                                   field_make_electronic, field_eval_batch, field_eval_flow_batch
  use librsbint_gauss_rules, only: gk5_01, gk7_01, box_minimal_cube_rule
  use librsbint_test_utils,  only: assert_ok, assert_close
  implicit none

  type(gaussian_basis_t), target   :: basis
  type(electronic_state_t), target :: state
  type(field_t), target            :: f_rho, f_tau, f_lap, f_elf
  type(error_t) :: err

  ! 2-atom (H2-like with s + p shells) analytic multi-orbital system so ELF chi > 0 everywhere
  real(dp) :: coords(3, 2), exps(4), coeffs(4)
  integer(i32) :: sh_cen(4), sh_l(4), sh_sph(4), sh_off(5)
  real(dp), allocatable :: ov(:,:), dm(:,:), c_mo(:,:), occ(:)
  real(dp) :: pt(3, 1), p_p(3, 1), p_m(3, 1), h_fd, eps_tol
  real(dp) :: val(1), g_an(3, 1), h_an(6, 1), vp(1), vm(1), gp(3, 1), gm(3, 1), fd_h(3, 3), fd_g(3)
  real(dp) :: fv(1), fg(3, 1), fh(6, 1), pv(1), fgp(3, 1), fgm(3, 1), fvp(1), fvm(1)
  real(dp) :: x5(5), wk5(5), wg5(5), x7(7), wk7(7), wg7(7), mpts(3, 34), mwts(34)
  real(dp) :: mom_val, exact_mom
  integer(i32) :: nao, d, c, deg, ix, iy, iz, npts_m
  integer(i32), parameter :: H_MAP(3, 3) = reshape([1, 2, 3, 2, 4, 5, 3, 5, 6], [3, 3])

  ! 1. Verify nested Gauss-Kronrod (G2, K5) and (G3, K7) + minimal 14-pt & 34-pt cube cubatures
  call gk5_01(x5, wk5, wg5)
  do deg = 0_i32, 7_i32
    call assert_close(sum(wk5 * (x5**deg)), 1.0_dp / real(deg + 1_i32, dp), 1.0e-14_dp, "GK5 exactness")
  end do
  do deg = 0_i32, 3_i32
    call assert_close(sum(wg5 * (x5**deg)), 1.0_dp / real(deg + 1_i32, dp), 1.0e-14_dp, "GK5 embedded G2")
  end do

  call gk7_01(x7, wk7, wg7)
  do deg = 0_i32, 11_i32
    call assert_close(sum(wk7 * (x7**deg)), 1.0_dp / real(deg + 1_i32, dp), 1.0e-14_dp, "GK7 exactness")
  end do
  do deg = 0_i32, 5_i32
    call assert_close(sum(wg7 * (x7**deg)), 1.0_dp / real(deg + 1_i32, dp), 1.0e-14_dp, "GK7 embedded G3")
  end do

  call box_minimal_cube_rule([0.0_dp, 0.0_dp, 0.0_dp], [1.0_dp, 1.0_dp, 1.0_dp], 3_i32, npts_m, mpts, mwts)
  if (npts_m /= 14_i32) error stop "Expected 14 points for degree-5 minimal cube rule"
  do ix = 0_i32, 5_i32
    do iy = 0_i32, 5_i32 - ix
      do iz = 0_i32, 5_i32 - ix - iy
        mom_val   = sum(mwts(1:14) * (mpts(1, 1:14)**ix) * (mpts(2, 1:14)**iy) * (mpts(3, 1:14)**iz))
        exact_mom = 1.0_dp / real((ix + 1_i32) * (iy + 1_i32) * (iz + 1_i32), dp)
        call assert_close(mom_val, exact_mom, 1.0e-13_dp, "minimal 14-pt deg-5 moment")
      end do
    end do
  end do

  call box_minimal_cube_rule([0.0_dp, 0.0_dp, 0.0_dp], [1.0_dp, 1.0_dp, 1.0_dp], 4_i32, npts_m, mpts, mwts)
  if (npts_m /= 34_i32) error stop "Expected 34 points for degree-7 minimal cube rule"
  do ix = 0_i32, 7_i32
    do iy = 0_i32, 7_i32 - ix
      do iz = 0_i32, 7_i32 - ix - iy
        mom_val   = sum(mwts(1:34) * (mpts(1, 1:34)**ix) * (mpts(2, 1:34)**iy) * (mpts(3, 1:34)**iz))
        exact_mom = 1.0_dp / real((ix + 1_i32) * (iy + 1_i32) * (iz + 1_i32), dp)
        call assert_close(mom_val, exact_mom, 1.0e-13_dp, "minimal 34-pt deg-7 moment")
      end do
    end do
  end do

  ! 2. Build a 2-atom s+p basis and 2-orbital state to verify analytic 3rd derivs, ELF Hessian,
  !    grad(lap_rho), Hess(tau), and monotone flow fields ln(rho) & -asinh(chi)
  coords(:, 1) = [0.0_dp, 0.0_dp, -0.7_dp]
  coords(:, 2) = [0.0_dp, 0.0_dp,  0.7_dp]
  sh_cen = [0_i32, 0_i32, 1_i32, 1_i32]
  sh_l   = [0_i32, 1_i32, 0_i32, 1_i32]
  sh_sph = [1_i32, 1_i32, 1_i32, 1_i32]
  sh_off = [0_i32, 1_i32, 2_i32, 3_i32, 4_i32]
  exps   = [1.4_dp, 0.65_dp, 1.1_dp, 0.55_dp]
  coeffs = [1.0_dp, 1.0_dp, 1.0_dp, 1.0_dp]

  call basis_build(2_i32, coords, 4_i32, sh_cen, sh_l, sh_sph, sh_off, exps, coeffs, &
                   NORM_RAW_UNIT, basis, err)
  call assert_ok(err, "basis_build")
  nao = basis%nao

  allocate(ov(nao, nao), dm(nao, nao), c_mo(nao, 2), occ(2))
  ov = 0.0_dp
  do d = 1_i32, nao
    ov(d, d) = 1.0_dp
  end do
  ! Two orthonormal vectors with identity metric (valid synthetic state for exact derivative test)
  c_mo = 0.0_dp
  c_mo(1, 1) = 0.6_dp; c_mo(2, 1) = 0.5_dp; c_mo(5, 1) = 0.4_dp; c_mo(7, 1) = sqrt(1.0_dp - 0.36_dp - 0.25_dp - 0.16_dp)
  c_mo(3, 2) = 0.5_dp; c_mo(4, 2) = 0.5_dp; c_mo(6, 2) = 0.5_dp; c_mo(8, 2) = 0.5_dp
  occ = [1.0_dp, 1.0_dp]
  dm = matmul(c_mo, transpose(c_mo))

  call state_build(nao, ov, dm, dm, 2.0_dp, 2.0_dp, .true., .false., state, err, &
                   mo_coeff_alpha=c_mo, mo_occ_alpha=occ, tol_norm=1.0e-6_dp)
  call assert_ok(err, "state_build")

  call field_make_electronic(FIELD_RHO,     basis, state, f_rho, err); call assert_ok(err, "f_rho")
  call field_make_electronic(FIELD_TAU,     basis, state, f_tau, err); call assert_ok(err, "f_tau")
  call field_make_electronic(FIELD_LAP_RHO, basis, state, f_lap, err); call assert_ok(err, "f_lap")
  call field_make_electronic(FIELD_ELF,     basis, state, f_elf, err); call assert_ok(err, "f_elf")

  pt(:, 1) = [0.31_dp, -0.27_dp, 0.19_dp]
  h_fd     = 1.0e-5_dp
  eps_tol  = 1.0e-7_dp

  ! (a) Analytic grad(lap_rho) vs central FD
  call field_eval_batch(f_lap, pt, val, grad=g_an, err=err); call assert_ok(err, "eval f_lap")
  do d = 1_i32, 3_i32
    p_p = pt; p_p(d, 1) = pt(d, 1) + h_fd
    p_m = pt; p_m(d, 1) = pt(d, 1) - h_fd
    call field_eval_batch(f_lap, p_p, vp, err=err)
    call field_eval_batch(f_lap, p_m, vm, err=err)
    fd_g(d) = (vp(1) - vm(1)) / (2.0_dp * h_fd)
    call assert_close(g_an(d, 1), fd_g(d), eps_tol * max(1.0_dp, abs(fd_g(d))), "analytic grad(lap_rho)")
  end do

  ! (b) Analytic Hess(tau) vs central FD of analytic grad(tau)
  call field_eval_batch(f_tau, pt, val, grad=g_an, hess=h_an, err=err); call assert_ok(err, "eval f_tau")
  do d = 1_i32, 3_i32
    p_p = pt; p_p(d, 1) = pt(d, 1) + h_fd
    p_m = pt; p_m(d, 1) = pt(d, 1) - h_fd
    call field_eval_batch(f_tau, p_p, vp, grad=gp, err=err)
    call field_eval_batch(f_tau, p_m, vm, grad=gm, err=err)
    fd_h(:, d) = (gp(:, 1) - gm(:, 1)) / (2.0_dp * h_fd)
  end do
  do d = 1_i32, 3_i32
    do c = d, 3_i32
      call assert_close(h_an(H_MAP(d, c), 1), fd_h(d, c), eps_tol * max(1.0_dp, abs(fd_h(d, c))), "analytic Hess(tau)")
    end do
  end do

  ! (c) Analytic Hess(ELF eta) vs central FD of analytic grad(ELF eta)
  call eval_elf_batch(basis, state, pt, val, elf_grad=g_an, elf_hess=h_an)
  do d = 1_i32, 3_i32
    p_p = pt; p_p(d, 1) = pt(d, 1) + h_fd
    p_m = pt; p_m(d, 1) = pt(d, 1) - h_fd
    call eval_elf_batch(basis, state, p_p, vp, elf_grad=gp)
    call eval_elf_batch(basis, state, p_m, vm, elf_grad=gm)
    fd_h(:, d) = (gp(:, 1) - gm(:, 1)) / (2.0_dp * h_fd)
  end do
  do d = 1_i32, 3_i32
    do c = d, 3_i32
      call assert_close(h_an(H_MAP(d, c), 1), fd_h(d, c), 1.0e-6_dp * max(1.0_dp, abs(fd_h(d, c))), "analytic Hess(ELF)")
    end do
  end do

  ! (d) Monotone flow potential F_tilde = -asinh(chi) for ELF: analytic grad & Hess vs FD
  call field_eval_flow_batch(f_elf, pt, fv, flow_grad=fg, flow_hess=fh, phys_val=pv, err=err)
  call assert_ok(err, "eval flow f_elf")
  call assert_close(pv(1), val(1), 1.0e-13_dp, "ELF flow phys_val matches eta")
  do d = 1_i32, 3_i32
    p_p = pt; p_p(d, 1) = pt(d, 1) + h_fd
    p_m = pt; p_m(d, 1) = pt(d, 1) - h_fd
    call field_eval_flow_batch(f_elf, p_p, fvp, flow_grad=fgp, err=err)
    call field_eval_flow_batch(f_elf, p_m, fvm, flow_grad=fgm, err=err)
    fd_g(d)    = (fvp(1) - fvm(1)) / (2.0_dp * h_fd)
    fd_h(:, d) = (fgp(:, 1) - fgm(:, 1)) / (2.0_dp * h_fd)
    call assert_close(fg(d, 1), fd_g(d), 1.0e-6_dp * max(1.0_dp, abs(fd_g(d))), "ELF flow grad")
  end do
  do d = 1_i32, 3_i32
    do c = d, 3_i32
      call assert_close(fh(H_MAP(d, c), 1), fd_h(d, c), 1.0e-6_dp * max(1.0_dp, abs(fd_h(d, c))), "ELF flow Hess")
    end do
  end do

  ! (e) Monotone flow potential F_tilde = ln(rho) for QTAIM: analytic grad & Hess vs FD
  call field_eval_flow_batch(f_rho, pt, fv, flow_grad=fg, flow_hess=fh, phys_val=pv, err=err)
  call assert_ok(err, "eval flow f_rho")
  do d = 1_i32, 3_i32
    p_p = pt; p_p(d, 1) = pt(d, 1) + h_fd
    p_m = pt; p_m(d, 1) = pt(d, 1) - h_fd
    call field_eval_flow_batch(f_rho, p_p, fvp, flow_grad=fgp, err=err)
    call field_eval_flow_batch(f_rho, p_m, fvm, flow_grad=fgm, err=err)
    fd_g(d)    = (fvp(1) - fvm(1)) / (2.0_dp * h_fd)
    fd_h(:, d) = (fgp(:, 1) - fgm(:, 1)) / (2.0_dp * h_fd)
    call assert_close(fg(d, 1), fd_g(d), 1.0e-7_dp * max(1.0_dp, abs(fd_g(d))), "ln(rho) flow grad")
  end do
  do d = 1_i32, 3_i32
    do c = d, 3_i32
      call assert_close(fh(H_MAP(d, c), 1), fd_h(d, c), 1.0e-7_dp * max(1.0_dp, abs(fd_h(d, c))), "ln(rho) flow Hess")
    end do
  end do

  deallocate(ov, dm, c_mo, occ)
  write(*, '(A)') "PASS test_analytic_derivs"
end program test_analytic_derivs
