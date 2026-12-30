program test_fast_electrostatics
  use librsbint_kinds,            only: dp, i32, i64
  use librsbint_constants,        only: PI
  use librsbint_errors,           only: error_t
  use librsbint_basis,            only: gaussian_basis_t
  use librsbint_orbitals,         only: electronic_state_t
  use librsbint_gauss_rules,      only: gauss_legendre_01
  use librsbint_exp_sum_coulomb,  only: exp_sum_1r_t, exp_sum_1r_init, exp_sum_cube_pair_contract
  use librsbint_nearfield,        only: nearfield_kernel_t, nearfield_kernel_init, UNIT_CUBE_COULOMB_CONST
  use librsbint_beta_sphere,      only: BETA_N_RAD, BETA_NPTS, BETA_POU_S0, &
                                        BETA_TIER_LIGHT, BETA_TIER_TIGHT, &
                                        beta_coulomb_kernel_t, beta_pou_chi, &
                                        beta_coulomb_kernel_init, build_beta_sphere_rule, &
                                        beta_sphere_self_coulomb_cont, beta_sphere_self_coulomb_diff, &
                                        beta_sphere_ext_coulomb_mat
  use librsbint_multipole_basins, only: basin_multipoles_t, build_basin_multipoles, &
                                        basins_are_well_separated, eval_multipole_pair_energy
  use librsbint_analytic_potential, only: boys_eval, eval_analytic_esp_batch
  use librsbint_screening,        only: pair_coulomb_energy_bound, pair_hls_energy_bound
  use librsbint_adaptive,         only: quadrature_t
  use librsbint_cell,             only: CELL_STATE_INTERIOR, CELL_KIND_CUBE
  use librsbint_coulomb_direct,   only: compute_direct_coulomb_matrix
  use librsbint_exchange_hf,      only: compute_hf_exchange_from_orbitals, COULOMB_BACKEND_DIRECT
  use librsbint_isdf,             only: compute_hf_exchange_isdf, compute_rdm2_isdf
  use librsbint_rdm,              only: rdm2_factors_t, rdm2_validate_and_factorize, RDM_ORDER_CHEMIST
  use librsbint_test_utils,       only: assert_ok, assert_close, make_1s_atom_state
  implicit none

  call test_exp_sum_and_cross_level()
  call test_beta_sphere_coulomb()
  call test_solid_harmonic_multipoles()
  call test_analytic_boys_esp()
  call test_hls_screening_bound()
  call test_isdf_exchange_and_rdm2()

  write(*, '(A)') "ALL test_fast_electrostatics checks PASSED"

contains

  subroutine assert_true(cond, msg)
    logical,          intent(in) :: cond
    character(len=*), intent(in) :: msg
    if (.not. cond) then
      write(*, '(A,A)') "FAIL: ", trim(msg)
      error stop "assert_true failed"
    end if
  end subroutine assert_true

  subroutine test_exp_sum_and_cross_level()
    type(nearfield_kernel_t) :: kern
    type(exp_sum_1r_t)       :: esum
    type(error_t)            :: err
    real(dp) :: rob_err, v_cross, v_ref, xp(3), wp(3)
    real(dp) :: ones(3, 3, 3), sub_xmin(3)
    integer(i32) :: ix, iy, iz

    call nearfield_kernel_init(3_i32, kern, err)
    call assert_true(err%is_ok(), "nearfield_kernel_init(3) succeeded")

    rob_err = abs(sum(kern%m_self) - UNIT_CUBE_COULOMB_CONST)
    call assert_true(rob_err < 1.0e-10_dp, "Exp-sum Robbins constant accurate to < 1e-10")

    ! Cross-level touching cubes: [0,1]^3 (h=1) vs [1,1.5] x [0,0.5]^2 (h=0.5)
    ! Exact reference by subdividing [0,1]^3 into 8 half-size cubes of side 0.5
    call exp_sum_1r_init(esum)
    call gauss_legendre_01(3_i32, xp, wp)
    ones = 1.0_dp
    v_cross = exp_sum_cube_pair_contract(esum, 3_i32, xp, &
                                         [0.0_dp, 0.0_dp, 0.0_dp], 1.0_dp, &
                                         [1.0_dp, 0.0_dp, 0.0_dp], 0.5_dp, ones, ones)
    v_ref = 0.0_dp
    do iz = 0_i32, 1_i32
      do iy = 0_i32, 1_i32
        do ix = 0_i32, 1_i32
          sub_xmin = 0.5_dp * [real(ix, dp), real(iy, dp), real(iz, dp)]
          v_ref = v_ref + exp_sum_cube_pair_contract(esum, 3_i32, xp, &
                                                     sub_xmin, 0.5_dp, &
                                                     [1.0_dp, 0.0_dp, 0.0_dp], 0.5_dp, ones, ones)
        end do
      end do
    end do
    call assert_close(v_cross, v_ref, 1.0e-10_dp, "Cross-level touching cube exp-sum matches 8-subcube sum")
  end subroutine test_exp_sum_and_cross_level

  subroutine test_beta_sphere_coulomb()
    type(beta_coulomb_kernel_t) :: bk
    real(dp), allocatable :: pts(:,:), wts(:)
    real(dp) :: f_s(BETA_NPTS), f_p(BETA_NPTS), x_ext(3, 2), w_ext(2), f_ext(2), j_ext(1, 1)
    real(dp) :: ctr(3), r_beta, alpha, norm_s, norm_p, r2, j_cont, j_diff, j_disc, j_exact, dx, dy, dz, rr
    integer(i32) :: npts, i, j, slot_e(2)

    call beta_coulomb_kernel_init(bk)
    ctr    = [0.1_dp, -0.2_dp, 0.3_dp]
    r_beta = 0.45_dp
    call build_beta_sphere_rule(ctr, r_beta, BETA_N_RAD, npts, pts, wts)
    call assert_true(npts == BETA_NPTS, "beta-sphere rule emits canonical BETA_NPTS")

    ! 1. Steep O 1s STO-3G primitive (alpha = 130.7): exact J = 2 * sqrt(alpha / pi)
    alpha  = 130.7_dp
    norm_s = (2.0_dp * alpha / PI)**1.5_dp
    do i = 1_i32, BETA_NPTS
      r2     = sum((pts(:, i) - ctr)**2)
      f_s(i) = norm_s * exp(-2.0_dp * alpha * r2)
    end do
    j_exact = 2.0_dp * sqrt(alpha / PI)
    j_cont  = beta_sphere_self_coulomb_cont(bk, r_beta, f_s, f_s)
    call assert_close(j_cont, j_exact, 1.0e-6_dp, "Beta-sphere self-Coulomb O 1s (alpha=130.7) < 1e-6")

    ! 2. Ultra-steep O 1s 6-31G primitive (alpha = 5485): exact J = 2 * sqrt(alpha / pi)
    alpha  = 5485.0_dp
    norm_s = (2.0_dp * alpha / PI)**1.5_dp
    do i = 1_i32, BETA_NPTS
      r2     = sum((pts(:, i) - ctr)**2)
      f_s(i) = norm_s * exp(-2.0_dp * alpha * r2)
    end do
    j_exact = 2.0_dp * sqrt(alpha / PI)
    j_cont  = beta_sphere_self_coulomb_cont(bk, r_beta, f_s, f_s)
    call assert_close(j_cont, j_exact, 1.0e-5_dp, "Beta-sphere self-Coulomb O 1s (alpha=5485) < 1e-5")

    ! 3. Non-spherical p_z orbital density (l=0 + l=2): exact (p_z p_z | p_z p_z) = (49/30)*sqrt(alpha/pi)
    alpha  = 55.0_dp
    norm_p = ((2.0_dp * alpha / PI)**1.5_dp) * 4.0_dp * alpha
    do i = 1_i32, BETA_NPTS
      dz     = pts(3, i) - ctr(3)
      r2     = sum((pts(:, i) - ctr)**2)
      f_p(i) = norm_p * (dz * dz) * exp(-2.0_dp * alpha * r2)
    end do
    j_exact = (49.0_dp / 30.0_dp) * sqrt(alpha / PI)
    j_cont  = beta_sphere_self_coulomb_cont(bk, r_beta, f_p, f_p)
    call assert_close(j_cont, j_exact, 1.0e-5_dp, "Beta-sphere non-spherical p_z (l=2) self-Coulomb < 1e-5")

    ! 4. Exact cont - disc == diff identity on beta-sphere
    j_diff = beta_sphere_self_coulomb_diff(bk, r_beta, pts, wts, f_p, f_p)
    j_disc = 0.0_dp
    do i = 1_i32, BETA_NPTS
      do j = i + 1_i32, BETA_NPTS
        dx = pts(1, i) - pts(1, j); dy = pts(2, i) - pts(2, j); dz = pts(3, i) - pts(3, j)
        rr = sqrt(dx*dx + dy*dy + dz*dz)
        if (rr > 1.0e-15_dp) j_disc = j_disc + 2.0_dp * (wts(i) * f_p(i)) * (wts(j) * f_p(j)) / rr
      end do
    end do
    call assert_close(j_diff, j_cont - j_disc, 1.0e-10_dp, "Beta-sphere self diff == cont - disc")

    ! 5. Exterior multipole right outside surface (r = 1.001 * R_beta) vs exact erf(sqrt(2*a)*r)/r
    alpha  = 130.7_dp
    norm_s = (2.0_dp * alpha / PI)**1.5_dp
    do i = 1_i32, BETA_NPTS
      r2     = sum((pts(:, i) - ctr)**2)
      f_s(i) = norm_s * exp(-2.0_dp * alpha * r2)
    end do
    rr = 1.001_dp * r_beta
    x_ext(:, 1) = ctr + [rr, 0.0_dp, 0.0_dp]
    x_ext(:, 2) = ctr + [0.0_dp, -1.5_dp * r_beta, 0.0_dp]
    w_ext = [1.0_dp, 0.0_dp]
    f_ext = [1.0_dp, 0.0_dp]
    slot_e = [1_i32, 1_i32]
    j_ext = 0.0_dp
    call beta_sphere_ext_coulomb_mat(bk, ctr, r_beta, f_s, f_s, 2_i32, x_ext, w_ext, f_ext, f_ext, &
                                     slot_e, 1_i32, j_ext)
    ! j_ext(1,1) accumulates both (sb, se) and (se, sb) => 2 * erf(sqrt(2*a)*rr)/rr
    call assert_close(0.5_dp * j_ext(1, 1), erf(sqrt(2.0_dp * alpha) * rr) / rr, 5.0e-9_dp, &
                      "Beta-sphere exterior multipole at r=1.001*R_beta exact to < 5e-9")

    ! 6. Interior Laplace potential INSIDE B(ctr, R_beta) at r = 0.35*R_beta and 0.75*R_beta
    rr = 0.35_dp * r_beta
    x_ext(:, 1) = ctr + [0.0_dp, rr, 0.0_dp]
    x_ext(:, 2) = ctr + [0.0_dp, 0.0_dp, 0.75_dp * r_beta]
    w_ext = [1.0_dp, 0.0_dp]
    f_ext = [1.0_dp, 0.0_dp]
    j_ext = 0.0_dp
    call beta_sphere_ext_coulomb_mat(bk, ctr, r_beta, f_s, f_s, 2_i32, x_ext, w_ext, f_ext, f_ext, &
                                     slot_e, 1_i32, j_ext)
    call assert_close(0.5_dp * j_ext(1, 1), erf(sqrt(2.0_dp * alpha) * rr) / rr, 2.0e-8_dp, &
                      "Beta-sphere interior Laplace potential at r=0.35*R_beta exact to < 2e-8")
    rr = 0.75_dp * r_beta
    w_ext = [0.0_dp, 1.0_dp]
    f_ext = [0.0_dp, 1.0_dp]
    j_ext = 0.0_dp
    call beta_sphere_ext_coulomb_mat(bk, ctr, r_beta, f_s, f_s, 2_i32, x_ext, w_ext, f_ext, f_ext, &
                                     slot_e, 1_i32, j_ext)
    call assert_close(0.5_dp * j_ext(1, 1), erf(sqrt(2.0_dp * alpha) * rr) / rr, 5.0e-8_dp, &
                      "Beta-sphere interior Laplace potential at r=0.75*R_beta exact to < 5e-8")
    deallocate(pts, wts)

    ! 7. Flat-top C^4 PoU bump checks: chi == 1 for s <= s0, chi == 0 for s >= 1, monotone on (s0, 1)
    call assert_close(beta_pou_chi(0.0_dp), 1.0_dp, 1.0e-15_dp, "Flat-top PoU chi(0) == 1")
    call assert_close(beta_pou_chi(BETA_POU_S0), 1.0_dp, 1.0e-15_dp, "Flat-top PoU chi(s0) == 1")
    call assert_close(beta_pou_chi(0.5_dp * BETA_POU_S0), 1.0_dp, 1.0e-15_dp, "Flat-top PoU chi(s0/2) == 1")
    call assert_close(beta_pou_chi(1.0_dp), 0.0_dp, 1.0e-15_dp, "Flat-top PoU chi(1) == 0")
    call assert_true(beta_pou_chi(0.70_dp) > 0.0_dp .and. beta_pou_chi(0.70_dp) < 1.0_dp, &
                     "Flat-top PoU chi strictly in (0, 1) on transition annulus")

    ! 8. Tier 1 (Light: 1216 pts, L=4) and Tier 3 (Tight: 5160 pts, L=7) Coulomb accuracy
    block
      type(beta_coulomb_kernel_t) :: bk1, bk3
      real(dp), allocatable :: p1(:,:), w1(:), f1(:), p3(:,:), w3(:), f3(:)
      integer(i32) :: n1, n3
      call beta_coulomb_kernel_init(bk1, tier_in=BETA_TIER_LIGHT)
      call build_beta_sphere_rule(ctr, 0.65_dp, 40_i32, n1, p1, w1, tier_in=BETA_TIER_LIGHT)
      call assert_true(n1 == 1520_i32 .and. bk1%npts == 1520_i32, "Light tier emits 1520 pts")
      allocate(f1(n1))
      alpha = 40.0_dp
      norm_s = (2.0_dp * alpha / PI)**1.5_dp
      do i = 1_i32, n1
        f1(i) = norm_s * exp(-2.0_dp * alpha * sum((p1(:, i) - ctr)**2))
      end do
      call assert_close(beta_sphere_self_coulomb_cont(bk1, 0.65_dp, f1, f1), &
                        2.0_dp * sqrt(alpha / PI), 1.0e-6_dp, "Light tier self-Coulomb < 1e-6")
      deallocate(p1, w1, f1)

      call beta_coulomb_kernel_init(bk3, tier_in=BETA_TIER_TIGHT)
      call build_beta_sphere_rule(ctr, r_beta, 60_i32, n3, p3, w3, tier_in=BETA_TIER_TIGHT)
      call assert_true(n3 == 5160_i32 .and. bk3%npts == 5160_i32, "Tight tier emits 5160 pts")
      allocate(f3(n3))
      alpha = 5485.0_dp
      norm_s = (2.0_dp * alpha / PI)**1.5_dp
      do i = 1_i32, n3
        f3(i) = norm_s * exp(-2.0_dp * alpha * sum((p3(:, i) - ctr)**2))
      end do
      call assert_close(beta_sphere_self_coulomb_cont(bk3, r_beta, f3, f3), &
                        2.0_dp * sqrt(alpha / PI), 1.0e-7_dp, "Tight tier O 1s (alpha=5485) < 1e-7")
      deallocate(p3, w3, f3)
    end block
  end subroutine test_beta_sphere_coulomb

  subroutine test_solid_harmonic_multipoles()
    integer(i64), parameter :: nq = 64_i64
    real(dp) :: coords(3, nq), wf(nq), wg(nq), e_dir, e_mp, dx, dy, dz, r
    integer(i32) :: slot(nq), i, j, ix, iy, iz, idx
    type(basin_multipoles_t) :: mp

    idx = 0_i32
    do iz = 1_i32, 2_i32
      do iy = 1_i32, 4_i32
        do ix = 1_i32, 4_i32
          idx = idx + 1_i32
          coords(:, idx) = [-4.0_dp + 0.4_dp * real(ix - 2, dp), &
                            -0.3_dp + 0.3_dp * real(iy - 2, dp), &
                            -0.2_dp + 0.5_dp * real(iz - 1, dp)]
          slot(idx) = 1_i32
          wf(idx) = exp(-0.5_dp * real(ix + iy + iz, dp))
          wg(idx) = wf(idx) * (1.0_dp + 0.1_dp * real(ix, dp))
        end do
      end do
    end do
    do iz = 1_i32, 2_i32
      do iy = 1_i32, 4_i32
        do ix = 1_i32, 4_i32
          idx = idx + 1_i32
          coords(:, idx) = [4.2_dp + 0.35_dp * real(ix - 2, dp), &
                            0.5_dp + 0.25_dp * real(iy - 2, dp), &
                           -0.4_dp + 0.45_dp * real(iz - 1, dp)]
          slot(idx) = 2_i32
          wf(idx) = exp(-0.4_dp * real(ix + iy, dp))
          wg(idx) = wf(idx) * (1.0_dp - 0.08_dp * real(iy, dp))
        end do
      end do
    end do

    call build_basin_multipoles(nq, coords, wf, wg, slot, 2_i32, 10_i32, mp)
    call assert_true(basins_are_well_separated(mp, 1_i32, 2_i32, 0.55_dp), &
                     "Basins at distance 8.2 with radius ~1.2 are well separated")

    e_dir = 0.0_dp
    do i = 1_i32, 32_i32
      do j = 33_i32, 64_i32
        dx = coords(1, i) - coords(1, j)
        dy = coords(2, i) - coords(2, j)
        dz = coords(3, i) - coords(3, j)
        r  = sqrt(dx*dx + dy*dy + dz*dz)
        e_dir = e_dir + wf(i) * wg(j) / r
      end do
    end do
    e_mp = eval_multipole_pair_energy(mp, 1_i32, 2_i32)
    call assert_close(e_mp, e_dir, 1.0e-8_dp, "L=10 solid-harmonic multipole matches direct Coulomb to <1e-8")
  end subroutine test_solid_harmonic_multipoles

  subroutine test_analytic_boys_esp()
    type(gaussian_basis_t)   :: basis
    type(electronic_state_t) :: state
    type(error_t)            :: err
    real(dp) :: fm(0:4), pts(3, 4), v_ana(4), v_exact, r, alpha
    integer(i32) :: k

    call boys_eval(4_i32, 0.0_dp, fm)
    call assert_close(fm(0), 1.0_dp, 1.0e-14_dp, "Boys F_0(0) = 1")
    call assert_close(fm(2), 1.0_dp / 5.0_dp, 1.0e-14_dp, "Boys F_2(0) = 1/5")

    ! Single normalized s-GTO with exponent alpha = 1.5 at origin, 2 electrons (occ_a=1, occ_b=1)
    alpha = 1.5_dp
    call make_1s_atom_state(alpha, 1.0_dp, 1.0_dp, .true., basis, state, err)
    call assert_ok(err, "make_1s_atom_state")

    pts(:, 1) = [0.0_dp, 0.0_dp, 0.0_dp]
    pts(:, 2) = [0.5_dp, 0.0_dp, 0.0_dp]
    pts(:, 3) = [0.3_dp, -0.7_dp, 1.1_dp]
    pts(:, 4) = [3.0_dp, 2.0_dp, -1.0_dp]

    call eval_analytic_esp_batch(basis, state, pts, v_ana)

    do k = 1_i32, 4_i32
      r = sqrt(sum(pts(:, k)**2))
      if (r < 1.0e-12_dp) then
        v_exact = 2.0_dp * (2.0_dp * sqrt(2.0_dp * alpha / PI))
      else
        v_exact = 2.0_dp * erf(sqrt(2.0_dp * alpha) * r) / r
      end if
      call assert_close(v_ana(k), v_exact, 1.0e-12_dp, "Analytic s-GTO ESP matches erf(sqrt(2a)*r)/r to <1e-12")
    end do
  end subroutine test_analytic_boys_esp

  subroutine test_hls_screening_bound()
    ! Normalized 3D Gaussian p(r) = (a/pi)^(3/2) exp(-a r^2), exact 0.5*J = 0.5*sqrt(2a/pi)
    real(dp), parameter :: a = 1.0_dp
    integer(i32), parameter :: n1d = 14_i32
    integer(i64), parameter :: nq = int(n1d * n1d * n1d, i64)
    real(dp) :: xp(n1d), wp(n1d), x, y, z, j_exact, bnd, hls_only, box_l
    real(dp), allocatable :: w_arr(:), f_arr(:)
    integer(i32) :: ix, iy, iz
    integer(i64) :: q

    box_l = 4.0_dp
    call gauss_legendre_01(n1d, xp, wp)
    allocate(w_arr(nq), f_arr(nq))
    q = 0_i64
    do iz = 1_i32, n1d
      z = (2.0_dp * xp(iz) - 1.0_dp) * box_l
      do iy = 1_i32, n1d
        y = (2.0_dp * xp(iy) - 1.0_dp) * box_l
        do ix = 1_i32, n1d
          x = (2.0_dp * xp(ix) - 1.0_dp) * box_l
          q = q + 1_i64
          w_arr(q) = (2.0_dp * box_l)**3 * wp(ix) * wp(iy) * wp(iz)
          f_arr(q) = ((a / PI)**1.5_dp) * exp(-a * (x*x + y*y + z*z))
        end do
      end do
    end do
    j_exact  = 0.5_dp * sqrt(2.0_dp * a / PI)
    hls_only = pair_hls_energy_bound(nq, w_arr, f_arr, 1.0_dp)
    bnd      = pair_coulomb_energy_bound(nq, w_arr, f_arr, 1.0_dp)
    deallocate(w_arr, f_arr)

    call assert_true(hls_only >= j_exact, "Sharp Lieb HLS bound upper-bounds exact Gaussian Coulomb energy")
    call assert_true(bnd >= j_exact, "Combined screening bound upper-bounds exact Gaussian Coulomb energy")
    call assert_true(bnd <= hls_only + 1.0e-12_dp, "Combined bound is min(Young, HLS)")
  end subroutine test_hls_screening_bound

  subroutine test_isdf_exchange_and_rdm2()
    ! Small 2-basin, 8-cell (2x2x2) cubic grid with 3 smooth MOs -> verify ISDF vs exact direct!
    type(quadrature_t)       :: quad
    type(nearfield_kernel_t) :: kern
    type(error_t)            :: err
    real(dp) :: xp(2), wp(2), side, xmin(3), x(3)
    real(dp), allocatable :: mo(:,:), d2_xc(:,:,:,:), p_vec(:)
    real(dp) :: occ(3), x_exact(2, 2), x_isdf(2, 2), w_exact(2, 2), w_isdf(2, 2), j_tmp(2, 2)
    real(dp) :: d1(3, 3), d2(3, 3, 3, 3)
    type(rdm2_factors_t) :: fac
    integer(i64) :: basin_ids(2), q, off
    integer(i32) :: ic, ix, iy, iz, jx, jy, jz, k, ii, p, q_i, r_used

    call gauss_legendre_01(2_i32, xp, wp)
    side = 2.0_dp
    quad%rule_order = 2_i32
    quad%ncells     = 8_i32
    quad%nq         = 64_i64
    allocate(quad%cells(8), quad%cell_offsets(9), quad%x(3, 64), quad%w(64), &
             quad%basin_id(64), quad%status(64))

    ic = 0_i32; off = 1_i64
    do iz = 0_i32, 1_i32
      do iy = 0_i32, 1_i32
        do ix = 0_i32, 1_i32
          ic = ic + 1_i32
          xmin = [-2.0_dp + side * real(ix, dp), -2.0_dp + side * real(iy, dp), -2.0_dp + side * real(iz, dp)]
          quad%cells(ic)%level     = 1_i32
          quad%cells(ic)%ix        = ix
          quad%cells(ic)%iy        = iy
          quad%cells(ic)%iz        = iz
          quad%cells(ic)%xmin      = xmin
          quad%cells(ic)%side      = side
          quad%cells(ic)%state     = CELL_STATE_INTERIOR
          quad%cells(ic)%cell_kind = CELL_KIND_CUBE
          quad%cells(ic)%basin_id  = merge(1_i64, 2_i64, ix == 0_i32)
          quad%cell_offsets(ic)    = off
          do jz = 1_i32, 2_i32
            do jy = 1_i32, 2_i32
              do jx = 1_i32, 2_i32
                x = xmin + side * [xp(jx), xp(jy), xp(jz)]
                quad%x(:, off)      = x
                quad%w(off)         = (side**3) * wp(jx) * wp(jy) * wp(jz)
                quad%basin_id(off)  = quad%cells(ic)%basin_id
                quad%status(off)    = 1_i32
                off = off + 1_i64
              end do
            end do
          end do
        end do
      end do
    end do
    quad%cell_offsets(9) = off
    basin_ids = [1_i64, 2_i64]

    allocate(mo(64, 3))
    do q = 1_i64, 64_i64
      x = quad%x(:, q)
      mo(q, 1) = exp(-0.5_dp * ((x(1) + 0.8_dp)**2 + x(2)**2 + x(3)**2))
      mo(q, 2) = exp(-0.5_dp * ((x(1) - 0.8_dp)**2 + x(2)**2 + x(3)**2))
      mo(q, 3) = x(2) * exp(-0.6_dp * (x(1)**2 + x(2)**2 + x(3)**2))
    end do
    occ = [1.0_dp, 1.0_dp, 0.5_dp]

    call nearfield_kernel_init(2_i32, kern, err)
    call assert_true(err%is_ok(), "nearfield_kernel_init(2) succeeded")

    x_exact = 0.0_dp; x_isdf = 0.0_dp
    call compute_hf_exchange_from_orbitals(quad, 3_i32, mo, occ, 2.0_dp, basin_ids, 2_i32, &
                                           x_exact, err, backend=COULOMB_BACKEND_DIRECT, kern_in=kern)
    call assert_true(err%is_ok(), "Direct HF exchange succeeded")

    call compute_hf_exchange_isdf(quad, 3_i32, mo, occ, 2.0_dp, 6.0_dp, basin_ids, 2_i32, &
                                  x_isdf, err, backend=COULOMB_BACKEND_DIRECT, kern_in=kern, &
                                  rank_used_out=r_used)
    call assert_true(err%is_ok(), "ISDF HF exchange succeeded")
    call assert_close(x_isdf(1, 1), x_exact(1, 1), 1.0e-5_dp, "ISDF HF exchange X_11 matches exact")
    call assert_close(x_isdf(1, 2), x_exact(1, 2), 1.0e-5_dp, "ISDF HF exchange X_12 matches exact")
    call assert_close(x_isdf(2, 2), x_exact(2, 2), 1.0e-5_dp, "ISDF HF exchange X_22 matches exact")

    ! Also verify correlated 2-RDM ISDF against exact DSYEV factorization (RHF 2-elec + small correlation)
    d1 = 0.0_dp; d1(1, 1) = 1.8_dp; d1(2, 2) = 0.2_dp
    d2 = 0.0_dp
    d2(1, 1, 1, 1) = 1.8_dp; d2(2, 2, 2, 2) = 0.2_dp
    d2(1, 2, 1, 2) = -0.6_dp; d2(2, 1, 2, 1) = -0.6_dp
    d2(1, 2, 2, 1) = -0.6_dp; d2(2, 1, 1, 2) = -0.6_dp
    allocate(d2_xc(3, 3, 3, 3), p_vec(64))
    do ix = 1_i32, 3_i32
      do iy = 1_i32, 3_i32
        do iz = 1_i32, 3_i32
          do k = 1_i32, 3_i32
            d2_xc(k, iz, iy, ix) = d2(k, iz, iy, ix) - d1(k, iz) * d1(iy, ix)
          end do
        end do
      end do
    end do

    call rdm2_validate_and_factorize(3_i32, 2.0_dp, d1, d2, RDM_ORDER_CHEMIST, .true., 1.0e-12_dp, 0.0_dp, fac, err)
    call assert_true(err%is_ok(), "2-RDM factorize succeeded")

    w_exact = 0.0_dp
    do k = 1_i32, fac%rank
      p_vec = 0.0_dp
      do ii = 1_i32, fac%n_pair
        p = fac%pair_p(ii); q_i = fac%pair_q(ii)
        p_vec = p_vec + fac%vecs(ii, k) * mo(:, p) * mo(:, q_i)
      end do
      call compute_direct_coulomb_matrix(quad, p_vec, p_vec, basin_ids, 2_i32, j_tmp, err, kern_in=kern)
      w_exact = w_exact + fac%lambda(k) * j_tmp
    end do

    w_isdf = 0.0_dp
    call compute_rdm2_isdf(quad, 3_i32, mo, d2_xc, 6.0_dp, basin_ids, 2_i32, w_isdf, err, &
                           backend=COULOMB_BACKEND_DIRECT, kern_in=kern)
    call assert_true(err%is_ok(), "ISDF 2-RDM succeeded")
    call assert_close(w_isdf(1, 1), w_exact(1, 1), 1.0e-5_dp, "ISDF 2-RDM W_11 matches exact")
    call assert_close(w_isdf(1, 2), w_exact(1, 2), 1.0e-5_dp, "ISDF 2-RDM W_12 matches exact")
    call assert_close(w_isdf(2, 2), w_exact(2, 2), 1.0e-5_dp, "ISDF 2-RDM W_22 matches exact")

    deallocate(mo, d2_xc, p_vec)
  end subroutine test_isdf_exchange_and_rdm2

end program test_fast_electrostatics
