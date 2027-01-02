module librsbint_ewald_coulomb
  use librsbint_kinds,       only: dp, i32, i64
  use librsbint_constants,   only: PI, TWO_PI, FOUR_PI, SQRT_PI
  use librsbint_errors,      only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_utils,       only: dsyrk, dgemm, zherk, build_point_slot_map
  use librsbint_lattice,     only: lattice_t, lattice_cart_to_frac, lattice_mic_vec, &
                                   lattice_shell_translations, lattice_g_vectors
  use librsbint_cell,        only: CELL_KIND_BETA_SPHERE
  use librsbint_beta_sphere, only: beta_coulomb_kernel_t, beta_coulomb_kernel_init, &
                                   beta_tier_from_npts, beta_sphere_self_coulomb_cont
  use librsbint_adaptive,    only: quadrature_t
  use librsbint_omp_utils,   only: omp_max_threads_safe, omp_thread_num_safe
  use librsbint_mpi_context, only: mpi_context_t, mpi_allreduce_sum_1d_dp, &
                                   mpi_allreduce_sum_2d_dp, mpi_allreduce_sum_2d_z
  implicit none
  private

  real(dp), parameter :: EWALD_SR_SIGMA = 4.6_dp  ! erfc(4.6) ~ 7.7e-11
  real(dp), parameter :: EWALD_LR_SIGMA = 4.6_dp  ! exp(-4.6^2) ~ 6.4e-10
  real(dp), parameter :: DIST_ZERO_EPS  = 1.0e-13_dp

  public :: choose_ewald_eta
  public :: compute_ewald_coulomb_and_ven
  public :: compute_ewald_q_matrix_z

contains

  ! Optimal O(N_q^{3/2}) Ewald splitting parameter balancing SR (O(N_q^2 / eta^3)) and LR (O(N_q * eta^3)).
  pure real(dp) function choose_ewald_eta(lat, nq_opt) result(eta)
    type(lattice_t), intent(in) :: lat
    integer(i64),    intent(in), optional :: nq_opt
    real(dp) :: nq_r, vol_eff
    nq_r = 4096.0_dp
    if (present(nq_opt)) nq_r = max(256.0_dp, real(nq_opt, dp))
    vol_eff = max(lat%volume, 1.0_dp)
    if (lat%pbc_dim == 3_i32) then
      eta = 1.45_dp * (nq_r / (vol_eff * vol_eff))**(1.0_dp / 6.0_dp)
      eta = min(2.1_dp, max(0.75_dp, eta))
    else if (lat%pbc_dim == 2_i32) then
      eta = 1.15_dp * (nq_r / (vol_eff * vol_eff))**(1.0_dp / 6.0_dp)
      eta = min(1.55_dp, max(0.65_dp, eta))
    else
      eta = 0.8_dp
    end if
  end function choose_ewald_eta

  pure real(dp) function max_periodic_h_perp(lat) result(hmax)
    type(lattice_t), intent(in) :: lat
    integer(i32) :: k
    hmax = 0.0_dp
    do k = 1_i32, 3_i32
      if (lat%pbc(k) .and. lat%h_perp(k) > hmax) hmax = lat%h_perp(k)
    end do
  end function max_periodic_h_perp

  ! Analytic integral int_{|r|<R} erfc(eta*r)/r dr = (2*pi/eta^2)*[(eta^2 R^2 - 0.5)*erfc(eta R)
  ! + 0.5 - (eta R / sqrt(pi))*exp(-eta^2 R^2)].
  pure real(dp) function erfc_self_ball_avg(v_elem, eta) result(val)
    real(dp), intent(in) :: v_elem, eta
    real(dp) :: r_eq, er, er2, ig
    if (v_elem <= 1.0e-30_dp) then
      val = 0.0_dp; return
    end if
    r_eq = (0.75_dp * v_elem / PI)**(1.0_dp / 3.0_dp)
    er   = eta * r_eq
    er2  = er * er
    if (er < 1.0e-4_dp) then
      ! Small-er Taylor: int erfc(eta r)/r dr = 2*pi*R^2 - (4*sqrt(pi)/3)*eta*R^3 + ...
      ig = TWO_PI * r_eq * r_eq * (1.0_dp - (2.0_dp / (3.0_dp * SQRT_PI)) * er)
    else
      ig = (TWO_PI / (eta * eta)) * ((er2 - 0.5_dp) * erfc(er) + 0.5_dp - (er / SQRT_PI) * exp(-er2))
    end if
    val = ig / v_elem
  end function erfc_self_ball_avg

  ! Smooth (C^infinity) erf(eta*r)/r kernel (limit 2*eta/sqrt(pi) at r=0)
  pure real(dp) function erf_over_r(r, eta) result(val)
    real(dp), intent(in) :: r, eta
    if (r < 1.0e-7_dp) then
      val = (2.0_dp * eta / SQRT_PI) * (1.0_dp - (eta * r)**2 / 3.0_dp)
    else
      val = erf(eta * r) / r
    end if
  end function erf_over_r

  ! Precompute 1D separable phase tables exp(-i * 2*pi * m * s) for m = -mmax..mmax using pure mults!
  pure subroutine build_1d_phase_table(s_val, mmax, c_tab, s_tab)
    real(dp),     intent(in)  :: s_val
    integer(i32), intent(in)  :: mmax
    real(dp),     intent(out) :: c_tab(-mmax:mmax), s_tab(-mmax:mmax)
    real(dp) :: th, c1, s1, cp, sp
    integer(i32) :: m

    c_tab(0) = 1.0_dp; s_tab(0) = 0.0_dp
    if (mmax <= 0_i32) return
    th = -TWO_PI * s_val
    c1 = cos(th); s1 = sin(th)
    cp = 1.0_dp;  sp = 0.0_dp
    do m = 1_i32, mmax
      c_tab(m)  = cp * c1 - sp * s1
      s_tab(m)  = cp * s1 + sp * c1
      cp        = c_tab(m)
      sp        = s_tab(m)
      c_tab(-m) =  cp
      s_tab(-m) = -sp
    end do
  end subroutine build_1d_phase_table

  ! Compute bounding sphere (center, radius) for each quadrature cell in Cartesian space.
  subroutine compute_cell_spheres(quad, c_ctr, c_rad)
    type(quadrature_t), intent(in)  :: quad
    real(dp),           intent(out) :: c_ctr(3, quad%ncells), c_rad(quad%ncells)
    integer(i32) :: ic, npts_c
    integer(i64) :: q0, q1, q
    real(dp) :: ctr(3), r2, rmax2, dr(3)

    !$omp parallel do default(none) shared(quad, c_ctr, c_rad) private(ic, q0, q1, npts_c, ctr, q, dr, r2, rmax2)
    do ic = 1_i32, quad%ncells
      q0 = quad%cell_offsets(ic); q1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      npts_c = int(q1 - q0 + 1_i64, i32)
      if (npts_c <= 0_i32) then
        c_ctr(:, ic) = 0.0_dp; c_rad(ic) = 0.0_dp; cycle
      end if
      if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
        c_ctr(:, ic) = 0.5_dp * (quad%cells(ic)%xmin + quad%cells(ic)%xmax)
        c_rad(ic)    = 0.5_dp * quad%cells(ic)%side
      else
        ctr = 0.0_dp
        do q = q0, q1
          ctr = ctr + quad%x(:, q)
        end do
        ctr = ctr / real(npts_c, dp)
        rmax2 = 0.0_dp
        do q = q0, q1
          dr = quad%x(:, q) - ctr
          r2 = dot_product(dr, dr)
          if (r2 > rmax2) rmax2 = r2
        end do
        c_ctr(:, ic) = ctr
        c_rad(ic)    = sqrt(rmax2)
      end if
    end do
    !$omp end parallel do
  end subroutine compute_cell_spheres

  ! Unified 3D Periodic Ewald & 2D Slab Truncated Ewald classical electrostatics solver:
  !   - J_AB^PBC     : total periodic Hartree matrix (raw ordered, E_H = 0.5 * sum J_AB)
  !   - V_en^PBC(A,K): total periodic electron-nuclear matrix (E_en = sum V_en(A,K))
  !   - J_self_bare(A): optional bare T=0 intra-basin self-Coulomb J_AA^self (for periodic IQA E_self^A)
  !   - V_en_self(A,K): optional bare T=0 electron-nuclear attraction (for periodic IQA E_self^A)
  ! Hybrid MPI + OpenMP + BLAS-3 DSYRK/DGEMM parallel!
  subroutine compute_ewald_coulomb_and_ven(quad, rho_tot, natom, nuc_charges, nuc_coords, &
                                           basin_ids, nb, j_pbc, v_en_pbc, err, &
                                           eta_in, mpi_ctx, slot_of_pt_in, &
                                           j_self_bare, v_en_self)
    type(quadrature_t),  intent(in)    :: quad
    real(dp),            intent(in)    :: rho_tot(quad%nq)
    integer(i32),        intent(in)    :: natom, nb
    real(dp),            intent(in)    :: nuc_charges(natom), nuc_coords(3, natom)
    integer(i64),        intent(in)    :: basin_ids(:)
    real(dp),            intent(out)   :: j_pbc(nb, nb), v_en_pbc(nb, natom)
    type(error_t),       intent(inout) :: err
    real(dp),            intent(in),  optional :: eta_in
    type(mpi_context_t), intent(in),  optional :: mpi_ctx
    integer(i32),        intent(in),  optional :: slot_of_pt_in(:)
    real(dp),            intent(out), optional :: j_self_bare(nb), v_en_self(nb, natom)

    type(lattice_t) :: lat
    real(dp) :: eta, r_cut, g_cut, bg_const, area_2d, r_c_2d, lz_pad, v_pad, z_unit(3)
    real(dp) :: zmin, zmax, g_fac, gr, wq_r, dist, r_ij, v_e, self_k, k_sr, e_sm
    real(dp) :: dr(3), dvec(3), d_ctr(3), s_q(3), f_a, f_b, e_pair, e_bare
    integer(i32) :: p1, p2, o3, k, ic, jc, it, ig, n_t, n_g, gmax(3), rank, nprocs, nt, tid
    integer(i32) :: sa, sb, a, b, npts_c, npts_j, tier_i, istat, m_z, gx, gy, gz, g_zmax
    integer(i64) :: q0, q1, p0, p1_i, q, p
    logical :: is_2d, is_touch, do_self_bare, do_ven_self
    integer(i32), allocatable :: slot_of_pt(:), t_int(:,:), g_int(:,:)
    real(dp),     allocatable :: t_cart(:,:), g_cart(:,:), g2(:), g_wt(:), pops(:)
    real(dp),     allocatable :: rho_re(:,:), rho_im(:,:), rho_re_tl(:,:,:), rho_im_tl(:,:,:)
    real(dp),     allocatable :: nuc_re(:,:), nuc_im(:,:), c_ctr(:,:), c_rad(:), q_cell(:,:)
    real(dp),     allocatable :: j_sr_tl(:,:,:), ven_sr_tl(:,:,:), j_bare_tl(:,:), ven_bare_tl(:,:,:)
    real(dp),     allocatable :: c_tx(:), s_tx(:), c_ty(:), s_ty(:), c_tz(:), s_tz(:)
    real(dp),     allocatable :: v_c(:)
    type(beta_coulomb_kernel_t) :: bkern(3)
    logical :: bkern_ready(3)

    j_pbc    = 0.0_dp
    v_en_pbc = 0.0_dp
    do_self_bare = present(j_self_bare)
    do_ven_self  = present(v_en_self)
    if (do_self_bare) j_self_bare = 0.0_dp
    if (do_ven_self)  v_en_self   = 0.0_dp

    lat = quad%lattice
    if (.not. lat%is_periodic .or. (lat%pbc_dim /= 3_i32 .and. lat%pbc_dim /= 2_i32)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Ewald Coulomb requires 2D slab or 3D periodic quadrature")
      return
    end if
    if (nb <= 0_i32 .or. quad%nq <= 0_i64) then
      call err%clear(); return
    end if

    is_2d = (lat%pbc_dim == 2_i32)
    eta   = choose_ewald_eta(lat, quad%nq); if (present(eta_in)) eta = max(0.1_dp, eta_in)
    r_cut = EWALD_SR_SIGMA / eta
    g_cut = 2.0_dp * EWALD_LR_SIGMA * eta

    rank = 0_i32; nprocs = 1_i32
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank = mpi_ctx%rank; nprocs = mpi_ctx%nprocs
      end if
    end if
    nt = max(1_i32, omp_max_threads_safe())

    allocate(slot_of_pt(quad%nq), pops(nb), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate Ewald slot/pop arrays")
      return
    end if
    if (present(slot_of_pt_in)) then
      slot_of_pt = slot_of_pt_in(1:quad%nq)
    else
      call build_point_slot_map(quad%nq, quad%basin_id, quad%status, nb, basin_ids, slot_of_pt)
    end if

    pops = 0.0_dp
    do q = 1_i64, quad%nq
      sa = slot_of_pt(q)
      if (sa > 0_i32 .and. sa <= nb) pops(sa) = pops(sa) + quad%w(q) * rho_tot(q)
    end do

    ! =========================================================================
    ! 1. RECIPROCAL SPACE (LR): 3D Ewald OR Exact 2D Ismail-Beigi/Rozzi Truncated
    ! =========================================================================
    if (.not. is_2d) then
      call lattice_g_vectors(lat, g_cut, n_g, g_int, g_cart, g2, err, half_space=.true.)
      if (.not. err%is_ok()) then; deallocate(slot_of_pt, pops); return; end if
      allocate(g_wt(max(1_i32, n_g)))
      do ig = 1_i32, n_g
        ! Factor 8*pi/V = 2 * (4*pi/V) for half-space G > 0 conjugate symmetry
        g_wt(ig) = (8.0_dp * PI / lat%volume) * exp(-0.25_dp * g2(ig) / (eta * eta)) / g2(ig)
      end do
      bg_const = -PI / (eta * eta * lat%volume)
      gmax(1) = maxval(abs(g_int(1, 1:max(1_i32, n_g))))
      gmax(2) = maxval(abs(g_int(2, 1:max(1_i32, n_g))))
      gmax(3) = maxval(abs(g_int(3, 1:max(1_i32, n_g))))
      z_unit  = [0.0_dp, 0.0_dp, 1.0_dp]; lz_pad = 1.0_dp; o3 = 3_i32
    else
      ! 2D Slab: periodic axes (p1, p2), open normal axis o3
      p1 = 0_i32; p2 = 0_i32; o3 = 0_i32
      do k = 1_i32, 3_i32
        if (lat%pbc(k)) then
          if (p1 == 0_i32) then
            p1 = k
          else
            p2 = k
          end if
        else
          o3 = k
        end if
      end do
      z_unit(1) = lat%a(2,p1)*lat%a(3,p2) - lat%a(3,p1)*lat%a(2,p2)
      z_unit(2) = lat%a(3,p1)*lat%a(1,p2) - lat%a(1,p1)*lat%a(3,p2)
      z_unit(3) = lat%a(1,p1)*lat%a(2,p2) - lat%a(2,p1)*lat%a(1,p2)
      area_2d   = sqrt(dot_product(z_unit, z_unit))
      z_unit    = z_unit / area_2d

      zmin = huge(1.0_dp); zmax = -huge(1.0_dp)
      do q = 1_i64, quad%nq
        gr = dot_product(quad%x(:, q), z_unit)
        if (gr < zmin) zmin = gr
        if (gr > zmax) zmax = gr
      end do
      do k = 1_i32, natom
        gr = dot_product(nuc_coords(:, k), z_unit)
        if (gr < zmin) zmin = gr
        if (gr > zmax) zmax = gr
      end do
      r_c_2d = max((zmax - zmin) + r_cut, 1.0_dp)
      lz_pad = 2.0_dp * r_c_2d
      v_pad  = area_2d * lz_pad
      bg_const = -(PI * r_c_2d / area_2d + PI / (eta * eta * v_pad))

      ! Enumerate half-space (G_par, G_z) with G_z = 2*pi*m_z / lz_pad
      block
        integer(i32) :: ng2d, ig2, cap_g, cnt_g
        integer(i32), allocatable :: g2d_int(:,:)
        real(dp),     allocatable :: g2d_cart(:,:), g2d_2(:)
        real(dp) :: gp, gz_v, gtot2, v2d
        call lattice_g_vectors(lat, g_cut, ng2d, g2d_int, g2d_cart, g2d_2, err, &
                               half_space=.false., include_zero=.true.)
        if (.not. err%is_ok()) then; deallocate(slot_of_pt, pops); return; end if
        g_zmax = ceiling(g_cut * lz_pad / TWO_PI) + 1_i32
        cap_g  = max(1_i32, ng2d * (2_i32 * g_zmax + 1_i32))
        allocate(g_int(3, cap_g), g_cart(3, cap_g), g2(cap_g), g_wt(cap_g))
        cnt_g = 0_i32
        do ig2 = 1_i32, ng2d
          gp = sqrt(g2d_2(ig2))
          do m_z = -g_zmax, g_zmax
            if (ig2 == 1_i32 .and. m_z == 0_i32 .and. g2d_2(ig2) < 1.0e-20_dp) cycle
            ! Half-space canonical filter (G > 0)
            if (m_z < 0_i32) cycle
            if (m_z == 0_i32) then
              if (g2d_int(p2, ig2) < 0_i32) cycle
              if (g2d_int(p2, ig2) == 0_i32 .and. g2d_int(p1, ig2) <= 0_i32) cycle
            end if
            gz_v  = TWO_PI * real(m_z, dp) / lz_pad
            gtot2 = g2d_2(ig2) + gz_v * gz_v
            if (gtot2 > g_cut * g_cut .or. gtot2 < 1.0e-20_dp) cycle
            if (gp < 1.0e-12_dp) then
              v2d = (FOUR_PI / gtot2) * (1.0_dp - real(merge(1_i32, -1_i32, mod(abs(m_z), 2_i32) == 0_i32), dp))
            else
              v2d = (FOUR_PI / gtot2) * (1.0_dp - real(merge(1_i32, -1_i32, mod(abs(m_z), 2_i32) == 0_i32), dp) * &
                                         exp(-gp * r_c_2d))
            end if
            cnt_g = cnt_g + 1_i32
            g_int(p1, cnt_g) = g2d_int(p1, ig2)
            g_int(p2, cnt_g) = g2d_int(p2, ig2)
            g_int(o3, cnt_g) = m_z
            g_cart(:, cnt_g) = g2d_cart(:, ig2) + gz_v * z_unit
            g2(cnt_g)        = gtot2
            g_wt(cnt_g)      = (2.0_dp / v_pad) * v2d * exp(-0.25_dp * gtot2 / (eta * eta))
          end do
        end do
        n_g = cnt_g
        deallocate(g2d_int, g2d_cart, g2d_2)
        gmax(1) = maxval(abs(g_int(1, 1:max(1_i32, n_g))))
        gmax(2) = maxval(abs(g_int(2, 1:max(1_i32, n_g))))
        gmax(3) = maxval(abs(g_int(3, 1:max(1_i32, n_g))))
      end block
    end if

    ! Accumulate basin Fourier transforms rho_hat(A, G) via separable 1D phase recurrence (MPI+OpenMP)
    allocate(rho_re(nb, max(1_i32, n_g)), rho_im(nb, max(1_i32, n_g)), &
             rho_re_tl(nb, max(1_i32, n_g), nt), rho_im_tl(nb, max(1_i32, n_g), nt), stat=istat)
    if (istat /= 0) then
      deallocate(slot_of_pt, pops, g_int, g_cart, g2, g_wt)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate Ewald Fourier transform workspace")
      return
    end if
    rho_re = 0.0_dp; rho_im = 0.0_dp
    rho_re_tl = 0.0_dp; rho_im_tl = 0.0_dp

    if (n_g > 0_i32) then
      !$omp parallel default(none) &
      !$omp shared(quad, rho_tot, slot_of_pt, nb, lat, is_2d, o3, z_unit, lz_pad, n_g, g_int, gmax, &
      !$omp        rank, nprocs, rho_re_tl, rho_im_tl) &
      !$omp private(tid, ic, q0, q1, q, sa, wq_r, s_q, c_tx, s_tx, c_ty, s_ty, c_tz, s_tz, &
      !$omp         ig, gx, gy, gz, f_a, f_b)
      tid = omp_thread_num_safe() + 1_i32
      allocate(c_tx(-gmax(1):gmax(1)), s_tx(-gmax(1):gmax(1)), &
               c_ty(-gmax(2):gmax(2)), s_ty(-gmax(2):gmax(2)), &
               c_tz(-gmax(3):gmax(3)), s_tz(-gmax(3):gmax(3)))

      !$omp do schedule(dynamic, 4)
      do ic = rank + 1_i32, quad%ncells, nprocs
        q0 = quad%cell_offsets(ic); q1 = quad%cell_offsets(ic + 1_i32) - 1_i64
        do q = q0, q1
          sa = slot_of_pt(q)
          if (sa <= 0_i32 .or. sa > nb) cycle
          wq_r = quad%w(q) * rho_tot(q)
          if (abs(wq_r) <= 1.0e-30_dp) cycle

          s_q = lattice_cart_to_frac(lat, quad%x(:, q))
          if (is_2d) s_q(o3) = dot_product(quad%x(:, q), z_unit) / lz_pad

          call build_1d_phase_table(s_q(1), gmax(1), c_tx, s_tx)
          call build_1d_phase_table(s_q(2), gmax(2), c_ty, s_ty)
          call build_1d_phase_table(s_q(3), gmax(3), c_tz, s_tz)

          do ig = 1_i32, n_g
            gx = g_int(1, ig); gy = g_int(2, ig); gz = g_int(3, ig)
            ! Re/Im of exp(-i 2pi (gx sx + gy sy + gz sz)) = (cx+i sx)(cy+i sy)(cz+i sz)
            f_a = c_tx(gx) * c_ty(gy) - s_tx(gx) * s_ty(gy)
            f_b = c_tx(gx) * s_ty(gy) + s_tx(gx) * c_ty(gy)
            rho_re_tl(sa, ig, tid) = rho_re_tl(sa, ig, tid) + wq_r * (f_a * c_tz(gz) - f_b * s_tz(gz))
            rho_im_tl(sa, ig, tid) = rho_im_tl(sa, ig, tid) + wq_r * (f_a * s_tz(gz) + f_b * c_tz(gz))
          end do
        end do
      end do
      !$omp end do

      deallocate(c_tx, s_tx, c_ty, s_ty, c_tz, s_tz)
      !$omp end parallel

      do tid = 1_i32, nt
        rho_re = rho_re + rho_re_tl(:, :, tid)
        rho_im = rho_im + rho_im_tl(:, :, tid)
      end do
      deallocate(rho_re_tl, rho_im_tl)

      if (present(mpi_ctx)) then
        call mpi_allreduce_sum_2d_dp(mpi_ctx, rho_re, err); if (.not. err%is_ok()) return
        call mpi_allreduce_sum_2d_dp(mpi_ctx, rho_im, err); if (.not. err%is_ok()) return
      end if

      ! Scale by sqrt(g_wt) and compute ENTIRE J_LR in ONE BLAS-3 DSYRK (and V_en_LR in ONE DGEMM!)
      allocate(nuc_re(natom, n_g), nuc_im(natom, n_g))
      do ig = 1_i32, n_g
        g_fac = sqrt(max(0.0_dp, g_wt(ig)))
        if (g_wt(ig) >= 0.0_dp) then
          rho_re(:, ig) = rho_re(:, ig) * g_fac
          rho_im(:, ig) = rho_im(:, ig) * g_fac
          do k = 1_i32, natom
            gr = dot_product(g_cart(:, ig), nuc_coords(:, k))
            nuc_re(k, ig) = -nuc_charges(k) * g_fac * cos(gr)
            nuc_im(k, ig) =  nuc_charges(k) * g_fac * sin(gr)
          end do
        else
          ! Signed weight guard (unused for positive v2d, safe fallback)
          rho_re(:, ig) = 0.0_dp; rho_im(:, ig) = 0.0_dp
          nuc_re(:, ig) = 0.0_dp; nuc_im(:, ig) = 0.0_dp
        end if
      end do

      call dsyrk('U', 'N', int(nb), int(n_g), 1.0_dp, rho_re, int(nb), 0.0_dp, j_pbc, int(nb))
      call dsyrk('U', 'N', int(nb), int(n_g), 1.0_dp, rho_im, int(nb), 1.0_dp, j_pbc, int(nb))
      do b = 1_i32, nb
        do a = b + 1_i32, nb
          j_pbc(a, b) = j_pbc(b, a)
        end do
      end do

      ! V_en_LR(A, K) = sum_G -Z_K w_G Re[rho_hat_A(G) * exp(+i G.R_K)]
      !               = sum_G (-Z_K w_G cos(G.R_K))*rho_re + (+Z_K w_G sin(G.R_K))*rho_im
      call dgemm('N', 'T', int(nb), int(natom), int(n_g), 1.0_dp, rho_re, int(nb), &
                 nuc_re, int(natom), 0.0_dp, v_en_pbc, int(nb))
      call dgemm('N', 'T', int(nb), int(natom), int(n_g), 1.0_dp, rho_im, int(nb), &
                 nuc_im, int(natom), 1.0_dp, v_en_pbc, int(nb))
      deallocate(nuc_re, nuc_im)
    else
      deallocate(rho_re_tl, rho_im_tl)
    end if
    deallocate(rho_re, rho_im, g_int, g_cart, g2, g_wt)

    ! Add exact G=0 neutralizing background terms (cancel identically for neutral cell!)
    do b = 1_i32, nb
      do a = 1_i32, nb
        j_pbc(a, b) = j_pbc(a, b) + bg_const * pops(a) * pops(b)
      end do
      do k = 1_i32, natom
        v_en_pbc(b, k) = v_en_pbc(b, k) - bg_const * pops(b) * nuc_charges(k)
      end do
    end do

    ! =========================================================================
    ! 2. REAL SPACE (SR): Periodic MIC Neighbor Cells + Exact Singularity Split
    ! =========================================================================
    call lattice_shell_translations(lat, r_cut + 2.0_dp * max_periodic_h_perp(lat), n_t, t_int, t_cart, err)
    if (.not. err%is_ok()) then; deallocate(slot_of_pt, pops); return; end if

    allocate(c_ctr(3, quad%ncells), c_rad(quad%ncells), q_cell(nb, quad%ncells))
    call compute_cell_spheres(quad, c_ctr, c_rad)
    q_cell = 0.0_dp
    if (do_self_bare) then
      !$omp parallel do default(none) shared(quad, rho_tot, slot_of_pt, nb, q_cell) &
      !$omp private(ic, q0, q1, q, sa) schedule(static)
      do ic = 1_i32, quad%ncells
        q0 = quad%cell_offsets(ic); q1 = quad%cell_offsets(ic + 1_i32) - 1_i64
        do q = q0, q1
          sa = slot_of_pt(q)
          if (sa > 0_i32 .and. sa <= nb) q_cell(sa, ic) = q_cell(sa, ic) + quad%w(q) * rho_tot(q)
        end do
      end do
      !$omp end parallel do
    end if

    bkern_ready = .false.
    do ic = 1_i32, quad%ncells
      if (quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
        npts_c = int(quad%cell_offsets(ic + 1_i32) - quad%cell_offsets(ic), i32)
        tier_i = beta_tier_from_npts(npts_c)
        if (tier_i >= 1_i32 .and. tier_i <= 3_i32) then
          if (.not. bkern_ready(tier_i)) then
            call beta_coulomb_kernel_init(bkern(tier_i), tier_in=tier_i)
            bkern_ready(tier_i) = .true.
          end if
        end if
      end if
    end do

    allocate(j_sr_tl(nb, nb, nt), ven_sr_tl(nb, natom, nt), &
             j_bare_tl(nb, nt), ven_bare_tl(nb, natom, nt))
    j_sr_tl = 0.0_dp; ven_sr_tl = 0.0_dp
    j_bare_tl = 0.0_dp; ven_bare_tl = 0.0_dp

    ! 2a. Real-space Electron-Nuclear V_en_SR(A, K)
    !$omp parallel default(none) &
    !$omp shared(quad, rho_tot, slot_of_pt, nb, natom, nuc_charges, nuc_coords, lat, &
    !$omp        n_t, t_cart, r_cut, eta, rank, nprocs, ven_sr_tl, ven_bare_tl, do_ven_self) &
    !$omp private(tid, ic, q0, q1, q, sa, wq_r, k, dr, it, dvec, dist)
    tid = omp_thread_num_safe() + 1_i32
    !$omp do schedule(dynamic, 4)
    do ic = rank + 1_i32, quad%ncells, nprocs
      q0 = quad%cell_offsets(ic); q1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      do q = q0, q1
        sa = slot_of_pt(q)
        if (sa <= 0_i32 .or. sa > nb) cycle
        wq_r = quad%w(q) * rho_tot(q)
        if (abs(wq_r) <= 1.0e-30_dp) cycle
        do k = 1_i32, natom
          if (nuc_charges(k) <= 0.0_dp) cycle
          call lattice_mic_vec(lat, nuc_coords(:, k), quad%x(:, q), dr)
          if (do_ven_self) then
            dist = sqrt(dot_product(dr, dr))
            if (dist > DIST_ZERO_EPS) then
              ven_bare_tl(sa, k, tid) = ven_bare_tl(sa, k, tid) - nuc_charges(k) * wq_r / dist
            end if
          end if
          do it = 1_i32, n_t
            dvec = dr + t_cart(:, it)
            dist = sqrt(dvec(1)*dvec(1) + dvec(2)*dvec(2) + dvec(3)*dvec(3))
            if (dist > DIST_ZERO_EPS .and. dist <= r_cut) then
              ven_sr_tl(sa, k, tid) = ven_sr_tl(sa, k, tid) - &
                nuc_charges(k) * wq_r * erfc(eta * dist) / dist
            end if
          end do
        end do
      end do
    end do
    !$omp end do
    !$omp end parallel

    ! 2b. Real-space Electron-Electron J_SR(A, B) over periodic cell pairs (ic <= jc)
    !$omp parallel default(none) &
    !$omp shared(quad, rho_tot, slot_of_pt, nb, lat, n_t, t_cart, r_cut, eta, c_ctr, c_rad, q_cell, &
    !$omp        bkern, bkern_ready, rank, nprocs, j_sr_tl, j_bare_tl, do_self_bare) &
    !$omp private(tid, ic, jc, it, q0, q1, p0, p1_i, npts_c, npts_j, d_ctr, dvec, dist, &
    !$omp         is_touch, q, p, sa, sb, f_a, f_b, r_ij, v_e, self_k, k_sr, e_sm, e_pair, e_bare, &
    !$omp         tier_i, v_c)
    tid = omp_thread_num_safe() + 1_i32
    !$omp do schedule(dynamic, 1)
    do ic = rank + 1_i32, quad%ncells, nprocs
      q0     = quad%cell_offsets(ic)
      q1     = quad%cell_offsets(ic + 1_i32) - 1_i64
      npts_c = int(q1 - q0 + 1_i64, i32)
      if (npts_c <= 0_i32) cycle

      do jc = ic, quad%ncells
        p0     = quad%cell_offsets(jc)
        p1_i   = quad%cell_offsets(jc + 1_i32) - 1_i64
        npts_j = int(p1_i - p0 + 1_i64, i32)
        if (npts_j <= 0_i32) cycle

        call lattice_mic_vec(lat, c_ctr(:, ic), c_ctr(:, jc), d_ctr)
        block
          real(dp) :: t_mic_cell(3), t_tot(3), dx, dy, dz
          t_mic_cell = d_ctr - (c_ctr(:, jc) - c_ctr(:, ic))
          do it = 1_i32, n_t
            t_tot = t_mic_cell + t_cart(:, it)
            dvec  = (c_ctr(:, jc) - c_ctr(:, ic)) + t_tot
            dist  = sqrt(dvec(1)*dvec(1) + dvec(2)*dvec(2) + dvec(3)*dvec(3))
            if (dist - c_rad(ic) - c_rad(jc) > r_cut) then
              ! Distant same-basin bare contribution for j_self_bare (T=0 MIC only):
              ! O(1) cell-level monopole-monopole when well-separated (dist > 4*(r_i + r_j))
              if (do_self_bare .and. it == 1_i32 .and. ic /= jc .and. dist > DIST_ZERO_EPS) then
                if (dist > 4.0_dp * (c_rad(ic) + c_rad(jc))) then
                  do sa = 1_i32, nb
                    if (abs(q_cell(sa, ic)) > 1.0e-30_dp .and. abs(q_cell(sa, jc)) > 1.0e-30_dp) then
                      j_bare_tl(sa, tid) = j_bare_tl(sa, tid) + 2.0_dp * q_cell(sa, ic) * q_cell(sa, jc) / dist
                    end if
                  end do
                else
                  do q = q0, q1
                    sa = slot_of_pt(q)
                    if (sa <= 0_i32 .or. sa > nb) cycle
                    f_a = quad%w(q) * rho_tot(q)
                    if (abs(f_a) <= 1.0e-30_dp) cycle
                    do p = p0, p1_i
                      if (slot_of_pt(p) /= sa) cycle
                      dx = quad%x(1, p) - quad%x(1, q) + t_tot(1)
                      dy = quad%x(2, p) - quad%x(2, q) + t_tot(2)
                      dz = quad%x(3, p) - quad%x(3, q) + t_tot(3)
                      r_ij = sqrt(dx*dx + dy*dy + dz*dz)
                      if (r_ij > DIST_ZERO_EPS) then
                        j_bare_tl(sa, tid) = j_bare_tl(sa, tid) + 2.0_dp * f_a * (quad%w(p) * rho_tot(p)) / r_ij
                      end if
                    end do
                  end do
                end if
              end if
              cycle
            end if

            ! Exact self-cell beta-sphere (ic == jc, T == 0)
            if (ic == jc .and. it == 1_i32 .and. quad%cells(ic)%cell_kind == CELL_KIND_BETA_SPHERE) then
              tier_i = beta_tier_from_npts(npts_c)
              sa     = slot_of_pt(q0)
              if (tier_i >= 1_i32 .and. tier_i <= 3_i32 .and. sa > 0_i32 .and. sa <= nb) then
                allocate(v_c(npts_c))
                v_c = rho_tot(q0:q1) * quad%pou_w(q0:q1)
                e_bare = beta_sphere_self_coulomb_cont(bkern(tier_i), 0.5_dp * quad%cells(ic)%side, &
                                                       v_c, v_c)
                if (do_self_bare) j_bare_tl(sa, tid) = j_bare_tl(sa, tid) + e_bare
                e_sm = 0.0_dp
                do q = q0, q1
                  f_a = quad%w(q) * rho_tot(q)
                  do p = q0, q1
                    dx = quad%x(1, p) - quad%x(1, q)
                    dy = quad%x(2, p) - quad%x(2, q)
                    dz = quad%x(3, p) - quad%x(3, q)
                    r_ij = sqrt(dx*dx + dy*dy + dz*dz)
                    e_sm = e_sm + f_a * (quad%w(p) * rho_tot(p)) * erf_over_r(r_ij, eta)
                  end do
                end do
                j_sr_tl(sa, sa, tid) = j_sr_tl(sa, sa, tid) + (e_bare - e_sm)
                deallocate(v_c)
                cycle
              end if
            end if

            ! General SR cell pair (ic, jc, T): exact erfc(eta*r)/r + analytic diagonal self-ball
            is_touch = (ic == jc .and. it == 1_i32)
            do q = q0, q1
              sa = slot_of_pt(q)
              if (sa <= 0_i32 .or. sa > nb) cycle
              f_a = quad%w(q) * rho_tot(q)
              if (abs(f_a) <= 1.0e-30_dp) cycle

              if (is_touch) then
                v_e    = quad%w(q) / max(quad%pou_w(q), 1.0e-12_dp)
                self_k = erfc_self_ball_avg(v_e, eta)
                j_sr_tl(sa, sa, tid) = j_sr_tl(sa, sa, tid) + f_a * f_a * self_k
                if (do_self_bare) then
                  j_bare_tl(sa, tid) = j_bare_tl(sa, tid) + f_a * f_a * &
                    (TWO_PI * ((0.75_dp * v_e / PI)**(2.0_dp / 3.0_dp)) / v_e)
                end if
                do p = q + 1_i64, q1
                  sb = slot_of_pt(p)
                  if (sb <= 0_i32 .or. sb > nb) cycle
                  f_b = quad%w(p) * rho_tot(p)
                  if (abs(f_b) <= 1.0e-30_dp) cycle
                  dx = quad%x(1, p) - quad%x(1, q)
                  dy = quad%x(2, p) - quad%x(2, q)
                  dz = quad%x(3, p) - quad%x(3, q)
                  r_ij = sqrt(dx*dx + dy*dy + dz*dz)
                  if (r_ij > DIST_ZERO_EPS .and. r_ij <= r_cut) then
                    e_pair = f_a * f_b * erfc(eta * r_ij) / r_ij
                    j_sr_tl(sa, sb, tid) = j_sr_tl(sa, sb, tid) + e_pair
                    j_sr_tl(sb, sa, tid) = j_sr_tl(sb, sa, tid) + e_pair
                  end if
                  if (do_self_bare .and. sa == sb .and. r_ij > DIST_ZERO_EPS) then
                    j_bare_tl(sa, tid) = j_bare_tl(sa, tid) + 2.0_dp * f_a * f_b / r_ij
                  end if
                end do
              else
                do p = p0, p1_i
                  sb = slot_of_pt(p)
                  if (sb <= 0_i32 .or. sb > nb) cycle
                  f_b = quad%w(p) * rho_tot(p)
                  if (abs(f_b) <= 1.0e-30_dp) cycle
                  dx = quad%x(1, p) - quad%x(1, q) + t_tot(1)
                  dy = quad%x(2, p) - quad%x(2, q) + t_tot(2)
                  dz = quad%x(3, p) - quad%x(3, q) + t_tot(3)
                  r_ij = sqrt(dx*dx + dy*dy + dz*dz)
                  if (r_ij > DIST_ZERO_EPS .and. r_ij <= r_cut) then
                    k_sr = erfc(eta * r_ij) / r_ij
                    if (ic == jc) then
                      j_sr_tl(sa, sb, tid) = j_sr_tl(sa, sb, tid) + f_a * f_b * k_sr
                    else
                      e_pair = f_a * f_b * k_sr
                      j_sr_tl(sa, sb, tid) = j_sr_tl(sa, sb, tid) + e_pair
                      j_sr_tl(sb, sa, tid) = j_sr_tl(sb, sa, tid) + e_pair
                    end if
                  end if
                  if (do_self_bare .and. it == 1_i32 .and. ic /= jc .and. sa == sb .and. r_ij > DIST_ZERO_EPS) then
                    j_bare_tl(sa, tid) = j_bare_tl(sa, tid) + 2.0_dp * f_a * f_b / r_ij
                  end if
                end do
              end if
            end do
          end do
        end block
      end do
    end do
    !$omp end do
    !$omp end parallel

    ! Reduce thread-local and MPI SR accumulators into final outputs
    block
      real(dp), allocatable :: j_sr(:,:), ven_sr(:,:)
      allocate(j_sr(nb, nb), ven_sr(nb, natom))
      j_sr = 0.0_dp; ven_sr = 0.0_dp
      do tid = 1_i32, nt
        j_sr   = j_sr   + j_sr_tl(:, :, tid)
        ven_sr = ven_sr + ven_sr_tl(:, :, tid)
        if (do_self_bare) j_self_bare = j_self_bare + 0.5_dp * j_bare_tl(:, tid)
        if (do_ven_self)  v_en_self   = v_en_self   + ven_bare_tl(:, :, tid)
      end do
      if (present(mpi_ctx)) then
        call mpi_allreduce_sum_2d_dp(mpi_ctx, j_sr, err);   if (.not. err%is_ok()) return
        call mpi_allreduce_sum_2d_dp(mpi_ctx, ven_sr, err); if (.not. err%is_ok()) return
        if (do_self_bare) then
          call mpi_allreduce_sum_1d_dp(mpi_ctx, j_self_bare, err); if (.not. err%is_ok()) return
        end if
        if (do_ven_self) then
          call mpi_allreduce_sum_2d_dp(mpi_ctx, v_en_self, err); if (.not. err%is_ok()) return
        end if
      end if
      j_pbc    = j_pbc    + j_sr
      v_en_pbc = v_en_pbc + ven_sr
      deallocate(j_sr, ven_sr)
    end block

    deallocate(slot_of_pt, pops, t_int, t_cart, c_ctr, c_rad, q_cell, &
               j_sr_tl, ven_sr_tl, j_bare_tl, ven_bare_tl)
    call err%clear()
  end subroutine compute_ewald_coulomb_and_ven

  ! Complex q-shifted periodic Ewald matrix for Bloch pair-density modes rho_m(r) (m = 1..n_modes):
  !   M(A, B) = sum_{m=1}^{n_modes} w_m * Re[ int_A int_B rho_m^*(r1) rho_m(r2) G_PBC(r1-r2; q) dr1 dr2 ]
  ! Used directly by periodic HF/KS exchange & Bloch ISDF!
  subroutine compute_ewald_q_matrix_z(quad, q_vec, n_modes, modes_z, mode_wts, &
                                      basin_ids, nb, out_mat, err, eta_in, mpi_ctx, slot_of_pt_in)
    type(quadrature_t),  intent(in)    :: quad
    integer(i32),        intent(in)    :: n_modes, nb
    real(dp),            intent(in)    :: q_vec(3), mode_wts(n_modes)
    complex(dp),         intent(in)    :: modes_z(quad%nq, n_modes)
    integer(i64),        intent(in)    :: basin_ids(:)
    real(dp),            intent(inout) :: out_mat(nb, nb)
    type(error_t),       intent(inout) :: err
    real(dp),            intent(in), optional :: eta_in
    type(mpi_context_t), intent(in), optional :: mpi_ctx
    integer(i32),        intent(in), optional :: slot_of_pt_in(:)

    type(lattice_t) :: lat
    real(dp) :: eta, r_cut, g_cut, kvec(3), k2, gr, dist, r_ij, v_e, self_k, k_sr, qt
    real(dp) :: area_2d, z_unit(3), zmin, zmax, r_c_2d, lz_pad, v_pad, s_pt(3), sw, bg_q0
    real(dp) :: cx, sx, cy, sy, cz, sz, cxy, sxy, cxyz, sxyz, qdotr, cqr, sqr
    integer(i32) :: n_g, n_t, ig, it, ic, jc, sa, sb, im, a, b, nt, tid, rank, nprocs
    integer(i32) :: p1, p2, o3, m_z, g_zmax, gmax(3), ix_g, iy_g, iz_g, k, n_g_act
    integer(i64) :: q0, q1, p0, p1_i, q, p
    integer(i32), allocatable :: slot_of_pt(:), g_int(:,:), t_int(:,:)
    real(dp),     allocatable :: g_cart(:,:), g2(:), g_wt(:), t_cart(:,:), c_ctr(:,:), c_rad(:), mat_tl(:,:,:)
    real(dp),     allocatable :: c_tx(:), s_tx(:), c_ty(:), s_ty(:), c_tz(:), s_tz(:)
    complex(dp),  allocatable :: fhat(:,:,:), fhat_tl(:,:,:,:), fmat(:,:), m_ab(:,:)
    real(dp) :: d_ctr(3), dvec(3), t_mic_cell(3), t_tot(3), dx, dy, dz
    complex(dp) :: c_a, c_b, ph_q, ph_tot, dot_ab
    logical :: is_touch, is_2d

    if (n_modes <= 0_i32 .or. nb <= 0_i32 .or. quad%nq <= 0_i64) then
      call err%clear(); return
    end if

    lat   = quad%lattice
    if (.not. lat%is_periodic .or. (lat%pbc_dim /= 2_i32 .and. lat%pbc_dim /= 3_i32)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "compute_ewald_q_matrix_z requires 2D slab or 3D solid PBC")
      return
    end if
    is_2d = (lat%pbc_dim == 2_i32)
    eta   = choose_ewald_eta(lat, quad%nq); if (present(eta_in)) eta = max(0.1_dp, eta_in)
    r_cut = EWALD_SR_SIGMA / eta
    g_cut = 2.0_dp * EWALD_LR_SIGMA * eta

    rank = 0_i32; nprocs = 1_i32
    if (present(mpi_ctx)) then
      if (mpi_ctx%enabled .and. mpi_ctx%nprocs > 1_i32) then
        rank = mpi_ctx%rank; nprocs = mpi_ctx%nprocs
      end if
    end if
    nt = max(1_i32, omp_max_threads_safe())

    allocate(slot_of_pt(quad%nq))
    if (present(slot_of_pt_in)) then
      slot_of_pt = slot_of_pt_in(1:quad%nq)
    else
      call build_point_slot_map(quad%nq, quad%basin_id, quad%status, nb, basin_ids, slot_of_pt)
    end if

    ! 1. Reciprocal-space (q + G) sum: 3D Ewald OR Exact 2D Ismail-Beigi/Rozzi Truncated
    if (.not. is_2d) then
      block
        integer(i32) :: ng_raw
        integer(i32), allocatable :: gi_raw(:,:)
        real(dp),     allocatable :: gc_raw(:,:), g2_raw(:)
        call lattice_g_vectors(lat, g_cut + sqrt(dot_product(q_vec, q_vec)), ng_raw, gi_raw, gc_raw, g2_raw, err, &
                               half_space=.false., include_zero=.true.)
        if (.not. err%is_ok()) then; deallocate(slot_of_pt); return; end if
        allocate(g_int(3, max(1_i32, ng_raw)), g_cart(3, max(1_i32, ng_raw)), &
                 g2(max(1_i32, ng_raw)), g_wt(max(1_i32, ng_raw)))
        n_g_act = 0_i32
        do ig = 1_i32, ng_raw
          kvec = q_vec + gc_raw(:, ig)
          k2   = dot_product(kvec, kvec)
          if (k2 < 1.0e-18_dp .or. k2 > g_cut * g_cut) cycle
          n_g_act = n_g_act + 1_i32
          g_int(:, n_g_act)  = gi_raw(:, ig)
          g_cart(:, n_g_act) = kvec
          g2(n_g_act)        = k2
          g_wt(n_g_act)      = (FOUR_PI / lat%volume) * exp(-0.25_dp * k2 / (eta * eta)) / k2
        end do
        n_g = n_g_act
        deallocate(gi_raw, gc_raw, g2_raw)
      end block
      z_unit = [0.0_dp, 0.0_dp, 1.0_dp]; lz_pad = 1.0_dp; o3 = 3_i32
      bg_q0  = -PI / (eta * eta * lat%volume)
    else
      p1 = 0_i32; p2 = 0_i32; o3 = 0_i32
      do k = 1_i32, 3_i32
        if (lat%pbc(k)) then
          if (p1 == 0_i32) then
            p1 = k
          else
            p2 = k
          end if
        else
          o3 = k
        end if
      end do
      z_unit(1) = lat%a(2,p1)*lat%a(3,p2) - lat%a(3,p1)*lat%a(2,p2)
      z_unit(2) = lat%a(3,p1)*lat%a(1,p2) - lat%a(1,p1)*lat%a(3,p2)
      z_unit(3) = lat%a(1,p1)*lat%a(2,p2) - lat%a(2,p1)*lat%a(1,p2)
      area_2d   = sqrt(dot_product(z_unit, z_unit))
      z_unit    = z_unit / area_2d

      zmin = huge(1.0_dp); zmax = -huge(1.0_dp)
      do q = 1_i64, quad%nq
        gr = dot_product(quad%x(:, q), z_unit)
        if (gr < zmin) zmin = gr
        if (gr > zmax) zmax = gr
      end do
      r_c_2d = max((zmax - zmin) + r_cut, 1.0_dp)
      lz_pad = 2.0_dp * r_c_2d
      v_pad  = area_2d * lz_pad
      bg_q0  = -(PI * r_c_2d / area_2d + PI / (eta * eta * v_pad))

      block
        integer(i32) :: ng2d, ig2, cap_g
        integer(i32), allocatable :: g2d_int(:,:)
        real(dp),     allocatable :: g2d_cart(:,:), g2d_2(:)
        real(dp) :: kpar(3), kp, gz_v, v2d
        call lattice_g_vectors(lat, g_cut + sqrt(dot_product(q_vec, q_vec)), ng2d, g2d_int, g2d_cart, g2d_2, err, &
                               half_space=.false., include_zero=.true.)
        if (.not. err%is_ok()) then; deallocate(slot_of_pt); return; end if
        g_zmax = ceiling(g_cut * lz_pad / TWO_PI) + 1_i32
        cap_g  = max(1_i32, ng2d * (2_i32 * g_zmax + 1_i32))
        allocate(g_int(3, cap_g), g_cart(3, cap_g), g2(cap_g), g_wt(cap_g))
        n_g_act = 0_i32
        do ig2 = 1_i32, ng2d
          kpar = q_vec + g2d_cart(:, ig2)
          kpar = kpar - dot_product(kpar, z_unit) * z_unit
          kp   = sqrt(dot_product(kpar, kpar))
          do m_z = -g_zmax, g_zmax
            gz_v = TWO_PI * real(m_z, dp) / lz_pad
            k2   = kp * kp + gz_v * gz_v
            if (k2 < 1.0e-18_dp .or. k2 > g_cut * g_cut) cycle
            if (kp < 1.0e-12_dp) then
              v2d = (FOUR_PI / k2) * (1.0_dp - real(merge(1_i32, -1_i32, mod(abs(m_z), 2_i32) == 0_i32), dp))
            else
              v2d = (FOUR_PI / k2) * (1.0_dp - real(merge(1_i32, -1_i32, mod(abs(m_z), 2_i32) == 0_i32), dp) * &
                                      exp(-kp * r_c_2d))
            end if
            n_g_act = n_g_act + 1_i32
            g_int(p1, n_g_act) = g2d_int(p1, ig2)
            g_int(p2, n_g_act) = g2d_int(p2, ig2)
            g_int(o3, n_g_act) = m_z
            g_cart(:, n_g_act) = kpar + gz_v * z_unit
            g2(n_g_act)        = k2
            g_wt(n_g_act)      = (v2d / v_pad) * exp(-0.25_dp * k2 / (eta * eta))
          end do
        end do
        n_g = n_g_act
        deallocate(g2d_int, g2d_cart, g2d_2)
      end block
    end if

    if (n_g > 0_i32) then
      gmax(1) = maxval(abs(g_int(1, 1:n_g)))
      gmax(2) = maxval(abs(g_int(2, 1:n_g)))
      gmax(3) = maxval(abs(g_int(3, 1:n_g)))

      allocate(fhat(nb, n_modes, n_g), fhat_tl(nb, n_modes, n_g, nt))
      fhat_tl = (0.0_dp, 0.0_dp)

      ! Single OpenMP pass over cells using 1D separable phase tables (zero cos/sin per G!)
      !$omp parallel default(none) &
      !$omp shared(quad, slot_of_pt, nb, n_modes, modes_z, lat, q_vec, is_2d, z_unit, lz_pad, o3, &
      !$omp        n_g, g_int, gmax, rank, nprocs, fhat_tl) &
      !$omp private(tid, ic, q0, q1, q, sa, s_pt, c_tx, s_tx, c_ty, s_ty, c_tz, s_tz, &
      !$omp         qdotr, cqr, sqr, ig, ix_g, iy_g, iz_g, cx, sx, cy, sy, cz, sz, &
      !$omp         cxy, sxy, cxyz, sxyz, ph_q, im)
      tid = omp_thread_num_safe() + 1_i32
      allocate(c_tx(-gmax(1):gmax(1)), s_tx(-gmax(1):gmax(1)), &
               c_ty(-gmax(2):gmax(2)), s_ty(-gmax(2):gmax(2)), &
               c_tz(-gmax(3):gmax(3)), s_tz(-gmax(3):gmax(3)))
      !$omp do schedule(dynamic, 4)
      do ic = rank + 1_i32, quad%ncells, nprocs
        q0 = quad%cell_offsets(ic); q1 = quad%cell_offsets(ic + 1_i32) - 1_i64
        do q = q0, q1
          sa = slot_of_pt(q)
          if (sa <= 0_i32 .or. sa > nb) cycle
          s_pt = lattice_cart_to_frac(lat, quad%x(:, q))
          if (is_2d) s_pt(o3) = dot_product(quad%x(:, q), z_unit) / lz_pad
          call build_1d_phase_table(s_pt(1), gmax(1), c_tx, s_tx)
          call build_1d_phase_table(s_pt(2), gmax(2), c_ty, s_ty)
          call build_1d_phase_table(s_pt(3), gmax(3), c_tz, s_tz)
          qdotr = -dot_product(q_vec, quad%x(:, q))
          cqr   = quad%w(q) * cos(qdotr)
          sqr   = quad%w(q) * sin(qdotr)

          do ig = 1_i32, n_g
            ix_g = g_int(1, ig); iy_g = g_int(2, ig); iz_g = g_int(3, ig)
            cx = c_tx(ix_g); sx = s_tx(ix_g)
            cy = c_ty(iy_g); sy = s_ty(iy_g)
            cz = c_tz(iz_g); sz = s_tz(iz_g)
            cxy  = cx * cy - sx * sy
            sxy  = cx * sy + sx * cy
            cxyz = cxy * cz - sxy * sz
            sxyz = cxy * sz + sxy * cz
            ph_q = cmplx(cqr * cxyz - sqr * sxyz, cqr * sxyz + sqr * cxyz, dp)
            do im = 1_i32, n_modes
              fhat_tl(sa, im, ig, tid) = fhat_tl(sa, im, ig, tid) + ph_q * modes_z(q, im)
            end do
          end do
        end do
      end do
      !$omp end do
      deallocate(c_tx, s_tx, c_ty, s_ty, c_tz, s_tz)
      !$omp end parallel

      fhat = (0.0_dp, 0.0_dp)
      do tid = 1_i32, nt
        fhat = fhat + fhat_tl(:, :, :, tid)
      end do
      deallocate(fhat_tl)

      allocate(fmat(nb, n_modes * n_g), m_ab(nb, nb))
      if (present(mpi_ctx)) then
        do ig = 1_i32, n_g
          call mpi_allreduce_sum_2d_z(mpi_ctx, fhat(:, :, ig), err)
          if (.not. err%is_ok()) then
            deallocate(fhat, fmat, m_ab, g_int, g_cart, g2, g_wt, slot_of_pt); return
          end if
        end do
      end if

      ! Single BLAS-3 ZHERK over all (mode, G) columns simultaneously!
      do ig = 1_i32, n_g
        do im = 1_i32, n_modes
          sw = sqrt(max(0.0_dp, g_wt(ig) * mode_wts(im)))
          fmat(:, (ig - 1_i32) * n_modes + im) = fhat(:, im, ig) * sw
        end do
      end do
      call zherk('U', 'N', int(nb), int(n_modes * n_g), 1.0_dp, fmat, int(nb), 0.0_dp, m_ab, int(nb))
      do b = 1_i32, nb
        out_mat(b, b) = out_mat(b, b) + real(m_ab(b, b), dp)
        do a = 1_i32, b - 1_i32
          out_mat(a, b) = out_mat(a, b) + real(m_ab(a, b), dp)
          out_mat(b, a) = out_mat(b, a) + real(m_ab(a, b), dp)
        end do
      end do
      deallocate(fhat, fmat, m_ab)
    end if
    deallocate(g_int, g_cart, g2, g_wt)

    ! Exact G=0 background term at q = 0 (required for eta-invariance of self-orbital exchange!)
    if (dot_product(q_vec, q_vec) < 1.0e-18_dp) then
      block
        complex(dp), allocatable :: s_q0(:,:), m_q0(:,:)
        allocate(s_q0(nb, n_modes), m_q0(nb, nb))
        s_q0 = (0.0_dp, 0.0_dp)
        do ic = rank + 1_i32, quad%ncells, nprocs
          q0 = quad%cell_offsets(ic); q1 = quad%cell_offsets(ic + 1_i32) - 1_i64
          do q = q0, q1
            sa = slot_of_pt(q)
            if (sa <= 0_i32 .or. sa > nb) cycle
            do im = 1_i32, n_modes
              s_q0(sa, im) = s_q0(sa, im) + quad%w(q) * modes_z(q, im)
            end do
          end do
        end do
        if (present(mpi_ctx)) then
          call mpi_allreduce_sum_2d_z(mpi_ctx, s_q0, err)
          if (.not. err%is_ok()) then; deallocate(s_q0, m_q0, slot_of_pt); return; end if
        end if
        do im = 1_i32, n_modes
          s_q0(:, im) = s_q0(:, im) * sqrt(max(0.0_dp, mode_wts(im)))
        end do
        call zherk('U', 'N', int(nb), int(n_modes), 1.0_dp, s_q0, int(nb), 0.0_dp, m_q0, int(nb))
        do b = 1_i32, nb
          out_mat(b, b) = out_mat(b, b) + bg_q0 * real(m_q0(b, b), dp)
          do a = 1_i32, b - 1_i32
            out_mat(a, b) = out_mat(a, b) + bg_q0 * real(m_q0(a, b), dp)
            out_mat(b, a) = out_mat(b, a) + bg_q0 * real(m_q0(a, b), dp)
          end do
        end do
        deallocate(s_q0, m_q0)
      end block
    end if

    ! 2. Real-space q-phased SR sum: sum_T e^{i q.T} erfc(eta |r1 - r2 - T|) / |r1 - r2 - T|
    call lattice_shell_translations(lat, r_cut + 2.0_dp * max_periodic_h_perp(lat), n_t, t_int, t_cart, err)
    if (.not. err%is_ok()) then; deallocate(slot_of_pt); return; end if
    allocate(c_ctr(3, quad%ncells), c_rad(quad%ncells), mat_tl(nb, nb, nt))
    call compute_cell_spheres(quad, c_ctr, c_rad)
    mat_tl = 0.0_dp

    !$omp parallel default(none) &
    !$omp shared(quad, slot_of_pt, nb, n_modes, modes_z, mode_wts, lat, q_vec, n_t, t_cart, &
    !$omp        r_cut, eta, c_ctr, c_rad, rank, nprocs, mat_tl) &
    !$omp private(tid, ic, jc, it, q0, q1, p0, p1_i, d_ctr, t_mic_cell, t_tot, dvec, dist, qt, ph_tot, &
    !$omp         is_touch, q, p, sa, sb, v_e, self_k, dx, dy, dz, r_ij, k_sr, im, c_a, c_b, dot_ab)
    tid = omp_thread_num_safe() + 1_i32
    !$omp do schedule(dynamic, 1)
    do ic = rank + 1_i32, quad%ncells, nprocs
      q0 = quad%cell_offsets(ic); q1 = quad%cell_offsets(ic + 1_i32) - 1_i64
      do jc = ic, quad%ncells
        p0 = quad%cell_offsets(jc); p1_i = quad%cell_offsets(jc + 1_i32) - 1_i64
        call lattice_mic_vec(lat, c_ctr(:, ic), c_ctr(:, jc), d_ctr)
        t_mic_cell = d_ctr - (c_ctr(:, jc) - c_ctr(:, ic))
        do it = 1_i32, n_t
          t_tot = t_mic_cell + t_cart(:, it)
          dvec  = (c_ctr(:, jc) - c_ctr(:, ic)) + t_tot
          dist  = sqrt(dvec(1)*dvec(1) + dvec(2)*dvec(2) + dvec(3)*dvec(3))
          if (dist - c_rad(ic) - c_rad(jc) > r_cut) cycle
          qt       = dot_product(q_vec, t_tot)
          ph_tot   = cmplx(cos(qt), sin(qt), dp)
          is_touch = (ic == jc .and. it == 1_i32)

          do q = q0, q1
            sa = slot_of_pt(q)
            if (sa <= 0_i32 .or. sa > nb) cycle
            if (is_touch) then
              v_e    = quad%w(q) / max(quad%pou_w(q), 1.0e-12_dp)
              self_k = erfc_self_ball_avg(v_e, eta) * quad%w(q) * quad%w(q)
              dot_ab = (0.0_dp, 0.0_dp)
              do im = 1_i32, n_modes
                dot_ab = dot_ab + mode_wts(im) * conjg(modes_z(q, im)) * modes_z(q, im)
              end do
              mat_tl(sa, sa, tid) = mat_tl(sa, sa, tid) + self_k * real(dot_ab, dp)
              do p = q + 1_i64, q1
                sb = slot_of_pt(p)
                if (sb <= 0_i32 .or. sb > nb) cycle
                dx = quad%x(1, p) - quad%x(1, q)
                dy = quad%x(2, p) - quad%x(2, q)
                dz = quad%x(3, p) - quad%x(3, q)
                r_ij = sqrt(dx*dx + dy*dy + dz*dz)
                if (r_ij > DIST_ZERO_EPS .and. r_ij <= r_cut) then
                  k_sr   = (erfc(eta * r_ij) / r_ij) * quad%w(q) * quad%w(p)
                  dot_ab = (0.0_dp, 0.0_dp)
                  do im = 1_i32, n_modes
                    c_a = modes_z(q, im); c_b = modes_z(p, im)
                    dot_ab = dot_ab + mode_wts(im) * conjg(c_a) * c_b
                  end do
                  mat_tl(sa, sb, tid) = mat_tl(sa, sb, tid) + k_sr * real(dot_ab, dp)
                  mat_tl(sb, sa, tid) = mat_tl(sb, sa, tid) + k_sr * real(dot_ab, dp)
                end if
              end do
            else
              do p = p0, p1_i
                sb = slot_of_pt(p)
                if (sb <= 0_i32 .or. sb > nb) cycle
                dx = quad%x(1, p) - quad%x(1, q) + t_tot(1)
                dy = quad%x(2, p) - quad%x(2, q) + t_tot(2)
                dz = quad%x(3, p) - quad%x(3, q) + t_tot(3)
                r_ij = sqrt(dx*dx + dy*dy + dz*dz)
                if (r_ij > DIST_ZERO_EPS .and. r_ij <= r_cut) then
                  k_sr   = (erfc(eta * r_ij) / r_ij) * quad%w(q) * quad%w(p)
                  dot_ab = (0.0_dp, 0.0_dp)
                  do im = 1_i32, n_modes
                    c_a = modes_z(q, im); c_b = modes_z(p, im)
                    dot_ab = dot_ab + mode_wts(im) * conjg(c_a) * c_b
                  end do
                  if (ic == jc) then
                    mat_tl(sa, sb, tid) = mat_tl(sa, sb, tid) + k_sr * real(ph_tot * dot_ab, dp)
                  else
                    mat_tl(sa, sb, tid) = mat_tl(sa, sb, tid) + k_sr * real(ph_tot * dot_ab, dp)
                    mat_tl(sb, sa, tid) = mat_tl(sb, sa, tid) + k_sr * real(ph_tot * dot_ab, dp)
                  end if
                end if
              end do
            end if
          end do
        end do
      end do
    end do
    !$omp end do
    !$omp end parallel

    block
      real(dp), allocatable :: sr_sum(:,:)
      allocate(sr_sum(nb, nb))
      sr_sum = 0.0_dp
      do tid = 1_i32, nt
        sr_sum = sr_sum + mat_tl(:, :, tid)
      end do
      if (present(mpi_ctx)) then
        call mpi_allreduce_sum_2d_dp(mpi_ctx, sr_sum, err); if (.not. err%is_ok()) return
      end if
      out_mat = out_mat + sr_sum
      deallocate(sr_sum)
    end block

    deallocate(slot_of_pt, t_int, t_cart, c_ctr, c_rad, mat_tl)
    call err%clear()
  end subroutine compute_ewald_q_matrix_z

end module librsbint_ewald_coulomb
