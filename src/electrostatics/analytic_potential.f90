module librsbint_analytic_potential
  use librsbint_kinds,    only: dp, i32
  use librsbint_constants,only: PI, TWO_PI
  use librsbint_basis,    only: gaussian_basis_t, MAX_ANG_MOM, ncart_for_l, &
                                get_cart_exponents, get_cart_to_sph_matrix, get_libcint_cart_angular_norm
  use librsbint_orbitals, only: electronic_state_t
  implicit none
  private

  public :: boys_eval, md_hermite_e, md_hermite_r
  public :: eval_analytic_density_potential_batch, eval_analytic_esp_batch

contains

  ! Exact Boys function F_m(T) = int_0^1 t^(2m) exp(-T t^2) dt for m = 0..mmax (accurate to ~1e-14).
  pure subroutine boys_eval(mmax, t, fm)
    integer(i32), intent(in)  :: mmax
    real(dp),     intent(in)  :: t
    real(dp),     intent(out) :: fm(0:mmax)

    integer(i32) :: m, k
    real(dp) :: exp_mt, term, denom, s

    if (t <= 1.0e-12_dp) then
      do m = 0_i32, mmax
        fm(m) = 1.0_dp / real(2_i32 * m + 1_i32, dp) - t / real(2_i32 * m + 3_i32, dp)
      end do
      return
    end if

    if (t >= 32.0_dp) then
      ! Asymptotic upward recurrence (exp(-t) <= 1.3e-14)
      exp_mt = exp(-t)
      fm(0)  = 0.5_dp * sqrt(PI / t)
      do m = 0_i32, mmax - 1_i32
        fm(m + 1_i32) = (real(2_i32 * m + 1_i32, dp) * fm(m) - exp_mt) / (2.0_dp * t)
      end do
      return
    end if

    ! Exact convergent power series for F_{mmax}(t) + numerically stable downward recurrence
    exp_mt = exp(-t)
    denom  = real(2_i32 * mmax + 1_i32, dp)
    term   = 1.0_dp / denom
    s      = term
    do k = 1_i32, 90_i32
      denom = denom + 2.0_dp
      term  = term * (2.0_dp * t) / denom
      s     = s + term
      if (term <= 1.0e-16_dp * s) exit
    end do
    fm(mmax) = exp_mt * s

    do m = mmax, 1_i32, -1_i32
      fm(m - 1_i32) = (2.0_dp * t * fm(m) + exp_mt) / real(2_i32 * m - 1_i32, dp)
    end do
  end subroutine boys_eval

  ! McMurchie-Davidson 1D Hermite expansion coefficients E_t^{i, j}(a, b, Qx = Ax - Bx)
  ! satisfying (x-Ax)^i (x-Bx)^j exp(-a(x-Ax)^2 - b(x-Bx)^2) = sum_{t=0}^{i+j} E_t^{i,j} H_t(x-Px) exp(-p(x-Px)^2)
  ! (includes radial Gaussian prefactor K_AB = exp(-a*b/p * Qx^2)!)
  pure subroutine md_hermite_e(la, lb, a, b, qx, e_tab)
    integer(i32), intent(in)  :: la, lb
    real(dp),     intent(in)  :: a, b, qx
    real(dp),     intent(out) :: e_tab(0:la + lb, 0:la, 0:lb)

    real(dp) :: p, inv2p, pa, pb, mu, e_prev
    integer(i32) :: i, j, t, tm1

    p     = a + b
    inv2p = 0.5_dp / p
    mu    = a * b / p
    pa    = -b * qx / p   ! P_x - A_x
    pb    =  a * qx / p   ! P_x - B_x

    e_tab = 0.0_dp
    e_tab(0, 0, 0) = exp(-mu * qx * qx)

    ! Build i = 1..la with j = 0
    do i = 1_i32, la
      do t = 0_i32, i
        e_prev = 0.0_dp
        tm1 = t - 1_i32
        if (tm1 >= 0_i32)     e_prev = e_prev + inv2p * e_tab(tm1, i - 1_i32, 0)
        if (t <= i - 1_i32) e_prev = e_prev + pa * e_tab(t, i - 1_i32, 0)
        if (t + 1_i32 <= i - 1_i32) e_prev = e_prev + real(t + 1_i32, dp) * e_tab(t + 1_i32, i - 1_i32, 0)
        e_tab(t, i, 0) = e_prev
      end do
    end do

    ! Build j = 1..lb for all i = 0..la
    do j = 1_i32, lb
      do i = 0_i32, la
        do t = 0_i32, i + j
          e_prev = 0.0_dp
          tm1 = t - 1_i32
          if (tm1 >= 0_i32)       e_prev = e_prev + inv2p * e_tab(tm1, i, j - 1_i32)
          if (t <= i + j - 1_i32) e_prev = e_prev + pb * e_tab(t, i, j - 1_i32)
          if (t + 1_i32 <= i + j - 1_i32) e_prev = e_prev + real(t + 1_i32, dp) * e_tab(t + 1_i32, i, j - 1_i32)
          e_tab(t, i, j) = e_prev
        end do
      end do
    end do
  end subroutine md_hermite_e

  ! McMurchie-Davidson Coulomb Hermite integrals R_{t,u,v}^{(0)}(p, PC) for t+u+v <= ltot
  pure subroutine md_hermite_r(ltot, p, pc, r0)
    integer(i32), intent(in)  :: ltot
    real(dp),     intent(in)  :: p, pc(3)
    real(dp),     intent(out) :: r0(0:ltot, 0:ltot, 0:ltot)

    real(dp) :: fm(0:ltot), r_cur(0:ltot, 0:ltot, 0:ltot), r_nxt(0:ltot, 0:ltot, 0:ltot)
    real(dp) :: t_val, fac, val
    integer(i32) :: n, t, u, v, max_ord, k1, k2

    t_val = p * (pc(1)**2 + pc(2)**2 + pc(3)**2)
    call boys_eval(ltot, t_val, fm)

    ! Start from n = ltot downward to n = 0
    r_cur = 0.0_dp
    fac   = (-2.0_dp * p)**ltot
    r_cur(0, 0, 0) = fac * fm(ltot)

    do n = ltot - 1_i32, 0_i32, -1_i32
      max_ord = ltot - n
      r_nxt   = 0.0_dp
      fac     = (-2.0_dp * p)**n
      r_nxt(0, 0, 0) = fac * fm(n)

      do v = 0_i32, max_ord
        do u = 0_i32, max_ord - v
          do t = 0_i32, max_ord - v - u
            if (t == 0_i32 .and. u == 0_i32 .and. v == 0_i32) cycle
            if (t > 0_i32) then
              k1 = t - 1_i32; k2 = t - 2_i32
              val = pc(1) * r_cur(k1, u, v)
              if (k2 >= 0_i32) val = val + real(k1, dp) * r_cur(k2, u, v)
            else if (u > 0_i32) then
              k1 = u - 1_i32; k2 = u - 2_i32
              val = pc(2) * r_cur(0, k1, v)
              if (k2 >= 0_i32) val = val + real(k1, dp) * r_cur(0, k2, v)
            else
              k1 = v - 1_i32; k2 = v - 2_i32
              val = pc(3) * r_cur(0, 0, k1)
              if (k2 >= 0_i32) val = val + real(k1, dp) * r_cur(0, 0, k2)
            end if
            r_nxt(t, u, v) = val
          end do
        end do
      end do
      r_cur = r_nxt
    end do
    r0 = r_cur
  end subroutine md_hermite_r

  ! Evaluate EXACT analytic Gaussian electrostatic potential on arbitrary points pts(3, npts):
  !   V(r) = sum_{mu, nu} D_{mu, nu} int_{R^3} chi_mu(r') chi_nu(r') / |r - r'| dr'
  ! Works for ANY symmetric AO matrix dm_ao (total density D_a + D_b, or symmetrized MO pair!).
  subroutine eval_analytic_density_potential_batch(basis, dm_ao, pts, v_pot)
    type(gaussian_basis_t), intent(in)  :: basis
    real(dp),               intent(in)  :: dm_ao(:,:), pts(:,:)
    real(dp),               intent(out) :: v_pot(:)

    integer(i32) :: npts, nsh, sa, sb, la, lb, ltot, nca, ncb, nsa, nsb, pa, pb
    integer(i32) :: ao_a0, ao_b0, ia, ib, t, u, v, q
    integer(i32) :: ijk_a(3, 15), ijk_b(3, 15)
    real(dp) :: dm_cart(15, 15), dm_sub(15, 15), dm_tmp(15, 15)
    real(dp) :: ra(3), rb(3), qab(3), a, b, p_exp, p_cen(3), fac_ab, pre, sym_w
    real(dp) :: d_herm(0:2*MAX_ANG_MOM, 0:2*MAX_ANG_MOM, 0:2*MAX_ANG_MOM)
    real(dp) :: coeff_ab, dm_max, acc, pc(3)
    real(dp), allocatable :: c2s_a(:,:), c2s_b(:,:), ex(:,:,:), ey(:,:,:), ez(:,:,:), r0(:,:,:)

    npts = size(pts, 2, kind=i32)
    v_pot(1:npts) = 0.0_dp
    if (npts <= 0_i32 .or. basis%nshell <= 0_i32) return

    nsh = basis%nshell

    do sa = 1_i32, nsh
      la    = basis%shells(sa)%ang_mom
      nca   = ncart_for_l(la)
      nsa   = basis%shells(sa)%nao_shell
      ao_a0 = basis%shells(sa)%ao_offset
      ra    = basis%coords(:, basis%shells(sa)%center_idx)
      call get_cart_exponents(la, ijk_a(:, 1:nca))
      if (allocated(c2s_a)) deallocate(c2s_a)
      allocate(c2s_a(nsa, nca))
      if (basis%shells(sa)%is_spherical) then
        call get_cart_to_sph_matrix(la, c2s_a)
      else
        c2s_a = 0.0_dp
        do ia = 1_i32, nca
          c2s_a(ia, ia) = get_libcint_cart_angular_norm(la)
        end do
      end if

      do sb = sa, nsh
        lb    = basis%shells(sb)%ang_mom
        ncb   = ncart_for_l(lb)
        nsb   = basis%shells(sb)%nao_shell
        ao_b0 = basis%shells(sb)%ao_offset
        rb    = basis%coords(:, basis%shells(sb)%center_idx)
        sym_w = merge(1.0_dp, 2.0_dp, sa == sb)

        dm_sub(1:nsa, 1:nsb) = dm_ao(ao_a0:ao_a0 + nsa - 1_i32, ao_b0:ao_b0 + nsb - 1_i32)
        if (maxval(abs(dm_sub(1:nsa, 1:nsb))) <= 1.0e-15_dp) cycle

        call get_cart_exponents(lb, ijk_b(:, 1:ncb))
        if (allocated(c2s_b)) deallocate(c2s_b)
        allocate(c2s_b(nsb, ncb))
        if (basis%shells(sb)%is_spherical) then
          call get_cart_to_sph_matrix(lb, c2s_b)
        else
          c2s_b = 0.0_dp
          do ib = 1_i32, ncb
            c2s_b(ib, ib) = get_libcint_cart_angular_norm(lb)
          end do
        end if

        ! Transform shell-pair density block into Cartesian basis: D_cart = C2S_a^T * D_sph * C2S_b
        dm_tmp(1:nca, 1:nsb) = matmul(transpose(c2s_a), dm_sub(1:nsa, 1:nsb))
        dm_cart(1:nca, 1:ncb) = sym_w * matmul(dm_tmp(1:nca, 1:nsb), c2s_b)
        dm_max = maxval(abs(dm_cart(1:nca, 1:ncb)))
        if (dm_max <= 1.0e-15_dp) cycle

        qab  = ra - rb
        ltot = la + lb
        allocate(ex(0:ltot, 0:la, 0:lb), ey(0:ltot, 0:la, 0:lb), ez(0:ltot, 0:la, 0:lb))

        do pa = 1_i32, basis%shells(sa)%nprim
          a = basis%shells(sa)%exps(pa)
          do pb = 1_i32, basis%shells(sb)%nprim
            b = basis%shells(sb)%exps(pb)
            p_exp = a + b
            fac_ab = exp(-(a * b / p_exp) * sum(qab**2))
            pre    = basis%shells(sa)%rad_coeffs(pa) * basis%shells(sb)%rad_coeffs(pb) * (TWO_PI / p_exp)
            if (abs(pre) * fac_ab * dm_max <= 1.0e-16_dp) cycle

            call md_hermite_e(la, lb, a, b, qab(1), ex)
            call md_hermite_e(la, lb, a, b, qab(2), ey)
            call md_hermite_e(la, lb, a, b, qab(3), ez)

            ! Contract Cartesian density block with Hermite E tensors ONCE for all npts!
            d_herm(0:ltot, 0:ltot, 0:ltot) = 0.0_dp
            do ib = 1_i32, ncb
              do ia = 1_i32, nca
                coeff_ab = pre * dm_cart(ia, ib)
                if (abs(coeff_ab) <= 1.0e-18_dp) cycle
                do v = 0_i32, ijk_a(3, ia) + ijk_b(3, ib)
                  do u = 0_i32, ijk_a(2, ia) + ijk_b(2, ib)
                    do t = 0_i32, ijk_a(1, ia) + ijk_b(1, ib)
                      d_herm(t, u, v) = d_herm(t, u, v) + coeff_ab * &
                        ex(t, ijk_a(1, ia), ijk_b(1, ib)) * &
                        ey(u, ijk_a(2, ia), ijk_b(2, ib)) * &
                        ez(v, ijk_a(3, ia), ijk_b(3, ib))
                    end do
                  end do
                end do
              end do
            end do

            p_cen = (a * ra + b * rb) / p_exp

            !$omp parallel default(none) &
            !$omp shared(npts, pts, p_cen, p_exp, ltot, d_herm, v_pot) &
            !$omp private(q, pc, r0, acc, t, u, v)
            allocate(r0(0:ltot, 0:ltot, 0:ltot))
            !$omp do schedule(static)
            do q = 1_i32, npts
              pc = p_cen - pts(:, q)
              call md_hermite_r(ltot, p_exp, pc, r0)
              acc = 0.0_dp
              do v = 0_i32, ltot
                do u = 0_i32, ltot - v
                  do t = 0_i32, ltot - v - u
                    acc = acc + d_herm(t, u, v) * r0(t, u, v)
                  end do
                end do
              end do
              v_pot(q) = v_pot(q) + acc
            end do
            !$omp end do
            deallocate(r0)
            !$omp end parallel
          end do
        end do
        deallocate(ex, ey, ez)
      end do
    end do
    if (allocated(c2s_a)) deallocate(c2s_a)
    if (allocated(c2s_b)) deallocate(c2s_b)
  end subroutine eval_analytic_density_potential_batch

  subroutine eval_analytic_esp_batch(basis, state, pts, v_esp)
    type(gaussian_basis_t),   intent(in)  :: basis
    type(electronic_state_t), intent(in)  :: state
    real(dp),                 intent(in)  :: pts(:,:)
    real(dp),                 intent(out) :: v_esp(:)
    real(dp), allocatable :: dm_tot(:,:)

    allocate(dm_tot(basis%nao, basis%nao))
    dm_tot = state%dm_alpha + state%dm_beta
    call eval_analytic_density_potential_batch(basis, dm_tot, pts, v_esp)
    deallocate(dm_tot)
  end subroutine eval_analytic_esp_batch

end module librsbint_analytic_potential
