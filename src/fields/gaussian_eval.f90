module librsbint_gaussian_eval
  use librsbint_kinds, only: dp, i32
  use librsbint_basis, only: gaussian_basis_t, shell_t, MAX_ANG_MOM, &
                             ncart_for_l, nsph_for_l, get_cart_exponents, &
                             get_cart_to_sph_matrix, get_libcint_cart_angular_norm
  implicit none
  private

  public :: eval_ao_batch

contains

  pure real(dp) function pow_int(x, n) result(res)
    real(dp), intent(in) :: x
    integer(i32), intent(in) :: n
    select case (n)
    case (0_i32); res = 1.0_dp
    case (1_i32); res = x
    case (2_i32); res = x * x
    case (3_i32); res = x * x * x
    case (4_i32); res = (x * x) * (x * x)
    case default
      if (n < 0_i32) then
        res = 0.0_dp
      else
        res = x**n
      end if
    end select
  end function pow_int

  ! Evaluate monomial x^i y^j z^k and its exact 1st & 2nd derivatives
  ! Hess ordering: 1=xx, 2=xy, 3=xz, 4=yy, 5=yz, 6=zz
  pure subroutine eval_monomial_derivs(x, y, z, ix, iy, iz, p0, pg, plap, ph, need_grad, need_lap, need_hess)
    real(dp), intent(in) :: x, y, z
    integer(i32), intent(in) :: ix, iy, iz
    logical, intent(in) :: need_grad, need_lap, need_hess
    real(dp), intent(out) :: p0, pg(3), plap, ph(6)
    real(dp) :: px0, py0, pz0, px1, py1, pz1, px2, py2, pz2

    px0 = pow_int(x, ix)
    py0 = pow_int(y, iy)
    pz0 = pow_int(z, iz)
    p0  = px0 * py0 * pz0

    pg   = 0.0_dp
    plap = 0.0_dp
    ph   = 0.0_dp

    if (.not. (need_grad .or. need_lap .or. need_hess)) return

    if (ix >= 1_i32) then
      px1 = real(ix, dp) * pow_int(x, ix - 1_i32)
    else
      px1 = 0.0_dp
    end if
    if (iy >= 1_i32) then
      py1 = real(iy, dp) * pow_int(y, iy - 1_i32)
    else
      py1 = 0.0_dp
    end if
    if (iz >= 1_i32) then
      pz1 = real(iz, dp) * pow_int(z, iz - 1_i32)
    else
      pz1 = 0.0_dp
    end if

    pg(1) = px1 * py0 * pz0
    pg(2) = px0 * py1 * pz0
    pg(3) = px0 * py0 * pz1

    if (.not. (need_lap .or. need_hess)) return

    if (ix >= 2_i32) then
      px2 = real(ix * (ix - 1_i32), dp) * pow_int(x, ix - 2_i32)
    else
      px2 = 0.0_dp
    end if
    if (iy >= 2_i32) then
      py2 = real(iy * (iy - 1_i32), dp) * pow_int(y, iy - 2_i32)
    else
      py2 = 0.0_dp
    end if
    if (iz >= 2_i32) then
      pz2 = real(iz * (iz - 1_i32), dp) * pow_int(z, iz - 2_i32)
    else
      pz2 = 0.0_dp
    end if

    ph(1) = px2 * py0 * pz0
    ph(4) = px0 * py2 * pz0
    ph(6) = px0 * py0 * pz2
    plap  = ph(1) + ph(4) + ph(6)

    if (need_hess) then
      ph(2) = px1 * py1 * pz0
      ph(3) = px1 * py0 * pz1
      ph(5) = px0 * py1 * pz1
    end if
  end subroutine eval_monomial_derivs

  ! Batched AO evaluation in SoA-friendly layout:
  !   ao_val(nao, npts)
  !   ao_grad(nao, npts, 3)   [optional]
  !   ao_lap(nao, npts)       [optional]
  !   ao_hess(nao, npts, 6)   [optional; xx, xy, xz, yy, yz, zz]
  subroutine eval_ao_batch(basis, pts, ao_val, ao_grad, ao_lap, ao_hess)
    type(gaussian_basis_t), intent(in) :: basis
    real(dp), intent(in)  :: pts(:,:)
    real(dp), intent(out) :: ao_val(:,:)
    real(dp), intent(out), optional :: ao_grad(:,:,:)
    real(dp), intent(out), optional :: ao_lap(:,:)
    real(dp), intent(out), optional :: ao_hess(:,:,:)

    logical :: need_grad, need_lap, need_hess
    integer(i32) :: npts, s, l, nc, ns, q, p, ic, isph, ao0, ao1
    real(dp) :: rcx, rcy, rcz, dx, dy, dz, r2, rmax2
    real(dp) :: rad0, rad1, rad2, e_p, ce, a_p, ang_fac
    real(dp) :: p0, pg(3), plap, ph(6)
    real(dp) :: c_val(15), c_grad(15, 3), c_lap(15), c_hess(15, 6)
    integer(i32) :: ijk(3, 15)
    real(dp) :: c2s(9, 15)
    real(dp) :: bmin(3), bmax(3), dist2_box, d

    npts = size(pts, 2, kind=i32)
    need_grad = present(ao_grad)
    need_lap  = present(ao_lap)
    need_hess = present(ao_hess)

    ao_val = 0.0_dp
    if (need_grad) ao_grad = 0.0_dp
    if (need_lap)  ao_lap  = 0.0_dp
    if (need_hess) ao_hess = 0.0_dp
    if (npts <= 0_i32) return

    ! Batch bounding box for O(nshell) coarse shell screening
    bmin(1) = minval(pts(1, 1:npts)); bmax(1) = maxval(pts(1, 1:npts))
    bmin(2) = minval(pts(2, 1:npts)); bmax(2) = maxval(pts(2, 1:npts))
    bmin(3) = minval(pts(3, 1:npts)); bmax(3) = maxval(pts(3, 1:npts))

    do s = 1_i32, basis%nshell
      ang_fac = 1.0_dp
      l   = basis%shells(s)%ang_mom
      nc  = ncart_for_l(l)
      ns  = nsph_for_l(l)
      ao0 = basis%shells(s)%ao_offset
      ao1 = ao0 + basis%shells(s)%nao_shell - 1_i32

      rcx = basis%coords(1, basis%shells(s)%center_idx)
      rcy = basis%coords(2, basis%shells(s)%center_idx)
      rcz = basis%coords(3, basis%shells(s)%center_idx)
      rmax2 = basis%shells(s)%max_radius * basis%shells(s)%max_radius

      ! Minimum squared distance from shell center to batch AABB
      dist2_box = 0.0_dp
      if (rcx < bmin(1)) then
        d = bmin(1) - rcx
        dist2_box = dist2_box + d * d
      else if (rcx > bmax(1)) then
        d = rcx - bmax(1)
        dist2_box = dist2_box + d * d
      end if
      if (rcy < bmin(2)) then
        d = bmin(2) - rcy
        dist2_box = dist2_box + d * d
      else if (rcy > bmax(2)) then
        d = rcy - bmax(2)
        dist2_box = dist2_box + d * d
      end if
      if (rcz < bmin(3)) then
        d = bmin(3) - rcz
        dist2_box = dist2_box + d * d
      else if (rcz > bmax(3)) then
        d = rcz - bmax(3)
        dist2_box = dist2_box + d * d
      end if
      if (dist2_box > rmax2) cycle

      call get_cart_exponents(l, ijk(:, 1:nc))
      if (basis%shells(s)%is_spherical) then
        call get_cart_to_sph_matrix(l, c2s(1:ns, 1:nc))
      else
        ang_fac = get_libcint_cart_angular_norm(l)
      end if

      do q = 1_i32, npts
        dx = pts(1, q) - rcx
        dy = pts(2, q) - rcy
        dz = pts(3, q) - rcz
        r2 = dx*dx + dy*dy + dz*dz
        if (r2 > rmax2) cycle

        rad0 = 0.0_dp
        rad1 = 0.0_dp
        rad2 = 0.0_dp
        do p = 1_i32, basis%shells(s)%nprim
          a_p = basis%shells(s)%exps(p)
          e_p = exp(-a_p * r2)
          ce  = basis%shells(s)%rad_coeffs(p) * e_p
          rad0 = rad0 + ce
          if (need_grad .or. need_lap .or. need_hess) then
            rad1 = rad1 - 2.0_dp * a_p * ce
          end if
          if (need_lap .or. need_hess) then
            rad2 = rad2 + 4.0_dp * a_p * a_p * ce
          end if
        end do

        do ic = 1_i32, nc
          call eval_monomial_derivs(dx, dy, dz, ijk(1, ic), ijk(2, ic), ijk(3, ic), &
                                    p0, pg, plap, ph, need_grad, need_lap, need_hess)
          c_val(ic) = rad0 * p0
          if (need_grad) then
            c_grad(ic, 1) = rad0 * pg(1) + rad1 * dx * p0
            c_grad(ic, 2) = rad0 * pg(2) + rad1 * dy * p0
            c_grad(ic, 3) = rad0 * pg(3) + rad1 * dz * p0
          end if
          if (need_lap) then
            ! Exact Euler identity: r . grad(P) = l * P
            c_lap(ic) = rad0 * plap + real(2_i32 * l + 3_i32, dp) * rad1 * p0 + rad2 * r2 * p0
          end if
          if (need_hess) then
            c_hess(ic, 1) = rad0 * ph(1) + rad1 * (2.0_dp * dx * pg(1) + p0) + rad2 * dx * dx * p0
            c_hess(ic, 2) = rad0 * ph(2) + rad1 * (dx * pg(2) + dy * pg(1))  + rad2 * dx * dy * p0
            c_hess(ic, 3) = rad0 * ph(3) + rad1 * (dx * pg(3) + dz * pg(1))  + rad2 * dx * dz * p0
            c_hess(ic, 4) = rad0 * ph(4) + rad1 * (2.0_dp * dy * pg(2) + p0) + rad2 * dy * dy * p0
            c_hess(ic, 5) = rad0 * ph(5) + rad1 * (dy * pg(3) + dz * pg(2))  + rad2 * dy * dz * p0
            c_hess(ic, 6) = rad0 * ph(6) + rad1 * (2.0_dp * dz * pg(3) + p0) + rad2 * dz * dz * p0
          end if
        end do

        if (basis%shells(s)%is_spherical) then
          do isph = 1_i32, ns
            ao_val(ao0 + isph - 1_i32, q) = dot_product(c2s(isph, 1:nc), c_val(1:nc))
          end do
          if (need_grad) then
            do isph = 1_i32, ns
              ao_grad(ao0 + isph - 1_i32, q, 1) = dot_product(c2s(isph, 1:nc), c_grad(1:nc, 1))
              ao_grad(ao0 + isph - 1_i32, q, 2) = dot_product(c2s(isph, 1:nc), c_grad(1:nc, 2))
              ao_grad(ao0 + isph - 1_i32, q, 3) = dot_product(c2s(isph, 1:nc), c_grad(1:nc, 3))
            end do
          end if
          if (need_lap) then
            do isph = 1_i32, ns
              ao_lap(ao0 + isph - 1_i32, q) = dot_product(c2s(isph, 1:nc), c_lap(1:nc))
            end do
          end if
          if (need_hess) then
            do isph = 1_i32, ns
              ao_hess(ao0 + isph - 1_i32, q, 1) = dot_product(c2s(isph, 1:nc), c_hess(1:nc, 1))
              ao_hess(ao0 + isph - 1_i32, q, 2) = dot_product(c2s(isph, 1:nc), c_hess(1:nc, 2))
              ao_hess(ao0 + isph - 1_i32, q, 3) = dot_product(c2s(isph, 1:nc), c_hess(1:nc, 3))
              ao_hess(ao0 + isph - 1_i32, q, 4) = dot_product(c2s(isph, 1:nc), c_hess(1:nc, 4))
              ao_hess(ao0 + isph - 1_i32, q, 5) = dot_product(c2s(isph, 1:nc), c_hess(1:nc, 5))
              ao_hess(ao0 + isph - 1_i32, q, 6) = dot_product(c2s(isph, 1:nc), c_hess(1:nc, 6))
            end do
          end if
        else
          ao_val(ao0:ao1, q) = ang_fac * c_val(1:nc)
          if (need_grad) ao_grad(ao0:ao1, q, 1:3) = ang_fac * c_grad(1:nc, 1:3)
          if (need_lap)  ao_lap(ao0:ao1, q)       = ang_fac * c_lap(1:nc)
          if (need_hess) ao_hess(ao0:ao1, q, 1:6) = ang_fac * c_hess(1:nc, 1:6)
        end if
      end do
    end do
  end subroutine eval_ao_batch

end module librsbint_gaussian_eval
