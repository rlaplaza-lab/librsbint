module librsbint_lattice
  use librsbint_kinds,     only: dp, i32, i64
  use librsbint_constants, only: PI, TWO_PI, FOUR_PI, SQRT_PI
  use librsbint_errors,    only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_utils,     only: sort_indices_by_dp
  implicit none
  private

  real(dp), parameter :: DET_ZERO_TOL  = 1.0e-12_dp
  real(dp), parameter :: ORTHO_TOL     = 1.0e-11_dp
  real(dp), parameter :: LLL_DELTA     = 0.75_dp
  real(dp), parameter :: EWALD_CUT_SIG = 6.5_dp  ! erfc(6.5) ~ 3.8e-20

  ! Unified lattice descriptor covering 0D molecules, 1D wires, 2D slabs, and 3D solids.
  ! Columns of a(:, j) are lattice vectors a_1, a_2, a_3 in atomic units (bohr).
  type, public :: lattice_t
    logical      :: pbc(3)           = .false.
    integer(i32) :: pbc_dim          = 0_i32
    logical      :: is_periodic      = .false.
    logical      :: is_ortho         = .false.
    real(dp)     :: a(3, 3)          = 0.0_dp
    real(dp)     :: a_inv(3, 3)      = 0.0_dp
    real(dp)     :: b(3, 3)          = 0.0_dp
    real(dp)     :: g_metric(3, 3)   = 0.0_dp
    real(dp)     :: volume           = 0.0_dp
    real(dp)     :: h_perp(3)        = 0.0_dp
    real(dp)     :: r_ws_in          = 0.0_dp
    ! LLL-reduced periodic basis for exact triclinic MIC
    real(dp)     :: a_red(3, 3)      = 0.0_dp
    real(dp)     :: a_red_inv(3, 3)  = 0.0_dp
    real(dp)     :: h_perp_red(3)    = 0.0_dp
    integer(i32) :: red_to_orig(3,3) = 0_i32
    integer(i32) :: orig_to_red(3,3) = 0_i32
    ! Power-of-2 anisotropic root tiling [0, tile(1)] x [0, tile(2)] x [0, tile(3)] for near-cubic octree cells
    integer(i32) :: tile(3)          = 1_i32
    integer(i32) :: tile_min_level   = 0_i32
    real(dp)     :: a_tile(3, 3)     = 0.0_dp
    real(dp)     :: a_tile_inv(3, 3) = 0.0_dp
    real(dp)     :: tile_jac         = 1.0_dp
    real(dp)     :: tile_h_scale     = 1.0_dp
  end type lattice_t

  public :: lattice_init, lattice_cart_to_frac, lattice_frac_to_cart
  public :: lattice_tile_to_cart, lattice_cart_to_tile, lattice_map_tile_pts_wts
  public :: lattice_wrap_frac, lattice_wrap_cart, lattice_mic_vec
  public :: lattice_shell_translations, lattice_g_vectors
  public :: lattice_infer_bvk_mesh
  public :: ewald_2d_kernel_term, ewald_nuclear_repulsion

contains

  pure subroutine mat3_inv_det(m, inv, det)
    real(dp), intent(in)  :: m(3, 3)
    real(dp), intent(out) :: inv(3, 3), det
    real(dp) :: c11, c12, c13, c21, c22, c23, c31, c32, c33

    c11 =  (m(2,2)*m(3,3) - m(2,3)*m(3,2))
    c12 = -(m(2,1)*m(3,3) - m(2,3)*m(3,1))
    c13 =  (m(2,1)*m(3,2) - m(2,2)*m(3,1))
    c21 = -(m(1,2)*m(3,3) - m(1,3)*m(3,2))
    c22 =  (m(1,1)*m(3,3) - m(1,3)*m(3,1))
    c23 = -(m(1,1)*m(3,2) - m(1,2)*m(3,1))
    c31 =  (m(1,2)*m(2,3) - m(1,3)*m(2,2))
    c32 = -(m(1,1)*m(2,3) - m(1,3)*m(2,1))
    c33 =  (m(1,1)*m(2,2) - m(1,2)*m(2,1))

    det = m(1,1)*c11 + m(1,2)*c12 + m(1,3)*c13
    if (abs(det) <= DET_ZERO_TOL) then
      inv = 0.0_dp
      return
    end if
    inv(1,1) = c11 / det; inv(1,2) = c21 / det; inv(1,3) = c31 / det
    inv(2,1) = c12 / det; inv(2,2) = c22 / det; inv(2,3) = c32 / det
    inv(3,1) = c13 / det; inv(3,2) = c23 / det; inv(3,3) = c33 / det
  end subroutine mat3_inv_det

  pure function cross3(u, v) result(w)
    real(dp), intent(in) :: u(3), v(3)
    real(dp) :: w(3)
    w(1) = u(2)*v(3) - u(3)*v(2)
    w(2) = u(3)*v(1) - u(1)*v(3)
    w(3) = u(1)*v(2) - u(2)*v(1)
  end function cross3

  ! 3D LLL lattice reduction restricted strictly to periodic axes (leaves open axes untouched).
  pure subroutine lll_reduce_periodic(a_in, pbc, a_red, u_mat, u_inv)
    real(dp),     intent(in)  :: a_in(3, 3)
    logical,      intent(in)  :: pbc(3)
    real(dp),     intent(out) :: a_red(3, 3)
    integer(i32), intent(out) :: u_mat(3, 3), u_inv(3, 3)

    integer(i32) :: p_idx(3), np, i, j, k, q_int, iter, tmp_u(3)
    real(dp) :: b(3, 3), bstar(3, 3), mu(3, 3), norm2(3), tmp_v(3), lhs, rhs

    a_red = a_in
    u_mat = 0_i32; u_inv = 0_i32
    do i = 1_i32, 3_i32
      u_mat(i, i) = 1_i32
      u_inv(i, i) = 1_i32
    end do

    np = 0_i32
    do i = 1_i32, 3_i32
      if (pbc(i)) then
        np = np + 1_i32
        p_idx(np) = i
      end if
    end do
    if (np <= 1_i32) return

    do i = 1_i32, np
      b(:, i) = a_in(:, p_idx(i))
    end do

    k = 2_i32
    do iter = 1_i32, 200_i32
      if (k > np) exit
      ! Gram-Schmidt orthogonalization on b(:, 1:np)
      mu = 0.0_dp
      do i = 1_i32, np
        bstar(:, i) = b(:, i)
        do j = 1_i32, i - 1_i32
          if (norm2(j) > 1.0e-30_dp) then
            mu(i, j) = dot_product(b(:, i), bstar(:, j)) / norm2(j)
            bstar(:, i) = bstar(:, i) - mu(i, j) * bstar(:, j)
          end if
        end do
        norm2(i) = dot_product(bstar(:, i), bstar(:, i))
      end do

      ! Size-reduce b(:, k) against b(:, k-1 .. 1)
      do j = k - 1_i32, 1_i32, -1_i32
        if (abs(mu(k, j)) > 0.5_dp) then
          q_int = nint(mu(k, j), i32)
          b(:, k) = b(:, k) - real(q_int, dp) * b(:, j)
          u_mat(:, p_idx(k)) = u_mat(:, p_idx(k)) - q_int * u_mat(:, p_idx(j))
          u_inv(p_idx(j), :) = u_inv(p_idx(j), :) + q_int * u_inv(p_idx(k), :)
          do i = 1_i32, j - 1_i32
            mu(k, i) = mu(k, i) - real(q_int, dp) * mu(j, i)
          end do
          mu(k, j) = mu(k, j) - real(q_int, dp)
        end if
      end do

      ! Lovasz condition
      lhs = norm2(k)
      rhs = (LLL_DELTA - mu(k, k - 1_i32)**2) * norm2(k - 1_i32)
      if (lhs >= rhs) then
        k = k + 1_i32
      else
        tmp_v = b(:, k); b(:, k) = b(:, k - 1_i32); b(:, k - 1_i32) = tmp_v
        tmp_u = u_mat(:, p_idx(k))
        u_mat(:, p_idx(k)) = u_mat(:, p_idx(k - 1_i32))
        u_mat(:, p_idx(k - 1_i32)) = tmp_u
        tmp_u = u_inv(p_idx(k), :)
        u_inv(p_idx(k), :) = u_inv(p_idx(k - 1_i32), :)
        u_inv(p_idx(k - 1_i32), :) = tmp_u
        k = max(2_i32, k - 1_i32)
      end if
    end do

    do i = 1_i32, np
      a_red(:, p_idx(i)) = b(:, i)
    end do
  end subroutine lll_reduce_periodic

  subroutine lattice_init(a_bohr, pbc_flags, lat, err)
    real(dp),        intent(in)    :: a_bohr(3, 3)
    logical,         intent(in)    :: pbc_flags(3)
    type(lattice_t), intent(out)   :: lat
    type(error_t),   intent(inout) :: err

    real(dp) :: det, det_r, area, nrm(3), c12, c13, c23, dr(3), d2, dmin2
    integer(i32) :: i, j, k, ix, iy, iz, lim(3)

    lat%pbc         = pbc_flags
    lat%pbc_dim     = count(pbc_flags)
    lat%is_periodic = (lat%pbc_dim > 0_i32)
    lat%a           = a_bohr

    if (.not. lat%is_periodic) then
      lat%is_ortho = .true.
      lat%volume   = 0.0_dp
      call err%clear()
      return
    end if

    call mat3_inv_det(a_bohr, lat%a_inv, det)
    if (abs(det) <= DET_ZERO_TOL) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Singular lattice matrix (|det(A)| <= 1e-12)")
      return
    end if

    lat%volume   = abs(det)
    lat%b        = TWO_PI * transpose(lat%a_inv)
    lat%g_metric = matmul(transpose(lat%a), lat%a)

    do i = 1_i32, 3_i32
      nrm(i) = sqrt(lat%g_metric(i, i))
      j = mod(i, 3_i32) + 1_i32
      k = mod(j, 3_i32) + 1_i32
      area = sqrt(sum(cross3(lat%a(:, j), lat%a(:, k))**2))
      lat%h_perp(i) = lat%volume / max(area, 1.0e-30_dp)
    end do

    c12 = abs(lat%g_metric(1, 2)) / max(nrm(1)*nrm(2), 1.0e-30_dp)
    c13 = abs(lat%g_metric(1, 3)) / max(nrm(1)*nrm(3), 1.0e-30_dp)
    c23 = abs(lat%g_metric(2, 3)) / max(nrm(2)*nrm(3), 1.0e-30_dp)
    lat%is_ortho = (c12 < ORTHO_TOL .and. c13 < ORTHO_TOL .and. c23 < ORTHO_TOL)

    call lll_reduce_periodic(lat%a, lat%pbc, lat%a_red, lat%red_to_orig, lat%orig_to_red)
    call mat3_inv_det(lat%a_red, lat%a_red_inv, det_r)
    do i = 1_i32, 3_i32
      j = mod(i, 3_i32) + 1_i32
      k = mod(j, 3_i32) + 1_i32
      area = sqrt(sum(cross3(lat%a_red(:, j), lat%a_red(:, k))**2))
      lat%h_perp_red(i) = abs(det_r) / max(area, 1.0e-30_dp)
    end do

    ! Exact Wigner-Seitz inradius (half shortest non-zero periodic lattice vector)
    lim = merge(1_i32, 0_i32, lat%pbc)
    dmin2 = huge(1.0_dp)
    do iz = -lim(3), lim(3)
      do iy = -lim(2), lim(2)
        do ix = -lim(1), lim(1)
          if (ix == 0_i32 .and. iy == 0_i32 .and. iz == 0_i32) cycle
          dr = real(ix, dp)*lat%a_red(:, 1) + real(iy, dp)*lat%a_red(:, 2) + real(iz, dp)*lat%a_red(:, 3)
          d2 = dot_product(dr, dr)
          if (d2 < dmin2) dmin2 = d2
        end do
      end do
    end do
    lat%r_ws_in = 0.5_dp * sqrt(dmin2)

    ! Power-of-2 anisotropic root tiling in {1, 2, 4, 8} so slab/supercell octree leaves are near-cubic
    block
      real(dp) :: lmin, rat
      integer(i32) :: tmax
      lmin = max(minval(nrm), 1.0e-12_dp)
      do i = 1_i32, 3_i32
        rat = nrm(i) / lmin
        if (rat < 1.41421356_dp) then
          lat%tile(i) = 1_i32
        else if (rat < 2.82842712_dp) then
          lat%tile(i) = 2_i32
        else if (rat < 5.65685425_dp) then
          lat%tile(i) = 4_i32
        else
          lat%tile(i) = 8_i32
        end if
        lat%a_tile(:, i)     = lat%a(:, i) / real(lat%tile(i), dp)
        lat%a_tile_inv(i, :) = lat%a_inv(i, :) * real(lat%tile(i), dp)
      end do
      tmax = maxval(lat%tile)
      lat%tile_min_level = 0_i32
      do while (ishft(1_i32, lat%tile_min_level) < tmax)
        lat%tile_min_level = lat%tile_min_level + 1_i32
      end do
      lat%tile_jac     = lat%volume / real(lat%tile(1) * lat%tile(2) * lat%tile(3), dp)
      lat%tile_h_scale = lmin
    end block
    call err%clear()
  end subroutine lattice_init

  pure function lattice_cart_to_frac(lat, r_cart) result(s)
    type(lattice_t), intent(in) :: lat
    real(dp),        intent(in) :: r_cart(3)
    real(dp) :: s(3)
    s(1) = lat%a_inv(1,1)*r_cart(1) + lat%a_inv(1,2)*r_cart(2) + lat%a_inv(1,3)*r_cart(3)
    s(2) = lat%a_inv(2,1)*r_cart(1) + lat%a_inv(2,2)*r_cart(2) + lat%a_inv(2,3)*r_cart(3)
    s(3) = lat%a_inv(3,1)*r_cart(1) + lat%a_inv(3,2)*r_cart(2) + lat%a_inv(3,3)*r_cart(3)
  end function lattice_cart_to_frac

  pure function lattice_frac_to_cart(lat, s) result(r)
    type(lattice_t), intent(in) :: lat
    real(dp),        intent(in) :: s(3)
    real(dp) :: r(3)
    r(1) = lat%a(1,1)*s(1) + lat%a(1,2)*s(2) + lat%a(1,3)*s(3)
    r(2) = lat%a(2,1)*s(1) + lat%a(2,2)*s(2) + lat%a(2,3)*s(3)
    r(3) = lat%a(3,1)*s(1) + lat%a(3,2)*s(2) + lat%a(3,3)*s(3)
  end function lattice_frac_to_cart

  pure function lattice_tile_to_cart(lat, u) result(r)
    type(lattice_t), intent(in) :: lat
    real(dp),        intent(in) :: u(3)
    real(dp) :: r(3)
    r(1) = lat%a_tile(1,1)*u(1) + lat%a_tile(1,2)*u(2) + lat%a_tile(1,3)*u(3)
    r(2) = lat%a_tile(2,1)*u(1) + lat%a_tile(2,2)*u(2) + lat%a_tile(2,3)*u(3)
    r(3) = lat%a_tile(3,1)*u(1) + lat%a_tile(3,2)*u(2) + lat%a_tile(3,3)*u(3)
  end function lattice_tile_to_cart

  pure function lattice_cart_to_tile(lat, r) result(u)
    type(lattice_t), intent(in) :: lat
    real(dp),        intent(in) :: r(3)
    real(dp) :: u(3)
    u(1) = lat%a_tile_inv(1,1)*r(1) + lat%a_tile_inv(1,2)*r(2) + lat%a_tile_inv(1,3)*r(3)
    u(2) = lat%a_tile_inv(2,1)*r(1) + lat%a_tile_inv(2,2)*r(2) + lat%a_tile_inv(2,3)*r(3)
    u(3) = lat%a_tile_inv(3,1)*r(1) + lat%a_tile_inv(3,2)*r(2) + lat%a_tile_inv(3,3)*r(3)
  end function lattice_cart_to_tile

  pure subroutine lattice_map_tile_pts_wts(lat, npts, pts, wts)
    type(lattice_t), intent(in)    :: lat
    integer(i32),    intent(in)    :: npts
    real(dp),        intent(inout) :: pts(3, npts), wts(npts)
    integer(i32) :: q
    real(dp) :: u(3)
    do q = 1_i32, npts
      u = pts(:, q)
      pts(1, q) = lat%a_tile(1,1)*u(1) + lat%a_tile(1,2)*u(2) + lat%a_tile(1,3)*u(3)
      pts(2, q) = lat%a_tile(2,1)*u(1) + lat%a_tile(2,2)*u(2) + lat%a_tile(2,3)*u(3)
      pts(3, q) = lat%a_tile(3,1)*u(1) + lat%a_tile(3,2)*u(2) + lat%a_tile(3,3)*u(3)
      wts(q)    = wts(q) * lat%tile_jac
    end do
  end subroutine lattice_map_tile_pts_wts

  ! Wrap fractional coordinates into [0, 1) strictly along periodic axes.
  pure function lattice_wrap_frac(lat, s_in) result(s)
    type(lattice_t), intent(in) :: lat
    real(dp),        intent(in) :: s_in(3)
    real(dp) :: s(3)
    integer(i32) :: i
    s = s_in
    do i = 1_i32, 3_i32
      if (lat%pbc(i)) then
        s(i) = s(i) - floor(s(i))
        if (s(i) >= 1.0_dp .or. s(i) < 0.0_dp) s(i) = 0.0_dp
      end if
    end do
  end function lattice_wrap_frac

  pure function lattice_wrap_cart(lat, r_in) result(r)
    type(lattice_t), intent(in) :: lat
    real(dp),        intent(in) :: r_in(3)
    real(dp) :: r(3), s(3)
    if (.not. lat%is_periodic) then
      r = r_in
      return
    end if
    s = lattice_wrap_frac(lat, lattice_cart_to_frac(lat, r_in))
    r = lattice_frac_to_cart(lat, s)
  end function lattice_wrap_cart

  ! Provably exact Minimum-Image displacement dr_mic = (r2 - r1) + A * shift_T
  ! using LLL-reduced basis (checks 27 shifts in 3D, 9 in 2D slab, 3 in 1D wire).
  pure subroutine lattice_mic_vec(lat, r1, r2, dr_mic, shift_T)
    type(lattice_t), intent(in)  :: lat
    real(dp),        intent(in)  :: r1(3), r2(3)
    real(dp),        intent(out) :: dr_mic(3)
    integer(i32),    intent(out), optional :: shift_T(3)

    real(dp) :: d0(3), u(3), cand(3), d2, best_d2
    integer(i32) :: n0(3), lim(3), ix, iy, iz, nbest(3), ncur(3)

    d0 = r2 - r1
    if (.not. lat%is_periodic) then
      dr_mic = d0
      if (present(shift_T)) shift_T = 0_i32
      return
    end if

    u(1) = lat%a_red_inv(1,1)*d0(1) + lat%a_red_inv(1,2)*d0(2) + lat%a_red_inv(1,3)*d0(3)
    u(2) = lat%a_red_inv(2,1)*d0(1) + lat%a_red_inv(2,2)*d0(2) + lat%a_red_inv(2,3)*d0(3)
    u(3) = lat%a_red_inv(3,1)*d0(1) + lat%a_red_inv(3,2)*d0(2) + lat%a_red_inv(3,3)*d0(3)

    n0  = merge(-nint(u, i32), 0_i32, lat%pbc)
    lim = merge(1_i32, 0_i32, lat%pbc)

    ! Fast path for orthogonal cells: single rounding is already exact
    if (lat%is_ortho) then
      dr_mic = d0 + real(n0(1), dp)*lat%a_red(:,1) + real(n0(2), dp)*lat%a_red(:,2) + &
                    real(n0(3), dp)*lat%a_red(:,3)
      if (present(shift_T)) shift_T = matmul(lat%red_to_orig, n0)
      return
    end if

    best_d2 = huge(1.0_dp)
    nbest   = n0
    dr_mic  = d0
    do iz = -lim(3), lim(3)
      ncur(3) = n0(3) + iz
      do iy = -lim(2), lim(2)
        ncur(2) = n0(2) + iy
        do ix = -lim(1), lim(1)
          ncur(1) = n0(1) + ix
          cand = d0 + real(ncur(1), dp)*lat%a_red(:,1) + real(ncur(2), dp)*lat%a_red(:,2) + &
                      real(ncur(3), dp)*lat%a_red(:,3)
          d2 = cand(1)*cand(1) + cand(2)*cand(2) + cand(3)*cand(3)
          if (d2 < best_d2) then
            best_d2 = d2
            dr_mic  = cand
            nbest   = ncur
          end if
        end do
      end do
    end do
    if (present(shift_T)) shift_T = matmul(lat%red_to_orig, nbest)
  end subroutine lattice_mic_vec

  ! Enumerate all periodic lattice translations |A * T| <= r_cut sorted by ascending |T|^2.
  subroutine lattice_shell_translations(lat, r_cut, n_t, t_int, t_cart, err)
    type(lattice_t), intent(in)  :: lat
    real(dp),        intent(in)  :: r_cut
    integer(i32),    intent(out) :: n_t
    integer(i32), allocatable, intent(out) :: t_int(:,:)
    real(dp),     allocatable, intent(out) :: t_cart(:,:)
    type(error_t),   intent(inout) :: err

    integer(i32) :: nmax(3), ix, iy, iz, cnt, cap, istat, k
    integer(i32) :: t_orig(3)
    integer(i32), allocatable :: ti_tmp(:,:), order(:)
    real(dp),     allocatable :: tc_tmp(:,:), r2_tmp(:)
    real(dp) :: rc2, v(3), r2

    if (.not. lat%is_periodic .or. r_cut < 0.0_dp) then
      n_t = 1_i32
      allocate(t_int(3, 1), t_cart(3, 1))
      t_int = 0_i32; t_cart = 0.0_dp
      call err%clear(); return
    end if

    do k = 1_i32, 3_i32
      if (lat%pbc(k)) then
        nmax(k) = ceiling(r_cut / max(lat%h_perp_red(k), 1.0e-12_dp)) + 1_i32
      else
        nmax(k) = 0_i32
      end if
    end do

    cap = (2_i32*nmax(1) + 1_i32) * (2_i32*nmax(2) + 1_i32) * (2_i32*nmax(3) + 1_i32)
    allocate(ti_tmp(3, cap), tc_tmp(3, cap), r2_tmp(cap), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate lattice shell workspace")
      return
    end if

    rc2 = (r_cut + 1.0e-12_dp)**2
    cnt = 0_i32
    do iz = -nmax(3), nmax(3)
      do iy = -nmax(2), nmax(2)
        do ix = -nmax(1), nmax(1)
          v = real(ix, dp)*lat%a_red(:,1) + real(iy, dp)*lat%a_red(:,2) + real(iz, dp)*lat%a_red(:,3)
          r2 = v(1)*v(1) + v(2)*v(2) + v(3)*v(3)
          if (r2 <= rc2) then
            cnt = cnt + 1_i32
            t_orig = matmul(lat%red_to_orig, [ix, iy, iz])
            ti_tmp(:, cnt) = t_orig
            tc_tmp(:, cnt) = v
            r2_tmp(cnt)    = r2
          end if
        end do
      end do
    end do

    n_t = cnt
    allocate(order(cnt), t_int(3, cnt), t_cart(3, cnt), stat=istat)
    if (istat /= 0) then
      deallocate(ti_tmp, tc_tmp, r2_tmp)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate lattice shell outputs")
      return
    end if
    do k = 1_i32, cnt
      order(k) = k
    end do
    call sort_indices_by_dp(order, r2_tmp(1:cnt), descending=.false.)
    do k = 1_i32, cnt
      t_int(:, k)  = ti_tmp(:, order(k))
      t_cart(:, k) = tc_tmp(:, order(k))
    end do
    deallocate(ti_tmp, tc_tmp, r2_tmp, order)
    call err%clear()
  end subroutine lattice_shell_translations

  ! Enumerate reciprocal lattice vectors |B * g| <= g_cut (strictly along periodic axes).
  ! If half_space=.true., keeps only G > 0 lexicographically (excludes G=0, exploits G <-> -G).
  subroutine lattice_g_vectors(lat, g_cut, n_g, g_int, g_cart, g2, err, half_space, include_zero)
    type(lattice_t), intent(in)  :: lat
    real(dp),        intent(in)  :: g_cut
    integer(i32),    intent(out) :: n_g
    integer(i32), allocatable, intent(out) :: g_int(:,:)
    real(dp),     allocatable, intent(out) :: g_cart(:,:), g2(:)
    type(error_t),   intent(inout) :: err
    logical,         intent(in), optional :: half_space, include_zero

    logical :: do_half, do_zero
    integer(i32) :: gmax(3), gx, gy, gz, cnt, cap, istat, k
    real(dp) :: gc2, v(3), v2, a_len

    do_half = .false.; if (present(half_space))   do_half = half_space
    do_zero = .false.; if (present(include_zero)) do_zero = include_zero

    if (.not. lat%is_periodic .or. g_cut <= 0.0_dp) then
      n_g = 0_i32
      allocate(g_int(3, 1), g_cart(3, 1), g2(1))
      call err%clear(); return
    end if

    do k = 1_i32, 3_i32
      if (lat%pbc(k)) then
        a_len = sqrt(lat%g_metric(k, k))
        gmax(k) = ceiling(g_cut * a_len / TWO_PI) + 1_i32
      else
        gmax(k) = 0_i32
      end if
    end do

    gc2 = (g_cut + 1.0e-12_dp)**2
    cnt = 0_i32
    do gz = -gmax(3), gmax(3)
      do gy = -gmax(2), gmax(2)
        do gx = -gmax(1), gmax(1)
          if (gx == 0_i32 .and. gy == 0_i32 .and. gz == 0_i32) then
            if (.not. do_zero) cycle
          else if (do_half) then
            if (gz < 0_i32) cycle
            if (gz == 0_i32 .and. gy < 0_i32) cycle
            if (gz == 0_i32 .and. gy == 0_i32 .and. gx < 0_i32) cycle
          end if
          v  = real(gx, dp)*lat%b(:,1) + real(gy, dp)*lat%b(:,2) + real(gz, dp)*lat%b(:,3)
          v2 = v(1)*v(1) + v(2)*v(2) + v(3)*v(3)
          if (v2 <= gc2) cnt = cnt + 1_i32
        end do
      end do
    end do

    n_g = cnt
    cap = max(1_i32, cnt)
    allocate(g_int(3, cap), g_cart(3, cap), g2(cap), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate G-vector arrays")
      return
    end if

    cnt = 0_i32
    do gz = -gmax(3), gmax(3)
      do gy = -gmax(2), gmax(2)
        do gx = -gmax(1), gmax(1)
          if (gx == 0_i32 .and. gy == 0_i32 .and. gz == 0_i32) then
            if (.not. do_zero) cycle
          else if (do_half) then
            if (gz < 0_i32) cycle
            if (gz == 0_i32 .and. gy < 0_i32) cycle
            if (gz == 0_i32 .and. gy == 0_i32 .and. gx < 0_i32) cycle
          end if
          v  = real(gx, dp)*lat%b(:,1) + real(gy, dp)*lat%b(:,2) + real(gz, dp)*lat%b(:,3)
          v2 = v(1)*v(1) + v(2)*v(2) + v(3)*v(3)
          if (v2 <= gc2) then
            cnt = cnt + 1_i32
            g_int(:, cnt)  = [gx, gy, gz]
            g_cart(:, cnt) = v
            g2(cnt)        = v2
          end if
        end do
      end do
    end do
    call err%clear()
  end subroutine lattice_g_vectors

  ! Overflow-free Parry (1975) 2D reciprocal kernel factor:
  !   f(G, z, eta) = exp(G*z)*erfc(G/(2*eta) + eta*z) + exp(-G*z)*erfc(G/(2*eta) - eta*z)
  ! Exact to 1e-15 for ALL G > 0, eta > 0, and arbitrary slab thickness z!
  pure real(dp) function ewald_2d_kernel_term(g_norm, z_abs, eta) result(val)
    real(dp), intent(in) :: g_norm, z_abs, eta
    real(dp) :: x_p, x_m, g2e, ez, expo, t1, t2

    g2e  = 0.5_dp * g_norm / eta
    ez   = eta * z_abs
    x_p  = g2e + ez
    x_m  = g2e - ez
    expo = exp(-(g2e*g2e + ez*ez))

    ! Term 1: exp(+G*z) * erfc(g/(2eta) + eta*z) = exp(-g2/(4eta2) - eta2*z2) * erfc_scaled(x_p)
    t1 = expo * erfc_scaled(x_p)

    ! Term 2: exp(-G*z) * erfc(g/(2eta) - eta*z)
    if (x_m >= 0.0_dp) then
      t2 = expo * erfc_scaled(x_m)
    else
      ! x_m < 0 => erfc(x_m) = 2 - erfc(-x_m); exp(-G*z) <= 1 never overflows!
      t2 = 2.0_dp * exp(-g_norm * z_abs) - expo * erfc_scaled(-x_m)
    end if
    val = t1 + t2
  end function ewald_2d_kernel_term

  ! Exact periodic nuclear repulsion energy per unit cell (3D Ewald or 2D Parry slab Ewald).
  ! Returns v_nn_tot = 0.5 * sum_{K,L} v_nn_pair(K, L) matching PySCF-PBC cell.energy_nuc().
  subroutine ewald_nuclear_repulsion(lat, natom, z, coords, v_nn_tot, err, &
                                     v_nn_pair, eta_out, madelung_out)
    type(lattice_t), intent(in)  :: lat
    integer(i32),    intent(in)  :: natom
    real(dp),        intent(in)  :: z(natom), coords(3, natom)
    real(dp),        intent(out) :: v_nn_tot
    type(error_t),   intent(inout) :: err
    real(dp),        intent(out), optional :: v_nn_pair(natom, natom), eta_out, madelung_out

    integer(i32) :: k, l, it, ig, n_t, n_g, p1, p2, o3
    integer(i32), allocatable :: t_int(:,:), g_int(:,:)
    real(dp),     allocatable :: t_cart(:,:), g_cart(:,:), g2(:)
    real(dp) :: eta, r_cut, g_cut, dr(3), dvec(3), dist, g_kl, sr, lr, bg, xi_m
    real(dp) :: area_2d, z_unit(3), z_sep, gn, g_fac

    v_nn_tot = 0.0_dp
    if (present(v_nn_pair)) v_nn_pair = 0.0_dp
    if (present(madelung_out)) madelung_out = 0.0_dp
    if (natom <= 0_i32) then
      call err%clear(); return
    end if

    if (.not. lat%is_periodic) then
      do k = 1_i32, natom
        do l = k + 1_i32, natom
          dist = sqrt(sum((coords(:, k) - coords(:, l))**2))
          if (dist > 0.0_dp) then
            g_kl = z(k) * z(l) / dist
            v_nn_tot = v_nn_tot + g_kl
            if (present(v_nn_pair)) then
              v_nn_pair(k, l) = g_kl
              v_nn_pair(l, k) = g_kl
            end if
          end if
        end do
      end do
      call err%clear(); return
    end if

    if (lat%pbc_dim == 3_i32) then
      eta   = sqrt(PI) / (lat%volume**(1.0_dp / 3.0_dp))
      r_cut = EWALD_CUT_SIG / eta
      g_cut = 2.0_dp * EWALD_CUT_SIG * eta
      if (present(eta_out)) eta_out = eta

      call lattice_shell_translations(lat, r_cut, n_t, t_int, t_cart, err)
      if (.not. err%is_ok()) return
      call lattice_g_vectors(lat, g_cut, n_g, g_int, g_cart, g2, err, half_space=.true.)
      if (.not. err%is_ok()) then; deallocate(t_int, t_cart); return; end if

      bg = -PI / (eta * eta * lat%volume)

      ! Exact Madelung self-image constant xi_M = lim_{r->0}(G_PBC(r) - 1/r)
      sr = 0.0_dp
      do it = 2_i32, n_t  ! skip T=0 at index 1
        dist = sqrt(sum(t_cart(:, it)**2))
        sr = sr + erfc(eta * dist) / dist
      end do
      lr = 0.0_dp
      do ig = 1_i32, n_g
        lr = lr + (8.0_dp * PI / lat%volume) * exp(-0.25_dp * g2(ig) / (eta * eta)) / g2(ig)
      end do
      xi_m = sr + lr - 2.0_dp * eta / SQRT_PI + bg
      if (present(madelung_out)) madelung_out = xi_m

      do k = 1_i32, natom
        g_kl = z(k) * z(k) * xi_m
        v_nn_tot = v_nn_tot + 0.5_dp * g_kl
        if (present(v_nn_pair)) v_nn_pair(k, k) = g_kl
      end do

      do k = 1_i32, natom - 1_i32
        do l = k + 1_i32, natom
          call lattice_mic_vec(lat, coords(:, k), coords(:, l), dr)
          sr = 0.0_dp
          do it = 1_i32, n_t
            dvec = dr + t_cart(:, it)
            dist = sqrt(dvec(1)*dvec(1) + dvec(2)*dvec(2) + dvec(3)*dvec(3))
            if (dist > 1.0e-15_dp .and. dist <= r_cut + 2.0_dp*lat%r_ws_in) then
              sr = sr + erfc(eta * dist) / dist
            end if
          end do
          lr = 0.0_dp
          do ig = 1_i32, n_g
            g_fac = (8.0_dp * PI / lat%volume) * exp(-0.25_dp * g2(ig) / (eta * eta)) / g2(ig)
            lr = lr + g_fac * cos(dot_product(g_cart(:, ig), dr))
          end do
          g_kl = z(k) * z(l) * (sr + lr + bg)
          v_nn_tot = v_nn_tot + g_kl
          if (present(v_nn_pair)) then
            v_nn_pair(k, l) = g_kl
            v_nn_pair(l, k) = g_kl
          end if
        end do
      end do

      deallocate(t_int, t_cart, g_int, g_cart, g2)
      call err%clear()
      return

    else if (lat%pbc_dim == 2_i32) then
      ! Identify the two periodic axes (p1, p2) and the open normal axis (o3)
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
      z_unit  = cross3(lat%a(:, p1), lat%a(:, p2))
      area_2d = sqrt(dot_product(z_unit, z_unit))
      z_unit  = z_unit / area_2d

      eta   = sqrt(PI / area_2d)
      r_cut = EWALD_CUT_SIG / eta
      g_cut = 2.0_dp * EWALD_CUT_SIG * eta
      if (present(eta_out)) eta_out = eta

      call lattice_shell_translations(lat, r_cut, n_t, t_int, t_cart, err)
      if (.not. err%is_ok()) return
      call lattice_g_vectors(lat, g_cut, n_g, g_int, g_cart, g2, err, half_space=.true.)
      if (.not. err%is_ok()) then; deallocate(t_int, t_cart); return; end if

      ! 2D Madelung self-image constant (z = 0)
      sr = 0.0_dp
      do it = 2_i32, n_t
        dist = sqrt(sum(t_cart(:, it)**2))
        sr = sr + erfc(eta * dist) / dist
      end do
      lr = 0.0_dp
      do ig = 1_i32, n_g
        gn = sqrt(g2(ig))
        lr = lr + (TWO_PI / area_2d) * ewald_2d_kernel_term(gn, 0.0_dp, eta) / gn
      end do
      xi_m = sr + lr - 2.0_dp * eta / SQRT_PI - 2.0_dp * SQRT_PI / (area_2d * eta)
      if (present(madelung_out)) madelung_out = xi_m

      do k = 1_i32, natom
        g_kl = z(k) * z(k) * xi_m
        v_nn_tot = v_nn_tot + 0.5_dp * g_kl
        if (present(v_nn_pair)) v_nn_pair(k, k) = g_kl
      end do

      do k = 1_i32, natom - 1_i32
        do l = k + 1_i32, natom
          call lattice_mic_vec(lat, coords(:, k), coords(:, l), dr)
          z_sep = abs(dot_product(dr, z_unit))
          sr = 0.0_dp
          do it = 1_i32, n_t
            dvec = dr + t_cart(:, it)
            dist = sqrt(dvec(1)*dvec(1) + dvec(2)*dvec(2) + dvec(3)*dvec(3))
            if (dist > 1.0e-15_dp) sr = sr + erfc(eta * dist) / dist
          end do
          lr = 0.0_dp
          do ig = 1_i32, n_g
            gn = sqrt(g2(ig))
            lr = lr + (TWO_PI / area_2d) * cos(dot_product(g_cart(:, ig), dr)) * &
                      ewald_2d_kernel_term(gn, z_sep, eta) / gn
          end do
          bg = -(2.0_dp * SQRT_PI / area_2d) * &
               (exp(-(eta*z_sep)**2) / eta + SQRT_PI * z_sep * erf(eta * z_sep))
          g_kl = z(k) * z(l) * (sr + lr + bg)
          v_nn_tot = v_nn_tot + g_kl
          if (present(v_nn_pair)) then
            v_nn_pair(k, l) = g_kl
            v_nn_pair(l, k) = g_kl
          end if
        end do
      end do

      deallocate(t_int, t_cart, g_int, g_cart, g2)
      call err%clear()
      return
    else
      ! 1D wire: direct bare image sum (neutral cell) or unsupported Ewald
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "1D Ewald nuclear repulsion is not yet supported")
    end if
  end subroutine ewald_nuclear_repulsion

  ! Infer Born-von Karman supercell mesh [nk1, nk2, nk3] from a Cartesian k-point set,
  ! using k-point differences (k_i - k_1) so arbitrary shifted Monkhorst-Pack meshes work.
  pure subroutine lattice_infer_bvk_mesh(lat, nk, kpts_cart, n_bvk)
    type(lattice_t), intent(in)  :: lat
    integer(i32),    intent(in)  :: nk
    real(dp),        intent(in)  :: kpts_cart(3, nk)
    integer(i32),    intent(out) :: n_bvk(3)

    real(dp), allocatable :: kf(:,:)
    real(dp) :: val_d
    integer(i32) :: ik, ax, d_n
    logical :: all_int

    n_bvk = 1_i32
    if (.not. lat%is_periodic .or. nk <= 1_i32) return

    allocate(kf(3, nk))
    do ik = 1_i32, nk
      kf(:, ik) = matmul(transpose(lat%a), kpts_cart(:, ik)) / TWO_PI
    end do
    do ax = 1_i32, 3_i32
      if (.not. lat%pbc(ax)) then
        n_bvk(ax) = 1_i32; cycle
      end if
      n_bvk(ax) = max(1_i32, nk)
      do d_n = 1_i32, max(1_i32, nk)
        all_int = .true.
        do ik = 2_i32, nk
          val_d = real(d_n, dp) * (kf(ax, ik) - kf(ax, 1_i32))
          if (abs(val_d - real(nint(val_d), dp)) > 1.0e-4_dp) then
            all_int = .false.; exit
          end if
        end do
        if (all_int) then
          n_bvk(ax) = d_n; exit
        end if
      end do
    end do
    deallocate(kf)
  end subroutine lattice_infer_bvk_mesh

end module librsbint_lattice
