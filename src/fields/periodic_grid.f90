module librsbint_periodic_grid
  use librsbint_kinds,   only: dp, i32, i64
  use librsbint_errors,  only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_lattice, only: lattice_t, lattice_cart_to_frac, lattice_wrap_frac
  implicit none
  private

  integer(i32), parameter :: H_I(6) = [1, 1, 1, 2, 2, 3]
  integer(i32), parameter :: H_J(6) = [1, 2, 3, 2, 3, 3]

  ! Unified C^2 periodic/slab 3D tricubic B-spline grid (serves volumetric grids AND PW Bloch u_nk).
  ! Supports periodic axes (cyclic B-spline) and open slab axes (mirror-symmetric boundary).
  type, public :: periodic_grid_t
    type(lattice_t) :: lattice
    integer(i32)    :: nx = 0_i32, ny = 0_i32, nz = 0_i32
    logical         :: is_spin_polarized = .false.
    logical         :: ready             = .false.
    real(dp)        :: voxel_volume      = 0.0_dp
    real(dp), allocatable :: val_a(:,:,:)    ! (nx, ny, nz) raw voxel values (rho_a or scalar field)
    real(dp), allocatable :: val_b(:,:,:)    ! (nx, ny, nz) optional rho_b
    real(dp), allocatable :: bspl_a(:,:,:)   ! (nx, ny, nz) cubic B-spline coefficients
    real(dp), allocatable :: bspl_b(:,:,:)
    ! Optional precomputed tau grids (e.g., from plane-wave FFT)
    logical :: has_tau = .false.
    real(dp), allocatable :: tau_bspl_a(:,:,:)
    real(dp), allocatable :: tau_bspl_b(:,:,:)
    ! Optional complex cell-periodic Bloch orbital B-splines u_{nk}(r) = exp(-i k.r) psi_{nk}(r)
    logical :: has_bloch = .false.
    integer(i32) :: nk = 0_i32, nband_a = 0_i32, nband_b = 0_i32
    integer(i32) :: unx = 0_i32, uny = 0_i32, unz = 0_i32
    real(dp),    allocatable :: kpts_cart(:,:)       ! (3, nk)
    real(dp),    allocatable :: k_weights(:)         ! (nk)
    real(dp),    allocatable :: occ_a(:,:), occ_b(:,:) ! (nband, nk)
    complex(dp), allocatable :: u_bspl_a(:,:,:,:,:)  ! (unx, uny, unz, nband_a, nk)
    complex(dp), allocatable :: u_bspl_b(:,:,:,:,:)  ! (unx, uny, unz, nband_b, nk)
  end type periodic_grid_t

  ! Prefactored 1D tridiagonal spline solver (reused across all 2D slices with zero division!)
  type :: bspl1d_factor_t
    integer(i32) :: n = 0_i32
    logical      :: periodic = .true.
    real(dp)     :: gamma = -2.0_dp
    real(dp)     :: denom_sm = 1.0_dp
    real(dp), allocatable :: c_prime(:)  ! superdiagonal factor
    real(dp), allocatable :: inv_d(:)    ! 1 / pivot
    real(dp), allocatable :: z_vec(:)    ! Sherman-Morrison auxiliary vector
  end type bspl1d_factor_t

  public :: periodic_grid_init, periodic_grid_set_tau, periodic_grid_set_bloch
  public :: periodic_grid_eval_scalar_batch, periodic_grid_eval_density_batch
  public :: periodic_grid_eval_bloch_batch

contains

  ! Prefactor 1D cubic B-spline system:
  !   periodic: c_{i-1} + 4 c_i + c_{i+1} = 6 v_i  (cyclic Sherman-Morrison with gamma=-2)
  !   open    : 4 c_1 + 2 c_2 = 6 v_1, ..., 2 c_{n-1} + 4 c_n = 6 v_n (zero-slope mirror)
  subroutine bspl1d_factor_init(n, is_periodic, fac)
    integer(i32), intent(in) :: n
    logical,      intent(in) :: is_periodic
    type(bspl1d_factor_t), intent(out) :: fac
    integer(i32) :: i
    real(dp) :: diag_i, sub_i, sup_i, piv
    real(dp), allocatable :: u_vec(:)

    fac%n        = n
    fac%periodic = is_periodic
    allocate(fac%c_prime(n), fac%inv_d(n))
    if (n <= 1_i32) then
      fac%inv_d = 1.0_dp / 6.0_dp; fac%c_prime = 0.0_dp
      return
    end if

    if (is_periodic) then
      fac%gamma = -2.0_dp
      ! B = A - u v^T where u = [gamma, 0, ..., 1], v = [1, 0, ..., 1/gamma]
      ! B(1,1) = 4 - gamma = 6; B(n,n) = 4 - 1/gamma = 4.5
      diag_i = 4.0_dp - fac%gamma
      fac%inv_d(1)   = 1.0_dp / diag_i
      fac%c_prime(1) = 1.0_dp * fac%inv_d(1)
      do i = 2_i32, n
        diag_i = merge(4.0_dp - 1.0_dp / fac%gamma, 4.0_dp, i == n)
        piv    = diag_i - fac%c_prime(i - 1_i32)
        fac%inv_d(i)   = 1.0_dp / piv
        fac%c_prime(i) = merge(0.0_dp, fac%inv_d(i), i == n)
      end do

      allocate(u_vec(n), fac%z_vec(n))
      u_vec = 0.0_dp; u_vec(1) = fac%gamma; u_vec(n) = 1.0_dp
      ! Solve B * z = u
      fac%z_vec(1) = u_vec(1) * fac%inv_d(1)
      do i = 2_i32, n
        fac%z_vec(i) = (u_vec(i) - fac%z_vec(i - 1_i32)) * fac%inv_d(i)
      end do
      do i = n - 1_i32, 1_i32, -1_i32
        fac%z_vec(i) = fac%z_vec(i) - fac%c_prime(i) * fac%z_vec(i + 1_i32)
      end do
      fac%denom_sm = 1.0_dp + fac%z_vec(1) + fac%z_vec(n) / fac%gamma
      deallocate(u_vec)
    else
      fac%inv_d(1)   = 1.0_dp / 4.0_dp
      fac%c_prime(1) = 2.0_dp * fac%inv_d(1)
      do i = 2_i32, n
        sub_i = merge(2.0_dp, 1.0_dp, i == n)
        sup_i = merge(0.0_dp, 1.0_dp, i == n)
        piv   = 4.0_dp - sub_i * fac%c_prime(i - 1_i32)
        fac%inv_d(i)   = 1.0_dp / piv
        fac%c_prime(i) = sup_i * fac%inv_d(i)
      end do
    end if
  end subroutine bspl1d_factor_init

  pure subroutine bspl1d_solve_dp(fac, rhs, sol)
    type(bspl1d_factor_t), intent(in)  :: fac
    real(dp),              intent(in)  :: rhs(fac%n)
    real(dp),              intent(out) :: sol(fac%n)
    integer(i32) :: i, n
    real(dp) :: factor, sub_i

    n = fac%n
    if (n <= 1_i32) then
      sol(1) = rhs(1)
      return
    end if
    sol(1) = 6.0_dp * rhs(1) * fac%inv_d(1)
    if (fac%periodic) then
      do i = 2_i32, n
        sol(i) = (6.0_dp * rhs(i) - sol(i - 1_i32)) * fac%inv_d(i)
      end do
      do i = n - 1_i32, 1_i32, -1_i32
        sol(i) = sol(i) - fac%c_prime(i) * sol(i + 1_i32)
      end do
      factor = (sol(1) + sol(n) / fac%gamma) / fac%denom_sm
      sol = sol - factor * fac%z_vec
    else
      do i = 2_i32, n
        sub_i  = merge(2.0_dp, 1.0_dp, i == n)
        sol(i) = (6.0_dp * rhs(i) - sub_i * sol(i - 1_i32)) * fac%inv_d(i)
      end do
      do i = n - 1_i32, 1_i32, -1_i32
        sol(i) = sol(i) - fac%c_prime(i) * sol(i + 1_i32)
      end do
    end if
  end subroutine bspl1d_solve_dp

  pure subroutine bspl1d_solve_z(fac, rhs, sol)
    type(bspl1d_factor_t), intent(in)  :: fac
    complex(dp),           intent(in)  :: rhs(fac%n)
    complex(dp),           intent(out) :: sol(fac%n)
    integer(i32) :: i, n
    complex(dp) :: factor
    real(dp) :: sub_i

    n = fac%n
    if (n <= 1_i32) then
      sol(1) = rhs(1)
      return
    end if
    sol(1) = 6.0_dp * rhs(1) * fac%inv_d(1)
    if (fac%periodic) then
      do i = 2_i32, n
        sol(i) = (6.0_dp * rhs(i) - sol(i - 1_i32)) * fac%inv_d(i)
      end do
      do i = n - 1_i32, 1_i32, -1_i32
        sol(i) = sol(i) - fac%c_prime(i) * sol(i + 1_i32)
      end do
      factor = (sol(1) + sol(n) / fac%gamma) / fac%denom_sm
      sol = sol - factor * fac%z_vec
    else
      do i = 2_i32, n
        sub_i  = merge(2.0_dp, 1.0_dp, i == n)
        sol(i) = (6.0_dp * rhs(i) - sub_i * sol(i - 1_i32)) * fac%inv_d(i)
      end do
      do i = n - 1_i32, 1_i32, -1_i32
        sol(i) = sol(i) - fac%c_prime(i) * sol(i + 1_i32)
      end do
    end if
  end subroutine bspl1d_solve_z

  ! OpenMP-parallel 3D separable cubic B-spline prefilter (real).
  subroutine prefilter_3d_dp(nx, ny, nz, pbc, val, coeff)
    integer(i32), intent(in)  :: nx, ny, nz
    logical,      intent(in)  :: pbc(3)
    real(dp),     intent(in)  :: val(nx, ny, nz)
    real(dp),     intent(out) :: coeff(nx, ny, nz)
    type(bspl1d_factor_t) :: fx, fy, fz
    real(dp), allocatable :: tmp(:), out1(:)
    integer(i32) :: ix, iy, iz

    call bspl1d_factor_init(nx, pbc(1), fx)
    call bspl1d_factor_init(ny, pbc(2), fy)
    call bspl1d_factor_init(nz, pbc(3), fz)

    !$omp parallel default(none) shared(nx, ny, nz, val, coeff, fx) private(iy, iz, out1)
    allocate(out1(nx))
    !$omp do collapse(2) schedule(static)
    do iz = 1_i32, nz
      do iy = 1_i32, ny
        call bspl1d_solve_dp(fx, val(:, iy, iz), out1)
        coeff(:, iy, iz) = out1
      end do
    end do
    !$omp end do
    deallocate(out1)
    !$omp end parallel

    !$omp parallel default(none) shared(nx, ny, nz, coeff, fy) private(ix, iz, tmp, out1)
    allocate(tmp(ny), out1(ny))
    !$omp do collapse(2) schedule(static)
    do iz = 1_i32, nz
      do ix = 1_i32, nx
        tmp = coeff(ix, :, iz)
        call bspl1d_solve_dp(fy, tmp, out1)
        coeff(ix, :, iz) = out1
      end do
    end do
    !$omp end do
    deallocate(tmp, out1)
    !$omp end parallel

    !$omp parallel default(none) shared(nx, ny, nz, coeff, fz) private(ix, iy, tmp, out1)
    allocate(tmp(nz), out1(nz))
    !$omp do collapse(2) schedule(static)
    do iy = 1_i32, ny
      do ix = 1_i32, nx
        tmp = coeff(ix, iy, :)
        call bspl1d_solve_dp(fz, tmp, out1)
        coeff(ix, iy, :) = out1
      end do
    end do
    !$omp end do
    deallocate(tmp, out1)
    !$omp end parallel
  end subroutine prefilter_3d_dp

  ! OpenMP-parallel 3D separable cubic B-spline prefilter (complex).
  subroutine prefilter_3d_z(nx, ny, nz, pbc, val, coeff)
    integer(i32), intent(in)  :: nx, ny, nz
    logical,      intent(in)  :: pbc(3)
    complex(dp),  intent(in)  :: val(nx, ny, nz)
    complex(dp),  intent(out) :: coeff(nx, ny, nz)
    type(bspl1d_factor_t) :: fx, fy, fz
    complex(dp), allocatable :: tmp(:), out1(:)
    integer(i32) :: ix, iy, iz

    call bspl1d_factor_init(nx, pbc(1), fx)
    call bspl1d_factor_init(ny, pbc(2), fy)
    call bspl1d_factor_init(nz, pbc(3), fz)

    !$omp parallel default(none) shared(nx, ny, nz, val, coeff, fx) private(iy, iz, out1)
    allocate(out1(nx))
    !$omp do collapse(2) schedule(static)
    do iz = 1_i32, nz
      do iy = 1_i32, ny
        call bspl1d_solve_z(fx, val(:, iy, iz), out1)
        coeff(:, iy, iz) = out1
      end do
    end do
    !$omp end do
    deallocate(out1)
    !$omp end parallel

    !$omp parallel default(none) shared(nx, ny, nz, coeff, fy) private(ix, iz, tmp, out1)
    allocate(tmp(ny), out1(ny))
    !$omp do collapse(2) schedule(static)
    do iz = 1_i32, nz
      do ix = 1_i32, nx
        tmp = coeff(ix, :, iz)
        call bspl1d_solve_z(fy, tmp, out1)
        coeff(ix, :, iz) = out1
      end do
    end do
    !$omp end do
    deallocate(tmp, out1)
    !$omp end parallel

    !$omp parallel default(none) shared(nx, ny, nz, coeff, fz) private(ix, iy, tmp, out1)
    allocate(tmp(nz), out1(nz))
    !$omp do collapse(2) schedule(static)
    do iy = 1_i32, ny
      do ix = 1_i32, nx
        tmp = coeff(ix, iy, :)
        call bspl1d_solve_z(fz, tmp, out1)
        coeff(ix, iy, :) = out1
      end do
    end do
    !$omp end do
    deallocate(tmp, out1)
    !$omp end parallel
  end subroutine prefilter_3d_z

  pure subroutine bspl3_weights_and_idx(s_in, n, is_per, idx, w0, w1, w2)
    real(dp),     intent(in)  :: s_in
    integer(i32), intent(in)  :: n
    logical,      intent(in)  :: is_per
    integer(i32), intent(out) :: idx(4)
    real(dp),     intent(out) :: w0(4), w1(4), w2(4)

    real(dp) :: s, u, t, t2, t3, omt, omt2, rn, rn2
    integer(i32) :: i0, k, raw

    if (is_per) then
      s = s_in - floor(s_in)
      if (s >= 1.0_dp .or. s < 0.0_dp) s = 0.0_dp
      u  = s * real(n, dp)
      i0 = int(floor(u), i32)
      t  = u - real(i0, dp)
      do k = 1_i32, 4_i32
        idx(k) = modulo(i0 + k - 2_i32, n) + 1_i32
      end do
      rn = real(n, dp)
    else
      s  = max(0.0_dp, min(1.0_dp, s_in))
      u  = s * real(max(1_i32, n - 1_i32), dp)
      i0 = min(max(0_i32, int(floor(u), i32)), max(0_i32, n - 2_i32))
      t  = u - real(i0, dp)
      do k = 1_i32, 4_i32
        raw = i0 + k - 1_i32
        ! Mirror reflection at open slab boundary matching zero-slope prefilter
        if (raw < 1_i32) raw = 2_i32 - raw
        if (raw > n)     raw = 2_i32 * n - raw
        idx(k) = max(1_i32, min(n, raw))
      end do
      rn = real(max(1_i32, n - 1_i32), dp)
    end if

    t2   = t * t
    t3   = t2 * t
    omt  = 1.0_dp - t
    omt2 = omt * omt
    rn2  = rn * rn

    w0(1) = (omt2 * omt) / 6.0_dp
    w0(2) = (3.0_dp * t3 - 6.0_dp * t2 + 4.0_dp) / 6.0_dp
    w0(3) = (-3.0_dp * t3 + 3.0_dp * t2 + 3.0_dp * t + 1.0_dp) / 6.0_dp
    w0(4) = t3 / 6.0_dp

    w1(1) = (-0.5_dp * omt2) * rn
    w1(2) = (1.5_dp * t2 - 2.0_dp * t) * rn
    w1(3) = (-1.5_dp * t2 + t + 0.5_dp) * rn
    w1(4) = (0.5_dp * t2) * rn

    w2(1) = omt * rn2
    w2(2) = (3.0_dp * t - 2.0_dp) * rn2
    w2(3) = (1.0_dp - 3.0_dp * t) * rn2
    w2(4) = t * rn2
  end subroutine bspl3_weights_and_idx

  ! Fused single-point C^2 tricubic B-spline evaluator (value + optional Cartesian grad & Hessian).
  pure subroutine eval_bspl_point_dp(nx, ny, nz, lat, c, r_cart, val, grad, hess, need_g, need_h)
    integer(i32),    intent(in)  :: nx, ny, nz
    type(lattice_t), intent(in)  :: lat
    real(dp),        intent(in)  :: c(nx, ny, nz), r_cart(3)
    logical,         intent(in)  :: need_g, need_h
    real(dp),        intent(out) :: val, grad(3), hess(6)

    real(dp) :: s(3), wx0(4), wx1(4), wx2(4), wy0(4), wy1(4), wy2(4), wz0(4), wz1(4), wz2(4)
    integer(i32) :: ix(4), iy(4), iz(4), a, b, d, cc, r1, r2
    real(dp) :: fx0, fx1, fx2, fy0, fy1, fy2, fxy, cv
    real(dp) :: v0, gs(3), hs(3, 3), htmp(3, 3), ainv(3, 3)

    s = lattice_cart_to_frac(lat, r_cart)
    call bspl3_weights_and_idx(s(1), nx, lat%pbc(1), ix, wx0, wx1, wx2)
    call bspl3_weights_and_idx(s(2), ny, lat%pbc(2), iy, wy0, wy1, wy2)
    call bspl3_weights_and_idx(s(3), nz, lat%pbc(3), iz, wz0, wz1, wz2)

    v0 = 0.0_dp; gs = 0.0_dp; hs = 0.0_dp
    if (.not. need_g .and. .not. need_h) then
      do d = 1_i32, 4_i32
        fy0 = 0.0_dp
        do b = 1_i32, 4_i32
          fx0 = wx0(1)*c(ix(1), iy(b), iz(d)) + wx0(2)*c(ix(2), iy(b), iz(d)) + &
                wx0(3)*c(ix(3), iy(b), iz(d)) + wx0(4)*c(ix(4), iy(b), iz(d))
          fy0 = fy0 + wy0(b) * fx0
        end do
        v0 = v0 + wz0(d) * fy0
      end do
      val = v0; grad = 0.0_dp; hess = 0.0_dp
      return
    end if

    do d = 1_i32, 4_i32
      fy0 = 0.0_dp; fy1 = 0.0_dp; fy2 = 0.0_dp; fxy = 0.0_dp
      ! Accumulate x- and y-contractions on slice iz(d)
      block
        real(dp) :: gy0, gy1, gxx, gyy
        gy0 = 0.0_dp; gy1 = 0.0_dp; gxx = 0.0_dp; gyy = 0.0_dp
        do b = 1_i32, 4_i32
          fx0 = 0.0_dp; fx1 = 0.0_dp; fx2 = 0.0_dp
          do a = 1_i32, 4_i32
            cv  = c(ix(a), iy(b), iz(d))
            fx0 = fx0 + wx0(a) * cv
            fx1 = fx1 + wx1(a) * cv
            if (need_h) fx2 = fx2 + wx2(a) * cv
          end do
          fy0 = fy0 + wy0(b) * fx0
          gy0 = gy0 + wy0(b) * fx1
          gy1 = gy1 + wy1(b) * fx0
          if (need_h) then
            gxx = gxx + wy0(b) * fx2
            fxy = fxy + wy1(b) * fx1
            gyy = gyy + wy2(b) * fx0
          end if
        end do
        v0    = v0    + wz0(d) * fy0
        gs(1) = gs(1) + wz0(d) * gy0
        gs(2) = gs(2) + wz0(d) * gy1
        gs(3) = gs(3) + wz1(d) * fy0
        if (need_h) then
          hs(1, 1) = hs(1, 1) + wz0(d) * gxx
          hs(1, 2) = hs(1, 2) + wz0(d) * fxy
          hs(1, 3) = hs(1, 3) + wz1(d) * gy0
          hs(2, 2) = hs(2, 2) + wz0(d) * gyy
          hs(2, 3) = hs(2, 3) + wz1(d) * gy1
          hs(3, 3) = hs(3, 3) + wz2(d) * fy0
        end if
      end block
    end do

    val  = v0
    ainv = lat%a_inv
    ! grad_cart = A^{-T} * grad_frac
    grad(1) = ainv(1,1)*gs(1) + ainv(2,1)*gs(2) + ainv(3,1)*gs(3)
    grad(2) = ainv(1,2)*gs(1) + ainv(2,2)*gs(2) + ainv(3,2)*gs(3)
    grad(3) = ainv(1,3)*gs(1) + ainv(2,3)*gs(2) + ainv(3,3)*gs(3)

    if (need_h) then
      hs(2, 1) = hs(1, 2); hs(3, 1) = hs(1, 3); hs(3, 2) = hs(2, 3)
      ! H_cart = A^{-T} * H_frac * A^{-1}
      htmp = matmul(hs, ainv)
      do cc = 1_i32, 6_i32
        r1 = H_I(cc); r2 = H_J(cc)
        hess(cc) = ainv(1, r1)*htmp(1, r2) + ainv(2, r1)*htmp(2, r2) + ainv(3, r1)*htmp(3, r2)
      end do
    else
      hess = 0.0_dp
    end if
  end subroutine eval_bspl_point_dp

  subroutine periodic_grid_init(lat, nx, ny, nz, val_a, grid, err, val_b)
    type(lattice_t),       intent(in)    :: lat
    integer(i32),          intent(in)    :: nx, ny, nz
    real(dp),              intent(in)    :: val_a(nx, ny, nz)
    type(periodic_grid_t), intent(out)   :: grid
    type(error_t),         intent(inout) :: err
    real(dp),              intent(in), optional :: val_b(nx, ny, nz)
    integer(i32) :: istat

    if (.not. lat%is_periodic .or. nx < 3_i32 .or. ny < 3_i32 .or. nz < 3_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Periodic grid requires periodic lattice and dims >= 3")
      return
    end if
    grid%lattice           = lat
    grid%nx                = nx
    grid%ny                = ny
    grid%nz                = nz
    grid%voxel_volume      = lat%volume / real(int(nx, i64) * int(ny, i64) * int(nz, i64), dp)
    grid%is_spin_polarized = present(val_b)

    allocate(grid%val_a(nx, ny, nz), grid%bspl_a(nx, ny, nz), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate periodic_grid_t arrays")
      return
    end if
    grid%val_a = val_a
    call prefilter_3d_dp(nx, ny, nz, lat%pbc, val_a, grid%bspl_a)

    if (present(val_b)) then
      allocate(grid%val_b(nx, ny, nz), grid%bspl_b(nx, ny, nz), stat=istat)
      if (istat /= 0) then
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate spin-beta periodic_grid_t arrays")
        return
      end if
      grid%val_b = val_b
      call prefilter_3d_dp(nx, ny, nz, lat%pbc, val_b, grid%bspl_b)
    end if
    grid%ready = .true.
    call err%clear()
  end subroutine periodic_grid_init

  subroutine periodic_grid_set_tau(grid, tau_a, err, tau_b)
    type(periodic_grid_t), intent(inout) :: grid
    real(dp),              intent(in)    :: tau_a(grid%nx, grid%ny, grid%nz)
    type(error_t),         intent(inout) :: err
    real(dp),              intent(in), optional :: tau_b(grid%nx, grid%ny, grid%nz)
    integer(i32) :: istat

    if (.not. grid%ready) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Initialize periodic_grid_t before attaching tau")
      return
    end if
    if (allocated(grid%tau_bspl_a)) deallocate(grid%tau_bspl_a)
    if (allocated(grid%tau_bspl_b)) deallocate(grid%tau_bspl_b)
    allocate(grid%tau_bspl_a(grid%nx, grid%ny, grid%nz), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate tau_bspl_a")
      return
    end if
    call prefilter_3d_dp(grid%nx, grid%ny, grid%nz, grid%lattice%pbc, tau_a, grid%tau_bspl_a)
    if (present(tau_b)) then
      allocate(grid%tau_bspl_b(grid%nx, grid%ny, grid%nz), stat=istat)
      if (istat /= 0) then
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate tau_bspl_b")
        return
      end if
      call prefilter_3d_dp(grid%nx, grid%ny, grid%nz, grid%lattice%pbc, tau_b, grid%tau_bspl_b)
    end if
    grid%has_tau = .true.
    call err%clear()
  end subroutine periodic_grid_set_tau

  ! Attach pre-FFTed cell-periodic Bloch orbitals u_{nk}(s) on (unx, uny, unz) and prefilter to B-splines.
  subroutine periodic_grid_set_bloch(grid, unx, uny, unz, nk, nband_a, kpts_cart, k_weights, &
                                     occ_a, u_a, err, nband_b, occ_b, u_b)
    type(periodic_grid_t), intent(inout) :: grid
    integer(i32),          intent(in)    :: unx, uny, unz, nk, nband_a
    real(dp),              intent(in)    :: kpts_cart(3, nk), k_weights(nk), occ_a(nband_a, nk)
    complex(dp),           intent(in)    :: u_a(unx, uny, unz, nband_a, nk)
    type(error_t),         intent(inout) :: err
    integer(i32),          intent(in), optional :: nband_b
    real(dp),              intent(in), optional :: occ_b(:,:)
    complex(dp),           intent(in), optional :: u_b(:,:,:,:,:)

    integer(i32) :: ik, ib, nb_b, istat

    if (.not. grid%ready .or. nk <= 0_i32 .or. nband_a <= 0_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid periodic_grid_set_bloch arguments")
      return
    end if
    if (allocated(grid%kpts_cart)) deallocate(grid%kpts_cart, grid%k_weights, grid%occ_a, grid%u_bspl_a)
    if (allocated(grid%occ_b))     deallocate(grid%occ_b, grid%u_bspl_b)

    grid%nk = nk; grid%nband_a = nband_a
    grid%unx = unx; grid%uny = uny; grid%unz = unz
    allocate(grid%kpts_cart(3, nk), grid%k_weights(nk), grid%occ_a(nband_a, nk), &
             grid%u_bspl_a(unx, uny, unz, nband_a, nk), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate Bloch B-spline arrays")
      return
    end if
    grid%kpts_cart = kpts_cart
    grid%k_weights = k_weights
    grid%occ_a     = occ_a
    do ik = 1_i32, nk
      do ib = 1_i32, nband_a
        call prefilter_3d_z(unx, uny, unz, grid%lattice%pbc, u_a(:, :, :, ib, ik), &
                            grid%u_bspl_a(:, :, :, ib, ik))
      end do
    end do

    if (present(nband_b) .and. present(occ_b) .and. present(u_b)) then
      nb_b = nband_b
      grid%nband_b = nb_b
      allocate(grid%occ_b(nb_b, nk), grid%u_bspl_b(unx, uny, unz, nb_b, nk), stat=istat)
      if (istat /= 0) then
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate spin-beta Bloch B-spline arrays")
        return
      end if
      grid%occ_b = occ_b(1:nb_b, 1:nk)
      do ik = 1_i32, nk
        do ib = 1_i32, nb_b
          call prefilter_3d_z(unx, uny, unz, grid%lattice%pbc, u_b(:, :, :, ib, ik), &
                              grid%u_bspl_b(:, :, :, ib, ik))
        end do
      end do
    else
      grid%nband_b = 0_i32
    end if
    grid%has_bloch = .true.
    call err%clear()
  end subroutine periodic_grid_set_bloch

  ! Evaluate primary scalar field (total rho if spin-polarized, else val_a) at batch of Cartesian points.
  subroutine periodic_grid_eval_scalar_batch(grid, pts, val, grad, hess)
    type(periodic_grid_t), intent(in)  :: grid
    real(dp),              intent(in)  :: pts(:,:)
    real(dp),              intent(out) :: val(:)
    real(dp),              intent(out), optional :: grad(:,:), hess(:,:)
    integer(i32) :: npts, q
    logical :: ng, nh
    real(dp) :: va, vb, ga(3), gb(3), ha(6), hb(6)

    npts = size(pts, 2, kind=i32)
    ng   = present(grad)
    nh   = present(hess)
    do q = 1_i32, npts
      call eval_bspl_point_dp(grid%nx, grid%ny, grid%nz, grid%lattice, grid%bspl_a, pts(:, q), &
                              va, ga, ha, ng, nh)
      if (grid%is_spin_polarized) then
        call eval_bspl_point_dp(grid%nx, grid%ny, grid%nz, grid%lattice, grid%bspl_b, pts(:, q), &
                                vb, gb, hb, ng, nh)
        val(q) = va + vb
        if (ng) grad(:, q) = ga + gb
        if (nh) hess(:, q) = ha + hb
      else
        val(q) = va
        if (ng) grad(:, q) = ga
        if (nh) hess(:, q) = ha
      end if
    end do
  end subroutine periodic_grid_eval_scalar_batch

  ! Evaluate spin-resolved density, grad, tau, lap, hess from periodic_grid_t (thread-safe).
  subroutine periodic_grid_eval_density_batch(grid, pts, rho_a, rho_b, &
                                              grad_a, grad_b, tau_a, tau_b, lap_a, lap_b, &
                                              hess_tot, hess_a, hess_b, grad_tau_a, grad_tau_b)
    type(periodic_grid_t), intent(in)  :: grid
    real(dp),              intent(in)  :: pts(:,:)
    real(dp),              intent(out) :: rho_a(:), rho_b(:)
    real(dp),              intent(out), optional :: grad_a(:,:), grad_b(:,:), tau_a(:), tau_b(:)
    real(dp),              intent(out), optional :: lap_a(:), lap_b(:), hess_tot(:,:)
    real(dp),              intent(out), optional :: hess_a(:,:), hess_b(:,:), grad_tau_a(:,:), grad_tau_b(:,:)

    integer(i32) :: npts, q
    logical :: ng, nh, nt, ngt
    real(dp) :: va, vb, ga(3), gb(3), ha(6), hb(6), ta, tb, gta(3), gtb(3), hdum(6)

    npts = size(pts, 2, kind=i32)
    ng   = present(grad_a) .or. present(grad_b)
    nh   = present(lap_a) .or. present(lap_b) .or. present(hess_tot) .or. present(hess_a) .or. present(hess_b)
    nt   = present(tau_a) .or. present(tau_b) .or. present(grad_tau_a) .or. present(grad_tau_b)
    ngt  = present(grad_tau_a) .or. present(grad_tau_b)

    do q = 1_i32, npts
      call eval_bspl_point_dp(grid%nx, grid%ny, grid%nz, grid%lattice, grid%bspl_a, pts(:, q), &
                              va, ga, ha, ng, nh)
      if (grid%is_spin_polarized) then
        call eval_bspl_point_dp(grid%nx, grid%ny, grid%nz, grid%lattice, grid%bspl_b, pts(:, q), &
                                vb, gb, hb, ng, nh)
        rho_a(q) = max(0.0_dp, va)
        rho_b(q) = max(0.0_dp, vb)
      else
        rho_a(q) = max(0.0_dp, 0.5_dp * va)
        rho_b(q) = rho_a(q)
        ga = 0.5_dp * ga; gb = ga
        ha = 0.5_dp * ha; hb = ha
      end if

      if (present(grad_a))   grad_a(:, q)   = ga
      if (present(grad_b))   grad_b(:, q)   = gb
      if (present(lap_a))    lap_a(q)       = ha(1) + ha(4) + ha(6)
      if (present(lap_b))    lap_b(q)       = hb(1) + hb(4) + hb(6)
      if (present(hess_a))   hess_a(:, q)   = ha
      if (present(hess_b))   hess_b(:, q)   = hb
      if (present(hess_tot)) hess_tot(:, q) = ha + hb

      if (nt) then
        if (grid%has_tau) then
          call eval_bspl_point_dp(grid%nx, grid%ny, grid%nz, grid%lattice, grid%tau_bspl_a, pts(:, q), &
                                  ta, gta, hdum, ngt, .false.)
          if (allocated(grid%tau_bspl_b)) then
            call eval_bspl_point_dp(grid%nx, grid%ny, grid%nz, grid%lattice, grid%tau_bspl_b, pts(:, q), &
                                    tb, gtb, hdum, ngt, .false.)
          else
            ta  = 0.5_dp * ta;  tb  = ta
            gta = 0.5_dp * gta; gtb = gta
          end if
          if (present(tau_a))      tau_a(q)         = max(0.0_dp, ta)
          if (present(tau_b))      tau_b(q)         = max(0.0_dp, tb)
          if (present(grad_tau_a)) grad_tau_a(:, q) = gta
          if (present(grad_tau_b)) grad_tau_b(:, q) = gtb
        else
          if (present(tau_a))      tau_a(q)         = 0.0_dp
          if (present(tau_b))      tau_b(q)         = 0.0_dp
          if (present(grad_tau_a)) grad_tau_a(:, q) = 0.0_dp
          if (present(grad_tau_b)) grad_tau_b(:, q) = 0.0_dp
        end if
      end if
    end do
  end subroutine periodic_grid_eval_density_batch

  ! Evaluate complex Bloch orbitals psi_{n,k}(r_q) = exp(i k.r_q) * u_{n,k}(s_q) in O(64) FLOPs/pt.
  subroutine periodic_grid_eval_bloch_batch(grid, spin, ik, pts, psi_out)
    type(periodic_grid_t), intent(in)  :: grid
    integer(i32),          intent(in)  :: spin, ik
    real(dp),              intent(in)  :: pts(:,:)
    complex(dp),           intent(out) :: psi_out(:,:)  ! (npts, nband)

    integer(i32) :: npts, nband, q, ib, ix(4), iy(4), iz(4), b, d
    real(dp) :: s(3), wx0(4), wy0(4), wz0(4), dum1(4), dum2(4), kr
    complex(dp) :: phase, fx0, fy0, v0

    npts = size(pts, 2, kind=i32)
    if (spin == 2_i32 .and. allocated(grid%u_bspl_b)) then
      nband = grid%nband_b
    else
      nband = grid%nband_a
    end if
    if (npts <= 0_i32 .or. nband <= 0_i32) return

    do q = 1_i32, npts
      s = lattice_cart_to_frac(grid%lattice, pts(:, q))
      call bspl3_weights_and_idx(s(1), grid%unx, grid%lattice%pbc(1), ix, wx0, dum1, dum2)
      call bspl3_weights_and_idx(s(2), grid%uny, grid%lattice%pbc(2), iy, wy0, dum1, dum2)
      call bspl3_weights_and_idx(s(3), grid%unz, grid%lattice%pbc(3), iz, wz0, dum1, dum2)
      kr    = dot_product(grid%kpts_cart(:, ik), pts(:, q))
      phase = cmplx(cos(kr), sin(kr), dp)

      if (spin == 2_i32 .and. allocated(grid%u_bspl_b)) then
        do ib = 1_i32, nband
          v0 = (0.0_dp, 0.0_dp)
          do d = 1_i32, 4_i32
            fy0 = (0.0_dp, 0.0_dp)
            do b = 1_i32, 4_i32
              fx0 = wx0(1)*grid%u_bspl_b(ix(1), iy(b), iz(d), ib, ik) + &
                    wx0(2)*grid%u_bspl_b(ix(2), iy(b), iz(d), ib, ik) + &
                    wx0(3)*grid%u_bspl_b(ix(3), iy(b), iz(d), ib, ik) + &
                    wx0(4)*grid%u_bspl_b(ix(4), iy(b), iz(d), ib, ik)
              fy0 = fy0 + wy0(b) * fx0
            end do
            v0 = v0 + wz0(d) * fy0
          end do
          psi_out(q, ib) = phase * v0
        end do
      else
        do ib = 1_i32, nband
          v0 = (0.0_dp, 0.0_dp)
          do d = 1_i32, 4_i32
            fy0 = (0.0_dp, 0.0_dp)
            do b = 1_i32, 4_i32
              fx0 = wx0(1)*grid%u_bspl_a(ix(1), iy(b), iz(d), ib, ik) + &
                    wx0(2)*grid%u_bspl_a(ix(2), iy(b), iz(d), ib, ik) + &
                    wx0(3)*grid%u_bspl_a(ix(3), iy(b), iz(d), ib, ik) + &
                    wx0(4)*grid%u_bspl_a(ix(4), iy(b), iz(d), ib, ik)
              fy0 = fy0 + wy0(b) * fx0
            end do
            v0 = v0 + wz0(d) * fy0
          end do
          psi_out(q, ib) = phase * v0
        end do
      end if
    end do
  end subroutine periodic_grid_eval_bloch_batch

end module librsbint_periodic_grid
