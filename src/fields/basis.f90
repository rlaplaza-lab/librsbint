module librsbint_basis
  use librsbint_kinds,     only: dp, i32, i64
  use librsbint_constants, only: PI, FOUR_PI, DEFAULT_NUC_H_TARGET
  use librsbint_errors,    only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_lattice,   only: lattice_t, lattice_shell_translations
  implicit none
  private

  integer(i32), parameter, public :: MAX_ANG_MOM = 4_i32

  ! Normalization conventions for shell_t%rad_coeffs
  integer(i32), parameter, public :: NORM_PYSCF_RADIAL = 0_i32  ! rad_coeffs already include radial gto_norm(l, alpha)
  integer(i32), parameter, public :: NORM_RAW_UNIT     = 1_i32  ! raw contraction coeffs; normalize radially on build

  type, public :: shell_t
    integer(i32) :: center_idx   = 0_i32   ! 1-based atom index
    integer(i32) :: ang_mom      = 0_i32   ! 0=s, 1=p, 2=d, 3=f, 4=g
    logical      :: is_spherical = .true.
    integer(i32) :: nprim        = 0_i32
    integer(i32) :: ao_offset    = 0_i32   ! 1-based start index in global AO list
    integer(i32) :: nao_shell    = 0_i32   ! 2l+1 (sph) or (l+1)(l+2)/2 (cart)
    real(dp)     :: max_radius   = 0.0_dp  ! conservative Gaussian screening radius
    real(dp)     :: alpha_min    = 0.0_dp
    real(dp), allocatable :: exps(:)
    real(dp), allocatable :: rad_coeffs(:) ! radial primitive coeffs multiplying exp(-alpha r^2)
  end type shell_t

  type, public :: gaussian_basis_t
    integer(i32) :: natom       = 0_i32
    integer(i32) :: nshell      = 0_i32
    integer(i32) :: nao         = 0_i32
    integer(i32) :: max_l       = 0_i32
    integer(i32) :: norm_mode   = NORM_PYSCF_RADIAL
    real(dp)     :: alpha_min   = 1.0e30_dp
    real(dp)     :: max_radius  = 0.0_dp
    real(dp), allocatable :: coords(:,:)   ! (3, natom) bohr
    type(shell_t), allocatable :: shells(:)
    ! Periodic image translations (is_periodic = .false. for molecules -> zero overhead)
    logical         :: is_periodic = .false.
    type(lattice_t) :: lattice
    integer(i32)    :: n_trans     = 0_i32
    integer(i32), allocatable :: trans_int(:,:)   ! (3, n_trans)
    real(dp),     allocatable :: trans_cart(:,:)  ! (3, n_trans)
  end type gaussian_basis_t

  public :: ncart_for_l, nsph_for_l, gto_radial_norm
  public :: get_cart_exponents, get_cart_to_sph_matrix, get_libcint_cart_angular_norm
  public :: basis_build, basis_set_lattice, basis_compute_screening_radius, basis_atom_nuclear_h_targets

contains

  pure integer(i32) function ncart_for_l(l)
    integer(i32), intent(in) :: l
    ncart_for_l = ((l + 1_i32) * (l + 2_i32)) / 2_i32
  end function ncart_for_l

  pure integer(i32) function nsph_for_l(l)
    integer(i32), intent(in) :: l
    nsph_for_l = 2_i32 * l + 1_i32
  end function nsph_for_l

  ! Matches PySCF gto.gto_norm(l, alpha) = sqrt(2 * (2*alpha)^(l + 3/2) / Gamma(l + 3/2))
  pure real(dp) function gto_radial_norm(l, alpha) result(nrm)
    integer(i32), intent(in) :: l
    real(dp), intent(in) :: alpha
    real(dp) :: gam
    gam = gamma(real(l, dp) + 1.5_dp)
    nrm = sqrt(2.0_dp * (2.0_dp * alpha)**(real(l, dp) + 1.5_dp) / gam)
  end function gto_radial_norm

  ! Lexicographic descending (i, j, k) ordering matching PySCF/libcint:
  ! l=0: (0,0,0)
  ! l=1: (1,0,0), (0,1,0), (0,0,1)
  ! l=2: (2,0,0), (1,1,0), (1,0,1), (0,2,0), (0,1,1), (0,0,2)
  pure subroutine get_cart_exponents(l, ijk)
    integer(i32), intent(in) :: l
    integer(i32), intent(out) :: ijk(3, ncart_for_l(l))
    integer(i32) :: ix, iy, iz, idx

    idx = 0_i32
    do ix = l, 0_i32, -1_i32
      do iy = l - ix, 0_i32, -1_i32
        iz = l - ix - iy
        idx = idx + 1_i32
        ijk(1, idx) = ix
        ijk(2, idx) = iy
        ijk(3, idx) = iz
      end do
    end do
  end subroutine get_cart_exponents

  ! Angular factor for libcint Cartesian GTOs (l=0,1 include sqrt((2l+1)/(4pi)); l>=2 use 1.0)
  pure real(dp) function get_libcint_cart_angular_norm(l) result(fac)
    integer(i32), intent(in) :: l
    if (l == 0_i32) then
      fac = 1.0_dp / sqrt(FOUR_PI)
    else if (l == 1_i32) then
      fac = sqrt(3.0_dp / FOUR_PI)
    else
      fac = 1.0_dp
    end if
  end function get_libcint_cart_angular_norm

  ! Exact real orthonormal solid harmonic transformation T(nsph, ncart) matching PySCF eval_gto('GTOval_sph')
  ! Evaluated via S_{lm}(x,y,z) = sum_c T(m, c) * x^i y^j z^k
  pure subroutine get_cart_to_sph_matrix(l, mat)
    integer(i32), intent(in) :: l
    real(dp), intent(out) :: mat(nsph_for_l(l), ncart_for_l(l))
    real(dp) :: c

    mat = 0.0_dp
    select case (l)
    case (0_i32)
      ! 1s
      mat(1, 1) = 1.0_dp / sqrt(FOUR_PI)

    case (1_i32)
      ! px, py, pz
      c = sqrt(3.0_dp / FOUR_PI)
      mat(1, 1) = c
      mat(2, 2) = c
      mat(3, 3) = c

    case (2_i32)
      ! Cart order: 1:xx, 2:xy, 3:xz, 4:yy, 5:yz, 6:zz
      ! Sph order : 1:dxy, 2:dyz, 3:dz2, 4:dxz, 5:dx2-y2
      mat(1, 2) = sqrt(15.0_dp / FOUR_PI)
      mat(2, 5) = sqrt(15.0_dp / FOUR_PI)
      c = sqrt(5.0_dp / (16.0_dp * PI))
      mat(3, 1) = -c
      mat(3, 4) = -c
      mat(3, 6) = 2.0_dp * c
      mat(4, 3) = sqrt(15.0_dp / FOUR_PI)
      c = sqrt(15.0_dp / (16.0_dp * PI))
      mat(5, 1) =  c
      mat(5, 4) = -c

    case (3_i32)
      ! Cart order: 1:xxx, 2:xxy, 3:xxz, 4:xyy, 5:xyz, 6:xzz, 7:yyy, 8:yyz, 9:yzz, 10:zzz
      ! Sph order : 1:f-3, 2:f-2, 3:f-1, 4:f0, 5:f+1, 6:f+2, 7:f+3
      c = sqrt(35.0_dp / (32.0_dp * PI))
      mat(1, 2) =  3.0_dp * c
      mat(1, 7) = -c

      mat(2, 5) = sqrt(105.0_dp / FOUR_PI)

      c = sqrt(21.0_dp / (32.0_dp * PI))
      mat(3, 2) = -c
      mat(3, 7) = -c
      mat(3, 9) =  4.0_dp * c

      c = sqrt(7.0_dp / (16.0_dp * PI))
      mat(4, 3)  = -3.0_dp * c
      mat(4, 8)  = -3.0_dp * c
      mat(4, 10) =  2.0_dp * c

      c = sqrt(21.0_dp / (32.0_dp * PI))
      mat(5, 1) = -c
      mat(5, 4) = -c
      mat(5, 6) =  4.0_dp * c

      c = sqrt(105.0_dp / (16.0_dp * PI))
      mat(6, 3) =  c
      mat(6, 8) = -c

      c = sqrt(35.0_dp / (32.0_dp * PI))
      mat(7, 1) =  c
      mat(7, 4) = -3.0_dp * c

    case (4_i32)
      ! Cart order (15):
      !  1:xxxx  2:xxxy  3:xxxz  4:xxyy  5:xxyz  6:xxzz
      !  7:xyyy  8:xyyz  9:xyzz 10:xzzz 11:yyyy 12:yyyz 13:yyzz 14:yzzz 15:zzzz
      ! Sph order (9): g-4..g+4
      c = sqrt(315.0_dp / (16.0_dp * PI))
      mat(1, 2) =  c
      mat(1, 7) = -c

      c = sqrt(315.0_dp / (32.0_dp * PI))
      mat(2, 5)  =  3.0_dp * c
      mat(2, 12) = -c

      c = sqrt(45.0_dp / (16.0_dp * PI))
      mat(3, 2) = -c
      mat(3, 7) = -c
      mat(3, 9) =  6.0_dp * c

      c = sqrt(45.0_dp / (32.0_dp * PI))
      mat(4, 5)  = -3.0_dp * c
      mat(4, 12) = -3.0_dp * c
      mat(4, 14) =  4.0_dp * c

      c = sqrt(9.0_dp / (256.0_dp * PI))
      mat(5, 1)  =   3.0_dp * c
      mat(5, 4)  =   6.0_dp * c
      mat(5, 6)  = -24.0_dp * c
      mat(5, 11) =   3.0_dp * c
      mat(5, 13) = -24.0_dp * c
      mat(5, 15) =   8.0_dp * c

      c = sqrt(45.0_dp / (32.0_dp * PI))
      mat(6, 3)  = -3.0_dp * c
      mat(6, 8)  = -3.0_dp * c
      mat(6, 10) =  4.0_dp * c

      c = sqrt(45.0_dp / (64.0_dp * PI))
      mat(7, 1)  = -c
      mat(7, 6)  =  6.0_dp * c
      mat(7, 11) =  c
      mat(7, 13) = -6.0_dp * c

      c = sqrt(315.0_dp / (32.0_dp * PI))
      mat(8, 3) =  c
      mat(8, 8) = -3.0_dp * c

      c = sqrt(315.0_dp / (256.0_dp * PI))
      mat(9, 1)  =  c
      mat(9, 4)  = -6.0_dp * c
      mat(9, 11) =  c

    case default
      mat = 0.0_dp
    end select
  end subroutine get_cart_to_sph_matrix

  ! Conservative screening radius R where sum_p |c_p| * r^l * exp(-alpha_p r^2) < tol
  pure real(dp) function basis_compute_screening_radius(l, exps, rad_coeffs, tol) result(rmax)
    integer(i32), intent(in) :: l
    real(dp), intent(in) :: exps(:), rad_coeffs(:), tol
    real(dp) :: r, val, r_peak, c_tot
    integer :: iter, p

    rmax = 0.0_dp
    do p = 1, size(exps)
      c_tot = abs(rad_coeffs(p)) * max(1.0_dp, sqrt(real(2*l + 1, dp) / FOUR_PI))
      if (c_tot <= 0.0_dp) cycle
      r_peak = sqrt(real(l, dp) / (2.0_dp * exps(p)))
      r = max(r_peak + 1.0_dp, sqrt(max(1.0_dp, log(max(c_tot / tol, 1.0_dp)) / exps(p))))
      ! Refine upward until strictly below tol
      do iter = 1, 20
        val = c_tot * (r**l) * exp(-exps(p) * r * r)
        if (val < tol) exit
        r = r * 1.25_dp + 0.5_dp
      end do
      if (r > rmax) rmax = r
    end do
  end function basis_compute_screening_radius

  subroutine basis_build(natom, coords, nshell, shell_centers, shell_ang_mom, &
                         shell_is_spherical, shell_prim_offsets, prim_exps, prim_coeffs, &
                         norm_mode, basis, err)
    integer(i32), intent(in) :: natom, nshell, norm_mode
    real(dp),     intent(in) :: coords(3, natom)
    integer(i32), intent(in) :: shell_centers(nshell)       ! 0-based atom indices
    integer(i32), intent(in) :: shell_ang_mom(nshell)
    integer(i32), intent(in) :: shell_is_spherical(nshell)  ! 1=sph, 0=cart
    integer(i32), intent(in) :: shell_prim_offsets(nshell + 1) ! 0-based CSR offsets
    real(dp),     intent(in) :: prim_exps(:), prim_coeffs(:)
    type(gaussian_basis_t), intent(out) :: basis
    type(error_t), intent(inout) :: err

    integer(i32) :: s, p0, p1, nprim, l, nao_cur, p, q, istat
    real(dp) :: s_norm, a_pq, ov_pq, half_gam, l_pow

    if (natom <= 0_i32 .or. nshell <= 0_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "natom and nshell must be positive")
      return
    end if
    if (norm_mode /= NORM_PYSCF_RADIAL .and. norm_mode /= NORM_RAW_UNIT) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid basis normalization mode")
      return
    end if

    basis%natom     = natom
    basis%nshell    = nshell
    basis%norm_mode = norm_mode
    basis%max_l     = 0_i32
    basis%alpha_min = 1.0e30_dp

    allocate(basis%coords(3, natom), basis%shells(nshell), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate gaussian_basis_t")
      return
    end if
    basis%coords = coords

    nao_cur = 0_i32
    do s = 1_i32, nshell
      if (shell_centers(s) < 0_i32 .or. shell_centers(s) >= natom) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Shell center index out of range")
        return
      end if
      l = shell_ang_mom(s)
      if (l < 0_i32 .or. l > MAX_ANG_MOM) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unsupported shell angular momentum (supported: 0..4)")
        return
      end if

      p0 = shell_prim_offsets(s) + 1_i32
      p1 = shell_prim_offsets(s + 1_i32)
      nprim = p1 - p0 + 1_i32
      if (nprim <= 0_i32 .or. p0 < 1_i32 .or. p1 > size(prim_exps) .or. p1 > size(prim_coeffs)) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid shell primitive offsets")
        return
      end if

      basis%shells(s)%center_idx   = shell_centers(s) + 1_i32
      basis%shells(s)%ang_mom      = l
      basis%shells(s)%is_spherical = (shell_is_spherical(s) /= 0_i32)
      basis%shells(s)%nprim        = nprim
      basis%shells(s)%ao_offset    = nao_cur + 1_i32
      if (basis%shells(s)%is_spherical) then
        basis%shells(s)%nao_shell = nsph_for_l(l)
      else
        basis%shells(s)%nao_shell = ncart_for_l(l)
      end if
      nao_cur = nao_cur + basis%shells(s)%nao_shell
      if (l > basis%max_l) basis%max_l = l

      allocate(basis%shells(s)%exps(nprim), basis%shells(s)%rad_coeffs(nprim), stat=istat)
      if (istat /= 0) then
        call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate shell arrays")
        return
      end if

      basis%shells(s)%exps = prim_exps(p0:p1)
      if (any(basis%shells(s)%exps <= 0.0_dp)) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Gaussian primitive exponents must be strictly positive")
        return
      end if
      basis%shells(s)%alpha_min = minval(basis%shells(s)%exps)
      if (basis%shells(s)%alpha_min < basis%alpha_min) then
        basis%alpha_min = basis%shells(s)%alpha_min
      end if

      if (norm_mode == NORM_PYSCF_RADIAL) then
        basis%shells(s)%rad_coeffs = prim_coeffs(p0:p1)
      else
        ! Scale raw contraction coeffs by primitive radial norm, then normalize contracted shell radially
        do p = 1_i32, nprim
          basis%shells(s)%rad_coeffs(p) = prim_coeffs(p0 + p - 1_i32) * gto_radial_norm(l, basis%shells(s)%exps(p))
        end do
        s_norm = 0.0_dp
        l_pow = real(l, dp) + 1.5_dp
        half_gam = 0.5_dp * gamma(l_pow)
        do p = 1_i32, nprim
          do q = 1_i32, nprim
            a_pq = basis%shells(s)%exps(p) + basis%shells(s)%exps(q)
            ov_pq = half_gam / (a_pq**l_pow)
            s_norm = s_norm + basis%shells(s)%rad_coeffs(p) * basis%shells(s)%rad_coeffs(q) * ov_pq
          end do
        end do
        if (s_norm <= 0.0_dp) then
          call err%set(LIBRSBINT_ERR_INVALID_ARG, "Zero or negative contracted shell norm")
          return
        end if
        basis%shells(s)%rad_coeffs = basis%shells(s)%rad_coeffs / sqrt(s_norm)
      end if

      basis%shells(s)%max_radius = basis_compute_screening_radius( &
        l, basis%shells(s)%exps, basis%shells(s)%rad_coeffs, 1.0e-15_dp)
      if (basis%shells(s)%max_radius > basis%max_radius) then
        basis%max_radius = basis%shells(s)%max_radius
      end if
    end do

    basis%nao = nao_cur
    call err%clear()
  end subroutine basis_build

  ! Attach a periodic lattice to gaussian_basis_t and enumerate all required image translations T.
  subroutine basis_set_lattice(basis, lat, err, r_cut_override)
    type(gaussian_basis_t), intent(inout) :: basis
    type(lattice_t),        intent(in)    :: lat
    type(error_t),          intent(inout) :: err
    real(dp),               intent(in), optional :: r_cut_override
    real(dp) :: diag, r_cut

    basis%lattice     = lat
    basis%is_periodic = lat%is_periodic
    if (allocated(basis%trans_int))  deallocate(basis%trans_int)
    if (allocated(basis%trans_cart)) deallocate(basis%trans_cart)
    basis%n_trans = 0_i32

    if (.not. lat%is_periodic) then
      call err%clear(); return
    end if

    diag = sqrt(sum((lat%a(:,1) + lat%a(:,2) + lat%a(:,3))**2))
    diag = max(diag, sqrt(sum((lat%a(:,1) - lat%a(:,2) + lat%a(:,3))**2)))
    diag = max(diag, sqrt(sum((lat%a(:,1) + lat%a(:,2) - lat%a(:,3))**2)))
    diag = max(diag, sqrt(sum((-lat%a(:,1) + lat%a(:,2) + lat%a(:,3))**2)))
    r_cut = basis%max_radius + diag
    if (present(r_cut_override)) r_cut = max(0.0_dp, r_cut_override)

    call lattice_shell_translations(lat, r_cut, basis%n_trans, basis%trans_int, basis%trans_cart, err)
  end subroutine basis_set_lattice

  ! Compute basis-exponent-aware target octree cell side h_target(K) per nucleus.
  ! Uses 2.2 / sqrt(alpha_max(K)) clamped to [0.04, 1.0] bohr so light/ECP atoms avoid
  ! wasted refinement while tight 1s Gaussian cores (C, N, O, ...) are uniformly resolved.
  pure subroutine basis_atom_nuclear_h_targets(basis, h_targets)
    type(gaussian_basis_t), intent(in)  :: basis
    real(dp),               intent(out) :: h_targets(basis%natom)
    real(dp), parameter :: NUC_H_MIN = 0.04_dp, NUC_H_MAX = 1.0_dp, NUC_H_COEF = 2.2_dp
    real(dp) :: alpha_max(basis%natom)
    integer(i32) :: ishl, iat

    alpha_max = 0.0_dp
    if (allocated(basis%shells)) then
      do ishl = 1_i32, basis%nshell
        iat = basis%shells(ishl)%center_idx
        if (iat >= 1_i32 .and. iat <= basis%natom .and. allocated(basis%shells(ishl)%exps)) then
          alpha_max(iat) = max(alpha_max(iat), maxval(basis%shells(ishl)%exps))
        end if
      end do
    end if

    do iat = 1_i32, basis%natom
      if (alpha_max(iat) > 0.0_dp) then
        h_targets(iat) = max(NUC_H_MIN, min(NUC_H_MAX, NUC_H_COEF / sqrt(alpha_max(iat))))
      else
        h_targets(iat) = DEFAULT_NUC_H_TARGET
      end if
    end do
  end subroutine basis_atom_nuclear_h_targets

end module librsbint_basis
