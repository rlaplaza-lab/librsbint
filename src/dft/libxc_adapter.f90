module librsbint_libxc_adapter
  use, intrinsic :: iso_c_binding
  use librsbint_kinds,      only: dp, i32
  use librsbint_errors,     only: error_t, LIBRSBINT_ERR_NOT_BUILT, LIBRSBINT_ERR_INVALID_ARG, &
                                  LIBRSBINT_ERR_UNSUPPORTED, LIBRSBINT_ERR_INTERNAL
  use librsbint_build_info, only: LIBRSBINT_HAS_LIBXC
  implicit none
  private

  ! Libxc C constants (stable across Libxc 5.x/6.x/7.x xc.h)
  integer(c_int), parameter, public :: LIBXC_UNPOLARIZED          = 1_c_int
  integer(c_int), parameter, public :: LIBXC_POLARIZED            = 2_c_int
  integer(c_int), parameter, public :: LIBXC_FAMILY_LDA           = 1_c_int
  integer(c_int), parameter, public :: LIBXC_FAMILY_GGA           = 2_c_int
  integer(c_int), parameter, public :: LIBXC_FAMILY_MGGA          = 4_c_int
  integer(c_int), parameter, public :: LIBXC_FAMILY_HYB_GGA       = 32_c_int
  integer(c_int), parameter, public :: LIBXC_FAMILY_HYB_MGGA      = 64_c_int
  integer(c_int), parameter, public :: LIBXC_FAMILY_HYB_LDA       = 128_c_int
  integer(c_int), parameter, public :: LIBXC_FLAGS_HAVE_EXC       = 1_c_int
  integer(c_int), parameter, public :: LIBXC_FLAGS_HYB_CAM        = 256_c_int
  integer(c_int), parameter, public :: LIBXC_FLAGS_HYB_CAMY       = 512_c_int
  integer(c_int), parameter, public :: LIBXC_FLAGS_VV10           = 1024_c_int
  integer(c_int), parameter, public :: LIBXC_FLAGS_HYB_LC         = 2048_c_int
  integer(c_int), parameter, public :: LIBXC_FLAGS_HYB_LCY        = 4096_c_int
  integer(c_int), parameter, public :: LIBXC_FLAGS_NEEDS_LAPLACIAN = 32768_c_int

  ! Common Libxc functional IDs
  integer(i32), parameter, public :: XC_ID_LDA_X          = 1_i32
  integer(i32), parameter, public :: XC_ID_LDA_C_VWN      = 7_i32
  integer(i32), parameter, public :: XC_ID_GGA_X_PBE      = 101_i32
  integer(i32), parameter, public :: XC_ID_GGA_C_PBE      = 130_i32
  integer(i32), parameter, public :: XC_ID_HYB_GGA_B3LYP  = 402_i32
  integer(i32), parameter, public :: XC_ID_HYB_GGA_PBEH   = 406_i32

  type, public :: xc_functional_t
    integer(i32) :: n_comp       = 0_i32
    logical      :: is_polarized = .false.
    logical      :: needs_grad   = .false.
    logical      :: needs_tau    = .false.
    logical      :: needs_lapl   = .false.
    real(dp)     :: hyb_exx_frac = 0.0_dp
    integer(i32), allocatable :: func_ids(:)
    integer(i32), allocatable :: families(:)
    real(dp),     allocatable :: weights(:)
    type(c_ptr),  allocatable :: handles(:)
  end type xc_functional_t

#ifdef HAVE_LIBXC
  interface
    subroutine c_xc_version(major, minor, micro) bind(C, name="xc_version")
      import :: c_int
      integer(c_int), intent(out) :: major, minor, micro
    end subroutine c_xc_version

    function c_xc_func_alloc() bind(C, name="xc_func_alloc") result(p)
      import :: c_ptr
      type(c_ptr) :: p
    end function c_xc_func_alloc

    function c_xc_func_init(p, functional, nspin) bind(C, name="xc_func_init") result(rc)
      import :: c_ptr, c_int
      type(c_ptr), value :: p
      integer(c_int), value :: functional, nspin
      integer(c_int) :: rc
    end function c_xc_func_init

    subroutine c_xc_func_end(p) bind(C, name="xc_func_end")
      import :: c_ptr
      type(c_ptr), value :: p
    end subroutine c_xc_func_end

    subroutine c_xc_func_free(p) bind(C, name="xc_func_free")
      import :: c_ptr
      type(c_ptr), value :: p
    end subroutine c_xc_func_free

    function c_xc_func_get_info(p) bind(C, name="xc_func_get_info") result(info)
      import :: c_ptr
      type(c_ptr), value :: p
      type(c_ptr) :: info
    end function c_xc_func_get_info

    function c_xc_func_info_get_family(info) bind(C, name="xc_func_info_get_family") result(fam)
      import :: c_ptr, c_int
      type(c_ptr), value :: info
      integer(c_int) :: fam
    end function c_xc_func_info_get_family

    function c_xc_func_info_get_flags(info) bind(C, name="xc_func_info_get_flags") result(fl)
      import :: c_ptr, c_int
      type(c_ptr), value :: info
      integer(c_int) :: fl
    end function c_xc_func_info_get_flags

    function c_xc_hyb_exx_coef(p) bind(C, name="xc_hyb_exx_coef") result(ax)
      import :: c_ptr, c_double
      type(c_ptr), value :: p
      real(c_double) :: ax
    end function c_xc_hyb_exx_coef

    subroutine c_xc_lda_exc(p, np, rho, zk) bind(C, name="xc_lda_exc")
      import :: c_ptr, c_size_t, c_double
      type(c_ptr), value :: p
      integer(c_size_t), value :: np
      real(c_double), intent(in)  :: rho(*)
      real(c_double), intent(out) :: zk(*)
    end subroutine c_xc_lda_exc

    subroutine c_xc_gga_exc(p, np, rho, sigma, zk) bind(C, name="xc_gga_exc")
      import :: c_ptr, c_size_t, c_double
      type(c_ptr), value :: p
      integer(c_size_t), value :: np
      real(c_double), intent(in)  :: rho(*), sigma(*)
      real(c_double), intent(out) :: zk(*)
    end subroutine c_xc_gga_exc

    subroutine c_xc_mgga_exc(p, np, rho, sigma, lapl, tau, zk) bind(C, name="xc_mgga_exc")
      import :: c_ptr, c_size_t, c_double
      type(c_ptr), value :: p
      integer(c_size_t), value :: np
      real(c_double), intent(in)  :: rho(*), sigma(*), lapl(*), tau(*)
      real(c_double), intent(out) :: zk(*)
    end subroutine c_xc_mgga_exc
  end interface
#endif

  public :: libxc_is_available, libxc_get_version
  public :: xc_functional_init, xc_functional_destroy, xc_eval_exc_batch

contains

  pure logical function libxc_is_available()
    libxc_is_available = LIBRSBINT_HAS_LIBXC
  end function libxc_is_available

  subroutine libxc_get_version(major, minor, micro, err)
    integer(i32), intent(out) :: major, minor, micro
    type(error_t), intent(inout) :: err
#ifdef HAVE_LIBXC
    integer(c_int) :: mj, mn, mc
    call c_xc_version(mj, mn, mc)
    major = int(mj, i32); minor = int(mn, i32); micro = int(mc, i32)
    call err%clear()
#else
    major = 0_i32; minor = 0_i32; micro = 0_i32
    call err%set(LIBRSBINT_ERR_NOT_BUILT, "Libxc support not built")
#endif
  end subroutine libxc_get_version

  ! Free any cached Libxc C handles stored in xc_functional_t.
  subroutine xc_functional_destroy(xc)
    type(xc_functional_t), intent(inout) :: xc
#ifdef HAVE_LIBXC
    integer(i32) :: k
    if (allocated(xc%handles)) then
      do k = 1_i32, size(xc%handles, kind=i32)
        if (c_associated(xc%handles(k))) then
          call c_xc_func_end(xc%handles(k))
          call c_xc_func_free(xc%handles(k))
          xc%handles(k) = c_null_ptr
        end if
      end do
      deallocate(xc%handles)
    end if
#endif
    if (allocated(xc%func_ids)) deallocate(xc%func_ids)
    if (allocated(xc%families)) deallocate(xc%families)
    if (allocated(xc%weights))  deallocate(xc%weights)
    xc%n_comp = 0_i32
  end subroutine xc_functional_destroy

  ! Initialize a validated composite semilocal / global-hybrid functional from Libxc IDs & weights.
  ! Retains initialized read-only Libxc handles on xc%handles(:) to avoid per-cell init/free in OpenMP.
  subroutine xc_functional_init(n_comp, func_ids, comp_weights, is_polarized, xc, err, &
                                exx_override)
    integer(i32), intent(in)  :: n_comp
    integer(i32), intent(in)  :: func_ids(n_comp)
    real(dp),     intent(in)  :: comp_weights(n_comp)
    logical,      intent(in)  :: is_polarized
    type(xc_functional_t), intent(inout) :: xc
    type(error_t), intent(inout) :: err
    real(dp),     intent(in), optional :: exx_override

#ifdef HAVE_LIBXC
    integer(i32) :: k
    integer(c_int) :: nspin, rc_init, fam, flg
    type(c_ptr) :: fp, info
    real(dp) :: ax_k

    call xc_functional_destroy(xc)

    if (n_comp <= 0_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "n_comp must be positive")
      return
    end if

    xc%n_comp       = n_comp
    xc%is_polarized = is_polarized
    xc%needs_grad   = .false.
    xc%needs_tau    = .false.
    xc%needs_lapl   = .false.
    xc%hyb_exx_frac = 0.0_dp
    allocate(xc%func_ids(n_comp), xc%families(n_comp), xc%weights(n_comp), xc%handles(n_comp))
    xc%func_ids = func_ids
    xc%weights  = comp_weights
    xc%handles  = c_null_ptr

    nspin = merge(LIBXC_POLARIZED, LIBXC_UNPOLARIZED, is_polarized)

    do k = 1_i32, n_comp
      fp = c_xc_func_alloc()
      if (.not. c_associated(fp)) then
        call xc_functional_destroy(xc)
        call err%set(LIBRSBINT_ERR_INTERNAL, "xc_func_alloc failed")
        return
      end if
      rc_init = c_xc_func_init(fp, int(func_ids(k), c_int), nspin)
      if (rc_init /= 0_c_int) then
        call c_xc_func_free(fp)
        call xc_functional_destroy(xc)
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid or unknown Libxc functional ID")
        return
      end if
      xc%handles(k) = fp

      info = c_xc_func_get_info(fp)
      fam  = c_xc_func_info_get_family(info)
      flg  = c_xc_func_info_get_flags(info)

      if (iand(flg, LIBXC_FLAGS_HAVE_EXC) == 0_c_int) then
        call xc_functional_destroy(xc)
        call err%set(LIBRSBINT_ERR_UNSUPPORTED, &
          "Libxc functional does not provide an energy density (XC_FLAGS_HAVE_EXC missing)")
        return
      end if

      if (iand(flg, LIBXC_FLAGS_HYB_CAM)  /= 0_c_int .or. &
          iand(flg, LIBXC_FLAGS_HYB_CAMY) /= 0_c_int .or. &
          iand(flg, LIBXC_FLAGS_HYB_LC)   /= 0_c_int .or. &
          iand(flg, LIBXC_FLAGS_HYB_LCY)  /= 0_c_int) then
        call xc_functional_destroy(xc)
        call err%set(LIBRSBINT_ERR_UNSUPPORTED, &
          "Range-separated hybrid functionals (CAM/CAMY/LC/LCY) are not supported in v1 DFT-IQA")
        return
      end if

      if (iand(flg, LIBXC_FLAGS_VV10) /= 0_c_int) then
        call xc_functional_destroy(xc)
        call err%set(LIBRSBINT_ERR_UNSUPPORTED, &
          "Nonlocal VV10 dispersion-corrected functionals are not supported in v1 DFT-IQA")
        return
      end if

      xc%families(k) = int(fam, i32)
      select case (fam)
      case (LIBXC_FAMILY_LDA, LIBXC_FAMILY_HYB_LDA)
        ! LDA needs only rho
      case (LIBXC_FAMILY_GGA, LIBXC_FAMILY_HYB_GGA)
        xc%needs_grad = .true.
      case (LIBXC_FAMILY_MGGA, LIBXC_FAMILY_HYB_MGGA)
        xc%needs_grad = .true.
        xc%needs_tau  = .true.
        if (iand(flg, LIBXC_FLAGS_NEEDS_LAPLACIAN) /= 0_c_int) xc%needs_lapl = .true.
      case default
        call xc_functional_destroy(xc)
        call err%set(LIBRSBINT_ERR_UNSUPPORTED, "Unsupported Libxc functional family")
        return
      end select

      if (fam == LIBXC_FAMILY_HYB_LDA .or. fam == LIBXC_FAMILY_HYB_GGA .or. fam == LIBXC_FAMILY_HYB_MGGA) then
        ax_k = real(c_xc_hyb_exx_coef(fp), dp)
        xc%hyb_exx_frac = xc%hyb_exx_frac + comp_weights(k) * ax_k
      end if
    end do

    if (present(exx_override)) xc%hyb_exx_frac = exx_override
    call err%clear()
#else
    call xc_functional_destroy(xc)
    call err%set(LIBRSBINT_ERR_NOT_BUILT, "Libxc support not built; rebuild with LIBXC_ROOT")
#endif
  end subroutine xc_functional_init

  ! Evaluate composite semilocal XC energy per particle eps_xc(1:npts) via cached read-only Libxc handles.
  subroutine xc_eval_exc_batch(xc, npts, rho_a, rho_b, eps_xc, err, &
                               grad_a, grad_b, tau_a, tau_b, lap_a, lap_b)
    type(xc_functional_t), intent(in)  :: xc
    integer(i32),          intent(in)  :: npts
    real(dp),              intent(in)  :: rho_a(npts), rho_b(npts)
    real(dp),              intent(out) :: eps_xc(npts)
    type(error_t),         intent(inout) :: err
    real(dp), intent(in), optional :: grad_a(3, npts), grad_b(3, npts)
    real(dp), intent(in), optional :: tau_a(npts), tau_b(npts)
    real(dp), intent(in), optional :: lap_a(npts), lap_b(npts)

#ifdef HAVE_LIBXC
    integer(i32) :: k, q
    integer(c_int) :: fam
    integer(c_size_t) :: np_c
    real(c_double), allocatable :: rho_in(:), sig_in(:), tau_in(:), lap_in(:), zk(:)
    real(dp) :: ga(3), gb(3), gtot(3)

    eps_xc = 0.0_dp
    if (npts <= 0_i32 .or. xc%n_comp <= 0_i32) then
      call err%clear(); return
    end if
    if (.not. allocated(xc%handles)) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "xc_functional_t is not initialized")
      return
    end if
    if (xc%needs_grad .and. (.not. present(grad_a) .or. .not. present(grad_b))) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "GGA/MGGA functional requires grad_a and grad_b")
      return
    end if
    if (xc%needs_tau .and. (.not. present(tau_a) .or. .not. present(tau_b))) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "MGGA functional requires tau_a and tau_b")
      return
    end if
    if (xc%needs_lapl .and. (.not. present(lap_a) .or. .not. present(lap_b))) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Laplacian-dependent MGGA functional requires lap_a and lap_b")
      return
    end if

    np_c = int(npts, c_size_t)
    allocate(zk(npts))
    if (xc%is_polarized) then
      allocate(rho_in(2 * npts))
      do q = 1_i32, npts
        rho_in(2*q - 1) = max(0.0_dp, rho_a(q))
        rho_in(2*q)     = max(0.0_dp, rho_b(q))
      end do
      if (xc%needs_grad) then
        allocate(sig_in(3 * npts))
        do q = 1_i32, npts
          ga = grad_a(:, q); gb = grad_b(:, q)
          sig_in(3*q - 2) = dot_product(ga, ga)
          sig_in(3*q - 1) = dot_product(ga, gb)
          sig_in(3*q)     = dot_product(gb, gb)
        end do
      end if
      if (xc%needs_tau) then
        allocate(tau_in(2 * npts), lap_in(2 * npts))
        lap_in = 0.0_c_double
        do q = 1_i32, npts
          tau_in(2*q - 1) = max(0.0_dp, tau_a(q))
          tau_in(2*q)     = max(0.0_dp, tau_b(q))
          if (present(lap_a) .and. present(lap_b)) then
            lap_in(2*q - 1) = lap_a(q)
            lap_in(2*q)     = lap_b(q)
          end if
        end do
      end if
    else
      allocate(rho_in(npts))
      do q = 1_i32, npts
        rho_in(q) = max(0.0_dp, rho_a(q) + rho_b(q))
      end do
      if (xc%needs_grad) then
        allocate(sig_in(npts))
        do q = 1_i32, npts
          gtot = grad_a(:, q) + grad_b(:, q)
          sig_in(q) = dot_product(gtot, gtot)
        end do
      end if
      if (xc%needs_tau) then
        allocate(tau_in(npts), lap_in(npts))
        lap_in = 0.0_c_double
        do q = 1_i32, npts
          tau_in(q) = max(0.0_dp, tau_a(q) + tau_b(q))
          if (present(lap_a) .and. present(lap_b)) lap_in(q) = lap_a(q) + lap_b(q)
        end do
      end if
    end if

    do k = 1_i32, xc%n_comp
      if (.not. c_associated(xc%handles(k))) then
        deallocate(zk, rho_in)
        if (allocated(sig_in)) deallocate(sig_in)
        if (allocated(tau_in)) deallocate(tau_in)
        if (allocated(lap_in)) deallocate(lap_in)
        call err%set(LIBRSBINT_ERR_INTERNAL, "NULL Libxc handle during evaluation")
        return
      end if
      zk = 0.0_c_double
      fam = int(xc%families(k), c_int)
      select case (fam)
      case (LIBXC_FAMILY_LDA, LIBXC_FAMILY_HYB_LDA)
        call c_xc_lda_exc(xc%handles(k), np_c, rho_in, zk)
      case (LIBXC_FAMILY_GGA, LIBXC_FAMILY_HYB_GGA)
        call c_xc_gga_exc(xc%handles(k), np_c, rho_in, sig_in, zk)
      case (LIBXC_FAMILY_MGGA, LIBXC_FAMILY_HYB_MGGA)
        call c_xc_mgga_exc(xc%handles(k), np_c, rho_in, sig_in, lap_in, tau_in, zk)
      case default
        deallocate(zk, rho_in)
        if (allocated(sig_in)) deallocate(sig_in)
        if (allocated(tau_in)) deallocate(tau_in)
        if (allocated(lap_in)) deallocate(lap_in)
        call err%set(LIBRSBINT_ERR_UNSUPPORTED, "Unsupported Libxc functional family")
        return
      end select
      eps_xc = eps_xc + xc%weights(k) * real(zk, dp)
    end do

    deallocate(zk, rho_in)
    if (allocated(sig_in)) deallocate(sig_in)
    if (allocated(tau_in)) deallocate(tau_in)
    if (allocated(lap_in)) deallocate(lap_in)
    call err%clear()
#else
    eps_xc = 0.0_dp
    call err%set(LIBRSBINT_ERR_NOT_BUILT, "Libxc support not built")
#endif
  end subroutine xc_eval_exc_batch

end module librsbint_libxc_adapter
