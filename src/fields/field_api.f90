module librsbint_field_api
  use librsbint_kinds,   only: dp, i32
  use librsbint_errors,  only: error_t, LIBRSBINT_ERR_INVALID_ARG
  use librsbint_basis,   only: gaussian_basis_t
  use librsbint_orbitals,only: electronic_state_t
  use librsbint_density, only: eval_density_batch
  use librsbint_elf,     only: eval_elf_batch, ELF_DEFAULT_RHO_MIN, ELF_DEFAULT_REG_EPS
  implicit none
  private

  integer(i32), parameter, public :: FIELD_NONE             = 0_i32
  integer(i32), parameter, public :: FIELD_RHO              = 1_i32
  integer(i32), parameter, public :: FIELD_RHO_ALPHA        = 2_i32
  integer(i32), parameter, public :: FIELD_RHO_BETA         = 3_i32
  integer(i32), parameter, public :: FIELD_TAU              = 4_i32
  integer(i32), parameter, public :: FIELD_LAP_RHO          = 5_i32
  integer(i32), parameter, public :: FIELD_ELF              = 6_i32
  integer(i32), parameter, public :: FIELD_ANALYTIC_GAUSS   = 7_i32  ! sum_k w_k exp(-a_k |r - c_k|^2)
  integer(i32), parameter, public :: FIELD_NEG_LAP_RHO      = 8_i32  ! -lap(rho): Bader VSCC maxima

  real(dp), parameter :: FD_GRAD_STEP = 1.0e-4_dp
  real(dp), parameter :: FD_HESS_STEP = 5.0e-4_dp

  type, public :: field_t
    integer(i32) :: kind = FIELD_NONE
    type(gaussian_basis_t),   pointer :: basis => null()
    type(electronic_state_t), pointer :: state => null()
    real(dp) :: elf_rho_min = ELF_DEFAULT_RHO_MIN
    real(dp) :: elf_reg_eps = ELF_DEFAULT_REG_EPS
    integer(i32) :: ngauss = 0_i32
    real(dp), allocatable :: g_centers(:,:) ! (3, ngauss)
    real(dp), allocatable :: g_alphas(:)    ! (ngauss)
    real(dp), allocatable :: g_amps(:)      ! (ngauss)
  end type field_t

  public :: field_make_electronic, field_make_analytic_gauss
  public :: field_eval_batch, field_eval_point

contains

  subroutine field_make_electronic(kind_id, basis, state, fld, err)
    integer(i32), intent(in) :: kind_id
    type(gaussian_basis_t),   target, intent(in) :: basis
    type(electronic_state_t), target, intent(in) :: state
    type(field_t), intent(out) :: fld
    type(error_t), intent(inout) :: err

    if ((kind_id < FIELD_RHO .or. kind_id > FIELD_ELF) .and. kind_id /= FIELD_NEG_LAP_RHO) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid electronic field kind")
      return
    end if
    fld%kind  = kind_id
    fld%basis => basis
    fld%state => state
    call err%clear()
  end subroutine field_make_electronic

  subroutine field_make_analytic_gauss(centers, alphas, amps, fld, err)
    real(dp), intent(in) :: centers(:,:), alphas(:), amps(:)
    type(field_t), intent(out) :: fld
    type(error_t), intent(inout) :: err
    integer(i32) :: ng

    ng = size(alphas, kind=i32)
    if (ng <= 0_i32 .or. size(centers, 1) /= 3 .or. size(centers, 2) /= ng .or. size(amps) /= ng) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid analytic Gaussian field arrays")
      return
    end if
    fld%kind   = FIELD_ANALYTIC_GAUSS
    fld%ngauss = ng
    allocate(fld%g_centers(3, ng), fld%g_alphas(ng), fld%g_amps(ng))
    fld%g_centers = centers
    fld%g_alphas  = alphas
    fld%g_amps    = amps
    call err%clear()
  end subroutine field_make_analytic_gauss

  subroutine field_eval_batch(fld, pts, val, grad, hess, err)
    type(field_t), intent(in)  :: fld
    real(dp),      intent(in)  :: pts(:,:)
    real(dp),      intent(out) :: val(:)
    real(dp),      intent(out), optional :: grad(:,:)
    real(dp),      intent(out), optional :: hess(:,:)
    type(error_t), intent(inout) :: err

    integer(i32) :: npts, q, k
    real(dp), allocatable :: ra(:), rb(:), ga(:,:), gb(:,:), ta(:), tb(:), gta(:,:), gtb(:,:)
    real(dp) :: dx, dy, dz, r2, a, gval, f2a, f4a2

    npts = size(pts, 2, kind=i32)
    if (npts <= 0_i32) then
      call err%clear(); return
    end if

    select case (fld%kind)
    case (FIELD_RHO)
      allocate(ra(npts), rb(npts))
      if (present(grad)) then
        allocate(ga(3, npts), gb(3, npts))
        call eval_density_batch(fld%basis, fld%state, pts, ra, rb, &
                                grad_a=ga, grad_b=gb, hess_tot=hess)
        grad = ga + gb
        deallocate(ga, gb)
      else
        call eval_density_batch(fld%basis, fld%state, pts, ra, rb, hess_tot=hess)
      end if
      val = ra + rb
      deallocate(ra, rb)

    case (FIELD_RHO_ALPHA)
      allocate(ra(npts), rb(npts))
      call eval_density_batch(fld%basis, fld%state, pts, ra, rb, grad_a=grad, hess_a=hess)
      val = ra
      deallocate(ra, rb)

    case (FIELD_RHO_BETA)
      allocate(ra(npts), rb(npts))
      call eval_density_batch(fld%basis, fld%state, pts, ra, rb, grad_b=grad, hess_b=hess)
      val = rb
      deallocate(ra, rb)

    case (FIELD_TAU)
      allocate(ra(npts), rb(npts), ta(npts), tb(npts))
      if (present(grad)) then
        allocate(gta(3, npts), gtb(3, npts))
        call eval_density_batch(fld%basis, fld%state, pts, ra, rb, &
                                tau_a=ta, tau_b=tb, grad_tau_a=gta, grad_tau_b=gtb)
        grad = gta + gtb
        deallocate(gta, gtb)
      else
        call eval_density_batch(fld%basis, fld%state, pts, ra, rb, tau_a=ta, tau_b=tb)
      end if
      val = ta + tb
      deallocate(ra, rb, ta, tb)
      if (present(hess)) call fd_hess_from_grad(fld, pts, hess)

    case (FIELD_LAP_RHO, FIELD_NEG_LAP_RHO)
      call eval_lap_scalar(fld, pts, val)
      if (present(grad)) call fd_grad_lap(fld, pts, grad)
      if (present(hess)) call fd_hess_from_grad(fld, pts, hess)

    case (FIELD_ELF)
      call eval_elf_batch(fld%basis, fld%state, pts, val, elf_grad=grad, elf_hess=hess, &
                          rho_min=fld%elf_rho_min, reg_eps=fld%elf_reg_eps)

    case (FIELD_ANALYTIC_GAUSS)
      val = 0.0_dp
      if (present(grad)) grad = 0.0_dp
      if (present(hess)) hess = 0.0_dp
      do q = 1_i32, npts
        do k = 1_i32, fld%ngauss
          dx = pts(1, q) - fld%g_centers(1, k)
          dy = pts(2, q) - fld%g_centers(2, k)
          dz = pts(3, q) - fld%g_centers(3, k)
          r2 = dx*dx + dy*dy + dz*dz
          a  = fld%g_alphas(k)
          gval = fld%g_amps(k) * exp(-a * r2)
          val(q) = val(q) + gval
          if (present(grad)) then
            f2a = -2.0_dp * a * gval
            grad(1, q) = grad(1, q) + f2a * dx
            grad(2, q) = grad(2, q) + f2a * dy
            grad(3, q) = grad(3, q) + f2a * dz
          end if
          if (present(hess)) then
            f2a  = -2.0_dp * a * gval
            f4a2 =  4.0_dp * a * a * gval
            hess(1, q) = hess(1, q) + f2a + f4a2 * dx * dx
            hess(2, q) = hess(2, q) +       f4a2 * dx * dy
            hess(3, q) = hess(3, q) +       f4a2 * dx * dz
            hess(4, q) = hess(4, q) + f2a + f4a2 * dy * dy
            hess(5, q) = hess(5, q) +       f4a2 * dy * dz
            hess(6, q) = hess(6, q) + f2a + f4a2 * dz * dz
          end if
        end do
      end do

    case default
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Unsupported field kind")
      return
    end select

    call err%clear()
  end subroutine field_eval_batch

  subroutine eval_lap_scalar(fld, pts, val)
    type(field_t), intent(in)  :: fld
    real(dp),      intent(in)  :: pts(:,:)
    real(dp),      intent(out) :: val(:)
    integer(i32) :: npts
    real(dp), allocatable :: ra(:), rb(:), la(:), lb(:)

    npts = size(pts, 2, kind=i32)
    allocate(ra(npts), rb(npts), la(npts), lb(npts))
    call eval_density_batch(fld%basis, fld%state, pts, ra, rb, lap_a=la, lap_b=lb)
    if (fld%kind == FIELD_LAP_RHO) then
      val = la + lb
    else
      val = -(la + lb)
    end if
    deallocate(ra, rb, la, lb)
  end subroutine eval_lap_scalar

  subroutine fd_grad_lap(fld, pts, grad)
    type(field_t), intent(in)  :: fld
    real(dp),      intent(in)  :: pts(:,:)
    real(dp),      intent(out) :: grad(:,:)
    integer(i32) :: npts, d
    real(dp), allocatable :: p_shift(:,:), vp(:), vm(:)

    npts = size(pts, 2, kind=i32)
    allocate(p_shift(3, npts), vp(npts), vm(npts))
    do d = 1_i32, 3_i32
      p_shift = pts
      p_shift(d, :) = pts(d, :) + FD_GRAD_STEP
      call eval_lap_scalar(fld, p_shift, vp)
      p_shift(d, :) = pts(d, :) - FD_GRAD_STEP
      call eval_lap_scalar(fld, p_shift, vm)
      grad(d, :) = (vp - vm) / (2.0_dp * FD_GRAD_STEP)
    end do
    deallocate(p_shift, vp, vm)
  end subroutine fd_grad_lap

  subroutine eval_grad_for_hess(fld, pts, grad)
    type(field_t), intent(in)  :: fld
    real(dp),      intent(in)  :: pts(:,:)
    real(dp),      intent(out) :: grad(:,:)
    integer(i32) :: npts
    real(dp), allocatable :: ra(:), rb(:), gta(:,:), gtb(:,:)

    if (fld%kind == FIELD_TAU) then
      npts = size(pts, 2, kind=i32)
      allocate(ra(npts), rb(npts), gta(3, npts), gtb(3, npts))
      call eval_density_batch(fld%basis, fld%state, pts, ra, rb, grad_tau_a=gta, grad_tau_b=gtb)
      grad = gta + gtb
      deallocate(ra, rb, gta, gtb)
    else
      call fd_grad_lap(fld, pts, grad)
    end if
  end subroutine eval_grad_for_hess

  subroutine fd_hess_from_grad(fld, pts, hess)
    type(field_t), intent(in)  :: fld
    real(dp),      intent(in)  :: pts(:,:)
    real(dp),      intent(out) :: hess(:,:)
    integer(i32) :: npts, d
    real(dp) :: inv2h
    real(dp), allocatable :: p_shift(:,:), gp(:,:), gm(:,:)

    npts  = size(pts, 2, kind=i32)
    inv2h = 0.5_dp / FD_HESS_STEP
    allocate(p_shift(3, npts), gp(3, npts), gm(3, npts))
    do d = 1_i32, 3_i32
      p_shift = pts
      p_shift(d, :) = pts(d, :) + FD_HESS_STEP
      call eval_grad_for_hess(fld, p_shift, gp)
      p_shift(d, :) = pts(d, :) - FD_HESS_STEP
      call eval_grad_for_hess(fld, p_shift, gm)
      if (d == 1_i32) then
        hess(1, :) = (gp(1, :) - gm(1, :)) * inv2h
        hess(2, :) = (gp(2, :) - gm(2, :)) * inv2h
        hess(3, :) = (gp(3, :) - gm(3, :)) * inv2h
      else if (d == 2_i32) then
        hess(2, :) = 0.5_dp * (hess(2, :) + (gp(1, :) - gm(1, :)) * inv2h)
        hess(4, :) = (gp(2, :) - gm(2, :)) * inv2h
        hess(5, :) = (gp(3, :) - gm(3, :)) * inv2h
      else
        hess(3, :) = 0.5_dp * (hess(3, :) + (gp(1, :) - gm(1, :)) * inv2h)
        hess(5, :) = 0.5_dp * (hess(5, :) + (gp(2, :) - gm(2, :)) * inv2h)
        hess(6, :) = (gp(3, :) - gm(3, :)) * inv2h
      end if
    end do
    deallocate(p_shift, gp, gm)
  end subroutine fd_hess_from_grad

  subroutine field_eval_point(fld, r, val, grad, hess, err)
    type(field_t), intent(in) :: fld
    real(dp),      intent(in) :: r(3)
    real(dp),      intent(out) :: val
    real(dp),      intent(out), optional :: grad(3), hess(6)
    type(error_t), intent(inout) :: err
    real(dp) :: pts(3, 1), v(1), g(3, 1), h(6, 1)

    pts(:, 1) = r
    if (present(grad) .and. present(hess)) then
      call field_eval_batch(fld, pts, v, grad=g, hess=h, err=err)
      grad = g(:, 1); hess = h(:, 1)
    else if (present(grad)) then
      call field_eval_batch(fld, pts, v, grad=g, err=err)
      grad = g(:, 1)
    else if (present(hess)) then
      call field_eval_batch(fld, pts, v, hess=h, err=err)
      hess = h(:, 1)
    else
      call field_eval_batch(fld, pts, v, err=err)
    end if
    val = v(1)
  end subroutine field_eval_point

end module librsbint_field_api
