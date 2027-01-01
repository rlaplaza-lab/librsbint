module librsbint_field_api
  use librsbint_kinds,         only: dp, i32
  use librsbint_errors,        only: error_t, LIBRSBINT_ERR_INVALID_ARG
  use librsbint_lattice,       only: lattice_t, lattice_mic_vec
  use librsbint_basis,         only: gaussian_basis_t
  use librsbint_orbitals,      only: electronic_state_t, REPR_GRID
  use librsbint_periodic_grid, only: periodic_grid_t, periodic_grid_eval_scalar_batch
  use librsbint_density,       only: eval_density_batch
  use librsbint_elf,           only: eval_elf_batch, eval_elf_flow_batch, &
                                     ELF_DEFAULT_RHO_MIN, ELF_DEFAULT_REG_EPS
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
  integer(i32), parameter, public :: FIELD_ENERGY_PROXY     = 9_i32  ! rho + 0.25*tau for energy-aware grids
  integer(i32), parameter, public :: FIELD_PERIODIC_GRID    = 10_i32 ! C^2 periodic tricubic B-spline 3D grid

  real(dp), parameter :: FD_HESS_STEP = 5.0e-4_dp
  real(dp), parameter :: LOG_RHO_FLOOR = 1.0e-30_dp
  integer(i32), parameter :: H_I(6) = [1, 1, 1, 2, 2, 3]
  integer(i32), parameter :: H_J(6) = [1, 2, 3, 2, 3, 3]

  type, public :: field_t
    integer(i32) :: kind = FIELD_NONE
    type(lattice_t)                   :: lattice
    type(gaussian_basis_t),   pointer :: basis => null()
    type(electronic_state_t), pointer :: state => null()
    type(periodic_grid_t),    pointer :: pgrid => null()
    logical  :: pgrid_use_log = .true.
    real(dp) :: elf_rho_min = ELF_DEFAULT_RHO_MIN
    real(dp) :: elf_reg_eps = ELF_DEFAULT_REG_EPS
    integer(i32) :: ngauss = 0_i32
    real(dp), allocatable :: g_centers(:,:) ! (3, ngauss)
    real(dp), allocatable :: g_alphas(:)    ! (ngauss)
    real(dp), allocatable :: g_amps(:)      ! (ngauss)
    integer(i32) :: proxy_natom = 0_i32
    real(dp), allocatable :: proxy_nuc_coords(:,:)
    real(dp), allocatable :: proxy_nuc_charges(:)
  end type field_t

  public :: field_make_electronic, field_make_analytic_gauss, field_make_periodic_grid
  public :: field_eval_batch, field_eval_point
  public :: field_eval_flow_batch, field_eval_flow_point

contains

  subroutine field_make_electronic(kind_id, basis, state, fld, err, nuc_coords, nuc_charges)
    integer(i32), intent(in) :: kind_id
    type(gaussian_basis_t),   target, intent(in) :: basis
    type(electronic_state_t), target, intent(in) :: state
    type(field_t), intent(out) :: fld
    type(error_t), intent(inout) :: err
    real(dp), intent(in), optional :: nuc_coords(:,:), nuc_charges(:)
    integer(i32) :: na

    if ((kind_id < FIELD_RHO .or. kind_id > FIELD_ELF) .and. &
        kind_id /= FIELD_NEG_LAP_RHO .and. kind_id /= FIELD_ENERGY_PROXY) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid electronic field kind")
      return
    end if
    fld%kind  = kind_id
    fld%basis => basis
    fld%state => state
    if (state%repr_kind == REPR_GRID .and. associated(state%pgrid)) then
      fld%lattice = state%pgrid%lattice
    else if (basis%is_periodic) then
      fld%lattice = basis%lattice
    end if
    if (present(nuc_coords) .and. present(nuc_charges)) then
      na = min(size(nuc_coords, 2, kind=i32), size(nuc_charges, kind=i32))
      if (na > 0_i32) then
        fld%proxy_natom = na
        allocate(fld%proxy_nuc_coords(3, na), fld%proxy_nuc_charges(na))
        fld%proxy_nuc_coords  = nuc_coords(:, 1:na)
        fld%proxy_nuc_charges = nuc_charges(1:na)
      end if
    end if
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

  subroutine field_make_periodic_grid(pgrid, fld, err, use_log_flow)
    type(periodic_grid_t), target, intent(in) :: pgrid
    type(field_t),                 intent(out) :: fld
    type(error_t),                 intent(inout) :: err
    logical,                       intent(in), optional :: use_log_flow

    if (.not. pgrid%ready) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "periodic_grid_t must be initialized")
      return
    end if
    fld%kind          = FIELD_PERIODIC_GRID
    fld%lattice       = pgrid%lattice
    fld%pgrid         => pgrid
    fld%pgrid_use_log = .true.
    if (present(use_log_flow)) fld%pgrid_use_log = use_log_flow
    call err%clear()
  end subroutine field_make_periodic_grid

  subroutine field_eval_batch(fld, pts, val, grad, hess, err)
    type(field_t), intent(in)  :: fld
    real(dp),      intent(in)  :: pts(:,:)
    real(dp),      intent(out) :: val(:)
    real(dp),      intent(out), optional :: grad(:,:)
    real(dp),      intent(out), optional :: hess(:,:)
    type(error_t), intent(inout) :: err

    integer(i32) :: npts, q, k
    real(dp), allocatable :: ra(:), rb(:), ga(:,:), gb(:,:), ta(:), tb(:), gta(:,:), gtb(:,:)
    real(dp), allocatable :: hta(:,:), htb(:,:), la(:), lb(:), gla(:,:), glb(:,:)
    real(dp) :: dx, dy, dz, r2, a, gval, f2a, f4a2

    npts = size(pts, 2, kind=i32)
    if (npts <= 0_i32) then
      call err%clear(); return
    end if

    select case (fld%kind)
    case (FIELD_RHO)
      allocate(ra(npts), rb(npts))
      if (present(grad) .and. present(hess)) then
        allocate(ga(3, npts), gb(3, npts))
        call eval_density_batch(fld%basis, fld%state, pts, ra, rb, &
                                grad_a=ga, grad_b=gb, hess_tot=hess)
        grad = ga + gb
        deallocate(ga, gb)
      else if (present(grad)) then
        allocate(ga(3, npts), gb(3, npts))
        call eval_density_batch(fld%basis, fld%state, pts, ra, rb, &
                                grad_a=ga, grad_b=gb)
        grad = ga + gb
        deallocate(ga, gb)
      else if (present(hess)) then
        call eval_density_batch(fld%basis, fld%state, pts, ra, rb, hess_tot=hess)
      else
        call eval_density_batch(fld%basis, fld%state, pts, ra, rb)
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
      if (present(grad) .and. present(hess)) then
        allocate(gta(3, npts), gtb(3, npts), hta(6, npts), htb(6, npts))
        call eval_density_batch(fld%basis, fld%state, pts, ra, rb, &
                                tau_a=ta, tau_b=tb, grad_tau_a=gta, grad_tau_b=gtb, &
                                hess_tau_a=hta, hess_tau_b=htb)
        grad = gta + gtb
        hess = hta + htb
        deallocate(gta, gtb, hta, htb)
      else if (present(grad)) then
        allocate(gta(3, npts), gtb(3, npts))
        call eval_density_batch(fld%basis, fld%state, pts, ra, rb, &
                                tau_a=ta, tau_b=tb, grad_tau_a=gta, grad_tau_b=gtb)
        grad = gta + gtb
        deallocate(gta, gtb)
      else if (present(hess)) then
        allocate(hta(6, npts), htb(6, npts))
        call eval_density_batch(fld%basis, fld%state, pts, ra, rb, &
                                tau_a=ta, tau_b=tb, hess_tau_a=hta, hess_tau_b=htb)
        hess = hta + htb
        deallocate(hta, htb)
      else
        call eval_density_batch(fld%basis, fld%state, pts, ra, rb, tau_a=ta, tau_b=tb)
      end if
      val = ta + tb
      deallocate(ra, rb, ta, tb)

    case (FIELD_ENERGY_PROXY)
      allocate(ra(npts), rb(npts), ta(npts), tb(npts))
      call eval_density_batch(fld%basis, fld%state, pts, ra, rb, tau_a=ta, tau_b=tb)
      val = (ra + rb) + (ta + tb)
      if (fld%proxy_natom > 0_i32) then
        block
          real(dp) :: dr_m(3)
          do q = 1_i32, npts
            gval = 0.0_dp
            do k = 1_i32, fld%proxy_natom
              if (fld%lattice%is_periodic) then
                call lattice_mic_vec(fld%lattice, fld%proxy_nuc_coords(:, k), pts(:, q), dr_m)
                dx = dr_m(1); dy = dr_m(2); dz = dr_m(3)
              else
                dx = pts(1, q) - fld%proxy_nuc_coords(1, k)
                dy = pts(2, q) - fld%proxy_nuc_coords(2, k)
                dz = pts(3, q) - fld%proxy_nuc_coords(3, k)
              end if
              gval = gval + fld%proxy_nuc_charges(k) / sqrt(dx*dx + dy*dy + dz*dz + 0.04_dp)
            end do
            val(q) = val(q) + 0.50_dp * (ra(q) + rb(q)) * gval
          end do
        end block
      end if
      deallocate(ra, rb, ta, tb)

    case (FIELD_PERIODIC_GRID)
      if (.not. associated(fld%pgrid)) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "FIELD_PERIODIC_GRID missing pgrid pointer")
        return
      end if
      call periodic_grid_eval_scalar_batch(fld%pgrid, pts, val, grad=grad, hess=hess)

    case (FIELD_LAP_RHO, FIELD_NEG_LAP_RHO)
      allocate(ra(npts), rb(npts), la(npts), lb(npts))
      if (present(grad)) then
        allocate(gla(3, npts), glb(3, npts))
        call eval_density_batch(fld%basis, fld%state, pts, ra, rb, &
                                lap_a=la, lap_b=lb, grad_lap_a=gla, grad_lap_b=glb)
        if (fld%kind == FIELD_LAP_RHO) then
          val  = la + lb
          grad = gla + glb
        else
          val  = -(la + lb)
          grad = -(gla + glb)
        end if
        deallocate(gla, glb)
      else
        call eval_density_batch(fld%basis, fld%state, pts, ra, rb, lap_a=la, lap_b=lb)
        if (fld%kind == FIELD_LAP_RHO) then
          val = la + lb
        else
          val = -(la + lb)
        end if
      end if
      deallocate(ra, rb, la, lb)
      if (present(hess)) call fd_hess_from_analytic_grad_lap(fld, pts, hess)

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

  ! Monotone-conditioned flow potential for gradient ascent and critical-point optimization:
  !   - Positive density/Gaussian fields: F_tilde = ln(F), grad = grad(F)/F
  !   - ELF: F_tilde = -asinh(chi), removing the flat-plateau singularity near eta = 1
  !   - Other fields (lap_rho, tau, signed Gaussians): identity F_tilde = F
  ! Optionally returns raw physical scalar value in phys_val.
  subroutine field_eval_flow_batch(fld, pts, flow_val, flow_grad, flow_hess, phys_val, err)
    type(field_t), intent(in)  :: fld
    real(dp),      intent(in)  :: pts(:,:)
    real(dp),      intent(out) :: flow_val(:)
    real(dp),      intent(out), optional :: flow_grad(:,:)
    real(dp),      intent(out), optional :: flow_hess(:,:)
    real(dp),      intent(out), optional :: phys_val(:)
    type(error_t), intent(inout) :: err

    integer(i32) :: npts, q, c
    logical :: use_log
    real(dp), allocatable :: pv(:), pg(:,:), ph(:,:)
    real(dp) :: inv_v

    npts = size(pts, 2, kind=i32)
    if (npts <= 0_i32) then
      call err%clear(); return
    end if

    if (fld%kind == FIELD_ELF) then
      call eval_elf_flow_batch(fld%basis, fld%state, pts, flow_val, &
                               flow_grad=flow_grad, flow_hess=flow_hess, &
                               eta_val=phys_val, rho_min=fld%elf_rho_min, reg_eps=fld%elf_reg_eps)
      call err%clear(); return
    end if

    use_log = (fld%kind == FIELD_RHO .or. fld%kind == FIELD_RHO_ALPHA .or. fld%kind == FIELD_RHO_BETA)
    if (fld%kind == FIELD_PERIODIC_GRID) use_log = fld%pgrid_use_log
    if (fld%kind == FIELD_ANALYTIC_GAUSS .and. allocated(fld%g_amps)) then
      use_log = all(fld%g_amps > 0.0_dp)
    end if

    if (.not. use_log) then
      call field_eval_batch(fld, pts, flow_val, grad=flow_grad, hess=flow_hess, err=err)
      if (present(phys_val) .and. err%is_ok()) phys_val(1:npts) = flow_val(1:npts)
      return
    end if

    allocate(pv(npts))
    if (present(flow_grad) .or. present(flow_hess)) then
      allocate(pg(3, npts))
    else
      allocate(pg(1, 1))
    end if
    if (present(flow_hess)) then
      allocate(ph(6, npts))
      call field_eval_batch(fld, pts, pv, grad=pg, hess=ph, err=err)
    else if (present(flow_grad)) then
      allocate(ph(1, 1))
      call field_eval_batch(fld, pts, pv, grad=pg, err=err)
    else
      allocate(ph(1, 1))
      call field_eval_batch(fld, pts, pv, err=err)
    end if
    if (.not. err%is_ok()) then
      deallocate(pv, pg, ph); return
    end if

    do q = 1_i32, npts
      if (present(phys_val)) phys_val(q) = pv(q)
      if (pv(q) > LOG_RHO_FLOOR) then
        inv_v = 1.0_dp / pv(q)
        flow_val(q) = log(pv(q))
        if (present(flow_grad)) flow_grad(:, q) = inv_v * pg(:, q)
        if (present(flow_hess)) then
          do c = 1_i32, 6_i32
            flow_hess(c, q) = inv_v * ph(c, q) - (inv_v * inv_v) * pg(H_I(c), q) * pg(H_J(c), q)
          end do
        end if
      else
        flow_val(q) = log(LOG_RHO_FLOOR)
        if (present(flow_grad)) flow_grad(:, q) = 0.0_dp
        if (present(flow_hess)) flow_hess(:, q) = 0.0_dp
      end if
    end do

    deallocate(pv, pg, ph)
    call err%clear()
  end subroutine field_eval_flow_batch

  subroutine fd_hess_from_analytic_grad_lap(fld, pts, hess)
    type(field_t), intent(in)  :: fld
    real(dp),      intent(in)  :: pts(:,:)
    real(dp),      intent(out) :: hess(:,:)
    integer(i32) :: npts, d
    real(dp) :: inv2h
    real(dp), allocatable :: p_shift(:,:), vp(:), vm(:), gp(:,:), gm(:,:)
    type(error_t) :: loc_err

    npts  = size(pts, 2, kind=i32)
    inv2h = 0.5_dp / FD_HESS_STEP
    allocate(p_shift(3, npts), vp(npts), vm(npts), gp(3, npts), gm(3, npts))
    do d = 1_i32, 3_i32
      p_shift = pts
      p_shift(d, :) = pts(d, :) + FD_HESS_STEP
      call field_eval_batch(fld, p_shift, vp, grad=gp, err=loc_err)
      p_shift(d, :) = pts(d, :) - FD_HESS_STEP
      call field_eval_batch(fld, p_shift, vm, grad=gm, err=loc_err)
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
    deallocate(p_shift, vp, vm, gp, gm)
  end subroutine fd_hess_from_analytic_grad_lap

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

  subroutine field_eval_flow_point(fld, r, flow_val, flow_grad, flow_hess, phys_val, err)
    type(field_t), intent(in) :: fld
    real(dp),      intent(in) :: r(3)
    real(dp),      intent(out) :: flow_val
    real(dp),      intent(out), optional :: flow_grad(3), flow_hess(6), phys_val
    type(error_t), intent(inout) :: err
    real(dp) :: pts(3, 1), fv(1), fg(3, 1), fh(6, 1), pv(1)

    pts(:, 1) = r
    if (present(flow_grad) .and. present(flow_hess)) then
      call field_eval_flow_batch(fld, pts, fv, flow_grad=fg, flow_hess=fh, phys_val=pv, err=err)
      flow_grad = fg(:, 1); flow_hess = fh(:, 1)
    else if (present(flow_grad)) then
      call field_eval_flow_batch(fld, pts, fv, flow_grad=fg, phys_val=pv, err=err)
      flow_grad = fg(:, 1)
    else if (present(flow_hess)) then
      call field_eval_flow_batch(fld, pts, fv, flow_hess=fh, phys_val=pv, err=err)
      flow_hess = fh(:, 1)
    else
      call field_eval_flow_batch(fld, pts, fv, phys_val=pv, err=err)
    end if
    flow_val = fv(1)
    if (present(phys_val)) phys_val = pv(1)
  end subroutine field_eval_flow_point

end module librsbint_field_api
