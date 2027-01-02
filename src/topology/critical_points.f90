module librsbint_critical_points
  use librsbint_kinds,     only: dp, i32
  use librsbint_errors,    only: error_t
  use librsbint_utils,     only: dsyev
  use librsbint_lattice,   only: lattice_wrap_cart, lattice_cart_to_frac
  use librsbint_density,   only: hess6_to_mat3
  use librsbint_field_api, only: field_t, FIELD_ELF, field_eval_point, field_eval_flow_point
  implicit none
  private

  integer(i32), parameter, public :: CP_TYPE_NONE      =  0_i32
  integer(i32), parameter, public :: CP_TYPE_ATTRACTOR = -3_i32 ! (3, -3) local maximum (index 0)
  integer(i32), parameter, public :: CP_TYPE_BOND      = -1_i32 ! (3, -1) saddle        (index 1)
  integer(i32), parameter, public :: CP_TYPE_RING      =  1_i32 ! (3, +1) saddle        (index 2)
  integer(i32), parameter, public :: CP_TYPE_CAGE      =  3_i32 ! (3, +3) local minimum (index 3)

  integer(i32), parameter, public :: CP_MODE_MAXIMUM   = 1_i32  ! target (3,-3): 3 neg eigs
  integer(i32), parameter, public :: CP_MODE_ANY       = 2_i32  ! any stationary point
  integer(i32), parameter, public :: CP_MODE_BOND      = 3_i32  ! target (3,-1): 2 neg, 1 pos
  integer(i32), parameter, public :: CP_MODE_RING      = 4_i32  ! target (3,+1): 1 neg, 2 pos
  integer(i32), parameter, public :: CP_MODE_CAGE      = 5_i32  ! target (3,+3): 3 pos eigs

  real(dp), parameter :: DEFAULT_ZERO_EIG_TOL = 1.0e-10_dp
  real(dp), parameter :: DEFAULT_GRAD_TOL     = 1.0e-8_dp
  real(dp), parameter :: DEFAULT_TRUST_MAX    = 0.25_dp
  real(dp), parameter :: FLAT_ELF_MIN_VAL     = 0.99_dp
  real(dp), parameter :: DEGEN_ELF_MIN_VAL    = 0.25_dp

  public :: find_critical_point, hessian_eigen3, classify_hessian_eigs

contains

  subroutine hessian_eigen3(h6, eigs, vecs, ok)
    real(dp), intent(in)  :: h6(6)
    real(dp), intent(out) :: eigs(3), vecs(3, 3)
    logical,  intent(out) :: ok
    real(dp) :: work(16)
    integer  :: info

    call hess6_to_mat3(h6, vecs)
    eigs = 0.0_dp
    call dsyev('V', 'U', 3, vecs, 3, eigs, work, 16, info)
    ok = (info == 0)
  end subroutine hessian_eigen3

  pure integer(i32) function classify_hessian_eigs(eigs, zero_tol) result(cp_type)
    real(dp), intent(in) :: eigs(3)
    real(dp), intent(in), optional :: zero_tol
    real(dp) :: tol
    integer(i32) :: npos, nneg, i

    tol = DEFAULT_ZERO_EIG_TOL
    if (present(zero_tol)) tol = zero_tol

    npos = 0_i32
    nneg = 0_i32
    do i = 1_i32, 3_i32
      if (eigs(i) > tol) then
        npos = npos + 1_i32
      else if (eigs(i) < -tol) then
        nneg = nneg + 1_i32
      end if
    end do

    if (npos + nneg < 3_i32) then
      cp_type = CP_TYPE_NONE
    else
      cp_type = npos - nneg
    end if
  end function classify_hessian_eigs

  ! Solve the (m+1)x(m+1) Rational Function Optimization (RFO) secular eigenproblem on a subspace:
  !   want_max = .true.  => choose largest eigenvalue mu_max >= max(0, max(lam)) to MAXIMIZE
  !   want_max = .false. => choose smallest eigenvalue mu_min <= min(0, min(lam)) to MINIMIZE
  subroutine rfo_subspace_step(m, lam, g_sub, want_max, step_sub)
    integer(i32), intent(in)  :: m
    real(dp),     intent(in)  :: lam(m), g_sub(m)
    logical,      intent(in)  :: want_max
    real(dp),     intent(out) :: step_sub(m)

    real(dp) :: aug(4, 4), eigs(4), work(32), mu, denom
    integer  :: info, n_aug, i, pick

    step_sub = 0.0_dp
    if (m <= 0_i32) return

    n_aug = int(m) + 1
    aug   = 0.0_dp
    do i = 1, int(m)
      aug(i, i)     = lam(i)
      aug(i, n_aug) = g_sub(i)
      aug(n_aug, i) = g_sub(i)
    end do

    call dsyev('V', 'U', n_aug, aug, 4, eigs, work, 32, info)
    if (info /= 0) then
      do i = 1, int(m)
        if (want_max) then
          denom = min(lam(i) - max(0.0_dp, maxval(lam)) - 1.0e-6_dp, -1.0e-6_dp)
        else
          denom = max(lam(i) - min(0.0_dp, minval(lam)) + 1.0e-6_dp,  1.0e-6_dp)
        end if
        step_sub(i) = -g_sub(i) / denom
      end do
      return
    end if

    pick = merge(n_aug, 1, want_max)
    mu   = eigs(pick)
    do i = 1, int(m)
      if (want_max) then
        denom = min(lam(i) - mu, -1.0e-12_dp)
      else
        denom = max(lam(i) - mu,  1.0e-12_dp)
      end if
      step_sub(i) = -g_sub(i) / denom
    end do
  end subroutine rfo_subspace_step

  ! Classify stationary point using flow Hessian (better conditioned for ELF plateaus)
  ! and report physical Hessian eigenvalues. Also accepts flat eta=1 2e ELF plateaus and
  ! degenerate 1D toroidal / 2D spherical-shell ELF attractor manifolds.
  subroutine finalize_cp_classification(fld, r, mode, flow_eigs, flow_vecs, phys_val, phys_eigs, cp_type, err)
    type(field_t), intent(in)    :: fld
    real(dp),      intent(in)    :: r(3), flow_eigs(3), flow_vecs(3, 3)
    integer(i32),  intent(in)    :: mode
    real(dp),      intent(out)   :: phys_val, phys_eigs(3)
    integer(i32),  intent(out)   :: cp_type
    type(error_t), intent(inout) :: err

    real(dp), parameter :: FLAT_PROBES(4)  = [5.0e-3_dp, 5.0e-2_dp, 0.20_dp, 0.50_dp]
    real(dp), parameter :: DEGEN_PROBES(2) = [5.0e-3_dp, 2.0e-2_dp]
    real(dp) :: h6_phys(6), vecs_p(3, 3), r_st(3), v_st, v_nb_min
    integer(i32) :: ax, sgn, ip
    logical :: ok_p, is_local_max, dropped_any

    call field_eval_point(fld, r, phys_val, hess=h6_phys, err=err)
    if (.not. err%is_ok()) return
    call hessian_eigen3(h6_phys, phys_eigs, vecs_p, ok_p)
    if (.not. ok_p) phys_eigs = flow_eigs

    cp_type = classify_hessian_eigs(flow_eigs)
    if (cp_type == CP_TYPE_NONE) cp_type = classify_hessian_eigs(phys_eigs)

    ! 1. Degenerate 1D ring / 2D spherical-shell ELF maxima: at least one strictly negative
    !    transverse curvature, no positive curvature, and non-increasing along flat eigenvectors.
    if (mode == CP_MODE_MAXIMUM .and. cp_type == CP_TYPE_NONE .and. fld%kind == FIELD_ELF .and. &
        phys_val >= DEGEN_ELF_MIN_VAL .and. minval(flow_eigs) <= -1.0e-4_dp .and. &
        maxval(flow_eigs) <= 1.0e-5_dp) then
      is_local_max = .true.
      do ax = 1_i32, 3_i32
        if (flow_eigs(ax) <= -1.0e-5_dp) cycle
        do ip = 1_i32, 2_i32
          do sgn = -1_i32, 1_i32, 2_i32
            r_st = r + real(sgn, dp) * DEGEN_PROBES(ip) * flow_vecs(:, ax)
            call field_eval_point(fld, r_st, v_st, err=err)
            if (.not. err%is_ok()) return
            if (v_st > phys_val + 1.0e-6_dp) then
              is_local_max = .false.; exit
            end if
          end do
          if (.not. is_local_max) exit
        end do
        if (.not. is_local_max) exit
      end do
      if (is_local_max) cp_type = CP_TYPE_ATTRACTOR
    end if

    ! 2. Flat eta ~ 1.0 valence plateaus (e.g. 2e V(Li,Li) in Li2): probe multi-scale radii.
    if (mode == CP_MODE_MAXIMUM .and. cp_type == CP_TYPE_NONE .and. &
        phys_val > FLAT_ELF_MIN_VAL .and. maxval(flow_eigs) <= 1.0e-6_dp) then
      is_local_max = .true.
      dropped_any  = .false.
      v_nb_min     = phys_val
      do ip = 1_i32, 4_i32
        do ax = 1_i32, 3_i32
          do sgn = -1_i32, 1_i32, 2_i32
            r_st = r
            r_st(ax) = r(ax) + real(sgn, dp) * FLAT_PROBES(ip)
            call field_eval_point(fld, r_st, v_st, err=err)
            if (.not. err%is_ok()) return
            if (ip <= 2_i32 .and. v_st > phys_val + 1.0e-10_dp) is_local_max = .false.
            if (v_st < phys_val - 1.0e-12_dp) dropped_any = .true.
            v_nb_min = min(v_nb_min, v_st)
          end do
        end do
        if (.not. is_local_max .or. dropped_any) exit
      end do
      if (is_local_max .and. (dropped_any .or. (fld%kind == FIELD_ELF .and. phys_val >= 0.9999_dp))) then
        cp_type = CP_TYPE_ATTRACTOR
      end if
    end if
    call err%clear()
  end subroutine finalize_cp_classification

  pure logical function mode_matches_type(mode, cp_type) result(ok)
    integer(i32), intent(in) :: mode, cp_type
    select case (mode)
    case (CP_MODE_MAXIMUM); ok = (cp_type == CP_TYPE_ATTRACTOR)
    case (CP_MODE_BOND);    ok = (cp_type == CP_TYPE_BOND)
    case (CP_MODE_RING);    ok = (cp_type == CP_TYPE_RING)
    case (CP_MODE_CAGE);    ok = (cp_type == CP_TYPE_CAGE)
    case default;           ok = (cp_type /= CP_TYPE_NONE)
    end select
  end function mode_matches_type

  ! Partitioned Rational Function Optimization (RFO) / Trust-Region Eigenvector Following
  ! on the monotone-conditioned flow potential F_tilde(r), converging quadratically to any
  ! chosen Morse index: MAXIMUM (3,-3), BOND (3,-1), RING (3,+1), CAGE (3,+3), or ANY.
  subroutine find_critical_point(fld, seed, mode, bbox_min, bbox_max, &
                                 cp_pos, cp_val, hess_eigs, cp_type, converged, err, &
                                 grad_tol, max_iter, trust_max)
    type(field_t), intent(in)  :: fld
    real(dp),      intent(in)  :: seed(3), bbox_min(3), bbox_max(3)
    integer(i32),  intent(in)  :: mode
    real(dp),      intent(out) :: cp_pos(3), cp_val, hess_eigs(3)
    integer(i32),  intent(out) :: cp_type
    logical,       intent(out) :: converged
    type(error_t), intent(inout) :: err
    real(dp),      intent(in), optional :: grad_tol, trust_max
    integer(i32),  intent(in), optional :: max_iter

    real(dp) :: gtol, delta, r(3), r_try(3), fval, fval_try, pval, g(3), g_try(3), h6(6)
    real(dp) :: vecs(3, 3), flow_eigs(3), g_eig(3), step_eig(3), step(3), gnorm, gnorm_try, snorm, lam
    integer(i32) :: it, nmax, k, n_desc, n_asc
    logical :: ok_eig, accept

    gtol  = DEFAULT_GRAD_TOL;  if (present(grad_tol))  gtol  = grad_tol
    delta = DEFAULT_TRUST_MAX; if (present(trust_max)) delta = trust_max
    nmax  = 80_i32;            if (present(max_iter))  nmax  = max_iter

    r         = seed
    cp_pos    = seed
    cp_val    = 0.0_dp
    hess_eigs = 0.0_dp
    cp_type   = CP_TYPE_NONE
    converged = .false.
    gnorm     = huge(1.0_dp)

    select case (mode)
    case (CP_MODE_MAXIMUM); n_desc = 0_i32
    case (CP_MODE_BOND);    n_desc = 1_i32
    case (CP_MODE_RING);    n_desc = 2_i32
    case (CP_MODE_CAGE);    n_desc = 3_i32
    case default;           n_desc = -1_i32
    end select
    n_asc = 3_i32 - max(0_i32, n_desc)

    do it = 1_i32, nmax
      call field_eval_flow_point(fld, r, fval, flow_grad=g, flow_hess=h6, phys_val=pval, err=err)
      if (.not. err%is_ok()) return

      gnorm = sqrt(g(1)**2 + g(2)**2 + g(3)**2)
      call hessian_eigen3(h6, flow_eigs, vecs, ok_eig)
      if (.not. ok_eig) then
        cp_pos = r; cp_val = pval
        call err%clear(); return
      end if

      if (gnorm < gtol) then
        cp_pos = r
        call finalize_cp_classification(fld, r, mode, flow_eigs, vecs, cp_val, hess_eigs, cp_type, err)
        if (.not. err%is_ok()) return
        converged = (mode == CP_MODE_ANY) .or. mode_matches_type(mode, cp_type)
        return
      end if

      g_eig = matmul(transpose(vecs), g)
      if (n_desc >= 0_i32) then
        ! Eigenvalues from DSYEV are ascending: 1..n_asc = ascent (most neg), (n_asc+1)..3 = descent (most pos)
        if (n_asc > 0_i32) then
          call rfo_subspace_step(n_asc, flow_eigs(1:n_asc), g_eig(1:n_asc), .true., step_eig(1:n_asc))
        end if
        if (n_desc > 0_i32) then
          call rfo_subspace_step(n_desc, flow_eigs(n_asc + 1_i32:3_i32), &
                                 g_eig(n_asc + 1_i32:3_i32), .false., step_eig(n_asc + 1_i32:3_i32))
        end if
      else
        ! CP_MODE_ANY: damped Levenberg-Marquardt Newton on grad(F_tilde) = 0
        do k = 1_i32, 3_i32
          lam = flow_eigs(k)
          step_eig(k) = -g_eig(k) * lam / (lam * lam + 1.0e-12_dp)
        end do
      end if

      step  = matmul(vecs, step_eig)
      snorm = sqrt(step(1)**2 + step(2)**2 + step(3)**2)
      if (snorm > delta) then
        step  = step * (delta / snorm)
        snorm = delta
      end if

      r_try = r + step
      if (fld%lattice%is_periodic) then
        r_try = lattice_wrap_cart(fld%lattice, r_try)
        block
          real(dp) :: s_try(3)
          integer(i32) :: ax
          logical :: oob
          oob = .false.
          if (fld%lattice%pbc_dim < 3_i32) then
            s_try = lattice_cart_to_frac(fld%lattice, r_try)
            do ax = 1_i32, 3_i32
              if (.not. fld%lattice%pbc(ax) .and. (s_try(ax) < -0.5_dp .or. s_try(ax) > 1.5_dp)) then
                oob = .true.; exit
              end if
            end do
          end if
          if (oob) then
            delta = delta * 0.5_dp
            if (delta < 1.0e-9_dp) exit
            cycle
          end if
        end block
      else if (any(r_try < bbox_min) .or. any(r_try > bbox_max)) then
        delta = delta * 0.5_dp
        if (delta < 1.0e-9_dp) exit
        cycle
      end if

      if (mode == CP_MODE_MAXIMUM .or. mode == CP_MODE_CAGE) then
        call field_eval_flow_point(fld, r_try, fval_try, err=err)
        if (.not. err%is_ok()) return
        if (mode == CP_MODE_MAXIMUM) then
          accept = (fval_try >= fval - 1.0e-14_dp * max(1.0_dp, abs(fval)))
        else
          accept = (fval_try <= fval + 1.0e-14_dp * max(1.0_dp, abs(fval)))
        end if
      else
        ! Saddle or CP_MODE_ANY: accept if gradient norm decreases or when already near-quadratic
        call field_eval_flow_point(fld, r_try, fval_try, flow_grad=g_try, err=err)
        if (.not. err%is_ok()) return
        gnorm_try = sqrt(g_try(1)**2 + g_try(2)**2 + g_try(3)**2)
        accept = (gnorm_try <= 1.25_dp * gnorm) .or. (delta <= 1.0e-4_dp)
      end if

      if (accept) then
        r = r_try
        if (snorm >= 0.9_dp * delta) delta = min(0.5_dp, delta * 1.3_dp)
        if (snorm < 1.0e-11_dp .and. gnorm < 1.0e-5_dp) then
          call field_eval_flow_point(fld, r, fval, flow_grad=g, flow_hess=h6, err=err)
          if (.not. err%is_ok()) return
          call hessian_eigen3(h6, flow_eigs, vecs, ok_eig)
          cp_pos = r
          if (.not. ok_eig) then
            call field_eval_point(fld, r, cp_val, err=err)
            return
          end if
          call finalize_cp_classification(fld, r, mode, flow_eigs, vecs, cp_val, hess_eigs, cp_type, err)
          if (.not. err%is_ok()) return
          converged = (mode == CP_MODE_ANY) .or. mode_matches_type(mode, cp_type)
          return
        end if
      else
        delta = delta * 0.5_dp
        if (delta < 1.0e-9_dp) exit
      end if
    end do

    ! Accept nearly-stationary ELF maxima/manifolds where trust-region hit floor with tiny gradient
    if (mode == CP_MODE_MAXIMUM .and. gnorm < 1.0e-4_dp) then
      call field_eval_flow_point(fld, r, fval, flow_grad=g, flow_hess=h6, err=err)
      if (.not. err%is_ok()) return
      call hessian_eigen3(h6, flow_eigs, vecs, ok_eig)
      if (ok_eig) then
        cp_pos = r
        call finalize_cp_classification(fld, r, mode, flow_eigs, vecs, cp_val, hess_eigs, cp_type, err)
        if (.not. err%is_ok()) return
        converged = mode_matches_type(mode, cp_type)
        return
      end if
    end if

    cp_pos = r
    call field_eval_point(fld, r, cp_val, err=err)
  end subroutine find_critical_point

end module librsbint_critical_points
