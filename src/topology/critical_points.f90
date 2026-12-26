module librsbint_critical_points
  use librsbint_kinds,     only: dp, i32
  use librsbint_errors,    only: error_t
  use librsbint_utils,     only: dsyev
  use librsbint_density,   only: hess6_to_mat3
  use librsbint_field_api, only: field_t, field_eval_point
  implicit none
  private

  integer(i32), parameter, public :: CP_TYPE_NONE      =  0_i32
  integer(i32), parameter, public :: CP_TYPE_ATTRACTOR = -3_i32 ! (3, -3) local maximum
  integer(i32), parameter, public :: CP_TYPE_BOND      = -1_i32 ! (3, -1) saddle
  integer(i32), parameter, public :: CP_TYPE_RING      =  1_i32 ! (3, +1) saddle
  integer(i32), parameter, public :: CP_TYPE_CAGE      =  3_i32 ! (3, +3) local minimum

  integer(i32), parameter, public :: CP_MODE_MAXIMUM   = 1_i32
  integer(i32), parameter, public :: CP_MODE_ANY       = 2_i32

  real(dp), parameter :: DEFAULT_ZERO_EIG_TOL = 1.0e-10_dp
  real(dp), parameter :: DEFAULT_GRAD_TOL     = 1.0e-8_dp
  real(dp), parameter :: DEFAULT_TRUST_MAX    = 0.25_dp
  real(dp), parameter :: FLAT_ELF_MIN_VAL     = 0.99_dp
  real(dp), parameter :: FLAT_ELF_PROBE_H     = 5.0e-3_dp

  public :: find_critical_point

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

  ! Classify stationary point; for saturated ELF plateaus where |eig| < zero_tol,
  ! confirm strict local maximum via 6-point axial stencil probe.
  subroutine finalize_cp_classification(fld, r, val, mode, hess_eigs, cp_type, err)
    type(field_t), intent(in)    :: fld
    real(dp),      intent(in)    :: r(3), val, hess_eigs(3)
    integer(i32),  intent(in)    :: mode
    integer(i32),  intent(out)   :: cp_type
    type(error_t), intent(inout) :: err

    real(dp) :: r_st(3), v_st, v_nb_max
    integer(i32) :: ax, sgn
    logical :: is_local_max

    cp_type = classify_hessian_eigs(hess_eigs)
    if (mode == CP_MODE_MAXIMUM .and. cp_type == CP_TYPE_NONE .and. &
        val > FLAT_ELF_MIN_VAL .and. maxval(hess_eigs) <= 1.0e-9_dp) then
      is_local_max = .true.
      v_nb_max = -huge(1.0_dp)
      do ax = 1_i32, 3_i32
        do sgn = -1_i32, 1_i32, 2_i32
          r_st = r
          r_st(ax) = r(ax) + real(sgn, dp) * FLAT_ELF_PROBE_H
          call field_eval_point(fld, r_st, v_st, err=err)
          if (.not. err%is_ok()) return
          v_nb_max = max(v_nb_max, v_st)
          if (v_st > val + 1.0e-12_dp) is_local_max = .false.
        end do
      end do
      if (is_local_max .and. v_nb_max < val - 1.0e-14_dp) then
        cp_type = CP_TYPE_ATTRACTOR
      end if
    end if
    call err%clear()
  end subroutine finalize_cp_classification

  ! Damped trust-region Newton critical-point finder on grad F(r) = 0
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

    real(dp) :: gtol, delta, r(3), r_try(3), val, val_try, g(3), h6(6)
    real(dp) :: vecs(3, 3), g_eig(3), step_eig(3), step(3), gnorm, snorm, lam, damp
    integer(i32) :: it, nmax, k
    logical :: ok_eig

    gtol  = DEFAULT_GRAD_TOL;  if (present(grad_tol))  gtol  = grad_tol
    delta = DEFAULT_TRUST_MAX; if (present(trust_max)) delta = trust_max
    nmax  = 80_i32;            if (present(max_iter))  nmax  = max_iter

    r         = seed
    cp_pos    = seed
    cp_val    = 0.0_dp
    hess_eigs = 0.0_dp
    cp_type   = CP_TYPE_NONE
    converged = .false.

    do it = 1_i32, nmax
      call field_eval_point(fld, r, val, grad=g, hess=h6, err=err)
      if (.not. err%is_ok()) return

      gnorm = sqrt(g(1)**2 + g(2)**2 + g(3)**2)
      call hessian_eigen3(h6, hess_eigs, vecs, ok_eig)
      if (.not. ok_eig) then
        cp_pos = r; cp_val = val
        call err%clear(); return
      end if

      if (gnorm < gtol) then
        cp_pos = r; cp_val = val
        call finalize_cp_classification(fld, r, val, mode, hess_eigs, cp_type, err)
        if (.not. err%is_ok()) return
        converged = (mode == CP_MODE_ANY) .or. (cp_type == CP_TYPE_ATTRACTOR)
        return
      end if

      g_eig = matmul(transpose(vecs), g)
      if (mode == CP_MODE_MAXIMUM) then
        damp = max(0.0_dp, maxval(hess_eigs)) + 1.0e-8_dp
        do k = 1_i32, 3_i32
          lam = min(hess_eigs(k) - damp, -1.0e-8_dp)
          step_eig(k) = -g_eig(k) / lam
        end do
      else
        do k = 1_i32, 3_i32
          lam = hess_eigs(k)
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
      if (any(r_try < bbox_min) .or. any(r_try > bbox_max)) then
        delta = delta * 0.5_dp
        if (delta < 1.0e-9_dp) exit
        cycle
      end if

      if (mode == CP_MODE_MAXIMUM) then
        call field_eval_point(fld, r_try, val_try, err=err)
        if (.not. err%is_ok()) return
        if (val_try >= val - 1.0e-14_dp) then
          r = r_try
          if (snorm >= 0.9_dp * delta) delta = min(0.5_dp, delta * 1.3_dp)
          if (snorm < 1.0e-11_dp .and. gnorm < 1.0e-5_dp) then
            call field_eval_point(fld, r, val, grad=g, hess=h6, err=err)
            if (.not. err%is_ok()) return
            call hessian_eigen3(h6, hess_eigs, vecs, ok_eig)
            cp_pos = r; cp_val = val
            if (.not. ok_eig) then
              call err%clear(); return
            end if
            call finalize_cp_classification(fld, r, val, mode, hess_eigs, cp_type, err)
            if (.not. err%is_ok()) return
            converged = (cp_type == CP_TYPE_ATTRACTOR)
            return
          end if
        else
          delta = delta * 0.5_dp
          if (delta < 1.0e-9_dp) exit
        end if
      else
        r = r_try
      end if
    end do

    cp_pos = r
    call field_eval_point(fld, r, cp_val, err=err)
  end subroutine find_critical_point

end module librsbint_critical_points
