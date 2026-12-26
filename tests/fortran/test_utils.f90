module librsbint_test_utils
  use librsbint_kinds,      only: dp, i32, i64
  use librsbint_constants,  only: PI
  use librsbint_errors,     only: error_t
  use librsbint_basis,      only: gaussian_basis_t, basis_build, NORM_RAW_UNIT
  use librsbint_orbitals,   only: electronic_state_t, state_build
  use librsbint_field_api,  only: field_t, field_make_analytic_gauss
  use librsbint_partition,  only: partition_t, PART_KIND_GRADIENT_FIELD
  use librsbint_attractors, only: partition_from_field
  use librsbint_adaptive,   only: quadrature_t, build_adaptive_quadrature
  implicit none
  private

  public :: assert_ok, assert_close, make_1s_atom_state, make_double_gauss_quad

contains

  subroutine assert_ok(err, msg)
    type(error_t),    intent(in) :: err
    character(len=*), intent(in) :: msg
    if (.not. err%is_ok()) then
      write(*, '(A,A,A,I0,A,A)') "FAIL [", trim(msg), "] rc=", err%code, ": ", trim(err%message)
      error stop "assert_ok failed"
    end if
  end subroutine assert_ok

  subroutine assert_close(val, ref, tol, msg)
    real(dp),         intent(in) :: val, ref, tol
    character(len=*), intent(in) :: msg
    if (abs(val - ref) > tol) then
      write(*, '(A,A,A,ES20.12,A,ES20.12,A,ES12.4)') "FAIL [", trim(msg), "] val=", val, &
        " ref=", ref, " tol=", tol
      error stop "assert_close failed"
    end if
  end subroutine assert_close

  subroutine make_1s_atom_state(alpha, occ_a, occ_b, is_restricted, bas, st, err)
    real(dp),                 intent(in)  :: alpha, occ_a, occ_b
    logical,                  intent(in)  :: is_restricted
    type(gaussian_basis_t),   intent(out) :: bas
    type(electronic_state_t), intent(out) :: st
    type(error_t),            intent(out) :: err
    real(dp) :: s1(1, 1), da(1, 1), db(1, 1), c1(1, 1), oa(1), ob(1)

    call basis_build(1_i32, reshape([0.0_dp, 0.0_dp, 0.0_dp], [3, 1]), 1_i32, &
                     [0_i32], [0_i32], [1_i32], [0_i32, 1_i32], [alpha], [1.0_dp], &
                     NORM_RAW_UNIT, bas, err)
    if (.not. err%is_ok()) return
    s1(1, 1) = 1.0_dp; c1(1, 1) = 1.0_dp
    da(1, 1) = occ_a;  db(1, 1) = occ_b
    oa(1)    = occ_a;  ob(1)    = occ_b
    if (is_restricted) then
      call state_build(1_i32, s1, da, da, occ_a, occ_a, .true., .false., st, err, &
                       mo_coeff_alpha=c1, mo_occ_alpha=oa)
    else
      call state_build(1_i32, s1, da, db, occ_a, occ_b, .false., .false., st, err, &
                       mo_coeff_alpha=c1, mo_coeff_beta=c1, mo_occ_alpha=oa, mo_occ_beta=ob)
    end if
  end subroutine make_1s_atom_state

  subroutine make_double_gauss_quad(alpha, sep, atol, max_depth, max_points, fld, part, quad, err)
    real(dp),           intent(in)  :: alpha, sep, atol
    integer(i32),       intent(in)  :: max_depth
    integer(i64),       intent(in)  :: max_points
    type(field_t), target, intent(out) :: fld
    type(partition_t),  intent(out) :: part
    type(quadrature_t), intent(out) :: quad
    type(error_t),      intent(out) :: err
    real(dp) :: centers(3, 2), alphas(2), amps(2), bmin(3), bmax(3)

    centers(:, 1) = [0.0_dp, 0.0_dp, -0.5_dp * sep]
    centers(:, 2) = [0.0_dp, 0.0_dp,  0.5_dp * sep]
    alphas = [alpha, alpha]
    amps   = [(alpha / PI)**1.5_dp, (alpha / PI)**1.5_dp]
    bmin   = [-4.0_dp, -4.0_dp, -5.0_dp]
    bmax   = [ 4.0_dp,  4.0_dp,  5.0_dp]

    call field_make_analytic_gauss(centers, alphas, amps, fld, err)
    if (.not. err%is_ok()) return
    call partition_from_field(PART_KIND_GRADIENT_FIELD, fld, bmin, bmax, part, err, ngrid_axis=9_i32)
    if (.not. err%is_ok()) return
    call build_adaptive_quadrature(part, bmin, bmax, quad, err, fld=fld, atol=atol, &
                                   init_level=2_i32, max_depth=max_depth, &
                                   max_points=max_points, rule_order=4_i32)
  end subroutine make_double_gauss_quad

end module librsbint_test_utils
