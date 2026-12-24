module librsbint_energy_audit
  use librsbint_kinds,    only: dp, i32
  use librsbint_assembly, only: iqa_results_t
  implicit none
  private

  type, public :: iqa_audit_t
    real(dp) :: n_electrons_err     = 0.0_dp
    real(dp) :: assembly_residual   = 0.0_dp
    real(dp) :: kinetic_gauge_diff  = 0.0_dp
    real(dp) :: max_j_asymmetry     = 0.0_dp
    real(dp) :: max_x_asymmetry     = 0.0_dp
    real(dp) :: max_deloc_sum_err   = 0.0_dp
    real(dp) :: unassigned_elec     = 0.0_dp
    real(dp) :: tail_elec           = 0.0_dp
    real(dp) :: ref_energy_diff     = 0.0_dp
  end type iqa_audit_t

  public :: compute_iqa_audit

contains

  pure function compute_iqa_audit(res, expected_nelec, ref_e_total) result(aud)
    type(iqa_results_t), intent(in) :: res
    real(dp),            intent(in) :: expected_nelec
    real(dp),            intent(in), optional :: ref_e_total
    type(iqa_audit_t) :: aud

    integer(i32) :: nb, a, b
    real(dp) :: deloc_row_sum

    nb = res%nbasins
    aud%n_electrons_err    = abs(res%total_electrons - expected_nelec)
    aud%assembly_residual  = res%assembly_residual
    aud%kinetic_gauge_diff = abs(res%total_kinetic_tau - res%total_kinetic_lap)
    aud%unassigned_elec    = res%unassigned_electrons
    aud%tail_elec          = res%tail_electrons

    aud%max_j_asymmetry   = 0.0_dp
    aud%max_x_asymmetry   = 0.0_dp
    aud%max_deloc_sum_err = 0.0_dp

    do a = 1_i32, nb
      deloc_row_sum = 0.0_dp
      do b = 1_i32, nb
        aud%max_j_asymmetry = max(aud%max_j_asymmetry, abs(res%j_matrix(a, b) - res%j_matrix(b, a)))
        aud%max_x_asymmetry = max(aud%max_x_asymmetry, abs(res%x_matrix(a, b) - res%x_matrix(b, a)))
        if (b /= a) deloc_row_sum = deloc_row_sum + res%deloc_matrix(a, b)
      end do
      ! Exact single-determinant sum rule: lambda(A) + 0.5 * sum_{B /= A} delta(A, B) = N_A
      aud%max_deloc_sum_err = max(aud%max_deloc_sum_err, &
                                  abs(res%loc_idx(a) + 0.5_dp * deloc_row_sum - res%populations(a)))
    end do

    if (present(ref_e_total)) then
      aud%ref_energy_diff = abs(res%total_e_components - ref_e_total)
    end if
  end function compute_iqa_audit

end module librsbint_energy_audit
