module librsbint_quad_cache
  use librsbint_kinds,    only: dp, i64
  use librsbint_adaptive, only: quadrature_t
  implicit none
  private

  public :: quadrature_cache_valid

contains

  pure logical function quadrature_cache_valid(quad, part_hash, field_hash, req_atol) result(ok)
    type(quadrature_t), intent(in) :: quad
    integer(i64),       intent(in) :: part_hash, field_hash
    real(dp),           intent(in) :: req_atol

    ok = (quad%nq > 0_i64) .and. &
         (quad%source_partition_hash == part_hash) .and. &
         (quad%field_hash == field_hash) .and. &
         (quad%target_atol <= req_atol * (1.0_dp + 1.0e-12_dp))
  end function quadrature_cache_valid

end module librsbint_quad_cache
