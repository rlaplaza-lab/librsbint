module librsbint_hybrid_xc
  use librsbint_kinds, only: dp, i32
  implicit none
  private

  public :: combine_hybrid_atomic_xc

contains

  ! Explicit global-hybrid XC combination without double counting (docs/pendas_equations.md Sec 4.1):
  !   E_{x,A}^{KS,add} = 0.5 * sum_B X_{AB}^{KS}
  !   E_{xc,A}^{DFT}   = a_x * E_{x,A}^{KS,add} + E_{xc,A}^{semi}
  ! where E_{xc,A}^{semi} comes directly from the composite Libxc functional (already weighted).
  pure subroutine combine_hybrid_atomic_xc(nb, x_ks, exc_semi_basin, hyb_exx_frac, &
                                           ex_ks_add, exc_dft_add)
    integer(i32), intent(in)  :: nb
    real(dp),     intent(in)  :: x_ks(nb, nb), exc_semi_basin(nb), hyb_exx_frac
    real(dp),     intent(out) :: ex_ks_add(nb), exc_dft_add(nb)
    integer(i32) :: a

    do a = 1_i32, nb
      ex_ks_add(a)   = 0.5_dp * sum(x_ks(a, :))
      exc_dft_add(a) = hyb_exx_frac * ex_ks_add(a) + exc_semi_basin(a)
    end do
  end subroutine combine_hybrid_atomic_xc

end module librsbint_hybrid_xc
