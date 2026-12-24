module librsbint_pendas_2016
  use librsbint_kinds,     only: dp, i32
  use librsbint_errors,    only: error_t, LIBRSBINT_ERR_UNSUPPORTED, LIBRSBINT_ERR_INVALID_ARG
  use librsbint_partition, only: PART_KIND_QTAIM
  use librsbint_hybrid_xc, only: combine_hybrid_atomic_xc
  implicit none
  private

  real(dp), parameter, public :: PENDAS_DEFAULT_DENOM_TOL = 1.0e-10_dp

  type, public :: dft_iqa_xc_t
    integer(i32) :: nbasins          = 0_i32
    real(dp)     :: hyb_exx_frac     = 0.0_dp
    integer(i32) :: n_guarded_basins = 0_i32
    character(len=32) :: partition_method = "Francisco2016"
    character(len=32) :: domain_status    = "validated_qtaim"

    real(dp), allocatable :: exc_semi_basin(:) ! (nb) Libxc semilocal integral per basin
    real(dp), allocatable :: ex_ks_add(:)      ! (nb) additive KS HF-like exchange 0.5*sum_B X_AB
    real(dp), allocatable :: exc_dft_add(:)    ! (nb) a_x * ex_ks_add + exc_semi_basin
    real(dp), allocatable :: lambda_scale(:)   ! (nb) atomic scaling factor lambda_A
    real(dp), allocatable :: vxc_intra(:)      ! (nb) scaled intra-basin V_xc(A,A) (includes 1/2!)
    real(dp), allocatable :: vxc_inter(:,:)    ! (nb, nb) symmetric unordered pair V_xc(A,B), 0 diag

    real(dp) :: total_exc_semi      = 0.0_dp
    real(dp) :: total_ex_ks         = 0.0_dp
    real(dp) :: total_exc_dft       = 0.0_dp
    real(dp) :: total_vxc_sum       = 0.0_dp
    real(dp) :: additivity_residual = 0.0_dp
  end type dft_iqa_xc_t

  public :: compute_pendas_2016_partition

contains

  ! Francisco, Casals-Sainz, Rocha-Rinza, Martin Pendas, Theor. Chem. Acc. 135, 170 (2016)
  ! Exact equations documented in docs/pendas_equations.md Sec 4.2 - 4.4:
  !   lambda_A      = E_{xc,A}^{DFT} / E_{x,A}^{KS,add}
  !   V_xc(A, A)    = lambda_A * (0.5 * X_{AA}^{KS})
  !   V_xc(A, B)    = 0.5 * (lambda_A + lambda_B) * X_{AB}^{KS}   (A /= B)
  ! Near-zero denominator guard (|E_{x,A}^{KS,add}| < denom_tol) preserves exact total additivity.
  subroutine compute_pendas_2016_partition(nb, part_kind, x_ks, exc_semi_basin, hyb_exx_frac, &
                                           out_xc, err, allow_experimental_non_atomic, denom_tol)
    integer(i32), intent(in)  :: nb, part_kind
    real(dp),     intent(in)  :: x_ks(nb, nb), exc_semi_basin(nb), hyb_exx_frac
    type(dft_iqa_xc_t), intent(out) :: out_xc
    type(error_t), intent(inout) :: err
    logical,      intent(in), optional :: allow_experimental_non_atomic
    real(dp),     intent(in), optional :: denom_tol

    logical :: allow_exp
    real(dp) :: dtol, x_sym(nb, nb)
    integer(i32) :: a, b
    logical, allocatable :: is_guarded(:)

    allow_exp = .false.
    if (present(allow_experimental_non_atomic)) allow_exp = allow_experimental_non_atomic
    dtol = PENDAS_DEFAULT_DENOM_TOL
    if (present(denom_tol)) dtol = denom_tol

    if (nb <= 0_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "nb must be positive in compute_pendas_2016_partition")
      return
    end if

    if (part_kind == PART_KIND_QTAIM) then
      out_xc%domain_status = "validated_qtaim"
    else
      if (.not. allow_exp) then
        call err%set(LIBRSBINT_ERR_UNSUPPORTED, &
          "Francisco2016 DFT-IQA on non-QTAIM/ELF basins is experimental; pass allow_experimental_non_atomic=.true.")
        return
      end if
      out_xc%domain_status = "experimental_non_atomic"
    end if

    out_xc%nbasins          = nb
    out_xc%hyb_exx_frac     = hyb_exx_frac
    out_xc%partition_method = "Francisco2016"
    out_xc%n_guarded_basins = 0_i32

    allocate(out_xc%exc_semi_basin(nb), out_xc%ex_ks_add(nb), out_xc%exc_dft_add(nb), &
             out_xc%lambda_scale(nb), out_xc%vxc_intra(nb), out_xc%vxc_inter(nb, nb), &
             is_guarded(nb))

    x_sym = 0.5_dp * (x_ks + transpose(x_ks))
    out_xc%exc_semi_basin = exc_semi_basin

    call combine_hybrid_atomic_xc(nb, x_sym, exc_semi_basin, hyb_exx_frac, &
                                  out_xc%ex_ks_add, out_xc%exc_dft_add)

    ! Compute atomic scaling factors lambda_A with near-zero denominator guard
    is_guarded = .false.
    do a = 1_i32, nb
      if (abs(out_xc%ex_ks_add(a)) >= dtol) then
        out_xc%lambda_scale(a) = out_xc%exc_dft_add(a) / out_xc%ex_ks_add(a)
      else
        is_guarded(a) = .true.
        out_xc%n_guarded_basins = out_xc%n_guarded_basins + 1_i32
        out_xc%lambda_scale(a)  = hyb_exx_frac
      end if
    end do

    ! Intra-basin V_xc(A, A) and unordered inter-basin V_xc(A, B)
    out_xc%vxc_intra = 0.0_dp
    out_xc%vxc_inter = 0.0_dp
    do a = 1_i32, nb
      if (.not. is_guarded(a)) then
        out_xc%vxc_intra(a) = out_xc%lambda_scale(a) * (0.5_dp * x_sym(a, a))
      else
        out_xc%vxc_intra(a) = hyb_exx_frac * (0.5_dp * x_sym(a, a)) + exc_semi_basin(a)
      end if
      do b = a + 1_i32, nb
        out_xc%vxc_inter(a, b) = 0.5_dp * (out_xc%lambda_scale(a) + out_xc%lambda_scale(b)) * x_sym(a, b)
        out_xc%vxc_inter(b, a) = out_xc%vxc_inter(a, b)
      end do
    end do

    out_xc%total_exc_semi = sum(out_xc%exc_semi_basin)
    out_xc%total_ex_ks    = 0.5_dp * sum(x_sym)
    out_xc%total_exc_dft  = sum(out_xc%exc_dft_add)
    out_xc%total_vxc_sum  = sum(out_xc%vxc_intra) + 0.5_dp * sum(out_xc%vxc_inter)
    out_xc%additivity_residual = abs(out_xc%total_vxc_sum - out_xc%total_exc_dft)

    deallocate(is_guarded)
    call err%clear()
  end subroutine compute_pendas_2016_partition

end module librsbint_pendas_2016
