module librsbint_multipole_basins
  use librsbint_kinds, only: dp, i32, i64
  implicit none
  private

  integer(i32), parameter, public :: MULTIPOLE_MAX_L = 10_i32
  real(dp),     parameter, public :: MULTIPOLE_DEFAULT_THETA = 0.60_dp

  type, public :: basin_multipoles_t
    integer(i32) :: nb    = 0_i32
    integer(i32) :: lmax  = 0_i32
    real(dp),     allocatable :: center(:,:)  ! (3, nb)
    real(dp),     allocatable :: radius(:)    ! (nb) bounding sphere radius around center
    complex(dp),  allocatable :: mom_f(:,:,:) ! (0:lmax, -lmax:lmax, nb)
    complex(dp),  allocatable :: mom_g(:,:,:) ! (0:lmax, -lmax:lmax, nb)
    logical,      allocatable :: has_pts(:)   ! (nb)
  end type basin_multipoles_t

  public :: eval_regular_solid_harmonics, eval_irregular_solid_harmonics
  public :: build_basin_multipoles, basins_are_well_separated, eval_multipole_pair_energy

contains

  ! Regular complex solid harmonics R_{l,m}(r) = r^l P_l^m(cos th) e^{i m phi} / (l+m)!
  pure subroutine eval_regular_solid_harmonics(r, lmax, reg)
    real(dp),     intent(in)  :: r(3)
    integer(i32), intent(in)  :: lmax
    complex(dp),  intent(out) :: reg(0:lmax, -lmax:lmax)

    real(dp) :: x, y, z, r2
    complex(dp) :: xiy
    integer(i32) :: l, m, l2

    reg = (0.0_dp, 0.0_dp)
    x = r(1); y = r(2); z = r(3)
    r2 = x*x + y*y + z*z
    xiy = cmplx(x, y, kind=dp)

    reg(0, 0) = (1.0_dp, 0.0_dp)
    do l = 1_i32, lmax
      reg(l, l) = -(xiy / real(2_i32 * l, dp)) * reg(l - 1_i32, l - 1_i32)
      reg(l, l - 1_i32) = z * reg(l - 1_i32, l - 1_i32)
      l2 = l - 2_i32
      if (l2 >= 0_i32) then
        do m = 0_i32, l2
          reg(l, m) = (real(2_i32 * l - 1_i32, dp) * z * reg(l - 1_i32, m) - &
                       r2 * reg(l2, m)) / real((l - m) * (l + m), dp)
        end do
      end if
      do m = 1_i32, l
        reg(l, -m) = merge(-1.0_dp, 1.0_dp, mod(m, 2_i32) == 1_i32) * conjg(reg(l, m))
      end do
    end do
  end subroutine eval_regular_solid_harmonics

  ! Irregular complex solid harmonics I_{l,m}(R) = (l-m)! P_l^m(cos Th) e^{i m Phi} / R^(l+1)
  pure subroutine eval_irregular_solid_harmonics(r, lmax, irr)
    real(dp),     intent(in)  :: r(3)
    integer(i32), intent(in)  :: lmax
    complex(dp),  intent(out) :: irr(0:lmax, -lmax:lmax)

    real(dp) :: x, y, z, r2, inv_r2, rr
    complex(dp) :: xiy
    integer(i32) :: l, m, l2

    irr = (0.0_dp, 0.0_dp)
    x = r(1); y = r(2); z = r(3)
    r2 = x*x + y*y + z*z
    if (r2 <= 1.0e-30_dp) return
    rr = sqrt(r2)
    inv_r2 = 1.0_dp / r2
    xiy = cmplx(x, y, kind=dp)

    irr(0, 0) = cmplx(1.0_dp / rr, 0.0_dp, kind=dp)
    do l = 1_i32, lmax
      irr(l, l) = -real(2_i32 * l - 1_i32, dp) * xiy * inv_r2 * irr(l - 1_i32, l - 1_i32)
      irr(l, l - 1_i32) = real(2_i32 * l - 1_i32, dp) * z * inv_r2 * irr(l - 1_i32, l - 1_i32)
      l2 = l - 2_i32
      if (l2 >= 0_i32) then
        do m = 0_i32, l2
          irr(l, m) = (real(2_i32 * l - 1_i32, dp) * z * irr(l - 1_i32, m) - &
                       real((l - 1_i32)**2 - m*m, dp) * irr(l2, m)) * inv_r2
        end do
      end if
      do m = 1_i32, l
        irr(l, -m) = merge(-1.0_dp, 1.0_dp, mod(m, 2_i32) == 1_i32) * conjg(irr(l, m))
      end do
    end do
  end subroutine eval_irregular_solid_harmonics

  ! Build basin centers, bounding sphere radii, and solid-harmonic multipole moments for wf and wg.
  subroutine build_basin_multipoles(nq, coords, wf, wg, slot_of_pt, nb, lmax, mp, same_fg)
    integer(i64), intent(in) :: nq
    real(dp),     intent(in) :: coords(3, nq), wf(nq), wg(nq)
    integer(i32), intent(in) :: slot_of_pt(nq), nb, lmax
    type(basin_multipoles_t), intent(out) :: mp
    logical,      intent(in), optional :: same_fg

    integer(i64) :: q
    integer(i32) :: b, ll
    real(dp) :: wt_sum(nb), w_abs, d2
    complex(dp), allocatable :: reg(:,:)
    logical :: is_same

    ll = min(max(0_i32, lmax), MULTIPOLE_MAX_L)
    is_same = .false.; if (present(same_fg)) is_same = same_fg

    mp%nb   = nb
    mp%lmax = ll
    allocate(mp%center(3, nb), mp%radius(nb), mp%has_pts(nb), &
             mp%mom_f(0:ll, -ll:ll, nb), mp%mom_g(0:ll, -ll:ll, nb))
    mp%center  = 0.0_dp
    mp%radius  = 0.0_dp
    mp%has_pts = .false.
    mp%mom_f   = (0.0_dp, 0.0_dp)
    mp%mom_g   = (0.0_dp, 0.0_dp)
    wt_sum     = 0.0_dp

    ! 1. Charge-weighted centroid per basin (only over non-negligible points)
    do q = 1_i64, nq
      b = slot_of_pt(q)
      if (b <= 0_i32 .or. b > nb) cycle
      w_abs = max(abs(wf(q)), abs(wg(q)))
      if (w_abs <= 1.0e-15_dp) cycle
      mp%has_pts(b) = .true.
      mp%center(:, b) = mp%center(:, b) + w_abs * coords(:, q)
      wt_sum(b) = wt_sum(b) + w_abs
    end do
    do b = 1_i32, nb
      if (wt_sum(b) > 0.0_dp) mp%center(:, b) = mp%center(:, b) / wt_sum(b)
    end do

    ! 2. Bounding sphere radius and multipole accumulation in a single pass
    allocate(reg(0:ll, -ll:ll))
    do q = 1_i64, nq
      b = slot_of_pt(q)
      if (b <= 0_i32 .or. b > nb) cycle
      w_abs = max(abs(wf(q)), abs(wg(q)))
      if (w_abs <= 1.0e-15_dp) cycle
      d2 = sum((coords(:, q) - mp%center(:, b))**2)
      if (d2 > mp%radius(b)) mp%radius(b) = d2
      call eval_regular_solid_harmonics(coords(:, q) - mp%center(:, b), ll, reg)
      mp%mom_f(:, :, b) = mp%mom_f(:, :, b) + wf(q) * reg
      if (.not. is_same) mp%mom_g(:, :, b) = mp%mom_g(:, :, b) + wg(q) * reg
    end do
    if (is_same) mp%mom_g = mp%mom_f
    do b = 1_i32, nb
      mp%radius(b) = sqrt(mp%radius(b))
    end do
    deallocate(reg)
  end subroutine build_basin_multipoles

  pure logical function basins_are_well_separated(mp, a, b, theta) result(well_sep)
    type(basin_multipoles_t), intent(in) :: mp
    integer(i32),             intent(in) :: a, b
    real(dp),                 intent(in) :: theta
    real(dp) :: dist

    well_sep = .false.
    if (a == b .or. .not. mp%has_pts(a) .or. .not. mp%has_pts(b)) return
    dist = sqrt(sum((mp%center(:, b) - mp%center(:, a))**2))
    well_sep = (mp%radius(a) + mp%radius(b) < theta * dist)
  end function basins_are_well_separated

  ! Exact solid-harmonic M2M interaction energy J_AB for well-separated basins (a, b):
  !   J_AB = Re sum_{l+j <= L} (-1)^j M^A_{l,m} M^B_{j,k} I^*_{l+j, m+k}(c_B - c_A)
  ! Completely independent of N_q!
  pure real(dp) function eval_multipole_pair_energy(mp, a, b) result(j_ab)
    type(basin_multipoles_t), intent(in) :: mp
    integer(i32),             intent(in) :: a, b

    integer(i32) :: ll, l, m, j, k
    complex(dp)  :: irr(0:mp%lmax, -mp%lmax:mp%lmax), acc
    real(dp)     :: sgn_j

    j_ab = 0.0_dp
    if (.not. mp%has_pts(a) .or. .not. mp%has_pts(b)) return
    ll = mp%lmax
    call eval_irregular_solid_harmonics(mp%center(:, b) - mp%center(:, a), ll, irr)

    acc = (0.0_dp, 0.0_dp)
    do l = 0_i32, ll
      do m = -l, l
        do j = 0_i32, ll - l
          sgn_j = merge(-1.0_dp, 1.0_dp, mod(j, 2_i32) == 1_i32)
          do k = -j, j
            acc = acc + sgn_j * mp%mom_f(l, m, a) * mp%mom_g(j, k, b) * conjg(irr(l + j, m + k))
          end do
        end do
      end do
    end do
    j_ab = real(acc, dp)
  end function eval_multipole_pair_energy

end module librsbint_multipole_basins
