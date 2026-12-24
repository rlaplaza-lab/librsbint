module librsbint_exchange_hf
  use librsbint_kinds,            only: dp, i32, i64
  use librsbint_errors,           only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC
  use librsbint_basis,            only: gaussian_basis_t
  use librsbint_orbitals,         only: electronic_state_t
  use librsbint_adaptive,         only: quadrature_t
  use librsbint_nearfield,        only: nearfield_kernel_t, nearfield_kernel_init
  use librsbint_coulomb_direct,   only: compute_direct_coulomb_matrix
  use librsbint_fmm_adapter,      only: compute_fmm_pair_batch_coulomb
  use librsbint_orbital_products, only: eval_occupied_mos_on_quad
  use librsbint_screening,        only: screening_report_t, pair_coulomb_energy_bound, &
                                        screen_pairs_by_energy_bound
  use librsbint_timers,           only: perf_counters_t, wall_time_sec
  implicit none
  private

  integer(i32), parameter, public :: COULOMB_BACKEND_DIRECT = 0_i32
  integer(i32), parameter, public :: COULOMB_BACKEND_FMM    = 1_i32

  public :: compute_hf_exchange_matrix

contains

  ! Compute exact HF/KS determinant exchange raw ordered matrix:
  !   X_AB = -sum_{sigma} sum_{i<=j} m_ij * int_A int_B p_{ij,sigma}(1) p_{ij,sigma}(2) / r12
  ! where p_{ij,sigma}(r) = sqrt(n_i n_j) phi_{i,sigma}(r) phi_{j,sigma}(r), m_ij = 1 (i=j) or 2 (i<j).
  ! Total exact exchange energy: E_x^HF = 0.5 * sum_{A,B} X_AB.
  subroutine compute_hf_exchange_matrix(quad, basis, state, basin_ids, nb, x_matrix, err, &
                                        backend, eps_fmm, kern_in, allow_fractional, &
                                        pair_batch_size, perf, eps_screen, screen_report)
    type(quadrature_t),       intent(in)    :: quad
    type(gaussian_basis_t),   intent(in)    :: basis
    type(electronic_state_t), intent(in)    :: state
    integer(i64),             intent(in)    :: basin_ids(:)
    integer(i32),             intent(in)    :: nb
    real(dp),                 intent(out)   :: x_matrix(nb, nb)
    type(error_t),            intent(inout) :: err
    integer(i32),             intent(in),    optional :: backend, pair_batch_size
    real(dp),                 intent(in),    optional :: eps_fmm, eps_screen
    type(nearfield_kernel_t), target, intent(in), optional :: kern_in
    logical,                  intent(in),    optional :: allow_fractional
    type(perf_counters_t),    intent(inout), optional :: perf
    type(screening_report_t), intent(out),   optional :: screen_report

    type(nearfield_kernel_t), target  :: local_kern
    type(nearfield_kernel_t), pointer :: kern_ptr
    integer(i32) :: bk, bsize, n_spins, spin, n_occ, n_pairs_spin, n_active, ip, i, j, p0, p1, n_cur, k
    integer(i32), allocatable :: pair_i(:), pair_j(:), act_i(:), act_j(:)
    real(dp),     allocatable :: pair_w(:), act_w(:), e_bounds(:), tmp_prod(:)
    logical,      allocatable :: keep_mask(:)
    real(dp),     allocatable :: mo_vals(:,:), occ_vals(:), prod_batch(:,:), j_pair(:,:)
    real(dp) :: spin_fac, eps, escreen, mult_ij, w_scale, t0, t1
    type(screening_report_t) :: srep_spin, srep_tot

    x_matrix = 0.0_dp
    if (nb <= 0_i32 .or. quad%nq <= 0_i64) then
      if (present(screen_report)) screen_report = srep_tot
      call err%clear(); return
    end if

    bk      = COULOMB_BACKEND_DIRECT; if (present(backend))         bk      = backend
    eps     = 1.0e-7_dp;              if (present(eps_fmm))         eps     = eps_fmm
    escreen = 0.0_dp;                 if (present(eps_screen))      escreen = max(0.0_dp, eps_screen)
    bsize   = 8_i32;                  if (present(pair_batch_size)) bsize   = max(1_i32, pair_batch_size)

    if (bk /= COULOMB_BACKEND_DIRECT .and. bk /= COULOMB_BACKEND_FMM) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "Invalid Coulomb backend in compute_hf_exchange_matrix")
      return
    end if

    t0 = wall_time_sec()
    if (present(kern_in)) then
      kern_ptr => kern_in
    else
      call nearfield_kernel_init(quad%rule_order, local_kern, err)
      if (.not. err%is_ok()) return
      kern_ptr => local_kern
    end if

    if (state%is_restricted) then
      n_spins  = 1_i32
      spin_fac = 2.0_dp
    else
      n_spins  = 2_i32
      spin_fac = 1.0_dp
    end if

    allocate(j_pair(nb, nb))

    do spin = 1_i32, n_spins
      call eval_occupied_mos_on_quad(quad, basis, state, spin, n_occ, mo_vals, occ_vals, err, &
                                     allow_fractional=allow_fractional)
      if (.not. err%is_ok()) then
        deallocate(j_pair); return
      end if
      if (n_occ == 0_i32) then
        deallocate(mo_vals, occ_vals)
        cycle
      end if

      n_pairs_spin = (n_occ * (n_occ + 1_i32)) / 2_i32
      if (present(perf)) perf%n_pairs = perf%n_pairs + int(n_pairs_spin, i64)

      allocate(pair_i(n_pairs_spin), pair_j(n_pairs_spin), pair_w(n_pairs_spin), &
               e_bounds(n_pairs_spin), keep_mask(n_pairs_spin))
      ip = 0_i32
      do i = 1_i32, n_occ
        do j = i, n_occ
          ip = ip + 1_i32
          pair_i(ip) = i
          pair_j(ip) = j
          mult_ij = merge(1.0_dp, 2.0_dp, i == j)
          ! Negative sign for exchange, scaled by spin_fac (2 for restricted) and pair symmetry m_ij
          pair_w(ip) = -spin_fac * mult_ij
        end do
      end do

      if (escreen > 0.0_dp) then
        allocate(tmp_prod(quad%nq))
        do ip = 1_i32, n_pairs_spin
          i = pair_i(ip); j = pair_j(ip)
          w_scale  = sqrt(occ_vals(i) * occ_vals(j))
          tmp_prod = w_scale * mo_vals(:, i) * mo_vals(:, j)
          e_bounds(ip) = pair_coulomb_energy_bound(quad%nq, quad%w(1:quad%nq), tmp_prod, pair_w(ip))
        end do
        deallocate(tmp_prod)
        call screen_pairs_by_energy_bound(n_pairs_spin, e_bounds, escreen / real(n_spins, dp), &
                                          keep_mask, srep_spin)
      else
        keep_mask = .true.
        srep_spin%n_total       = n_pairs_spin
        srep_spin%n_kept        = n_pairs_spin
        srep_spin%n_screened    = 0_i32
        srep_spin%energy_budget = 0.0_dp
        srep_spin%discarded_energy_bound = 0.0_dp
      end if

      srep_tot%n_total       = srep_tot%n_total       + srep_spin%n_total
      srep_tot%n_kept        = srep_tot%n_kept        + srep_spin%n_kept
      srep_tot%n_screened    = srep_tot%n_screened    + srep_spin%n_screened
      srep_tot%energy_budget = escreen
      srep_tot%total_bound   = srep_tot%total_bound   + srep_spin%total_bound
      srep_tot%discarded_energy_bound = srep_tot%discarded_energy_bound + srep_spin%discarded_energy_bound

      n_active = srep_spin%n_kept
      allocate(act_i(max(1_i32, n_active)), act_j(max(1_i32, n_active)), act_w(max(1_i32, n_active)))
      k = 0_i32
      do ip = 1_i32, n_pairs_spin
        if (keep_mask(ip)) then
          k = k + 1_i32
          act_i(k) = pair_i(ip)
          act_j(k) = pair_j(ip)
          act_w(k) = pair_w(ip)
        end if
      end do
      deallocate(pair_i, pair_j, pair_w, e_bounds, keep_mask)

      if (n_active == 0_i32) then
        deallocate(act_i, act_j, act_w, mo_vals, occ_vals)
        cycle
      end if

      allocate(prod_batch(quad%nq, min(bsize, n_active)))
      p0 = 1_i32
      do while (p0 <= n_active)
        p1    = min(n_active, p0 + bsize - 1_i32)
        n_cur = p1 - p0 + 1_i32

        do k = 1_i32, n_cur
          i = act_i(p0 + k - 1_i32)
          j = act_j(p0 + k - 1_i32)
          w_scale = sqrt(occ_vals(i) * occ_vals(j))
          prod_batch(:, k) = w_scale * mo_vals(:, i) * mo_vals(:, j)
        end do

        if (bk == COULOMB_BACKEND_DIRECT) then
          do k = 1_i32, n_cur
            call compute_direct_coulomb_matrix(quad, prod_batch(:, k), prod_batch(:, k), &
                                               basin_ids, nb, j_pair, err, kern_in=kern_ptr)
            if (.not. err%is_ok()) then
              deallocate(prod_batch, act_i, act_j, act_w, mo_vals, occ_vals, j_pair)
              return
            end if
            x_matrix = x_matrix + act_w(p0 + k - 1_i32) * j_pair
          end do
        else
          call compute_fmm_pair_batch_coulomb(quad, n_cur, prod_batch(:, 1:n_cur), &
                                              act_w(p0:p1), basin_ids, nb, x_matrix, err, &
                                              eps_fmm=eps, kern_in=kern_ptr, perf=perf)
          if (.not. err%is_ok()) then
            deallocate(prod_batch, act_i, act_j, act_w, mo_vals, occ_vals, j_pair)
            return
          end if
        end if

        p0 = p1 + 1_i32
      end do

      deallocate(prod_batch, act_i, act_j, act_w, mo_vals, occ_vals)
    end do

    ! Symmetrize tiny floating-point/FMM asymmetry for real orbitals
    x_matrix = 0.5_dp * (x_matrix + transpose(x_matrix))

    t1 = wall_time_sec()
    if (present(perf)) perf%t_exchange = perf%t_exchange + (t1 - t0)
    if (present(screen_report)) screen_report = srep_tot

    deallocate(j_pair)
    call err%clear()
  end subroutine compute_hf_exchange_matrix

end module librsbint_exchange_hf
