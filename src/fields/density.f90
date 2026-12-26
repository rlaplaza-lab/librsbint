module librsbint_density
  use librsbint_kinds,         only: dp, i32
  use librsbint_utils,         only: dgemm
  use librsbint_basis,         only: gaussian_basis_t
  use librsbint_gaussian_eval, only: eval_ao_batch_active
  use librsbint_orbitals,      only: electronic_state_t
  implicit none
  private

  integer, parameter :: H_I(6) = [1, 1, 1, 2, 2, 3]
  integer, parameter :: H_J(6) = [1, 2, 3, 2, 3, 3]
  integer, parameter :: H_MAP(3, 3) = reshape([1, 2, 3, 2, 4, 5, 3, 5, 6], [3, 3])

  public :: eval_density_batch, hess6_to_mat3, kinetic_lap_from_tau

contains

  ! Unpack symmetric 6-vector (xx, xy, xz, yy, yz, zz) into 3x3 matrix
  pure subroutine hess6_to_mat3(h6, h3)
    real(dp), intent(in)  :: h6(6)
    real(dp), intent(out) :: h3(3, 3)
    h3(1, 1) = h6(1)
    h3(1, 2) = h6(2); h3(2, 1) = h6(2)
    h3(1, 3) = h6(3); h3(3, 1) = h6(3)
    h3(2, 2) = h6(4)
    h3(2, 3) = h6(5); h3(3, 2) = h6(5)
    h3(3, 3) = h6(6)
  end subroutine hess6_to_mat3

  ! Exact relation between Laplacian kinetic energy density K(r) and positive-definite tau(r):
  !   K(r) = -(1/2) sum D_{mu,nu} chi_mu (lap chi_nu) = tau(r) - (1/4) lap(rho(r))
  pure elemental real(dp) function kinetic_lap_from_tau(tau, lap_rho) result(k_dens)
    real(dp), intent(in) :: tau, lap_rho
    k_dens = tau - 0.25_dp * lap_rho
  end function kinetic_lap_from_tau

  ! Evaluate one spin channel from active AOs using occupied MOs C_occ (O(n_act * n_occ * npts))
  subroutine eval_spin_via_mos(n_act, npts, n_occ, ao_idx, c_occ, ao_val, &
                               ao_grad, ao_lap, ao_hess, &
                               do_g, do_t, do_l, do_h, do_gt, &
                               rho, grad, tau, lap, hess, grad_tau)
    integer(i32), intent(in)  :: n_act, npts, n_occ, ao_idx(n_act)
    real(dp),     intent(in)  :: c_occ(:,:), ao_val(n_act, npts)
    real(dp),     intent(in)  :: ao_grad(:,:,:), ao_lap(:,:), ao_hess(:,:,:)
    logical,      intent(in)  :: do_g, do_t, do_l, do_h, do_gt
    real(dp),     intent(out) :: rho(:), grad(:,:), tau(:), lap(:), hess(:,:), grad_tau(:,:)

    integer(i32) :: i, q, c, a_c, b_c
    real(dp), allocatable :: c_sub(:,:), mo_v(:,:), mo_g(:,:,:), mo_l(:,:), mo_h(:,:,:)
    real(dp) :: t_val, l_term, gt_val

    if (n_occ <= 0_i32) then
      rho(1:npts) = 0.0_dp
      if (do_g)  grad(:, 1:npts)     = 0.0_dp
      if (do_t)  tau(1:npts)         = 0.0_dp
      if (do_l)  lap(1:npts)         = 0.0_dp
      if (do_h)  hess(:, 1:npts)     = 0.0_dp
      if (do_gt) grad_tau(:, 1:npts) = 0.0_dp
      return
    end if

    allocate(c_sub(n_act, n_occ), mo_v(n_occ, npts))
    do i = 1_i32, n_occ
      c_sub(:, i) = c_occ(ao_idx(1:n_act), i)
    end do

    call dgemm('T', 'N', int(n_occ), int(npts), int(n_act), 1.0_dp, &
               c_sub, int(n_act), ao_val, int(n_act), 0.0_dp, mo_v, int(n_occ))

    do q = 1_i32, npts
      rho(q) = max(0.0_dp, dot_product(mo_v(:, q), mo_v(:, q)))
    end do

    if (do_g .or. do_t .or. do_l .or. do_h .or. do_gt) then
      allocate(mo_g(n_occ, npts, 3))
      do c = 1_i32, 3_i32
        call dgemm('T', 'N', int(n_occ), int(npts), int(n_act), 1.0_dp, &
                   c_sub, int(n_act), ao_grad(:, :, c), int(n_act), 0.0_dp, mo_g(:, :, c), int(n_occ))
      end do
      if (do_g) then
        do q = 1_i32, npts
          do c = 1_i32, 3_i32
            grad(c, q) = 2.0_dp * dot_product(mo_g(:, q, c), mo_v(:, q))
          end do
        end do
      end if
      if (do_l) then
        allocate(mo_l(n_occ, npts))
        call dgemm('T', 'N', int(n_occ), int(npts), int(n_act), 1.0_dp, &
                   c_sub, int(n_act), ao_lap, int(n_act), 0.0_dp, mo_l, int(n_occ))
      else
        allocate(mo_l(1, 1))
      end if
      if (do_t .or. do_l) then
        do q = 1_i32, npts
          t_val = 0.5_dp * ( dot_product(mo_g(:, q, 1), mo_g(:, q, 1)) + &
                             dot_product(mo_g(:, q, 2), mo_g(:, q, 2)) + &
                             dot_product(mo_g(:, q, 3), mo_g(:, q, 3)) )
          if (do_t) tau(q) = max(0.0_dp, t_val)
          if (do_l) then
            l_term = 2.0_dp * dot_product(mo_l(:, q), mo_v(:, q))
            lap(q) = l_term + 4.0_dp * t_val
          end if
        end do
      end if
      deallocate(mo_l)

      if (do_h .or. do_gt) then
        allocate(mo_h(n_occ, npts, 6))
        do c = 1_i32, 6_i32
          call dgemm('T', 'N', int(n_occ), int(npts), int(n_act), 1.0_dp, &
                     c_sub, int(n_act), ao_hess(:, :, c), int(n_act), 0.0_dp, mo_h(:, :, c), int(n_occ))
        end do
        if (do_h) then
          do q = 1_i32, npts
            do c = 1_i32, 6_i32
              hess(c, q) = 2.0_dp * dot_product(mo_h(:, q, c), mo_v(:, q)) + &
                           2.0_dp * dot_product(mo_g(:, q, H_I(c)), mo_g(:, q, H_J(c)))
            end do
          end do
        end if
        if (do_gt) then
          do q = 1_i32, npts
            do a_c = 1_i32, 3_i32
              gt_val = 0.0_dp
              do b_c = 1_i32, 3_i32
                gt_val = gt_val + dot_product(mo_h(:, q, H_MAP(a_c, b_c)), mo_g(:, q, b_c))
              end do
              grad_tau(a_c, q) = gt_val
            end do
          end do
        end if
        deallocate(mo_h)
      end if
      deallocate(mo_g)
    end if

    deallocate(c_sub, mo_v)
  end subroutine eval_spin_via_mos

  ! Evaluate one spin channel from compressed active-AO density submatrix D_sub(n_act, n_act)
  subroutine eval_spin_via_dm(n_act, npts, ao_idx, dm_full, ao_val, &
                              ao_grad, ao_lap, ao_hess, &
                              do_g, do_t, do_l, do_h, do_gt, &
                              rho, grad, tau, lap, hess, grad_tau)
    integer(i32), intent(in)  :: n_act, npts, ao_idx(n_act)
    real(dp),     intent(in)  :: dm_full(:,:), ao_val(n_act, npts)
    real(dp),     intent(in)  :: ao_grad(:,:,:), ao_lap(:,:), ao_hess(:,:,:)
    logical,      intent(in)  :: do_g, do_t, do_l, do_h, do_gt
    real(dp),     intent(out) :: rho(:), grad(:,:), tau(:), lap(:), hess(:,:), grad_tau(:,:)

    integer(i32) :: i, j, q, c, a_c, b_c
    real(dp), allocatable :: d_sub(:,:), m_val(:,:), m_grad(:,:,:)
    real(dp) :: t_val, l_term, gt_val

    allocate(d_sub(n_act, n_act), m_val(n_act, npts))
    do j = 1_i32, n_act
      do i = 1_i32, n_act
        d_sub(i, j) = dm_full(ao_idx(i), ao_idx(j))
      end do
    end do

    call dgemm('N', 'N', int(n_act), int(npts), int(n_act), 1.0_dp, &
               d_sub, int(n_act), ao_val, int(n_act), 0.0_dp, m_val, int(n_act))

    do q = 1_i32, npts
      rho(q) = max(0.0_dp, dot_product(ao_val(:, q), m_val(:, q)))
    end do

    if (do_g) then
      do q = 1_i32, npts
        do c = 1_i32, 3_i32
          grad(c, q) = 2.0_dp * dot_product(ao_grad(:, q, c), m_val(:, q))
        end do
      end do
    end if

    if (do_t .or. do_l .or. do_h .or. do_gt) then
      allocate(m_grad(n_act, npts, 3))
      do c = 1_i32, 3_i32
        call dgemm('N', 'N', int(n_act), int(npts), int(n_act), 1.0_dp, &
                   d_sub, int(n_act), ao_grad(:, :, c), int(n_act), 0.0_dp, m_grad(:, :, c), int(n_act))
      end do
      if (do_t .or. do_l) then
        do q = 1_i32, npts
          t_val = 0.5_dp * ( dot_product(ao_grad(:, q, 1), m_grad(:, q, 1)) + &
                             dot_product(ao_grad(:, q, 2), m_grad(:, q, 2)) + &
                             dot_product(ao_grad(:, q, 3), m_grad(:, q, 3)) )
          if (do_t) tau(q) = max(0.0_dp, t_val)
          if (do_l) then
            l_term = 2.0_dp * dot_product(ao_lap(:, q), m_val(:, q))
            lap(q) = l_term + 4.0_dp * t_val
          end if
        end do
      end if
      if (do_h) then
        do q = 1_i32, npts
          do c = 1_i32, 6_i32
            hess(c, q) = 2.0_dp * dot_product(ao_hess(:, q, c), m_val(:, q)) + &
                         2.0_dp * dot_product(ao_grad(:, q, H_I(c)), m_grad(:, q, H_J(c)))
          end do
        end do
      end if
      if (do_gt) then
        do q = 1_i32, npts
          do a_c = 1_i32, 3_i32
            gt_val = 0.0_dp
            do b_c = 1_i32, 3_i32
              gt_val = gt_val + dot_product(ao_hess(:, q, H_MAP(a_c, b_c)), m_grad(:, q, b_c))
            end do
            grad_tau(a_c, q) = gt_val
          end do
        end do
      end if
      deallocate(m_grad)
    end if

    deallocate(d_sub, m_val)
  end subroutine eval_spin_via_dm

  ! Batched spin-resolved electron density, gradient, positive-definite tau, Laplacian, and Hessian.
  ! Uses active-shell AO compression + occupied-MO contraction O(n_act * n_occ) when MO factors match DM.
  subroutine eval_density_batch(basis, state, pts, rho_a, rho_b, &
                                grad_a, grad_b, tau_a, tau_b, lap_a, lap_b, hess_tot, &
                                hess_a, hess_b, grad_tau_a, grad_tau_b)
    type(gaussian_basis_t),   intent(in) :: basis
    type(electronic_state_t), intent(in) :: state
    real(dp), intent(in)  :: pts(:,:)            ! (3, npts)
    real(dp), intent(out) :: rho_a(:), rho_b(:)  ! (npts)
    real(dp), intent(out), optional :: grad_a(:,:), grad_b(:,:) ! (3, npts)
    real(dp), intent(out), optional :: tau_a(:), tau_b(:)       ! (npts)
    real(dp), intent(out), optional :: lap_a(:), lap_b(:)       ! (npts)
    real(dp), intent(out), optional :: hess_tot(:,:)            ! (6, npts)
    real(dp), intent(out), optional :: hess_a(:,:), hess_b(:,:)         ! (6, npts)
    real(dp), intent(out), optional :: grad_tau_a(:,:), grad_tau_b(:,:) ! (3, npts)

    logical :: need_grad, need_tau, need_lap, need_hess, need_spin_hess, need_gtau
    logical :: need_ao_grad, need_ao_lap, need_ao_hess, use_mo_a, use_mo_b
    logical :: do_ga, do_ta, do_la, do_ha, do_gta, do_gb, do_tb, do_lb, do_hb, do_gtb
    integer(i32) :: npts, n_act
    integer(i32), allocatable :: ao_idx(:)
    real(dp), allocatable :: ao_val(:,:), ao_grad(:,:,:), ao_lap(:,:), ao_hess(:,:,:)
    real(dp), allocatable :: ga_buf(:,:), ta_buf(:), la_buf(:), ha_buf(:,:), gta_buf(:,:)
    real(dp), allocatable :: gb_buf(:,:), tb_buf(:), lb_buf(:), hb_buf(:,:), gtb_buf(:,:)

    npts = size(pts, 2, kind=i32)
    if (npts <= 0_i32) return

    need_grad      = present(grad_a) .or. present(grad_b)
    need_tau       = present(tau_a)  .or. present(tau_b)
    need_lap       = present(lap_a)  .or. present(lap_b)
    need_hess      = present(hess_tot)
    need_spin_hess = present(hess_a) .or. present(hess_b)
    need_gtau      = present(grad_tau_a) .or. present(grad_tau_b)

    need_ao_grad = need_grad .or. need_tau .or. need_lap .or. need_hess .or. need_spin_hess .or. need_gtau
    need_ao_lap  = need_lap
    need_ao_hess = need_hess .or. need_spin_hess .or. need_gtau

    if (need_ao_hess) then
      if (need_ao_lap) then
        call eval_ao_batch_active(basis, pts, n_act, ao_idx, ao_val, &
                                  ao_grad=ao_grad, ao_lap=ao_lap, ao_hess=ao_hess)
      else
        call eval_ao_batch_active(basis, pts, n_act, ao_idx, ao_val, &
                                  ao_grad=ao_grad, ao_hess=ao_hess)
      end if
    else if (need_ao_lap) then
      call eval_ao_batch_active(basis, pts, n_act, ao_idx, ao_val, ao_grad=ao_grad, ao_lap=ao_lap)
    else if (need_ao_grad) then
      call eval_ao_batch_active(basis, pts, n_act, ao_idx, ao_val, ao_grad=ao_grad)
    else
      call eval_ao_batch_active(basis, pts, n_act, ao_idx, ao_val)
    end if

    if (n_act <= 0_i32) then
      rho_a(1:npts) = 0.0_dp; rho_b(1:npts) = 0.0_dp
      if (present(grad_a))     grad_a(:, 1:npts)     = 0.0_dp
      if (present(grad_b))     grad_b(:, 1:npts)     = 0.0_dp
      if (present(tau_a))      tau_a(1:npts)         = 0.0_dp
      if (present(tau_b))      tau_b(1:npts)         = 0.0_dp
      if (present(lap_a))      lap_a(1:npts)         = 0.0_dp
      if (present(lap_b))      lap_b(1:npts)         = 0.0_dp
      if (present(hess_tot))   hess_tot(:, 1:npts)   = 0.0_dp
      if (present(hess_a))     hess_a(:, 1:npts)     = 0.0_dp
      if (present(hess_b))     hess_b(:, 1:npts)     = 0.0_dp
      if (present(grad_tau_a)) grad_tau_a(:, 1:npts) = 0.0_dp
      if (present(grad_tau_b)) grad_tau_b(:, 1:npts) = 0.0_dp
      deallocate(ao_idx, ao_val)
      if (allocated(ao_grad)) deallocate(ao_grad)
      if (allocated(ao_lap))  deallocate(ao_lap)
      if (allocated(ao_hess)) deallocate(ao_hess)
      return
    end if

    if (.not. allocated(ao_grad)) allocate(ao_grad(1, 1, 1))
    if (.not. allocated(ao_lap))  allocate(ao_lap(1, 1))
    if (.not. allocated(ao_hess)) allocate(ao_hess(1, 1, 1))

    use_mo_a = state%mo_matches_dm .and. (state%n_occ_alpha <= n_act)
    use_mo_b = state%mo_matches_dm .and. (state%n_occ_beta  <= n_act)

    if (state%is_restricted) then
      do_ga  = present(grad_a)     .or. present(grad_b)
      do_ta  = present(tau_a)      .or. present(tau_b)
      do_la  = present(lap_a)      .or. present(lap_b)
      do_ha  = present(hess_a)     .or. present(hess_b) .or. need_hess
      do_gta = present(grad_tau_a) .or. present(grad_tau_b)
    else
      do_ga  = present(grad_a)
      do_ta  = present(tau_a)
      do_la  = present(lap_a)
      do_ha  = present(hess_a) .or. need_hess
      do_gta = present(grad_tau_a)
    end if

    allocate(ga_buf(3, merge(npts, 1_i32, do_ga)),  ta_buf(merge(npts, 1_i32, do_ta)), &
             la_buf(merge(npts, 1_i32, do_la)),     ha_buf(6, merge(npts, 1_i32, do_ha)), &
             gta_buf(3, merge(npts, 1_i32, do_gta)))

    if (use_mo_a) then
      call eval_spin_via_mos(n_act, npts, state%n_occ_alpha, ao_idx, state%c_occ_alpha, ao_val, &
                             ao_grad, ao_lap, ao_hess, do_ga, do_ta, do_la, do_ha, do_gta, &
                             rho_a, ga_buf, ta_buf, la_buf, ha_buf, gta_buf)
    else
      call eval_spin_via_dm(n_act, npts, ao_idx, state%dm_alpha, ao_val, &
                            ao_grad, ao_lap, ao_hess, do_ga, do_ta, do_la, do_ha, do_gta, &
                            rho_a, ga_buf, ta_buf, la_buf, ha_buf, gta_buf)
    end if

    if (present(grad_a))     grad_a(:, 1:npts)     = ga_buf
    if (present(tau_a))      tau_a(1:npts)         = ta_buf
    if (present(lap_a))      lap_a(1:npts)         = la_buf
    if (present(hess_a))     hess_a(:, 1:npts)     = ha_buf
    if (present(grad_tau_a)) grad_tau_a(:, 1:npts) = gta_buf

    if (state%is_restricted) then
      rho_b(1:npts) = rho_a(1:npts)
      if (present(grad_b))     grad_b(:, 1:npts)     = ga_buf
      if (present(tau_b))      tau_b(1:npts)         = ta_buf
      if (present(lap_b))      lap_b(1:npts)         = la_buf
      if (present(hess_b))     hess_b(:, 1:npts)     = ha_buf
      if (present(grad_tau_b)) grad_tau_b(:, 1:npts) = gta_buf
      if (need_hess)           hess_tot(:, 1:npts)   = 2.0_dp * ha_buf
    else
      do_gb  = present(grad_b)
      do_tb  = present(tau_b)
      do_lb  = present(lap_b)
      do_hb  = present(hess_b) .or. need_hess
      do_gtb = present(grad_tau_b)

      allocate(gb_buf(3, merge(npts, 1_i32, do_gb)),  tb_buf(merge(npts, 1_i32, do_tb)), &
               lb_buf(merge(npts, 1_i32, do_lb)),     hb_buf(6, merge(npts, 1_i32, do_hb)), &
               gtb_buf(3, merge(npts, 1_i32, do_gtb)))

      if (use_mo_b) then
        call eval_spin_via_mos(n_act, npts, state%n_occ_beta, ao_idx, state%c_occ_beta, ao_val, &
                               ao_grad, ao_lap, ao_hess, do_gb, do_tb, do_lb, do_hb, do_gtb, &
                               rho_b, gb_buf, tb_buf, lb_buf, hb_buf, gtb_buf)
      else
        call eval_spin_via_dm(n_act, npts, ao_idx, state%dm_beta, ao_val, &
                              ao_grad, ao_lap, ao_hess, do_gb, do_tb, do_lb, do_hb, do_gtb, &
                              rho_b, gb_buf, tb_buf, lb_buf, hb_buf, gtb_buf)
      end if

      if (present(grad_b))     grad_b(:, 1:npts)     = gb_buf
      if (present(tau_b))      tau_b(1:npts)         = tb_buf
      if (present(lap_b))      lap_b(1:npts)         = lb_buf
      if (present(hess_b))     hess_b(:, 1:npts)     = hb_buf
      if (present(grad_tau_b)) grad_tau_b(:, 1:npts) = gtb_buf
      if (need_hess)           hess_tot(:, 1:npts)   = ha_buf + hb_buf

      deallocate(gb_buf, tb_buf, lb_buf, hb_buf, gtb_buf)
    end if

    deallocate(ao_idx, ao_val, ao_grad, ao_lap, ao_hess, ga_buf, ta_buf, la_buf, ha_buf, gta_buf)
  end subroutine eval_density_batch

end module librsbint_density
