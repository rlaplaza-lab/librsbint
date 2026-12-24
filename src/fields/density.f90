module librsbint_density
  use librsbint_kinds,         only: dp, i32
  use librsbint_basis,         only: gaussian_basis_t
  use librsbint_gaussian_eval, only: eval_ao_batch
  use librsbint_orbitals,      only: electronic_state_t
  implicit none
  private

  interface
    subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
      import :: dp
      character(len=1), intent(in) :: transa, transb
      integer, intent(in) :: m, n, k, lda, ldb, ldc
      real(dp), intent(in) :: alpha, beta
      real(dp), intent(in) :: a(lda, *), b(ldb, *)
      real(dp), intent(inout) :: c(ldc, *)
    end subroutine dgemm
  end interface

  public :: eval_density_batch

contains

  ! Batched spin-resolved electron density, gradient, positive-definite tau, Laplacian, and Hessian
  ! Conventions:
  !   rho_s(q)     = sum_{mu,nu} D^s_{mu,nu} B_mu(q) B_nu(q)
  !   grad_s(c,q)  = 2 sum_{mu,nu} D^s_{mu,nu} (d_c B_mu) B_nu
  !   tau_s(q)     = (1/2) sum_{mu,nu} D^s_{mu,nu} (grad B_mu . grad B_nu)  [positive definite]
  !   lap_s(q)     = 2 sum_{mu,nu} D^s_{mu,nu} (lap B_mu) B_nu + 4 * tau_s(q)
  !   hess_tot(6,q)= full Hessian of total rho (xx, xy, xz, yy, yz, zz)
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
    logical :: need_ao_grad, need_ao_lap, need_ao_hess
    integer(i32) :: nao, npts, q, c, a_c, b_c
    real(dp), allocatable :: ao_val(:,:), ao_grad(:,:,:), ao_lap(:,:), ao_hess(:,:,:)
    real(dp), allocatable :: m_val(:,:), m_grad(:,:,:), d_tot(:,:)
    real(dp) :: t_val, l_term, gt_val
    integer, parameter :: H_I(6) = [1, 1, 1, 2, 2, 3]
    integer, parameter :: H_J(6) = [1, 2, 3, 2, 3, 3]
    integer, parameter :: H_MAP(3, 3) = reshape([1, 2, 3, 2, 4, 5, 3, 5, 6], [3, 3])

    nao  = basis%nao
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

    allocate(ao_val(nao, npts), m_val(nao, npts))
    if (need_ao_grad) allocate(ao_grad(nao, npts, 3))
    if (need_ao_lap)  allocate(ao_lap(nao, npts))
    if (need_ao_hess) allocate(ao_hess(nao, npts, 6))

    if (need_ao_hess) then
      if (need_ao_lap) then
        call eval_ao_batch(basis, pts, ao_val, ao_grad=ao_grad, ao_lap=ao_lap, ao_hess=ao_hess)
      else
        call eval_ao_batch(basis, pts, ao_val, ao_grad=ao_grad, ao_hess=ao_hess)
      end if
    else if (need_ao_lap) then
      call eval_ao_batch(basis, pts, ao_val, ao_grad=ao_grad, ao_lap=ao_lap)
    else if (need_ao_grad) then
      call eval_ao_batch(basis, pts, ao_val, ao_grad=ao_grad)
    else
      call eval_ao_batch(basis, pts, ao_val)
    end if

    if (need_tau .or. need_lap .or. need_ao_hess) then
      allocate(m_grad(nao, npts, 3))
    else
      allocate(m_grad(1, 1, 1))
    end if

    ! --- Alpha spin channel ---
    call dgemm('N', 'N', int(nao), int(npts), int(nao), 1.0_dp, &
               state%dm_alpha, int(nao), ao_val, int(nao), 0.0_dp, m_val, int(nao))

    do q = 1_i32, npts
      rho_a(q) = max(0.0_dp, dot_product(ao_val(:, q), m_val(:, q)))
    end do

    if (present(grad_a)) then
      do c = 1_i32, 3_i32
        do q = 1_i32, npts
          grad_a(c, q) = 2.0_dp * dot_product(ao_grad(:, q, c), m_val(:, q))
        end do
      end do
    end if

    if (need_tau .or. need_lap .or. need_spin_hess .or. need_gtau) then
      do c = 1_i32, 3_i32
        call dgemm('N', 'N', int(nao), int(npts), int(nao), 1.0_dp, &
                   state%dm_alpha, int(nao), ao_grad(:, :, c), int(nao), 0.0_dp, m_grad(:, :, c), int(nao))
      end do
      if (need_tau .or. need_lap) then
        do q = 1_i32, npts
          t_val = 0.5_dp * ( dot_product(ao_grad(:, q, 1), m_grad(:, q, 1)) + &
                             dot_product(ao_grad(:, q, 2), m_grad(:, q, 2)) + &
                             dot_product(ao_grad(:, q, 3), m_grad(:, q, 3)) )
          if (present(tau_a)) tau_a(q) = max(0.0_dp, t_val)
          if (present(lap_a)) then
            l_term = 2.0_dp * dot_product(ao_lap(:, q), m_val(:, q))
            lap_a(q) = l_term + 4.0_dp * t_val
          end if
        end do
      end if
      if (present(hess_a)) then
        do c = 1_i32, 6_i32
          do q = 1_i32, npts
            hess_a(c, q) = 2.0_dp * dot_product(ao_hess(:, q, c), m_val(:, q)) + &
                           2.0_dp * dot_product(ao_grad(:, q, H_I(c)), m_grad(:, q, H_J(c)))
          end do
        end do
      end if
      if (present(grad_tau_a)) then
        do a_c = 1_i32, 3_i32
          do q = 1_i32, npts
            gt_val = 0.0_dp
            do b_c = 1_i32, 3_i32
              gt_val = gt_val + dot_product(ao_hess(:, q, H_MAP(a_c, b_c)), m_grad(:, q, b_c))
            end do
            grad_tau_a(a_c, q) = gt_val
          end do
        end do
      end if
    end if

    ! --- Beta spin channel ---
    if (state%is_restricted) then
      rho_b = rho_a
      if (present(grad_b) .and. present(grad_a)) grad_b = grad_a
      if (present(grad_b) .and. .not. present(grad_a)) then
        do c = 1_i32, 3_i32
          do q = 1_i32, npts
            grad_b(c, q) = 2.0_dp * dot_product(ao_grad(:, q, c), m_val(:, q))
          end do
        end do
      end if
      if (present(tau_b) .and. present(tau_a)) tau_b = tau_a
      if (present(lap_b) .and. present(lap_a)) lap_b = lap_a
      if ((present(tau_b) .and. .not. present(tau_a)) .or. (present(lap_b) .and. .not. present(lap_a))) then
        do q = 1_i32, npts
          t_val = 0.5_dp * ( dot_product(ao_grad(:, q, 1), m_grad(:, q, 1)) + &
                             dot_product(ao_grad(:, q, 2), m_grad(:, q, 2)) + &
                             dot_product(ao_grad(:, q, 3), m_grad(:, q, 3)) )
          if (present(tau_b)) tau_b(q) = max(0.0_dp, t_val)
          if (present(lap_b)) lap_b(q) = 2.0_dp * dot_product(ao_lap(:, q), m_val(:, q)) + 4.0_dp * t_val
        end do
      end if
      if (present(hess_b)) then
        if (present(hess_a)) then
          hess_b = hess_a
        else
          do c = 1_i32, 6_i32
            do q = 1_i32, npts
              hess_b(c, q) = 2.0_dp * dot_product(ao_hess(:, q, c), m_val(:, q)) + &
                             2.0_dp * dot_product(ao_grad(:, q, H_I(c)), m_grad(:, q, H_J(c)))
            end do
          end do
        end if
      end if
      if (present(grad_tau_b)) then
        if (present(grad_tau_a)) then
          grad_tau_b = grad_tau_a
        else
          do a_c = 1_i32, 3_i32
            do q = 1_i32, npts
              gt_val = 0.0_dp
              do b_c = 1_i32, 3_i32
                gt_val = gt_val + dot_product(ao_hess(:, q, H_MAP(a_c, b_c)), m_grad(:, q, b_c))
              end do
              grad_tau_b(a_c, q) = gt_val
            end do
          end do
        end if
      end if
    else
      call dgemm('N', 'N', int(nao), int(npts), int(nao), 1.0_dp, &
                 state%dm_beta, int(nao), ao_val, int(nao), 0.0_dp, m_val, int(nao))
      do q = 1_i32, npts
        rho_b(q) = max(0.0_dp, dot_product(ao_val(:, q), m_val(:, q)))
      end do
      if (present(grad_b)) then
        do c = 1_i32, 3_i32
          do q = 1_i32, npts
            grad_b(c, q) = 2.0_dp * dot_product(ao_grad(:, q, c), m_val(:, q))
          end do
        end do
      end if
      if (need_tau .or. need_lap .or. need_spin_hess .or. need_gtau) then
        do c = 1_i32, 3_i32
          call dgemm('N', 'N', int(nao), int(npts), int(nao), 1.0_dp, &
                     state%dm_beta, int(nao), ao_grad(:, :, c), int(nao), 0.0_dp, m_grad(:, :, c), int(nao))
        end do
        if (need_tau .or. need_lap) then
          do q = 1_i32, npts
            t_val = 0.5_dp * ( dot_product(ao_grad(:, q, 1), m_grad(:, q, 1)) + &
                               dot_product(ao_grad(:, q, 2), m_grad(:, q, 2)) + &
                               dot_product(ao_grad(:, q, 3), m_grad(:, q, 3)) )
            if (present(tau_b)) tau_b(q) = max(0.0_dp, t_val)
            if (present(lap_b)) then
              l_term = 2.0_dp * dot_product(ao_lap(:, q), m_val(:, q))
              lap_b(q) = l_term + 4.0_dp * t_val
            end if
          end do
        end if
        if (present(hess_b)) then
          do c = 1_i32, 6_i32
            do q = 1_i32, npts
              hess_b(c, q) = 2.0_dp * dot_product(ao_hess(:, q, c), m_val(:, q)) + &
                             2.0_dp * dot_product(ao_grad(:, q, H_I(c)), m_grad(:, q, H_J(c)))
            end do
          end do
        end if
        if (present(grad_tau_b)) then
          do a_c = 1_i32, 3_i32
            do q = 1_i32, npts
              gt_val = 0.0_dp
              do b_c = 1_i32, 3_i32
                gt_val = gt_val + dot_product(ao_hess(:, q, H_MAP(a_c, b_c)), m_grad(:, q, b_c))
              end do
              grad_tau_b(a_c, q) = gt_val
            end do
          end do
        end if
      end if
    end if

    ! --- Optional total density Hessian: H_ij = 2 sum D (d_i d_j B_mu) B_nu + 2 sum D (d_i B_mu)(d_j B_nu) ---
    if (need_hess) then
      allocate(d_tot(nao, nao))
      d_tot = state%dm_alpha + state%dm_beta
      call dgemm('N', 'N', int(nao), int(npts), int(nao), 1.0_dp, &
                 d_tot, int(nao), ao_val, int(nao), 0.0_dp, m_val, int(nao))
      do c = 1_i32, 3_i32
        call dgemm('N', 'N', int(nao), int(npts), int(nao), 1.0_dp, &
                   d_tot, int(nao), ao_grad(:, :, c), int(nao), 0.0_dp, m_grad(:, :, c), int(nao))
      end do
      do c = 1_i32, 6_i32
        do q = 1_i32, npts
          hess_tot(c, q) = 2.0_dp * dot_product(ao_hess(:, q, c), m_val(:, q)) + &
                           2.0_dp * dot_product(ao_grad(:, q, H_I(c)), m_grad(:, q, H_J(c)))
        end do
      end do
      deallocate(d_tot)
    end if

    deallocate(ao_val, m_val)
    if (allocated(ao_grad)) deallocate(ao_grad)
    if (allocated(ao_lap))  deallocate(ao_lap)
    if (allocated(ao_hess)) deallocate(ao_hess)
    if (allocated(m_grad))  deallocate(m_grad)
  end subroutine eval_density_batch

end module librsbint_density
