module librsbint_periodic_gto
  use librsbint_kinds,         only: dp, i32
  use librsbint_utils,         only: zgemm
  use librsbint_omp_utils,     only: omp_in_parallel_safe
  use librsbint_lattice,       only: lattice_wrap_cart
  use librsbint_basis,         only: gaussian_basis_t
  use librsbint_gaussian_eval, only: eval_one_shell_batch
  use librsbint_orbitals,      only: electronic_state_t
  implicit none
  private

  public :: eval_pbc_ao_images_active, assemble_pbc_d_sub
  public :: eval_pbc_gto_bloch_all_k_batch

contains

  ! Active (shell s, translation T) image AO evaluation over a Cartesian point batch pts(3, npts).
  ! Evaluates each active Gaussian image ONCE using eval_one_shell_batch (exact through 3rd derivs).
  ! Returns compressed active image arrays plus img_ao(1:n_act) and img_t(3, 1:n_act).
  subroutine eval_pbc_ao_images_active(basis, pts, n_act, img_ao, img_t, ao_val, &
                                       ao_grad, ao_lap, ao_hess, ao_third)
    type(gaussian_basis_t),    intent(in)  :: basis
    real(dp),                  intent(in)  :: pts(:,:)
    integer(i32),              intent(out) :: n_act
    integer(i32), allocatable, intent(out) :: img_ao(:), img_t(:,:)
    real(dp),     allocatable, intent(out) :: ao_val(:,:)
    real(dp),     allocatable, intent(out), optional :: ao_grad(:,:,:)
    real(dp),     allocatable, intent(out), optional :: ao_lap(:,:)
    real(dp),     allocatable, intent(out), optional :: ao_hess(:,:,:)
    real(dp),     allocatable, intent(out), optional :: ao_third(:,:,:)

    logical :: ng, nl, nh, nt3
    integer(i32) :: npts, s, it, k, ia, n_sh_act, cap, loc0, loc1, nao_sh
    integer(i32), allocatable :: sh_act(:), tr_act(:), off_act(:), tmp_i(:)
    real(dp) :: bmin(3), bmax(3), rc(3), rmax2, d2, d
    real(dp), allocatable :: wpts(:,:)

    npts = size(pts, 2, kind=i32)
    ng   = present(ao_grad)
    nl   = present(ao_lap)
    nh   = present(ao_hess)
    nt3  = present(ao_third)

    n_act = 0_i32
    if (npts <= 0_i32 .or. basis%nshell <= 0_i32 .or. basis%n_trans <= 0_i32) then
      allocate(img_ao(1), img_t(3, 1), ao_val(1, max(1_i32, npts)))
      img_ao = 0_i32; img_t = 0_i32; ao_val = 0.0_dp
      if (ng)  then; allocate(ao_grad(1, max(1_i32, npts), 3));   ao_grad  = 0.0_dp; end if
      if (nl)  then; allocate(ao_lap(1, max(1_i32, npts)));       ao_lap   = 0.0_dp; end if
      if (nh)  then; allocate(ao_hess(1, max(1_i32, npts), 6));   ao_hess  = 0.0_dp; end if
      if (nt3) then; allocate(ao_third(1, max(1_i32, npts), 10)); ao_third = 0.0_dp; end if
      return
    end if

    ! Wrap query points into the home periodic cell along periodic axes so basis%trans_cart covers them
    allocate(wpts(3, npts))
    do k = 1_i32, npts
      wpts(:, k) = lattice_wrap_cart(basis%lattice, pts(:, k))
    end do

    bmin(1) = minval(wpts(1, :)); bmax(1) = maxval(wpts(1, :))
    bmin(2) = minval(wpts(2, :)); bmax(2) = maxval(wpts(2, :))
    bmin(3) = minval(wpts(3, :)); bmax(3) = maxval(wpts(3, :))

    cap = max(64_i32, basis%nshell * 8_i32)
    allocate(sh_act(cap), tr_act(cap), off_act(cap))
    n_sh_act = 0_i32

    do it = 1_i32, basis%n_trans
      do s = 1_i32, basis%nshell
        rc    = basis%coords(:, basis%shells(s)%center_idx) + basis%trans_cart(:, it)
        rmax2 = basis%shells(s)%max_radius * basis%shells(s)%max_radius

        d2 = 0.0_dp
        if (rc(1) < bmin(1)) then
          d = bmin(1) - rc(1); d2 = d2 + d * d
        else if (rc(1) > bmax(1)) then
          d = rc(1) - bmax(1); d2 = d2 + d * d
        end if
        if (d2 > rmax2) cycle
        if (rc(2) < bmin(2)) then
          d = bmin(2) - rc(2); d2 = d2 + d * d
        else if (rc(2) > bmax(2)) then
          d = rc(2) - bmax(2); d2 = d2 + d * d
        end if
        if (d2 > rmax2) cycle
        if (rc(3) < bmin(3)) then
          d = bmin(3) - rc(3); d2 = d2 + d * d
        else if (rc(3) > bmax(3)) then
          d = rc(3) - bmax(3); d2 = d2 + d * d
        end if
        if (d2 > rmax2) cycle

        if (n_sh_act == cap) then
          allocate(tmp_i(2_i32 * cap))
          tmp_i(1:cap) = sh_act;  call move_alloc(tmp_i, sh_act)
          allocate(tmp_i(2_i32 * cap))
          tmp_i(1:cap) = tr_act;  call move_alloc(tmp_i, tr_act)
          allocate(tmp_i(2_i32 * cap))
          tmp_i(1:cap) = off_act; call move_alloc(tmp_i, off_act)
          cap = 2_i32 * cap
        end if
        n_sh_act          = n_sh_act + 1_i32
        sh_act(n_sh_act)  = s
        tr_act(n_sh_act)  = it
        off_act(n_sh_act) = n_act + 1_i32
        n_act             = n_act + basis%shells(s)%nao_shell
      end do
    end do

    if (n_act == 0_i32) then
      deallocate(wpts, sh_act, tr_act, off_act)
      allocate(img_ao(1), img_t(3, 1), ao_val(1, npts))
      img_ao = 0_i32; img_t = 0_i32; ao_val = 0.0_dp
      if (ng)  then; allocate(ao_grad(1, npts, 3));   ao_grad  = 0.0_dp; end if
      if (nl)  then; allocate(ao_lap(1, npts));       ao_lap   = 0.0_dp; end if
      if (nh)  then; allocate(ao_hess(1, npts, 6));   ao_hess  = 0.0_dp; end if
      if (nt3) then; allocate(ao_third(1, npts, 10)); ao_third = 0.0_dp; end if
      return
    end if

    allocate(img_ao(n_act), img_t(3, n_act), ao_val(n_act, npts))
    ao_val = 0.0_dp
    if (ng)  then; allocate(ao_grad(n_act, npts, 3));   ao_grad  = 0.0_dp; end if
    if (nl)  then; allocate(ao_lap(n_act, npts));       ao_lap   = 0.0_dp; end if
    if (nh)  then; allocate(ao_hess(n_act, npts, 6));   ao_hess  = 0.0_dp; end if
    if (nt3) then; allocate(ao_third(n_act, npts, 10)); ao_third = 0.0_dp; end if

    do ia = 1_i32, n_sh_act
      s      = sh_act(ia)
      it     = tr_act(ia)
      loc0   = off_act(ia)
      nao_sh = basis%shells(s)%nao_shell
      loc1   = loc0 + nao_sh - 1_i32
      do k = 0_i32, nao_sh - 1_i32
        img_ao(loc0 + k)   = basis%shells(s)%ao_offset + k
        img_t(:, loc0 + k) = basis%trans_int(:, it)
      end do
      rc = basis%coords(:, basis%shells(s)%center_idx) + basis%trans_cart(:, it)
      call eval_one_shell_batch(basis%shells(s), rc, wpts, npts, loc0, loc1, &
                                ao_val, ao_grad, ao_lap, ao_hess, ao_third, ng, nl, nh, nt3)
    end do

    deallocate(wpts, sh_act, tr_act, off_act)
  end subroutine eval_pbc_ao_images_active

  ! Assemble symmetric real active-image density submatrix d_sub(n_act, n_act) in O(n_act^2)
  ! (completely independent of Nk! Uses precomputed O(1)-in-Nk real-space dm_dt).
  pure subroutine assemble_pbc_d_sub(n_act, img_ao, img_t, state, spin, d_sub)
    integer(i32),             intent(in)  :: n_act, img_ao(n_act), img_t(3, n_act), spin
    type(electronic_state_t), intent(in)  :: state
    real(dp),                 intent(out) :: d_sub(n_act, n_act)
    integer(i32) :: i, j, dx, dy, dz, slot, ai, aj

    if (state%is_periodic_k .and. allocated(state%dt_map)) then
      if (spin == 2_i32 .and. .not. state%is_restricted) then
        do j = 1_i32, n_act
          aj = img_ao(j)
          do i = 1_i32, n_act
            ai = img_ao(i)
            dx = img_t(1, i) - img_t(1, j)
            dy = img_t(2, i) - img_t(2, j)
            dz = img_t(3, i) - img_t(3, j)
            if (abs(dx) <= state%dt_lim(1) .and. abs(dy) <= state%dt_lim(2) .and. &
                abs(dz) <= state%dt_lim(3)) then
              slot = state%dt_map(dx, dy, dz)
              d_sub(i, j) = merge(state%dm_dt_beta(ai, aj, slot), 0.0_dp, slot > 0_i32)
            else
              d_sub(i, j) = 0.0_dp
            end if
          end do
        end do
      else
        do j = 1_i32, n_act
          aj = img_ao(j)
          do i = 1_i32, n_act
            ai = img_ao(i)
            dx = img_t(1, i) - img_t(1, j)
            dy = img_t(2, i) - img_t(2, j)
            dz = img_t(3, i) - img_t(3, j)
            if (abs(dx) <= state%dt_lim(1) .and. abs(dy) <= state%dt_lim(2) .and. &
                abs(dz) <= state%dt_lim(3)) then
              slot = state%dt_map(dx, dy, dz)
              d_sub(i, j) = merge(state%dm_dt_alpha(ai, aj, slot), 0.0_dp, slot > 0_i32)
            else
              d_sub(i, j) = 0.0_dp
            end if
          end do
        end do
      end if
    else
      ! Real Gamma-point periodic GTO state (no k-phase needed)
      if (spin == 2_i32 .and. .not. state%is_restricted) then
        do j = 1_i32, n_act
          aj = img_ao(j)
          do i = 1_i32, n_act
            d_sub(i, j) = state%dm_beta(img_ao(i), aj)
          end do
        end do
      else
        do j = 1_i32, n_act
          aj = img_ao(j)
          do i = 1_i32, n_act
            d_sub(i, j) = state%dm_alpha(img_ao(i), aj)
          end do
        end do
      end if
    end if
  end subroutine assemble_pbc_d_sub

  ! Single-pass multi-k Bloch MO evaluation for periodic GTOs:
  ! Evaluates real active Gaussian images ONCE, folds phases e^{i k.T} into phi_mu^k(r),
  ! and contracts psi_{n,k}(r) = sum_mu C_{mu,n}^k phi_mu^k(r) via BLAS-3 ZGEMM.
  ! Note: applies Bloch translation phase e^{i k.(r - r_wrap)} so pts outside home UC are exact too.
  subroutine eval_pbc_gto_bloch_all_k_batch(basis, state, spin, pts, n_occ_k, occ_idx_k, psi_all_k)
    type(gaussian_basis_t),   intent(in)  :: basis
    type(electronic_state_t), intent(in)  :: state
    integer(i32),             intent(in)  :: spin, n_occ_k(:), occ_idx_k(:,:) ! (max_occ, nk)
    real(dp),                 intent(in)  :: pts(:,:)
    complex(dp),              intent(out) :: psi_all_k(:,:,:)                 ! (npts, max_occ, nk)

    integer(i32) :: npts, nk, n_act, ik, ia, q, i, n_o, ao_i, max_o
    integer(i32), allocatable :: img_ao(:), img_t(:,:)
    real(dp),     allocatable :: ao_val(:,:)
    complex(dp),  allocatable :: phi_k(:,:), c_sub(:,:), psi_k(:,:)
    real(dp) :: t_cart(3), kd, r_w(3), dr_w(3)
    complex(dp) :: ph

    npts  = size(pts, 2, kind=i32)
    nk    = state%nk
    max_o = size(psi_all_k, 2, kind=i32)
    psi_all_k = (0.0_dp, 0.0_dp)
    if (npts <= 0_i32 .or. nk <= 0_i32) return

    call eval_pbc_ao_images_active(basis, pts, n_act, img_ao, img_t, ao_val)
    if (n_act <= 0_i32) then
      deallocate(img_ao, img_t, ao_val)
      return
    end if

    allocate(phi_k(basis%nao, npts), c_sub(basis%nao, max(1_i32, max_o)), &
             psi_k(npts, max(1_i32, max_o)))
    do ik = 1_i32, nk
      n_o = n_occ_k(ik)
      if (n_o <= 0_i32) cycle
      phi_k = (0.0_dp, 0.0_dp)
      do ia = 1_i32, n_act
        ao_i   = img_ao(ia)
        t_cart = real(img_t(1, ia), dp)*basis%lattice%a(:,1) + &
                 real(img_t(2, ia), dp)*basis%lattice%a(:,2) + &
                 real(img_t(3, ia), dp)*basis%lattice%a(:,3)
        kd = dot_product(state%kpts_cart(:, ik), t_cart)
        ph = cmplx(cos(kd), sin(kd), dp)
        phi_k(ao_i, 1:npts) = phi_k(ao_i, 1:npts) + ph * ao_val(ia, 1:npts)
      end do

      if (spin == 2_i32 .and. .not. state%is_restricted) then
        do i = 1_i32, n_o
          c_sub(:, i) = state%mo_k_beta(:, occ_idx_k(i, ik), ik)
        end do
      else
        do i = 1_i32, n_o
          c_sub(:, i) = state%mo_k_alpha(:, occ_idx_k(i, ik), ik)
        end do
      end if

      ! psi(npts, n_o) = (phi_k^T) * c_sub (avoid BLAS inside OpenMP to prevent OpenBLAS pthread deadlocks)
      if (omp_in_parallel_safe() .or. basis%nao <= 24_i32 .or. npts <= 8_i32) then
        psi_k(1:npts, 1:n_o) = matmul(transpose(phi_k(1:basis%nao, 1:npts)), c_sub(1:basis%nao, 1:n_o))
      else
        call zgemm('T', 'N', int(npts), int(n_o), int(basis%nao), (1.0_dp, 0.0_dp), &
                   phi_k, int(basis%nao), c_sub, int(basis%nao), (0.0_dp, 0.0_dp), &
                   psi_k, int(npts))
      end if
      psi_all_k(1:npts, 1:n_o, ik) = psi_k(1:npts, 1:n_o)

      ! Multiply by Bloch shift phase e^{i k.(r - r_wrap)} if any query point was wrapped
      do q = 1_i32, npts
        r_w  = lattice_wrap_cart(basis%lattice, pts(:, q))
        dr_w = pts(:, q) - r_w
        if (dot_product(dr_w, dr_w) > 1.0e-20_dp) then
          kd = dot_product(state%kpts_cart(:, ik), dr_w)
          ph = cmplx(cos(kd), sin(kd), dp)
          psi_all_k(q, 1:n_o, ik) = ph * psi_all_k(q, 1:n_o, ik)
        end if
      end do
    end do

    deallocate(img_ao, img_t, ao_val, phi_k, c_sub, psi_k)
  end subroutine eval_pbc_gto_bloch_all_k_batch

end module librsbint_periodic_gto
