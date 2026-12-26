module librsbint_localization
  use librsbint_kinds,  only: dp, i32
  use librsbint_errors, only: error_t, LIBRSBINT_ERR_INVALID_ARG, LIBRSBINT_ERR_ALLOC, &
                              LIBRSBINT_ERR_INTERNAL
  use librsbint_utils,  only: dgemm, dsyrk, dsyev
  use librsbint_basis,  only: gaussian_basis_t
  implicit none
  private

  integer(i32), parameter :: DEFAULT_MAX_SWEEPS = 100_i32
  real(dp),     parameter :: DEFAULT_CONV_TOL   = 1.0e-8_dp
  real(dp),     parameter :: ROT_R_TOL          = 1.0e-14_dp
  real(dp),     parameter :: ROT_ANG_TOL        = 1.0e-12_dp

  public :: localize_occupied_mos_pm

contains

  ! Built-in Löwdin Pipek-Mezey localization of occupied spin-orbitals c_in(nao, n_occ).
  subroutine localize_occupied_mos_pm(basis, overlap, n_occ, c_in, c_out, err, &
                                      n_sweeps_out, max_ortho_err, max_sweeps, conv_tol)
    type(gaussian_basis_t), intent(in)  :: basis
    real(dp),               intent(in)  :: overlap(:,:)
    integer(i32),           intent(in)  :: n_occ
    real(dp),               intent(in)  :: c_in(:,:)
    real(dp),               intent(out) :: c_out(:,:)
    type(error_t),          intent(inout) :: err
    integer(i32),           intent(out), optional :: n_sweeps_out
    real(dp),               intent(out), optional :: max_ortho_err
    integer(i32),           intent(in),  optional :: max_sweeps
    real(dp),               intent(in),  optional :: conv_tol

    integer(i32) :: nao, natom, msweeps, sweep, a, s, t, k, i, j, lwork, info, istat
    integer(i32) :: n_a, ao0, ao1, sh, idx
    integer(i32), allocatable :: atom_cnt(:), atom_off(:), atom_cur(:), atom_aos(:)
    real(dp),     allocatable :: s_mat(:,:), eigvals(:), work(:), tmp_mo(:,:), c_low(:,:), c_at(:,:)
    real(dp),     allocatable :: q_atom(:,:,:), u_mat(:,:), utu(:,:)
    real(dp) :: tol, work_query(1), a_st, b_st, r_st, gamma_ang, cg, sg, max_gamma
    real(dp) :: q_ss, q_tt, q_st, q_diff, v1, v2, oerr, sq_e

    if (present(n_sweeps_out))  n_sweeps_out  = 0_i32
    if (present(max_ortho_err)) max_ortho_err = 0.0_dp

    nao     = basis%nao
    natom   = basis%natom
    msweeps = DEFAULT_MAX_SWEEPS; if (present(max_sweeps)) msweeps = max(1_i32, max_sweeps)
    tol     = DEFAULT_CONV_TOL;   if (present(conv_tol))   tol     = max(1.0e-13_dp, conv_tol)

    if (nao <= 0_i32 .or. n_occ <= 0_i32) then
      call err%clear(); return
    end if
    if (size(c_in, 1) < nao .or. size(c_in, 2) < n_occ .or. &
        size(c_out, 1) < nao .or. size(c_out, 2) < n_occ) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "MO matrix shape mismatch in localize_occupied_mos_pm")
      return
    end if
    if (n_occ <= 1_i32 .or. natom <= 1_i32) then
      c_out(1:nao, 1:n_occ) = c_in(1:nao, 1:n_occ)
      call err%clear(); return
    end if

    ! 1. Compute C_low = S^{1/2} C_in = V * diag(sqrt(e)) * (V^T * C_in) without extra (nao, nao) copy
    allocate(s_mat(nao, nao), eigvals(nao), tmp_mo(nao, n_occ), c_low(nao, n_occ), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate overlap workspace for MO localization")
      return
    end if
    s_mat = 0.5_dp * (overlap(1:nao, 1:nao) + transpose(overlap(1:nao, 1:nao)))

    lwork = -1_i32; info = 0_i32
    call dsyev('V', 'U', int(nao), s_mat, int(nao), eigvals, work_query, int(lwork), info)
    if (info /= 0) then
      deallocate(s_mat, eigvals, tmp_mo, c_low)
      call err%set(LIBRSBINT_ERR_INTERNAL, "DSYEV workspace query failed in localize_occupied_mos_pm")
      return
    end if
    lwork = max(1_i32, int(work_query(1), i32))
    allocate(work(lwork), stat=istat)
    if (istat /= 0) then
      deallocate(s_mat, eigvals, tmp_mo, c_low)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate DSYEV work array in MO localization")
      return
    end if
    call dsyev('V', 'U', int(nao), s_mat, int(nao), eigvals, work, int(lwork), info)
    deallocate(work)
    if (info /= 0) then
      deallocate(s_mat, eigvals, tmp_mo, c_low)
      call err%set(LIBRSBINT_ERR_INTERNAL, "DSYEV failed on overlap matrix in MO localization")
      return
    end if

    call dgemm('T', 'N', int(nao), int(n_occ), int(nao), 1.0_dp, &
               s_mat, int(nao), c_in, int(size(c_in, 1)), 0.0_dp, tmp_mo, int(nao))
    do j = 1_i32, n_occ
      do i = 1_i32, nao
        sq_e = sqrt(max(0.0_dp, eigvals(i)))
        tmp_mo(i, j) = sq_e * tmp_mo(i, j)
      end do
    end do
    call dgemm('N', 'N', int(nao), int(n_occ), int(nao), 1.0_dp, &
               s_mat, int(nao), tmp_mo, int(nao), 0.0_dp, c_low, int(nao))
    deallocate(s_mat, eigvals, tmp_mo)

    ! 2. Map AOs to atoms and build Q^A = C_low_A^T C_low_A
    allocate(atom_cnt(natom), atom_off(natom + 1_i32), atom_cur(natom), atom_aos(nao), stat=istat)
    if (istat /= 0) then
      deallocate(c_low)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate atom AO map for localization")
      return
    end if
    atom_cnt = 0_i32
    do sh = 1_i32, basis%nshell
      a = basis%shells(sh)%center_idx
      if (a >= 1_i32 .and. a <= natom) atom_cnt(a) = atom_cnt(a) + basis%shells(sh)%nao_shell
    end do
    atom_off(1) = 1_i32
    do a = 1_i32, natom
      atom_off(a + 1_i32) = atom_off(a) + atom_cnt(a)
    end do
    atom_cur = atom_off(1:natom)
    do sh = 1_i32, basis%nshell
      a = basis%shells(sh)%center_idx
      if (a < 1_i32 .or. a > natom) cycle
      ao0 = basis%shells(sh)%ao_offset
      ao1 = ao0 + basis%shells(sh)%nao_shell - 1_i32
      do i = ao0, ao1
        atom_aos(atom_cur(a)) = i
        atom_cur(a) = atom_cur(a) + 1_i32
      end do
    end do

    allocate(q_atom(n_occ, n_occ, natom), u_mat(n_occ, n_occ), stat=istat)
    if (istat /= 0) then
      deallocate(c_low, atom_cnt, atom_off, atom_cur, atom_aos)
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate atomic population matrices")
      return
    end if
    q_atom = 0.0_dp

    !$omp parallel default(none) shared(natom, n_occ, atom_cnt, atom_off, atom_aos, c_low, q_atom) &
    !$omp private(a, n_a, c_at, i, j, idx)
    !$omp do schedule(dynamic, 1)
    do a = 1_i32, natom
      n_a = atom_cnt(a)
      if (n_a <= 0_i32) cycle
      allocate(c_at(n_a, n_occ))
      do j = 1_i32, n_occ
        do i = 1_i32, n_a
          idx = atom_aos(atom_off(a) + i - 1_i32)
          c_at(i, j) = c_low(idx, j)
        end do
      end do
      call dsyrk('U', 'T', int(n_occ), int(n_a), 1.0_dp, c_at, int(n_a), 0.0_dp, q_atom(:, :, a), int(n_occ))
      do j = 1_i32, n_occ
        do i = 1_i32, j - 1_i32
          q_atom(j, i, a) = q_atom(i, j, a)
        end do
      end do
      deallocate(c_at)
    end do
    !$omp end do
    !$omp end parallel
    deallocate(c_low, atom_cnt, atom_off, atom_cur, atom_aos)

    ! 3. Exact 2x2 Givens Jacobi maximization of Pipek-Mezey functional
    u_mat = 0.0_dp
    do i = 1_i32, n_occ
      u_mat(i, i) = 1.0_dp
    end do

    do sweep = 1_i32, msweeps
      max_gamma = 0.0_dp
      do s = 1_i32, n_occ - 1_i32
        do t = s + 1_i32, n_occ
          a_st = 0.0_dp; b_st = 0.0_dp
          do a = 1_i32, natom
            q_ss = q_atom(s, s, a); q_tt = q_atom(t, t, a); q_st = q_atom(s, t, a)
            q_diff = q_ss - q_tt
            a_st = a_st + q_st * q_st - 0.25_dp * q_diff * q_diff
            b_st = b_st + q_st * q_diff
          end do

          r_st = hypot(a_st, b_st)
          if (r_st <= ROT_R_TOL) cycle

          gamma_ang = 0.25_dp * atan2(b_st, -a_st)
          if (abs(gamma_ang) > max_gamma) max_gamma = abs(gamma_ang)
          if (abs(gamma_ang) <= ROT_ANG_TOL) cycle

          cg = cos(gamma_ang); sg = sin(gamma_ang)
          do a = 1_i32, natom
            do k = 1_i32, n_occ
              v1 = q_atom(k, s, a); v2 = q_atom(k, t, a)
              q_atom(k, s, a) =  cg * v1 + sg * v2
              q_atom(k, t, a) = -sg * v1 + cg * v2
            end do
            do k = 1_i32, n_occ
              v1 = q_atom(s, k, a); v2 = q_atom(t, k, a)
              q_atom(s, k, a) =  cg * v1 + sg * v2
              q_atom(t, k, a) = -sg * v1 + cg * v2
            end do
          end do
          do k = 1_i32, n_occ
            v1 = u_mat(k, s); v2 = u_mat(k, t)
            u_mat(k, s) =  cg * v1 + sg * v2
            u_mat(k, t) = -sg * v1 + cg * v2
          end do
        end do
      end do
      if (present(n_sweeps_out)) n_sweeps_out = sweep
      if (max_gamma < tol) exit
    end do

    call dgemm('N', 'N', int(nao), int(n_occ), int(n_occ), 1.0_dp, &
               c_in, int(size(c_in, 1)), u_mat, int(n_occ), 0.0_dp, c_out, int(size(c_out, 1)))

    if (present(max_ortho_err)) then
      allocate(utu(n_occ, n_occ))
      call dgemm('T', 'N', int(n_occ), int(n_occ), int(n_occ), 1.0_dp, &
                 u_mat, int(n_occ), u_mat, int(n_occ), 0.0_dp, utu, int(n_occ))
      oerr = 0.0_dp
      do j = 1_i32, n_occ
        do i = 1_i32, n_occ
          oerr = max(oerr, abs(utu(i, j) - merge(1.0_dp, 0.0_dp, i == j)))
        end do
      end do
      max_ortho_err = oerr
      deallocate(utu)
    end if

    deallocate(q_atom, u_mat)
    call err%clear()
  end subroutine localize_occupied_mos_pm

end module librsbint_localization
