module librsbint_assembly
  use librsbint_kinds,        only: dp, i32, i64
  use librsbint_errors,       only: error_t
  use librsbint_labels,       only: CLASS_OK
  use librsbint_partition,    only: partition_t
  use librsbint_classifier,   only: classify_point
  use librsbint_one_electron, only: one_electron_results_t
  use librsbint_pendas_2016,  only: dft_iqa_xc_t
  use librsbint_timers,       only: perf_counters_t
  implicit none
  private

  integer(i32), parameter, public :: NUC_POLICY_SEPARATE = 0_i32  ! non-atomic / ELF partitions
  integer(i32), parameter, public :: NUC_POLICY_BY_BASIN = 1_i32  ! QTAIM atomic nuclear ownership

  type, public :: iqa_results_t
    integer(i32) :: nbasins        = 0_i32
    integer(i32) :: natom          = 0_i32
    integer(i32) :: nuclear_policy = NUC_POLICY_SEPARATE
    logical      :: all_nuclei_assigned = .false.

    integer(i64), allocatable :: basin_ids(:)
    integer(i32), allocatable :: nucleus_to_basin(:) ! (natom), 1..nbasins or 0 if unassigned

    ! 1e observables
    real(dp), allocatable :: pop_alpha(:), pop_beta(:), populations(:)
    real(dp), allocatable :: kinetic_tau(:), kinetic_lap(:)
    real(dp), allocatable :: v_en(:,:)       ! (nbasins, natom)
    real(dp), allocatable :: v_nn(:,:)       ! (natom, natom), symmetric off-diagonal Z_K Z_L / R_KL
    real(dp), allocatable :: dipoles(:,:)    ! (3, nbasins)

    ! 2e raw ordered symmetric matrices (diagonal_includes_half = .false.)
    real(dp), allocatable :: j_matrix(:,:)   ! (nbasins, nbasins)
    real(dp), allocatable :: x_matrix(:,:)   ! (nbasins, nbasins)
    real(dp), allocatable :: loc_idx(:)      ! (nbasins)
    real(dp), allocatable :: deloc_matrix(:,:) ! (nbasins, nbasins)

    ! Assembled IQA energies (valid when all_nuclei_assigned == .true.):
    !   e_self(A)     = T_A + sum_{K in A} V_en(A,K) + 0.5*J_AA + 0.5*X_AA
    !   v_cl(A, B)    = J_AB + sum_{L in B} V_en(A,L) + sum_{K in A} V_en(B,K) + sum_{K in A, L in B} V_nn(K,L)  (A /= B)
    !   v_xc(A, B)    = X_AB  (A /= B; symmetric unordered pair sum)
    !   e_inter(A, B) = v_cl(A, B) + v_xc(A, B)  (A /= B, 0 on diagonal)
    real(dp), allocatable :: e_self(:)       ! (nbasins)
    real(dp), allocatable :: v_cl(:,:)       ! (nbasins, nbasins)
    real(dp), allocatable :: v_xc(:,:)       ! (nbasins, nbasins)
    real(dp), allocatable :: e_inter(:,:)    ! (nbasins, nbasins)

    ! Component totals & diagnostics
    real(dp) :: total_electrons      = 0.0_dp
    real(dp) :: unassigned_electrons = 0.0_dp
    real(dp) :: tail_electrons       = 0.0_dp
    real(dp) :: total_kinetic_tau    = 0.0_dp
    real(dp) :: total_kinetic_lap    = 0.0_dp
    real(dp) :: total_v_en           = 0.0_dp
    real(dp) :: total_v_nn           = 0.0_dp
    real(dp) :: total_e_hartree      = 0.0_dp
    real(dp) :: total_e_exchange     = 0.0_dp
    real(dp) :: total_e_components   = 0.0_dp
    real(dp) :: total_e_assembled    = 0.0_dp
    real(dp) :: assembly_residual    = 0.0_dp

    ! Optional DFT-IQA (Francisco 2016) fields
    logical :: is_dft = .false.
    real(dp) :: total_exc_semi       = 0.0_dp
    real(dp) :: total_exc_dft        = 0.0_dp
    real(dp) :: hyb_exx_frac         = 0.0_dp
    real(dp) :: dft_additivity_res   = 0.0_dp
    integer(i32) :: n_guarded_basins = 0_i32
    character(len=32) :: partition_method = "HF"
    character(len=32) :: domain_status    = "general"
    real(dp), allocatable :: exc_semi_basin(:), lambda_scale(:), vxc_intra(:)

    type(perf_counters_t) :: perf
  end type iqa_results_t

  public :: assemble_hf_iqa, assemble_dft_iqa, assemble_rdm2_iqa

contains

  pure integer(i32) function find_slot(basin_ids, nb, bid) result(s)
    integer(i64), intent(in) :: basin_ids(:), bid
    integer(i32), intent(in) :: nb
    integer(i32) :: k
    s = 0_i32
    do k = 1_i32, nb
      if (basin_ids(k) == bid) then
        s = k; return
      end if
    end do
  end function find_slot

  subroutine assemble_hf_iqa(res1e, part, natom, nuc_charges, nuc_coords, &
                             j_mat, x_mat, loc_idx, deloc_mat, nuclear_policy, out_iqa, err, &
                             raw_basin_ids_in, raw_to_group_in)
    type(one_electron_results_t), intent(in)  :: res1e
    type(partition_t),            intent(in)  :: part
    integer(i32),                 intent(in)  :: natom, nuclear_policy
    real(dp),                     intent(in)  :: nuc_charges(natom), nuc_coords(3, natom)
    real(dp),                     intent(in)  :: j_mat(:,:), x_mat(:,:), loc_idx(:), deloc_mat(:,:)
    type(iqa_results_t),          intent(out) :: out_iqa
    type(error_t),                intent(inout) :: err
    integer(i64),                 intent(in), optional :: raw_basin_ids_in(:)
    integer(i32),                 intent(in), optional :: raw_to_group_in(:)

    integer(i32) :: nb, nb_raw, a, b, k, l, st_k, slot_k, raw_slot, ba, bb
    integer(i64) :: bid_k
    real(dp) :: conf_k, r_kl
    logical :: use_groups

    nb = res1e%nbasins
    out_iqa%nbasins        = nb
    out_iqa%natom          = natom
    out_iqa%nuclear_policy = nuclear_policy

    allocate(out_iqa%basin_ids(max(1_i32, nb)), &
             out_iqa%nucleus_to_basin(max(1_i32, natom)), &
             out_iqa%pop_alpha(max(1_i32, nb)), out_iqa%pop_beta(max(1_i32, nb)), &
             out_iqa%populations(max(1_i32, nb)), &
             out_iqa%kinetic_tau(max(1_i32, nb)), out_iqa%kinetic_lap(max(1_i32, nb)), &
             out_iqa%v_en(max(1_i32, nb), max(1_i32, natom)), &
             out_iqa%v_nn(max(1_i32, natom), max(1_i32, natom)), &
             out_iqa%dipoles(3, max(1_i32, nb)), &
             out_iqa%j_matrix(max(1_i32, nb), max(1_i32, nb)), &
             out_iqa%x_matrix(max(1_i32, nb), max(1_i32, nb)), &
             out_iqa%loc_idx(max(1_i32, nb)), &
             out_iqa%deloc_matrix(max(1_i32, nb), max(1_i32, nb)), &
             out_iqa%e_self(max(1_i32, nb)), &
             out_iqa%v_cl(max(1_i32, nb), max(1_i32, nb)), &
             out_iqa%v_xc(max(1_i32, nb), max(1_i32, nb)), &
             out_iqa%e_inter(max(1_i32, nb), max(1_i32, nb)))

    out_iqa%basin_ids(1:nb)          = res1e%basin_ids(1:nb)
    out_iqa%pop_alpha(1:nb)          = res1e%pop_alpha(1:nb)
    out_iqa%pop_beta(1:nb)           = res1e%pop_beta(1:nb)
    out_iqa%populations(1:nb)        = res1e%populations(1:nb)
    out_iqa%kinetic_tau(1:nb)        = res1e%kinetic_tau(1:nb)
    out_iqa%kinetic_lap(1:nb)        = res1e%kinetic_lap(1:nb)
    out_iqa%v_en(1:nb, 1:natom)      = res1e%v_en(1:nb, 1:natom)
    out_iqa%dipoles(:, 1:nb)         = res1e%dipoles(:, 1:nb)
    out_iqa%j_matrix(1:nb, 1:nb)     = j_mat(1:nb, 1:nb)
    out_iqa%x_matrix(1:nb, 1:nb)     = x_mat(1:nb, 1:nb)
    out_iqa%loc_idx(1:nb)            = loc_idx(1:nb)
    out_iqa%deloc_matrix(1:nb, 1:nb) = deloc_mat(1:nb, 1:nb)

    ! Nuclear repulsion matrix V_nn(K, L)
    out_iqa%v_nn = 0.0_dp
    out_iqa%total_v_nn = 0.0_dp
    do k = 1_i32, natom
      do l = k + 1_i32, natom
        r_kl = sqrt(sum((nuc_coords(:, k) - nuc_coords(:, l))**2))
        if (r_kl > 0.0_dp) then
          out_iqa%v_nn(k, l) = nuc_charges(k) * nuc_charges(l) / r_kl
          out_iqa%v_nn(l, k) = out_iqa%v_nn(k, l)
          out_iqa%total_v_nn = out_iqa%total_v_nn + out_iqa%v_nn(k, l)
        end if
      end do
    end do

    ! Component totals (always exact regardless of nuclear ownership policy)
    out_iqa%total_electrons      = res1e%total_electrons
    out_iqa%unassigned_electrons = res1e%unassigned_electrons
    out_iqa%tail_electrons       = res1e%tail_electrons
    out_iqa%total_kinetic_tau    = res1e%total_kinetic_tau
    out_iqa%total_kinetic_lap    = res1e%total_kinetic_lap
    out_iqa%total_v_en           = res1e%total_v_en
    out_iqa%total_e_hartree      = 0.5_dp * sum(j_mat(1:nb, 1:nb))
    out_iqa%total_e_exchange     = 0.5_dp * sum(x_mat(1:nb, 1:nb))
    out_iqa%total_e_components   = out_iqa%total_kinetic_tau + out_iqa%total_v_en + &
                                   out_iqa%total_e_hartree + out_iqa%total_e_exchange + &
                                   out_iqa%total_v_nn

    out_iqa%nucleus_to_basin    = 0_i32
    out_iqa%all_nuclei_assigned = .false.
    out_iqa%e_self  = 0.0_dp
    out_iqa%v_cl    = 0.0_dp
    out_iqa%v_xc    = 0.0_dp
    out_iqa%e_inter = 0.0_dp

    use_groups = present(raw_basin_ids_in) .and. present(raw_to_group_in)
    nb_raw = 0_i32
    if (use_groups) nb_raw = size(raw_basin_ids_in, kind=i32)

    if (nuclear_policy == NUC_POLICY_BY_BASIN .and. nb > 0_i32) then
      out_iqa%all_nuclei_assigned = .true.
      do k = 1_i32, natom
        call classify_point(part, nuc_coords(:, k), bid_k, conf_k, st_k, err)
        if (.not. err%is_ok()) return
        slot_k = 0_i32
        if (st_k == CLASS_OK .and. bid_k > 0_i64) then
          if (use_groups) then
            raw_slot = find_slot(raw_basin_ids_in, nb_raw, bid_k)
            if (raw_slot > 0_i32) slot_k = raw_to_group_in(raw_slot)
          else
            slot_k = find_slot(out_iqa%basin_ids, nb, bid_k)
          end if
        end if
        ! Fallback for Gaussian-shifted QTAIM attractors: check nearest nuclear-tagged attractor
        if (slot_k == 0_i32 .and. allocated(part%basins)) then
          do a = 1_i32, part%nbasins
            if (part%basins(a)%is_nuclear .and. part%basins(a)%nucleus_idx == k) then
              if (use_groups) then
                raw_slot = find_slot(raw_basin_ids_in, nb_raw, part%basins(a)%id)
                if (raw_slot > 0_i32) slot_k = raw_to_group_in(raw_slot)
              else
                slot_k = find_slot(out_iqa%basin_ids, nb, part%basins(a)%id)
              end if
              exit
            end if
          end do
        end if
        out_iqa%nucleus_to_basin(k) = slot_k
        if (slot_k == 0_i32) out_iqa%all_nuclei_assigned = .false.
      end do

      if (out_iqa%all_nuclei_assigned) then
        ! Intra-basin self-energies E_self(A)
        do a = 1_i32, nb
          out_iqa%e_self(a) = out_iqa%kinetic_tau(a) + &
                              0.5_dp * out_iqa%j_matrix(a, a) + &
                              0.5_dp * out_iqa%x_matrix(a, a)
        end do
        do k = 1_i32, natom
          ba = out_iqa%nucleus_to_basin(k)
          out_iqa%e_self(ba) = out_iqa%e_self(ba) + out_iqa%v_en(ba, k)
          do l = k + 1_i32, natom
            bb = out_iqa%nucleus_to_basin(l)
            if (ba == bb) then
              ! Multiple nuclei inside one basin -> add their V_nn to self energy
              out_iqa%e_self(ba) = out_iqa%e_self(ba) + out_iqa%v_nn(k, l)
            else
              out_iqa%v_cl(ba, bb) = out_iqa%v_cl(ba, bb) + out_iqa%v_nn(k, l)
              out_iqa%v_cl(bb, ba) = out_iqa%v_cl(ba, bb)
            end if
          end do
        end do

        ! Inter-basin classical V_cl(A, B) and exchange V_xc(A, B) (unordered pair sums, A /= B)
        ! Symmetrize raw J and X off-diagonals so sum(E_self) + 0.5*sum(E_inter) == E_components
        ! to machine precision even under finite FMM asymmetry.
        do a = 1_i32, nb
          do b = a + 1_i32, nb
            out_iqa%v_cl(a, b) = out_iqa%v_cl(a, b) + &
                                 0.5_dp * (out_iqa%j_matrix(a, b) + out_iqa%j_matrix(b, a))
            do k = 1_i32, natom
              if (out_iqa%nucleus_to_basin(k) == b) then
                out_iqa%v_cl(a, b) = out_iqa%v_cl(a, b) + out_iqa%v_en(a, k)
              else if (out_iqa%nucleus_to_basin(k) == a) then
                out_iqa%v_cl(a, b) = out_iqa%v_cl(a, b) + out_iqa%v_en(b, k)
              end if
            end do
            out_iqa%v_cl(b, a)    = out_iqa%v_cl(a, b)
            out_iqa%v_xc(a, b)    = 0.5_dp * (out_iqa%x_matrix(a, b) + out_iqa%x_matrix(b, a))
            out_iqa%v_xc(b, a)    = out_iqa%v_xc(a, b)
            out_iqa%e_inter(a, b) = out_iqa%v_cl(a, b) + out_iqa%v_xc(a, b)
            out_iqa%e_inter(b, a) = out_iqa%e_inter(a, b)
          end do
        end do

        out_iqa%total_e_assembled = sum(out_iqa%e_self(1:nb)) + 0.5_dp * sum(out_iqa%e_inter(1:nb, 1:nb))
        out_iqa%assembly_residual = abs(out_iqa%total_e_assembled - out_iqa%total_e_components)
      end if
    end if

    call err%clear()
  end subroutine assemble_hf_iqa

  subroutine assemble_dft_iqa(res1e, part, natom, nuc_charges, nuc_coords, &
                              j_mat, x_ks, dft_xc, loc_idx, deloc_mat, nuclear_policy, out_iqa, err, &
                              raw_basin_ids_in, raw_to_group_in)
    type(one_electron_results_t), intent(in)  :: res1e
    type(partition_t),            intent(in)  :: part
    integer(i32),                 intent(in)  :: natom, nuclear_policy
    real(dp),                     intent(in)  :: nuc_charges(natom), nuc_coords(3, natom)
    real(dp),                     intent(in)  :: j_mat(:,:), x_ks(:,:), loc_idx(:), deloc_mat(:,:)
    type(dft_iqa_xc_t),           intent(in)  :: dft_xc
    type(iqa_results_t),          intent(out) :: out_iqa
    type(error_t),                intent(inout) :: err
    integer(i64),                 intent(in), optional :: raw_basin_ids_in(:)
    integer(i32),                 intent(in), optional :: raw_to_group_in(:)

    integer(i32) :: nb, a, b, k, l, ba, bb

    ! First assemble 1e + classical Coulomb + nuclear mapping via HF helper
    call assemble_hf_iqa(res1e, part, natom, nuc_charges, nuc_coords, &
                         j_mat, x_ks, loc_idx, deloc_mat, nuclear_policy, out_iqa, err, &
                         raw_basin_ids_in=raw_basin_ids_in, raw_to_group_in=raw_to_group_in)
    if (.not. err%is_ok()) return

    nb = out_iqa%nbasins
    out_iqa%is_dft             = .true.
    out_iqa%total_exc_semi     = dft_xc%total_exc_semi
    out_iqa%total_exc_dft      = dft_xc%total_exc_dft
    out_iqa%hyb_exx_frac       = dft_xc%hyb_exx_frac
    out_iqa%dft_additivity_res = dft_xc%additivity_residual
    out_iqa%n_guarded_basins   = dft_xc%n_guarded_basins
    out_iqa%partition_method   = dft_xc%partition_method
    out_iqa%domain_status      = dft_xc%domain_status

    allocate(out_iqa%exc_semi_basin(max(1_i32, nb)), &
             out_iqa%lambda_scale(max(1_i32, nb)), &
             out_iqa%vxc_intra(max(1_i32, nb)))
    out_iqa%exc_semi_basin(1:nb) = dft_xc%exc_semi_basin(1:nb)
    out_iqa%lambda_scale(1:nb)   = dft_xc%lambda_scale(1:nb)
    out_iqa%vxc_intra(1:nb)      = dft_xc%vxc_intra(1:nb)

    ! Component total uses DFT E_xc (not raw KS HF exchange)
    out_iqa%total_e_components = out_iqa%total_kinetic_tau + out_iqa%total_v_en + &
                                 out_iqa%total_e_hartree + out_iqa%total_exc_dft + &
                                 out_iqa%total_v_nn

    ! Populate scaled Pendás 2016 inter-basin V_xc(A,B) even when nuclei are separate
    out_iqa%v_xc(1:nb, 1:nb) = dft_xc%vxc_inter(1:nb, 1:nb)

    if (out_iqa%all_nuclei_assigned) then
      ! Replace 0.5*X_AA with scaled V_xc(A,A) in E_self(A)
      do a = 1_i32, nb
        out_iqa%e_self(a) = out_iqa%kinetic_tau(a) + &
                            0.5_dp * out_iqa%j_matrix(a, a) + &
                            dft_xc%vxc_intra(a)
      end do
      do k = 1_i32, natom
        ba = out_iqa%nucleus_to_basin(k)
        out_iqa%e_self(ba) = out_iqa%e_self(ba) + out_iqa%v_en(ba, k)
        do l = k + 1_i32, natom
          bb = out_iqa%nucleus_to_basin(l)
          if (ba == bb) out_iqa%e_self(ba) = out_iqa%e_self(ba) + out_iqa%v_nn(k, l)
        end do
      end do

      do a = 1_i32, nb
        do b = a + 1_i32, nb
          out_iqa%e_inter(a, b) = out_iqa%v_cl(a, b) + out_iqa%v_xc(a, b)
          out_iqa%e_inter(b, a) = out_iqa%e_inter(a, b)
        end do
      end do

      out_iqa%total_e_assembled = sum(out_iqa%e_self(1:nb)) + 0.5_dp * sum(out_iqa%e_inter(1:nb, 1:nb))
      out_iqa%assembly_residual = abs(out_iqa%total_e_assembled - out_iqa%total_e_components)
    end if

    call err%clear()
  end subroutine assemble_dft_iqa

  ! Assemble correlated 2-RDM IQA given raw classical J_AB and correlated XC pair matrix W_xc(A,B).
  ! Raw ordered full pair matrix W_AB = J_AB + W_xc(A,B); E_ee = 0.5 * sum_{A,B} W_AB.
  subroutine assemble_rdm2_iqa(res1e, part, natom, nuc_charges, nuc_coords, &
                               j_mat, w_xc, nuclear_policy, out_iqa, err, &
                               raw_basin_ids_in, raw_to_group_in)
    type(one_electron_results_t), intent(in)  :: res1e
    type(partition_t),            intent(in)  :: part
    integer(i32),                 intent(in)  :: natom, nuclear_policy
    real(dp),                     intent(in)  :: nuc_charges(natom), nuc_coords(3, natom)
    real(dp),                     intent(in)  :: j_mat(:,:), w_xc(:,:)
    type(iqa_results_t),          intent(out) :: out_iqa
    type(error_t),                intent(inout) :: err
    integer(i64),                 intent(in), optional :: raw_basin_ids_in(:)
    integer(i32),                 intent(in), optional :: raw_to_group_in(:)

    real(dp), allocatable :: zero_loc(:), zero_deloc(:,:)
    integer(i32) :: nb

    nb = res1e%nbasins
    allocate(zero_loc(max(1_i32, nb)), zero_deloc(max(1_i32, nb), max(1_i32, nb)))
    zero_loc = 0.0_dp; zero_deloc = 0.0_dp

    ! Exact algebraic identity: assemble_hf_iqa with x_mat = w_xc produces:
    !   E_self(A) = T_A + sum_{K in A} V_en(A,K) + 0.5*J_AA + 0.5*W_xc(A,A)
    !   V_xc(A,B) = W_xc(A,B)  (A /= B)
    !   E_total   = T + V_en + 0.5*sum(J) + 0.5*sum(W_xc) + V_nn = T + V_en + E_ee + V_nn
    call assemble_hf_iqa(res1e, part, natom, nuc_charges, nuc_coords, &
                         j_mat, w_xc, zero_loc, zero_deloc, nuclear_policy, out_iqa, err, &
                         raw_basin_ids_in=raw_basin_ids_in, raw_to_group_in=raw_to_group_in)
    deallocate(zero_loc, zero_deloc)
    if (.not. err%is_ok()) return

    out_iqa%partition_method = "Correlated2RDM"
    out_iqa%domain_status    = "exact_2rdm"
    call err%clear()
  end subroutine assemble_rdm2_iqa

end module librsbint_assembly
