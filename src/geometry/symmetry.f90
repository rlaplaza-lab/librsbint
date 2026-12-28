module librsbint_symmetry
  use librsbint_errors, only: error_t, LIBRSBINT_ERR_INVALID_ARG
  use librsbint_kinds,  only: dp, i32, i64
  implicit none
  private

  real(dp), parameter :: ORTHO_TOL = 1.0e-5_dp

  ! Pure group-action table populated from libmolsymm operations/permutations.
  ! Contains zero point-group detection logic; strictly consumes verified symmetry actions.
  type, public :: basin_symmetry_t
    logical      :: active   = .false.
    integer(i32) :: nb       = 0_i32
    integer(i32) :: natom    = 0_i32
    integer(i32) :: n_ops    = 0_i32
    integer(i32) :: n_orbits = 0_i32
    integer(i64), allocatable :: basin_ids(:)        ! (nb)
    integer(i32), allocatable :: rep_basins(:)       ! (n_orbits), 1-based basin slots
    logical,      allocatable :: is_rep_basin(:)     ! (nb)
    integer(i32), allocatable :: basin_orbit(:)      ! (nb) -> 1..n_orbits
    integer(i32), allocatable :: basin_perm(:,:)     ! (nb, n_ops): g(a)
    integer(i32), allocatable :: basin_inv_perm(:,:)  ! (nb, n_ops): g^{-1}(a)
    integer(i32), allocatable :: atom_perm(:,:)      ! (natom, n_ops): g(k)
    integer(i32), allocatable :: atom_inv_perm(:,:)  ! (natom, n_ops): g^{-1}(k)
    real(dp),     allocatable :: op_rot(:,:,:)       ! (3, 3, n_ops) input-frame R_g
    real(dp)                  :: origin_bohr(3) = 0.0_dp
  end type basin_symmetry_t

  public :: symmetry_build_cell_rep_mask, symmetry_clear, symmetry_expand_1e
  public :: symmetry_expand_basin_matrix, symmetry_expand_basin_vector
  public :: symmetry_init, symmetry_matches_basins

contains

  subroutine symmetry_clear(sym)
    type(basin_symmetry_t), intent(inout) :: sym

    sym%active      = .false.
    sym%nb          = 0_i32
    sym%natom       = 0_i32
    sym%n_ops       = 0_i32
    sym%n_orbits    = 0_i32
    sym%origin_bohr = 0.0_dp
    if (allocated(sym%basin_ids))      deallocate(sym%basin_ids)
    if (allocated(sym%rep_basins))     deallocate(sym%rep_basins)
    if (allocated(sym%is_rep_basin))   deallocate(sym%is_rep_basin)
    if (allocated(sym%basin_orbit))    deallocate(sym%basin_orbit)
    if (allocated(sym%basin_perm))     deallocate(sym%basin_perm)
    if (allocated(sym%basin_inv_perm)) deallocate(sym%basin_inv_perm)
    if (allocated(sym%atom_perm))      deallocate(sym%atom_perm)
    if (allocated(sym%atom_inv_perm))  deallocate(sym%atom_inv_perm)
    if (allocated(sym%op_rot))         deallocate(sym%op_rot)
  end subroutine symmetry_clear

  subroutine validate_bijection(n_items, perm_col, inv_col, label, err)
    integer(i32),     intent(in)    :: n_items
    integer(i32),     intent(in)    :: perm_col(n_items)
    integer(i32),     intent(out)   :: inv_col(n_items)
    character(len=*), intent(in)    :: label
    type(error_t),    intent(inout) :: err
    logical, allocatable :: seen(:)
    integer(i32) :: i, img

    allocate(seen(n_items))
    seen = .false.
    do i = 1_i32, n_items
      img = perm_col(i)
      if (img < 1_i32 .or. img > n_items) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, trim(label) // " permutation entry out of range")
        deallocate(seen)
        return
      end if
      if (seen(img)) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, trim(label) // " permutation is not a bijection")
        deallocate(seen)
        return
      end if
      seen(img)    = .true.
      inv_col(img) = i
    end do
    deallocate(seen)
  end subroutine validate_bijection

  subroutine build_orbits_and_check_closure(nb, n_ops, sym, err)
    integer(i32),           intent(in)    :: nb, n_ops
    type(basin_symmetry_t), intent(inout) :: sym
    type(error_t),          intent(inout) :: err
    integer(i32), allocatable :: queue(:), reps_tmp(:)
    integer(i32) :: a, b, g, img, orb, head, tail, cur, r_orb, cnt

    allocate(queue(nb), reps_tmp(nb))
    sym%basin_orbit  = 0_i32
    sym%is_rep_basin = .false.
    orb = 0_i32
    do a = 1_i32, nb
      if (sym%basin_orbit(a) > 0_i32) cycle
      orb = orb + 1_i32
      reps_tmp(orb)       = a
      sym%basin_orbit(a)  = orb
      sym%is_rep_basin(a) = .true.
      head = 1_i32
      tail = 1_i32
      queue(1) = a
      do while (head <= tail)
        cur = queue(head)
        head = head + 1_i32
        do g = 1_i32, n_ops
          img = sym%basin_perm(cur, g)
          if (sym%basin_orbit(img) == 0_i32) then
            sym%basin_orbit(img) = orb
            tail = tail + 1_i32
            queue(tail) = img
          end if
        end do
      end do
    end do

    allocate(sym%rep_basins(orb))
    sym%rep_basins = reps_tmp(1:orb)
    sym%n_orbits   = orb
    deallocate(queue, reps_tmp)

    do b = 1_i32, nb
      r_orb = sym%rep_basins(sym%basin_orbit(b))
      cnt = 0_i32
      do g = 1_i32, n_ops
        if (sym%basin_perm(r_orb, g) == b) cnt = cnt + 1_i32
      end do
      if (cnt == 0_i32) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Symmetry operation set is not closed under composition")
        return
      end if
    end do
  end subroutine build_orbits_and_check_closure

  subroutine symmetry_init(nb, natom, n_ops, basin_ids, basin_perm, atom_perm, &
                           op_rot, origin_bohr, sym, err)
    integer(i32),           intent(in)    :: nb, natom, n_ops
    integer(i64),           intent(in)    :: basin_ids(nb)
    integer(i32),           intent(in)    :: basin_perm(nb, n_ops)
    integer(i32),           intent(in)    :: atom_perm(max(1_i32, natom), n_ops)
    real(dp),               intent(in)    :: op_rot(3, 3, n_ops)
    real(dp),               intent(in)    :: origin_bohr(3)
    type(basin_symmetry_t), intent(inout) :: sym
    type(error_t),          intent(inout) :: err

    integer(i32) :: g
    real(dp) :: rtr(3, 3), eye(3, 3)

    call symmetry_clear(sym)
    if (nb <= 0_i32 .or. natom < 0_i32 .or. n_ops <= 0_i32) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "nb and n_ops must be positive in symmetry_init")
      return
    end if

    eye = 0.0_dp
    eye(1, 1) = 1.0_dp; eye(2, 2) = 1.0_dp; eye(3, 3) = 1.0_dp

    allocate(sym%basin_ids(nb), sym%basin_perm(nb, n_ops), sym%basin_inv_perm(nb, n_ops), &
             sym%atom_perm(max(1_i32, natom), n_ops), sym%atom_inv_perm(max(1_i32, natom), n_ops), &
             sym%op_rot(3, 3, n_ops), sym%basin_orbit(nb), sym%is_rep_basin(nb))

    sym%basin_ids     = basin_ids
    sym%basin_perm    = basin_perm
    sym%op_rot        = op_rot
    sym%origin_bohr   = origin_bohr
    sym%atom_perm     = 1_i32
    sym%atom_inv_perm = 1_i32
    call err%clear()

    do g = 1_i32, n_ops
      rtr = matmul(transpose(op_rot(:, :, g)), op_rot(:, :, g))
      if (maxval(abs(rtr - eye)) > ORTHO_TOL) then
        call err%set(LIBRSBINT_ERR_INVALID_ARG, "Symmetry operation matrix is not orthogonal")
        exit
      end if
      call validate_bijection(nb, basin_perm(:, g), sym%basin_inv_perm(:, g), "Basin", err)
      if (.not. err%is_ok()) exit
      if (natom > 0_i32) then
        sym%atom_perm(1:natom, g) = atom_perm(1:natom, g)
        call validate_bijection(natom, atom_perm(1:natom, g), sym%atom_inv_perm(1:natom, g), "Atom", err)
        if (.not. err%is_ok()) exit
      end if
    end do

    if (err%is_ok()) call build_orbits_and_check_closure(nb, n_ops, sym, err)
    if (.not. err%is_ok()) then
      call symmetry_clear(sym)
      return
    end if

    sym%nb     = nb
    sym%natom  = natom
    sym%n_ops  = n_ops
    sym%active = (n_ops > 1_i32)
  end subroutine symmetry_init

  pure logical function symmetry_matches_basins(sym, nb, basin_ids) result(ok)
    type(basin_symmetry_t), intent(in) :: sym
    integer(i32),           intent(in) :: nb
    integer(i64),           intent(in) :: basin_ids(:)

    ok = .false.
    if (.not. sym%active) return
    if (sym%nb /= nb .or. nb <= 0_i32) return
    if (size(basin_ids, kind=i32) < nb) return
    if (.not. allocated(sym%basin_ids)) return
    ok = all(sym%basin_ids(1:nb) == basin_ids(1:nb))
  end function symmetry_matches_basins

  ! Build a per-cell mask indicating whether each cell contains at least one point
  ! belonging to a basin with src_basin_mask(slot) == .true. (all .true. if absent).
  pure subroutine symmetry_build_cell_rep_mask(ncells, cell_offsets, slot_of_pt, nb, &
                                               cell_has_rep, src_basin_mask)
    integer(i32), intent(in)  :: ncells, nb
    integer(i64), intent(in)  :: cell_offsets(ncells + 1_i32)
    integer(i32), intent(in)  :: slot_of_pt(:)
    logical,      intent(out) :: cell_has_rep(ncells)
    logical,      intent(in), optional :: src_basin_mask(:)
    integer(i32) :: ic, sa
    integer(i64) :: p0, p1, q
    logical :: hit

    if (.not. present(src_basin_mask)) then
      cell_has_rep = .true.
      return
    end if

    do ic = 1_i32, ncells
      p0 = cell_offsets(ic)
      p1 = cell_offsets(ic + 1_i32) - 1_i64
      hit = .false.
      do q = p0, p1
        sa = slot_of_pt(q)
        if (sa > 0_i32 .and. sa <= nb) then
          if (src_basin_mask(sa)) then
            hit = .true.
            exit
          end if
        end if
      end do
      cell_has_rep(ic) = hit
    end do
  end subroutine symmetry_build_cell_rep_mask

  pure subroutine symmetry_expand_basin_vector(sym, vec)
    type(basin_symmetry_t), intent(in)    :: sym
    real(dp),               intent(inout) :: vec(:)
    real(dp), allocatable :: rep_vals(:)
    integer(i32) :: k, b

    if (.not. sym%active .or. sym%nb <= 0_i32) return
    allocate(rep_vals(sym%n_orbits))
    do k = 1_i32, sym%n_orbits
      rep_vals(k) = vec(sym%rep_basins(k))
    end do
    do b = 1_i32, sym%nb
      vec(b) = rep_vals(sym%basin_orbit(b))
    end do
    deallocate(rep_vals)
  end subroutine symmetry_expand_basin_vector

  ! Exact coset-averaged expansion of 1e basin observables from representative basins.
  pure subroutine symmetry_expand_1e(sym, pop_a, pop_b, k_tau, k_lap, dipoles, v_en)
    type(basin_symmetry_t), intent(in)    :: sym
    real(dp),               intent(inout) :: pop_a(:), pop_b(:), k_tau(:), k_lap(:)
    real(dp),               intent(inout) :: dipoles(:,:), v_en(:,:)

    real(dp), allocatable :: dip_rep(:,:), ven_rep(:,:), pop_rep(:)
    real(dp) :: d_acc(3)
    real(dp) :: v_acc, pop_r, inv_cnt
    integer(i32) :: k, b, r, orb, g, cnt, ia, nat

    if (.not. sym%active .or. sym%nb <= 0_i32) return

    nat = sym%natom
    allocate(dip_rep(3, sym%n_orbits), pop_rep(sym%n_orbits), ven_rep(sym%n_orbits, max(1_i32, nat)))

    call symmetry_expand_basin_vector(sym, pop_a)
    call symmetry_expand_basin_vector(sym, pop_b)
    call symmetry_expand_basin_vector(sym, k_tau)
    call symmetry_expand_basin_vector(sym, k_lap)

    do k = 1_i32, sym%n_orbits
      r = sym%rep_basins(k)
      pop_rep(k)    = pop_a(r) + pop_b(r)
      dip_rep(:, k) = dipoles(:, r)
      if (nat > 0_i32) ven_rep(k, 1:nat) = v_en(r, 1:nat)
    end do

    do b = 1_i32, sym%nb
      orb   = sym%basin_orbit(b)
      r     = sym%rep_basins(orb)
      pop_r = pop_rep(orb)
      d_acc = 0.0_dp
      cnt   = 0_i32
      do g = 1_i32, sym%n_ops
        if (sym%basin_perm(r, g) == b) then
          cnt   = cnt + 1_i32
          d_acc = d_acc + pop_r * sym%origin_bohr + &
                  matmul(sym%op_rot(:, :, g), dip_rep(:, orb) - pop_r * sym%origin_bohr)
        end if
      end do
      if (cnt > 0_i32) then
        inv_cnt = 1.0_dp / real(cnt, dp)
        dipoles(:, b) = d_acc * inv_cnt
        do ia = 1_i32, nat
          v_acc = 0.0_dp
          do g = 1_i32, sym%n_ops
            if (sym%basin_perm(r, g) == b) v_acc = v_acc + ven_rep(orb, sym%atom_inv_perm(ia, g))
          end do
          v_en(b, ia) = v_acc * inv_cnt
        end do
      end if
    end do

    deallocate(dip_rep, pop_rep, ven_rep)
  end subroutine symmetry_expand_1e

  ! Exact symmetric coset-averaged expansion of a basin pair matrix M(nb, nb)
  ! computed strictly on representative columns mat(:, rep_basins(1:n_orbits)).
  pure subroutine symmetry_expand_basin_matrix(sym, mat)
    type(basin_symmetry_t), intent(in)    :: sym
    real(dp),               intent(inout) :: mat(:,:)

    real(dp), allocatable :: mat_rep(:,:)
    real(dp) :: sum_a, sum_b
    integer(i32) :: k, a, b, oa, ob, ra, rb, g, cnt_a, cnt_b

    if (.not. sym%active .or. sym%nb <= 0_i32) return

    allocate(mat_rep(sym%nb, sym%n_orbits))
    do k = 1_i32, sym%n_orbits
      mat_rep(1:sym%nb, k) = mat(1:sym%nb, sym%rep_basins(k))
    end do

    do b = 1_i32, sym%nb
      ob = sym%basin_orbit(b)
      rb = sym%rep_basins(ob)
      do a = 1_i32, b
        oa = sym%basin_orbit(a)
        ra = sym%rep_basins(oa)

        sum_b = 0.0_dp; cnt_b = 0_i32
        do g = 1_i32, sym%n_ops
          if (sym%basin_perm(rb, g) == b) then
            cnt_b = cnt_b + 1_i32
            sum_b = sum_b + mat_rep(sym%basin_inv_perm(a, g), ob)
          end if
        end do

        if (a == b) then
          mat(a, a) = sum_b / real(max(1_i32, cnt_b), dp)
        else
          sum_a = 0.0_dp; cnt_a = 0_i32
          do g = 1_i32, sym%n_ops
            if (sym%basin_perm(ra, g) == a) then
              cnt_a = cnt_a + 1_i32
              sum_a = sum_a + mat_rep(sym%basin_inv_perm(b, g), oa)
            end if
          end do
          mat(a, b) = 0.5_dp * (sum_b / real(max(1_i32, cnt_b), dp) + &
                                sum_a / real(max(1_i32, cnt_a), dp))
          mat(b, a) = mat(a, b)
        end if
      end do
    end do

    deallocate(mat_rep)
  end subroutine symmetry_expand_basin_matrix

end module librsbint_symmetry
