module librsbint_molsymm_adapter
  use, intrinsic :: iso_c_binding
  use librsbint_build_info, only: LIBRSBINT_HAS_MOLSYMM
  use librsbint_constants,  only: ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM
  use librsbint_errors,     only: error_t, LIBRSBINT_ERR_INTERNAL, LIBRSBINT_ERR_INVALID_ARG, &
                                  LIBRSBINT_ERR_NOT_BUILT
  use librsbint_kinds,      only: dp, i32
  implicit none
  private

  type, public :: molsymm_info_t
    character(len=32)         :: point_group     = "C1"
    integer(i32)              :: order           = 1_i32
    integer(i32)              :: symmetry_number = 1_i32
    integer(i32)              :: n_ops           = 0_i32
    integer(i32)              :: n_subgroups     = 0_i32
    integer(i32)              :: n_atom_orbits   = 0_i32
    real(dp),     allocatable :: ops_frame(:,:,:)  ! (3, 3, n_ops) analysis/Cotton frame
    integer(i32), allocatable :: atom_rep(:)       ! (n_atom_orbits), 1-based atom indices
    logical,      allocatable :: atom_is_rep(:)    ! (natom)
  end type molsymm_info_t

#ifdef HAVE_MOLSYMM
  interface
    function c_molsymm_last_error() bind(C, name="molsymm_last_error") result(p)
      import :: c_ptr
      type(c_ptr) :: p
    end function c_molsymm_last_error

    function c_molsymm_analyze(z, xyz, n, primary_tol, out_a) bind(C, name="molsymm_analyze") result(rc)
      import :: c_double, c_int, c_ptr
      integer(c_int), intent(in)  :: z(*)
      real(c_double), intent(in)  :: xyz(*)
      integer(c_int), value       :: n
      real(c_double), value       :: primary_tol
      type(c_ptr),    intent(out) :: out_a
      integer(c_int) :: rc
    end function c_molsymm_analyze

    subroutine c_molsymm_free(a) bind(C, name="molsymm_free")
      import :: c_ptr
      type(c_ptr), value :: a
    end subroutine c_molsymm_free

    function c_molsymm_point_group(a, buf, buflen) bind(C, name="molsymm_point_group") result(rc)
      import :: c_char, c_int, c_ptr
      type(c_ptr),            value       :: a
      character(kind=c_char), intent(out) :: buf(*)
      integer(c_int),         value       :: buflen
      integer(c_int) :: rc
    end function c_molsymm_point_group

    function c_molsymm_symmetry_number(a, out_s) bind(C, name="molsymm_symmetry_number") result(rc)
      import :: c_int, c_ptr
      type(c_ptr),    value       :: a
      integer(c_int), intent(out) :: out_s
      integer(c_int) :: rc
    end function c_molsymm_symmetry_number

    function c_molsymm_order(a, out_o) bind(C, name="molsymm_order") result(rc)
      import :: c_int, c_ptr
      type(c_ptr),    value       :: a
      integer(c_int), intent(out) :: out_o
      integer(c_int) :: rc
    end function c_molsymm_order

    function c_molsymm_n_operations(a, out_n) bind(C, name="molsymm_n_operations") result(rc)
      import :: c_int, c_ptr
      type(c_ptr),    value       :: a
      integer(c_int), intent(out) :: out_n
      integer(c_int) :: rc
    end function c_molsymm_n_operations

    function c_molsymm_operation_matrix(a, idx, mat9) bind(C, name="molsymm_operation_matrix") result(rc)
      import :: c_double, c_int, c_ptr
      type(c_ptr),    value       :: a
      integer(c_int), value       :: idx
      real(c_double), intent(out) :: mat9(9)
      integer(c_int) :: rc
    end function c_molsymm_operation_matrix

    function c_molsymm_n_subgroups(a, out_n) bind(C, name="molsymm_n_subgroups") result(rc)
      import :: c_int, c_ptr
      type(c_ptr),    value       :: a
      integer(c_int), intent(out) :: out_n
      integer(c_int) :: rc
    end function c_molsymm_n_subgroups

    function c_molsymm_select_subgroup(a, name) bind(C, name="molsymm_select_subgroup") result(rc)
      import :: c_char, c_int, c_ptr
      type(c_ptr),            value      :: a
      character(kind=c_char), intent(in) :: name(*)
      integer(c_int) :: rc
    end function c_molsymm_select_subgroup

    function c_molsymm_symmetrize(a, rmsd, xyz_out) bind(C, name="molsymm_symmetrize") result(rc)
      import :: c_double, c_int, c_ptr
      type(c_ptr),    value       :: a
      real(c_double), intent(out) :: rmsd
      real(c_double), intent(out) :: xyz_out(*)
      integer(c_int) :: rc
    end function c_molsymm_symmetrize

    function c_molsymm_symmetrize_data(z, xyz, n, pg, primary_tol, forces, hessian, &
        rmsd, xyz_out, forces_out, hessian_out) bind(C, name="molsymm_symmetrize_data") result(rc)
      import :: c_char, c_double, c_int, c_ptr
      integer(c_int),         intent(in)  :: z(*)
      real(c_double),         intent(in)  :: xyz(*)
      integer(c_int),         value       :: n
      character(kind=c_char), intent(in)  :: pg(*)
      real(c_double),         value       :: primary_tol
      type(c_ptr),            value       :: forces
      type(c_ptr),            value       :: hessian
      real(c_double),         intent(out) :: rmsd
      real(c_double),         intent(out) :: xyz_out(*)
      type(c_ptr),            value       :: forces_out
      type(c_ptr),            value       :: hessian_out
      integer(c_int) :: rc
    end function c_molsymm_symmetrize_data

    function c_molsymm_make_fragmentation(a, out_f) bind(C, name="molsymm_make_fragmentation") result(rc)
      import :: c_int, c_ptr
      type(c_ptr), value       :: a
      type(c_ptr), intent(out) :: out_f
      integer(c_int) :: rc
    end function c_molsymm_make_fragmentation

    subroutine c_molsymm_free_fragmentation(f) bind(C, name="molsymm_free_fragmentation")
      import :: c_ptr
      type(c_ptr), value :: f
    end subroutine c_molsymm_free_fragmentation

    function c_molsymm_n_representatives(f, out_n) bind(C, name="molsymm_n_representatives") result(rc)
      import :: c_int, c_ptr
      type(c_ptr),    value       :: f
      integer(c_int), intent(out) :: out_n
      integer(c_int) :: rc
    end function c_molsymm_n_representatives

    function c_molsymm_representative_atom(f, idx, atom) bind(C, name="molsymm_representative_atom") result(rc)
      import :: c_int, c_ptr
      type(c_ptr),    value       :: f
      integer(c_int), value       :: idx
      integer(c_int), intent(out) :: atom
      integer(c_int) :: rc
    end function c_molsymm_representative_atom

    function c_molsymm_fragment_mask(f, mask_out) bind(C, name="molsymm_fragment_mask") result(rc)
      import :: c_int, c_ptr, c_signed_char
      type(c_ptr),            value       :: f
      integer(c_signed_char), intent(out) :: mask_out(*)
      integer(c_int) :: rc
    end function c_molsymm_fragment_mask
  end interface
#endif

  public :: molsymm_analyze_system, molsymm_info_clear, molsymm_is_available
  public :: molsymm_symmetrize_system

contains

  pure logical function molsymm_is_available() result(avail)
    avail = LIBRSBINT_HAS_MOLSYMM
  end function molsymm_is_available

  subroutine molsymm_info_clear(info)
    type(molsymm_info_t), intent(inout) :: info

    info%point_group     = "C1"
    info%order           = 1_i32
    info%symmetry_number = 1_i32
    info%n_ops           = 0_i32
    info%n_subgroups     = 0_i32
    info%n_atom_orbits   = 0_i32
    if (allocated(info%ops_frame))   deallocate(info%ops_frame)
    if (allocated(info%atom_rep))    deallocate(info%atom_rep)
    if (allocated(info%atom_is_rep)) deallocate(info%atom_is_rep)
  end subroutine molsymm_info_clear

#ifdef HAVE_MOLSYMM
  subroutine copy_c_buf(buf, buflen, out_str)
    character(kind=c_char), intent(in)  :: buf(*)
    integer(i32),           intent(in)  :: buflen
    character(len=*),       intent(out) :: out_str
    integer(i32) :: i, nmax

    out_str = ""
    nmax = min(buflen, int(len(out_str), i32))
    do i = 1_i32, nmax
      if (buf(i) == c_null_char) exit
      out_str(i:i) = buf(i)
    end do
  end subroutine copy_c_buf

  subroutine to_c_string(fstr, cbuf)
    character(len=*),                    intent(in)  :: fstr
    character(kind=c_char), allocatable, intent(out) :: cbuf(:)
    integer(i32) :: i, n

    n = int(len_trim(fstr), i32)
    allocate(cbuf(n + 1_i32))
    do i = 1_i32, n
      cbuf(i) = fstr(i:i)
    end do
    cbuf(n + 1_i32) = c_null_char
  end subroutine to_c_string

  subroutine pack_angstrom_coords(natom, atomic_numbers, coords_bohr, z_c, xyz_c)
    integer(i32),                intent(in)  :: natom
    integer(i32),                intent(in)  :: atomic_numbers(natom)
    real(dp),                    intent(in)  :: coords_bohr(3, natom)
    integer(c_int), allocatable, intent(out) :: z_c(:)
    real(c_double), allocatable, intent(out) :: xyz_c(:)
    integer(i32) :: i

    allocate(z_c(natom), xyz_c(3_i32 * natom))
    do i = 1_i32, natom
      z_c(i) = int(atomic_numbers(i), c_int)
      xyz_c(3_i32 * (i - 1_i32) + 1_i32) = real(coords_bohr(1, i) * BOHR_TO_ANGSTROM, c_double)
      xyz_c(3_i32 * (i - 1_i32) + 2_i32) = real(coords_bohr(2, i) * BOHR_TO_ANGSTROM, c_double)
      xyz_c(3_i32 * (i - 1_i32) + 3_i32) = real(coords_bohr(3, i) * BOHR_TO_ANGSTROM, c_double)
    end do
  end subroutine pack_angstrom_coords

  subroutine fetch_molsymm_error(prefix, err)
    character(len=*), intent(in)    :: prefix
    type(error_t),    intent(inout) :: err
    type(c_ptr) :: p
    character(kind=c_char), pointer :: fp(:)
    character(len=200) :: msg
    integer(i32) :: i

    msg = ""
    p = c_molsymm_last_error()
    if (c_associated(p)) then
      call c_f_pointer(p, fp, [200])
      do i = 1_i32, 200_i32
        if (fp(i) == c_null_char) exit
        msg(i:i) = fp(i)
      end do
    end if
    if (len_trim(msg) > 0) then
      call err%set(LIBRSBINT_ERR_INTERNAL, trim(prefix) // ": " // trim(msg))
    else
      call err%set(LIBRSBINT_ERR_INTERNAL, trim(prefix))
    end if
  end subroutine fetch_molsymm_error

  subroutine load_fragmentation(a_ptr, natom, info)
    type(c_ptr),          intent(in)    :: a_ptr
    integer(i32),         intent(in)    :: natom
    type(molsymm_info_t), intent(inout) :: info
    type(c_ptr) :: f_ptr
    integer(c_int) :: rc, nrep_c, atom_c
    integer(c_signed_char), allocatable :: mask_c(:)
    integer(i32) :: i, k
    logical :: loaded

    allocate(info%atom_is_rep(natom))
    info%atom_is_rep = .true.
    loaded = .false.

    if (info%order > 0_i32) then
      f_ptr = c_null_ptr
      rc = c_molsymm_make_fragmentation(a_ptr, f_ptr)
      if (rc == 0_c_int .and. c_associated(f_ptr)) then
        rc = c_molsymm_n_representatives(f_ptr, nrep_c)
        if (rc == 0_c_int .and. nrep_c > 0_c_int) then
          info%n_atom_orbits = int(nrep_c, i32)
          allocate(info%atom_rep(info%n_atom_orbits))
          do k = 1_i32, info%n_atom_orbits
            rc = c_molsymm_representative_atom(f_ptr, int(k - 1_i32, c_int), atom_c)
            info%atom_rep(k) = int(atom_c, i32) + 1_i32
          end do
          allocate(mask_c(natom))
          if (c_molsymm_fragment_mask(f_ptr, mask_c) == 0_c_int) then
            do i = 1_i32, natom
              info%atom_is_rep(i) = (mask_c(i) /= 0_c_signed_char)
            end do
          end if
          deallocate(mask_c)
          loaded = .true.
        end if
        call c_molsymm_free_fragmentation(f_ptr)
      end if
    end if

    if (.not. loaded) then
      info%n_atom_orbits = natom
      allocate(info%atom_rep(natom))
      do i = 1_i32, natom
        info%atom_rep(i) = i
      end do
    end if
  end subroutine load_fragmentation

  subroutine load_operations(a_ptr, info, err)
    type(c_ptr),          intent(in)    :: a_ptr
    type(molsymm_info_t), intent(inout) :: info
    type(error_t),        intent(inout) :: err
    real(c_double) :: mat9(9)
    integer(c_int) :: rc
    integer(i32) :: k, r, c

    if (info%n_ops <= 0_i32) return
    allocate(info%ops_frame(3, 3, info%n_ops))
    do k = 1_i32, info%n_ops
      rc = c_molsymm_operation_matrix(a_ptr, int(k - 1_i32, c_int), mat9)
      if (rc /= 0_c_int) then
        call fetch_molsymm_error("molsymm_operation_matrix failed", err)
        return
      end if
      do r = 1_i32, 3_i32
        do c = 1_i32, 3_i32
          info%ops_frame(r, c, k) = real(mat9(3_i32 * (r - 1_i32) + c), dp)
        end do
      end do
    end do
  end subroutine load_operations
#endif

  subroutine molsymm_analyze_system(natom, atomic_numbers, coords_bohr, tol_bohr, info, err, subgroup)
    integer(i32),         intent(in)    :: natom
    integer(i32),         intent(in)    :: atomic_numbers(natom)
    real(dp),             intent(in)    :: coords_bohr(3, natom)
    real(dp),             intent(in)    :: tol_bohr
    type(molsymm_info_t), intent(out)   :: info
    type(error_t),        intent(inout) :: err
    character(len=*),     intent(in), optional :: subgroup

#ifdef HAVE_MOLSYMM
    type(c_ptr) :: a_ptr
    integer(c_int), allocatable :: z_c(:)
    real(c_double), allocatable :: xyz_c(:)
    character(kind=c_char), allocatable :: sg_c(:)
    character(kind=c_char) :: pg_buf(64)
    integer(c_int) :: rc, ord_c, sig_c, nops_c, nsub_c

    call molsymm_info_clear(info)
    if (natom <= 0_i32 .or. tol_bohr <= 0.0_dp) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "natom and tol_bohr must be positive in molsymm_analyze_system")
      return
    end if

    call pack_angstrom_coords(natom, atomic_numbers, coords_bohr, z_c, xyz_c)
    a_ptr = c_null_ptr
    rc = c_molsymm_analyze(z_c, xyz_c, int(natom, c_int), real(tol_bohr * BOHR_TO_ANGSTROM, c_double), a_ptr)
    deallocate(z_c, xyz_c)
    if (rc /= 0_c_int .or. .not. c_associated(a_ptr)) then
      call fetch_molsymm_error("molsymm_analyze failed", err)
      return
    end if

    call err%clear()
    if (present(subgroup)) then
      if (len_trim(subgroup) > 0) then
        call to_c_string(subgroup, sg_c)
        rc = c_molsymm_select_subgroup(a_ptr, sg_c)
        deallocate(sg_c)
        if (rc /= 0_c_int) call fetch_molsymm_error("molsymm_select_subgroup failed", err)
      end if
    end if

    pg_buf = c_null_char
    if (err%is_ok()) then
      rc = c_molsymm_point_group(a_ptr, pg_buf, 64_c_int)
      if (rc == 0_c_int) rc = c_molsymm_order(a_ptr, ord_c)
      if (rc == 0_c_int) rc = c_molsymm_symmetry_number(a_ptr, sig_c)
      if (rc == 0_c_int) rc = c_molsymm_n_operations(a_ptr, nops_c)
      if (rc /= 0_c_int) then
        call fetch_molsymm_error("molsymm query failed", err)
      else
        call copy_c_buf(pg_buf, 64_i32, info%point_group)
        info%order           = int(ord_c, i32)
        info%symmetry_number = int(sig_c, i32)
        info%n_ops           = int(nops_c, i32)
        if (c_molsymm_n_subgroups(a_ptr, nsub_c) == 0_c_int) info%n_subgroups = int(nsub_c, i32)
      end if
    end if

    if (err%is_ok()) call load_operations(a_ptr, info, err)
    if (err%is_ok()) call load_fragmentation(a_ptr, natom, info)
    call c_molsymm_free(a_ptr)
    if (.not. err%is_ok()) call molsymm_info_clear(info)
#else
    call molsymm_info_clear(info)
    call err%set(LIBRSBINT_ERR_NOT_BUILT, &
      "Native libmolsymm support not built; rebuild with MOLSYMM_ROOT or use Python librsbint.symmetry")
#endif
  end subroutine molsymm_analyze_system

  subroutine molsymm_symmetrize_system(natom, atomic_numbers, coords_bohr, tol_bohr, &
                                       coords_out_bohr, rmsd_bohr, err, point_group)
    integer(i32),     intent(in)    :: natom
    integer(i32),     intent(in)    :: atomic_numbers(natom)
    real(dp),         intent(in)    :: coords_bohr(3, natom)
    real(dp),         intent(in)    :: tol_bohr
    real(dp),         intent(out)   :: coords_out_bohr(3, natom)
    real(dp),         intent(out)   :: rmsd_bohr
    type(error_t),    intent(inout) :: err
    character(len=*), intent(in), optional :: point_group

#ifdef HAVE_MOLSYMM
    type(c_ptr) :: a_ptr
    integer(c_int), allocatable :: z_c(:)
    real(c_double), allocatable :: xyz_in(:), xyz_out(:)
    character(kind=c_char), allocatable :: pg_c(:)
    real(c_double) :: rmsd_c
    integer(c_int) :: rc
    integer(i32) :: i

    coords_out_bohr = coords_bohr
    rmsd_bohr = 0.0_dp
    if (natom <= 0_i32 .or. tol_bohr <= 0.0_dp) then
      call err%set(LIBRSBINT_ERR_INVALID_ARG, "natom and tol_bohr must be positive in molsymm_symmetrize_system")
      return
    end if

    call pack_angstrom_coords(natom, atomic_numbers, coords_bohr, z_c, xyz_in)
    allocate(xyz_out(3_i32 * natom))

    if (present(point_group)) then
      call to_c_string(trim(point_group), pg_c)
      rc = c_molsymm_symmetrize_data(z_c, xyz_in, int(natom, c_int), pg_c, &
                                     real(tol_bohr * BOHR_TO_ANGSTROM, c_double), &
                                     c_null_ptr, c_null_ptr, rmsd_c, xyz_out, &
                                     c_null_ptr, c_null_ptr)
      deallocate(pg_c)
    else
      a_ptr = c_null_ptr
      rc = c_molsymm_analyze(z_c, xyz_in, int(natom, c_int), &
                             real(tol_bohr * BOHR_TO_ANGSTROM, c_double), a_ptr)
      if (rc == 0_c_int .and. c_associated(a_ptr)) then
        rc = c_molsymm_symmetrize(a_ptr, rmsd_c, xyz_out)
        call c_molsymm_free(a_ptr)
      else
        rc = 1_c_int
      end if
    end if

    if (rc /= 0_c_int) then
      deallocate(z_c, xyz_in, xyz_out)
      call fetch_molsymm_error("molsymm symmetrization failed", err)
      return
    end if

    rmsd_bohr = real(rmsd_c, dp) * ANGSTROM_TO_BOHR
    do i = 1_i32, natom
      coords_out_bohr(1, i) = real(xyz_out(3_i32 * (i - 1_i32) + 1_i32), dp) * ANGSTROM_TO_BOHR
      coords_out_bohr(2, i) = real(xyz_out(3_i32 * (i - 1_i32) + 2_i32), dp) * ANGSTROM_TO_BOHR
      coords_out_bohr(3, i) = real(xyz_out(3_i32 * (i - 1_i32) + 3_i32), dp) * ANGSTROM_TO_BOHR
    end do

    deallocate(z_c, xyz_in, xyz_out)
    call err%clear()
#else
    coords_out_bohr = coords_bohr
    rmsd_bohr = 0.0_dp
    call err%set(LIBRSBINT_ERR_NOT_BUILT, "Native libmolsymm support not built")
#endif
  end subroutine molsymm_symmetrize_system

end module librsbint_molsymm_adapter
