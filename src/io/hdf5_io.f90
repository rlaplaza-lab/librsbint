module librsbint_hdf5_io
  use librsbint_errors, only: error_t, LIBRSBINT_ERR_NOT_BUILT
  use librsbint_build_info, only: LIBRSBINT_HAS_HDF5
  implicit none
  private

  character(len=*), parameter, public :: HDF5_SCHEMA_VERSION = "0.1"

  public :: hdf5_fortran_available, hdf5_check_available

contains

  pure logical function hdf5_fortran_available()
    hdf5_fortran_available = LIBRSBINT_HAS_HDF5
  end function hdf5_fortran_available

  subroutine hdf5_check_available(err)
    type(error_t), intent(inout) :: err
    if (.not. LIBRSBINT_HAS_HDF5) then
      call err%set(LIBRSBINT_ERR_NOT_BUILT, &
        "Native Fortran HDF5 support not built; use Python h5py I/O or rebuild with HDF5 Fortran headers")
    else
      call err%clear()
    end if
  end subroutine hdf5_check_available

end module librsbint_hdf5_io
