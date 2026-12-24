# CheckMPIFortran.cmake - Safely probe whether Fortran MPI dev modules exist
# Prevents CMake FindMPI from aborting when openmpi-bin is installed without libopenmpi-dev.

set(LIBRSBINT_MPI_FORTRAN_USABLE FALSE)

find_program(_MPIF90_EXE NAMES mpif90 mpifort)
if(_MPIF90_EXE)
  set(_mpi_probe_dir "${CMAKE_BINARY_DIR}/CMakeFiles/mpi_probe")
  file(MAKE_DIRECTORY "${_mpi_probe_dir}")
  file(WRITE "${_mpi_probe_dir}/probe.f90"
    "program probe\n  use mpi\n  implicit none\n  integer :: ierr\n  call MPI_Init(ierr)\n  call MPI_Finalize(ierr)\nend program probe\n"
  )
  execute_process(
    COMMAND "${_MPIF90_EXE}" "${_mpi_probe_dir}/probe.f90" -o "${_mpi_probe_dir}/probe"
    RESULT_VARIABLE _mpi_probe_rc
    OUTPUT_QUIET
    ERROR_QUIET
  )
  if(_mpi_probe_rc EQUAL 0)
    set(LIBRSBINT_MPI_FORTRAN_USABLE TRUE)
  else()
    message(STATUS "MPI compiler wrapper found (${_MPIF90_EXE}), but Fortran MPI module (mpi.mod) is unavailable; disabling MPI.")
  endif()
endif()
