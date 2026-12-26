# CheckMPIFortran.cmake - Safely probe whether Fortran MPI dev modules exist
# Supports GNU/OpenMPI, MPICH, Intel MPI (mpiifx/mpiifort), and Cray (ftn).
# Prevents CMake FindMPI from aborting on incomplete MPI installations missing mpi.mod.

set(LIBRSBINT_MPI_FORTRAN_USABLE FALSE)

set(_mpi_probe_dir "${CMAKE_BINARY_DIR}/CMakeFiles/mpi_probe")
file(MAKE_DIRECTORY "${_mpi_probe_dir}")
file(WRITE "${_mpi_probe_dir}/probe.f90"
  "program probe\n  use mpi\n  implicit none\n  integer :: ierr\n  call MPI_Init(ierr)\n  call MPI_Finalize(ierr)\nend program probe\n"
)

# 1. Probe CMAKE_Fortran_COMPILER directly first (handles ftn, mpiifx, mpifort as FC)
if(CMAKE_Fortran_COMPILER)
  execute_process(
    COMMAND "${CMAKE_Fortran_COMPILER}" "${_mpi_probe_dir}/probe.f90" -o "${_mpi_probe_dir}/probe_fc"
    RESULT_VARIABLE _fc_mpi_rc
    OUTPUT_QUIET
    ERROR_QUIET
  )
  if(_fc_mpi_rc EQUAL 0)
    set(LIBRSBINT_MPI_FORTRAN_USABLE TRUE)
  endif()
endif()

# 2. Otherwise probe MPI_Fortran_COMPILER or standard HPC MPI Fortran wrappers
if(NOT LIBRSBINT_MPI_FORTRAN_USABLE)
  set(_mpi_candidates "")
  if(MPI_Fortran_COMPILER)
    list(APPEND _mpi_candidates "${MPI_Fortran_COMPILER}")
  endif()
  if(CMAKE_Fortran_COMPILER_ID MATCHES "Intel")
    find_program(_MPI_WRAPPER_EXE NAMES mpiifx mpiifort mpifort mpif90 ftn)
  else()
    find_program(_MPI_WRAPPER_EXE NAMES mpifort mpif90 ftn mpiifx mpiifort)
  endif()
  if(_MPI_WRAPPER_EXE)
    list(APPEND _mpi_candidates "${_MPI_WRAPPER_EXE}")
  endif()

  foreach(_cand IN LISTS _mpi_candidates)
    execute_process(
      COMMAND "${_cand}" "${_mpi_probe_dir}/probe.f90" -o "${_mpi_probe_dir}/probe_wrap"
      RESULT_VARIABLE _wrap_rc
      OUTPUT_QUIET
      ERROR_QUIET
    )
    if(_wrap_rc EQUAL 0)
      set(LIBRSBINT_MPI_FORTRAN_USABLE TRUE)
      if(NOT MPI_Fortran_COMPILER)
        set(MPI_Fortran_COMPILER "${_cand}" CACHE FILEPATH "MPI Fortran wrapper")
      endif()
      break()
    endif()
  endforeach()

  if(NOT LIBRSBINT_MPI_FORTRAN_USABLE AND _MPI_WRAPPER_EXE)
    message(STATUS "MPI compiler wrapper found (${_MPI_WRAPPER_EXE}), but Fortran MPI module (mpi.mod) is unavailable; disabling MPI.")
  endif()
endif()
