cmake_minimum_required(VERSION 3.20)
project(librsbint VERSION 0.1.0 LANGUAGES Fortran C)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# Build options
option(LIBRSBINT_ENABLE_OPENMP "Enable OpenMP shared-memory parallelism" ON)
option(LIBRSBINT_ENABLE_MPI "Enable MPI distributed-memory parallelism" ON)
option(LIBRSBINT_ENABLE_HDF5 "Enable native Fortran HDF5 I/O if found" ON)
option(LIBRSBINT_ENABLE_FMM3D "Enable FMM3D far-field Coulomb backend if found" ON)
option(LIBRSBINT_ENABLE_LIBXC "Enable Libxc DFT functional backend if found" ON)
option(LIBRSBINT_ENABLE_MOLSYMM "Enable libmolsymm native point-group symmetry backend if found" ON)
option(LIBRSBINT_REQUIRE_OPENMP "Fail configure if OpenMP is not found" OFF)
option(LIBRSBINT_REQUIRE_MPI "Fail configure if Fortran MPI is not found" OFF)
option(LIBRSBINT_REQUIRE_FMM3D "Fail configure if FMM3D is not found" OFF)
option(LIBRSBINT_REQUIRE_LIBXC "Fail configure if Libxc is not found" OFF)
option(LIBRSBINT_REQUIRE_MOLSYMM "Fail configure if libmolsymm is not found" OFF)
option(LIBRSBINT_MARCH_NATIVE "Opt-in architecture-specific flags in Release mode" OFF)
set(LIBRSBINT_PORTABLE_ARCH "" CACHE STRING "Optional portable -march target for Release wheel builds (e.g. x86-64-v2)")
option(LIBRSBINT_WARNINGS_AS_ERRORS "Treat Fortran compiler warnings as errors" OFF)
option(LIBRSBINT_BUILD_TESTS "Build Fortran/C unit and analytic tests" ON)

include(CompilerOptions)

# Keep Fortran .mod files private in the build tree
set(CMAKE_Fortran_MODULE_DIRECTORY "${CMAKE_BINARY_DIR}/mod")

# Required math libraries: BLAS and LAPACK
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

# Optional OpenMP
set(HAVE_OPENMP 0)
if(LIBRSBINT_ENABLE_OPENMP)
  find_package(OpenMP COMPONENTS Fortran C)
  if(OpenMP_Fortran_FOUND)
    set(HAVE_OPENMP 1)
  endif()
endif()

# Optional MPI (guarded against incomplete openmpi-bin installations missing mpi.mod)
set(HAVE_MPI 0)
if(LIBRSBINT_ENABLE_MPI)
  include(CheckMPIFortran)
  if(LIBRSBINT_MPI_FORTRAN_USABLE)
    find_package(MPI COMPONENTS Fortran OPTIONAL_COMPONENTS C)
    if(MPI_Fortran_FOUND)
      set(HAVE_MPI 1)
    endif()
  endif()
endif()

# Optional native HDF5 (Fortran)
set(HAVE_HDF5 0)
if(LIBRSBINT_ENABLE_HDF5)
  find_package(HDF5 COMPONENTS Fortran)
  if(HDF5_FOUND AND HDF5_Fortran_FOUND)
    set(HAVE_HDF5 1)
  endif()
endif()

# Optional FMM3D
set(HAVE_FMM3D 0)
if(LIBRSBINT_ENABLE_FMM3D)
  find_package(FMM3D)
  if(FMM3D_FOUND)
    set(HAVE_FMM3D 1)
  endif()
endif()

# Optional Libxc
set(HAVE_LIBXC 0)
if(LIBRSBINT_ENABLE_LIBXC)
  find_package(Libxc)
  if(Libxc_FOUND)
    set(HAVE_LIBXC 1)
  endif()
endif()

# Optional libmolsymm (native C/Fortran point-group symmetry)
set(HAVE_MOLSYMM 0)
if(LIBRSBINT_ENABLE_MOLSYMM)
  find_package(Molsymm)
  if(Molsymm_FOUND)
    set(HAVE_MOLSYMM 1)
  endif()
endif()

if(HAVE_OPENMP EQUAL 0 AND LIBRSBINT_REQUIRE_OPENMP)
  message(FATAL_ERROR "LIBRSBINT_REQUIRE_OPENMP=ON but Fortran OpenMP was not found.")
endif()
if(HAVE_MPI EQUAL 0 AND LIBRSBINT_REQUIRE_MPI)
  message(FATAL_ERROR "LIBRSBINT_REQUIRE_MPI=ON but Fortran MPI (mpi.mod) was not found.")
endif()
if(HAVE_FMM3D EQUAL 0 AND LIBRSBINT_REQUIRE_FMM3D)
  message(FATAL_ERROR "LIBRSBINT_REQUIRE_FMM3D=ON but FMM3D was not found. Set FMM3D_ROOT or run scripts/build_deps.sh.")
endif()
if(HAVE_LIBXC EQUAL 0 AND LIBRSBINT_REQUIRE_LIBXC)
  message(FATAL_ERROR "LIBRSBINT_REQUIRE_LIBXC=ON but Libxc was not found. Set LIBXC_ROOT or run scripts/build_deps.sh.")
endif()
if(HAVE_MOLSYMM EQUAL 0 AND LIBRSBINT_REQUIRE_MOLSYMM)
  message(FATAL_ERROR "LIBRSBINT_REQUIRE_MOLSYMM=ON but libmolsymm was not found. Set MOLSYMM_ROOT or run scripts/build_deps.sh.")
endif()

# Capture git hash if available
find_package(Git QUIET)
set(LIBRSBINT_GIT_HASH "unknown")
if(GIT_FOUND)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" rev-parse --short=12 HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE _git_hash
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(_git_hash)
    set(LIBRSBINT_GIT_HASH "${_git_hash}")
  endif()
endif()

set(_blas_names "")
foreach(_blas_lib IN LISTS BLAS_LIBRARIES)
  get_filename_component(_blas_name "${_blas_lib}" NAME)
  list(APPEND _blas_names "${_blas_name}")
endforeach()
list(REMOVE_DUPLICATES _blas_names)
string(JOIN "," LIBRSBINT_BLAS_BACKEND ${_blas_names})
string(LENGTH "${LIBRSBINT_BLAS_BACKEND}" _blas_len)
if(_blas_len GREATER 60)
  string(SUBSTRING "${LIBRSBINT_BLAS_BACKEND}" 0 60 LIBRSBINT_BLAS_BACKEND)
endif()

configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_info.f90.in"
  "${CMAKE_BINARY_DIR}/generated/build_info.f90"
  @ONLY
)

set(LIBRSBINT_SOURCES
  "${CMAKE_BINARY_DIR}/generated/build_info.f90"
  src/core/kinds.f90
  src/core/constants.f90
  src/core/errors.f90
  src/core/logging.f90
  src/core/config.f90
  src/core/omp_utils.f90
  src/core/mpi_context.f90
  src/core/timers.f90
  src/geometry/labels.f90
  src/core/utils.f90
  src/geometry/molsymm_adapter.f90
  src/geometry/symmetry.f90
  src/geometry/lattice.f90
  src/fields/periodic_grid.f90
  src/fields/basis.f90
  src/fields/gaussian_eval.f90
  src/fields/orbitals.f90
  src/fields/periodic_gto.f90
  src/fields/density.f90
  src/fields/elf.f90
  src/fields/field_api.f90
  src/geometry/cell.f90
  src/geometry/partition.f90
  src/topology/critical_points.f90
  src/topology/topo_degree.f90
  src/topology/discrete_morse.f90
  src/topology/saddle_dynamics.f90
  src/topology/attractors.f90
  src/topology/gradient_flow.f90
  src/topology/classifier.f90
  src/topology/boundary.f90
  src/geometry/octree.f90
  src/geometry/connectivity.f90
  src/quadrature/gauss_rules.f90
  src/quadrature/cutcell_algoim.f90
  src/quadrature/beta_sphere.f90
  src/quadrature/tail_frusta.f90
  src/quadrature/cell_rules.f90
  src/quadrature/adaptive.f90
  src/quadrature/yt_grid.f90
  src/electrostatics/exp_sum_coulomb.f90
  src/electrostatics/multipole_basins.f90
  src/electrostatics/analytic_potential.f90
  src/electrostatics/nearfield.f90
  src/electrostatics/direct_coulomb.f90
  src/electrostatics/cell_fmm.f90
  src/electrostatics/fmm_adapter.f90
  src/electrostatics/ewald_coulomb.f90
  src/pairdensity/orbital_products.f90
  src/pairdensity/bloch_overlaps.f90
  src/pairdensity/localization.f90
  src/pairdensity/screening.f90
  src/pairdensity/isdf.f90
  src/pairdensity/hf_exchange.f90
  src/pairdensity/pbc_exchange.f90
  src/pairdensity/rdm.f90
  src/dft/libxc_adapter.f90
  src/dft/ks_energy.f90
  src/dft/pendas_2016.f90
  src/iqa/one_electron.f90
  src/iqa/two_electron.f90
  src/iqa/assembly.f90
  src/io/provenance.f90
  src/bindings/handles.f90
  src/bindings/c_api.f90
)

add_library(rsbint SHARED ${LIBRSBINT_SOURCES})
add_library(librsbint::librsbint ALIAS rsbint)

set_target_properties(rsbint PROPERTIES
  OUTPUT_NAME "rsbint"
  EXPORT_NAME "librsbint"
  POSITION_INDEPENDENT_CODE ON
  MACOSX_RPATH ON
)

if(DEFINED SKBUILD)
  if(APPLE)
    set_target_properties(rsbint PROPERTIES
      INSTALL_RPATH "@loader_path"
      INSTALL_RPATH_USE_LINK_PATH FALSE
    )
  else()
    set_target_properties(rsbint PROPERTIES
      INSTALL_RPATH "\$ORIGIN"
      INSTALL_RPATH_USE_LINK_PATH FALSE
    )
  endif()
else()
  set_target_properties(rsbint PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    INSTALL_RPATH_USE_LINK_PATH TRUE
  )
endif()

target_include_directories(rsbint
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    "${CMAKE_Fortran_MODULE_DIRECTORY}"
)

target_link_libraries(rsbint
  PRIVATE
    BLAS::BLAS
    LAPACK::LAPACK
)

if(HAVE_OPENMP)
  target_compile_definitions(rsbint PRIVATE HAVE_OPENMP=1)
  target_link_libraries(rsbint PRIVATE OpenMP::OpenMP_Fortran)
endif()

if(HAVE_MPI)
  target_compile_definitions(rsbint PRIVATE HAVE_MPI=1)
  target_link_libraries(rsbint PRIVATE MPI::MPI_Fortran)
endif()

if(HAVE_HDF5)
  target_compile_definitions(rsbint PRIVATE HAVE_HDF5=1)
  target_include_directories(rsbint PRIVATE ${HDF5_Fortran_INCLUDE_DIRS})
  target_link_libraries(rsbint PRIVATE ${HDF5_Fortran_LIBRARIES})
endif()

if(HAVE_FMM3D)
  target_compile_definitions(rsbint PRIVATE HAVE_FMM3D=1)
  target_link_libraries(rsbint PRIVATE FMM3D::fmm3d)
  if(NOT FMM3D_IS_STATIC)
    get_filename_component(_fmm3d_lib_dir "${FMM3D_LIBRARY}" DIRECTORY)
    set_property(TARGET rsbint APPEND PROPERTY BUILD_RPATH "${_fmm3d_lib_dir}")
    if(NOT DEFINED SKBUILD OR APPLE)
      set_property(TARGET rsbint APPEND PROPERTY INSTALL_RPATH "${_fmm3d_lib_dir}")
    endif()
  endif()
endif()

if(HAVE_LIBXC)
  target_compile_definitions(rsbint PRIVATE HAVE_LIBXC=1)
  target_link_libraries(rsbint PRIVATE Libxc::xc)
  if(NOT Libxc_IS_STATIC)
    get_filename_component(_libxc_lib_dir "${Libxc_C_LIBRARY}" DIRECTORY)
    set_property(TARGET rsbint APPEND PROPERTY BUILD_RPATH "${_libxc_lib_dir}")
    if(NOT DEFINED SKBUILD OR APPLE)
      set_property(TARGET rsbint APPEND PROPERTY INSTALL_RPATH "${_libxc_lib_dir}")
    endif()
  endif()
endif()

if(HAVE_MOLSYMM)
  target_compile_definitions(rsbint PRIVATE HAVE_MOLSYMM=1)
  target_link_libraries(rsbint PRIVATE molsymm::molsymm)
  if(NOT Molsymm_IS_STATIC AND Molsymm_LIBRARY)
    get_filename_component(_molsymm_lib_dir "${Molsymm_LIBRARY}" DIRECTORY)
    set_property(TARGET rsbint APPEND PROPERTY BUILD_RPATH "${_molsymm_lib_dir}")
    if(NOT DEFINED SKBUILD OR APPLE)
      set_property(TARGET rsbint APPEND PROPERTY INSTALL_RPATH "${_molsymm_lib_dir}")
    endif()
  endif()
endif()

librsbint_apply_compiler_options(rsbint)

message(STATUS "=== librsbint ${PROJECT_VERSION} Configuration ===")
message(STATUS "  Build type : ${CMAKE_BUILD_TYPE}")
message(STATUS "  Fortran    : ${CMAKE_Fortran_COMPILER_ID} ${CMAKE_Fortran_COMPILER_VERSION}")
message(STATUS "  OpenMP     : ${HAVE_OPENMP}")
message(STATUS "  MPI        : ${HAVE_MPI}")
message(STATUS "  HDF5 (F90) : ${HAVE_HDF5}")
message(STATUS "  FMM3D      : ${HAVE_FMM3D}")
message(STATUS "  Libxc      : ${HAVE_LIBXC}")
message(STATUS "  libmolsymm : ${HAVE_MOLSYMM}")

if(DEFINED SKBUILD)
  install(TARGETS rsbint
    LIBRARY DESTINATION librsbint
    RUNTIME DESTINATION librsbint
  )
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/include/librsbint.h"
    DESTINATION librsbint
  )
else()
  include(GNUInstallDirs)
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/include/librsbint.h"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  )
  install(TARGETS rsbint
    EXPORT librsbintTargets
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  )
  install(EXPORT librsbintTargets
    FILE librsbintTargets.cmake
    NAMESPACE librsbint::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/librsbint"
  )
  include(CMakePackageConfigHelpers)
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/librsbintConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
  )
  configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/librsbintConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/librsbintConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/librsbint"
  )
  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/librsbintConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/librsbintConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/librsbint"
  )

  if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
    set(LIBRSBINT_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
  else()
    set(LIBRSBINT_PC_LIBDIR "\${prefix}/${CMAKE_INSTALL_LIBDIR}")
  endif()
  if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
    set(LIBRSBINT_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
  else()
    set(LIBRSBINT_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
  endif()
  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/librsbint.pc.in"
    "${CMAKE_CURRENT_BINARY_DIR}/librsbint.pc"
    @ONLY
  )
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/librsbint.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
  )
endif()

if(LIBRSBINT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/fortran)
endif()
