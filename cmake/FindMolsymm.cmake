# FindMolsymm.cmake - Locate libmolsymm C library and headers for ISO_C_BINDING adapter

set(_molsymm_installed_hints "")
set(_molsymm_raw_hints "")
if(DEFINED MOLSYMM_ROOT AND NOT "${MOLSYMM_ROOT}" STREQUAL "")
  list(APPEND _molsymm_raw_hints "${MOLSYMM_ROOT}")
endif()
if(DEFINED ENV{MOLSYMM_ROOT} AND NOT "$ENV{MOLSYMM_ROOT}" STREQUAL "")
  list(APPEND _molsymm_raw_hints "$ENV{MOLSYMM_ROOT}")
endif()
list(APPEND _molsymm_raw_hints
  "${PROJECT_SOURCE_DIR}/.deps/local"
  "${PROJECT_SOURCE_DIR}/.deps/molsymm"
)

foreach(_h IN LISTS _molsymm_raw_hints)
  if(EXISTS "${_h}/lib/cmake/Molsymm/MolsymmTargets.cmake" OR
     EXISTS "${_h}/lib64/cmake/Molsymm/MolsymmTargets.cmake")
    list(APPEND _molsymm_installed_hints "${_h}")
  endif()
endforeach()

if(_molsymm_installed_hints)
  find_package(Molsymm CONFIG QUIET HINTS ${_molsymm_installed_hints} NO_DEFAULT_PATH)
endif()

if(Molsymm_FOUND AND TARGET molsymm::molsymm)
  set(Molsymm_LIBRARY "")
  set(Molsymm_INCLUDE_DIR "")
  foreach(_prop IMPORTED_LOCATION_RELEASE IMPORTED_LOCATION_RELWITHDEBINFO IMPORTED_LOCATION_DEBUG IMPORTED_LOCATION)
    get_target_property(_loc molsymm::molsymm ${_prop})
    if(_loc AND EXISTS "${_loc}")
      set(Molsymm_LIBRARY "${_loc}")
      break()
    endif()
  endforeach()
  get_target_property(_incs molsymm::molsymm INTERFACE_INCLUDE_DIRECTORIES)
  if(_incs)
    list(GET _incs 0 Molsymm_INCLUDE_DIR)
  endif()
else()
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(PC_MOLSYMM QUIET molsymm)
  endif()

  set(_molsymm_root_parent "")
  if(DEFINED MOLSYMM_ROOT AND NOT "${MOLSYMM_ROOT}" STREQUAL "")
    get_filename_component(_molsymm_root_parent "${MOLSYMM_ROOT}" DIRECTORY)
  endif()

  find_path(Molsymm_INCLUDE_DIR
    NAMES molsymm/molsymm.h
    HINTS
      ENV MOLSYMM_ROOT
      ENV EBROOTMOLSYMM
      ENV CONDA_PREFIX
      ENV SPACK_VIEW
      "${MOLSYMM_ROOT}"
      "${_molsymm_root_parent}"
      "${PROJECT_SOURCE_DIR}/.deps/local"
      "${PROJECT_SOURCE_DIR}/.deps/molsymm"
      "${PROJECT_SOURCE_DIR}/../libmolsymm"
      "${CMAKE_PREFIX_PATH}"
      ${PC_MOLSYMM_INCLUDE_DIRS}
      /opt/homebrew
      /usr/local
    PATH_SUFFIXES include
  )

  find_library(Molsymm_LIBRARY
    NAMES molsymm
    HINTS
      ENV MOLSYMM_ROOT
      ENV EBROOTMOLSYMM
      ENV CONDA_PREFIX
      ENV SPACK_VIEW
      "${MOLSYMM_ROOT}"
      "${PROJECT_SOURCE_DIR}/.deps/local"
      "${PROJECT_SOURCE_DIR}/.deps/molsymm"
      "${PROJECT_SOURCE_DIR}/../libmolsymm/build"
      "${CMAKE_PREFIX_PATH}"
      ${PC_MOLSYMM_LIBRARY_DIRS}
      /opt/homebrew
      /usr/local
    PATH_SUFFIXES lib lib64 ""
  )

  include(FindPackageHandleStandardArgs)
  find_package_handle_standard_args(Molsymm
    REQUIRED_VARS Molsymm_INCLUDE_DIR Molsymm_LIBRARY
  )

  if(Molsymm_FOUND AND NOT TARGET molsymm::molsymm)
    add_library(molsymm::molsymm UNKNOWN IMPORTED)
    set_target_properties(molsymm::molsymm PROPERTIES
      IMPORTED_LOCATION "${Molsymm_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${Molsymm_INCLUDE_DIR}"
    )
  endif()
endif()

set(Molsymm_IS_STATIC FALSE)
if(Molsymm_FOUND AND Molsymm_LIBRARY MATCHES "\\.a$")
  set(Molsymm_IS_STATIC TRUE)
endif()
