# FindLibxc.cmake - Locate Libxc C library and headers for ISO_C_BINDING adapter

find_path(Libxc_INCLUDE_DIR
  NAMES xc.h
  HINTS
    ENV LIBXC_ROOT
    "${LIBXC_ROOT}"
    "${CMAKE_PREFIX_PATH}"
    "/home/laplaza/miniconda3/envs/molsymm-psi4"
    "/home/laplaza/miniconda3"
  PATH_SUFFIXES include
)

find_library(Libxc_C_LIBRARY
  NAMES xc
  HINTS
    ENV LIBXC_ROOT
    "${LIBXC_ROOT}"
    "${CMAKE_PREFIX_PATH}"
    "/home/laplaza/miniconda3/envs/molsymm-psi4"
    "/home/laplaza/miniconda3"
  PATH_SUFFIXES lib lib64
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Libxc
  REQUIRED_VARS Libxc_INCLUDE_DIR Libxc_C_LIBRARY
)

if(Libxc_FOUND AND NOT TARGET Libxc::xc)
  add_library(Libxc::xc SHARED IMPORTED)
  set_target_properties(Libxc::xc PROPERTIES
    IMPORTED_LOCATION "${Libxc_C_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${Libxc_INCLUDE_DIR}"
  )
endif()
