# FindLibxc.cmake - Locate Libxc C library and headers for ISO_C_BINDING adapter

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(PC_LIBXC QUIET libxc)
endif()

find_path(Libxc_INCLUDE_DIR
  NAMES xc.h
  HINTS
    ENV LIBXC_ROOT
    ENV EBROOTLIBXC
    ENV CONDA_PREFIX
    ENV SPACK_VIEW
    "${LIBXC_ROOT}"
    "${PROJECT_SOURCE_DIR}/.deps/local"
    "${PROJECT_SOURCE_DIR}/.deps/libxc"
    "${CMAKE_PREFIX_PATH}"
    ${PC_LIBXC_INCLUDE_DIRS}
    /opt/homebrew
    /usr/local
  PATH_SUFFIXES include
)

find_library(Libxc_C_LIBRARY
  NAMES xc
  HINTS
    ENV LIBXC_ROOT
    ENV EBROOTLIBXC
    ENV CONDA_PREFIX
    ENV SPACK_VIEW
    "${LIBXC_ROOT}"
    "${PROJECT_SOURCE_DIR}/.deps/local"
    "${PROJECT_SOURCE_DIR}/.deps/libxc"
    "${CMAKE_PREFIX_PATH}"
    ${PC_LIBXC_LIBRARY_DIRS}
    /opt/homebrew
    /usr/local
  PATH_SUFFIXES lib lib64
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Libxc
  REQUIRED_VARS Libxc_INCLUDE_DIR Libxc_C_LIBRARY
)

set(Libxc_IS_STATIC FALSE)
if(Libxc_FOUND AND Libxc_C_LIBRARY MATCHES "\\.a$")
  set(Libxc_IS_STATIC TRUE)
endif()

if(Libxc_FOUND AND NOT TARGET Libxc::xc)
  add_library(Libxc::xc UNKNOWN IMPORTED)
  set_target_properties(Libxc::xc PROPERTIES
    IMPORTED_LOCATION "${Libxc_C_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${Libxc_INCLUDE_DIR}"
  )
endif()
