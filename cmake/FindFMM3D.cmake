# FindFMM3D.cmake - Locate Flatiron Institute FMM3D library (shared or static)

find_library(FMM3D_LIBRARY
  NAMES fmm3d
  HINTS
    ENV FMM3D_ROOT
    ENV EBROOTFMM3D
    ENV CONDA_PREFIX
    ENV SPACK_VIEW
    "${FMM3D_ROOT}"
    "${CMAKE_SOURCE_DIR}/.deps/local"
    "${CMAKE_SOURCE_DIR}/.deps/fmm3d"
    "${CMAKE_SOURCE_DIR}/.deps/fmm3d-src"
    "${CMAKE_PREFIX_PATH}"
    /opt/homebrew
    /usr/local
  PATH_SUFFIXES lib lib64 lib-static
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(FMM3D
  REQUIRED_VARS FMM3D_LIBRARY
)

set(FMM3D_IS_STATIC FALSE)
if(FMM3D_FOUND AND FMM3D_LIBRARY MATCHES "\\.a$")
  set(FMM3D_IS_STATIC TRUE)
endif()

if(FMM3D_FOUND AND NOT TARGET FMM3D::fmm3d)
  add_library(FMM3D::fmm3d UNKNOWN IMPORTED)
  set_target_properties(FMM3D::fmm3d PROPERTIES
    IMPORTED_LOCATION "${FMM3D_LIBRARY}"
  )
  if(NOT FMM3D_IS_STATIC AND NOT APPLE)
    set_target_properties(FMM3D::fmm3d PROPERTIES IMPORTED_NO_SONAME TRUE)
  endif()
endif()
