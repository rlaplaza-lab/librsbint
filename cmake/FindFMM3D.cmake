# FindFMM3D.cmake - Locate Flatiron Institute FMM3D library

find_library(FMM3D_LIBRARY
  NAMES fmm3d
  HINTS
    ENV FMM3D_ROOT
    "${FMM3D_ROOT}"
    "${CMAKE_SOURCE_DIR}/.deps/fmm3d"
    "${CMAKE_SOURCE_DIR}/.deps/fmm3d-src"
    "${CMAKE_PREFIX_PATH}"
  PATH_SUFFIXES lib lib64 lib-static
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(FMM3D
  REQUIRED_VARS FMM3D_LIBRARY
)

if(FMM3D_FOUND AND NOT TARGET FMM3D::fmm3d)
  add_library(FMM3D::fmm3d SHARED IMPORTED)
  set_target_properties(FMM3D::fmm3d PROPERTIES
    IMPORTED_LOCATION "${FMM3D_LIBRARY}"
    IMPORTED_NO_SONAME TRUE
  )
endif()
