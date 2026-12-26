# FindFMM3D.cmake - Locate Flatiron Institute FMM3D library (shared or static)

find_library(FMM3D_LIBRARY
  NAMES fmm3d
  HINTS
    ENV FMM3D_ROOT
    ENV EBROOTFMM3D
    ENV CONDA_PREFIX
    ENV SPACK_VIEW
    "${FMM3D_ROOT}"
    "${PROJECT_SOURCE_DIR}/.deps/local"
    "${PROJECT_SOURCE_DIR}/.deps/fmm3d"
    "${PROJECT_SOURCE_DIR}/.deps/fmm3d-src"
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
  if(NOT FMM3D_IS_STATIC AND NOT APPLE)
    # libfmm3d.so is built without DT_SONAME; link via -L/-l so ld records
    # "libfmm3d.so" (resolved via RPATH) instead of a fragile relative path.
    get_filename_component(_fmm3d_dir "${FMM3D_LIBRARY}" DIRECTORY)
    add_library(FMM3D::fmm3d INTERFACE IMPORTED)
    set_target_properties(FMM3D::fmm3d PROPERTIES
      INTERFACE_LINK_DIRECTORIES "${_fmm3d_dir}"
      INTERFACE_LINK_LIBRARIES "fmm3d"
    )
  else()
    add_library(FMM3D::fmm3d UNKNOWN IMPORTED)
    set_target_properties(FMM3D::fmm3d PROPERTIES
      IMPORTED_LOCATION "${FMM3D_LIBRARY}"
    )
  endif()
endif()
