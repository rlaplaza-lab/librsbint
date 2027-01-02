# Compiler options for Debug, Release, and Reproducible build modes
# Supports GNU gfortran, Intel Classic (ifort), Intel LLVM (ifx), LLVM Flang, and NVHPC.

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type (Debug, Release, Reproducible)" FORCE)
endif()

set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "Reproducible")

function(librsbint_apply_compiler_options target_name)
  if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:Fortran>:-cpp -std=f2018 -Wall -Wextra -Wno-unused-dummy-argument -fimplicit-none>
    )
    if(LIBRSBINT_WARNINGS_AS_ERRORS)
      # GCC 13-15 emit false-positive -W(maybe-)uninitialized on Fortran allocatable descriptors at -O3
      target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:Fortran>:-Werror -Wno-error=maybe-uninitialized -Wno-error=uninitialized>
      )
    endif()
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
      if(CMAKE_Fortran_FLAGS MATCHES "-O[123s]")
        target_compile_options(${target_name} PRIVATE
          $<$<COMPILE_LANGUAGE:Fortran>:-g -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow -finit-real=snan -finit-integer=-99999999>
        )
      else()
        target_compile_options(${target_name} PRIVATE
          $<$<COMPILE_LANGUAGE:Fortran>:-O0 -g -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow -finit-real=snan -finit-integer=-99999999>
        )
      endif()
    elseif(CMAKE_BUILD_TYPE STREQUAL "Reproducible")
      target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:Fortran>:-O2 -g -fno-fast-math -ffp-contract=off -fprotect-parens -fno-unsafe-math-optimizations>
      )
      target_compile_definitions(${target_name} PRIVATE LIBRSBINT_REPRODUCIBLE=1)
    else()
      # Release: fast while strictly avoiding unsafe fast-math
      target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:Fortran>:-O3 -fno-fast-math -fprotect-parens>
      )
      if(LIBRSBINT_MARCH_NATIVE)
        target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-march=native>)
      elseif(LIBRSBINT_PORTABLE_ARCH)
        target_compile_options(${target_name} PRIVATE
          $<$<COMPILE_LANGUAGE:Fortran>:-march=${LIBRSBINT_PORTABLE_ARCH}>
        )
      endif()
    endif()

  elseif(CMAKE_Fortran_COMPILER_ID MATCHES "Intel")
    # Covers both Intel Classic (ifort) and Intel LLVM (ifx / IntelLLVM)
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:Fortran>:-fpp -stand f18 -warn all -implicitnone>
    )
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
      target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:Fortran>:-O0 -g -check all -traceback -fpe0>
      )
    elseif(CMAKE_BUILD_TYPE STREQUAL "Reproducible")
      target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:Fortran>:-O2 -fp-model=strict -no-fma>
      )
      target_compile_definitions(${target_name} PRIVATE LIBRSBINT_REPRODUCIBLE=1)
    else()
      target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:Fortran>:-O3 -fp-model=precise>
      )
      if(LIBRSBINT_MARCH_NATIVE)
        target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-xHost>)
      elseif(LIBRSBINT_PORTABLE_ARCH)
        target_compile_options(${target_name} PRIVATE
          $<$<COMPILE_LANGUAGE:Fortran>:-march=${LIBRSBINT_PORTABLE_ARCH}>
        )
      endif()
    endif()

  elseif(CMAKE_Fortran_COMPILER_ID MATCHES "Flang")
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:Fortran>:-cpp -fimplicit-none>
    )
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
      target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-O0 -g>)
    elseif(CMAKE_BUILD_TYPE STREQUAL "Reproducible")
      target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:Fortran>:-O2 -g -ffp-contract=off>
      )
      target_compile_definitions(${target_name} PRIVATE LIBRSBINT_REPRODUCIBLE=1)
    else()
      target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-O3>)
      if(LIBRSBINT_MARCH_NATIVE)
        target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-mcpu=native>)
      endif()
    endif()

  elseif(CMAKE_Fortran_COMPILER_ID STREQUAL "NVHPC")
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:Fortran>:-Mpreprocess -Mdclchk>
    )
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
      target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-O0 -g -C -traceback>)
    elseif(CMAKE_BUILD_TYPE STREQUAL "Reproducible")
      target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-O2 -Kieee -Mnofma>)
      target_compile_definitions(${target_name} PRIVATE LIBRSBINT_REPRODUCIBLE=1)
    else()
      target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-O3 -Kieee>)
      if(LIBRSBINT_MARCH_NATIVE)
        target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-tp=native>)
      endif()
    endif()
  endif()
endfunction()
