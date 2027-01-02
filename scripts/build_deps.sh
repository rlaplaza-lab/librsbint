#!/usr/bin/env bash
# Build pinned Libxc and libmolsymm into a local prefix (no root required).
# Works on Linux (x86_64/aarch64) and macOS (arm64/x86_64) for HPC clusters & wheel CI.
#
# Usage:
#   scripts/build_deps.sh [PREFIX]
#
# Environment overrides:
#   PREFIX         Install prefix (default: <repo>/.deps/local or $1)
#   JOBS           Parallel build jobs (default: nproc / sysctl -n hw.ncpu)
#   FC, CC, CXX    Compilers (default: gfortran, gcc, g++)
#   ARCH_FLAGS     Target arch flags (default: "" portable; set "-march=native" on HPC)
#   LIBXC_VERSION  Libxc release version (default: 6.2.2)
#   MOLSYMM_REF    Git ref for libmolsymm (default: v3.3.0)
#   BUILD_LIBXC    1 to build Libxc (default: 1)
#   BUILD_MOLSYMM  1 to build libmolsymm (default: 1)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PREFIX="${1:-${PREFIX:-${REPO_ROOT}/.deps/local}}"
mkdir -p "${PREFIX}"
PREFIX="$(cd "${PREFIX}" && pwd)"

UNAME_S="$(uname -s)"
if [[ -z "${JOBS:-}" ]]; then
  if [[ "${UNAME_S}" == "Darwin" ]]; then
    JOBS="$(sysctl -n hw.ncpu)"
  else
    JOBS="$(nproc 2>/dev/null || echo 4)"
  fi
fi

FC="${FC:-gfortran}"
CC="${CC:-gcc}"
CXX="${CXX:-g++}"
ARCH_FLAGS="${ARCH_FLAGS:-}"
LIBXC_VERSION="${LIBXC_VERSION:-6.2.2}"
MOLSYMM_REF="${MOLSYMM_REF:-v3.3.0}"
BUILD_LIBXC="${BUILD_LIBXC:-1}"
BUILD_MOLSYMM="${BUILD_MOLSYMM:-1}"

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/librsbint-deps.XXXXXX")"
trap 'rm -rf "${WORK_DIR}"' EXIT

echo "=== librsbint dependency build ==="
echo "  OS         : ${UNAME_S} ($(uname -m))"
echo "  PREFIX     : ${PREFIX}"
echo "  Compilers  : FC=${FC} CC=${CC} CXX=${CXX}"
echo "  ARCH_FLAGS : ${ARCH_FLAGS:-<portable>}"
echo "  JOBS       : ${JOBS}"

mkdir -p "${PREFIX}/lib" "${PREFIX}/include"

if [[ "${BUILD_LIBXC}" == "1" ]]; then
  echo "--- Building Libxc (${LIBXC_VERSION}) ---"
  LIBXC_URL="https://gitlab.com/libxc/libxc/-/archive/${LIBXC_VERSION}/libxc-${LIBXC_VERSION}.tar.gz"
  curl -fsSL --retry 3 "${LIBXC_URL}" -o "${WORK_DIR}/libxc.tar.gz"
  tar -xzf "${WORK_DIR}/libxc.tar.gz" -C "${WORK_DIR}"

  CMAKE_GEN_ARGS=()
  if command -v ninja >/dev/null 2>&1; then
    CMAKE_GEN_ARGS=(-G Ninja)
  fi
  cmake -S "${WORK_DIR}/libxc-${LIBXC_VERSION}" -B "${WORK_DIR}/libxc-build" \
    "${CMAKE_GEN_ARGS[@]}" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="${CC}" \
    -DCMAKE_C_FLAGS="-O3 ${ARCH_FLAGS}" \
    -DCMAKE_INSTALL_PREFIX="${PREFIX}" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_MACOSX_RPATH=ON \
    -DCMAKE_INSTALL_NAME_DIR="@rpath" \
    -DBUILD_SHARED_LIBS=ON \
    -DBUILD_TESTING=OFF \
    -DENABLE_FORTRAN=OFF \
    -DENABLE_XHOST=OFF \
    -DDISABLE_KXC=ON \
    -DDISABLE_LXC=ON
  cmake --build "${WORK_DIR}/libxc-build" -j "${JOBS}"
  cmake --install "${WORK_DIR}/libxc-build"
  echo "Installed Libxc -> ${PREFIX}/lib"
fi

if [[ "${BUILD_MOLSYMM}" == "1" ]]; then
  echo "--- Building libmolsymm (${MOLSYMM_REF}) ---"
  git clone --depth 1 --branch "${MOLSYMM_REF}" https://github.com/rlaplaza-lab/libmolsymm.git "${WORK_DIR}/libmolsymm"

  CMAKE_GEN_ARGS=()
  if command -v ninja >/dev/null 2>&1; then
    CMAKE_GEN_ARGS=(-G Ninja)
  fi
  cmake -S "${WORK_DIR}/libmolsymm" -B "${WORK_DIR}/libmolsymm-build" \
    "${CMAKE_GEN_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="${CXX}" \
    -DCMAKE_CXX_FLAGS="-O3 ${ARCH_FLAGS}" \
    -DCMAKE_INSTALL_PREFIX="${PREFIX}" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_MACOSX_RPATH=ON \
    -DCMAKE_INSTALL_NAME_DIR="@rpath" \
    -DMOLSYMM_BUILD_SHARED=ON \
    -DMOLSYMM_BUILD_PYTHON=OFF \
    -DMOLSYMM_BUILD_FORTRAN=OFF \
    -DMOLSYMM_BUILD_TESTS=OFF
  cmake --build "${WORK_DIR}/libmolsymm-build" -j "${JOBS}"
  cmake --install "${WORK_DIR}/libmolsymm-build"
  echo "Installed libmolsymm -> ${PREFIX}/lib"
fi

echo "=== Done ==="
echo "Configure librsbint with:"
echo "  LIBXC_ROOT=${PREFIX} MOLSYMM_ROOT=${PREFIX}"
