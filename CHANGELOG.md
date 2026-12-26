# Changelog

All notable changes to `librsbint` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Shared Fortran utilities (`src/core/utils.f90`) for 3x3 linear solves, deterministic `int64` sorting, `O(log N)` binary basin lookup, and C-string conversion.
- Shared Python utilities (`python/librsbint/_common.py`) for 118-element symbols, atomic HDF5 writes, UTF-8 string datasets, density-matrix/natural-orbital helpers, and overlap alignment.
- Shared `_OwnedHandle` CFFI lifecycle base class, `_FluctuationMixin`, and session-scoped PySCF reference fixtures (`tests/reference/conftest.py`).
- Fast pure-NumPy regression tests covering closed-handle guards, input validation, UTF-8 `∩` HDF5 round-trips, rank-deficient natural-orbital recovery, `.wfn`/`.molden` ROHF and negative-coordinate parsing, `.wfn` -> `.fchk` round-trips, and ELF synaptic labeling.

### Changed
- Consolidated `src/bindings/c_api.f90` (eliminating duplicate handle lookups, output-copying boilerplate, and full vs CAS 2-RDM IQA duplication while sharing a single near-field kernel/graph across `J_AB` and `W_xc`).
- Cached Libxc `xc_func_type` handles per functional instead of reinitializing on every evaluation batch.
- Vectorized AO overlap integrals (`np.einsum`), lower-triangular `.fchk` packing/unpacking, nuclear repulsion sums, basin overlap alignment, and `Results.group()` / `Results.coarsen()` / `Results.audit()` aggregations.
- Modernized examples, benchmarks, and PySCF reference tests to use `librsbint.from_pyscf(...)` and `backend="auto"`.
- Streamlined GitHub Actions CI to reuse `scripts/build_deps.sh` for FMM3D, enforce explicit CMake `LIBRSBINT_REQUIRE_*` flags, and cover the full reference test suite without stale file lists.
- Updated `docs/validation.md` to reflect the current Fortran and Python test suites.

### Fixed
- **OpenMP data race** in adaptive octree quadrature refinement (`src/quadrature/adaptive.f90`) caused by shared mutable `error_t` inside parallel loops.
- **Implicit geometry SDF bugs**: fixed `IMPLICIT_DUMBBELL` signed distance formula and added missing `IMPLICIT_HALFSPACE` / `default` branches (`src/geometry/partition.f90`).
- **C ABI safety & resource leaks**: fixed Libxc handle leak in `c_run_dft_iqa`, `librsbint_build_summary` error recording, `librsbint_classify_points` null-pointer checks, `librsbint_integrate_1e` MPI context handling, beta MO orthonormality checks and partial-beta rejection in `c_state_set_mos`, `c_set_basin_groups` bounds validation, and `max_basins > 0` guards.
- **Linux `DT_NEEDED` RPATH bug** in `cmake/FindFMM3D.cmake` when linking `libfmm3d.so` without a `DT_SONAME`.
- **UTF-8 HDF5 crash** when writing `aim+elf` basin labels containing `∩` (`Results`, `BasinResults`, `ELFResults`) and preserved exact `Results.diagnostics` keys across HDF5 round-trips.
- **Wavefunction adapter bugs**:
  - Padded unequal open-shell alpha/beta MO counts with S-orthonormal zero-occupancy virtual columns in `.wfn`/`.wfx`/`.molden` loaders, eliminating out-of-bounds CFFI reads.
  - Fixed nullspace contamination in `recover_natural_orbitals` for linearly dependent AO overlap matrices.
  - Fixed `.wfn` parsing for negative coordinates (`<= -10.0` bohr), packed `20I3` atom indices (`natom >= 100`), ROHF occupations, and footer energy overwrites.
  - Fixed `.fchk` `C`/`H`/`L` block skipping, `write_fchk` radial normalization for `raw_unit` bases, and `O(nao^2)` monomial inversion.
  - Fixed `.molden` ROHF detection, whitespace around `=`, `[5d7f9g]`/`[6d10f15g]` tags, and unsupported `h`/`i`/`k` shell rejection.
  - Fixed Psi4 `Ca_subset`/`Cb_subset` & ROHF handling and PySCF ECP nuclear charge / open-shell CASSCF 2-RDM extraction.
  - Fixed `io.py` default `normalization_convention` (`"pyscf_radial"`), `atomic_hdf5_write` `.tmp` cleanup on failure, `iqa.py` method normalization ordering, and `classify_elf_basins` bond-distance checks and canonical `V(H1,H2)` labels.

### Removed
- Deleted unused Fortran stub modules (`cutcell.f90`, `checkpoint.f90`, `formatted_io.f90`, `hdf5_io.f90`, `potential_batch.f90`, `pair_api.f90`, `energy_audit.f90`), test-only stubs (`lowrank.f90`, `cache.f90`, `Results.corr_matrix`), broken `fpm.toml`, and merged redundant files (`derivatives.f90`, `error_estimator.f90`, `hybrid_xc.f90`, `test_direct_coulomb_pyscf.py`).
