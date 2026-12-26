# Verification and Validation Matrix

`librsbint` separates numerical verification into four independent layers: Fortran unit/analytic tests, Python API & schema tests, PySCF quantum-chemistry reference tests, and fixed-accuracy cross-backend comparisons.

## 1. Fortran Test Suite (`ctest`)
| Target | Scope | Key Assertions |
|---|---|---|
| `test_core` | M0 kinds, errors, handle registry, compensated sum | Zero handle leaks, deterministic Kahan/pairwise reductions |
| `test_mpi_omp` | M0 OpenMP/MPI reductions | Consistent sums across thread counts |
| `test_fields` | M1 Gaussian AOs ($s$–$g$), gradients, Laplacians, $\tau$, ELF | Finite-difference derivatives (`< 1e-7`), ELF vacuum/HEG limits |
| `test_topology` | M2 attractors, RK45 gradient flow, octree, booleans | Analytic separatrices, disconnected components, intersection refinement |
| `test_quadrature` | M3 adaptive Gauss-Legendre, 6-pyramid nuclear Duffy | Pure $1/r$ over $[-1,1]^3$ (`< 1e-10`), analytic sphere/torus/dumbbell volumes |
| `test_coulomb_analytic` | M4 continuous-cell near-field + direct Coulomb | Robbins unit-cube constant (`5.6e-5`), exact Gaussian self-Coulomb convergence |
| `test_fmm_adapter` | M5 FMM3D multi-density + near-field subtraction/addition | Exact agreement vs M4 Direct (`< 1e-10`) on two-Gaussian and molecular densities |
| `test_hf_exchange` | M6 HF determinant exchange & delocalization | 1e $J+X=0$, 2e $X = -\frac{1}{2}J$, FMM vs Direct, fractional-occ rejection |
| `test_dft_pendas2016` | M7 Libxc C ABI & Francisco 2016 algebra | HF limit $\lambda_A=1$, exact additivity (`< 1e-14`), ghost-basin guard, CAM/VV10 & ELF rejection |
| `test_rdm2` | M8 2-RDM validation & indefinite factorization | CI indefinite eigenvalues, physicist==chemist ordering, bad-trace `INVARIANT` error, HF 2-RDM == $J+X$ (`0.00E+00`) |
| `test_screening_lowrank` | M9 $L^1$–$L^2$ Coulomb bound & orbital-pair screening | Certified bound $\ge$ exact self-energy, actual $\Delta E \le$ budget (`5.6e-14`) |
| `test_nearfield_graph` | Near-field spatial hash & cell neighbor graph | Exact parity with brute-force neighbor enumeration |
| `test_localization` | Löwdin Pipek–Mezey orbital localization | Orthogonality preservation, convergence, unitary invariance |

## 2. Python & PySCF Reference Suite (`pytest`)
- `tests/python/test_smoke.py`: library version, features, handle lifecycle, closed-handle and input shape validation.
- `tests/python/test_hdf5_schema.py`: HDF5 v0.1 schema round-trip, atomic write cleanup, `normalization_convention` handling.
- `tests/python/test_partition_targeting.py`: `PartitionReport`, `BasinGroups`, `Results.group`/`coarsen`/UTF-8 HDF5 round-trip, and pure-NumPy adapter regression tests.
- `tests/reference/test_pyscf_fields.py`: AO values/gradients/Laplacians, $\rho$, $\tau$, ELF vs PySCF `eval_gto`/`eval_rho` (`H`, `He`, `H2`, `LiH` cart, `H2O def2-SVP`, `< 1e-11`).
- `tests/reference/test_topology_molecules.py`: molecular QTAIM, ELF, and QTAIM $\cap$ ELF topology (`H2`, `H2O`).
- `tests/reference/test_one_electron_conservation.py`: populations, kinetic energy gauge ($\tau$ vs Laplacian), $V_{en}$ nuclear Duffy vs PySCF (`He`, `H2`, `LiH`).
- `tests/reference/test_fmm_vs_direct.py`: Direct Coulomb conventions and Direct vs FMM3D classical Coulomb $J_{AB}$ vs PySCF $E_H$ (`He`, `H2`, `LiH`).
- `tests/reference/test_hf_iqa_pyscf.py`: Full HF-IQA energy reconstruction vs PySCF, occupied-orbital unitary rotation invariance (`< 1e-11`), delocalization sum rule, HDF5 results export.
- `tests/reference/test_dft_pendas2016_pyscf.py`: LDA (`SVWN`), GGA (`PBE`), global hybrids (`B3LYP`, `PBE0`) on `H2`, open-shell UKS `H` atom, polar `LiH` PBE0 + CAM-B3LYP and non-atomic ELF gate enforcement.
- `tests/reference/test_correlated_iqa_pyscf.py`: Stretched `H2` ($R=2.5\,a_0$, 6-31G) `CASSCF(2,2)` exact 2-RDM IQA and `He` (6-31G) `MP2` IQA with transparent perturbative contraction audit.
- `tests/reference/test_elf_integration_pyscf.py`: `H2O` (6-31G) and `C2H4` (STO-3G) ELF basin integration, Silvi variance/covariance sum rules, and QTAIM $\cap$ ELF populations.
- `tests/reference/test_iqa_partition_recovery_pyscf.py`: Total-energy recovery and built-in coarsening invariance across QTAIM, ELF, and QTAIM $\cap$ ELF (`LiH`, `H2O`).
- `tests/reference/test_partition_first_api.py`: Unified `Wavefunction.partition` / `run_iqa` workflows, boolean `&` partitions, and generic scalar-field basins.
- `tests/reference/test_partition_targeting_pyscf.py`: Two-stage partition inspection, upfront vs post-hoc fragment grouping, and non-atomic ELF targeting.
- `tests/reference/test_scaling_features_pyscf.py`: Pipek–Mezey localization invariance (RKS & UKS), active-space CAS 2-RDM parity, and fragment-group IQA additivity.
- `tests/reference/test_symmetry_and_locked_refs.py`: Locked golden IQA values (`H2`, `LiH`) and $T_d$ (`CH4`) / $D_{6h}$ (`C6H6`) symmetry tests.
- `tests/reference/test_wavefunction_adapters.py`: Analytic AO overlap (`s`–`f`), `.wfn`, `.wfx`, `.fchk`, `.molden` (PySCF & ORCA), PySCF, Psi4, and raw NumPy density-matrix adapters.

## 3. Running the Full Matrix
```bash
# Fortran tests (Reproducible build)
OMP_NUM_THREADS=1 ctest --test-dir build-repro --output-on-failure
OMP_NUM_THREADS=2 ctest --test-dir build-repro --output-on-failure

# Python & PySCF reference tests
PYTHONPATH=python OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  LIBRSBINT_LIB=$PWD/build-repro/librsbint.so pytest tests/python tests/reference -v
```
