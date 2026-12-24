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
| `test_screening_lowrank` | M9 $L^1$–$L^2$ Coulomb bound, screening, low-rank, pivoted Cholesky | Certified bound $\ge$ exact self-energy, actual $\Delta E \le$ budget (`5.6e-14`), exact rank-2 Cholesky |

## 2. Python & PySCF Reference Suite (`pytest`)
- `tests/python/test_smoke_m0.py`: library version, features, HDF5 v0.1 schema round-trip, handle lifecycle.
- `tests/python/test_topology_m2.py`: implicit domains, disconnected spheres, boolean intersections, QTAIM/ELF attractors.
- `tests/reference/test_fields_pyscf.py`: AO values/gradients/Laplacians, $\rho$, $\tau$, ELF vs PySCF `eval_gto`/`eval_rho` (`H`, `He`, `H2`, `LiH` cart, `H2O def2-SVP`, `< 1e-11`).
- `tests/reference/test_quadrature_1e_pyscf.py`: populations, kinetic energy gauge ($\tau$ vs Laplacian), $V_{en}$ nuclear Duffy vs PySCF (`He`, `H2`, `LiH`).
- `tests/reference/test_coulomb_pyscf.py`: Direct vs FMM3D classical Coulomb $J_{AB}$ vs PySCF $E_H$ (`He`, `H2`, `LiH`, max $|\Delta J| < 10^{-10}$).
- `tests/reference/test_hf_iqa_pyscf.py`: Full HF-IQA energy reconstruction vs PySCF, occupied-orbital unitary rotation invariance (`< 1e-11`), delocalization sum rule, `H2O` ELF `nuclear_policy="separate"`, HDF5 results export.
- `tests/reference/test_dft_pendas2016_pyscf.py`: LDA (`SVWN`), GGA (`PBE`), global hybrids (`B3LYP`, `PBE0`) on `H2`, open-shell UKS `H` atom, polar `LiH` PBE0 + CAM-B3LYP and non-atomic ELF gate enforcement.
- `tests/reference/test_correlated_iqa_pyscf.py`: Stretched `H2` ($R=2.5\,a_0$, 6-31G) `CASSCF(2,2)` exact 2-RDM IQA and `He` (6-31G) `MP2` IQA with transparent perturbative contraction audit.

## 3. Running the Full Matrix
```bash
# Fortran tests (Reproducible build)
OMP_NUM_THREADS=1 ctest --test-dir build-repro --output-on-failure
OMP_NUM_THREADS=2 ctest --test-dir build-repro --output-on-failure

# Python & PySCF reference tests
PYTHONPATH=python OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  LIBRSBINT_LIB=$PWD/build-repro/librsbint.so pytest tests/python tests/reference -v
```
