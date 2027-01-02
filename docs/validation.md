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
| `test_coulomb_analytic` | Continuous-cell near-field + direct Coulomb | Robbins unit-cube constant (`5.6e-5`), exact Gaussian self-Coulomb convergence |
| `test_cell_fmm` | Native $O(p^3)$ coaxial M2L Cell-Level Octree FMM | Exact parity vs Direct (`< 1e-6`), symmetry & multi-density batch invariance |
| `test_fast_electrostatics` | Solid-harmonic multipoles, analytic ESP Boys/MD, ISDF/THC | Multipole far-field parity, exact Gaussian ESP, ISDF exchange accuracy |
| `test_hf_exchange` | HF determinant exchange & delocalization | 1e $J+X=0$, 2e $X = -\frac{1}{2}J$, Cell-FMM vs Direct, fractional-occ rejection |
| `test_dft_pendas2016` | Libxc C ABI & Francisco 2016 algebra | HF limit $\lambda_A=1$, exact additivity (`< 1e-14`), ghost-basin guard, CAM/VV10 & ELF rejection |
| `test_rdm2` | 2-RDM validation, indefinite factorization, correlated $\lambda/\delta$ | CI indefinite eigenvalues, physicist==chemist ordering, bad-trace `INVARIANT` error, HF 2-RDM == $J+X$ |
| `test_screening_lowrank` | Young $L^1$–$L^2$ & sharp Lieb HLS $L^{6/5}$ Coulomb bounds | Certified bound $\ge$ exact self-energy, actual $\Delta E \le$ budget (`5.6e-14`) |
| `test_localization` | Löwdin Pipek–Mezey orbital localization | Orthogonality preservation, convergence, unitary invariance |
| `test_analytic_derivs` | 3rd-order AO/density derivatives & analytic ELF Hessian | Finite-difference parity across $s$–$g$ shells and ELF Hessian |
| `test_cp_complete` | HiSD + RFO critical points & Poincaré–Hopf degree audit | Exact $(3,-3)/(3,-1)/(3,+1)/(3,+3)$ counts and topological degree |
| `test_cutcell_algoim` | Saye (*Algoim*) implicit cut-cell quadrature | High-order volume/moment convergence on spheres, cubes, tori |
| `test_symmetry` | Native `libmolsymm` adapter & symmetry-reduced 1e/2e solvers | Orbit consistency, coset reconstruction, non-cubic subgroup filtering |
| `test_pbc_core` | 0D/1D/2D/3D lattice MIC, periodic grids, Yu–Trinkle, Ewald | Skewed cells, slab truncation, Ewald $\eta$-invariance, YT conservation |

## 2. Python & PySCF Reference Suite (`pytest`)
- `tests/python/test_smoke.py`: library version, features, handle lifecycle, closed-handle and input shape validation.
- `tests/python/test_hdf5_schema.py`: HDF5 v0.1 schema round-trip, atomic write cleanup, `normalization_convention` handling.
- `tests/python/test_partition_targeting.py`: `PartitionReport`, `BasinGroups`, `Results.group`/`coarsen`/UTF-8 HDF5 round-trip, and pure-NumPy adapter regression tests.
- `tests/python/test_pbc_adapters.py`: Gaussian `.cube`, VASP `CHGCAR`/`AECCAR*`/`ELFCAR`/`WAVECAR`, `.xsf`, Quantum ESPRESSO `*.save`, and 128³ Yu–Trinkle accuracy/performance.
- `tests/python/test_symmetry.py`: `libmolsymm` point-group detection, ECP charge discrimination, coordinate symmetrization, 2-RDM verification, and octree-compatible subgroup filtering.
- `tests/reference/test_pyscf_fields.py`: AO values/gradients/Laplacians, $\rho$, $\tau$, ELF vs PySCF `eval_gto`/`eval_rho` (`H`, `He`, `H2`, `LiH` cart, `H2O def2-SVP`, `< 1e-11`).
- `tests/reference/test_topology_molecules.py`: molecular QTAIM, ELF, and QTAIM $\cap$ ELF topology (`H2`, `H2O`).
- `tests/reference/test_one_electron_conservation.py`: populations, kinetic energy gauge ($\tau$ vs Laplacian), $V_{en}$ nuclear Duffy vs PySCF (`He`, `H2`, `LiH`).
- `tests/reference/test_fmm_vs_direct.py`: Direct Coulomb conventions and Direct vs native Cell-FMM (`octree_fmm`) classical Coulomb $J_{AB}$ vs PySCF $E_H$ (`He`, `H2`, `LiH`).
- `tests/reference/test_efficiency_and_parity_pyscf.py`: Cell-FMM vs Direct parity on `H2O` (HF & PBE0), open-shell triplet `O2`, and `Li2` NNA, plus symmetry invariance.
- `tests/reference/test_golden_aim_elf_iqa.py`: Drago-validated golden AIM-IQA and ELF-IQA regression suite across 9 point groups (`Cinfv`, `Dinfh`, `C2v`, `C3v`, `D2h`, `Td`) and HF/PBE0/CASSCF wavefunctions (`golden_iqa_refs.json`).
- `tests/reference/test_pbc_pyscf.py` & `tests/reference/test_pbc_iqa_pyscf.py`: 3D crystal & 2D slab periodic fields, Bloch k-mesh vs supercell parity, skewed hexagonal cells, periodic HF-IQA (Ewald & `exxdiv="none"`), and periodic Francisco (2016) DFT-IQA (`PBE`, `PBE0`) vs PySCF-PBC.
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
