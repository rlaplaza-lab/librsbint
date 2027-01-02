# librsbint

CPU-only real-space basin integration and Interacting Quantum Atoms (IQA) energy-decomposition engine written in Fortran 2008/2018 with a stable `ISO_C_BINDING` C ABI (`include/librsbint.h`) and Python 3 (`cffi`) bindings.

## Capabilities
- **Unified Wavefunction & Periodic Input**: Load molecular states from `.wfn`, `.wfx`, `.fchk`, `.molden` (ORCA, PySCF, Psi4, Molpro), canonical HDF5, live PySCF (`RHF`/`UHF`/`RKS`/`UKS`/`CASSCF`/`MP2`), live Psi4, or raw NumPy AO density matrices — plus 0D/1D/2D/3D periodic systems from PySCF-PBC (`KRHF`/`KRKS`), VASP (`CHGCAR`/`AECCAR*`/`ELFCAR`/`WAVECAR`), Quantum ESPRESSO (`*.save`), `.cube`, and `.xsf`.
- **Arbitrary 3D Real-Space Basins**: QTAIM ($\nabla\rho$), Electron Localization Function ($\nabla\eta$, exact analytic gradients/Hessians with manifold & outer-bump capture), spin densities, kinetic energy density $\tau$, negative Laplacian $-\nabla^2\rho$ (VSCC), implicit domains, boolean combinations (`aim & elf`, `|`, `-`), and Yu–Trinkle periodic grid partitioning.
- **Two-Stage Inspect & Target Workflows**: Inspect any partition (`part.describe(wf)`) to examine atomic, non-nuclear (NNA), ELF core/valence/lone-pair, or `aim+elf` basins before targeting named fragments upfront (`basin_groups=...`) or post-hoc (`res.group(...)`).
- **Delocalization & Population Fluctuations**: Partition-agnostic $\lambda(A)$, $\delta(A,B)$, population variance $\sigma^2(\Omega_A)$, relative fluctuation $\lambda_F$, inter-basin covariance $\mathrm{Cov}(\Omega_A, \Omega_B)$, and periodic Bloch $\delta(A_0, B_{\mathbf{T}})$ via `wf.integrate_basins(part)`, `pwf.bloch_delocalization(...)`, or any IQA `Results` (including correlated 2-RDMs).
- **Scaled Two-Electron, DFT/2-RDM, & Periodic IQA Engines**:
  - Classical Coulomb $J_{AB}$ via native **$O(p^3)$ Cell-Level Octree FMM** (`backend="auto"` → `"octree_fmm"`) or continuous-cell Direct solver, with precomputed $\beta$-sphere harmonic caches and BLAS-3 batched near-field `DGEMM`.
  - Exact HF/KS determinant exchange $X_{AB}$ with built-in Löwdin Pipek–Mezey localization (or pre-localized PySCF orbitals), energy-audited pair screening, and randomized ISDF/THC compression (`isdf_mode="auto"`).
  - **DFT-IQA** implementing Francisco, Casals-Sainz, Rocha-Rinza, and Martín Pendás (*Theor. Chem. Acc.* 135, 2016) via **Libxc** (molecular and periodic).
  - **Correlated 2-RDM & Active-Space CAS IQA** (`n_core` + compact active-space RDMs) via exact indefinite `DSYEV` factorization with exact correlated $\lambda(A)$ / $\delta(A,B)$.
  - **Periodic Ewald IQA** (3D/2D/1D/0D) with Bloch k-mesh exchange, Madelung self-interaction handling, and pairwise Ewald $V_{nn}$.
- **Fat-Node & Cluster Parallelism**: OpenMP shared-memory parallelism (with automatic BLAS thread clamping) plus hybrid MPI + OpenMP distribution across cells, basins, orbital pairs, and 2-RDM factors.

## Quick Start
```bash
# Install Python package (native Cell-FMM is built in; pass LIBXC_ROOT for DFT-IQA)
CMAKE_ARGS="-DLIBXC_ROOT=/path/to/libxc" pip install .
```

```python
import librsbint as lr

with lr.load("h2o.fchk") as wf, wf.partition("aim") as part:
    res = wf.run_iqa(part, method="dft", functional="pbe0", quality="standard")
    print(res.summary_table())
    print(res.interaction_table(units="kcal/mol"))
    res.to_hdf5("h2o_pbe0.h5")
```

Start with [Quickstart & Recipes](quickstart.md), then see [API Reference](api.md), [Parallelism & Performance](parallel.md), and [Conventions & Units](conventions.md).
