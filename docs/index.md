# librsbint

CPU-only real-space basin integration and Interacting Quantum Atoms (IQA) energy-decomposition engine written in Fortran 2008/2018 with a stable `ISO_C_BINDING` C ABI (`include/librsbint.h`) and Python 3 (`cffi`) bindings.

## Capabilities
- **Unified Wavefunction Input**: Load directly from `.wfn`, `.wfx`, `.fchk`, `.molden` (ORCA, PySCF, Psi4, Molpro), canonical HDF5, live PySCF (`RHF`/`UHF`/`RKS`/`UKS`/`CASSCF`/`MP2`), live Psi4, or raw NumPy AO density matrices — with automatic exact overlap & idempotency audits.
- **Arbitrary 3D Real-Space Basins**: QTAIM ($\nabla\rho$), Electron Localization Function ($\nabla\eta$, exact analytic gradients), spin densities, kinetic energy density $\tau$, negative Laplacian $-\nabla^2\rho$ (VSCC), implicit domains, and boolean combinations (`aim & elf`, `|`, `-`).
- **Two-Stage Inspect & Target Workflows**: Inspect any partition (`part.describe(wf)`) to examine atomic, non-nuclear (NNA), ELF core/valence/lone-pair, or `aim+elf` basins before targeting named fragments upfront (`basin_groups=...`) or post-hoc (`res.group(...)`).
- **Delocalization & Population Fluctuations**: Partition-agnostic $\lambda(A)$, $\delta(A,B)$, population variance $\sigma^2(\Omega_A)$, relative fluctuation $\lambda_F$, and inter-basin covariance $\mathrm{Cov}(\Omega_A, \Omega_B)$ via `wf.integrate_basins(part)` or any IQA `Results` (AIM, ELF, AIM$\cap$ELF, fragments).
- **Scaled Two-Electron & DFT/2-RDM Engines**:
  - Classical Coulomb $J_{AB}$ via continuous-cell Direct solver or Flatiron **FMM3D** (`backend="auto"`), with $O(N_{\text{cells}} \log N_{\text{cells}})$ CSR near-field graphs and batched `DGEMM`.
  - Exact HF/KS determinant exchange $X_{AB}$ with built-in Löwdin Pipek–Mezey localization (or pre-localized PySCF orbitals), energy-audited pair screening, and two-regime support-sparse FMM3D.
  - **DFT-IQA** implementing Francisco, Casals-Sainz, Rocha-Rinza, and Martín Pendás (*Theor. Chem. Acc.* 135, 2016) via **Libxc**.
  - **Correlated 2-RDM & Active-Space CAS IQA** (`n_core` + compact active-space RDMs) via exact indefinite `DSYEV` factorization.
- **Fat-Node & Cluster Parallelism**: OpenMP shared-memory parallelism plus hybrid MPI + OpenMP distribution across cells, basins, orbital pairs, and 2-RDM factors.

## Quick Start
```bash
# Install Python package (pass FMM3D_ROOT / LIBXC_ROOT for full acceleration & DFT-IQA)
CMAKE_ARGS="-DFMM3D_ROOT=/path/to/fmm3d -DLIBXC_ROOT=/path/to/libxc" pip install .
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
