# librsbint

CPU-only real-space basin integration and Interacting Quantum Atoms (IQA) energy-decomposition engine written in Fortran 2008/2018 with a stable `ISO_C_BINDING` C ABI (`include/librsbint.h`) and Python 3 (`cffi`) bindings.

## Capabilities
- **Arbitrary 3D Real-Space Basins**: QTAIM ($\nabla\rho$), Electron Localization Function ($\nabla\eta$, exact analytic gradients), analytic implicit domains, disconnected regions, and boolean basin combinations (`intersection`, `union`, `difference`, `common_refinement`).
- **Adaptive Quadrature & Singularities**: Tensor-product Gauss-Legendre octree quadrature, 6-pyramid Duffy nuclear singularity treatment, continuous-cell near-field Coulomb quadrature, and a posteriori finite-domain tail audits.
- **One- & Two-Electron Pathways**:
  - Populations, basin volumes, kinetic energies ($\tau$ & Laplacian gauge), $V_{en}$, dipoles, Silvi ELF population variances $\sigma^2$, relative fluctuations $\lambda_F$, and QTAIM$\cap$ELF bond polarity.
  - Classical Coulomb $J_{AB}$ via continuous-cell Direct reference or Flatiron **FMM3D** (`lfmm3d_s_c_p_vec`).
  - Exact HF/KS determinant exchange $X_{AB}$, localization/delocalization indices, and unitary occupied-orbital rotation invariance.
  - **DFT-IQA** implementing Francisco, Casals-Sainz, Rocha-Rinza, and Martín Pendás (*Theor. Chem. Acc.* 135, 2016) via **Libxc**.
  - **Correlated 2-RDM IQA** via exact indefinite `DSYEV` MO-pair factorization (`CASSCF`, `MP2`, generic 2-RDM) with energy-audited screening and low-rank compression.

## Quick Build
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j && ctest --test-dir build --output-on-failure
# or Python wheel install:
pip install .
```

See [API Reference](api.md), [Theory](theory.md), and [Conventions](conventions.md) for details.
