# librsbint

[![CI](https://github.com/rlaplaza-lab/librsbint/actions/workflows/ci.yml/badge.svg)](https://github.com/rlaplaza-lab/librsbint/actions/workflows/ci.yml)
[![coverage](https://raw.githubusercontent.com/rlaplaza-lab/librsbint/main/.github/badges/coverage.svg)](https://github.com/rlaplaza-lab/librsbint/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://rlaplaza-lab.github.io/librsbint/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

CPU-only real-space basin integration and Interacting Quantum Atoms (IQA)
energy-decomposition engine supporting QTAIM, ELF (exact analytic gradients),
boolean intersections (`aim+elf`), disconnected domains, Hartree-Fock,
Francisco et al. (2016) DFT-IQA via Libxc, and correlated / active-space CAS
2-RDM wavefunctions. Fortran 2008/2018 core with a stable `ISO_C_BINDING` C ABI,
Python 3 bindings, OpenMP + hybrid MPI parallelism, built-in Löwdin Pipek–Mezey
MO localization, and optional FMM3D acceleration.
All internal quantities are in atomic units (bohr, hartree, elementary charge $e$).
**[Documentation](https://rlaplaza-lab.github.io/librsbint/)** covers quickstart
recipes, API reference, parallelism, HDF5 schemas, conventions, and theory.

```bash
# Build & install Python package (pass FMM3D_ROOT / LIBXC_ROOT for full acceleration & DFT-IQA):
CMAKE_ARGS="-DFMM3D_ROOT=/path/to/fmm3d -DLIBXC_ROOT=/path/to/libxc" pip install .

# Or build native Fortran library & run ctest:
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j && ctest --test-dir build --output-on-failure
```

## Python

### 1. Unified Wavefunction Loading & Partition-First IQA (AIM, ELF, AIM+ELF)
```python
import librsbint as lr

# Load .wfn, .wfx, .fchk, .molden (ORCA/PySCF/Psi4), .h5, PySCF, Psi4, or raw NumPy DMs:
with lr.load("h2o.fchk") as wf, wf.partition("aim") as part:
    res = wf.run_iqa(part, method="dft", functional="pbe0", quality="standard")
    print(res.summary_table())
    print(res.interaction_table(units="kcal/mol"))
    res.to_hdf5("h2o_pbe0_iqa.h5")

# Reload saved HDF5 archives later for post-hoc fragment analysis:
res = lr.Results.from_hdf5("h2o_pbe0_iqa.h5")
frag = res.group({"O": ["O1"], "H_pair": ["H*"]})
print(frag.interaction("O", "H_pair", units="kcal/mol"))
```

### 2. Inspect Partitions & Target Fragments (Metal–Ligand AIM, Non-Atomic ELF)
```python
from pyscf import dft, gto
import librsbint as lr

mol = gto.M(atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11", basis="def2-svp", unit="Bohr", verbose=0)
mf = dft.RKS(mol, xc="pbe0").run()

with lr.from_pyscf(mol, mf) as wf, wf.partition("elf") as elf_part:
    # Stage 1: inspect discovered basins (IDs, labels, synaptic types, coords, nearest atoms)
    report = elf_part.describe(wf)
    print(report.summary_table())

    # Stage 2: target specific basins upfront (unmapped="rest" keeps all electrons)
    lone_pairs = report.select(category="monosynaptic")
    groups = report.make_groups({"LonePairs": lone_pairs}, unmapped="rest")
    res = wf.run_iqa(elf_part, method="hf", quality="standard", basin_groups=groups)
    print(res.interaction("LonePairs", "rest", units="kcal/mol"))
```

### 3. Delocalization Indices, Population Variance, & Covariance (Any Partition)
```python
# Works identically for AIM/QTAIM, ELF, AIM+ELF, or arbitrary scalar fields (no 2e IQA needed):
with lr.from_pyscf(mol, mf) as wf, wf.partition("aim") as part:
    basins = wf.integrate_basins(part, quality="standard")
    print(basins.delocalization_table())  # N, lambda(A), sigma^2, lam_F, delta(A,B), Cov(A,B)
    print(basins.covariance_matrix)       # Cov(A,A) = sigma^2(A), Cov(A,B) = -0.5 * delta(A,B)

# The same properties & table are also on every IQA Results object (including grouped fragments):
#   res.delocalization_table(), res.variance, res.relative_fluctuation, res.covariance_matrix
# For ELF synaptic classification (C, V(X,Y), V(X)) + optional QTAIM ∩ ELF polarity:
#   elf = wf.integrate_elf(include_qtaim_intersection=True)
```

## C

`#include "librsbint.h"` — opaque 64-bit integer handles (`librsbint_handle_t`).
Status `0` (`LIBRSBINT_OK`) is success; retrieve diagnostics via `librsbint_last_error()`.

```c
#include "librsbint.h"

librsbint_init();
int32_t z[2] = {1, 1};
double q[2] = {1.0, 1.0};
double xyz[6] = {0.0, 0.0, -0.7, 0.0, 0.0, 0.7};
librsbint_handle_t sys = 0;
librsbint_create_system(2, z, q, xyz, 0.0, 1, &sys);
double v_nn = 0.0;
librsbint_system_nuclear_repulsion(sys, &v_nn);
librsbint_destroy_handle(sys);
librsbint_finalize();
```

## Optional Dependencies & Parallelism

- **OpenMP + Hybrid MPI**: enabled by default; set `OPENBLAS_NUM_THREADS=1` alongside `OMP_NUM_THREADS`. On fat multi-core nodes (32–128 cores), run hybrid MPI+OpenMP (e.g., `mpiexec -n 8` × `OMP_NUM_THREADS=8`); see [docs/parallel.md](docs/parallel.md).
- **Libxc** (`-DLIBXC_ROOT=...`): enables `method="dft"` (`"dft_pendas2016"`).
- **FMM3D** (`-DFMM3D_ROOT=...`): enables fast multi-density `backend="fmm"` far-field Coulomb/exchange (`backend="auto"` uses FMM3D when built and falls back to `"direct"` otherwise).
- **libmolsymm** (`-DMOLSYMM_ROOT=...` for native Fortran/C; installed automatically via PyPI for Python): powers all point-group detection, orbit auditing, symmetrization, and default-on symmetry-reduced 1e/2e IQA (`use_symmetry=True`).

## License

MIT
