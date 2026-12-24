# librsbint

[![CI](https://github.com/rlaplaza-lab/librsbint/actions/workflows/ci.yml/badge.svg)](https://github.com/rlaplaza-lab/librsbint/actions/workflows/ci.yml)
[![coverage](https://raw.githubusercontent.com/rlaplaza-lab/librsbint/main/.github/badges/coverage.svg)](https://github.com/rlaplaza-lab/librsbint/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://rlaplaza-lab.github.io/librsbint/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

CPU-only real-space basin integration and Interacting Quantum Atoms (IQA)
energy-decomposition engine supporting QTAIM, ELF (exact analytic gradients),
boolean intersections, disconnected domains, Hartree-Fock, Francisco et al.
(2016) DFT-IQA via Libxc, and correlated 2-RDM wavefunctions (CASSCF, MP2).
Fortran 2008/2018 core with a stable `ISO_C_BINDING` C ABI, Python 3 bindings,
OpenMP shared-memory parallelism, optional MPI, and optional FMM3D acceleration.
All quantities are in atomic units (bohr, hartree, elementary charge $e$).
**[Documentation](https://rlaplaza-lab.github.io/librsbint/)** covers theory,
conventions, HDF5 schemas, and APIs.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j && ctest --test-dir build --output-on-failure
# or build & install Python package via scikit-build-core:
pip install .
```

## Python

### Supported Inputs (`.wfn`, `.wfx`, `.fchk`, `.molden`, PySCF, Psi4, Density Matrices)
```python
import librsbint as lr

# Load directly from files (.wfn, .wfx, .fchk, .molden, .molden.input, .h5):
with lr.load("h2o.wfx") as wf:  # or from_wfn / from_fchk / from_molden / from_hdf5
    with lr.Partition.qtaim(wf.system, wf.basis, wf.state) as qtaim:
        res = lr.run_iqa(wf.system, wf.basis, wf.state, qtaim, method="hf")

# Or directly in memory from PySCF, Psi4, or raw NumPy density matrices:
#   lr.from_pyscf(mol, mf)              # RHF/UHF/RKS/UKS/CASSCF/MP2 or raw AO dm
#   lr.from_psi4(psi4_wfn)              # Psi4 Wavefunction or raw AO dm override
#   lr.from_density_matrix(z, xyz, basis, dm)
```

### QTAIM HF / DFT-IQA & Correlated 2-RDM
```python
from pyscf import dft, gto
import librsbint as lr

mol = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", basis="sto-3g", unit="Bohr", verbose=0)
mf = dft.RKS(mol, xc="406").run()  # Libxc PBE0 (ID 406)

with (
    lr.from_pyscf(mol, mf) as wf,
    lr.Partition.qtaim(wf.system, wf.basis, wf.state) as qtaim,
):
    res = lr.run_iqa(
        wf.system, wf.basis, wf.state, qtaim,
        method="dft_pendas2016", functional="pbe0", backend="fmm",
    )
    print(res.totals)
    res.to_hdf5("h2_pbe0_iqa.h5")
```

### ELF Basin Integration & Silvi Population-Variance Analysis
```python
from pyscf import gto, scf
import librsbint as lr

mol = gto.M(atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11", basis="6-31g", unit="Bohr", verbose=0)
mf = scf.RHF(mol).run()
lr.export_pyscf_state(mol, mf, "h2o.h5")

with (
    lr.System.from_hdf5("h2o.h5") as sys_obj,
    lr.GaussianBasis.from_hdf5("h2o.h5") as bas_obj,
    lr.ElectronicState.from_hdf5("h2o.h5") as st_obj,
):
    elf = lr.integrate_elf(
        sys_obj, bas_obj, st_obj,
        include_iqa=True, include_qtaim_intersection=True,
    )
    print(elf.summary_table())       # C(O), V(O,H), V(O) populations, sigma^2, lam_F, volume
    print(elf.covariance_matrix)     # inter-basin Silvi covariance matrix
    print(elf.qtaim_elf_populations) # Raub-Jansen QTAIM ∩ ELF atomic bond polarity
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

- **OpenMP**: enabled by default; set `OPENBLAS_NUM_THREADS=1` alongside `OMP_NUM_THREADS` to avoid BLAS oversubscription.
- **Libxc** (`-DLIBXC_ROOT=...`): enables `method="dft_pendas2016"` (LDA, GGA, meta-GGA, global hybrids).
- **FMM3D** (`-DFMM3D_ROOT=...`): enables multi-density `backend="fmm"` far-field Coulomb acceleration; `backend="direct"` is always available.
- **MPI**: auto-detected when a Fortran `mpi` module is available.

## License

MIT
