# Quickstart & Practical Recipes

This guide walks through installing `librsbint`, choosing grid settings, running HF/DFT/2-RDM IQA on molecules from PySCF, ORCA, Gaussian, or Psi4, and targeting specific atoms, ligands, or ELF basins.

---

## 1. Installation & Feature Check

### Prebuilt Wheels (Linux x86_64/aarch64 & macOS Apple Silicon/Intel)
Prebuilt `py3-none-*` wheels bundle **OpenMP, native Cell-FMM, Libxc, and libmolsymm** out of the box (no MPI, since MPI fabrics are cluster-specific):
```bash
pip install librsbint
```

### Building from Source on HPC Clusters (with Cluster MPI + Native SIMD)
On multi-core HPC nodes and clusters, build from source against your site's MPI, BLAS/LAPACK (OpenBLAS / MKL / Cray LibSci), and native CPU instruction set (`-march=native` / `-xHost`):
```bash
# 1. Build Libxc + libmolsymm into a local prefix (no root required):
ARCH_FLAGS="-march=native" ./scripts/build_deps.sh .deps/local

# 2. Build & install Python package against cluster MPI + Libxc + libmolsymm:
CMAKE_ARGS="-DLIBXC_ROOT=$PWD/.deps/local -DMOLSYMM_ROOT=$PWD/.deps/local \
  -DLIBRSBINT_MARCH_NATIVE=ON -DLIBRSBINT_REQUIRE_OPENMP=ON \
  -DLIBRSBINT_REQUIRE_MPI=ON -DLIBRSBINT_REQUIRE_LIBXC=ON \
  -DLIBRSBINT_REQUIRE_MOLSYMM=ON" \
  pip install --no-build-isolation --no-binary librsbint .

# Or build the native Fortran/C library using curated CMakePresets.json:
LIBXC_ROOT=$PWD/.deps/local MOLSYMM_ROOT=$PWD/.deps/local cmake --preset hpc-gnu
cmake --build --preset hpc-gnu
# (Use --preset hpc-intel for Intel oneAPI ifx/icx + MKL)
```
Verify what your build has enabled:
```python
import librsbint as lr

print(lr.build_summary())
print(lr.features())         # {'openmp': True, 'mpi': ..., 'libxc': True, 'molsymm': True, ...}
print(lr.mpi_rank_size())    # (rank, nprocs)
print(lr.omp_max_threads())
```
`backend="auto"` (the default in `run_iqa`) uses the built-in native Cell-Level Octree FMM (`"octree_fmm"`). Pass `backend="direct"` for exact reference runs.

---

## 2. Five-Minute Recipes

### A. DFT-IQA from PySCF (with Built-In or PySCF Orbital Localization)
```python
from pyscf import dft, gto
import librsbint as lr

mol = gto.M(atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11", basis="def2-svp", unit="Bohr", verbose=0)
mf = dft.RKS(mol, xc="pbe0").run()

with lr.from_pyscf(mol, mf) as wf, wf.partition("aim") as part:
    res = wf.run_iqa(
        part,
        method="dft",              # alias for "dft_pendas2016"
        functional="pbe0",         # presets: lda, svwn, pbe, b3lyp, pbe0
        quality="standard",        # coarse | standard | tight
        localize_mos=True,         # built-in Lowdin Pipek-Mezey localization
        eps_screen=1e-6,           # energy-audited pair screening budget (Eh)
    )
    print(res.summary_table(units="hartree"))
    print(res.interaction_table(units="kcal/mol"))
    print(res.audit(expected_electrons=mol.nelectron, reference_e_total=mf.e_tot))
    res.to_hdf5("h2o_pbe0_iqa.h5")
```
If you already localized occupied orbitals in PySCF (`pyscf.lo.PM`, `pyscf.lo.IBO`, or `pyscf.lo.Boys`), pass `localize_mos=False` so `librsbint` uses your orbitals verbatim.

### B. From ORCA, Gaussian, AIMAll, or Psi4
- **ORCA**: run `orca_2mkl complex -molden`, then load `complex.molden.input`:
  ```python
  with lr.load("complex.molden.input") as wf, wf.partition("aim") as part:
      res = wf.run_iqa(part, method="dft", functional="b3lyp", quality="standard")
  ```
- **Gaussian**: run `formchk complex.chk complex.fchk`, then `lr.load("complex.fchk")` (pass `density="mp2"` or `"scf"` to `lr.from_fchk(...)` for relaxed densities).
- **AIMAll / AIMPAC**: `lr.load("complex.wfx")` or `lr.load("complex.wfn")`.
- **Psi4**: `with lr.from_psi4(wfn) as wf: ...`.

### C. Metal–Ligand Fragment IQA & Two-Stage HPC Workflow
For large transition metal complexes (50–100+ atoms), inspecting basins first and grouping outer ligands into fragments shrinks Coulomb FMM work proportionally to $M_{\text{frag}} / M_{\text{atom}}$:

```python
import librsbint as lr

# Stage 1 (fast — login node or interactive script): inspect basins before 2e IQA
with lr.load("tm_complex.molden.input") as wf, wf.partition("aim") as part:
    report = part.describe(wf)                 # instant attractor & nuclear audit
    print(report.summary_table(units="angstrom"))
    report.to_json("basins_report.json")       # reload later via PartitionReport.from_json(...)

    # Group by 0-based atom indices; NNAs/remaining atoms handled explicitly
    groups = report.group_by_atoms(
        {"Fe": [0], "CO_ax": [1, 2], "Cp": range(3, 13)},
        unmapped="rest",                       # "error" (default), "rest", or "individual"
    )
    groups.to_json("fragments.json")
```

```python
# Stage 2 (fat compute node, e.g. mpiexec -n 8 with OMP_NUM_THREADS=8, OPENBLAS_NUM_THREADS=1)
import librsbint as lr

rank, nprocs = lr.mpi_rank_size()
groups = lr.BasinGroups.from_json("fragments.json")

with lr.load("tm_complex.molden.input") as wf, wf.partition("aim") as part:
    res = wf.run_iqa(
        part,
        method="dft",
        functional="pbe0",
        quality="tight",
        max_memory_mb=16384,
        basin_groups=groups,
    )
    if rank == 0:
        res.to_hdf5("tm_complex_frag_iqa.h5")
```

```python
# Stage 3 (laptop post-processing — zero recomputation!)
import librsbint as lr

res = lr.Results.from_hdf5("tm_complex_frag_iqa.h5")
print(res.summary_table(units="hartree"))
print(res.interaction_table(units="kcal/mol"))
print(res.interaction("Fe", "CO_ax", units="kcal/mol"))
# Or regroup an atomic HDF5 archive into new fragments post-hoc:
# alt = res_atomic.group({"Metal": ["Fe1"], "Ligands": ["C*", "O*", "H*"]}, unmapped="rest")
```

### D. Targeting Non-Atomic ELF or AIM ∩ ELF Basins
In ELF partitions, core basins (`C(X)`), lone pairs (`V(X)_i`), and bond basins (`V(X,Y)`) do not match atoms 1:1. Inspect the partition table first, then target basins by label, glob pattern, or synaptic category:
```python
with lr.load("h2o.fchk") as wf, wf.partition("elf") as elf_part:
    with wf.grid(elf_part, quality="coarse") as grid:
        report = elf_part.describe(wf, grid=grid)
        print(report.summary_table())

        lone_pairs = report.select(category="monosynaptic")
        groups = report.make_groups({"LonePairs": lone_pairs}, unmapped="rest")
        res = wf.run_iqa(elf_part, grid=grid, method="hf", basin_groups=groups)
        print(res.interaction("LonePairs", "rest", units="kcal/mol"))
```

### E. Active-Space CASSCF 2-RDM (`n_core > 0`)
Avoid building an $N_{\text{mo}}^4$ 2-RDM by passing only the compact active-space RDMs and `n_core=mc.ncore`:
```python
from pyscf import gto, mcscf, scf
import librsbint as lr

mol = gto.M(atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11", basis="def2-svp", unit="Bohr", verbose=0)
mf = scf.RHF(mol).run()
mc = mcscf.CASSCF(mf, 6, 6).run()
dm1_act, dm2_act = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)

with lr.from_pyscf(mol, mc) as wf, wf.partition("aim") as part:
    res = wf.run_iqa(
        part,
        method="rdm",
        n_core=int(mc.ncore),
        dm1_mo=dm1_act,
        dm2_mo=dm2_act,
        quality="standard",
    )
```

### F. Fast Delocalization Indices & Covariances (Any Partition, No 2e IQA)
Localization/delocalization indices, population variances $\sigma^2(\Omega_A)$, relative fluctuations $\lambda_F$, and covariances $\mathrm{Cov}(\Omega_A, \Omega_B)$ work identically on **AIM, ELF, AIM $\cap$ ELF, or any scalar-field partition**:
```python
with lr.load("complex.fchk") as wf, wf.partition("aim") as part:
    basins = wf.integrate_basins(part, quality="standard")  # 1e + overlaps only (fast)
    print(basins.summary_table())
    print(basins.delocalization_table(min_deloc=0.05))
    basins.to_hdf5("aim_deloc.h5")
```
Any IQA `Results` object (including grouped fragments from `res.group(...)`) exposes the exact same `res.delocalization_table()`, `res.variance`, `res.relative_fluctuation`, and `res.covariance_matrix`.

### G. Periodic Systems (0D/1D/2D/3D PBC, VASP / QE / PySCF-PBC)
```python
# 1. Periodic HF/DFT-IQA directly from PySCF-PBC (KRHF/KRKS, 3D crystals or 2D slabs):
with lr.from_pyscf_pbc(cell, kmf) as pwf, pwf.partition("aim") as part:
    res = pwf.run_pbc_iqa(part, method="hf", exxdiv="ewald")
    print(res.summary())

# 2. Fast Yu-Trinkle Bader/ELF grid integration from VASP / QE / Gaussian .cube / .xsf:
with lr.from_vasp("CHGCAR", aeccar0="AECCAR0", aeccar2="AECCAR2") as pwf:
    yt = pwf.yt_integrate()
    print(yt.summary())
```

---

## 3. Choosing Grid Quality & Auditing Convergence

| Preset (`quality=`) | `atol` | `rtol` | `max_depth` | `max_points` | `rule_order` | Recommended Use |
|---|---|---|---|---|---|---|
| `"coarse"` | `2e-3` | `1e-3` | `4` | `20,000` | `3` | Quick exploration, basin inspection, debugging |
| `"standard"` | `1e-5` | `1e-6` | `8` | `300,000` | `4` | Default production AIM/ELF/IAE IQA (sub-mHa accuracy) |
| `"tight"` | `1e-7` | `1e-8` | `8` | `1,000,000` | `6` | All-electron heavy atoms, 3rd-row ELF cores, benchmark IQA |

Any individual parameter overrides the preset, e.g. `quality="standard", max_points=500_000, rule_order=5` for large polyatomics (`≥ 12` atoms), where `rule_order=5` halves the octree cell count for **1.5–2.2× faster wall times** at comparable accuracy.

Always check `res.audit(expected_electrons=..., reference_e_total=...)`:
- **`assembly_residual`**: internal IQA identity $|\sum_A E_{\text{self}}^A + \sum_{A<B} E_{\text{inter}}^{AB} - E_{\text{components}}|$ — should always be $< 10^{-11}\,E_h$.
- **`electrons_err`**: $|N_{\text{integrated}} - N_{\text{exact}}|$ — if larger than $\sim 10^{-3}\,e$, increase `max_depth` and `max_points` (especially around heavy all-electron nuclei).
- **`unassigned_electrons`**: quadrature weight on ambiguous/unclassified points — should be $< 10^{-4}\,e$.
- **`tail_electrons`**: density outside the finite bounding box — should be $< 10^{-5}\,e$.
- **`kinetic_gauge_diff`**: $|\sum_A T_A(\tau) - \sum_A K_A(\nabla^2\rho)|$ — checks zero-flux boundary integration quality on QTAIM basins.

---

## 4. Common Pitfalls & Troubleshooting

- **Slow performance on multi-core CPUs**: Always set `OPENBLAS_NUM_THREADS=1` (and `MKL_NUM_THREADS=1`) when using OpenMP/MPI, otherwise BLAS threads fight OpenMP threads. On 32–128 core fat nodes, prefer hybrid MPI+OpenMP (`mpiexec -n 8` × `OMP_NUM_THREADS=8`). See [Parallelism & Performance](parallel.md).
- **`Total N` slightly below `N_elec` on heavy all-electron atoms**: Tight $1s$ nuclear cusps need deeper octree refinement (`quality="tight"` or `max_depth=7..8`).
- **`ValueError: Unmapped basins in ...`**: Raised intentionally when a named `basin_groups` dict omits a basin (such as an H atom, an ELF lone pair, or an AIM non-nuclear attractor) so electrons are never silently dropped. Add the basin explicitly or pass `unmapped_basins="rest"` / `"individual"`.
- **`ValueError: Partition 'aim+elf' has no standalone attractors`**: Common-refinement partitions only materialize composite basins on classified quadrature points; pass `grid=grid` or `include_1e=True` to `part.describe(wf, ...)`.
- **`ValueError: ... exceeding max_basins=256`**: Pass a larger `max_basins=` (e.g. `max_basins=1024`) for large complexes or `aim+elf` refinements.
- **Upfront vs. post-hoc DFT-IQA grouping**: For HF and 2-RDM, `run_iqa(..., basin_groups=...)` and `res.group(...)` are identical. For Francisco (2016) DFT-IQA, upfront grouping scales per fragment ($\lambda_F = E_{xc,\text{semi}}^F / X_{FF}$), whereas post-hoc `res.group(...)` sums atomic-scaled $\lambda_A X_{AB}$ terms.
