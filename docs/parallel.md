# Parallelism, Threading, and Performance Guide

`librsbint` is CPU-only and uses a two-level OpenMP + MPI parallel design with built-in occupied MO localization, energy-audited support sparsity, precomputed CSR near-field graphs, and deterministic reduction options.

## 1. OpenMP Shared-Memory Design
- **Screened AO/MO evaluation**: Active shells are screened per octree cell AABB before contracting against occupied MO factors ($O(n_{\text{act}} N_{\text{occ}})$ instead of dense $O(N_{\text{ao}}^2)$).
- **Batched gradient flow**: RK45 steepest-ascent trajectories are evaluated simultaneously across all boundary/stencil points in each cell.
- **Thread-local accumulation**: Quadrature loops, CSR near-field sweeps, semilocal Libxc evaluations, and basin reductions use per-thread buffers and deterministic reductions—zero atomics in inner loops.
- **Thread safety & BLAS clamping**:
  - `libxc` evaluations reuse per-functional thread-safe descriptors cleanly inside OpenMP regions.
  - Native Cell-Level Octree FMM (`octree_fmm`) uses pure OpenMP level-parallel M2M/M2L/L2L and batched BLAS-3 `DGEMM` with zero mutable `SAVE` state.
  - `src/core/blas_threads.c` automatically clamps OpenBLAS/BLIS/MKL thread pools to 1 inside OpenMP regions to prevent oversubscription (still export `OPENBLAS_NUM_THREADS=1` / `MKL_NUM_THREADS=1` on HPC nodes for deterministic pinning).

## 2. Scaling on Single Fat Nodes (32–128+ Cores) & Multi-Node Clusters
On multi-core fat nodes and clusters, **hybrid MPI + OpenMP** reduces thread synchronization and per-rank memory overhead while achieving near-linear strong scaling (e.g., on CSIC Drago 32-core nodes, `2 MPI × 16 OpenMP` on naphthalene reaches **4.83×** over 4 cores in `39.6 s`, and `4 MPI × 8 OpenMP` on 24-atom caffeine reaches **99.3% efficiency** from 16 to 32 cores in `247.5 s` with lower peak RSS than pure OpenMP):

```bash
# Example: 32-core node -> 4 MPI ranks x 8 OpenMP threads (single-threaded BLAS)
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
mpiexec -n 4 python run_tm_iqa.py
```

How work is distributed across MPI ranks:
- **HF/KS exchange $X_{AB}$**: Active localized orbital pairs are sorted descending by support size and cyclically balanced across ranks, followed by a single $M \times M$ `MPI_Allreduce`.
- **Classical Coulomb $J_{AB}$**: Source basins $B$ and CSR near-field cell pairs are distributed across ranks.
- **One-electron, semilocal XC, and 2-RDM factors**: Distributed across cells / factors with minimal collective reduction.

Restrict final HDF5/summary writes to rank 0 using `lr.mpi_rank_size()`:
```python
rank, nprocs = lr.mpi_rank_size()
if rank == 0:
    res.to_hdf5("complex_iqa.h5")
    print(res.summary_table())
```

### Slurm Batch Script Template (Single 64-Core Fat Node)
```bash
#!/bin/bash
#SBATCH --job-name=tm-iqa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

srun python run_tm_iqa.py
```

### HPC Compiler & Build Presets
`librsbint` ships [CMakePresets.json](https://github.com/rlaplaza-lab/librsbint/blob/main/CMakePresets.json) and `scripts/build_deps.sh` for non-root cluster builds across GNU (`gfortran`), Intel oneAPI (`ifx`/`ifort` + MKL), Cray (`ftn`), LLVM Flang, and NVHPC:
- `FindLibxc.cmake` and `FindMolsymm.cmake` automatically honor `LIBXC_ROOT`, `MOLSYMM_ROOT`, `EBROOTLIBXC` (EasyBuild), `CONDA_PREFIX`, `SPACK_VIEW`, and `pkg-config`, and support both shared and static libraries.
- Native Cell-FMM requires no external library. Pass `-DLIBRSBINT_REQUIRE_MPI=ON -DLIBRSBINT_REQUIRE_LIBXC=ON` (enabled automatically in `--preset hpc-gnu` and `--preset hpc-intel`) so misconfigured module environments fail fast at configure time.

## 3. MO Localization, Screening, and PySCF Interoperability
- By default (`localize_mos=True`, `eps_screen=1e-6` Eh), `librsbint` applies built-in **Löwdin Pipek-Mezey** orthogonal localization to the occupied space before computing $X_{AB}$ (unitary invariance guarantees exact $X_{AB}$, $\rho$, $\lambda(A)$, $\delta(A,B)$) and uses energy-audited Young $L^1$–$L^2$ pair screening plus sub-domain FMM on active cells and basins.
- If your orbitals are **already localized in PySCF** (e.g. `pyscf.lo.PM`, `pyscf.lo.IBO`, `pyscf.lo.Boys`), pass `localize_mos=False` to preserve your exact PySCF localized orbitals directly.
- Pass `eps_screen=0.0` for completely unscreened reference runs.
- For large transition metal complexes where full atom-by-atom resolution of outer ligands is unnecessary, pass `basin_groups` to `run_iqa(...)` to merge basins into logical fragments (Metal, ligands, substrate) *before* 2e integration, reducing FMM work proportionally to $M_{\text{frag}} / M_{\text{atom}}$.
- For CASSCF wavefunctions with many inactive core orbitals, pass `n_core=<n_inactive>` with active-space `(n_act, n_act)` and `(n_act, n_act, n_act, n_act)` RDMs to avoid $O(N_{\text{mo}}^6)$ full-space factorization.

## 4. Memory Budgeting on Fat Nodes vs Constrained CPUs
`choose_fmm_batch_nd` (`src/core/timers.f90`) and dynamic Cell-FMM workspace sizing cap simultaneous multi-density batch width `nd` against `max_memory_mb` (default 4096 MiB, `fmm_batch_cap=32`). Increase `max_memory_mb` (e.g., `16384` or `32768`) on high-RAM fat nodes via `run_iqa(..., max_memory_mb=16384)` for wider Cell-FMM batches; lower it on small laptops/CI runners. Detailed per-stage timings (`t_1e`, `t_coulomb`, `t_fmm_solve`, `t_nearfield`, `t_localize`, `t_exchange`, `t_xc`, `n_pairs_total`, `n_pairs_kept`, `n_fmm_calls`) are reported in `Results.diagnostics`.

## 5. Reproducible Build Mode
Building with `-DCMAKE_BUILD_TYPE=Reproducible` enforces `-fno-fast-math -ffp-contract=off -fprotect-parens -fno-unsafe-math-optimizations` and deterministic compensated reductions.
