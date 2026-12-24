# Parallelism, Threading, and Performance Guide

`librsbint` is strictly CPU-only and uses a two-level OpenMP + MPI parallel design with deterministic reduction options.

## 1. OpenMP Shared-Memory Design
- **Thread-local accumulation**: All quadrature loops, near-field cell-pair sweeps, and basin reductions allocate per-thread partial buffers `(nb, nb, nthreads)` and reduce deterministically after the parallel region—zero atomics in inner loops.
- **Scheduling**: Dynamic scheduling (`schedule(dynamic, 4)`) is used for adaptive gradient-flow trajectories and near-field octree cell pairs (where boundary cells carry heavier work); static chunked loops are used for uniform AO/density evaluations.
- **Thread safety**:
  - `libxc` evaluations allocate clean local `xc_func_type` structs per point batch.
  - `FMM3D` (`lfmm3d_s_c_p_vec`) uses internal OpenMP multithreading; `librsbint` invokes FMM3D outside outer OpenMP regions to prevent nested oversubscription.
  - The C ABI handle registry (`src/bindings/handles.f90`) is protected with `!$omp critical`.

## 2. Avoiding OpenMP / BLAS Oversubscription
When linking against threaded OpenBLAS or Intel MKL, set:
```bash
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
```
Because `librsbint` parallelizes across outer point chunks, octree cells, and FMM3D multipole passes, setting `OPENBLAS_NUM_THREADS=1` prevents thread contention during small AO/MO matrix contractions and LAPACK `DSYEV` calls.

## 3. Reproducible Build Mode
Building with `-DCMAKE_BUILD_TYPE=Reproducible` enforces:
- `-fno-fast-math -ffp-contract=off -fprotect-parens -fno-unsafe-math-optimizations`
- Deterministic pairwise/Kahan compensated summations (`librsbint_omp_utils`).
- Identical results across `OMP_NUM_THREADS=1` and `OMP_NUM_THREADS=2` within machine roundoff (`< 1e-12`).

## 4. MPI Distributed-Memory Strategy
- MPI support is auto-detected via `cmake/CheckMPIFortran.cmake` (verifying both `mpif90` and a compilable `mpi` Fortran module).
- When `HAVE_MPI=1`, `librsbint_mpi_context` initializes MPI cleanly (or adopts an existing `MPI_COMM_WORLD`) and provides deterministic `Allreduce` helpers for basin matrices and compensated sums.
- Recommended Python MPI workflow: launch with `mpiexec -n <P> python script.py`, run matching collective calls across ranks, and restrict final HDF5/summary writes to rank 0.

## 5. Memory Budgeting on Constrained CPUs
`choose_fmm_batch_nd` (`src/core/timers.f90`) automatically caps the simultaneous multi-density FMM3D batch size `nd` against a configurable memory ceiling (`max_mem_mb`, default 1536 MiB) using the measured per-point footprint ($64\cdot n_d \cdot N_q$ bytes for sources/potentials + FMM workspace). Peak RSS and wall-clock timers (`t_fmm_solve`, `t_nearfield`, `t_exchange`) are reported in `Results.diagnostics`.
