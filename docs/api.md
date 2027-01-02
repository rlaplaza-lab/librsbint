# Public API Reference (C ABI and Python)

## 1. Stable C ABI (`include/librsbint.h`)
All public C functions use explicit fixed-width types (`int32_t`, `int64_t`, `double`), opaque 64-bit integer handles (`librsbint_handle_t`), and return `int32_t` status codes (`0 = LIBRSBINT_OK`). Fortran `STOP` is never invoked across the ABI; retrieve error messages via `librsbint_last_error`.

### Key Entry Points
- **Lifecycle & Introspection**: `librsbint_init`, `librsbint_finalize`, `librsbint_version`, `librsbint_features`, `librsbint_build_summary`, `librsbint_libxc_version`, `librsbint_mpi_rank_size`, `librsbint_omp_max_threads`, `librsbint_last_error`, `librsbint_destroy_handle`, `librsbint_active_handles`.
- **Model Construction**: `librsbint_create_system`, `librsbint_create_basis`, `librsbint_create_state`, `librsbint_state_set_mos`.
- **Fields**: `librsbint_eval_ao`, `librsbint_eval_density_fields`.
- **Partitions & Topology**: `librsbint_create_partition_qtaim`, `librsbint_create_partition_elf`, `librsbint_create_partition_field`, `librsbint_create_partition_implicit`, `librsbint_create_partition_boolean`, `librsbint_classify_points`, `librsbint_find_critical_points`.
- **Quadrature & Integrals**: `librsbint_build_quadrature_electronic`, `librsbint_quadrature_info`, `librsbint_integrate_1e`, `librsbint_basin_overlaps`, `librsbint_direct_coulomb`, `librsbint_coulomb_matrix`, `librsbint_hf_exchange`.
- **Full IQA Runners**:
  - `librsbint_run_hf_iqa(...)` — exact HF-IQA decomposition.
  - `librsbint_run_dft_iqa(...)` — Francisco et al. (2016) DFT-IQA with Libxc functional IDs and explicit global-hybrid scaling.
  - `librsbint_run_rdm2_iqa(...)` — correlated 2-RDM factorized IQA (CASSCF, MP2, generic 2-RDM).
  - `librsbint_run_cas_rdm2_iqa(...)` — exact active-space separated CAS 2-RDM IQA (Core–Core + Core–Active + compact $N_{\text{act}}^4$ Active–Active).
- **Scaling, Fragment Grouping, & Performance Telemetry**:
  - `librsbint_set_iqa_options(localize_mos, eps_screen, max_memory_mb, fmm_batch_cap)` — configures built-in Löwdin Pipek–Mezey MO localization, energy-audited Young/HLS pair screening, Cell-FMM workspace budget, and batch width.
  - `librsbint_set_advanced_options(cutcell_mode, rule_family, use_beta_spheres, use_tail_frusta, use_multipole_farfield, use_analytic_rowsum, isdf_mode, isdf_rank_factor)` — configures Saye (*Algoim*) cut-cells (`0=off, 1=implicit, 2=all`), interior rule family (`0=tensor_gl, 1=minimal`), nuclear $\beta$-spheres, exterior tail frusta, solid-harmonic basin multipoles, analytic ESP self-Coulomb row-sum, and ISDF/THC compression (`0=off, 1=auto, 2=on`; `-1` leaves any option unchanged).
  - `librsbint_set_basin_groups(n_raw, raw_ids, raw_map, n_groups)` — merges arbitrary raw basins into fragment/target groups *before* 2e integration (pass `n_raw=0` to clear).
  - `librsbint_get_last_perf(timings_out, counts_out)` — retrieves per-stage wall timings (`1e`, `coulomb`, `fmm_solve`, `nearfield`, `localize`, `exchange`, `xc`, `total`) and FMM/pair-screening counts.
- **Periodic Boundary Conditions (0D/1D/2D/3D)**: `librsbint_create_system_pbc`, `librsbint_basis_set_lattice`, `librsbint_create_state_bloch`, `librsbint_create_periodic_grid`, `librsbint_periodic_grid_set_tau`, `librsbint_periodic_grid_set_bloch`, `librsbint_create_state_from_grid`, `librsbint_create_partition_grid`, `librsbint_yt_integrate_grid`, `librsbint_bloch_delocalization`, `librsbint_pbc_ewald_coulomb`, `librsbint_pbc_hf_exchange`, `librsbint_pbc_semilocal_xc`.

---

## 2. High-Level Python API (`librsbint`)
All resource wrappers (`Wavefunction`, `System`, `GaussianBasis`, `ElectronicState`, `Partition`, `Grid`) implement Python context managers (`with ...:`) for deterministic handle cleanup.

### Unified Wavefunction & Density-Matrix Loaders

Every loader returns a `Wavefunction` context manager exposing `.system`, `.basis`, `.state`, optional `.dm1_mo` / `.dm2_mo`, `.metadata`, and `.to_hdf5(path)`. Every imported wavefunction is automatically audited against exact analytic AO overlap $S$ ($\mathrm{Tr}(D_\sigma S) = N_\sigma$ and $C_{\text{occ}}^T S C_{\text{occ}} = I$).

| Loader | Accepted Input | Notes |
|---|---|---|
| `lr.load(source, ...)` | Any supported file path, PySCF `(mol, mf_or_dm)`, or Psi4 `Wavefunction` | Auto-dispatches by file extension or object type |
| `lr.from_hdf5(path)` | Canonical `librsbint` HDF5 v0.1 (`.h5`, `.hdf5`) | Preserves system, basis, state, and optional 2-RDM |
| `lr.from_wfn(path, ...)` | AIMPAC `.wfn` | Uncontracted Cartesian primitives $s$–$g$; pass `n_alpha=` or `spin_types=` for open-shell `.wfn` if ambiguous |
| `lr.from_wfx(path, ...)` | AIMAll `.wfx` | Explicit alpha/beta spin channels; rejects ECP core EDFs unless `ignore_edf=True` |
| `lr.from_fchk(path, ...)` | Gaussian `.fchk` / `.fch` | `SP` shells, `5D`/`7F`/`9G` spherical & `6D`/`10F`/`15G` Cartesian; `density="auto"\|"mo"\|"scf"\|"mp2"\|"ci"\|"cc"` |
| `lr.from_molden(path, ...)` | Molden `.molden` / `.molden.input` / `.mld` | Supports PySCF, ORCA (`orca_2mkl -molden`), Psi4, Molpro; `dialect="auto"\|"standard"\|"orca"` |
| `lr.from_pyscf(mol, mf_or_dm, ...)` | PySCF `gto.Mole` + `RHF`/`UHF`/`ROHF`/`RKS`/`UKS`/`ROKS`/`CASSCF`/`MP2` or raw AO `dm` | Zero-temp-file in-memory import; accepts `(nao, nao)` total DM or `(dm_alpha, dm_beta)` |
| `lr.from_psi4(wfn, ...)` | Live `psi4.core.Wavefunction` or optional `dm=` / `dm_alpha=`, `dm_beta=` override | Converts Psi4 CCA/libint2 spherical & Cartesian ordering automatically |
| `lr.from_density_matrix(z, xyz, basis, dm, ...)` | Raw NumPy geometry, basis dict, and AO density matrix | Computes analytic overlap $S$ if omitted; recovers natural orbitals via Löwdin $S^{1/2}$ for idempotent DMs |

> **Density-Matrix-Only HF/DFT Exchange Policy**: When only an AO density matrix is supplied without MOs (`from_density_matrix`, `from_pyscf(mol, dm)`, `from_psi4(wfn, dm=...)`, `from_fchk(..., density="scf")`), one-electron observables (`N_A`, `T_A`, `V_en`, QTAIM, ELF) and classical Coulomb `J_AB` always work directly. If $D_\sigma$ is idempotent ($\|D_\sigma S D_\sigma - D_\sigma\|_\infty < 10^{-5}$), occupied natural orbitals are recovered automatically via Löwdin diagonalization so single-determinant HF/DFT-IQA works seamlessly. Non-idempotent correlated 1-RDMs are never silently treated as a single determinant unless `allow_non_idempotent_mos=True` is explicitly set.

### Unified Partition-First IQA Workflow (AIM, ELF, AIM+ELF, & Arbitrary Scalar Fields)

Construct any real-space partition via `wf.partition(field)` (or `Partition.from_field(wf, field)`) and pass it to `wf.run_iqa(part, ...)` (or `lr.run_iqa(wf, part, ...)`). The workflow is **identical** regardless of the underlying scalar field:

| `field` name | Underlying Scalar Field / Domain | Basin Labels |
|---|---|---|
| `"aim"` / `"qtaim"` / `"rho"` | Electron density $\rho(\mathbf{r})$ | `O1`, `H2`, ... |
| `"elf"` | Electron Localization Function $\text{ELF}(\mathbf{r})$ | `C(O1)`, `V(O1,H2)`, `V(O1)_1`, ... |
| `"aim+elf"` / `"qtaim+elf"` | Common refinement $\text{QTAIM} \cap \text{ELF}$ (Raub-Jansen) | `O1 ∩ C(O1)`, `O1 ∩ V(O1,H2)`, ... |
| `"rho_alpha"`, `"rho_beta"` | Spin-resolved densities $\rho_\alpha(\mathbf{r})$, $\rho_\beta(\mathbf{r})$ | `RHO_ALPHA(1)`, ... |
| `"tau"` | Positive kinetic-energy density $\tau(\mathbf{r})$ | `TAU(1)`, ... |
| `"neg_lap_rho"` / `"vscc"` | Negative Laplacian $-\nabla^2\rho(\mathbf{r})$ (Bader VSCCs) | `NEG_LAP_RHO(1)`, ... |
| `p1 & p2`, `p1 \| p2`, `p1 - p2` | Boolean common refinement, union, or difference | Composed automatically |

```python
import librsbint as lr

with lr.load("h2o.fchk") as wf:  # or from_pyscf / from_psi4 / from_wfx / from_molden / from_density_matrix
    for field in ("aim", "elf", "aim+elf"):
        with wf.partition(field) as part:
            res = wf.run_iqa(part, method="hf")
            print(res.summary_table())
            if field == "aim+elf":
                aim_proj = res.coarsen("aim")   # exact projection back to QTAIM
                elf_proj = res.coarsen("elf")   # exact projection back to ELF
```

### Quick Examples

#### From `.wfn` / `.wfx` / `.fchk` / `.molden`
```python
import librsbint as lr

# Auto-detects .wfn, .wfx, .fchk, .molden, .molden.input, or .h5
with lr.load("h2o.fchk") as wf, wf.partition("aim") as part:
    res = wf.run_iqa(part, method="hf")
    print(res.summary_table())

# Explicit format options (e.g., relaxed SCF density from .fchk or ORCA Molden)
with lr.from_fchk("h2o.fchk", density="scf") as wf_fchk:
    elf = wf_fchk.integrate_elf()

with lr.from_molden("calc.molden.input", dialect="orca") as wf_orca:
    wf_orca.to_hdf5("calc_canonical.h5")
```

#### Direct PySCF Wavefunction or Density Matrix (In-Memory)
```python
from pyscf import dft, gto
import librsbint as lr

mol = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", basis="sto-3g", unit="Bohr", verbose=0)
mf = dft.RKS(mol, xc="406").run()  # Libxc PBE0 (ID 406)

with lr.from_pyscf(mol, mf) as wf, wf.partition("aim") as part:
    res = wf.run_iqa(
        part,
        method="dft_pendas2016",
        functional="pbe0",
        backend="auto",
        atol=3e-4,
    )
    print(res.audit(expected_electrons=2.0, reference_e_total=mf.e_tot))
    res.to_hdf5("h2_pbe0_iqa_results.h5")

# Or pass a raw PySCF AO density matrix directly:
dm_ao = mf.make_rdm1()
with lr.from_pyscf(mol, dm_ao) as wf_dm, wf_dm.partition("elf") as part:
    res = wf_dm.run_iqa(part, method="hf")
```

#### Direct Psi4 Wavefunction or Density Matrix (In-Memory)
```python
import psi4
import librsbint as lr

mol = psi4.geometry("H 0 0 -0.7\nH 0 0 0.7\nunits bohr")
_, wfn = psi4.energy("scf/sto-3g", return_wfn=True)

with lr.from_psi4(wfn) as wf, wf.partition("aim+elf") as part:
    res = wf.run_iqa(part, method="hf")
```

#### Direct NumPy Density Matrix
```python
import librsbint as lr

with (
    lr.from_density_matrix(atomic_numbers, coords_bohr, basis_dict, dm_total) as wf,
    wf.partition("aim") as part,
):
    res = wf.run_iqa(part, method="hf")
```

### `run_iqa` Methods & Parameter Reference

| Category | Parameter | Default | Description |
|---|---|---|---|
| **Method** | `method` | `"hf"` | `"hf"`, `"dft"` (alias for `"dft_pendas2016"`), or `"rdm"` |
| | `functional` | `None` (`"pbe"`) | Libxc presets: `"lda"`, `"svwn"`, `"pbe"`, `"b3lyp"`, `"pbe0"` (or `func_ids`, `func_weights`, `exx_override`) |
| | `dm1_mo`, `dm2_mo`, `n_core` | `None`, `None`, `0` | MO 1-/2-RDM arrays; pass `n_core=mc.ncore` with compact active-space RDMs for large CASSCF |
| | `rdm_ordering`, `eig_tol`, `tol_invariant` | `"chemist"`, `1e-12`, `1e-6` | `"chemist"` or `"physicist"`; pass `tol_invariant=-1.0` for perturbative MP2 2-RDMs |
| **Grid & Accuracy** | `grid` | `None` | Optional pre-built `Grid` (reusable across `part.describe` and `run_iqa`) |
| | `quality` | `None` | Curated grid preset: `"coarse"`, `"standard"`, or `"tight"` (overridden by explicit `atol`/`rtol`/`max_depth`/`max_points`/`rule_order`) |
| | `atol`, `rtol`, `init_level` | `1e-5`, `1e-5`, `2` | Adaptive octree absolute/relative error tolerances and initial subdivision depth |
| | `max_depth`, `max_points`, `rule_order` | `8`, `300000`, `4` | Explicit octree depth cap, point budget, and Gauss–Legendre tensor order (`standard` defaults) |
| | `cutcell_mode`, `rule_family` | `"implicit"`, `"tensor_gl"` | Saye (*Algoim*) cut-cells (`"off"` \| `"implicit"` \| `"all"`) and interior rule (`"tensor_gl"` \| `"minimal"`) |
| | `use_beta_spheres`, `use_tail_frusta` | `True`, `False` | Certified nuclear Lebedev $\beta$-spheres (with exact $l \le 5$ spherical-harmonic Coulomb & FMM exclusion) and optional inverted-coordinate $\mathbb{R}^3$ tail frusta |
| | `duffy_order`, `nuclear_policy` | `6`, `"by_basin"` | Duffy nuclear quadrature order; `"by_basin"` or `"separate"` |
| | `max_basins` | `256` | Output buffer cap; raises `ValueError` if exceeded (never truncates silently) |
| **Scaling & Grouping** | `backend`, `eps_fmm` | `"auto"`, `5e-6` | `"auto"` selects the native Cell-Level Octree FMM (`"octree_fmm"`); pass `"direct"` for exact $O(N^2)$ reference |
| | `use_multipoles`, `use_analytic_rowsum` | `True`, `False` | Solid-harmonic ($L_{\max}=10$) far-field basin multipoles and optional Boys/MD analytic ESP self-Coulomb row-sum |
| | `isdf_mode`, `isdf_rank_factor` | `"auto"`, `8.0` | Randomized ISDF/THC exchange & 2-RDM compression (`"off"` \| `"auto"` \| `"on"`; auto when $N_{\text{occ}}>20$ or $n_{\text{pair}}>250$) |
| | `localize_mos`, `eps_screen` | `True`, `1e-6` | Built-in Löwdin Pipek–Mezey localization (`False` keeps PySCF `lo.PM`/`IBO`/`Boys`) and Young/HLS pair screening budget (Eh; `0.0` disables) |
| | `max_memory_mb`, `fmm_batch_cap` | `4096`, `48` | Per-rank Cell-FMM workspace budget and wide-batch `nd` cap |
| | `basin_groups`, `unmapped_basins` | `None`, `"error"` | `BasinGroups`, named dict `{"Fe": ["Fe1"], ...}`, `{id: gid}`, or `[[id, ...]]`; unmapped policy `"error"` \| `"rest"` \| `"individual"` |

Non-QTAIM DFT-IQA requires `allow_experimental_non_atomic=True`. Runtime helpers `lr.features()`, `lr.build_summary()`, `lr.mpi_rank_size()`, and `lr.omp_max_threads()` expose build features and active MPI/OpenMP configuration.

---

### `Results` Reference (Atomic Units Internally, Flexible Display Units)

All NumPy arrays stored on `Results` are strictly in **atomic units** (bohr, Hartree $E_h$, elementary charge $e$). Display and query methods (`summary_table`, `interaction_table`, `interaction`) accept `units="hartree"` (default), `"kcal/mol"`, `"kj/mol"`, or `"ev"`.

| Attribute / Method | Shape / Type | Meaning & Convention |
|---|---|---|
| `basin_ids`, `basin_labels` | `(nb,)`, `list[str]` | Sorted basin/group IDs and chemical or fragment names |
| `populations`, `pop_alpha`, `pop_beta` | `(nb,)` | Integrated electron populations ($N_A = N_A^\alpha + N_A^\beta$) |
| `kinetic_tau`, `kinetic_lap` | `(nb,)` | Positive-definite ($\tau$) and Laplacian ($K$) kinetic energies |
| `v_en`, `v_nn` | `(nb, natom)`, `(natom, natom)` | Electron–nuclear attraction and nuclear–nuclear repulsion |
| `j_matrix`, `x_matrix` | `(nb, nb)` | Raw ordered symmetric $J_{AB}$, $X_{AB}$ (`diagonal_includes_half=False`; $E_H = \frac{1}{2}\sum J_{AB}$) |
| `loc_idx`, `deloc_matrix` | `(nb,)`, `(nb, nb)` | Localization $\lambda(A)$ and delocalization $\delta(A,B)$ ($\lambda(A) + \frac{1}{2}\sum_{B\ne A}\delta(A,B) = N_A$; exact for HF, KS, and correlated 2-RDMs via $\int_{\Omega_A}\int_{\Omega_B} P_2^{\text{xc}}$) |
| `variance`, `relative_fluctuation`, `covariance_matrix` | `(nb,)`, `(nb,)`, `(nb, nb)` | Population variance $\sigma^2(\Omega_A) = N_A - \lambda(A)$, relative fluctuation $\lambda_F = \sigma^2/N_A$, and inter-basin covariance $\mathrm{Cov}(\Omega_A,\Omega_B) = -\tfrac{1}{2}\delta(A,B)$ ($A \ne B$) — available on all partitions & grouped fragments |
| `e_self`, `v_cl`, `v_xc`, `e_inter` | `(nb,)`, `(nb, nb)` | Assembled IQA intra-basin $E_{\text{self}}^A$ and unordered-pair $E_{\text{inter}}^{AB} = V_{\text{cl}}^{AB} + V_{\text{xc}}^{AB}$ ($E_{\text{tot}} = \sum E_{\text{self}} + \sum_{A<B} E_{\text{inter}}$) |
| `totals`, `diagnostics`, `metadata` | `dict` | Global energy totals, audit residuals, per-stage timings (`t_1e_s`, `t_coulomb_s`, `t_localize_s`, `t_exchange_s`, `n_pairs_kept`, ...), and provenance |
| `res.summary_table(units="hartree")` | `str` | Formatted basin population, $T_A$, and $E_{\text{self}}$ table |
| `res.delocalization_table(min_deloc=0.0, show_covariance=True)` | `str` | Per-basin $\lambda(A), \sigma^2, \lambda_F$ and pairwise $\delta(A,B), \mathrm{Cov}(A,B)$ table |
| `res.interaction(a, b, units="hartree")` | `dict[str, float]` | Pairwise `e_inter`, `v_cl`, `v_xc`, `j`, `x`, `deloc` by label or slot index |
| `res.interaction_table(min_abs_e=0.0, units="hartree")` | `str` | Sorted pairwise interaction table |
| `res.group(groups, unmapped="error")` | `Results` | Exact post-hoc fragment regrouping without re-integrating |
| `res.coarsen("aim" \| "elf")` | `dict[str, ndarray]` | Exact projection of `aim+elf` results onto a parent partition axis |
| `res.audit(expected_electrons=..., reference_e_total=..., symmetry=...)` | `dict[str, float]` | Conservation, point-group orbit symmetry, kinetic-gauge, and delocalization audits |
| `res.symmetrize(symmetry)` | `Results` | Post-hoc orbit-averaging across `libmolsymm` basin and pair symmetry orbits |
| `res.to_hdf5(path)` / `Results.from_hdf5(path)` | `Path` / `Results` | Atomic HDF5 archive write and full reload for offline analysis |

---

### Inspecting Partitions & Targeting Fragments (AIM, ELF, AIM+ELF)

In ELF, AIM ∩ ELF, and even AIM calculations with non-nuclear attractors (NNAs), atoms do **not** always map 1:1 to real-space basins. Use the two-stage **inspect → target** workflow to examine every discovered basin *before* running 2-electron IQA:

#### Stage 1 — Inspect the Partition (`part.describe(wf)`)
```python
import librsbint as lr

with lr.load("complex.fchk") as wf, wf.partition("elf") as part:
    # Instant attractor inspection (IDs, labels, types, coords, field values, nearest atoms)
    report = part.describe(wf)
    print(report.summary_table(units="bohr"))  # or units="angstrom"

    # Optionally include fast 1e populations & kinetic energies (also required for aim+elf):
    with wf.grid(part, atol=1e-3, max_points=30000) as grid:
        report_1e = part.describe(wf, grid=grid)
        print(report_1e.summary_table())
        report_1e.to_json("elf_basins.json")   # reload later via lr.PartitionReport.from_json(...)
```

`PartitionReport` exposes:
- `report.basins`: list of `BasinInfo` entries (`basin_id`, `label`, `category`, `coords_bohr`, `coords_angstrom`, `field_value`, `nearest_atoms`, `nucleus_index`, and optional `population`, `kinetic_tau`, `dipole`).
- `report.atom_to_basin`, `report.unmatched_atoms`, and `report.non_nuclear_basins` (immediately flagging AIM NNAs or ELF valence basins).
- `report.select(...)`: filter `basin_id`s by `ids`, `labels`, `pattern` (shell globs such as `"V(Fe1*"`), `category` (`"core"`, `"disynaptic"`, `"monosynaptic"`, `"nna"`, `"nuclear"`), `atoms` (nuclear-owning basins), `near_atoms` (basins closest to given 0-based atom indices), or a custom `predicate`.

#### Stage 2 — Target Named Fragments in `run_iqa` or Post-Hoc (`Results.group`)
```python
with lr.load("complex.fchk") as wf, wf.partition("aim") as part:
    report = part.describe(wf)

    # Option A: Group AIM basins by 0-based atom indices (NNAs handled explicitly by unmapped=)
    groups = report.group_by_atoms(
        {"Fe": [0], "CO1": [1, 2], "Cp": range(3, 13)},
        unmapped="rest",          # "error" (default), "rest", or "individual"
    )
    groups.to_json("groups.json") # reload in a compute-node job via lr.BasinGroups.from_json(...)

    res = wf.run_iqa(part, method="hf", basin_groups=groups)
    print(res.summary_table())
    print(res.interaction_table())
    print(res.interaction("Fe", "CO1"))  # {'e_inter', 'v_cl', 'v_xc', 'j', 'x', 'deloc'}

    # Option B: Pass named labels/globs/IDs directly to run_iqa (works for AIM, ELF, AIM+ELF)
    res_named = wf.run_iqa(
        part,
        method="hf",
        basin_groups={"Fe": ["Fe1"], "CO1": ["C2", "O3"]},
        unmapped_basins="rest",   # collects all remaining basins into "rest"
    )
```

For **ELF or AIM ∩ ELF** partitions, target valence/core/lone-pair basins directly by label, pattern, or category:
```python
with lr.load("h2o.fchk") as wf, wf.partition("elf") as elf_part:
    elf_report = elf_part.describe(wf)
    lone_pairs = elf_report.select(category="monosynaptic")
    groups = elf_report.make_groups({"LonePairs": lone_pairs}, unmapped="rest")
    res_elf = wf.run_iqa(elf_part, method="hf", basin_groups=groups, nuclear_policy="separate")
```

You can also regroup any already-computed atomic `Results` **post-hoc** without re-integrating, preserving exact energy additivity and delocalization sum rules:
```python
frag_res = res_atomic.group({"Fe": ["Fe1"], "CO1": ["C2", "O3"]}, unmapped="rest")
print(frag_res.interaction("Fe", "CO1"))
```

> **Upfront vs. Post-Hoc Grouping in Francisco (2016) DFT-IQA**:
> For HF-IQA and correlated 2-RDM IQA, upfront `run_iqa(..., basin_groups=...)` and post-hoc `res.group(...)` are mathematically identical. For Francisco (2016) DFT-IQA, upfront grouping computes fragment-level scaling factors $\lambda_F = E_{xc,\text{semi}}^F / X_{FF}$ (fast and strictly additive to $E_{\text{DFT}}$), whereas post-hoc `res.group(...)` sums the atomic-scaled $\lambda_A X_{AB}$ terms. Choose upfront grouping for speed on large complexes, or post-hoc `res.group(...)` when you specifically want summed atomic-scaled DFT-IQA fragments.

### Complete Critical-Point Topology (`part.critical_points()`)

For any gradient-field partition (`"aim"`, `"elf"`, `"tau"`, `"neg_lap_rho"`, etc.), call `part.critical_points(use_degree_audit=True)` to discover all critical points — attractors `(3,-3)`, bond critical points `(3,-1)` with traced bond-path attractor endpoints, ring critical points `(3,+1)`, and cage critical points `(3,+3)` — together with a Poincaré–Hopf topological audit (`n_attr - n_bond + n_ring - n_cage - 1 == 0`):

```python
with lr.load("h2o.fchk") as wf, wf.partition("aim") as part:
    cp_report = part.critical_points()
    print(cp_report.summary())
    for bcp in cp_report.by_type("bond"):
        print(bcp.coords_bohr, bcp.field_value, bcp.laplacian, bcp.ellipticity, bcp.bond_attractors)
```

`CriticalPointReport` exposes `.critical_points` (`list[CriticalPointInfo]`), `.n_attractors`, `.n_bonds`, `.n_rings`, `.n_cages`, `.poincare_hopf_residual`, `.poincare_hopf_satisfied`, `.by_type(cp_type)`, `.summary()`, and `.to_dict()`.

### Localization, Delocalization, & Covariance Analysis (Any Partition)
Localization indices $\lambda(A)$, delocalization indices $\delta(A,B)$, population variances $\sigma^2(\Omega_A) = N_A - \lambda(A)$, relative fluctuations $\lambda_F(\Omega_A) = \sigma^2(\Omega_A)/N_A$, and covariances $\mathrm{Cov}(\Omega_A, \Omega_B) = -\tfrac{1}{2}\delta(A,B)$ ($A \ne B$) are computed identically for **any** partition (`"aim"`, `"elf"`, `"aim+elf"`, `"tau"`, `"neg_lap_rho"`, boolean domains, and grouped fragments):

- **From any IQA `Results`** (including post-hoc `res.group(...)`): access `res.loc_idx`, `res.deloc_matrix`, `res.variance`, `res.relative_fluctuation`, `res.covariance_matrix`, and `print(res.delocalization_table())`.
- **Fast 1e-only integration (no 2e IQA)**: `wf.integrate_basins(part, quality="standard")` (or `lr.integrate_basins(...)`) returns a `BasinResults` object with populations, volumes, $T_A$, $\lambda(A)$, $\delta(A,B)$, $\sigma^2$, $\lambda_F$, `covariance_matrix`, `summary_table()`, `delocalization_table()`, and `to_hdf5(path)` for any partition.
- **ELF synaptic convenience wrapper**: `lr.integrate_elf(...)` / `wf.integrate_elf(...)` wraps ELF basin integration with core/valence/lone-pair synaptic classification (`classify_elf_basins`) and optional QTAIM $\cap$ ELF bond polarity decomposition (`include_qtaim_intersection=True`).

### Point-Group Symmetry (`libmolsymm`) & Symmetry-Reduced IQA

All point-group detection, symmetry operations, subgroups, atom-orbit fragmentation, coordinate symmetrization, and continuous symmetry measures delegate to [`libmolsymm`](https://github.com/rlaplaza-lab/libmolsymm) (required in Python; optional CMake dependency `-DMOLSYMM_ROOT=...` for native Fortran/C builds):

```python
with lr.load("c6h6.fchk") as wf, wf.partition("aim") as part:
    sym = wf.symmetry()              # libmolsymm detection + electronic density verification
    bsym = part.symmetry(wf)         # verified basin & pair symmetry orbits
    print(sym.summary(), bsym.orbit_labels(), f"speedup={bsym.speedup_factor:.1f}x")

    # Symmetry reduction is ON by default (use_symmetry=True), reducing 1e & 2e work to 1 basin per orbit:
    res = wf.run_iqa(part, method="hf")
    print(res.audit(symmetry=bsym))  # exact H-invariance (< 1e-12)

    # Opt out when diagnosing raw octree discretization asymmetry:
    res_raw = wf.run_iqa(part, method="hf", use_symmetry=False)
    res_avg = res_raw.symmetrize(bsym)
```

Key entry points:
- `System.point_group`, `System.symmetry(tol_bohr=2e-3, subgroup=None)` (`lr.analyze_symmetry`)
- `Wavefunction.symmetry(tol_bohr=2e-3, tol_density=1e-5, verify_electronic=True)` (`lr.verify_electronic_symmetry`)
- `Partition.symmetry(wf, ...)` (`lr.analyze_basin_symmetry`) returning `BasinSymmetry` (`basin_orbits`, `basin_representatives`, `pair_orbits`, `speedup_factor`)
- `lr.symmetrize_geometry(...)`, `lr.continuous_symmetry_measure(...)` (`libmolsymm >= 3.3`), `Results.audit(symmetry=...)`, `Results.symmetrize(symmetry)`
- Default-on `use_symmetry=True` (with safe automatic fallback for $C_1$, broken-symmetry spin/2-RDM states, implicit domains, or symmetry-breaking `basin_groups`) on `run_iqa`, `integrate_basins`, `integrate_elf`, and `integrate_1e`.
- Native C ABI: `LIBRSBINT_FEAT_MOLSYMM`, `librsbint_system_symmetry(...)`, and `librsbint_set_basin_symmetry(...)`.

---

### Periodic Boundary Conditions (0D / 1D / 2D Slabs / 3D Solids)

`PeriodicWavefunction` provides the same partition-first context-manager workflow for periodic Gaussian and plane-wave / volumetric-grid wavefunctions:

| Loader | Accepted Input |
|---|---|
| `lr.from_pyscf_pbc(cell, mf, ...)` | PySCF-PBC `Cell` + `KRHF`/`KUHF`/`KRKS`/`KUKS`/`RHF`/`RKS` |
| `lr.from_vasp(path, ...)` | VASP `CHGCAR`, `AECCAR0`+`AECCAR2` (`reference_grid=`), `ELFCAR`, or `WAVECAR` |
| `lr.from_qe(save_dir, ...)` | Quantum ESPRESSO `*.save` XML + `wfc*.dat` / `charge-density.dat` |
| `lr.from_cube(path, ...)` / `lr.from_xsf(path, ...)` | Periodic Gaussian `.cube` or XCrySDen `.xsf` volumetric grid |
| `lr.from_pbc_hdf5(path)` | Canonical periodic `librsbint` HDF5 archive |

```python
import librsbint as lr

with lr.from_pyscf_pbc(cell, kmf) as pwf, pwf.partition("aim") as part:
    res = pwf.run_pbc_iqa(part, method="auto", exxdiv="ewald", quality="standard")
    deloc = pwf.bloch_delocalization(pwf.grid(part, quality="standard"), part, r_max=15.0)
    print(res.summary_table())

# Fast Yu-Trinkle (2011) volumetric Bader integration on VASP/QE/cube/xsf grids:
with lr.from_vasp("CHGCAR", reference_grid="AECCAR0+AECCAR2") as pwf:
    yt = pwf.integrate_yt(rho_vac=1e-10)
```

Key classes: `PeriodicGrid`, `PeriodicWavefunction` (`.partition()`, `.grid()`, `.integrate_1e()`, `.integrate_yt()`, `.bloch_delocalization()`, `.run_pbc_iqa()`), `YTResults`, `BlochDelocResults`, and `PeriodicIQAResults`.
