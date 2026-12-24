# Public API Reference (C ABI and Python)

## 1. Stable C ABI (`include/librsbint.h`)
All public C functions use explicit fixed-width types (`int32_t`, `int64_t`, `double`), opaque 64-bit integer handles (`librsbint_handle_t`), and return `int32_t` status codes (`0 = LIBRSBINT_OK`). Fortran `STOP` is never invoked across the ABI; retrieve error messages via `librsbint_last_error`.

### Key Entry Points
- **Lifecycle & Introspection**: `librsbint_init`, `librsbint_finalize`, `librsbint_version`, `librsbint_features`, `librsbint_build_summary`, `librsbint_libxc_version`, `librsbint_last_error`, `librsbint_destroy_handle`, `librsbint_active_handles`.
- **Model Construction**: `librsbint_create_system`, `librsbint_create_basis`, `librsbint_create_state`, `librsbint_state_set_mos`.
- **Fields**: `librsbint_eval_ao`, `librsbint_eval_density_fields`.
- **Partitions**: `librsbint_create_partition_qtaim`, `librsbint_create_partition_elf`, `librsbint_create_partition_field`, `librsbint_create_partition_implicit`, `librsbint_create_partition_boolean`, `librsbint_classify_points`.
- **Quadrature & Integrals**: `librsbint_build_quadrature_electronic`, `librsbint_quadrature_info`, `librsbint_integrate_1e`, `librsbint_basin_overlaps`, `librsbint_direct_coulomb`, `librsbint_coulomb_matrix`, `librsbint_hf_exchange`.
- **Full IQA Runners**:
  - `librsbint_run_hf_iqa(...)` — exact HF-IQA decomposition.
  - `librsbint_run_dft_iqa(...)` — Francisco et al. (2016) DFT-IQA with Libxc functional IDs and explicit global-hybrid scaling.
  - `librsbint_run_rdm2_iqa(...)` — correlated 2-RDM factorized IQA (CASSCF, MP2, generic 2-RDM).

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
        backend="fmm",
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

### Supported `run_iqa` Methods
- `method="hf"`: exact single-determinant Hartree-Fock IQA.
- `method="dft_pendas2016"`: Francisco et al. (2016) atomic scaling DFT-IQA; presets `"lda"`, `"svwn"`, `"pbe"`, `"b3lyp"`, `"pbe0"`, or arbitrary `func_ids=[...]`, `func_weights=[...]`. Non-QTAIM partitions require `allow_experimental_non_atomic=True`.
- `method="rdm"`: correlated 2-RDM IQA taking `dm1_mo`, `dm2_mo`, `rdm_ordering="chemist"|"physicist"`, `eig_tol`, `tol_invariant` (pass `tol_invariant=-1.0` for perturbative MP2 2-RDMs). Export or load directly from PySCF via `from_pyscf(mol, mc)` / `from_pyscf(mol, pt)` (or `export_pyscf_casscf` / `export_pyscf_mp2`).

### ELF Basin Integration (`integrate_elf`)
- `lr.integrate_elf(system, basis, state, *, include_iqa=False, include_qtaim_intersection=False, ...)`: discovers exact analytic-gradient ELF attractors, classifies core/valence/lone-pair basins (`classify_elf_basins`), computes basin populations, volumes, Silvi variance $\sigma^2(\Omega_i)$, covariance $\mathrm{Cov}(\Omega_i, \Omega_j)$, relative fluctuation $\lambda_F$, and optional Raub-Jansen QTAIM $\cap$ ELF bond polarity decomposition.
