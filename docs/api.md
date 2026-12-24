# Public API Reference (C ABI and Python)

## 1. Stable C ABI (`include/librsbint.h`)
All public C functions use explicit fixed-width types (`int32_t`, `int64_t`, `double`), opaque 64-bit integer handles (`librsbint_handle_t`), and return `int32_t` status codes (`0 = LIBRSBINT_OK`). Fortran `STOP` is never invoked across the ABI; retrieve error messages via `librsbint_last_error`.

### Key Entry Points
- **Lifecycle & Introspection**: `librsbint_init`, `librsbint_finalize`, `librsbint_version`, `librsbint_features`, `librsbint_build_summary`, `librsbint_libxc_version`, `librsbint_last_error`, `librsbint_destroy_handle`, `librsbint_active_handles`.
- **Model Construction**: `librsbint_create_system`, `librsbint_create_basis`, `librsbint_create_state`, `librsbint_state_set_mos`.
- **Fields**: `librsbint_eval_ao`, `librsbint_eval_density_fields`.
- **Partitions**: `librsbint_create_partition_qtaim`, `librsbint_create_partition_elf`, `librsbint_create_partition_implicit`, `librsbint_create_partition_boolean`, `librsbint_classify_points`.
- **Quadrature & Integrals**: `librsbint_build_quadrature_electronic`, `librsbint_quadrature_info`, `librsbint_integrate_1e`, `librsbint_direct_coulomb`, `librsbint_coulomb_matrix`, `librsbint_hf_exchange`.
- **Full IQA Runners**:
  - `librsbint_run_hf_iqa(...)` — exact HF-IQA decomposition.
  - `librsbint_run_dft_iqa(...)` — Francisco et al. (2016) DFT-IQA with Libxc functional IDs and explicit global-hybrid scaling.
  - `librsbint_run_rdm2_iqa(...)` — correlated 2-RDM factorized IQA (CASSCF, MP2, generic 2-RDM).

## 2. High-Level Python API (`librsbint`)
All resource wrappers (`System`, `GaussianBasis`, `ElectronicState`, `Partition`, `Grid`) implement Python context managers (`with ...:`) for deterministic handle cleanup.

```python
import librsbint as lr
from pyscf import gto, scf, dft

mol = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", basis="sto-3g", unit="Bohr", verbose=0)
mf = dft.RKS(mol, xc="406").run()  # PBE0 (Libxc ID 406)
lr.export_pyscf_state(mol, mf, "h2_pbe0.h5")

with (
    lr.System.from_hdf5("h2_pbe0.h5") as sys_obj,
    lr.GaussianBasis.from_hdf5("h2_pbe0.h5") as bas_obj,
    lr.ElectronicState.from_hdf5("h2_pbe0.h5") as st_obj,
    lr.Partition.qtaim(sys_obj, bas_obj, st_obj, ngrid_axis=9) as part,
):
    res = lr.run_iqa(
        sys_obj, bas_obj, st_obj, part,
        method="dft_pendas2016",
        functional="pbe0",
        backend="fmm",
        atol=3e-4,
    )
    print(res.totals)
    print(res.audit(expected_electrons=2.0, reference_e_total=mf.e_tot))
    res.to_hdf5("h2_pbe0_iqa_results.h5")
```

### Supported `run_iqa` Methods
- `method="hf"`: exact single-determinant Hartree-Fock IQA.
- `method="dft_pendas2016"`: Francisco et al. (2016) atomic scaling DFT-IQA; presets `"lda"`, `"svwn"`, `"pbe"`, `"b3lyp"`, `"pbe0"`, or arbitrary `func_ids=[...]`, `func_weights=[...]`. Non-QTAIM partitions require `allow_experimental_non_atomic=True`.
- `method="rdm"`: correlated 2-RDM IQA taking `dm1_mo`, `dm2_mo`, `rdm_ordering="chemist"|"physicist"`, `eig_tol`, `tol_invariant` (pass `tol_invariant=-1.0` for perturbative MP2 2-RDMs). Export directly from PySCF via `export_pyscf_casscf(mol, mc, path)` or `export_pyscf_mp2(mol, pt, path)`.
