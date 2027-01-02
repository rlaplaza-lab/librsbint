# Supported Wavefunction Formats & Canonical HDF5 Schema

## 1. Supported Input Formats & AO Convention Audits

`librsbint` uses canonical PySCF/libcint Gaussian AO ordering and normalization internally ($l = 0 \dots 4$: $s, p, d, f, g$). All external formats and in-memory adapters convert source ordering, spherical/Cartesian normalization, and phase conventions automatically, compute the exact analytic Gaussian overlap $S_{\mu\nu} = \langle \chi_\mu | \chi_\nu \rangle$ via pure-NumPy Obara-Saika recurrences when needed, and verify $\mathrm{Tr}(D_\sigma S) = N_\sigma$ and $C_{\text{occ}}^T S C_{\text{occ}} = I$ before integration.

| Format / Source | Loader(s) | Supported Shells ($l \le 4$) | Spin & Density Support | Notes |
|---|---|---|---|---|
| **Canonical HDF5 v0.1** | `from_hdf5`, `load` | Spherical & Cartesian | RHF/UHF/ROHF/KS + 2-RDM | Authoritative archive & checkpoint format |
| **AIMPAC `.wfn`** | `from_wfn`, `read_wfn`, `write_wfn`, `load` | Uncontracted Cartesian (types 1–35) | Restricted & unrestricted (`n_alpha=` / `spin_types=`) | Primitives sharing `(center, l, alpha)` grouped into compact shells |
| **AIMAll `.wfx`** | `from_wfx`, `read_wfx`, `write_wfx`, `load` | Uncontracted Cartesian (types 1–35) | Explicit `Alpha`, `Beta`, `Alpha and Beta` | Rejects ECP core `<Additional Electron Density Function>` unless `ignore_edf=True` |
| **Gaussian `.fchk`** | `from_fchk`, `read_fchk`, `write_fchk`, `load` | `S, P, SP (-1), 5D/7F/9G, 6D/10F/15G` | RHF/UHF/ROHF MOs + `Total`/`Spin` SCF, MP2, CI, CC densities | Splits `SP` shells; converts Gaussian spherical/Cartesian ordering & norms |
| **Molden `.molden` / `.molden.input`** | `from_molden`, `read_molden`, `load` | `s, p, sp, d, f, g` + `[5D]/[7F]/[9G]/[6D]/[10F]/[15G]` | Closed- and open-shell `[MO]` | Supports PySCF, ORCA (`orca_2mkl -molden`), Psi4, Molpro (`dialect="auto"\|"standard"\|"orca"`) |
| **PySCF (in-memory)** | `from_pyscf`, `load(mol, mf_or_dm)` | Spherical & Cartesian | `RHF`/`UHF`/`ROHF`/`RKS`/`UKS`/`ROKS`, `CASSCF`/`MP2`, raw `dm` | Zero disk I/O; idempotent raw DMs auto-recover natural orbitals |
| **Psi4 (in-memory)** | `from_psi4`, `load(wfn)` | CCA pure spherical & Cartesian | `Wavefunction` (`Ca/Cb/Da/Db`) or raw `dm` override | Duck-typed against `psi4.core.Wavefunction` (no hard `psi4` dependency) |
| **Direct NumPy DM** | `from_density_matrix` | Canonical basis dict | Total `(nao, nao)` or `(dm_alpha, dm_beta)` | Analytic $S$ computed automatically if omitted |

> **ORCA Users**: Export `.gbw` files to Molden via `orca_2mkl basename -molden` and load the resulting `basename.molden.input` with `lr.from_molden("basename.molden.input", dialect="orca")` (or `lr.load(...)`, which auto-detects ORCA headers).

### Periodic Wavefunction & Volumetric Grid Formats (0D / 1D / 2D / 3D)

| Format / Source | Loader | Capabilities |
|---|---|---|
| **PySCF-PBC (in-memory)** | `from_pyscf_pbc` | Periodic Gaussian AOs (`Cell` + `KRHF`/`KUHF`/`KRKS`/`KUKS`), Bloch k-mesh `1e`, Ewald Coulomb, Bloch exchange, and periodic IQA |
| **VASP** | `from_vasp` | `CHGCAR`, `AECCAR0`+`AECCAR2` reference partitioning, `ELFCAR`, and `WAVECAR` Bloch orbitals; tricubic $C^2$ B-splines & Yu–Trinkle Bader integration |
| **Quantum ESPRESSO** | `from_qe` | `*.save` XML (`data-file-schema.xml`), `charge-density.dat`, and plane-wave `wfc*.dat` Bloch states |
| **Gaussian `.cube` / XCrySDen `.xsf`** | `from_cube`, `from_xsf` | Arbitrary periodic or slab 3D scalar grids (density, ELF, spin density) with Yu–Trinkle & spline partitioning |
| **Periodic HDF5** | `from_pbc_hdf5` | Canonical periodic archive storing lattice vectors, `pbc` flags, k-points, and periodic basis or grid data |

---

## 2. Canonical HDF5 File Schema (`librsbint` v0.1)

Every HDF5 file produced or consumed by `librsbint` carries root attributes:
- `schema_name = "librsbint"`
- `schema_version = "0.1"`
- `units_length = "bohr"`
- `units_energy = "hartree"`
- `units_charge = "e"`

### Required & Optional Groups

| Group | Datasets & Attributes |
|---|---|
| `/system` | `atomic_numbers (natom, int32)`, `nuclear_charges (natom, float64)`, `coords (natom, 3, float64, bohr)`, attrs: `net_charge`, `spin_mult`, `nuclear_repulsion`, `method`, `reference_e_total`, `reference_e_xc` |
| `/basis` | `shell_centers (nshell, int32, 0-based)`, `shell_ang_mom (nshell, int32)`, `shell_is_spherical (nshell, int8)`, `shell_prim_offsets (nshell+1, int32)`, `prim_exponents (nprim, float64)`, `prim_coeffs (nprim, float64)`, attrs: `ao_ordering`, `spherical_convention`, `normalization_convention`, `nao` |
| `/electronic` | `overlap (nao, nao, float64)`, `dm_alpha (nao, nao, float64)`, `dm_beta (nao, nao, float64)`, optional `mo_coeff_alpha`, `mo_coeff_beta`, `mo_occ_alpha`, `mo_occ_beta`, attrs: `is_complex (bool)`, `n_alpha`, `n_beta`, `is_restricted`, `method`, `functional_id` |
| `/partition` | `kind`, `field_id`, `basin_ids (nbasin, int64)`, `attractor_coords (nattr, 3, float64)`, `exhaustive`, `disjoint`, `periodic (=false)`, `partition_hash` |
| `/quadrature` | `points (nq, 3, float64)`, `weights (nq, float64)`, `basin_ids (nq, int64)`, `cell_ids (nq, int64)`, `cell_offsets (ncell+1, int64)`, `source_partition_hash`, `field_hash`, `rule_id` |
| `/pairdensity` | Optional spin blocks (`rdm2_aa`, `rdm2_ab`, `rdm2_bb` or factorized `lambda`, `f`, `g`), explicit `tensor_ordering`, `normalization`, `spin_convention` |
| `/results` | `populations`, `kinetic_tau`, `kinetic_lap`, `v_en`, `v_nn`, `j_matrix`, `x_matrix`, `e_intra`, `e_inter`, attrs: `matrix_convention="raw_ordered"`, `diagonal_includes_half`, `inter_convention="unordered_pair_sum"` |
| `/errors` | Component-wise error estimates (`eps_geometry`, `eps_1e`, `eps_near`, `eps_fmm`, `eps_tail`, `unassigned_electrons`, `tail_electrons`) |
| `/provenance` | `library_version`, `git_hash`, `compiler`, `build_type`, `blas_backend`, `timestamp_utc`, `sha256_inputs` |

All NumPy arrays written by Python `h5py` are stored in standard C-contiguous row-major order and explicitly transposed where Fortran expects column-major `(3, natom)` / `(nao, nao)` layouts across the C ABI.
