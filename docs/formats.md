# Canonical HDF5 File Schema (`librsbint` v0.1)

Every HDF5 file produced or consumed by `librsbint` carries root attributes:
- `schema_name = "librsbint"`
- `schema_version = "0.1"`
- `units_length = "bohr"`
- `units_energy = "hartree"`
- `units_charge = "e"`

## Required & Optional Groups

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
