#ifndef LIBRSBINT_H
#define LIBRSBINT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes */
#define LIBRSBINT_OK               0
#define LIBRSBINT_ERR_INVALID_ARG  1
#define LIBRSBINT_ERR_ALLOC        2
#define LIBRSBINT_ERR_CONVERGENCE  3
#define LIBRSBINT_ERR_IO           4
#define LIBRSBINT_ERR_NOT_BUILT    5
#define LIBRSBINT_ERR_UNSUPPORTED  6
#define LIBRSBINT_ERR_HANDLE       7
#define LIBRSBINT_ERR_INVARIANT    8
#define LIBRSBINT_ERR_INTERNAL     9

/* Feature bitmask returned by librsbint_features() */
#define LIBRSBINT_FEAT_OPENMP  (1 << 0)
#define LIBRSBINT_FEAT_MPI     (1 << 1)
#define LIBRSBINT_FEAT_HDF5    (1 << 2)
#define LIBRSBINT_FEAT_FMM3D   (1 << 3)
#define LIBRSBINT_FEAT_LIBXC   (1 << 4)
#define LIBRSBINT_FEAT_MOLSYMM (1 << 5)

/* Opaque handle type */
typedef int64_t librsbint_handle_t;

/* Lifecycle & provenance */
int32_t librsbint_init(void);
int32_t librsbint_finalize(void);
int32_t librsbint_version(int32_t *major, int32_t *minor, int32_t *patch);
int32_t librsbint_features(int32_t *mask);
int32_t librsbint_build_summary(char *buf, int32_t buf_len);
int32_t librsbint_last_error(int32_t *code, char *buf, int32_t buf_len);
int32_t librsbint_set_log_level(int32_t level);

/* Parallelism queries */
int32_t librsbint_mpi_rank_size(int32_t *rank, int32_t *nprocs);
int32_t librsbint_omp_max_threads(int32_t *nthreads);

/* Handle management */
int32_t librsbint_destroy_handle(librsbint_handle_t handle);
int32_t librsbint_active_handles(int32_t *count);

/* System creation (M0 canonical data model entry point) */
int32_t librsbint_create_system(
    int32_t natom,
    const int32_t *atomic_numbers,
    const double *nuclear_charges,
    const double *coords_bohr,  /* length 3*natom, column-major (3, natom) */
    double net_charge,
    int32_t spin_mult,
    librsbint_handle_t *out_handle
);

int32_t librsbint_system_nuclear_repulsion(
    librsbint_handle_t sys_handle,
    double *v_nn
);

int32_t librsbint_system_natom(
    librsbint_handle_t sys_handle,
    int32_t *natom
);

/* Smoke / diagnostic deterministic sum over MPI + OpenMP */
int32_t librsbint_compensated_sum(
    int64_t n,
    const double *values,
    double *out_sum
);

/* M1: Gaussian basis, electronic state, and batched field evaluation */
int32_t librsbint_create_basis(
    int32_t natom,
    const double *coords_bohr,        /* (3, natom) column-major / (natom, 3) row-major */
    int32_t nshell,
    const int32_t *shell_centers,     /* 0-based atom indices, length nshell */
    const int32_t *shell_ang_mom,     /* length nshell */
    const int32_t *shell_is_spherical,/* 1=sph, 0=cart, length nshell */
    const int32_t *shell_prim_offsets,/* CSR offsets, length nshell+1 */
    int32_t nprim,
    const double *prim_exps,
    const double *prim_coeffs,
    int32_t norm_mode,                /* 0=PYSCF_RADIAL, 1=RAW_UNIT */
    librsbint_handle_t *out_handle
);

int32_t librsbint_basis_nao(
    librsbint_handle_t basis_handle,
    int32_t *nao
);

int32_t librsbint_create_state(
    int32_t nao,
    const double *overlap,            /* (nao, nao) symmetric */
    const double *dm_alpha,           /* (nao, nao) symmetric */
    const double *dm_beta,            /* (nao, nao) symmetric */
    double n_alpha,
    double n_beta,
    int32_t is_restricted,
    int32_t is_complex,
    double tol_norm,
    librsbint_handle_t *out_handle
);

int32_t librsbint_eval_ao(
    librsbint_handle_t basis_handle,
    int32_t npts,
    const double *pts_bohr,           /* (npts, 3) C-order == (3, npts) F-order */
    double *ao_val,                   /* (npts, nao) C-order == (nao, npts) F-order */
    double *ao_grad,                  /* optional (3, npts, nao) C-order or NULL */
    double *ao_lap                    /* optional (npts, nao) C-order or NULL */
);

int32_t librsbint_eval_density_fields(
    librsbint_handle_t basis_handle,
    librsbint_handle_t state_handle,
    int32_t npts,
    const double *pts_bohr,           /* (npts, 3) C-order */
    double *rho_alpha,                /* length npts */
    double *rho_beta,                 /* length npts */
    double *grad_tot,                 /* optional (npts, 3) C-order or NULL */
    double *tau_tot,                  /* optional length npts or NULL */
    double *lap_tot,                  /* optional length npts or NULL */
    double *elf_val                   /* optional length npts or NULL */
);

/* M2: Partitions, attractor discovery, and point classification */
enum librsbint_field_kind_e {
    LIBRSBINT_FIELD_RHO         = 1,
    LIBRSBINT_FIELD_RHO_ALPHA   = 2,
    LIBRSBINT_FIELD_RHO_BETA    = 3,
    LIBRSBINT_FIELD_TAU         = 4,
    LIBRSBINT_FIELD_LAP_RHO     = 5,
    LIBRSBINT_FIELD_ELF         = 6,
    LIBRSBINT_FIELD_NEG_LAP_RHO = 8
};

int32_t librsbint_create_partition_qtaim(
    librsbint_handle_t sys_handle,
    librsbint_handle_t basis_handle,
    librsbint_handle_t state_handle,
    const double *bbox_min,           /* length 3 */
    const double *bbox_max,           /* length 3 */
    int32_t ngrid_axis,
    librsbint_handle_t *out_handle
);

int32_t librsbint_create_partition_elf(
    librsbint_handle_t sys_handle,
    librsbint_handle_t basis_handle,
    librsbint_handle_t state_handle,
    const double *bbox_min,
    const double *bbox_max,
    int32_t ngrid_axis,
    librsbint_handle_t *out_handle
);

int32_t librsbint_create_partition_field(
    int32_t field_kind,               /* LIBRSBINT_FIELD_* */
    librsbint_handle_t sys_handle,
    librsbint_handle_t basis_handle,
    librsbint_handle_t state_handle,
    const double *bbox_min,
    const double *bbox_max,
    int32_t ngrid_axis,
    librsbint_handle_t *out_handle
);

int32_t librsbint_create_partition_implicit(
    int32_t implicit_kind,            /* 1=sphere,2=ellipsoid,3=cube,4=torus,5=two_spheres,6=dumbbell,7=halfspace */
    const double *bbox_min,
    const double *bbox_max,
    const double *center1,
    const double *radii,
    const double *center2,            /* optional or NULL */
    const double *normal,             /* optional or NULL */
    double plane_offset,
    double neck_radius,
    int64_t basin_id,
    librsbint_handle_t *out_handle
);

int32_t librsbint_create_partition_boolean(
    int32_t bool_op,                  /* 1=intersect,2=union,3=diff,4=common_refinement */
    librsbint_handle_t part1_handle,
    librsbint_handle_t part2_handle,
    librsbint_handle_t *out_handle
);

int32_t librsbint_partition_nbasins(
    librsbint_handle_t part_handle,
    int32_t *nbasins
);

int32_t librsbint_partition_attractors(
    librsbint_handle_t part_handle,
    int32_t max_basins,
    int64_t *basin_ids,
    double *attractor_coords,         /* (max_basins, 3) C-order */
    double *attractor_vals
);

int32_t librsbint_classify_points(
    librsbint_handle_t part_handle,
    int32_t npts,
    const double *pts_bohr,           /* (npts, 3) C-order */
    int64_t *basin_ids,
    double *confidences,
    int32_t *statuses
);

/* M3: Adaptive quadrature and one-electron integration */
int32_t librsbint_build_quadrature_electronic(
    librsbint_handle_t sys_handle,
    librsbint_handle_t basis_handle,
    librsbint_handle_t state_handle,
    librsbint_handle_t part_handle,
    double atol,
    double rtol,
    int32_t init_level,
    int32_t max_depth,
    int64_t max_points,
    int32_t rule_order,
    librsbint_handle_t *out_quad_handle
);

int32_t librsbint_quadrature_info(
    librsbint_handle_t quad_handle,
    int64_t *nq,
    int32_t *ncells,
    int32_t *max_level,
    double *est_err_smooth,
    double *est_err_geometry,
    int64_t *n_ambiguous_pts
);

int32_t librsbint_integrate_1e(
    librsbint_handle_t quad_handle,
    librsbint_handle_t part_handle,
    librsbint_handle_t sys_handle,
    librsbint_handle_t basis_handle,
    librsbint_handle_t state_handle,
    int32_t duffy_order,
    int32_t max_basins,
    int32_t *out_nbasins,
    int64_t *basin_ids,
    double *pop_alpha,
    double *pop_beta,
    double *kinetic_tau,
    double *kinetic_lap,
    double *v_en,                     /* (max_basins, natom) C-order */
    double *dipoles,                  /* (max_basins, 3) C-order */
    double *unassigned_electrons,
    double *tail_electrons
);

/* M4/M5: Classical Coulomb matrix J_AB (backend: 0=direct, 1=fmm3d, 2=octree_fmm) */
int32_t librsbint_direct_coulomb(
    librsbint_handle_t quad_handle,
    librsbint_handle_t basis_handle,
    librsbint_handle_t state_handle,
    int32_t max_basins,
    int32_t *out_nbasins,
    int64_t *basin_ids,
    double *j_matrix,                 /* (max_basins, max_basins) symmetric raw ordered J_AB */
    double *out_e_hartree             /* 0.5 * sum_{A,B} J_AB */
);

int32_t librsbint_coulomb_matrix(
    librsbint_handle_t quad_handle,
    librsbint_handle_t basis_handle,
    librsbint_handle_t state_handle,
    int32_t backend,                  /* 0=direct, 1=fmm3d, 2=octree_fmm */
    double eps_fmm,
    int32_t max_basins,
    int32_t *out_nbasins,
    int64_t *basin_ids,
    double *j_matrix,
    double *out_e_hartree
);

/* M6: MO attachment, HF determinant exchange, and full HF-IQA assembly */
int32_t librsbint_state_set_mos(
    librsbint_handle_t state_handle,
    int32_t nmo,
    const double *mo_coeff_alpha,     /* (nao, nmo) C-order */
    const double *mo_occ_alpha,       /* length nmo */
    const double *mo_coeff_beta,      /* optional (nao, nmo) C-order or NULL */
    const double *mo_occ_beta,        /* optional length nmo or NULL */
    double tol_ortho
);

int32_t librsbint_hf_exchange(
    librsbint_handle_t quad_handle,
    librsbint_handle_t basis_handle,
    librsbint_handle_t state_handle,
    int32_t backend,                  /* 0=direct, 1=fmm3d, 2=octree_fmm */
    double eps_fmm,
    int32_t max_basins,
    int32_t *out_nbasins,
    int64_t *basin_ids,
    double *x_matrix,                 /* (max_basins, max_basins) raw ordered X_AB */
    double *loc_idx,                  /* length max_basins */
    double *deloc_matrix,             /* (max_basins, max_basins) symmetric */
    double *out_e_exchange
);

int32_t librsbint_run_hf_iqa(
    librsbint_handle_t quad_handle,
    librsbint_handle_t part_handle,
    librsbint_handle_t sys_handle,
    librsbint_handle_t basis_handle,
    librsbint_handle_t state_handle,
    int32_t backend,                  /* 0=direct, 1=fmm3d, 2=octree_fmm */
    double eps_fmm,
    int32_t duffy_order,
    int32_t nuclear_policy,           /* 0=separate, 1=by_basin */
    int32_t max_basins,
    int32_t *out_nbasins,
    int32_t *out_all_nuclei_assigned,
    int64_t *basin_ids,
    int32_t *nucleus_to_basin,        /* length natom (1-based basin slot or 0) */
    double *pop_alpha,
    double *pop_beta,
    double *kinetic_tau,
    double *kinetic_lap,
    double *v_en,                     /* (max_basins, natom) C-order */
    double *v_nn,                     /* (natom, natom) C-order */
    double *j_matrix,                 /* (max_basins, max_basins) raw ordered */
    double *x_matrix,                 /* (max_basins, max_basins) raw ordered */
    double *loc_idx,
    double *deloc_matrix,             /* (max_basins, max_basins) */
    double *e_self,                   /* length max_basins */
    double *v_cl,                     /* (max_basins, max_basins) */
    double *v_xc,                     /* (max_basins, max_basins) */
    double *e_inter,                  /* (max_basins, max_basins) */
    double *scalars_out               /* length 12: [e_kin,e_ven,e_h,e_x,e_vnn,e_comp,e_assm,res,unass,tail,t_tot,rss_mb] */
);

/* M7: Libxc & Francisco et al. (2016) DFT-IQA */
int32_t librsbint_libxc_version(int32_t *major, int32_t *minor, int32_t *micro);

int32_t librsbint_run_dft_iqa(
    librsbint_handle_t quad_handle,
    librsbint_handle_t part_handle,
    librsbint_handle_t sys_handle,
    librsbint_handle_t basis_handle,
    librsbint_handle_t state_handle,
    int32_t n_comp,
    const int32_t *func_ids,
    const double *comp_weights,
    double exx_override,              /* < 0.0 => use Libxc hybrid exx coef automatically */
    int32_t allow_experimental_non_atomic,
    int32_t backend,                  /* 0=direct, 1=fmm3d, 2=octree_fmm */
    double eps_fmm,
    int32_t duffy_order,
    int32_t nuclear_policy,           /* 0=separate, 1=by_basin */
    int32_t max_basins,
    int32_t *out_nbasins,
    int32_t *out_all_nuclei_assigned,
    int32_t *out_n_guarded,
    int64_t *basin_ids,
    int32_t *nucleus_to_basin,
    double *pop_alpha,
    double *pop_beta,
    double *kinetic_tau,
    double *kinetic_lap,
    double *v_en,
    double *v_nn,
    double *j_matrix,
    double *x_matrix,
    double *loc_idx,
    double *deloc_matrix,
    double *exc_semi_basin,
    double *lambda_scale,
    double *vxc_intra,
    double *e_self,
    double *v_cl,
    double *v_xc,
    double *e_inter,
    double *scalars_out               /* length 16: 12 standard + [exc_semi,exc_dft,hyb_ax,dft_add_res] */
);

/* M8: Correlated 2-RDM factorized IQA (CASSCF, MP2, generic 2-RDM) */
int32_t librsbint_run_rdm2_iqa(
    librsbint_handle_t quad_handle,
    librsbint_handle_t part_handle,
    librsbint_handle_t sys_handle,
    librsbint_handle_t basis_handle,
    librsbint_handle_t state_handle,
    int32_t nmo,
    const double *dm1_mo,             /* (nmo, nmo) C-order spin-summed 1-RDM in MO basis */
    const double *dm2_mo,             /* (nmo, nmo, nmo, nmo) C-order spin-summed 2-RDM */
    int32_t ordering,                 /* 1=chemist (pq|rs), 2=physicist <pr|qs> */
    double eig_tol,
    double tol_invariant,             /* < 0.0 => record invariants without failing (perturbative MP2) */
    int32_t backend,                  /* 0=direct, 1=fmm3d, 2=octree_fmm */
    double eps_fmm,
    int32_t duffy_order,
    int32_t nuclear_policy,           /* 0=separate, 1=by_basin */
    int32_t max_basins,
    int32_t *out_nbasins,
    int32_t *out_all_nuclei_assigned,
    int32_t *out_factor_rank,
    int64_t *basin_ids,
    int32_t *nucleus_to_basin,
    double *pop_alpha,
    double *pop_beta,
    double *kinetic_tau,
    double *kinetic_lap,
    double *v_en,
    double *v_nn,
    double *j_matrix,
    double *w_xc_matrix,              /* raw ordered W_xc(A,B) = W(A,B) - J(A,B) */
    double *w_full_matrix,            /* raw ordered full pair matrix W(A,B) = J(A,B) + W_xc(A,B) */
    double *e_self,
    double *v_cl,
    double *v_xc,
    double *e_inter,
    double *scalars_out               /* length 18: 12 std + [tr_val,tr_err,contr_err,disc_frob,recon_err,e_ee] */
);

/* Lightweight basin overlap localization, delocalization, and isodensity volume (for ELF/QTAIM analysis) */
int32_t librsbint_basin_overlaps(
    librsbint_handle_t quad_handle,
    librsbint_handle_t basis_handle,
    librsbint_handle_t state_handle,
    double rho_vol_cut,               /* isodensity cutoff in a.u. for basin volume (e.g. 1e-3, <=0 => full box) */
    int32_t max_basins,
    int32_t *out_nbasins,
    int64_t *basin_ids,
    double *loc_idx,                  /* length max_basins: localization index lambda(A) */
    double *deloc_matrix,             /* (max_basins, max_basins): delocalization delta(A, B) */
    double *volumes                   /* length max_basins: basin volume in bohr^3 */
);

/* Runtime scaling options, performance diagnostics, fragment grouping, and active-space CAS 2-RDM */
int32_t librsbint_set_iqa_options(
    int32_t localize_mos,             /* 1=enable built-in PM localization, 0=keep input MOs */
    double eps_screen,                /* energy-audited pair screening budget (Eh; 0.0 => unscreened) */
    int64_t max_memory_mb,            /* FMM3D workspace budget in MiB (e.g. 4096) */
    int32_t fmm_batch_cap             /* max simultaneous FMM3D density vectors nd (e.g. 32) */
);

/* Advanced quadrature, multipole, analytic row-sum, and ISDF/THC options (-1 / <=0 leaves unchanged) */
int32_t librsbint_set_advanced_options(
    int32_t cutcell_mode,             /* 0=off, 1=implicit (default), 2=all (incl. gradient-flow) */
    int32_t rule_family,              /* 0=tensor_gl (default), 1=minimal */
    int32_t use_beta_spheres,         /* 0=off, 1=on (default) */
    int32_t use_tail_frusta,          /* 0=off (default), 1=on */
    int32_t use_multipole_farfield,   /* 0=off, 1=on (default) */
    int32_t use_analytic_rowsum,      /* 0=off (default, preserves J+X cancellation), 1=on */
    int32_t isdf_mode,                /* 0=off, 1=auto (default), 2=on */
    double isdf_rank_factor           /* >0 sets ISDF rank factor (default 6.0); <=0 unchanged */
);

/* Complete critical-point topology discovery (attractors, BCPs+bond paths, RCPs, CCPs, Poincare-Hopf) */
int32_t librsbint_find_critical_points(
    librsbint_handle_t part_handle,
    int32_t use_degree_audit,         /* 1=Brouwer-Kronecker degree audit if Poincare-Hopf != 0 */
    int32_t max_cps,
    int32_t *out_ncps,
    int32_t *counts_out,              /* length 5: [n_attr, n_bond, n_ring, n_cage, poincare_hopf_res] */
    int32_t *cp_types,                /* length max_cps: -3=(3,-3), -1=(3,-1), +1=(3,+1), +3=(3,+3) */
    double *cp_coords,                /* (max_cps, 3) C-order */
    double *cp_vals,                  /* length max_cps */
    double *cp_hess_eigs,             /* (max_cps, 3) C-order */
    int32_t *cp_bond_attrs            /* (max_cps, 2) C-order: 1-based attractor slots for BCPs, else 0 */
);

int32_t librsbint_get_last_perf(
    double *timings_out,              /* length 8: [t_1e, t_coulomb, t_fmm, t_near, t_loc, t_exch, t_xc, t_tot] */
    int64_t *counts_out               /* length 3: [n_fmm_calls, n_pairs_total, n_pairs_kept] */
);

int32_t librsbint_set_basin_groups(
    int32_t n_raw,                    /* number of raw basin IDs; <=0 clears grouping */
    const int64_t *raw_basin_ids,     /* sorted raw basin IDs */
    const int32_t *raw_to_group,      /* 1-based group slot in 1..n_groups for each raw basin */
    int32_t n_groups                  /* number of logical fragment groups; <=0 clears grouping */
);

/* Point-group symmetry via linked libmolsymm (LIBRSBINT_ERR_NOT_BUILT if built without libmolsymm) */
int32_t librsbint_system_symmetry(
    librsbint_handle_t sys_handle,
    double tol_bohr,
    char *pg_buf,
    int32_t pg_buf_len,
    int32_t *out_order,
    int32_t *out_symmetry_number,
    int32_t *out_n_ops,
    int32_t *out_n_atom_orbits,
    int32_t *atom_is_rep              /* optional length natom (1=rep, 0=non-rep) or NULL */
);

/* Set or clear active basin/atom symmetry group action for symmetry-reduced 1e & 2e integration.
   Pass n_ops <= 0 or nb <= 0 (or NULL pointers) to clear. Permutations are 1-based. */
int32_t librsbint_set_basin_symmetry(
    int32_t nb,
    int32_t natom,
    int32_t n_ops,
    const int64_t *basin_ids,         /* length nb */
    const int32_t *basin_perm,        /* (n_ops, nb) C-order, 1-based */
    const int32_t *atom_perm,         /* (n_ops, natom) C-order, 1-based */
    const double *op_rot,             /* (n_ops, 3, 3) C-order input-frame R_g */
    const double *origin_bohr         /* length 3 */
);

int32_t librsbint_run_cas_rdm2_iqa(
    librsbint_handle_t quad_handle,
    librsbint_handle_t part_handle,
    librsbint_handle_t sys_handle,
    librsbint_handle_t basis_handle,
    librsbint_handle_t state_handle,
    int32_t n_core,
    int32_t n_act,
    const double *dm1_act,            /* (n_act, n_act) C-order spin-summed active 1-RDM */
    const double *dm2_act,            /* (n_act, n_act, n_act, n_act) C-order spin-summed active 2-RDM */
    int32_t ordering,                 /* 1=chemist, 2=physicist */
    double eig_tol,
    double tol_invariant,
    int32_t backend,                  /* 0=direct, 1=fmm3d, 2=octree_fmm */
    double eps_fmm,
    int32_t duffy_order,
    int32_t nuclear_policy,           /* 0=separate, 1=by_basin */
    int32_t max_basins,
    int32_t *out_nbasins,
    int32_t *out_all_nuclei_assigned,
    int32_t *out_factor_rank,
    int64_t *basin_ids,
    int32_t *nucleus_to_basin,
    double *pop_alpha,
    double *pop_beta,
    double *kinetic_tau,
    double *kinetic_lap,
    double *v_en,
    double *v_nn,
    double *j_matrix,
    double *w_xc_matrix,
    double *w_full_matrix,
    double *e_self,
    double *v_cl,
    double *v_xc,
    double *e_inter,
    double *scalars_out               /* length 18 */
);

/* ================= Periodic Boundary Conditions (0D/1D/2D Slab/3D Solid) ================= */

int32_t librsbint_create_system_pbc(
    int32_t natom,
    const int32_t *atomic_numbers,
    const double *nuclear_charges,
    const double *coords_bohr,        /* (natom, 3) C-order == (3, natom) F-order */
    const double *lattice_bohr,       /* (3, 3) C-order rows = a1, a2, a3 (bohr) == cols in F-order */
    const int32_t *pbc_flags,         /* length 3: 1=periodic, 0=open (e.g. [1,1,0] slab, [1,1,1] solid) */
    double net_charge,
    int32_t spin_mult,
    librsbint_handle_t *out_handle
);

int32_t librsbint_basis_set_lattice(
    librsbint_handle_t basis_handle,
    librsbint_handle_t sys_handle,
    double r_cut_override             /* <= 0.0 => automatic screening cutoff */
);

int32_t librsbint_create_state_bloch(
    librsbint_handle_t basis_handle,
    int32_t nao,
    int32_t nk,
    const double *kpts_cart,          /* (nk, 3) C-order bohr^-1 */
    const double *k_weights,          /* length nk, sum = 1 */
    const double *overlap_k_re,       /* (nk, nao, nao) C-order */
    const double *overlap_k_im,       /* (nk, nao, nao) C-order */
    const double *dm_k_a_re,          /* (nk, nao, nao) C-order */
    const double *dm_k_a_im,          /* (nk, nao, nao) C-order */
    const double *dm_k_b_re,          /* (nk, nao, nao) C-order */
    const double *dm_k_b_im,          /* (nk, nao, nao) C-order */
    double n_alpha,
    double n_beta,
    int32_t is_restricted,
    int32_t nmo,                      /* 0 if MOs omitted */
    const double *mo_k_a_re,          /* optional (nk, nmo, nao) C-order -> F (nao, nmo, nk) */
    const double *mo_k_a_im,
    const double *mo_occ_k_a,         /* optional (nk, nmo) C-order -> F (nmo, nk) */
    const double *mo_k_b_re,
    const double *mo_k_b_im,
    const double *mo_occ_k_b,
    double tol_norm,
    librsbint_handle_t *out_handle
);

int32_t librsbint_create_periodic_grid(
    librsbint_handle_t sys_handle,
    int32_t nx,
    int32_t ny,
    int32_t nz,
    const double *val_a,              /* (nz, ny, nx) C-order == (nx, ny, nz) F-order */
    const double *val_b,              /* optional spin-beta or NULL */
    librsbint_handle_t *out_grid_handle
);

int32_t librsbint_periodic_grid_set_tau(
    librsbint_handle_t grid_handle,
    const double *tau_a,              /* (nz, ny, nx) C-order */
    const double *tau_b               /* optional or NULL */
);

int32_t librsbint_periodic_grid_set_bloch(
    librsbint_handle_t grid_handle,
    int32_t unx,
    int32_t uny,
    int32_t unz,
    int32_t nk,
    int32_t nband_a,
    const double *kpts_cart,          /* (nk, 3) C-order */
    const double *k_weights,          /* length nk */
    const double *occ_a,              /* (nk, nband_a) C-order -> F (nband_a, nk) */
    const double *u_a_re,             /* (nk, nband_a, unz, uny, unx) C-order -> F (unx,uny,unz,nband,nk) */
    const double *u_a_im,
    int32_t nband_b,                  /* 0 if restricted */
    const double *occ_b,
    const double *u_b_re,
    const double *u_b_im
);

int32_t librsbint_create_state_from_grid(
    librsbint_handle_t grid_handle,
    double n_alpha,
    double n_beta,
    librsbint_handle_t *out_state_handle
);

int32_t librsbint_create_partition_grid(
    librsbint_handle_t sys_handle,
    librsbint_handle_t grid_handle,
    int32_t ngrid_axis,
    int32_t use_log_flow,             /* 1=ln(f) for positive density, 0=raw f */
    librsbint_handle_t *out_part_handle
);

int32_t librsbint_yt_integrate_grid(
    librsbint_handle_t sys_handle,
    int32_t nx,
    int32_t ny,
    int32_t nz,
    const double *ref_grid,           /* (nz, ny, nx) C-order == (nx, ny, nz) F-order */
    int32_t n_extra,
    const double *extra_grids,        /* optional (n_extra, nz, ny, nx) C-order or NULL */
    double rho_vac,
    double merge_tol,
    int32_t max_basins,
    int32_t *out_nbasins,
    double *attr_coords,              /* (max_basins, 3) C-order */
    double *attr_vals,                /* length max_basins */
    double *volumes,                  /* length max_basins */
    double *ref_integrals,            /* length max_basins */
    double *extra_integrals,          /* (n_extra, max_basins) C-order -> F (max_basins, n_extra) */
    double *stats_out                 /* length 5: [n_act, n_bnd, n_vac, vac_vol, vac_ref_int] */
);

int32_t librsbint_bloch_delocalization(
    librsbint_handle_t quad_handle,
    librsbint_handle_t basis_handle,  /* 0 for grid/PW Bloch state */
    librsbint_handle_t state_handle,
    double r_max,
    int32_t max_basins,
    int32_t max_t,
    int32_t *out_nbasins,
    int32_t *out_nt,
    int64_t *basin_ids,               /* length max_basins */
    double *loc_idx,                  /* length max_basins */
    int32_t *t_int,                   /* (max_t, 3) C-order */
    double *t_cart,                   /* (max_t, 3) C-order */
    double *deloc_t                   /* (max_t, max_basins, max_basins) C-order -> F (nb, nb, nt) */
);

int32_t librsbint_pbc_ewald_coulomb(
    librsbint_handle_t quad_handle,
    librsbint_handle_t sys_handle,
    librsbint_handle_t basis_handle,  /* 0 for grid/PW state */
    librsbint_handle_t state_handle,
    double eta_override,              /* <= 0.0 => automatic optimal eta */
    int32_t max_basins,
    int32_t *out_nbasins,
    int64_t *basin_ids,
    double *j_pbc,                    /* (max_basins, max_basins) C-order */
    double *v_en_pbc,                 /* (max_basins, natom) C-order */
    double *j_self_bare,              /* length max_basins */
    double *v_en_self,                /* (max_basins, natom) C-order */
    double *scalars_out               /* length 4: [e_hartree, e_ven, e_vnn, e_ewald_tot] */
);

int32_t librsbint_pbc_hf_exchange(
    librsbint_handle_t quad_handle,
    librsbint_handle_t basis_handle,  /* 0 for grid/PW state */
    librsbint_handle_t state_handle,
    int32_t exxdiv,                   /* 0=none, 1=ewald */
    double eta_override,              /* <= 0.0 => automatic */
    int32_t max_basins,
    int32_t *out_nbasins,
    int64_t *basin_ids,
    double *x_pbc,                    /* (max_basins, max_basins) C-order */
    double *out_e_exchange
);

int32_t librsbint_pbc_semilocal_xc(
    librsbint_handle_t quad_handle,
    librsbint_handle_t basis_handle,  /* 0 for grid/PW state */
    librsbint_handle_t state_handle,
    int32_t n_comp,
    const int32_t *func_ids,
    const double *comp_weights,
    int32_t max_basins,
    int32_t *out_nbasins,
    int64_t *basin_ids,
    double *exc_semi_basin,
    double *out_exc_total
);

#ifdef __cplusplus
}
#endif

#endif /* LIBRSBINT_H */
