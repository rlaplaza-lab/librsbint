module librsbint_c_api
  use librsbint_c_api_state,     only: system_t, system_compute_vnn, system_dtor
  use librsbint_c_api_core,      only: librsbint_init, librsbint_finalize, librsbint_version, &
                                       librsbint_features, librsbint_build_summary, &
                                       librsbint_last_error, librsbint_mpi_rank_size, &
                                       librsbint_omp_max_threads, librsbint_destroy_handle, &
                                       librsbint_active_handles, librsbint_compensated_sum, &
                                       librsbint_create_system, librsbint_system_nuclear_repulsion, &
                                       librsbint_system_natom, librsbint_create_basis, &
                                       librsbint_basis_nao, librsbint_create_state, c_state_set_mos, &
                                       librsbint_eval_ao, librsbint_eval_density_fields, &
                                       c_set_iqa_options, c_set_advanced_options, &
                                       c_get_last_perf, c_set_basin_groups, &
                                       c_system_symmetry, c_set_basin_symmetry
  use librsbint_c_api_partition, only: librsbint_create_partition_field, &
                                       librsbint_create_partition_implicit, &
                                       librsbint_create_partition_boolean, &
                                       librsbint_partition_nbasins, &
                                       librsbint_partition_attractors, librsbint_classify_points, &
                                       librsbint_build_quadrature_electronic, &
                                       librsbint_quadrature_info, c_find_critical_points
  use librsbint_c_api_iqa,       only: librsbint_integrate_1e, c_coulomb_matrix, c_hf_exchange, &
                                       c_basin_overlaps, c_run_hf_iqa, c_libxc_version, &
                                       c_run_dft_iqa, c_run_rdm2_iqa, c_run_cas_rdm2_iqa
  use librsbint_c_api_pbc,       only: c_create_system_pbc, c_basis_set_lattice, &
                                       c_create_state_bloch, c_create_periodic_grid, &
                                       c_periodic_grid_set_tau, c_periodic_grid_set_bloch, &
                                       c_create_state_from_grid, c_create_partition_grid, &
                                       c_yt_integrate_grid, c_bloch_delocalization, &
                                       c_pbc_ewald_coulomb, c_pbc_hf_exchange, c_pbc_semilocal_xc
  implicit none
  private

  public :: system_t, system_compute_vnn, system_dtor, &
            librsbint_init, librsbint_finalize, librsbint_version, &
            librsbint_features, librsbint_build_summary, librsbint_last_error, &
            librsbint_mpi_rank_size, librsbint_omp_max_threads, librsbint_destroy_handle, &
            librsbint_active_handles, librsbint_compensated_sum, librsbint_create_system, &
            librsbint_system_nuclear_repulsion, librsbint_system_natom, &
            librsbint_create_basis, librsbint_basis_nao, librsbint_create_state, c_state_set_mos, &
            librsbint_eval_ao, librsbint_eval_density_fields, c_set_iqa_options, &
            c_set_advanced_options, c_get_last_perf, c_set_basin_groups, &
            c_system_symmetry, c_set_basin_symmetry, librsbint_create_partition_field, &
            librsbint_create_partition_implicit, librsbint_create_partition_boolean, &
            librsbint_partition_nbasins, librsbint_partition_attractors, &
            librsbint_classify_points, librsbint_build_quadrature_electronic, &
            librsbint_quadrature_info, c_find_critical_points, librsbint_integrate_1e, &
            c_coulomb_matrix, c_hf_exchange, c_basin_overlaps, c_run_hf_iqa, &
            c_libxc_version, c_run_dft_iqa, c_run_rdm2_iqa, c_run_cas_rdm2_iqa, &
            c_create_system_pbc, c_basis_set_lattice, c_create_state_bloch, &
            c_create_periodic_grid, c_periodic_grid_set_tau, c_periodic_grid_set_bloch, &
            c_create_state_from_grid, c_create_partition_grid, c_yt_integrate_grid, &
            c_bloch_delocalization, c_pbc_ewald_coulomb, c_pbc_hf_exchange, c_pbc_semilocal_xc
end module librsbint_c_api
