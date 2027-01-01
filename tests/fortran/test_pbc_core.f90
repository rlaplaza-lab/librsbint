program test_pbc_core
  use librsbint_kinds,           only: dp, i32, i64
  use librsbint_constants,       only: TWO_PI
  use librsbint_errors,          only: error_t
  use librsbint_lattice,         only: lattice_t, lattice_init, lattice_mic_vec, &
                                       ewald_nuclear_repulsion
  use librsbint_periodic_grid,   only: periodic_grid_t, periodic_grid_init, &
                                       periodic_grid_eval_scalar_batch
  use librsbint_field_api,       only: field_t, field_make_periodic_grid, field_eval_batch
  use librsbint_partition,       only: partition_t, PART_KIND_GRADIENT_FIELD
  use librsbint_attractors,      only: partition_from_field
  use librsbint_saddle_dynamics, only: cp_network_t, discover_all_critical_points
  use librsbint_adaptive,        only: quadrature_t, build_adaptive_quadrature
  use librsbint_yt_grid,         only: yt_results_t, yt_partition_and_integrate
  use librsbint_test_utils,      only: assert_ok, assert_close
  implicit none

  call test_lll_mic_exactness()
  call test_ewald_madelung_constants()
  call test_bspline_convergence_and_slab()
  call test_periodic_topology_octree_and_yt()

  write(*, '(A)') "PASS: test_pbc_core"

contains

  subroutine test_lll_mic_exactness()
    type(lattice_t) :: lat
    type(error_t)   :: err
    real(dp) :: a_mat(3, 3), p1(3), p2(3), d_mic(3), cand(3), best_r2, r2
    integer(i32) :: icase, itry, i1, i2, i3, lim1, lim2, lim3
    logical :: pbc(3)

    do icase = 1_i32, 4_i32
      select case (icase)
      case (1_i32)
        a_mat = reshape([6.0_dp, 0.0_dp, 0.0_dp, &
                         0.0_dp, 6.0_dp, 0.0_dp, &
                         0.0_dp, 0.0_dp, 6.0_dp], [3, 3])
        pbc = [.true., .true., .true.]
      case (2_i32)
        a_mat = reshape([5.0_dp, 0.0_dp, 0.0_dp, &
                        -2.5_dp, 2.5_dp * sqrt(3.0_dp), 0.0_dp, &
                         0.0_dp, 0.0_dp, 8.0_dp], [3, 3])
        pbc = [.true., .true., .true.]
      case (3_i32)
        a_mat = reshape([2.0_dp, 0.0_dp, 0.0_dp, &
                         10.0_dp, 2.0_dp, 0.0_dp, &
                         14.0_dp, 8.0_dp, 2.0_dp], [3, 3])
        pbc = [.true., .true., .true.]
      case (4_i32)
        a_mat = reshape([3.0_dp, 0.0_dp, 0.0_dp, &
                         9.0_dp, 3.0_dp, 0.0_dp, &
                         0.0_dp, 0.0_dp, 18.0_dp], [3, 3])
        pbc = [.true., .true., .false.]
      case default
        error stop "unexpected icase"
      end select

      call lattice_init(a_mat, pbc, lat, err)
      call assert_ok(err, "lattice_init MIC")

      lim1 = merge(10_i32, 0_i32, pbc(1))
      lim2 = merge(10_i32, 0_i32, pbc(2))
      lim3 = merge(10_i32, 0_i32, pbc(3))

      do itry = 1_i32, 25_i32
        p1 = [0.13_dp * itry, 0.29_dp * itry, 0.41_dp * itry]
        p2 = [0.71_dp * itry + 1.3_dp, -0.37_dp * itry, 0.89_dp * itry - 2.1_dp]
        call lattice_mic_vec(lat, p2, p1, d_mic)

        ! Soundness: d_mic - (p1 - p2) must be an exact integer lattice translation on periodic axes
        block
          real(dp) :: shift_f(3), f0(3), base_d(3)
          integer(i32) :: k_ax
          shift_f = matmul(lat%a_inv, d_mic - (p1 - p2))
          do k_ax = 1_i32, 3_i32
            if (pbc(k_ax)) then
              call assert_close(shift_f(k_ax), real(nint(shift_f(k_ax)), dp), 1.0e-10_dp, &
                                "LLL MIC integer shift")
            else
              call assert_close(shift_f(k_ax), 0.0_dp, 1.0e-10_dp, "LLL MIC open axis zero shift")
            end if
          end do
          ! Brute-force optimality around the rounded original cell image
          f0 = matmul(lat%a_inv, p1 - p2)
          base_d = p1 - p2
          do k_ax = 1_i32, 3_i32
            if (pbc(k_ax)) base_d = base_d - real(nint(f0(k_ax)), dp) * a_mat(:, k_ax)
          end do
          best_r2 = huge(1.0_dp)
          do i3 = -lim3, lim3
            do i2 = -lim2, lim2
              do i1 = -lim1, lim1
                cand = base_d + real(i1, dp) * a_mat(:, 1) + &
                                real(i2, dp) * a_mat(:, 2) + &
                                real(i3, dp) * a_mat(:, 3)
                r2 = dot_product(cand, cand)
                if (r2 < best_r2) best_r2 = r2
              end do
            end do
          end do
          if (sqrt(dot_product(d_mic, d_mic)) > sqrt(best_r2) + 1.0e-11_dp) then
            write(*, *) "FAIL LLL MIC suboptimal:", sqrt(dot_product(d_mic, d_mic)), sqrt(best_r2)
            error stop "LLL MIC suboptimal"
          end if
        end block
      end do
    end do
  end subroutine test_lll_mic_exactness

  subroutine test_ewald_madelung_constants()
    type(lattice_t) :: lat
    type(error_t)   :: err
    real(dp) :: a_mat(3, 3), e_nn, e_ref, e_2d_a, e_2d_b
    real(dp) :: coords_sc(3, 1), q_sc(1)
    real(dp) :: coords_cscl(3, 2), q_cscl(2)
    real(dp) :: coords_nacl(3, 8), q_nacl(8)
    real(dp) :: coords_2d(3, 2), q_2d(2)
    real(dp), parameter :: MAD_SC   = 2.83729747948549_dp
    real(dp), parameter :: MAD_CSCL = 1.76267477307099_dp
    real(dp), parameter :: MAD_NACL = 1.74756459463318_dp
    real(dp) :: L

    ! 1. Simple cubic single charge (+1 in neutralizing background): E = -MAD_SC / (2 L)
    L = 5.0_dp
    a_mat = reshape([L, 0.0_dp, 0.0_dp, 0.0_dp, L, 0.0_dp, 0.0_dp, 0.0_dp, L], [3, 3])
    call lattice_init(a_mat, [.true., .true., .true.], lat, err)
    call assert_ok(err, "lattice_init SC")
    coords_sc(:, 1) = [0.0_dp, 0.0_dp, 0.0_dp]
    q_sc = [1.0_dp]
    call ewald_nuclear_repulsion(lat, 1_i32, q_sc, coords_sc, e_nn, err)
    call assert_ok(err, "ewald SC")
    e_ref = -0.5_dp * MAD_SC / L
    call assert_close(e_nn, e_ref, 1.0e-11_dp, "Ewald SC Madelung")

    ! 2. CsCl (2 ions, r_nn = sqrt(3)/2 * L): E = -MAD_CSCL / r_nn
    L = 7.0_dp
    a_mat = reshape([L, 0.0_dp, 0.0_dp, 0.0_dp, L, 0.0_dp, 0.0_dp, 0.0_dp, L], [3, 3])
    call lattice_init(a_mat, [.true., .true., .true.], lat, err)
    call assert_ok(err, "lattice_init CsCl")
    coords_cscl(:, 1) = [0.0_dp, 0.0_dp, 0.0_dp]
    coords_cscl(:, 2) = [0.5_dp * L, 0.5_dp * L, 0.5_dp * L]
    q_cscl = [1.0_dp, -1.0_dp]
    call ewald_nuclear_repulsion(lat, 2_i32, q_cscl, coords_cscl, e_nn, err)
    call assert_ok(err, "ewald CsCl")
    e_ref = -MAD_CSCL / (0.5_dp * sqrt(3.0_dp) * L)
    call assert_close(e_nn, e_ref, 1.0e-11_dp, "Ewald CsCl Madelung")

    ! 3. NaCl conventional cell (8 ions = 4 formula units, r_nn = L/2): E = -4 * MAD_NACL / (L/2)
    L = 10.0_dp
    a_mat = reshape([L, 0.0_dp, 0.0_dp, 0.0_dp, L, 0.0_dp, 0.0_dp, 0.0_dp, L], [3, 3])
    call lattice_init(a_mat, [.true., .true., .true.], lat, err)
    call assert_ok(err, "lattice_init NaCl")
    coords_nacl(:, 1) = [0.0_dp, 0.0_dp, 0.0_dp] * L
    coords_nacl(:, 2) = [0.5_dp, 0.5_dp, 0.0_dp] * L
    coords_nacl(:, 3) = [0.5_dp, 0.0_dp, 0.5_dp] * L
    coords_nacl(:, 4) = [0.0_dp, 0.5_dp, 0.5_dp] * L
    coords_nacl(:, 5) = [0.5_dp, 0.0_dp, 0.0_dp] * L
    coords_nacl(:, 6) = [0.0_dp, 0.5_dp, 0.0_dp] * L
    coords_nacl(:, 7) = [0.0_dp, 0.0_dp, 0.5_dp] * L
    coords_nacl(:, 8) = [0.5_dp, 0.5_dp, 0.5_dp] * L
    q_nacl = [1.0_dp, 1.0_dp, 1.0_dp, 1.0_dp, -1.0_dp, -1.0_dp, -1.0_dp, -1.0_dp]
    call ewald_nuclear_repulsion(lat, 8_i32, q_nacl, coords_nacl, e_nn, err)
    call assert_ok(err, "ewald NaCl")
    e_ref = -4.0_dp * MAD_NACL / (0.5_dp * L)
    call assert_close(e_nn, e_ref, 1.0e-11_dp, "Ewald NaCl Madelung")

    ! 4. 2D slab Ewald vacuum-height invariance (Parry 2D neutral dipole sheet is independent of Lz)
    a_mat = reshape([6.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 6.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 20.0_dp], [3, 3])
    call lattice_init(a_mat, [.true., .true., .false.], lat, err)
    call assert_ok(err, "lattice_init 2D slab A")
    coords_2d(:, 1) = [1.0_dp, 1.0_dp, 9.0_dp]
    coords_2d(:, 2) = [4.0_dp, 4.0_dp, 11.0_dp]
    q_2d = [1.0_dp, -1.0_dp]
    call ewald_nuclear_repulsion(lat, 2_i32, q_2d, coords_2d, e_2d_a, err)
    call assert_ok(err, "ewald 2D slab A")

    a_mat = reshape([6.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 6.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 40.0_dp], [3, 3])
    call lattice_init(a_mat, [.true., .true., .false.], lat, err)
    call assert_ok(err, "lattice_init 2D slab B")
    call ewald_nuclear_repulsion(lat, 2_i32, q_2d, coords_2d, e_2d_b, err)
    call assert_ok(err, "ewald 2D slab B")
    call assert_close(e_2d_a, e_2d_b, 1.0e-10_dp, "Ewald 2D Parry Lz-invariance")
  end subroutine test_ewald_madelung_constants

  subroutine test_bspline_convergence_and_slab()
    type(lattice_t)       :: lat
    type(periodic_grid_t) :: g16, g32, gslab
    type(error_t)         :: err
    real(dp) :: a_mat(3, 3), L, r(3, 1), v16(1), g_16(3, 1), h_16(6, 1)
    real(dp) :: v32(1), g_32(3, 1), h_32(6, 1), vs(1), gs(3, 1), hs(6, 1)
    real(dp) :: v_ex, g_ex(3), h_ex(6), kx, ky, kz, ev16, ev32, eg16, eg32, eh16, eh32
    real(dp), allocatable :: f16(:,:,:), f32(:,:,:), fs(:,:,:)
    integer(i32) :: ix, iy, iz, n1, n2
    real(dp) :: x, y, z

    L = 6.0_dp
    a_mat = reshape([L, 0.0_dp, 0.0_dp, 0.0_dp, L, 0.0_dp, 0.0_dp, 0.0_dp, L], [3, 3])
    call lattice_init(a_mat, [.true., .true., .true.], lat, err)
    call assert_ok(err, "lattice_init bspline")

    n1 = 16_i32; n2 = 32_i32
    allocate(f16(n1, n1, n1), f32(n2, n2, n2))
    kx = TWO_PI / L; ky = TWO_PI / L; kz = TWO_PI / L

    do iz = 1_i32, n1
      z = real(iz - 1_i32, dp) / real(n1, dp) * L
      do iy = 1_i32, n1
        y = real(iy - 1_i32, dp) / real(n1, dp) * L
        do ix = 1_i32, n1
          x = real(ix - 1_i32, dp) / real(n1, dp) * L
          f16(ix, iy, iz) = 2.0_dp + cos(kx * x) * cos(ky * y) * cos(kz * z)
        end do
      end do
    end do
    do iz = 1_i32, n2
      z = real(iz - 1_i32, dp) / real(n2, dp) * L
      do iy = 1_i32, n2
        y = real(iy - 1_i32, dp) / real(n2, dp) * L
        do ix = 1_i32, n2
          x = real(ix - 1_i32, dp) / real(n2, dp) * L
          f32(ix, iy, iz) = 2.0_dp + cos(kx * x) * cos(ky * y) * cos(kz * z)
        end do
      end do
    end do

    call periodic_grid_init(lat, n1, n1, n1, f16, g16, err)
    call assert_ok(err, "periodic_grid_init 16")
    call periodic_grid_init(lat, n2, n2, n2, f32, g32, err)
    call assert_ok(err, "periodic_grid_init 32")

    ! Evaluate across periodic wrap boundary (x > L, y < 0)
    r(:, 1) = [L + 1.13_dp, -0.77_dp, 2.41_dp]
    x = r(1, 1); y = r(2, 1); z = r(3, 1)
    v_ex = 2.0_dp + cos(kx * x) * cos(ky * y) * cos(kz * z)
    g_ex = [-kx * sin(kx * x) * cos(ky * y) * cos(kz * z), &
            -ky * cos(kx * x) * sin(ky * y) * cos(kz * z), &
            -kz * cos(kx * x) * cos(ky * y) * sin(kz * z)]
    ! Packed upper Hessian: (xx, xy, xz, yy, yz, zz)
    h_ex(1) = -kx * kx * cos(kx * x) * cos(ky * y) * cos(kz * z)
    h_ex(2) =  kx * ky * sin(kx * x) * sin(ky * y) * cos(kz * z)
    h_ex(3) =  kx * kz * sin(kx * x) * cos(ky * y) * sin(kz * z)
    h_ex(4) = -ky * ky * cos(kx * x) * cos(ky * y) * cos(kz * z)
    h_ex(5) =  ky * kz * cos(kx * x) * sin(ky * y) * sin(kz * z)
    h_ex(6) = -kz * kz * cos(kx * x) * cos(ky * y) * cos(kz * z)

    call periodic_grid_eval_scalar_batch(g16, r, v16, grad=g_16, hess=h_16)
    call periodic_grid_eval_scalar_batch(g32, r, v32, grad=g_32, hess=h_32)

    ev16 = abs(v16(1) - v_ex); ev32 = abs(v32(1) - v_ex)
    eg16 = maxval(abs(g_16(:, 1) - g_ex)); eg32 = maxval(abs(g_32(:, 1) - g_ex))
    eh16 = maxval(abs(h_16(:, 1) - h_ex)); eh32 = maxval(abs(h_32(:, 1) - h_ex))

    if (ev32 > 1.0e-4_dp .or. ev16 / max(ev32, 1.0e-15_dp) < 12.0_dp) then
      write(*, *) "FAIL B-spline O(h^4) val:", ev16, ev32
      error stop "bspline val convergence"
    end if
    if (eg32 > 5.0e-4_dp .or. eg16 / max(eg32, 1.0e-15_dp) < 6.5_dp) then
      write(*, *) "FAIL B-spline O(h^3) grad:", eg16, eg32
      error stop "bspline grad convergence"
    end if
    if (eh32 > 5.0e-3_dp .or. eh16 / max(eh32, 1.0e-15_dp) < 3.5_dp) then
      write(*, *) "FAIL B-spline O(h^2) hess:", eh16, eh32
      error stop "bspline hess convergence"
    end if

    ! Test 2D slab clamped spline along open z axis
    a_mat = reshape([L, 0.0_dp, 0.0_dp, 0.0_dp, L, 0.0_dp, 0.0_dp, 0.0_dp, 12.0_dp], [3, 3])
    call lattice_init(a_mat, [.true., .true., .false.], lat, err)
    call assert_ok(err, "lattice_init 2D slab bspline")
    allocate(fs(16, 16, 32))
    do iz = 1_i32, 32_i32
      z = real(iz - 1_i32, dp) / 31.0_dp * 12.0_dp
      do iy = 1_i32, 16_i32
        y = real(iy - 1_i32, dp) / 16.0_dp * L
        do ix = 1_i32, 16_i32
          x = real(ix - 1_i32, dp) / 16.0_dp * L
          fs(ix, iy, iz) = (1.5_dp + 0.4_dp * cos(kx * x) * cos(ky * y)) * exp(-0.5_dp * (z - 6.0_dp)**2)
        end do
      end do
    end do
    call periodic_grid_init(lat, 16_i32, 16_i32, 32_i32, fs, gslab, err)
    call assert_ok(err, "periodic_grid_init slab")
    r(:, 1) = [1.2_dp, 2.3_dp, 6.4_dp]
    call periodic_grid_eval_scalar_batch(gslab, r, vs, grad=gs, hess=hs)
    v_ex = (1.5_dp + 0.4_dp * cos(kx * r(1, 1)) * cos(ky * r(2, 1))) * exp(-0.5_dp * (r(3, 1) - 6.0_dp)**2)
    call assert_close(vs(1), v_ex, 2.0e-3_dp, "2D slab clamped spline eval")

    deallocate(f16, f32, fs)
  end subroutine test_bspline_convergence_and_slab

  subroutine test_periodic_topology_octree_and_yt()
    type(lattice_t)               :: lat
    type(periodic_grid_t), target :: pgrid1, pgrid2
    type(field_t),         target :: fld1, fld2
    type(partition_t)             :: part1, part2
    type(cp_network_t)            :: cpr
    type(quadrature_t)            :: quad2
    type(yt_results_t)            :: yt2, ytslab
    type(error_t)                 :: err
    real(dp) :: a_mat(3, 3), L, bmin(3), bmax(3), kx, ky, kz, x, y, z
    real(dp), allocatable :: g1(:,:,:), g2(:,:,:), gs(:,:,:), qvals(:)
    real(dp), allocatable :: attr_pos(:,:), attr_val(:), attr_eigs(:,:)
    integer(i32), parameter :: NG = 24_i32
    integer(i32) :: ix, iy, iz, ia
    integer(i64) :: iq
    real(dp) :: tot_vol, tot_int, b1_int, b2_int

    L = 6.0_dp
    a_mat = reshape([L, 0.0_dp, 0.0_dp, 0.0_dp, L, 0.0_dp, 0.0_dp, 0.0_dp, L], [3, 3])
    call lattice_init(a_mat, [.true., .true., .true.], lat, err)
    call assert_ok(err, "lattice_init topo")

    allocate(g1(NG, NG, NG), g2(NG, NG, NG))
    kx = TWO_PI / L; ky = TWO_PI / L; kz = TWO_PI / L
    do iz = 1_i32, NG
      z = real(iz - 1_i32, dp) / real(NG, dp) * L
      do iy = 1_i32, NG
        y = real(iy - 1_i32, dp) / real(NG, dp) * L
        do ix = 1_i32, NG
          x = real(ix - 1_i32, dp) / real(NG, dp) * L
          g1(ix, iy, iz) = 3.5_dp + cos(kx * x) + cos(ky * y) + cos(kz * z)
          g2(ix, iy, iz) = 4.0_dp + cos(2.0_dp * kx * x) + cos(ky * y) + cos(kz * z)
        end do
      end do
    end do

    ! A. 1-attractor periodic topology + Morse relation (chi = 0)
    call periodic_grid_init(lat, NG, NG, NG, g1, pgrid1, err)
    call assert_ok(err, "periodic_grid_init g1")
    call field_make_periodic_grid(pgrid1, fld1, err, use_log_flow=.false.)
    call assert_ok(err, "field_make_periodic_grid g1")
    bmin = 0.0_dp; bmax = L
    call partition_from_field(PART_KIND_GRADIENT_FIELD, fld1, bmin, bmax, part1, err, ngrid_axis=9_i32)
    call assert_ok(err, "partition_from_field g1")
    allocate(attr_pos(3, part1%nbasins), attr_val(part1%nbasins), attr_eigs(3, part1%nbasins))
    do ia = 1_i32, part1%nbasins
      attr_pos(:, ia)  = part1%basins(ia)%attractor_pos
      attr_val(ia)     = part1%basins(ia)%attractor_val
      attr_eigs(:, ia) = part1%basins(ia)%hess_eigs
    end do
    call discover_all_critical_points(fld1, part1%nbasins, attr_pos, &
                                      attr_val, attr_eigs, bmin, bmax, cpr, err)
    call assert_ok(err, "discover_all_critical_points g1")
    deallocate(attr_pos, attr_val, attr_eigs)
    if (cpr%n_attractors /= 1_i32 .or. cpr%n_bonds /= 3_i32 .or. &
        cpr%n_rings /= 3_i32 .or. cpr%n_cages /= 1_i32 .or. cpr%poincare_hopf_residual /= 0_i32) then
      write(*, '(A,5I4)') "FAIL periodic Morse 1-basin CPs:", &
        cpr%n_attractors, cpr%n_bonds, cpr%n_rings, cpr%n_cages, cpr%poincare_hopf_residual
      error stop "periodic Morse failed"
    end if

    ! B. 2-basin crystal: adaptive octree AND parallel radix-sort YT
    call periodic_grid_init(lat, NG, NG, NG, g2, pgrid2, err)
    call assert_ok(err, "periodic_grid_init g2")
    call field_make_periodic_grid(pgrid2, fld2, err, use_log_flow=.false.)
    call assert_ok(err, "field_make_periodic_grid g2")
    call partition_from_field(PART_KIND_GRADIENT_FIELD, fld2, bmin, bmax, part2, err, ngrid_axis=11_i32)
    call assert_ok(err, "partition_from_field g2")
    if (part2%nbasins /= 2_i32) then
      write(*, *) "FAIL 2-basin nbasins:", part2%nbasins
      error stop "2-basin count"
    end if
    call build_adaptive_quadrature(part2, bmin, bmax, quad2, err, fld=fld2, atol=1.0e-3_dp, &
                                   init_level=2_i32, max_depth=5_i32, max_points=60000_i64, rule_order=4_i32)
    call assert_ok(err, "build_adaptive_quadrature g2")
    tot_vol = sum(quad2%w(1:quad2%nq))
    call assert_close(tot_vol, L**3, 1.0e-9_dp, "periodic octree volume conservation")
    allocate(qvals(quad2%nq))
    call field_eval_batch(fld2, quad2%x(:, 1:quad2%nq), qvals, err=err)
    call assert_ok(err, "field_eval_batch g2")
    b1_int = 0.0_dp; b2_int = 0.0_dp
    do iq = 1_i64, quad2%nq
      if (quad2%basin_id(iq) == part2%basins(1)%id) then
        b1_int = b1_int + quad2%w(iq) * qvals(iq)
      else if (quad2%basin_id(iq) == part2%basins(2)%id) then
        b2_int = b2_int + quad2%w(iq) * qvals(iq)
      end if
    end do
    deallocate(qvals)
    call assert_close(b1_int + b2_int, 4.0_dp * L**3, 5.0e-2_dp, "periodic octree total integral")
    call assert_close(b1_int, 2.0_dp * L**3, 5.0e-2_dp, "periodic octree basin 1 integral")

    ! Parallel radix-sort YT on g2
    call yt_partition_and_integrate(lat, NG, NG, NG, g2, yt2, err, rho_vac=0.0_dp)
    call assert_ok(err, "yt_partition_and_integrate g2")
    if (yt2%nbasins /= 2_i32) then
      write(*, *) "FAIL YT nbasins:", yt2%nbasins
      error stop "YT 2-basin count"
    end if
    call assert_close(sum(yt2%volumes), L**3, 1.0e-9_dp, "YT volume conservation")
    tot_int = sum(yt2%ref_integrals)
    call assert_close(tot_int, 4.0_dp * L**3, 1.0e-9_dp, "YT integral conservation")
    call assert_close(yt2%ref_integrals(1), 2.0_dp * L**3, 1.0e-6_dp, "YT basin 1 exact")

    ! C. 2D slab YT with vacuum culling
    a_mat = reshape([L, 0.0_dp, 0.0_dp, 0.0_dp, L, 0.0_dp, 0.0_dp, 0.0_dp, 24.0_dp], [3, 3])
    call lattice_init(a_mat, [.true., .true., .false.], lat, err)
    call assert_ok(err, "lattice_init YT slab")
    allocate(gs(16, 16, 48))
    do iz = 1_i32, 48_i32
      z = real(iz - 1_i32, dp) / 48.0_dp * 24.0_dp
      do iy = 1_i32, 16_i32
        y = real(iy - 1_i32, dp) / 16.0_dp * L
        do ix = 1_i32, 16_i32
          x = real(ix - 1_i32, dp) / 16.0_dp * L
          gs(ix, iy, iz) = (2.0_dp + 0.5_dp * cos(kx * x) * cos(ky * y)) * exp(-2.0_dp * (z - 12.0_dp)**2)
        end do
      end do
    end do
    call yt_partition_and_integrate(lat, 16_i32, 16_i32, 48_i32, gs, ytslab, err, rho_vac=1.0e-8_dp)
    call assert_ok(err, "yt_partition_and_integrate slab")
    if (ytslab%nbasins /= 2_i32 .or. ytslab%n_vacuum_voxels <= 0_i64) then
      write(*, *) "FAIL YT slab:", ytslab%nbasins, ytslab%n_vacuum_voxels
      error stop "YT slab culling"
    end if
    call assert_close(sum(ytslab%volumes) + ytslab%vacuum_volume, L * L * 24.0_dp, 1.0e-9_dp, &
                      "YT slab volume conservation")

    deallocate(g1, g2, gs)
  end subroutine test_periodic_topology_octree_and_yt

end program test_pbc_core
