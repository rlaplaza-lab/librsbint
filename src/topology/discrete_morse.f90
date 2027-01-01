module librsbint_discrete_morse
  use librsbint_kinds, only: dp, i32
  use librsbint_utils, only: sort_indices_by_dp
  implicit none
  private

  public :: discrete_morse_3d_maxima_persistence

contains

  pure integer(i32) function uf_find_root(parent, x) result(r)
    integer(i32), intent(in) :: parent(:), x
    r = x
    do while (parent(r) /= r)
      r = parent(r)
    end do
  end function uf_find_root

  ! Superlevel-set Discrete Morse + 0D Persistent Homology (Elder Rule) on a 3D scalar grid:
  !   1. Identifies every 26-neighbor discrete local maximum (critical 3-cell in dual cubical complex)
  !   2. Computes exact 0D topological persistence of each maximum via descending Union-Find
  !      filtration (birth = f(max), death = highest saddle merging it into a higher peak)
  !   3. Filters spurious low-persistence plateau / noise peaks with persistence < pers_tol.
  subroutine discrete_morse_3d_maxima_persistence(nx, ny, nz, grid3d, min_val, pers_tol, &
                                                max_out, n_out, out_ijk, out_val, out_pers, pbc)
    integer(i32), intent(in)  :: nx, ny, nz, max_out
    real(dp),     intent(in)  :: grid3d(nx, ny, nz), min_val, pers_tol
    integer(i32), intent(out) :: n_out
    integer(i32), intent(out) :: out_ijk(3, max_out)
    real(dp),     intent(out) :: out_val(max_out), out_pers(max_out)
    logical,      intent(in), optional :: pbc(3)

    integer(i32) :: ntot, idx, ix, iy, iz, dx, dy, dz, jx, jy, jz, n_nb, jdx
    integer(i32) :: r_cur, r_nb, r_hi, r_lo, k, v_idx
    integer(i32), allocatable :: order(:), parent(:), root_peak(:)
    real(dp),     allocatable :: vals(:), pers(:)
    logical,      allocatable :: active(:)
    real(dp) :: f_cur, f_hi, f_lo
    logical  :: p_loc(3)

    p_loc = .false.; if (present(pbc)) p_loc = pbc

    n_out   = 0_i32
    out_ijk = 0_i32; out_val = 0.0_dp; out_pers = 0.0_dp
    ntot    = nx * ny * nz
    if (nx < 3_i32 .or. ny < 3_i32 .or. nz < 3_i32 .or. max_out <= 0_i32) return

    allocate(vals(ntot), order(ntot), parent(ntot), root_peak(ntot), pers(ntot), active(ntot))
    idx = 0_i32
    do iz = 1_i32, nz
      do iy = 1_i32, ny
        do ix = 1_i32, nx
          idx        = idx + 1_i32
          vals(idx)  = grid3d(ix, iy, iz)
          order(idx) = idx
        end do
      end do
    end do

    call sort_indices_by_dp(order, vals, descending=.true.)

    parent    = 0_i32
    root_peak = 0_i32
    pers      = -1.0_dp
    active    = .false.

    ! Descending superlevel-set filtration (Elder Rule): each local maximum is born when none of
    ! its 26 neighbors is active yet; when two components merge at saddle v_idx, the younger
    ! (lower-value) peak dies with persistence = vals(younger_peak) - vals(v_idx).
    do k = 1_i32, ntot
      v_idx = order(k)
      f_cur = vals(v_idx)
      if (f_cur < min_val) exit

      iz = (v_idx - 1_i32) / (nx * ny) + 1_i32
      iy = mod(v_idx - 1_i32, nx * ny) / nx + 1_i32
      ix = mod(v_idx - 1_i32, nx) + 1_i32

      active(v_idx)    = .true.
      parent(v_idx)    = v_idx
      root_peak(v_idx) = v_idx
      r_cur            = v_idx
      n_nb             = 0_i32

      do dz = -1_i32, 1_i32
        jz = iz + dz
        if (p_loc(3)) then
          if (jz < 1_i32) jz = nz
          if (jz > nz)    jz = 1_i32
        else if (jz < 1_i32 .or. jz > nz) then
          cycle
        end if
        do dy = -1_i32, 1_i32
          jy = iy + dy
          if (p_loc(2)) then
            if (jy < 1_i32) jy = ny
            if (jy > ny)    jy = 1_i32
          else if (jy < 1_i32 .or. jy > ny) then
            cycle
          end if
          do dx = -1_i32, 1_i32
            if (dx == 0_i32 .and. dy == 0_i32 .and. dz == 0_i32) cycle
            jx = ix + dx
            if (p_loc(1)) then
              if (jx < 1_i32) jx = nx
              if (jx > nx)    jx = 1_i32
            else if (jx < 1_i32 .or. jx > nx) then
              cycle
            end if
            jdx = jx + (jy - 1_i32) * nx + (jz - 1_i32) * nx * ny
            if (.not. active(jdx)) cycle
            n_nb = n_nb + 1_i32

            r_nb = uf_find_root(parent, jdx)
            if (r_nb == r_cur) cycle

            f_hi = vals(root_peak(r_cur))
            f_lo = vals(root_peak(r_nb))
            if (f_hi >= f_lo) then
              r_hi = r_cur; r_lo = r_nb
            else
              r_hi = r_nb;  r_lo = r_cur
            end if

            ! Younger component dies at f_cur (only if it was a true birth peak)
            if (pers(root_peak(r_lo)) < 0.0_dp) then
              pers(root_peak(r_lo)) = vals(root_peak(r_lo)) - f_cur
            end if
            parent(r_lo) = r_hi
            r_cur        = r_hi
          end do
        end do
      end do

      if (n_nb == 0_i32) then
        ! New superlevel-set component born => discrete maximum!
        pers(v_idx) = huge(1.0_dp)
      else
        pers(v_idx) = -2.0_dp ! not a birth vertex
      end if
    end do

    ! Collect surviving interior discrete maxima with persistence >= pers_tol
    do k = 1_i32, ntot
      v_idx = order(k)
      if (vals(v_idx) < min_val) exit
      if (pers(v_idx) < pers_tol) cycle
      iz = (v_idx - 1_i32) / (nx * ny) + 1_i32
      iy = mod(v_idx - 1_i32, nx * ny) / nx + 1_i32
      ix = mod(v_idx - 1_i32, nx) + 1_i32
      if ((.not. p_loc(1) .and. (ix <= 1_i32 .or. ix >= nx)) .or. &
          (.not. p_loc(2) .and. (iy <= 1_i32 .or. iy >= ny)) .or. &
          (.not. p_loc(3) .and. (iz <= 1_i32 .or. iz >= nz))) cycle
      if (n_out < max_out) then
        n_out = n_out + 1_i32
        out_ijk(:, n_out) = [ix, iy, iz]
        out_val(n_out)    = vals(v_idx)
        out_pers(n_out)   = merge(vals(v_idx) - min_val, pers(v_idx), pers(v_idx) > 1.0e100_dp)
      end if
    end do

    deallocate(vals, order, parent, root_peak, pers, active)
  end subroutine discrete_morse_3d_maxima_persistence

end module librsbint_discrete_morse
