module librsbint_connectivity
  use librsbint_kinds,  only: dp, i32, i64
  use librsbint_errors, only: error_t, LIBRSBINT_ERR_ALLOC
  use librsbint_utils,  only: sort_indices_by_dp
  use librsbint_cell,   only: CELL_STATE_INTERIOR
  use librsbint_octree, only: octree_t
  implicit none
  private

  real(dp), parameter :: FACE_TOUCH_REL_TOL = 1.0e-10_dp

  public :: octree_label_components

contains

  ! Detect disconnected components among interior leaves sharing the same positive basin_id
  ! via face adjacency + sweep-and-prune + Union-Find. Retains component_id separately from basin_id.
  subroutine octree_label_components(tree, n_components, err)
    type(octree_t), intent(inout) :: tree
    integer(i32),   intent(out)   :: n_components
    type(error_t),  intent(inout) :: err

    integer(i32) :: n, n_int, i, j, a, b, ra, rb, istat
    integer(i32), allocatable :: int_idx(:), parent(:), order(:), comp_map(:)
    real(dp),     allocatable :: xmin_keys(:)
    real(dp) :: eps, ox, oy, oz
    logical :: touch_x, touch_y, touch_z

    n = tree%ncells
    n_components = 0_i32
    do i = 1_i32, n
      tree%cells(i)%component_id = 0_i64
    end do

    n_int = 0_i32
    do i = 1_i32, n
      if (tree%cells(i)%state == CELL_STATE_INTERIOR .and. tree%cells(i)%basin_id > 0_i64) then
        n_int = n_int + 1_i32
      end if
    end do
    if (n_int == 0_i32) then
      call err%clear(); return
    end if

    allocate(int_idx(n_int), parent(n_int), order(n_int), comp_map(n_int), xmin_keys(n_int), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to allocate connectivity workspace")
      return
    end if

    j = 0_i32
    do i = 1_i32, n
      if (tree%cells(i)%state == CELL_STATE_INTERIOR .and. tree%cells(i)%basin_id > 0_i64) then
        j = j + 1_i32
        int_idx(j)   = i
        parent(j)    = j
        order(j)     = j
        xmin_keys(j) = tree%cells(i)%xmin(1)
      end if
    end do

    call sort_indices_by_dp(order, xmin_keys, descending=.false.)

    eps = FACE_TOUCH_REL_TOL * tree%root_side
    do i = 1_i32, n_int
      a = order(i)
      do j = i + 1_i32, n_int
        b = order(j)
        if (tree%cells(int_idx(b))%xmin(1) > tree%cells(int_idx(a))%xmax(1) + eps) exit
        if (tree%cells(int_idx(a))%basin_id /= tree%cells(int_idx(b))%basin_id) cycle

        ox = min(tree%cells(int_idx(a))%xmax(1), tree%cells(int_idx(b))%xmax(1)) - &
             max(tree%cells(int_idx(a))%xmin(1), tree%cells(int_idx(b))%xmin(1))
        oy = min(tree%cells(int_idx(a))%xmax(2), tree%cells(int_idx(b))%xmax(2)) - &
             max(tree%cells(int_idx(a))%xmin(2), tree%cells(int_idx(b))%xmin(2))
        oz = min(tree%cells(int_idx(a))%xmax(3), tree%cells(int_idx(b))%xmax(3)) - &
             max(tree%cells(int_idx(a))%xmin(3), tree%cells(int_idx(b))%xmin(3))

        touch_x = (abs(ox) <= eps .and. oy > eps .and. oz > eps)
        touch_y = (abs(oy) <= eps .and. ox > eps .and. oz > eps)
        touch_z = (abs(oz) <= eps .and. ox > eps .and. oy > eps)

        if (touch_x .or. touch_y .or. touch_z) then
          ra = uf_find(parent, a)
          rb = uf_find(parent, b)
          if (ra /= rb) parent(max(ra, rb)) = min(ra, rb)
        end if
      end do
    end do

    comp_map = 0_i32
    do i = 1_i32, n_int
      ra = uf_find(parent, i)
      if (comp_map(ra) == 0_i32) then
        n_components = n_components + 1_i32
        comp_map(ra) = n_components
      end if
      tree%cells(int_idx(i))%component_id = int(comp_map(ra), i64)
    end do

    deallocate(int_idx, parent, order, comp_map, xmin_keys)
    call err%clear()
  end subroutine octree_label_components

  integer(i32) function uf_find(parent, x) result(r)
    integer(i32), intent(inout) :: parent(:)
    integer(i32), intent(in)    :: x
    integer(i32) :: cur, nxt
    r = x
    do while (parent(r) /= r)
      r = parent(r)
    end do
    cur = x
    do while (parent(cur) /= r)
      nxt = parent(cur)
      parent(cur) = r
      cur = nxt
    end do
  end function uf_find

end module librsbint_connectivity
