module librsbint_handles
  use, intrinsic :: iso_c_binding, only: c_ptr, c_null_ptr, c_associated
  use librsbint_kinds, only: i32, i64
  use librsbint_errors, only: error_t, LIBRSBINT_ERR_HANDLE, LIBRSBINT_ERR_ALLOC
#ifdef HAVE_OPENMP
  use omp_lib
#endif
  implicit none
  private

  integer(i32), parameter, public :: HANDLE_KIND_NONE       = 0_i32
  integer(i32), parameter, public :: HANDLE_KIND_SYSTEM     = 1_i32
  integer(i32), parameter, public :: HANDLE_KIND_BASIS      = 2_i32
  integer(i32), parameter, public :: HANDLE_KIND_STATE      = 3_i32
  integer(i32), parameter, public :: HANDLE_KIND_PARTITION     = 5_i32
  integer(i32), parameter, public :: HANDLE_KIND_QUADRATURE    = 6_i32
  integer(i32), parameter, public :: HANDLE_KIND_PERIODIC_GRID = 7_i32

  integer(i64), parameter :: IDX_MASK    = int(z'7FFFFFFF', i64)
  integer(i64), parameter :: BIT31_MASK  = int(z'80000000', i64)

  abstract interface
    subroutine handle_dtor_iface(ptr)
      import :: c_ptr
      type(c_ptr), intent(inout) :: ptr
    end subroutine handle_dtor_iface
  end interface

  type :: slot_t
    logical      :: in_use  = .false.
    integer(i32) :: gen     = 1_i32
    integer(i32) :: kind_id = HANDLE_KIND_NONE
    type(c_ptr)  :: ptr     = c_null_ptr
    procedure(handle_dtor_iface), pointer, nopass :: dtor => null()
  end type slot_t

  type(slot_t), allocatable :: slots(:)
  integer(i32) :: capacity = 0_i32
  integer(i32) :: n_active = 0_i32
  logical      :: registry_initialized = .false.
#ifdef HAVE_OPENMP
  integer(omp_lock_kind), save :: reg_lock
#endif

  public :: handle_dtor_iface
  public :: handle_registry_init, handle_registry_shutdown
  public :: handle_register, handle_lookup, handle_destroy, handle_active_count

contains

  subroutine lock_acquire()
#ifdef HAVE_OPENMP
    call omp_set_lock(reg_lock)
#endif
  end subroutine lock_acquire

  subroutine lock_release()
#ifdef HAVE_OPENMP
    call omp_unset_lock(reg_lock)
#endif
  end subroutine lock_release

  subroutine handle_registry_init()
    if (registry_initialized) return
#ifdef HAVE_OPENMP
    call omp_init_lock(reg_lock)
#endif
    capacity = 64_i32
    allocate(slots(capacity))
    n_active = 0_i32
    registry_initialized = .true.
  end subroutine handle_registry_init

  subroutine handle_registry_shutdown()
    type(slot_t), allocatable :: snapshot(:)
    integer(i32) :: i, n_snap

    if (.not. registry_initialized) return
    call lock_acquire()
    n_snap = capacity
    allocate(snapshot(n_snap))
    snapshot(1:n_snap) = slots(1:n_snap)
    deallocate(slots)
    capacity = 0_i32
    n_active = 0_i32
    registry_initialized = .false.
    call lock_release()
#ifdef HAVE_OPENMP
    call omp_destroy_lock(reg_lock)
#endif

    do i = 1_i32, n_snap
      if (snapshot(i)%in_use) then
        if (associated(snapshot(i)%dtor) .and. c_associated(snapshot(i)%ptr)) then
          call snapshot(i)%dtor(snapshot(i)%ptr)
        end if
      end if
    end do
    deallocate(snapshot)
  end subroutine handle_registry_shutdown

  subroutine ensure_initialized()
    !$omp critical(handle_reg_init)
    if (.not. registry_initialized) call handle_registry_init()
    !$omp end critical(handle_reg_init)
  end subroutine ensure_initialized

  subroutine grow_table(err)
    type(error_t), intent(inout) :: err
    type(slot_t), allocatable :: new_slots(:)
    integer(i32) :: new_cap, istat

    new_cap = max(64_i32, 2_i32 * capacity)
    allocate(new_slots(new_cap), stat=istat)
    if (istat /= 0) then
      call err%set(LIBRSBINT_ERR_ALLOC, "Failed to grow handle registry")
      return
    end if
    if (capacity > 0_i32) new_slots(1:capacity) = slots(1:capacity)
    call move_alloc(new_slots, slots)
    capacity = new_cap
    call err%clear()
  end subroutine grow_table

  subroutine handle_register(ptr, kind_id, dtor, handle, err)
    type(c_ptr), intent(in) :: ptr
    integer(i32), intent(in) :: kind_id
    procedure(handle_dtor_iface) :: dtor
    integer(i64), intent(out) :: handle
    type(error_t), intent(inout) :: err
    integer(i32) :: i, idx

    call ensure_initialized()
    handle = 0_i64
    call lock_acquire()

    idx = 0_i32
    do i = 1_i32, capacity
      if (.not. slots(i)%in_use) then
        idx = i; exit
      end if
    end do

    if (idx == 0_i32) then
      idx = capacity + 1_i32
      call grow_table(err)
      if (.not. err%is_ok()) then
        call lock_release(); return
      end if
    end if

    slots(idx)%in_use  = .true.
    slots(idx)%kind_id = kind_id
    slots(idx)%ptr     = ptr
    slots(idx)%dtor    => dtor
    n_active = n_active + 1_i32

    handle = ior(ishft(int(slots(idx)%gen, i64), 32), int(idx, i64))
    call lock_release()
    call err%clear()
  end subroutine handle_register

  subroutine handle_lookup(handle, expected_kind, ptr, err)
    integer(i64), intent(in) :: handle
    integer(i32), intent(in) :: expected_kind
    type(c_ptr), intent(out) :: ptr
    type(error_t), intent(inout) :: err
    integer(i32) :: idx, gen

    ptr = c_null_ptr
    if (.not. registry_initialized .or. handle <= 0_i64 .or. iand(handle, BIT31_MASK) /= 0_i64) then
      call err%set(LIBRSBINT_ERR_HANDLE, "Invalid handle")
      return
    end if

    idx = int(iand(handle, IDX_MASK), i32)
    gen = int(ishft(handle, -32), i32)

    call lock_acquire()
    if (idx < 1_i32 .or. idx > capacity) then
      call lock_release()
      call err%set(LIBRSBINT_ERR_HANDLE, "Handle index out of range")
      return
    end if
    if (.not. slots(idx)%in_use .or. slots(idx)%gen /= gen) then
      call lock_release()
      call err%set(LIBRSBINT_ERR_HANDLE, "Stale or destroyed handle")
      return
    end if
    if (expected_kind /= HANDLE_KIND_NONE .and. slots(idx)%kind_id /= expected_kind) then
      call lock_release()
      call err%set(LIBRSBINT_ERR_HANDLE, "Handle type mismatch")
      return
    end if

    ptr = slots(idx)%ptr
    call lock_release()
    call err%clear()
  end subroutine handle_lookup

  subroutine handle_destroy(handle, err)
    integer(i64), intent(in) :: handle
    type(error_t), intent(inout) :: err
    integer(i32) :: idx, gen
    type(c_ptr)  :: ptr_to_free
    procedure(handle_dtor_iface), pointer :: dtor_to_call

    if (.not. registry_initialized .or. handle <= 0_i64 .or. iand(handle, BIT31_MASK) /= 0_i64) then
      call err%set(LIBRSBINT_ERR_HANDLE, "Invalid handle in destroy")
      return
    end if

    idx = int(iand(handle, IDX_MASK), i32)
    gen = int(ishft(handle, -32), i32)

    call lock_acquire()
    if (idx < 1_i32 .or. idx > capacity .or. .not. slots(idx)%in_use .or. slots(idx)%gen /= gen) then
      call lock_release()
      call err%set(LIBRSBINT_ERR_HANDLE, "Handle already destroyed or invalid")
      return
    end if

    ptr_to_free  = slots(idx)%ptr
    dtor_to_call => slots(idx)%dtor
    slots(idx)%in_use  = .false.
    slots(idx)%kind_id = HANDLE_KIND_NONE
    slots(idx)%ptr     = c_null_ptr
    slots(idx)%dtor    => null()
    slots(idx)%gen     = slots(idx)%gen + 1_i32
    if (slots(idx)%gen <= 0_i32) slots(idx)%gen = 1_i32
    n_active = n_active - 1_i32
    call lock_release()

    if (associated(dtor_to_call) .and. c_associated(ptr_to_free)) then
      call dtor_to_call(ptr_to_free)
    end if
    call err%clear()
  end subroutine handle_destroy

  integer(i32) function handle_active_count() result(cnt)
    if (.not. registry_initialized) then
      cnt = 0_i32; return
    end if
    call lock_acquire()
    cnt = n_active
    call lock_release()
  end function handle_active_count

end module librsbint_handles
