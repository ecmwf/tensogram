! (C) Copyright 2026- ECMWF and individual contributors.
!
! This software is licensed under the terms of the Apache Licence Version 2.0
! which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
! In applying this licence, ECMWF does not waive the privileges and immunities
! granted to it by virtue of its status as an intergovernmental organisation nor
! does it submit to any jurisdiction.

!> simple_packing with szip at 12 bits, which do not fill whole bytes: stored
!> as simple_packing_aligned, and read back whole and in parts.
program test_szip_simple_packing
   use, intrinsic :: iso_c_binding, only : c_float, c_double, c_int8_t, c_int, &
                                           c_int64_t, c_size_t
   use tensogram
   implicit none

   integer, parameter :: NI = 40, NJ = 6
   ! The field spans 40 units, so a 12-bit step is at most 2**-6.
   real(c_double), parameter :: bound = 1.0_c_double / 128 + 1.0_c_double / 65536

   real(c_float)  :: narrow(NI, NJ)
   real(c_double) :: wide(NI, NJ)
   integer :: i, j

   do j = 1, NJ
      do i = 1, NI
         wide(i, j) = 273.15_c_double + &
                      20.0_c_double * sin(real(i + NI * j, c_double) / 7.0_c_double)
      end do
   end do
   narrow = real(wide, c_float)

   call check_float32()
   call check_float64()
   call more_than_32_bits_is_refused()

   print '(a)', 'test_szip_simple_packing: PASS'

contains

   !> The JSON of one (NI, NJ) object in intervals of 64 values.
   function meta(dtype, bits) result(json)
      character(len=*), intent(in) :: dtype, bits
      character(len=:), allocatable :: json
      json = '{"descriptors":[{"type":"ntensor","ndim":2,"shape":[6,40],' // &
             '"strides":[40,1],"dtype":"' // dtype // '",' // &
             '"encoding":"simple_packing","filter":"none","compression":"szip",' // &
             '"szip_rsi":4,"szip_block_size":16,"szip_flags":8,' // &
             '"sp_bits_per_value":' // bits // '}]}'
   end function meta

   subroutine check_float32()
      integer(c_int8_t) :: raw(4 * NI * NJ)
      integer(c_int8_t), allocatable :: wire(:), bytes(:)
      integer(c_size_t), allocatable :: part_lens(:)
      real(c_float), allocatable :: out(:, :)
      real(c_float) :: flat(NI * NJ), part(18)
      type(tensogram_message) :: msg
      integer(c_int) :: err

      raw = transfer(narrow, raw)
      call encoded(meta('float32', '12'), raw, wire)
      call tensogram_decode(wire, msg, err)
      call assert(err == TGM_ERROR_OK, 'decode float32')
      call expect_object(msg, 'float32')
      call tensogram_to_array(msg, 1, out, err)
      call assert(err == TGM_ERROR_OK, 'to_array float32')
      call assert(size(out, 1) == NI .and. size(out, 2) == NJ, 'shape (NI, NJ)')
      call assert(maxval(abs(real(out, c_double) - real(narrow, c_double))) <= bound, &
                  'float32 values')

      call tensogram_decode_range(wire, 1, [60_c_int64_t, 232_c_int64_t], &
                                  [10_c_int64_t, 8_c_int64_t], bytes, part_lens, err, &
                                  join=.true.)
      call assert(err == TGM_ERROR_OK, 'decode_range float32')
      call assert(size(bytes) == 4 * 18, 'eighteen float32 elements')
      part = transfer(bytes, part)
      flat = reshape(narrow, [NI * NJ])
      call assert(maxval(abs(real(part(1:10), c_double) - real(flat(61:70), c_double))) &
                  <= bound, 'float32 first range')
      call assert(maxval(abs(real(part(11:18), c_double) - real(flat(233:240), c_double))) &
                  <= bound, 'float32 last range')
   end subroutine check_float32

   subroutine check_float64()
      integer(c_int8_t) :: raw(8 * NI * NJ)
      integer(c_int8_t), allocatable :: wire(:), bytes(:)
      integer(c_size_t), allocatable :: part_lens(:)
      real(c_double), allocatable :: out(:, :)
      real(c_double) :: flat(NI * NJ), part(18)
      type(tensogram_message) :: msg
      integer(c_int) :: err

      raw = transfer(wide, raw)
      call encoded(meta('float64', '12'), raw, wire)
      call tensogram_decode(wire, msg, err)
      call assert(err == TGM_ERROR_OK, 'decode float64')
      call expect_object(msg, 'float64')
      call tensogram_to_array(msg, 1, out, err)
      call assert(err == TGM_ERROR_OK, 'to_array float64')
      call assert(size(out, 1) == NI .and. size(out, 2) == NJ, 'shape (NI, NJ)')
      call assert(maxval(abs(out - wide)) <= bound, 'float64 values')

      call tensogram_decode_range(wire, 1, [60_c_int64_t, 232_c_int64_t], &
                                  [10_c_int64_t, 8_c_int64_t], bytes, part_lens, err, &
                                  join=.true.)
      call assert(err == TGM_ERROR_OK, 'decode_range float64')
      call assert(size(bytes) == 8 * 18, 'eighteen float64 elements')
      part = transfer(bytes, part)
      flat = reshape(wide, [NI * NJ])
      call assert(maxval(abs(part(1:10) - flat(61:70))) <= bound, 'float64 first range')
      call assert(maxval(abs(part(11:18) - flat(233:240))) <= bound, 'float64 last range')
   end subroutine check_float64

   subroutine encoded(json, raw, wire)
      character(len=*), intent(in) :: json
      integer(c_int8_t), intent(in) :: raw(:)
      integer(c_int8_t), allocatable, intent(out) :: wire(:)
      type(tensogram_buffer) :: buf
      integer(c_size_t) :: lens(1)
      integer(c_int) :: err

      lens(1) = int(size(raw), c_size_t)
      call tensogram_encode_with_options(json, raw, lens, buf, err)
      call assert(err == TGM_ERROR_OK, 'encode returned OK')
      call buf%as_array(wire)
   end subroutine encoded

   subroutine expect_object(msg, dtype)
      type(tensogram_message), intent(in) :: msg
      character(len=*), intent(in) :: dtype
      integer(c_int64_t), allocatable :: ext(:)

      call assert(tensogram_object_dtype(msg, 1) == dtype, 'dtype')
      call assert(tensogram_payload_encoding(msg, 1) == 'simple_packing_aligned', &
                  'stored encoding')
      ext = tensogram_object_shape(msg, 1)
      call assert(size(ext) == 2, 'shape has rank 2')
      call assert(int(ext(1)) == NI .and. int(ext(2)) == NJ, 'shape (NI, NJ)')
   end subroutine expect_object

   subroutine more_than_32_bits_is_refused()
      integer(c_int8_t) :: raw(8 * NI * NJ)
      integer(c_size_t) :: lens(1)
      type(tensogram_buffer) :: buf
      integer(c_int) :: err

      raw = transfer(wide, raw)
      lens(1) = int(size(raw), c_size_t)
      call tensogram_encode_with_options(meta('float64', '40'), raw, lens, buf, err)
      call assert(err == TGM_ERROR_ENCODING, '40 bits refused')
   end subroutine more_than_32_bits_is_refused

   subroutine assert(cond, what)
      logical,          intent(in) :: cond
      character(len=*), intent(in) :: what
      if (.not. cond) then
         print '(a,a)', 'test_szip_simple_packing: FAIL: ', what
         print '(a)', tensogram_last_error()
         error stop 1
      end if
   end subroutine assert
end program test_szip_simple_packing
