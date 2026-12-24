! (C) Copyright 2026- ECMWF and individual contributors.
!
! This software is licensed under the terms of the Apache Licence Version 2.0
! which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
! In applying this licence, ECMWF does not waive the privileges and immunities
! granted to it by virtue of its status as an intergovernmental organisation nor
! does it submit to any jurisdiction.

!> simple_packing of float32 data: the object decodes to float32 through every
!> reading call Fortran has, and the parameters computed for real32 values are
!> those of the same values as real64.
program test_float32_packing
   use, intrinsic :: iso_c_binding, only : c_float, c_double, c_int8_t, c_int, &
                                           c_int32_t, c_int64_t, c_size_t
   use tensogram
   implicit none

   integer, parameter :: NI = 40, NJ = 6
   integer, parameter :: BITS = 16
   character(len=*), parameter :: path = 'test_float32_packing.tgm'
   character(len=*), parameter :: meta =                                     &
      '{"descriptors":[{"type":"ntensor","ndim":2,"shape":[6,40],'        // &
      '"strides":[40,1],"dtype":"float32","encoding":"simple_packing",'   // &
      '"filter":"none","compression":"none","sp_bits_per_value":16}]}'

   real(c_float)             :: field(NI, NJ)
   integer(c_int8_t)         :: raw(4 * NI * NJ)
   integer(c_size_t)         :: lens(1)
   real(c_double)            :: tolerance
   type(tensogram_buffer)    :: buf
   integer(c_int8_t), allocatable :: wire(:)
   integer(c_int) :: err
   integer :: i, j

   do j = 1, NJ
      do i = 1, NI
         field(i, j) = 273.15_c_float + 20.0_c_float * sin(real(i + NI * j, c_float) / 7.0_c_float)
      end do
   end do
   raw = transfer(field, raw)
   lens(1) = int(size(raw), c_size_t)

   call parameters_match_float64()

   call tensogram_encode_with_options(meta, raw, lens, buf, err)
   call assert(err == TGM_ERROR_OK, 'encode returned OK')
   call buf%as_array(wire)

   call whole_message_and_object()
   call ranges()
   call file_round_trip()

   print '(a)', 'test_float32_packing: PASS'

contains

   !> The parameters of every setting are bit for bit those of the same values
   !> as float64; `tolerance` is left at the bound of the message's setting.
   subroutine parameters_match_float64()
      real(c_double) :: wide(NI, NJ), ref32, ref64, empty_ref
      real(c_float)  :: empty(0)
      integer(c_int32_t) :: bsf32, bsf64, empty_bsf
      integer(c_int) :: e32, e64
      integer, parameter :: bits_of(4) = [1, 16, 24, 32], decimal_of(4) = [0, 0, 2, -1]
      integer :: k
      real(c_float), allocatable :: part(:, :)
      wide = real(field, c_double)
      do k = 1, size(bits_of)
         call tensogram_simple_packing_compute_params(field, bits_of(k), ref32, bsf32, e32, &
                                                      decimal_of(k))
         call tensogram_simple_packing_compute_params(wide, bits_of(k), ref64, bsf64, e64, &
                                                      decimal_of(k))
         call assert(e32 == TGM_ERROR_OK .and. e64 == TGM_ERROR_OK, 'compute_params OK')
         call assert(transfer(ref32, 0_c_int64_t) == transfer(ref64, 0_c_int64_t), &
                     'same reference value')
         call assert(bsf32 == bsf64, 'same binary scale factor')
      end do

      ! A section with gaps between its elements, without the first element.
      part = field(2::2, :)
      call tensogram_simple_packing_compute_params(field(2::2, :), BITS, ref32, bsf32, e32)
      call assert(e32 == TGM_ERROR_OK, 'section OK')
      call tensogram_simple_packing_compute_params(part, BITS, ref64, bsf64, e64)
      call assert(e64 == TGM_ERROR_OK, 'copy of the section OK')
      call assert(transfer(ref32, 0_c_int64_t) == transfer(ref64, 0_c_int64_t) .and. &
                  bsf32 == bsf64, 'a section has the parameters of its copy')
      call assert(transfer(ref32, 0_c_int64_t) == transfer(real(minval(part), c_double), &
                  0_c_int64_t), 'reference value of the section')

      ! Another rank, and the decimal scale factor is 0 when absent.
      call tensogram_simple_packing_compute_params(reshape(field, [NI * NJ]), BITS, &
                                                   ref32, bsf32, e32)
      call assert(e32 == TGM_ERROR_OK, 'rank 1 OK')
      tolerance = 2.0_c_double**bsf32 / 2.0_c_double + 2.0_c_double**(-16)

      call tensogram_simple_packing_compute_params(empty, BITS, empty_ref, empty_bsf, e32)
      call assert(e32 == TGM_ERROR_OK, 'empty array OK')

      call tensogram_simple_packing_compute_params(field, -1, ref32, bsf32, e32)
      call assert(e32 == TGM_ERROR_INVALID_ARG, 'negative bits refused')
      call tensogram_simple_packing_compute_params(field, 65, ref32, bsf32, e32)
      call assert(e32 == TGM_ERROR_ENCODING, '65 bits refused')
   end subroutine parameters_match_float64

   subroutine whole_message_and_object()
      type(tensogram_message) :: msg, one
      call tensogram_decode(wire, msg, err)
      call assert(err == TGM_ERROR_OK, 'decode returned OK')
      call expect_field(msg)
      call tensogram_decode_object(wire, 1, one, err)
      call assert(err == TGM_ERROR_OK, 'decode_object returned OK')
      call expect_field(one)
   end subroutine whole_message_and_object

   subroutine expect_field(msg)
      type(tensogram_message), intent(in) :: msg
      real(c_float), allocatable :: out(:,:)
      integer(c_int64_t), allocatable :: ext(:)
      integer(c_int) :: e
      call assert(tensogram_object_dtype(msg, 1) == 'float32', 'dtype is float32')
      call assert(tensogram_payload_encoding(msg, 1) == 'simple_packing', 'packed')
      ext = tensogram_object_shape(msg, 1)
      call assert(size(ext) == 2, 'shape has rank 2')
      call assert(int(ext(1)) == NI .and. int(ext(2)) == NJ, 'shape (NI, NJ)')
      call tensogram_to_array(msg, 1, out, e)
      call assert(e == TGM_ERROR_OK, 'to_array returned OK')
      call assert(size(out, 1) == NI .and. size(out, 2) == NJ, 'decoded shape (NI, NJ)')
      call assert(maxval(abs(real(out, c_double) - real(field, c_double))) <= tolerance, &
                  'values within the packing error')
   end subroutine expect_field

   subroutine ranges()
      integer(c_int8_t), allocatable :: bytes(:)
      integer(c_size_t), allocatable :: part_lens(:)
      real(c_float) :: flat(NI * NJ), part(8)
      flat = reshape(field, [NI * NJ])
      call tensogram_decode_range(wire, 1, [10_c_int64_t, 100_c_int64_t], &
                                  [3_c_int64_t, 5_c_int64_t], bytes, part_lens, err, &
                                  join=.true.)
      call assert(err == TGM_ERROR_OK, 'decode_range returned OK')
      call assert(size(bytes) == 4 * 8, 'eight float32 elements')
      part = transfer(bytes, part)
      call assert(maxval(abs(real(part(1:3), c_double) - real(flat(11:13), c_double))) &
                  <= tolerance, 'first range')
      call assert(maxval(abs(real(part(4:8), c_double) - real(flat(101:105), c_double))) &
                  <= tolerance, 'second range')
   end subroutine ranges

   subroutine file_round_trip()
      type(tensogram_file)    :: f
      type(tensogram_message) :: msg
      integer :: u, ios
      call tensogram_file_create(path, f, err)
      call assert(err == TGM_ERROR_OK, 'file create')
      call tensogram_file_append_with_options(f, meta, raw, lens, err)
      call assert(err == TGM_ERROR_OK, 'file append')
      call f%close()
      call tensogram_file_open(path, f, err)
      call assert(err == TGM_ERROR_OK, 'file open')
      call tensogram_file_decode_message(f, 1, msg, err)
      call assert(err == TGM_ERROR_OK, 'file decode')
      call expect_field(msg)
      call f%close()
      open(newunit=u, file=path, status='old', iostat=ios)
      if (ios == 0) close(u, status='delete')
   end subroutine file_round_trip

   subroutine assert(cond, what)
      logical,          intent(in) :: cond
      character(len=*), intent(in) :: what
      if (.not. cond) then
         print '(a,a)', 'test_float32_packing: FAIL: ', what
         print '(a)', tensogram_last_error()
         error stop 1
      end if
   end subroutine assert
end program test_float32_packing
