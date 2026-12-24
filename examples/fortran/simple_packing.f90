! (C) Copyright 2026- ECMWF and individual contributors.
!
! This software is licensed under the terms of the Apache Licence Version 2.0
! which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
! In applying this licence, ECMWF does not waive the privileges and immunities
! granted to it by virtue of its status as an intergovernmental organisation nor
! does it submit to any jurisdiction.

!> examples/fortran/simple_packing.f90
!>
!> simple_packing (lossy quantisation) of a float32 field, mirroring
!> examples/python/03_simple_packing.py:
!>
!>   1. compute the packing parameters of the field;
!>   2. encode it with a full descriptor (only sp_bits_per_value is needed:
!>      the encoder computes the other parameters);
!>   3. decode it: a float32 object decodes to float32.
!>
!> A float64 field is packed the same way, with "dtype":"float64" and 8 bytes
!> per element.
program simple_packing
   use, intrinsic :: iso_c_binding, only : c_float, c_double, c_int8_t, c_int, &
                                           c_int32_t, c_size_t
   use tensogram
   implicit none

   integer, parameter :: NI = 100, NJ = 10
   real(c_float)                  :: field(NI, NJ)
   real(c_float),    allocatable  :: out(:,:)
   integer(c_int8_t)              :: raw(4 * NI * NJ)
   integer(c_int8_t), allocatable :: wire(:)
   integer(c_size_t)              :: lens(1)
   type(tensogram_buffer)  :: buf
   type(tensogram_message) :: msg
   real(c_double)          :: reference_value, max_error
   integer(c_int32_t)      :: binary_scale_factor
   integer(c_int)          :: err
   integer                 :: i, j

   do j = 1, NJ
      do i = 1, NI
         field(i, j) = 249.15_c_float + 0.1_c_float * real(i - 1 + NI * (j - 1), c_float)
      end do
   end do

   ! 1. The parameters of real32 values are those of the same values as real64.
   call tensogram_simple_packing_compute_params(field, 16, reference_value, &
                                                binary_scale_factor, err)
   call tensogram_check(err, 'compute_params')
   print '(a,f8.3,a,i0)', 'reference_value = ', reference_value, &
      '  binary_scale_factor = ', binary_scale_factor

   ! 2. The wire shape is row-major: [NJ, NI].
   raw = transfer(field, raw)
   lens(1) = int(size(raw), c_size_t)
   call tensogram_encode_with_options(                                          &
      '{"descriptors":[{"type":"ntensor","ndim":2,"shape":[10,100],'         // &
      '"strides":[100,1],"dtype":"float32","encoding":"simple_packing",'     // &
      '"filter":"none","compression":"none","sp_bits_per_value":16}]}',         &
      raw, lens, buf, err)
   call tensogram_check(err, 'encode')
   print '(a,i0,a,i0,a)', 'Raw: ', size(raw), ' bytes, encoded: ', buf%size(), ' bytes'

   ! 3. Decode: the object is float32.
   call buf%as_array(wire)
   call tensogram_decode(wire, msg, err)
   call tensogram_check(err, 'decode')
   print '(a,a)', 'Decoded dtype: ', tensogram_object_dtype(msg, 1)
   call tensogram_to_array(msg, 1, out, err)
   call tensogram_check(err, 'to_array')

   max_error = maxval(abs(real(out, c_double) - real(field, c_double)))
   print '(a,es12.5)', 'max |out - field| = ', max_error
   if (tensogram_object_dtype(msg, 1) /= 'float32' .or. max_error > 0.01_c_double) then
      print '(a)', 'Round-trip MISMATCH.'
      error stop 1
   end if
   print '(a)', 'Round-trip OK (< 0.01).'
end program simple_packing
