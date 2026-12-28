! (C) Copyright 2026- ECMWF and individual contributors.
!
! This software is licensed under the terms of the Apache Licence Version 2.0
! which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
! In applying this licence, ECMWF does not waive the privileges and immunities
! granted to it by virtue of its status as an intergovernmental organisation nor
! does it submit to any jurisdiction.

!> allow_nan works with simple_packing parameters that the encoder computes: it
!> computes them from the other values.
program test_packing_missing_values
   use, intrinsic :: iso_c_binding, only : c_double, c_int8_t, c_int, c_size_t
   use, intrinsic :: ieee_arithmetic, only : ieee_value, ieee_quiet_nan, ieee_is_nan
   use tensogram
   implicit none

   integer, parameter :: N = 1000
   ! 16 bits over a range of 50: steps of 2**-10.
   real(c_double), parameter :: step = 1.0_c_double / 1024

   real(c_double) :: field(N)
   real(c_double), allocatable :: out(:)
   integer(c_int8_t) :: raw(8 * N)
   integer(c_int8_t), allocatable :: wire(:)
   integer(c_size_t) :: lens(1)
   type(tensogram_buffer) :: buf
   type(tensogram_message) :: msg
   integer(c_int) :: err
   integer :: i

   do i = 1, N
      field(i) = 250.0_c_double + &
                 50.0_c_double * real(mod(i * 7919, 2003), c_double) / 2002.0_c_double
   end do
   field(1:N:7) = ieee_value(0.0_c_double, ieee_quiet_nan)
   raw = transfer(field, raw)
   lens(1) = int(size(raw), c_size_t)

   call tensogram_encode_with_options( &
      '{"descriptors":[{"type":"ntensor","ndim":1,"shape":[1000],"strides":[1],' // &
      '"dtype":"float64","encoding":"simple_packing","filter":"none",' // &
      '"compression":"szip","sp_bits_per_value":16}]}', &
      raw, lens, buf, err, allow_nan=.true.)
   call assert(err == TGM_ERROR_OK, 'encode with allow_nan')
   call buf%as_array(wire)

   call tensogram_decode(wire, msg, err)
   call assert(err == TGM_ERROR_OK, 'decode')
   call tensogram_to_array(msg, 1, out, err)
   call assert(err == TGM_ERROR_OK, 'to_array')
   call assert(size(out) == N, 'as many values')
   call assert(all(ieee_is_nan(out) .eqv. ieee_is_nan(field)), 'NaN where it was')
   do i = 1, N
      if (.not. ieee_is_nan(field(i))) then
         call assert(abs(out(i) - field(i)) <= step, 'the other values')
      end if
   end do

   print '(a)', 'test_packing_missing_values: PASS'

contains

   subroutine assert(cond, what)
      logical,          intent(in) :: cond
      character(len=*), intent(in) :: what
      if (.not. cond) then
         print '(a,a)', 'test_packing_missing_values: FAIL: ', what
         print '(a)', tensogram_last_error()
         error stop 1
      end if
   end subroutine assert
end program test_packing_missing_values
