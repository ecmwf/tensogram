! (C) Copyright 2026- ECMWF and individual contributors.
!
! This software is licensed under the terms of the Apache Licence Version 2.0
! which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
! In applying this licence, ECMWF does not waive the privileges and immunities
! granted to it by virtue of its status as an intergovernmental organisation nor
! does it submit to any jurisdiction.

!> The `data` / `lens` contract of the four entry points that take every
!> object's bytes concatenated: no length is negative or longer than what is
!> left of `data`, and the lengths add up to size(data) exactly. Anything else
!> is TGM_ERROR_INVALID_ARG, and nothing is encoded or appended.
!>   * tensogram_encode_pre_encoded
!>   * tensogram_encode_with_masks
!>   * tensogram_encode_with_options
!>   * tensogram_file_append_with_options
program test_object_lengths
   use, intrinsic :: iso_c_binding
   use tensogram
   implicit none

   integer, parameter :: PRE_ENCODED = 1, WITH_MASKS = 2, WITH_OPTIONS = 3, APPEND = 4
   character(len=*), parameter :: path = 'test_object_lengths.tgm'
   integer(c_size_t), parameter :: HUGE_LEN = huge(0_c_size_t)

   character(len=:), allocatable :: meta
   integer(c_int8_t), allocatable :: data(:)
   type(tensogram_file) :: file
   integer(c_int) :: err
   integer :: npass, entry_point, k

   npass = 0
   ! Three objects of four bytes each.
   meta = '{"descriptors":[' // object() // ',' // object() // ',' // object() // ']}'
   data = [(int(k, c_int8_t), k = 1, 12)]

   call tensogram_file_create(path, file, err)
   call assert(err == TGM_ERROR_OK, 'fixture: create')

   do entry_point = PRE_ENCODED, APPEND
      call accepts([4_c_size_t, 4_c_size_t, 4_c_size_t])

      call refuses([-1_c_size_t, 9_c_size_t, 4_c_size_t], 'negative first length')
      call refuses([4_c_size_t, 12_c_size_t, -4_c_size_t], 'negative length, exact total')
      call refuses([13_c_size_t, 0_c_size_t, 0_c_size_t], 'first length past data')
      call refuses([8_c_size_t, 8_c_size_t, 0_c_size_t], 'second length past data')
      call refuses([4_c_size_t, 4_c_size_t, 3_c_size_t], 'lengths short of data')
      call refuses([4_c_size_t, 4_c_size_t, 5_c_size_t], 'lengths beyond data')
      call refuses([HUGE_LEN, HUGE_LEN, 14_c_size_t], 'total wraps around to size(data)')
   end do

   call file%close()
   call remove(path)
   print '(a,i0,a)', 'test_object_lengths: PASS (', npass, ' checks)'

contains

   function object() result(js)
      character(len=:), allocatable :: js
      js = '{"type":"ntensor","ndim":1,"shape":[4],"strides":[1],"dtype":"uint8",' // &
           '"byte_order":"little","encoding":"none","filter":"none","compression":"none"}'
   end function object

   subroutine encode(lens, buf, code)
      integer(c_size_t),      intent(in)  :: lens(:)
      type(tensogram_buffer), intent(out) :: buf
      integer(c_int),         intent(out) :: code
      select case (entry_point)
      case (PRE_ENCODED)
         call tensogram_encode_pre_encoded(meta, data, lens, buf, code)
      case (WITH_MASKS)
         call tensogram_encode_with_masks(meta, data, lens, buf, code)
      case (WITH_OPTIONS)
         call tensogram_encode_with_options(meta, data, lens, buf, code)
      case (APPEND)
         call tensogram_file_append_with_options(file, meta, data, lens, code)
      end select
   end subroutine encode

   integer function messages_in_file()
      integer(c_int) :: code
      call tensogram_file_message_count(file, messages_in_file, code)
      call assert(code == TGM_ERROR_OK, 'message count')
   end function messages_in_file

   subroutine accepts(lens)
      integer(c_size_t), intent(in) :: lens(:)
      type(tensogram_buffer) :: buf
      integer(c_int) :: code
      call encode(lens, buf, code)
      call assert(code == TGM_ERROR_OK, 'lengths that fit are accepted')
   end subroutine accepts

   subroutine refuses(lens, what)
      integer(c_size_t), intent(in) :: lens(:)
      character(len=*),  intent(in) :: what
      type(tensogram_buffer) :: buf
      integer(c_int) :: code
      integer :: before
      before = messages_in_file()
      call encode(lens, buf, code)
      call assert(code == TGM_ERROR_INVALID_ARG, what)
      call assert(buf%size() == 0_c_size_t, what // ': no bytes')
      call assert(messages_in_file() == before, what // ': nothing appended')
   end subroutine refuses

   subroutine remove(name)
      character(len=*), intent(in) :: name
      integer :: unit, ios
      open(newunit=unit, file=name, status='old', iostat=ios)
      if (ios == 0) close(unit, status='delete')
   end subroutine remove

   subroutine assert(cond, what)
      logical,          intent(in) :: cond
      character(len=*), intent(in) :: what
      if (.not. cond) then
         print '(a,i0,a,a)', 'test_object_lengths: FAIL (entry point ', entry_point, '): ', what
         error stop 1
      end if
      npass = npass + 1
   end subroutine assert

end program test_object_lengths
