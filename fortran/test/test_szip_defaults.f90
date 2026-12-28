! (C) Copyright 2026- ECMWF and individual contributors.
!
! This software is licensed under the terms of the Apache Licence Version 2.0
! which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
! In applying this licence, ECMWF does not waive the privileges and immunities
! granted to it by virtue of its status as an intergovernmental organisation nor
! does it submit to any jurisdiction.

!> szip_rsi, szip_block_size and szip_flags have defaults for encoding. The
!> values used are written into the object, so writing bytes that are already
!> encoded still needs all three.
program test_szip_defaults
   use, intrinsic :: iso_c_binding, only : c_float, c_int8_t, c_int, c_size_t
   use tensogram
   implicit none

   integer, parameter :: N = 1000

   real(c_float)     :: field(N)
   integer(c_int8_t) :: raw(4 * N)
   integer :: i

   do i = 1, N
      field(i) = 250.0_c_float + sin(real(i, c_float) / 100.0_c_float)
   end do
   raw = transfer(field, raw)

   call the_array_encoder_fills_them_in()
   call a_given_one_is_kept()
   call file_append_fills_them_in()
   call the_streaming_encoder_fills_them_in()
   call pre_encoded_bytes_need_them()
   call a_missing_number_of_bits_says_what_to_add()

   print '(a)', 'test_szip_defaults: PASS'

contains

   !> The JSON of one object of N float32 values; `extra` is added to it.
   function meta(extra) result(json)
      character(len=*), intent(in) :: extra
      character(len=:), allocatable :: json
      json = '{"descriptors":[{"type":"ntensor","ndim":1,"shape":[1000],' // &
             '"strides":[1],"dtype":"float32","encoding":"none",' // &
             '"filter":"none","compression":"szip"' // extra // '}]}'
   end function meta

   subroutine the_array_encoder_fills_them_in()
      type(tensogram_buffer) :: buf
      integer(c_int8_t), allocatable :: wire(:)
      integer(c_int) :: err

      call tensogram_encode(field, buf, err, compression='szip')
      call assert(err == TGM_ERROR_OK, 'encode')
      call buf%as_array(wire)
      call expect_settings(wire, 128, 16, 8)
   end subroutine the_array_encoder_fills_them_in

   subroutine a_given_one_is_kept()
      call expect_kept(',"szip_rsi":64', 64, 16, 8)
      call expect_kept(',"szip_block_size":32', 128, 32, 8)
      call expect_kept(',"szip_flags":72', 128, 16, 72)
   end subroutine a_given_one_is_kept

   subroutine expect_kept(extra, rsi, block_size, flags)
      character(len=*), intent(in) :: extra
      integer,          intent(in) :: rsi, block_size, flags
      type(tensogram_buffer) :: buf
      integer(c_int8_t), allocatable :: wire(:)
      integer(c_size_t) :: lens(1)
      integer(c_int) :: err

      lens(1) = int(size(raw), c_size_t)
      call tensogram_encode_with_options(meta(extra), raw, lens, buf, err)
      call assert(err == TGM_ERROR_OK, 'encode with ' // extra)
      call buf%as_array(wire)
      call expect_settings(wire, rsi, block_size, flags)
   end subroutine expect_kept

   subroutine file_append_fills_them_in()
      character(len=*), parameter :: path = 'test_szip_defaults_append.tgm'
      type(tensogram_file) :: file
      integer(c_int) :: err

      call tensogram_file_create(path, file, err)
      call assert(err == TGM_ERROR_OK, 'create file')
      call tensogram_file_append(file, field, err, compression='szip')
      call assert(err == TGM_ERROR_OK, 'append')
      call file%close()
      call expect_file(path)
   end subroutine file_append_fills_them_in

   subroutine the_streaming_encoder_fills_them_in()
      character(len=*), parameter :: path = 'test_szip_defaults_stream.tgm'
      type(tensogram_streaming_encoder) :: enc
      integer(c_int) :: err

      call tensogram_streaming_encoder_create(path, enc, err)
      call assert(err == TGM_ERROR_OK, 'create encoder')
      call tensogram_streaming_encoder_write(enc, field, err, compression='szip')
      call assert(err == TGM_ERROR_OK, 'streaming write')
      call tensogram_streaming_encoder_finish(enc, err)
      call assert(err == TGM_ERROR_OK, 'finish')
      call enc%free()
      call expect_file(path)
   end subroutine the_streaming_encoder_fills_them_in

   !> The first message of the file holds the defaults; the file is deleted.
   subroutine expect_file(path)
      character(len=*), intent(in) :: path
      type(tensogram_file) :: file
      type(tensogram_buffer) :: buf
      integer(c_int8_t), allocatable :: wire(:)
      integer(c_int) :: err
      integer :: unit

      call tensogram_file_open(path, file, err)
      call assert(err == TGM_ERROR_OK, 'open file')
      call tensogram_file_read_message(file, 1, buf, err)
      call assert(err == TGM_ERROR_OK, 'read message')
      call buf%as_array(wire)
      call expect_settings(wire, 128, 16, 8)
      call file%close()
      open(newunit=unit, file=path, status='old')
      close(unit, status='delete')
   end subroutine expect_file

   subroutine pre_encoded_bytes_need_them()
      type(tensogram_buffer) :: buf
      integer(c_size_t) :: lens(1)
      integer(c_int) :: err

      lens(1) = int(size(raw), c_size_t)
      call tensogram_encode_pre_encoded(meta(''), raw, lens, buf, err)
      call assert(err /= TGM_ERROR_OK, 'pre-encoded bytes refused')
      call assert(index(tensogram_last_error(), 'szip_rsi') > 0, 'it names szip_rsi')
   end subroutine pre_encoded_bytes_need_them

   subroutine a_missing_number_of_bits_says_what_to_add()
      type(tensogram_buffer) :: buf
      integer(c_int) :: err

      call tensogram_encode(field, buf, err, encoding='simple_packing', compression='szip')
      call assert(err /= TGM_ERROR_OK, 'refused without bits')
      call assert(index(tensogram_last_error(), &
                        'add sp_bits_per_value to the descriptor') > 0, 'it says what to add')
   end subroutine a_missing_number_of_bits_says_what_to_add

   !> `wire` holds the three settings and the values of `field`.
   subroutine expect_settings(wire, rsi, block_size, flags)
      integer(c_int8_t), intent(in) :: wire(:)
      integer,           intent(in) :: rsi, block_size, flags
      type(tensogram_frame_iterator) :: it
      type(tensogram_frame) :: frame
      type(tensogram_message) :: msg
      integer(c_int8_t), allocatable :: object(:)
      real(c_float), allocatable :: out(:)
      integer(c_int) :: err
      logical :: found

      call tensogram_frames(wire, it, err)
      call assert(err == TGM_ERROR_OK, 'walk the frames')
      do
         call it%next(frame, found, err)
         if (.not. found) exit
         if (frame%frame_type() == TGM_FRAME_TYPE_NTENSOR) object = frame%payload()
      end do
      call it%free()
      call assert(allocated(object), 'a data object')
      call assert(holds(object, 'szip_rsi', rsi), 'szip_rsi in the object')
      call assert(holds(object, 'szip_block_size', block_size), 'szip_block_size in the object')
      call assert(holds(object, 'szip_flags', flags), 'szip_flags in the object')

      call tensogram_decode(wire, msg, err)
      call assert(err == TGM_ERROR_OK, 'decode')
      call tensogram_to_array(msg, 1, out, err)
      call assert(err == TGM_ERROR_OK, 'to_array')
      call assert(size(out) == N, 'as many values')
      call assert(all(transfer(out, raw, size(raw)) == raw), 'the values that were given')
   end subroutine expect_settings

   !> .true. when `object` contains the canonical CBOR of the entry
   !> `key: value`, for keys below 24 bytes and values below 256.
   logical function holds(object, key, value)
      integer(c_int8_t), intent(in) :: object(:)
      character(len=*),  intent(in) :: key
      integer,           intent(in) :: value
      character(len=:), allocatable :: entry
      integer :: at, k

      entry = achar(96 + len(key)) // key
      if (value >= 24) entry = entry // char(24)
      entry = entry // char(value)
      holds = .false.
      do at = 1, size(object) - len(entry) + 1
         do k = 1, len(entry)
            if (iand(int(object(at + k - 1)), 255) /= iachar(entry(k:k))) exit
         end do
         if (k > len(entry)) holds = .true.
      end do
   end function holds

   subroutine assert(cond, what)
      logical,          intent(in) :: cond
      character(len=*), intent(in) :: what
      if (.not. cond) then
         print '(a,a)', 'test_szip_defaults: FAIL: ', what
         print '(a)', tensogram_last_error()
         error stop 1
      end if
   end subroutine assert
end program test_szip_defaults
