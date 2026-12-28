! (C) Copyright 2026- ECMWF and individual contributors.
!
! This software is licensed under the terms of the Apache Licence Version 2.0
! which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
! In applying this licence, ECMWF does not waive the privileges and immunities
! granted to it by virtue of its status as an intergovernmental organisation nor
! does it submit to any jurisdiction.

!> Streaming encoder: write a single multi-object message progressively (one
!> data object at a time, mixed dtype/rank, with lossless compression on one),
!> finish, then reopen and decode all objects and assert a bit-identical
!> round-trip.
program test_streaming
   use, intrinsic :: iso_c_binding
   use tensogram
   implicit none

   character(len=*), parameter :: path = 'test_streaming_tmp.tgm'
   type(tensogram_streaming_encoder) :: enc
   type(tensogram_file)              :: f
   type(tensogram_message)           :: msg
   type(tensogram_metadata)          :: meta
   integer(c_int) :: err
   integer :: i, j, k, n, ios

   real(c_float)      :: a1(3, 4)
   real(c_double)     :: a2(5)
   integer(c_int32_t) :: a3(2, 2, 2)
   real(c_float),      allocatable :: o1(:,:)
   real(c_double),     allocatable :: o2(:)
   integer(c_int32_t), allocatable :: o3(:,:,:)

   do j = 1, 4; do i = 1, 3; a1(i, j) = real(i, c_float) + 0.1_c_float * real(j, c_float); end do; end do
   do i = 1, 5; a2(i) = real(i, c_double) * 2.5_c_double; end do
   do k = 1, 2; do j = 1, 2; do i = 1, 2; a3(i, j, k) = i * 100 + j * 10 + k; end do; end do; end do

   ! Stream three objects of different dtype/rank, one at a time.
   call tensogram_streaming_encoder_create(path, enc, err); call assert(err == TGM_ERROR_OK, 'create')
   call tensogram_streaming_encoder_write(enc, a1, err, compression='zstd')  ! lossless
   call assert(err == TGM_ERROR_OK, 'write obj1 (zstd)')
   call assert(tensogram_streaming_encoder_count(enc) == 1, 'count == 1')
   call tensogram_streaming_encoder_write(enc, a2, err); call assert(err == TGM_ERROR_OK, 'write obj2')
   call tensogram_streaming_encoder_write(enc, a3, err); call assert(err == TGM_ERROR_OK, 'write obj3')
   call assert(tensogram_streaming_encoder_count(enc) == 3, 'count == 3')
   ! Message-level facts known only now go into the footer metadata frame.
   call tensogram_streaming_encoder_set_footer_metadata(enc, '{"base":[]}', err)
   call assert(err == TGM_ERROR_METADATA, 'set_footer_metadata refuses a section name')
   call tensogram_streaming_encoder_set_footer_metadata(enc, '{"status":"complete"}', err)
   call assert(err == TGM_ERROR_OK, 'set_footer_metadata')
   call tensogram_streaming_encoder_finish(enc, err);    call assert(err == TGM_ERROR_OK, 'finish')
   call enc%free()

   ! Reopen the finished file: one message, three objects, all round-trip.
   call tensogram_file_open(path, f, err);            call assert(err == TGM_ERROR_OK, 'open')
   call tensogram_file_message_count(f, n, err);      call assert(err == TGM_ERROR_OK, 'count err')
   call assert(n == 1, 'one message')
   call tensogram_file_decode_message(f, 1, msg, err); call assert(err == TGM_ERROR_OK, 'decode')
   call assert(tensogram_num_objects(msg) == 3, 'three objects')

   call tensogram_to_array(msg, 1, o1, err); call assert(err == TGM_ERROR_OK, 'to_array 1')
   call assert(all(shape(o1) == [3, 4]), 'obj1 shape')
   call assert(bytes_eq(transfer(o1, [0_c_int8_t]), transfer(a1, [0_c_int8_t])), 'obj1 values (zstd lossless)')

   call tensogram_to_array(msg, 2, o2, err); call assert(err == TGM_ERROR_OK, 'to_array 2')
   call assert(size(o2) == 5, 'obj2 size')
   call assert(bytes_eq(transfer(o2, [0_c_int8_t]), transfer(a2, [0_c_int8_t])), 'obj2 values')

   call tensogram_to_array(msg, 3, o3, err); call assert(err == TGM_ERROR_OK, 'to_array 3')
   call assert(all(shape(o3) == [2, 2, 2]), 'obj3 shape')
   call assert(all(o3 == a3), 'obj3 values')

   ! The footer annotation is readable from the decoded metadata.
   call tensogram_message_metadata(msg, meta, err); call assert(err == TGM_ERROR_OK, 'message_metadata')
   call assert(tensogram_metadata_get_string(meta, 'status') == 'complete', 'footer status')

   call f%close()
   open(newunit=ios, file=path, status='old', iostat=err)
   if (err == 0) close(ios, status='delete')

   call a_preceder_before_every_object()
   call refused_after_a_failed_write()

   print '(a)', 'test_streaming: PASS'

contains

   !> A preceder before each object, the flag that says so, no finding by the
   !> validator, and the caller's per-object keys back.
   subroutine a_preceder_before_every_object()
      character(len=*), parameter :: p = 'test_streaming_preceders.tgm'
      type(tensogram_streaming_encoder) :: stream
      type(tensogram_file)              :: file
      type(tensogram_buffer)            :: buf
      type(tensogram_metadata)          :: meta
      type(tensogram_value)             :: value
      type(tensogram_message_header)    :: hdr
      type(tensogram_frame_iterator)    :: it
      type(tensogram_frame)             :: fr
      integer(c_int8_t), allocatable    :: wire(:)
      character(len=:), allocatable     :: report, text
      integer(c_int) :: err, types(8)
      real(c_float)  :: values(2)
      integer :: n, unit, ios
      logical :: found, ok

      values = [1.0_c_float, 2.0_c_float]
      call tensogram_streaming_encoder_create(p, stream, err, &
                                              metadata_json='{"base":[{"station":"here"}]}')
      call assert(err == TGM_ERROR_OK, 'preceders: create')
      call tensogram_streaming_encoder_write(stream, values, err)
      call assert(err == TGM_ERROR_OK, 'preceders: write 1')
      call tensogram_streaming_encoder_write(stream, values, err)
      call assert(err == TGM_ERROR_OK, 'preceders: write 2')
      call tensogram_streaming_encoder_finish(stream, err)
      call assert(err == TGM_ERROR_OK, 'preceders: finish')
      call stream%free()
      call tensogram_file_open(p, file, err)
      call assert(err == TGM_ERROR_OK, 'preceders: open')
      call tensogram_file_read_message(file, 1, buf, err)
      call assert(err == TGM_ERROR_OK, 'preceders: read')
      call buf%as_array(wire)
      call file%close()
      open(newunit=unit, file=p, status='old', iostat=ios)
      if (ios == 0) close(unit, status='delete')

      call tensogram_frames(wire, it, err)
      call assert(err == TGM_ERROR_OK, 'preceders: walk')
      n = 0
      do
         call it%next(fr, found, err)
         if (.not. found) exit
         n = n + 1
         call assert(n <= size(types), 'preceders: too many frames')
         types(n) = fr%frame_type()
      end do
      call assert(err == TGM_ERROR_OK, 'preceders: clean end')
      call it%free()
      call assert(n == 8, 'preceders: 8 frames')
      call assert(all(types == [TGM_FRAME_TYPE_HEADER_METADATA,                        &
                                TGM_FRAME_TYPE_PRECEDER_METADATA, TGM_FRAME_TYPE_NTENSOR, &
                                TGM_FRAME_TYPE_PRECEDER_METADATA, TGM_FRAME_TYPE_NTENSOR, &
                                TGM_FRAME_TYPE_FOOTER_HASH, TGM_FRAME_TYPE_FOOTER_INDEX,  &
                                TGM_FRAME_TYPE_FOOTER_METADATA]), 'preceders: frame sequence')
      call tensogram_message_header_read(wire, hdr, err)
      call assert(hdr%has_preceder_metadata(), 'preceders: flag')

      report = tensogram_validate(wire, err=err)
      call assert(err == TGM_ERROR_OK, 'preceders: validate')
      call assert(index(report, '"issues":[]') > 0, 'preceders: no finding')

      call tensogram_decode_metadata(wire, meta, err)
      call assert(err == TGM_ERROR_OK, 'preceders: metadata')
      value = tensogram_metadata_get(meta, 'station', obj_index=1)
      ok = value%as_string(text)
      call assert(ok .and. text == 'here', 'preceders: key of object 1')
      value = tensogram_metadata_get(meta, 'station', obj_index=2)
      call assert(.not. value%is_present(), 'preceders: none on object 2')
   end subroutine a_preceder_before_every_object

   !> A write that fails half-way leaves the encoder unusable.  /dev/full
   !> refuses every byte; a system without it offers no way to make a write
   !> fail from here.
   subroutine refused_after_a_failed_write()
      type(tensogram_streaming_encoder) :: full
      real(c_float), allocatable :: values(:)
      integer(c_int) :: err
      logical :: exists

      inquire(file='/dev/full', exist=exists)
      if (.not. exists) then
         print '(a)', 'test_streaming: no /dev/full, failed write not provoked'
         return
      end if
      call tensogram_streaming_encoder_create('/dev/full', full, err)
      call assert(err == TGM_ERROR_OK, 'full: create')
      allocate(values(65536))   ! larger than any buffer in front of the file
      values = 1.0_c_float
      call tensogram_streaming_encoder_write(full, values, err)
      call assert(err == TGM_ERROR_IO, 'full: the write fails')
      call tensogram_streaming_encoder_write(full, values, err)
      call assert(err == TGM_ERROR_FRAMING, 'full: a later write is refused')
      call assert(index(tensogram_last_error(), 'cannot be used any further') > 0, &
                  'full: the refusal says why')
      call tensogram_streaming_encoder_finish(full, err)
      call assert(err == TGM_ERROR_FRAMING, 'full: finish is refused')
      call full%free()
   end subroutine refused_after_a_failed_write

   subroutine assert(cond, what)
      logical,          intent(in) :: cond
      character(len=*), intent(in) :: what
      if (.not. cond) then
         print '(a,a)', 'test_streaming: FAIL: ', what
         error stop 1
      end if
   end subroutine assert

   logical function bytes_eq(x, y)
      integer(c_int8_t), intent(in) :: x(:), y(:)
      bytes_eq = size(x) == size(y)
      if (bytes_eq) bytes_eq = all(x == y)
   end function bytes_eq

end program test_streaming
