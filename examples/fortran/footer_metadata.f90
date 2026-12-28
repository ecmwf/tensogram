! (C) Copyright 2026- ECMWF and individual contributors.
!
! This software is licensed under the terms of the Apache Licence Version 2.0
! which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
! In applying this licence, ECMWF does not waive the privileges and immunities
! granted to it by virtue of its status as an intergovernmental organisation nor
! does it submit to any jurisdiction.

!> examples/fortran/footer_metadata.f90
!>
!> Message metadata known only at the end of a stream. The header is written
!> before any object exists, so it can only hold what was asked for.
!> `set_footer_metadata` records what was written; a key given there replaces
!> the header's value. A reader of the finished message gets the final value:
!> the header value shows only while the stream is unfinished.
program footer_metadata
   use, intrinsic :: iso_c_binding, only : c_float, c_int
   use tensogram
   implicit none

   character(len=*), parameter :: path = 'footer_metadata.tgm'
   type(tensogram_streaming_encoder) :: enc
   type(tensogram_file)              :: f
   type(tensogram_message)           :: msg
   type(tensogram_metadata)          :: meta
   real(c_float)  :: field(4)
   integer(c_int) :: err
   integer        :: obj, unit, ios

   field = [250.0_c_float, 251.0_c_float, 252.0_c_float, 253.0_c_float]

   call tensogram_streaming_encoder_create(path, enc, err, &
      metadata_json='{"requested_params":["2t","10u","tp"],"status":"provisional"}')
   call tensogram_check(err, 'create')
   ! "2t" and "10u" have data, "tp" has none.
   do obj = 1, 2
      call tensogram_streaming_encoder_write(enc, field, err)
      call tensogram_check(err, 'write')
   end do

   ! Known only now.
   call tensogram_streaming_encoder_set_footer_metadata(enc, &
      '{"status":"complete","written_params":["2t","10u"]}', err)
   call tensogram_check(err, 'set_footer_metadata')
   call tensogram_streaming_encoder_finish(enc, err)
   call tensogram_check(err, 'finish')
   call enc%free()

   call tensogram_file_open(path, f, err)
   call tensogram_check(err, 'open')
   call tensogram_file_decode_message(f, 1, msg, err)
   call tensogram_check(err, 'decode_message')
   call tensogram_message_metadata(msg, meta, err)
   call tensogram_check(err, 'message_metadata')

   print '(a,i0)', 'objects: ', tensogram_num_objects(msg)
   print '(a,a)', 'status:  ', tensogram_metadata_get_string(meta, 'status')
   call f%close()

   open(newunit=unit, file=path, status='old', iostat=ios)
   if (ios == 0) close(unit, status='delete')
end program footer_metadata
