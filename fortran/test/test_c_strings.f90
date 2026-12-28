! (C) Copyright 2026- ECMWF and individual contributors.
!
! This software is licensed under the terms of the Apache Licence Version 2.0
! which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
! In applying this licence, ECMWF does not waive the privileges and immunities
! granted to it by virtue of its status as an intergovernmental organisation nor
! does it submit to any jurisdiction.

!> Strings that go to the C library. A C string ends at its first NUL, so a
!> NUL inside one would cut it silently: it is refused. One closing NUL, the
!> caller having terminated the string already, is allowed.
program test_c_strings
   use, intrinsic :: iso_c_binding
   use tensogram
   implicit none

   character, parameter :: NUL = c_null_char
   character(len=*), parameter :: path = 'test_c_strings.tgm'
   !> What `cut` would become if a NUL truncated it.
   character(len=*), parameter :: stem = 'test_c_strings_cut'
   character(len=*), parameter :: cut = stem // NUL // '.tgm'

   real(c_float) :: a(4)
   integer(c_int8_t), allocatable :: data(:), wire(:)
   integer :: npass

   npass = 0
   a = [1.0_c_float, 2.0_c_float, 3.0_c_float, 4.0_c_float]
   data = transfer(a, [0_c_int8_t], 16)

   call paths_are_refused_whole()
   call options_and_metadata_are_refused_whole()
   call remote_sources_are_refused_whole()
   call lookup_keys_match_whole()
   call one_closing_nul_is_allowed()

   call remove(path)
   print '(a,i0,a)', 'test_c_strings: PASS (', npass, ' checks)'

contains

   function descriptors() result(js)
      character(len=:), allocatable :: js
      js = '{"descriptors":[{"type":"ntensor","ndim":1,"shape":[4],"strides":[1],' //  &
           '"dtype":"float32","byte_order":"little","encoding":"none",' //            &
           '"filter":"none","compression":"none"}]}'
   end function descriptors

   subroutine paths_are_refused_whole()
      type(tensogram_file) :: f
      type(tensogram_streaming_encoder) :: enc
      integer(c_size_t), allocatable :: offsets(:), lengths(:)
      character(len=:), allocatable :: report
      integer(c_int) :: err

      call remove(stem)
      call tensogram_file_create(cut, f, err)
      call refused(err, 'file_create')
      call absent(stem, 'file_create leaves no file behind')
      call tensogram_streaming_encoder_create(cut, enc, err)
      call refused(err, 'streaming_encoder_create')
      call absent(stem, 'streaming_encoder_create leaves no file behind')
      call tensogram_streaming_encoder_create_with_options(cut, enc, err)
      call refused(err, 'streaming_encoder_create_with_options')
      call absent(stem, 'streaming create_with_options leaves no file behind')

      ! The stem exists, so a truncated path would open it.
      call tensogram_file_create(stem, f, err)
      call accepted(err, 'fixture: create stem')
      call tensogram_file_append(f, a, err)
      call accepted(err, 'fixture: append')
      call f%close()
      call tensogram_file_open(cut, f, err)
      call refused(err, 'file_open')
      call tensogram_scan_file(cut, offsets, lengths, err)
      call refused(err, 'scan_file')
      call check(size(offsets) == 0 .and. size(lengths) == 0, 'scan_file finds nothing')
      call tensogram_scan_file_with_options(cut, offsets=offsets, lengths=lengths, err=err)
      call refused(err, 'scan_file_with_options')
      report = tensogram_validate_file(cut, err=err)
      call refused(err, 'validate_file')
      call check(report == '', 'validate_file reports nothing')
      call remove(stem)
   end subroutine paths_are_refused_whole

   subroutine options_and_metadata_are_refused_whole()
      character(len=*), parameter :: bad_hash = 'xxh3' // NUL // 'no'
      character(len=*), parameter :: bad_codec = 'none' // NUL // 'zstd'
      character(len=:), allocatable :: meta, bad_meta, report, hex
      type(tensogram_buffer) :: buf
      type(tensogram_file) :: f
      type(tensogram_streaming_encoder) :: enc
      integer(c_int) :: err
      integer(c_size_t) :: lens(1)
      integer :: n

      meta = descriptors()
      bad_meta = meta // NUL // 'rest'
      lens = 16_c_size_t

      call tensogram_encode(a, buf, err, hash=bad_hash)
      call refused(err, 'encode: hash')
      call tensogram_encode(a, buf, err, encoding=bad_codec)
      call refused(err, 'encode: encoding')
      call tensogram_encode(a, buf, err, filter=bad_codec)
      call refused(err, 'encode: filter')
      call tensogram_encode(a, buf, err, compression=bad_codec)
      call refused(err, 'encode: compression')
      call tensogram_encode(a, buf, err, metadata_json='{"base":[{}]}' // NUL // 'rest')
      call refused(err, 'encode: metadata_json')

      call tensogram_encode_pre_encoded(bad_meta, data, lens, buf, err)
      call refused(err, 'encode_pre_encoded: metadata_json')
      call tensogram_encode_pre_encoded(meta, data, lens, buf, err, hash=bad_hash)
      call refused(err, 'encode_pre_encoded: hash')
      call tensogram_encode_with_masks(bad_meta, data, lens, buf, err)
      call refused(err, 'encode_with_masks: metadata_json')
      call tensogram_encode_with_masks(meta, data, lens, buf, err, hash=bad_hash)
      call refused(err, 'encode_with_masks: hash')
      call tensogram_encode_with_options(bad_meta, data, lens, buf, err)
      call refused(err, 'encode_with_options: metadata_json')
      call tensogram_encode_with_options(meta, data, lens, buf, err, hash=bad_hash)
      call refused(err, 'encode_with_options: hash')
      call tensogram_encode_with_options(meta, data, lens, buf, err, &
                                         nan_mask_method='rle' // NUL // 'x')
      call refused(err, 'encode_with_options: nan_mask_method')
      call tensogram_encode_with_options(meta, data, lens, buf, err, &
                                         pos_inf_mask_method='rle' // NUL // 'x')
      call refused(err, 'encode_with_options: pos_inf_mask_method')
      call tensogram_encode_with_options(meta, data, lens, buf, err, &
                                         neg_inf_mask_method='rle' // NUL // 'x')
      call refused(err, 'encode_with_options: neg_inf_mask_method')

      call tensogram_file_create(path, f, err)
      call accepted(err, 'fixture: create')
      call tensogram_file_append(f, a, err, hash=bad_hash)
      call refused(err, 'file_append: hash')
      call tensogram_file_append_with_options(f, bad_meta, data, lens, err)
      call refused(err, 'file_append_with_options: metadata_json')
      call tensogram_file_message_count(f, n, err)
      call check(n == 0, 'refused appends write nothing')
      call f%close()

      call tensogram_streaming_encoder_create(path, enc, err, metadata_json='{}' // NUL // 'x')
      call refused(err, 'streaming_encoder_create: metadata_json')
      call tensogram_streaming_encoder_create(path, enc, err, hash=bad_hash)
      call refused(err, 'streaming_encoder_create: hash')
      call tensogram_streaming_encoder_create_with_options(path, enc, err, &
                                                           metadata_json='{}' // NUL // 'x')
      call refused(err, 'streaming create_with_options: metadata_json')
      call tensogram_streaming_encoder_create_with_options(path, enc, err, &
                                                  nan_mask_method='rle' // NUL // 'x')
      call refused(err, 'streaming create_with_options: nan_mask_method')
      call tensogram_streaming_encoder_create(path, enc, err)
      call accepted(err, 'fixture: streaming create')
      call tensogram_streaming_encoder_write(enc, a, err, compression=bad_codec)
      call refused(err, 'streaming_encoder_write: compression')
      call check(tensogram_streaming_encoder_count(enc) == 0, 'refused write adds nothing')
      call tensogram_streaming_encoder_set_footer_metadata(enc, '{}' // NUL // 'x', err)
      call refused(err, 'streaming_encoder_set_footer_metadata: metadata_json')
      call enc%free()

      call tensogram_encode(a, buf, err)
      call accepted(err, 'fixture: encode')
      call buf%as_array(wire)
      report = tensogram_validate(wire, level='quick' // NUL // 'x', err=err)
      call refused(err, 'validate: level')
      report = tensogram_validate_buffer(wire, level='quick' // NUL // 'x', err=err)
      call refused(err, 'validate_buffer: level')
      report = tensogram_validate_file(path, level='quick' // NUL // 'x', err=err)
      call refused(err, 'validate_file: level')
      hex = tensogram_compute_hash(data, algo=bad_hash, err=err)
      call refused(err, 'compute_hash: algo')
      call check(hex == '', 'compute_hash gives no digest')
   end subroutine options_and_metadata_are_refused_whole

   ! The arguments are checked before the build's `remote` feature, so these
   ! answers are the same in every build.
   subroutine remote_sources_are_refused_whole()
      type(tensogram_file) :: f
      integer(c_int) :: err
      character(len=16) :: keys(1), values(1)

      keys = 'aws_region'
      values = 'eu-west-1'
      call tensogram_file_open_remote('s3://bucket/key' // NUL // '.tgm', f, err)
      call refused(err, 'open_remote: source')
      keys = 'aws_' // NUL // 'region'
      call tensogram_file_open_remote('s3://bucket/key.tgm', keys, values, f, err)
      call refused(err, 'open_remote: storage option key')
      keys = 'aws_region'
      values = 'eu-' // NUL // 'west-1'
      call tensogram_file_open_remote('s3://bucket/key.tgm', keys, values, f, err)
      call refused(err, 'open_remote: storage option value')
      call check(.not. tensogram_is_remote_url('s3://bucket/key' // NUL // '.tgm'), &
                 'a source with a NUL inside is no remote URL')
   end subroutine remote_sources_are_refused_whole

   ! A lookup has no error code to give: a key with a NUL inside names nothing,
   ! rather than whatever its first part names.
   subroutine lookup_keys_match_whole()
      character(len=*), parameter :: bad = 'name' // NUL // 'x'
      type(tensogram_buffer) :: buf
      type(tensogram_message) :: msg
      type(tensogram_metadata) :: meta
      type(tensogram_value) :: v, section
      integer(c_int) :: err

      call tensogram_encode(a, buf, err, &
                            metadata_json='{"base":[{"name":"t","level":850,"x":1.5}]}')
      call accepted(err, 'fixture: encode with metadata')
      call buf%as_array(wire)
      call tensogram_decode(wire, msg, err)
      call accepted(err, 'fixture: decode')
      call tensogram_message_metadata(msg, meta, err)
      call accepted(err, 'fixture: metadata')

      call check(tensogram_metadata_get_string(meta, bad) == '', 'get_string')
      call check(tensogram_metadata_get_int(meta, 'level' // NUL // 'x', -1_c_int64_t) &
                 == -1_c_int64_t, 'get_int')
      call check(tensogram_metadata_get_float(meta, 'x' // NUL // 'y', -1.0_c_double) &
                 < 0.0_c_double, 'get_float')
      call check(.not. tensogram_metadata_has(meta, bad), 'has')
      call check(.not. tensogram_metadata_has(meta, bad, obj_index=1), 'has in an object')
      v = tensogram_metadata_get(meta, bad)
      call check(.not. v%is_present(), 'get')
      section = tensogram_metadata_object(meta, 1)
      v = section%get(bad)
      call check(.not. v%is_present(), 'value%get')
      call check(tensogram_metadata_get_string(meta, 'name' // NUL) == 't', &
                 'get_string with a closing NUL')
      v = section%get('name' // NUL)
      call check(v%is_present(), 'value%get with a closing NUL')
   end subroutine lookup_keys_match_whole

   subroutine one_closing_nul_is_allowed()
      character(len=64) :: padded
      character(len=:), allocatable :: meta, report, hex
      type(tensogram_buffer) :: buf
      type(tensogram_file) :: f
      integer(c_int) :: err
      integer(c_size_t) :: lens(1)
      integer :: n

      meta = descriptors()
      lens = 16_c_size_t

      ! Blank padding after the terminator, as a fixed-length variable has.
      padded = path // NUL
      call tensogram_file_create(padded, f, err)
      call accepted(err, 'file_create')
      call tensogram_file_append(f, a, err, hash='xxh3' // NUL, encoding='none' // NUL, &
                                 filter='none' // NUL, compression='zstd' // NUL,       &
                                 metadata_json='{"base":[{}]}' // NUL)
      call accepted(err, 'file_append')
      call f%close()
      call tensogram_file_open(path // NUL, f, err)
      call accepted(err, 'file_open')
      call tensogram_file_message_count(f, n, err)
      call check(n == 1, 'the terminated path is the same file')
      call f%close()

      call tensogram_encode(a, buf, err, hash=NUL)
      call accepted(err, 'a terminator alone is the empty hash name')
      call tensogram_encode_with_options(meta // NUL, data, lens, buf, err, &
                                         hash='xxh3' // NUL,                  &
                                         nan_mask_method='rle' // NUL,        &
                                         pos_inf_mask_method=NUL)
      call accepted(err, 'encode_with_options')
      report = tensogram_validate_file(path, level='quick' // NUL, err=err)
      call accepted(err, 'validate_file')
      hex = tensogram_compute_hash(data, algo='xxh3' // NUL, err=err)
      call accepted(err, 'compute_hash')
   end subroutine one_closing_nul_is_allowed

   ! ---- helpers ------------------------------------------------------------

   subroutine refused(err, what)
      integer(c_int),   intent(in) :: err
      character(len=*), intent(in) :: what
      call check(err == TGM_ERROR_INVALID_ARG, what // ' -> INVALID_ARG')
   end subroutine refused

   subroutine accepted(err, what)
      integer(c_int),   intent(in) :: err
      character(len=*), intent(in) :: what
      call check(err == TGM_ERROR_OK, what // ' -> OK')
   end subroutine accepted

   subroutine absent(name, what)
      character(len=*), intent(in) :: name, what
      logical :: exists
      inquire(file=name, exist=exists)
      call check(.not. exists, what)
   end subroutine absent

   subroutine remove(name)
      character(len=*), intent(in) :: name
      integer :: unit, ios
      open(newunit=unit, file=name, status='old', iostat=ios)
      if (ios == 0) close(unit, status='delete')
   end subroutine remove

   subroutine check(cond, what)
      logical,          intent(in) :: cond
      character(len=*), intent(in) :: what
      if (.not. cond) then
         print '(a,a)', 'test_c_strings: FAIL: ', what
         error stop 1
      end if
      npass = npass + 1
   end subroutine check

end program test_c_strings
