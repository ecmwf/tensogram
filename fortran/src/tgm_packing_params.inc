! (C) Copyright 2026- ECMWF and individual contributors.
!
! This software is licensed under the terms of the Apache Licence Version 2.0
! which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
! In applying this licence, ECMWF does not waive the privileges and immunities
! granted to it by virtue of its status as an intergovernmental organisation nor
! does it submit to any jurisdiction.

! tensogram_simple_packing_compute_params implementation template (one specific
! per real kind x rank). Included via TGM_BODY from tgm_ranks.inc. Tokens as in
! tgm_encode.inc.
   subroutine FAM/**/KS/**/RSUF(a, bits_per_value, reference_value, &
                                binary_scale_factor, err, decimal_scale_factor)
      DT, target CONTIG, intent(in) :: a DIMS
      integer,            intent(in)  :: bits_per_value
      real(c_double),     intent(out) :: reference_value
      integer(c_int32_t), intent(out) :: binary_scale_factor
      integer(c_int),     intent(out) :: err
      integer,            intent(in), optional :: decimal_scale_factor
      type(c_ptr)       :: p
      integer(c_size_t) :: n
      n = NEL
      p = c_null_ptr
      if (n > 0_c_size_t) p = c_loc(a)
      call packing_params_/**/KS(p, n, bits_per_value, reference_value, &
                                 binary_scale_factor, err, decimal_scale_factor)
   end subroutine FAM/**/KS/**/RSUF
