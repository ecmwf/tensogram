// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Whether the `szip_block_offsets` of an object can be trusted.
//!
//! libaec records some offsets too early, and releases up to 0.24.0 wrote them
//! as it gave them: the values are right, partial reads of them are not.  An
//! object whose offsets are exact says so in the header of its frame
//! ([`DataObjectFlags::SZIP_OFFSETS_EXACT`]); a partial read of any other one
//! reads where the intervals start from the stream itself.  See
//! `plans/WIRE_FORMAT.md` §6.5.7.
//!
//! The mark is in the header, not in the descriptor: releases up to 0.24.0 keep
//! a parameter they do not know when they write an object again, with offsets
//! of their own, but they write the header anew.  Until the frame is written,
//! `szip_block_offsets_exact: true` in a descriptor stands for the bit.  It is
//! never stored, and one that a file holds all the same is dropped where the
//! descriptor is read, so that it cannot pass for the word of a later writer.

use std::borrow::Cow;

use ciborium::Value;

use crate::error::{Result, TensogramError};
use crate::types::DataObjectDescriptor;
use crate::wire::{DataObjectFlags, FrameHeader};

const OFFSETS: &str = "szip_block_offsets";
const EXACT: &str = "szip_block_offsets_exact";

/// Drop the parameter from a descriptor read from a frame: see the module.
pub(crate) fn drop_stored_mark(desc: &mut DataObjectDescriptor) {
    desc.params.remove(EXACT);
}

/// Write into `desc` the offsets that the compressor returned for the stream it
/// has just written, which are exact.  Whatever an earlier object left of a
/// mark in the descriptor goes.
pub(crate) fn record(desc: &mut DataObjectDescriptor, offsets: Option<&[u64]>) {
    desc.params.remove(EXACT);
    let Some(offsets) = offsets else {
        return;
    };
    desc.params.insert(
        OFFSETS.to_string(),
        Value::Array(offsets.iter().map(|&o| Value::Integer(o.into())).collect()),
    );
    // Without offsets there is nothing to vouch for.
    if !offsets.is_empty() {
        desc.params.insert(EXACT.to_string(), Value::Bool(true));
    }
}

/// Take over the mark of a descriptor that comes with already encoded bytes:
/// `true` vouches for the offsets given with it, `false` does not.  Offsets
/// without a mark are not trusted by readers.
pub(crate) fn take_given_mark(desc: &mut DataObjectDescriptor) -> Result<()> {
    match desc.params.remove(EXACT) {
        None | Some(Value::Bool(false)) => return Ok(()),
        Some(Value::Bool(true)) => {}
        Some(other) => {
            return Err(TensogramError::Metadata(format!(
                "{EXACT} must be true or false, got {other:?}"
            )));
        }
    }
    if desc.compression != "szip" {
        return Ok(());
    }
    match desc.params.get(OFFSETS) {
        Some(Value::Array(offsets)) if offsets.is_empty() => Ok(()),
        // `check_szip_stream` has checked the offsets that are there.
        Some(_) => {
            desc.params.insert(EXACT.to_string(), Value::Bool(true));
            Ok(())
        }
        None => Err(TensogramError::Metadata(format!(
            "{EXACT} vouches for {OFFSETS}, which is missing"
        ))),
    }
}

/// What a data object frame stores for `desc`: the descriptor without the mark,
/// and the header flags that say the same.
pub(crate) fn split_mark(desc: &DataObjectDescriptor) -> (Cow<'_, DataObjectDescriptor>, u16) {
    let Some(mark) = desc.params.get(EXACT) else {
        return (Cow::Borrowed(desc), 0);
    };
    let flags = if desc.compression == "szip" && *mark == Value::Bool(true) {
        DataObjectFlags::SZIP_OFFSETS_EXACT
    } else {
        0
    };
    let mut stored = desc.clone();
    stored.params.remove(EXACT);
    (Cow::Owned(stored), flags)
}

/// Whether the header of the data object frame at the start of `frame` says
/// that the offsets are exact.
pub(crate) fn frame_says_exact(frame: &[u8]) -> bool {
    FrameHeader::read_from(frame)
        .is_ok_and(|header| header.flags & DataObjectFlags::SZIP_OFFSETS_EXACT != 0)
}
