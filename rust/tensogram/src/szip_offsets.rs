// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Whether the `szip_block_offsets` of a descriptor can be trusted.
//!
//! libaec records some offsets too early, and releases up to 0.24.0 wrote them
//! as it gave them: the values are right, partial reads of them are not.  An
//! object whose offsets are right says so with `szip_block_offsets_exact`; a
//! partial read of any other one reads where the intervals start from the
//! stream itself.  See `plans/WIRE_FORMAT.md` §6.5.7.
//!
//! The mark is a digest of the offsets it vouches for, not a flag: releases up
//! to 0.24.0 keep a parameter they do not know when they write an object again,
//! with offsets of their own.

use ciborium::Value;
use xxhash_rust::xxh3::Xxh3Default;

use crate::error::{Result, TensogramError};
use crate::types::DataObjectDescriptor;

const OFFSETS: &str = "szip_block_offsets";
const EXACT: &str = "szip_block_offsets_exact";

/// The value of `szip_block_offsets_exact` for a list of offsets: the xxh3-64
/// of the offsets, each as 8 bytes big-endian, as 16 hexadecimal digits.
fn digest(offsets: impl IntoIterator<Item = u64>) -> String {
    let mut hasher = Xxh3Default::new();
    for offset in offsets {
        hasher.update(&offset.to_be_bytes());
    }
    crate::hash::format_xxh3_digest(hasher.digest())
}

/// Whether the values of `desc` are stored in the encoding whose offsets the
/// specification requires to be exact, so that they need no mark.
fn exact_by_encoding(desc: &DataObjectDescriptor) -> bool {
    desc.encoding == "simple_packing_aligned"
}

/// Whether `offsets`, those of `desc`, are known to be where the reference
/// sample intervals start.
pub(crate) fn are_exact(desc: &DataObjectDescriptor, offsets: &[u64]) -> bool {
    exact_by_encoding(desc)
        || matches!(
            desc.params.get(EXACT),
            Some(Value::Text(mark)) if *mark == digest(offsets.iter().copied())
        )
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
    if !offsets.is_empty() && !exact_by_encoding(desc) {
        desc.params.insert(
            EXACT.to_string(),
            Value::Text(digest(offsets.iter().copied())),
        );
    }
}

/// Take over the mark of a descriptor that comes with already encoded bytes.
///
/// `true` vouches for the offsets given with it, and is written as their digest.
/// The digest of those very offsets is kept, as for an object copied whole.
/// The digest of other offsets says nothing about these, and is dropped, as is
/// `false`.  Offsets without a mark are not trusted by readers.
pub(crate) fn take_given_mark(desc: &mut DataObjectDescriptor) -> Result<()> {
    let Some(mark) = desc.params.remove(EXACT) else {
        return Ok(());
    };
    let vouched = match &mark {
        Value::Bool(vouched) => *vouched,
        Value::Text(_) => false,
        other => {
            return Err(TensogramError::Metadata(format!(
                "{EXACT} must be true, or the text a writer of this library put there, got \
                 {other:?}"
            )));
        }
    };
    if desc.compression != "szip" || exact_by_encoding(desc) {
        return Ok(());
    }
    // `check_szip_stream` has checked the offsets that are there.
    let offsets = match desc.params.get(OFFSETS) {
        Some(Value::Array(offsets)) => offsets
            .iter()
            .filter_map(|o| o.as_integer().and_then(|i| u64::try_from(i).ok()))
            .collect::<Vec<u64>>(),
        _ if vouched => {
            return Err(TensogramError::Metadata(format!(
                "{EXACT} vouches for {OFFSETS}, which is missing"
            )));
        }
        _ => return Ok(()),
    };
    if offsets.is_empty() {
        return Ok(());
    }
    let digest = digest(offsets);
    if vouched || matches!(&mark, Value::Text(given) if *given == digest) {
        desc.params.insert(EXACT.to_string(), Value::Text(digest));
    }
    Ok(())
}
