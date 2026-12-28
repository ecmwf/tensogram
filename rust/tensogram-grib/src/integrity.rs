// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Whether the sections of a GRIB message agree about its points.
//!
//! ecCodes does not compare the length of a bitmap with the number of points:
//! it reads past a short one into the data section, and takes what it finds
//! there for the bitmap.  So the sections are read here, before anything is
//! decoded.

use eccodes::GribMessage;

use crate::error::GribError;

/// The bit map indicator of edition 2 for a bitmap in the section itself, and
/// for none.  ecCodes puts the bitmap of an earlier field in the place of the
/// indicator that names it.
const BITMAP_HERE: u8 = 0;
const NO_BITMAP: u8 = 255;

/// Refuse a message whose bitmap, or number of coded values, does not fit its
/// number of points.  `number` counts the messages from 1, for the error.
pub(crate) fn check_points(msg: &GribMessage, number: usize) -> Result<(), GribError> {
    let points = msg.get::<i64>("numberOfDataPoints")?;
    let bytes = msg.to_vec()?;
    let found = match bytes.get(7) {
        Some(1) => {
            let coded = msg.get::<i64>("numberOfCodedValues").ok();
            check_edition_1(&bytes, points, coded)
        }
        Some(2) => check_edition_2(&bytes, points),
        _ => Ok(()),
    };
    found.map_err(|why| {
        GribError::InvalidData(format!(
            "message {number}: {why}: the message is damaged or inconsistent"
        ))
    })
}

/// The big-endian number at `bytes[start..start + length]`.
fn number_at(bytes: &[u8], start: usize, length: usize) -> Option<usize> {
    let field = bytes.get(start..start.checked_add(length)?)?;
    Some(
        field
            .iter()
            .fold(0, |n, &byte| (n << 8) | usize::from(byte)),
    )
}

const CUT_SHORT: &str = "a section runs past the end of the message";

/// The number of points marked in the first `points` bits of a bitmap, which
/// must hold that many.
fn marked(bitmap: &[u8], bits: usize, points: i64) -> Result<usize, String> {
    let points = usize::try_from(points).map_err(|_| format!("it has {points} points"))?;
    if bits < points {
        return Err(format!("its bitmap holds {bits} bits for {points} points"));
    }
    let whole = bitmap.get(..points / 8).ok_or(CUT_SHORT)?;
    let mut set: usize = whole.iter().map(|byte| byte.count_ones() as usize).sum();
    if !points.is_multiple_of(8) {
        let last = bitmap.get(points / 8).ok_or(CUT_SHORT)?;
        set += (last >> (8 - points % 8)).count_ones() as usize;
    }
    Ok(set)
}

fn check_edition_2(bytes: &[u8], points: i64) -> Result<(), String> {
    let mut coded = None;
    let mut bitmap = None;
    let mut position = 16;
    while bytes.get(position..position + 4).ok_or(CUT_SHORT)? != b"7777" {
        let length = number_at(bytes, position, 4).ok_or(CUT_SHORT)?;
        let section = position
            .checked_add(length)
            .and_then(|end| bytes.get(position..end))
            .filter(|section| section.len() >= 5)
            .ok_or(CUT_SHORT)?;
        match section[4] {
            5 => coded = number_at(section, 5, 4),
            6 => bitmap = section.get(5..),
            _ => {}
        }
        position += length;
    }
    let coded = coded.ok_or("it has no data representation section")?;
    let [indicator, bitmap @ ..] = bitmap.ok_or("it has no bitmap section")? else {
        return Err(CUT_SHORT.to_string());
    };
    match *indicator {
        NO_BITMAP if usize::try_from(points) == Ok(coded) => Ok(()),
        NO_BITMAP => Err(format!(
            "its data section codes {coded} values for {points} points"
        )),
        BITMAP_HERE => {
            let set = marked(bitmap, bitmap.len() * 8, points)?;
            agree(set, coded)
        }
        other => Err(format!(
            "it names bitmap {other} of its centre, which is not in the message"
        )),
    }
}

fn agree(marked: usize, coded: usize) -> Result<(), String> {
    if marked == coded {
        return Ok(());
    }
    Err(format!(
        "its bitmap marks {marked} points and its data section codes {coded} values"
    ))
}

/// Edition 1 does not code the number of values: ecCodes computes it from the
/// length of the data section, and `coded` is what it says.  Without a bitmap
/// it is compared with the grid when the values are read.
fn check_edition_1(bytes: &[u8], points: i64, coded: Option<i64>) -> Result<(), String> {
    // Section 1 says whether sections 2 (grid) and 3 (bitmap) follow it.
    let first = number_at(bytes, 8, 3).ok_or(CUT_SHORT)?;
    let flags = *bytes.get(15).ok_or(CUT_SHORT)?;
    if flags & 0x40 == 0 {
        return Ok(());
    }
    let mut start = 8 + first;
    if flags & 0x80 != 0 {
        start += number_at(bytes, start, 3).ok_or(CUT_SHORT)?;
    }
    let section = number_at(bytes, start, 3)
        .and_then(|length| bytes.get(start..start.checked_add(length)?))
        .ok_or(CUT_SHORT)?;
    let [_, _, _, unused, high, low, bitmap @ ..] = section else {
        return Err(CUT_SHORT.to_string());
    };
    let table = u16::from_be_bytes([*high, *low]);
    if table != 0 {
        return Err(format!(
            "it names bitmap {table} of its centre, which is not in the message"
        ));
    }
    let bits = (bitmap.len() * 8).saturating_sub(usize::from(*unused));
    let set = marked(bitmap, bits, points)?;
    let coded = coded
        .and_then(|coded| usize::try_from(coded).ok())
        .ok_or("the number of values of its data section cannot be read")?;
    agree(set, coded)
}
