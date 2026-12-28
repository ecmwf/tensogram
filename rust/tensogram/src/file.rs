// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::decode::{self, DecodeOptions, DescriptorWithHash, ObjectWithHash};
use crate::encode::{self, EncodeOptions};
use crate::error::{Result, TensogramError};
use crate::framing;
use crate::metadata;
use crate::types::{DataObjectDescriptor, DecodedObject, GlobalMetadata, IndexFrame};
use crate::wire::{
    self, DATA_OBJECT_FOOTER_SIZE, DataObjectFlags, FRAME_COMMON_FOOTER_SIZE, FRAME_END,
    FRAME_HEADER_SIZE, FRAME_MAGIC, FrameHeader, FrameType, POSTAMBLE_SIZE, PREAMBLE_SIZE,
    Postamble, Preamble,
};

fn to_usize(v: u64) -> Result<usize> {
    usize::try_from(v).map_err(|_| TensogramError::Framing(format!("{v} overflows usize")))
}

fn align8(v: u64) -> u64 {
    (v + 7) & !7
}

type ReadAt<'a> = Box<dyn FnMut(u64, usize) -> Result<Vec<u8>> + 'a>;

/// The metadata and index frames of a header or footer region.
struct RegionFrames {
    meta: Option<GlobalMetadata>,
    index: Option<IndexFrame>,
    /// End of the last frame of the region, before padding.
    end: u64,
}

/// Walk the header frames (`header_region`) or the footer frames of a
/// message from `pos`, until the first frame of another kind or `end`,
/// parsing the metadata and index frames.
///
/// Returns `None` when the frames are not as expected.
fn walk_frames(
    read_at: &mut ReadAt<'_>,
    msg_off: u64,
    mut pos: u64,
    end: u64,
    header_region: bool,
) -> Result<Option<RegionFrames>> {
    let (mut meta, mut index, mut last_end) = (None, None, pos);
    while pos + FRAME_HEADER_SIZE as u64 <= end {
        let fh_bytes = read_at(msg_off + pos, FRAME_HEADER_SIZE)?;
        if &fh_bytes[..FRAME_MAGIC.len()] != FRAME_MAGIC {
            return Ok(None);
        }
        let fh = FrameHeader::read_from(&fh_bytes)?;
        let in_region = if header_region {
            matches!(
                fh.frame_type,
                FrameType::HeaderMetadata | FrameType::HeaderIndex | FrameType::HeaderHash
            )
        } else {
            matches!(
                fh.frame_type,
                FrameType::FooterMetadata | FrameType::FooterIndex | FrameType::FooterHash
            )
        };
        if !in_region {
            break;
        }
        let total = fh.total_length;
        if total < (FRAME_HEADER_SIZE + FRAME_COMMON_FOOTER_SIZE) as u64
            || pos
                .checked_add(total)
                .is_none_or(|frame_end| frame_end > end)
        {
            return Ok(None);
        }
        if !matches!(fh.frame_type, FrameType::HeaderHash | FrameType::FooterHash) {
            let frame = read_at(msg_off + pos, to_usize(total)?)?;
            if &frame[frame.len() - FRAME_END.len()..] != FRAME_END {
                return Ok(None);
            }
            let body = &frame[FRAME_HEADER_SIZE..frame.len() - FRAME_COMMON_FOOTER_SIZE];
            match fh.frame_type {
                FrameType::HeaderMetadata | FrameType::FooterMetadata => {
                    meta = Some(metadata::cbor_to_global_metadata(body)?);
                }
                _ => index = Some(metadata::cbor_to_index(body)?),
            }
        }
        // Frames start on 8-byte boundaries.
        last_end = pos + total;
        pos = align8(last_end);
    }
    Ok(Some(RegionFrames {
        meta,
        index,
        end: last_end,
    }))
}

/// The entry of the preceder frame that lies in `gap`, the bytes in front of
/// a data object frame, alone but for alignment padding.  `None` when
/// something else is there.
fn preceder_in(gap: &[u8]) -> Result<Option<BTreeMap<String, ciborium::Value>>> {
    let start = gap.iter().take_while(|&&byte| byte == 0).count();
    if start >= 8 || gap.len() - start < FRAME_HEADER_SIZE {
        return Ok(None);
    }
    let rest = &gap[start..];
    let fh = FrameHeader::read_from(rest)?;
    let Some(total) = usize::try_from(fh.total_length).ok().filter(|&total| {
        (FRAME_HEADER_SIZE + FRAME_COMMON_FOOTER_SIZE..=rest.len()).contains(&total)
    }) else {
        return Ok(None);
    };
    let (frame, padding) = rest.split_at(total);
    if fh.frame_type != FrameType::PrecederMetadata
        || !frame.ends_with(FRAME_END)
        || padding.len() >= 8
        || padding.iter().any(|&byte| byte != 0)
    {
        return Ok(None);
    }
    framing::parse_preceder(&frame[FRAME_HEADER_SIZE..total - FRAME_COMMON_FOOTER_SIZE]).map(Some)
}

// ── Public layout shape ─────────────────────────────────────────────────────

/// Byte offset and length of a single message inside a `.tgm` file.
///
/// Returned in scan order by [`TensogramFile::message_layouts`] and
/// its async sibling.  For remote files opened with
/// [`crate::RemoteScanOptions::bidirectional`] enabled, the result is
/// identical to the forward-only walk — bidirectional changes how the
/// layouts are discovered, not what they are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MessageLayout {
    /// Byte offset of the message preamble (frame `MAGI`).
    pub offset: u64,
    /// Total message length in bytes (preamble through postamble,
    /// inclusive).  `offset + length` lands on the first byte of the
    /// next message, or on EOF for the last one.
    pub length: u64,
}

// ── Backend enum ─────────────────────────────────────────────────────────────

enum Backend {
    Local {
        path: PathBuf,
        #[cfg(feature = "mmap")]
        mmap: Option<memmap2::Mmap>,
    },
    #[cfg(feature = "remote")]
    Remote(crate::remote::RemoteBackend),
}

impl Backend {
    fn source_string(&self) -> String {
        match self {
            Backend::Local { path, .. } => path.display().to_string(),
            #[cfg(feature = "remote")]
            Backend::Remote(r) => r.source_url().to_string(),
        }
    }
}

/// A handle for reading/writing Tensogram message files.
///
/// Supports local files, memory-mapped files (`mmap` feature), and
/// remote object stores (`remote` feature) via a unified API.
pub struct TensogramFile {
    backend: Backend,
    message_offsets: OnceLock<Vec<(usize, usize)>>,
}

/// Drop the frame hashes of
/// [`TensogramFile::decode_descriptors_with_hashes`].
fn without_hashes(
    (meta, descriptors): (GlobalMetadata, Vec<DescriptorWithHash>),
) -> (GlobalMetadata, Vec<DataObjectDescriptor>) {
    let descriptors = descriptors.into_iter().map(|(desc, _)| desc).collect();
    (meta, descriptors)
}

/// Drop the frame hash of [`TensogramFile::decode_object_with_hash`].
fn without_hash(
    (meta, desc, data, _): ObjectWithHash,
) -> (GlobalMetadata, DataObjectDescriptor, Vec<u8>) {
    (meta, desc, data)
}

/// Drop the frame hashes of
/// [`TensogramFile::decode_object_batch_with_hashes`].
#[cfg(feature = "remote")]
fn without_batch_hashes(
    objects: Vec<ObjectWithHash>,
) -> Vec<(GlobalMetadata, DataObjectDescriptor, Vec<u8>)> {
    objects.into_iter().map(without_hash).collect()
}

impl TensogramFile {
    #[tracing::instrument(skip(path), fields(path = %path.as_ref().display()))]
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if !path.exists() {
            return Err(TensogramError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("file not found: {}", path.display()),
            )));
        }
        Ok(TensogramFile {
            backend: Backend::Local {
                path,
                #[cfg(feature = "mmap")]
                mmap: None,
            },
            message_offsets: OnceLock::new(),
        })
    }

    /// Open a local file or remote URL.
    ///
    /// Auto-detects remote URLs (`s3://`, `s3a://`, `gs://`, `az://`,
    /// `azure://`, `http://`, `https://`) when the `remote` feature
    /// is enabled; otherwise treats `source` as a local path.
    ///
    /// `scan_opts` configures the remote scan walker.  `None` (or
    /// `Some(RemoteScanOptions::default())`) runs the pipelined
    /// bidirectional walker, which is the default.  Pass
    /// `Some(RemoteScanOptions { bidirectional: false })` to force a
    /// forward-only walk.  For local paths the value is silently
    /// ignored — local scanning runs through `framing::scan_file`
    /// with the in-memory `ScanOptions`, which is unrelated to this
    /// remote-backend flag.
    pub fn open_source(
        source: impl AsRef<str>,
        scan_opts: Option<crate::RemoteScanOptions>,
    ) -> Result<Self> {
        let source = source.as_ref();

        #[cfg(feature = "remote")]
        if crate::remote::is_remote_url(source) {
            return Self::open_remote(source, &std::collections::BTreeMap::new(), scan_opts);
        }
        let _ = scan_opts;

        Self::open(source)
    }

    /// Open a remote file with explicit storage options (credentials,
    /// region, etc.) and scan-walker configuration.
    ///
    /// `scan_opts = None` (or `Some(RemoteScanOptions::default())`)
    /// runs the pipelined bidirectional walker (the default).  Pass
    /// `Some(RemoteScanOptions { bidirectional: false })` to force a
    /// forward-only walk.  See [`crate::RemoteScanOptions`] for the
    /// per-flag rationale.
    #[cfg(feature = "remote")]
    pub fn open_remote(
        source: &str,
        storage_options: &std::collections::BTreeMap<String, String>,
        scan_opts: Option<crate::RemoteScanOptions>,
    ) -> Result<Self> {
        let opts = scan_opts.unwrap_or_default();
        let remote =
            crate::remote::RemoteBackend::open_with_scan_opts(source, storage_options, opts)?;
        Ok(TensogramFile {
            backend: Backend::Remote(remote),
            message_offsets: OnceLock::new(),
        })
    }

    /// Create a new local file for writing (truncates if exists).
    #[tracing::instrument(skip(path), fields(path = %path.as_ref().display()))]
    pub fn create(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                TensogramError::Io(std::io::Error::new(
                    e.kind(),
                    format!("cannot create parent directory for {}: {e}", path.display()),
                ))
            })?;
        }
        fs::File::create(&path).map_err(|e| {
            TensogramError::Io(std::io::Error::new(
                e.kind(),
                format!("cannot create {}: {e}", path.display()),
            ))
        })?;
        Ok(TensogramFile {
            backend: Backend::Local {
                path,
                #[cfg(feature = "mmap")]
                mmap: None,
            },
            message_offsets: OnceLock::new(),
        })
    }

    /// Open a file with memory-mapped I/O for zero-copy reads.
    ///
    /// The file is mapped into memory and `scan()` runs directly on the
    /// mapped buffer. `read_message()` returns a copy from the mapped region.
    #[cfg(feature = "mmap")]
    pub fn open_mmap(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = fs::File::open(&path).map_err(|e| {
            TensogramError::Io(std::io::Error::new(
                e.kind(),
                format!("{}: {e}", path.display()),
            ))
        })?;
        // SAFETY: the file is opened read-only and we hold the path for
        // the lifetime of TensogramFile. Concurrent writes by other
        // processes would violate the contract, but that is the standard
        // mmap caveat documented by memmap2.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let offsets = framing::scan(&mmap);
        Ok(TensogramFile {
            backend: Backend::Local {
                path,
                mmap: Some(mmap),
            },
            message_offsets: OnceLock::from(offsets),
        })
    }

    // ── Helpers ──────────────────────────────────────────────────────────

    fn local_path(&self) -> Result<&PathBuf> {
        match &self.backend {
            Backend::Local { path, .. } => Ok(path),
            #[cfg(feature = "remote")]
            Backend::Remote(_) => Err(TensogramError::Remote(
                "operation not supported on remote files".to_string(),
            )),
        }
    }

    fn ensure_scanned(&self) -> Result<()> {
        if self.message_offsets.get().is_none() {
            let path = self.local_path()?.clone();
            let mut file = fs::File::open(&path).map_err(|e| {
                TensogramError::Io(std::io::Error::new(
                    e.kind(),
                    format!("{}: {e}", path.display()),
                ))
            })?;
            let offsets = framing::scan_file(&mut file)?;
            let _ = self.message_offsets.set(offsets);
        }
        Ok(())
    }

    fn checked_offsets(&self, index: usize) -> Result<(usize, usize)> {
        let offsets = self
            .message_offsets
            .get()
            .ok_or_else(|| TensogramError::Framing("internal invariant violated: message_offsets was not populated by ensure_scanned() before use (this is a library bug — please report)".to_string()))?;
        if index >= offsets.len() {
            return Err(TensogramError::Framing(format!(
                "message index {} out of range (count={})",
                index,
                offsets.len()
            )));
        }
        Ok(offsets[index])
    }

    // ── Public API ───────────────────────────────────────────────────────

    pub fn message_count(&self) -> Result<usize> {
        #[cfg(feature = "remote")]
        if let Backend::Remote(remote) = &self.backend {
            return remote.message_count();
        }
        self.ensure_scanned()?;
        Ok(self
            .message_offsets
            .get()
            .ok_or_else(|| TensogramError::Framing("internal invariant violated: message_offsets was not populated by ensure_scanned() before use (this is a library bug — please report)".to_string()))?
            .len())
    }

    /// Per-message `(byte_offset, byte_length)` layout, in scan order.
    ///
    /// Triggers a full scan if the file has not yet been scanned.
    /// For remote files opened with
    /// [`crate::RemoteScanOptions::bidirectional`] enabled, the
    /// returned layouts are identical to the forward-only walk —
    /// only the discovery path differs.
    pub fn message_layouts(&self) -> Result<Vec<MessageLayout>> {
        #[cfg(feature = "remote")]
        if let Backend::Remote(remote) = &self.backend {
            return remote.message_layouts();
        }
        self.ensure_scanned()?;
        Ok(self
            .message_offsets
            .get()
            .ok_or_else(|| TensogramError::Framing("internal invariant violated: message_offsets was not populated by ensure_scanned() before use (this is a library bug — please report)".to_string()))?
            .iter()
            .map(|&(offset, length)| MessageLayout {
                offset: offset as u64,
                length: length as u64,
            })
            .collect())
    }

    pub fn append(
        &mut self,
        global_metadata: &GlobalMetadata,
        descriptors: &[(&DataObjectDescriptor, &[u8])],
        options: &EncodeOptions,
    ) -> Result<()> {
        #[cfg(feature = "mmap")]
        if let Backend::Local { mmap: Some(_), .. } = &self.backend {
            return Err(TensogramError::Io(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "cannot append to a memory-mapped file (open without mmap to append)",
            )));
        }
        let path = self.local_path()?.clone();
        let msg = encode::encode(global_metadata, descriptors, options)?;
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| {
                TensogramError::Io(std::io::Error::new(
                    e.kind(),
                    format!("{}: {e}", path.display()),
                ))
            })?;
        file.write_all(&msg)?;
        self.message_offsets = OnceLock::new();
        Ok(())
    }

    pub fn read_message(&self, index: usize) -> Result<Vec<u8>> {
        #[cfg(feature = "remote")]
        if let Backend::Remote(remote) = &self.backend {
            return remote.read_message(index);
        }

        self.ensure_scanned()?;

        let (offset, length) = self.checked_offsets(index)?;

        #[cfg(feature = "mmap")]
        if let Backend::Local {
            mmap: Some(mmap), ..
        } = &self.backend
        {
            return Ok(mmap[offset..offset + length].to_vec());
        }

        match &self.backend {
            Backend::Local { path, .. } => {
                let mut file = fs::File::open(path).map_err(|e| {
                    TensogramError::Io(std::io::Error::new(
                        e.kind(),
                        format!("{}: {e}", path.display()),
                    ))
                })?;
                file.seek(SeekFrom::Start(offset as u64))?;
                let mut buf = vec![0u8; length];
                file.read_exact(&mut buf)?;
                Ok(buf)
            }
            #[cfg(feature = "remote")]
            Backend::Remote(_) => Err(TensogramError::Remote(
                "unreachable: remote handled above".to_string(),
            )),
        }
    }

    #[deprecated(note = "Use message_count() + read_message(index) for lazy access")]
    pub fn messages(&self) -> Result<Vec<Vec<u8>>> {
        self.ensure_scanned()?;
        let count = self
            .message_offsets
            .get()
            .ok_or_else(|| TensogramError::Framing("internal invariant violated: message_offsets was not populated by ensure_scanned() before use (this is a library bug — please report)".to_string()))?
            .len();
        let mut msgs = Vec::with_capacity(count);
        for i in 0..count {
            msgs.push(self.read_message(i)?);
        }
        Ok(msgs)
    }

    pub fn decode_message(
        &self,
        index: usize,
        options: &DecodeOptions,
    ) -> Result<(GlobalMetadata, Vec<DecodedObject>)> {
        let msg = self.read_message(index)?;
        decode::decode(&msg, options)
    }

    pub fn iter(&self) -> Result<crate::iter::FileMessageIter> {
        self.ensure_scanned()?;
        let path = self.local_path()?.clone();
        let offsets = self
            .message_offsets
            .get()
            .ok_or_else(|| TensogramError::Framing("internal invariant violated: message_offsets was not populated by ensure_scanned() before use (this is a library bug — please report)".to_string()))?
            .clone();
        crate::iter::FileMessageIter::new(path, offsets)
    }

    pub fn path(&self) -> Option<&Path> {
        match &self.backend {
            Backend::Local { path, .. } => Some(path),
            #[cfg(feature = "remote")]
            Backend::Remote(_) => None,
        }
    }

    pub fn source(&self) -> String {
        self.backend.source_string()
    }

    pub fn invalidate_offsets(&mut self) {
        match &self.backend {
            Backend::Local { .. } => {
                self.message_offsets = OnceLock::new();
            }
            #[cfg(feature = "remote")]
            Backend::Remote(_) => {}
        }
    }

    // ── Object-level access (efficient for remote) ───────────────────────

    pub fn decode_metadata(&self, msg_idx: usize) -> Result<GlobalMetadata> {
        match &self.backend {
            #[cfg(feature = "remote")]
            Backend::Remote(remote) => remote.read_metadata(msg_idx),
            _ => {
                let msg = self.read_message(msg_idx)?;
                decode::decode_metadata(&msg)
            }
        }
    }

    /// Global metadata and the descriptor of every object of message
    /// `msg_idx`, without decoding the payloads.
    ///
    /// Remote and local files read only the metadata and index frames and
    /// the descriptor of each data object frame; a local file also the
    /// preceder metadata frames, whose keys are merged into `base` as a
    /// full decode does.  Local messages without an index frame are read
    /// whole.
    pub fn decode_descriptors(
        &self,
        msg_idx: usize,
    ) -> Result<(GlobalMetadata, Vec<DataObjectDescriptor>)> {
        self.decode_descriptors_with_hashes(msg_idx)
            .map(without_hashes)
    }

    /// [`decode_descriptors`](Self::decode_descriptors), each descriptor with
    /// the inline xxh3 hash of its frame (`None` when the message was written
    /// without hashes).  The hash is at the end of the frame, next to what
    /// locates the descriptor, so nothing more is read.  It is not checked
    /// against the data.
    pub fn decode_descriptors_with_hashes(
        &self,
        msg_idx: usize,
    ) -> Result<(GlobalMetadata, Vec<DescriptorWithHash>)> {
        match &self.backend {
            #[cfg(feature = "remote")]
            Backend::Remote(remote) => remote.read_descriptors(msg_idx),
            _ => {
                // Read the metadata, the index and each descriptor, not the
                // payloads.  A layout this path does not handle, or damage it
                // finds, goes through the full decode below.  Damage in what
                // it does not read (payloads, masks, hash frames) goes
                // unnoticed here, as with a remote file.
                if let Ok(Some(found)) = self.read_local_descriptors(msg_idx) {
                    return Ok(found);
                }
                let msg = self.read_message(msg_idx)?;
                decode::decode_descriptors_with_hashes(&msg)
            }
        }
    }

    /// Global metadata and descriptors of a local message, read from its
    /// metadata and index frames, its preceder frames and the descriptor of
    /// each data object frame.
    ///
    /// Returns `Ok(None)` or an error for what it leaves to the full decode:
    /// no index (e.g. a message without objects), anything but one preceder
    /// and padding between two data object frames, or anything unexpected in
    /// the frames it reads.  The preamble's flags are not consulted: the
    /// frames themselves say what the message holds.
    fn read_local_descriptors(
        &self,
        msg_idx: usize,
    ) -> Result<Option<(GlobalMetadata, Vec<DescriptorWithHash>)>> {
        self.ensure_scanned()?;
        let (msg_off, msg_len) = self.checked_offsets(msg_idx)?;
        let (msg_off, msg_len) = (msg_off as u64, msg_len as u64);
        // First byte of the postamble, relative to the message start.
        let Some(body_end) = msg_len.checked_sub(POSTAMBLE_SIZE as u64) else {
            return Ok(None);
        };
        if body_end < PREAMBLE_SIZE as u64 {
            return Ok(None);
        }
        let mut read_at = self.local_reader()?;

        let preamble = Preamble::read_from(&read_at(msg_off, PREAMBLE_SIZE)?)?;
        let postamble = Postamble::read_from(&read_at(msg_off + body_end, POSTAMBLE_SIZE)?)?;
        // The full decode reports lengths that disagree.
        if preamble.total_length != 0
            && postamble.total_length != 0
            && postamble.total_length != preamble.total_length
        {
            return Ok(None);
        }
        // Header frames; the data object frames follow them.
        let Some(header) =
            walk_frames(&mut read_at, msg_off, PREAMBLE_SIZE as u64, body_end, true)?
        else {
            return Ok(None);
        };
        let data_start = header.end;
        // Where the footer frames start, or the postamble without them: the
        // data object frames end here.
        let objects_end = postamble.first_footer_offset;
        if objects_end < data_start || objects_end > body_end {
            return Ok(None);
        }
        let Some(footer) = walk_frames(&mut read_at, msg_off, objects_end, body_end, false)? else {
            return Ok(None);
        };
        // Anything but footer frames there is for the full decode to judge.
        if body_end - footer.end >= 8 {
            return Ok(None);
        }
        // `decode_message` keeps the last metadata and index frames it meets,
        // so the footer's count where it has them.
        let (Some(mut meta), Some(index)) =
            (footer.meta.or(header.meta), footer.index.or(header.index))
        else {
            return Ok(None);
        };

        let n = index.offsets.len();
        if index.lengths.len() != n || meta.base.len() > n {
            return Ok(None);
        }
        let min_frame = (FRAME_HEADER_SIZE + DATA_OBJECT_FOOTER_SIZE) as u64;
        let mut descriptors = Vec::with_capacity(n);
        let mut preceders = Vec::with_capacity(n);
        // End of the previous frame.
        let mut prev_end = data_start;
        for (&off, &len) in index.offsets.iter().zip(&index.lengths) {
            if off < prev_end
                || len < min_frame
                || off.checked_add(len).is_none_or(|end| end > body_end)
            {
                return Ok(None);
            }
            // What lies in front of the object, padding or its preceder, and
            // the object's frame header, in one read.
            let gap = to_usize(off - prev_end)?;
            let head = read_at(msg_off + prev_end, gap + FRAME_HEADER_SIZE)?;
            let (in_front, header) = head.split_at(gap);
            preceders.push(if in_front.len() < 8 {
                None
            } else {
                let Some(entry) = preceder_in(in_front)? else {
                    return Ok(None);
                };
                Some(entry)
            });
            let start = msg_off + off;
            let fh = FrameHeader::read_from(header)?;
            let total = fh.total_length;
            if !fh.frame_type.is_data_object() || total < min_frame || total > len {
                return Ok(None);
            }
            prev_end = off + total;
            let cbor_end = total - DATA_OBJECT_FOOTER_SIZE as u64;
            let footer = read_at(start + cbor_end, DATA_OBJECT_FOOTER_SIZE)?;
            if &footer[DATA_OBJECT_FOOTER_SIZE - FRAME_END.len()..] != FRAME_END {
                return Ok(None);
            }
            // v3 data-object footer: [cbor_offset u64][hash u64][ENDF 4]
            let cbor_offset = wire::read_u64_be(&footer, 0);
            let found = if fh.flags & DataObjectFlags::CBOR_AFTER_PAYLOAD != 0
                && cbor_offset >= FRAME_HEADER_SIZE as u64
                && cbor_offset < cbor_end
            {
                let cbor = read_at(start + cbor_offset, to_usize(cbor_end - cbor_offset)?)?;
                (
                    metadata::cbor_to_object_descriptor(&cbor)?,
                    framing::inline_hash(fh.flags, wire::read_u64_be(&footer, 8)),
                )
            } else {
                // Descriptor before the payload: its length is only known
                // by parsing it, so read the frame.
                let frame = read_at(start, to_usize(total)?)?;
                (
                    framing::decode_data_object_frame(&frame)?.0,
                    framing::frame_inline_hash(&frame)?,
                )
            };
            descriptors.push(found);
        }
        // More than padding after the last object is a frame the index does
        // not list, such as another object or a preceder without one.
        if objects_end.checked_sub(prev_end).is_none_or(|gap| gap >= 8) {
            return Ok(None);
        }
        // As in `framing::decode_message`: one base entry per object, the
        // preceder's keys over the metadata frame's.
        framing::merge_preceders(&mut meta, &preceders)?;
        Ok(Some((meta, descriptors)))
    }

    /// A function that reads `len` bytes at an absolute offset of the local file.
    fn local_reader(&self) -> Result<ReadAt<'_>> {
        #[cfg(feature = "mmap")]
        if let Backend::Local {
            mmap: Some(mmap), ..
        } = &self.backend
        {
            let data: &[u8] = &mmap[..];
            return Ok(Box::new(move |off, len| {
                let start = to_usize(off)?;
                let end = start
                    .checked_add(len)
                    .filter(|&end| end <= data.len())
                    .ok_or_else(|| {
                        TensogramError::Framing(format!(
                            "read of {len} bytes at offset {off} past the end of the file"
                        ))
                    })?;
                Ok(data[start..end].to_vec())
            }));
        }
        let path = self.local_path()?;
        let mut file = fs::File::open(path).map_err(|e| {
            TensogramError::Io(std::io::Error::new(
                e.kind(),
                format!("{}: {e}", path.display()),
            ))
        })?;
        Ok(Box::new(move |off, len| {
            file.seek(SeekFrom::Start(off))?;
            let mut buf = vec![0u8; len];
            file.read_exact(&mut buf)?;
            Ok(buf)
        }))
    }

    pub fn decode_object(
        &self,
        msg_idx: usize,
        obj_idx: usize,
        options: &DecodeOptions,
    ) -> Result<(GlobalMetadata, DataObjectDescriptor, Vec<u8>)> {
        self.decode_object_with_hash(msg_idx, obj_idx, options)
            .map(without_hash)
    }

    /// [`decode_object`](Self::decode_object), with the inline hash of the
    /// object's frame; see
    /// [`decode_descriptors_with_hashes`](Self::decode_descriptors_with_hashes).
    pub fn decode_object_with_hash(
        &self,
        msg_idx: usize,
        obj_idx: usize,
        options: &DecodeOptions,
    ) -> Result<ObjectWithHash> {
        match &self.backend {
            #[cfg(feature = "remote")]
            Backend::Remote(remote) => remote.read_object(msg_idx, obj_idx, options),
            _ => {
                let msg = self.read_message(msg_idx)?;
                decode::decode_object_with_hash(&msg, obj_idx, options)
            }
        }
    }

    #[cfg(feature = "remote")]
    pub fn decode_range_batch(
        &self,
        msg_indices: &[usize],
        obj_idx: usize,
        ranges: &[(u64, u64)],
        options: &DecodeOptions,
    ) -> Result<Vec<(DataObjectDescriptor, Vec<Vec<u8>>)>> {
        match &self.backend {
            Backend::Remote(remote) => {
                remote.read_range_batch(msg_indices, obj_idx, ranges, options)
            }
            _ => Err(TensogramError::Io(std::io::Error::other(
                "batch range decode requires a remote backend",
            ))),
        }
    }

    #[cfg(feature = "remote")]
    pub fn decode_object_batch(
        &self,
        msg_indices: &[usize],
        obj_idx: usize,
        options: &DecodeOptions,
    ) -> Result<Vec<(GlobalMetadata, DataObjectDescriptor, Vec<u8>)>> {
        self.decode_object_batch_with_hashes(msg_indices, obj_idx, options)
            .map(without_batch_hashes)
    }

    /// [`decode_object_batch`](Self::decode_object_batch), each object with
    /// the inline hash of its frame.
    #[cfg(feature = "remote")]
    pub fn decode_object_batch_with_hashes(
        &self,
        msg_indices: &[usize],
        obj_idx: usize,
        options: &DecodeOptions,
    ) -> Result<Vec<ObjectWithHash>> {
        match &self.backend {
            Backend::Remote(remote) => remote.read_object_batch(msg_indices, obj_idx, options),
            _ => Err(TensogramError::Io(std::io::Error::other(
                "batch object decode requires a remote backend",
            ))),
        }
    }

    pub fn decode_range(
        &self,
        msg_idx: usize,
        obj_idx: usize,
        ranges: &[(u64, u64)],
        options: &DecodeOptions,
    ) -> Result<(DataObjectDescriptor, Vec<Vec<u8>>)> {
        match &self.backend {
            #[cfg(feature = "remote")]
            Backend::Remote(remote) => remote.read_range(msg_idx, obj_idx, ranges, options),
            _ => {
                let msg = self.read_message(msg_idx)?;
                decode::decode_range(&msg, obj_idx, ranges, options)
            }
        }
    }

    pub fn is_remote(&self) -> bool {
        #[cfg(feature = "remote")]
        {
            matches!(self.backend, Backend::Remote(_))
        }
        #[cfg(not(feature = "remote"))]
        {
            false
        }
    }

    // ── Async API (requires `async` feature) ─────────────────────────────

    #[cfg(feature = "async")]
    pub async fn open_async(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if !path.exists() {
            return Err(TensogramError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("file not found: {}", path.display()),
            )));
        }
        let p = path.clone();
        let offsets = tokio::task::spawn_blocking(move || {
            let mut file = fs::File::open(&p).map_err(|e| {
                TensogramError::Io(std::io::Error::new(
                    e.kind(),
                    format!("{}: {e}", p.display()),
                ))
            })?;
            framing::scan_file(&mut file)
        })
        .await
        .map_err(|e| TensogramError::Io(std::io::Error::other(e)))??;

        Ok(TensogramFile {
            backend: Backend::Local {
                path,
                #[cfg(feature = "mmap")]
                mmap: None,
            },
            message_offsets: OnceLock::from(offsets),
        })
    }

    #[cfg(feature = "async")]
    pub async fn message_count_async(&self) -> Result<usize> {
        #[cfg(feature = "remote")]
        if let Backend::Remote(remote) = &self.backend {
            return remote.message_count_async().await;
        }

        if self.message_offsets.get().is_none() {
            let p = self.local_path()?.clone();
            let offsets = tokio::task::spawn_blocking(move || {
                let mut file = fs::File::open(&p)?;
                framing::scan_file(&mut file)
            })
            .await
            .map_err(|e| TensogramError::Io(std::io::Error::other(e)))??;
            let _ = self.message_offsets.set(offsets);
        }

        Ok(self
            .message_offsets
            .get()
            .ok_or_else(|| TensogramError::Framing("internal invariant violated: message_offsets was not populated by ensure_scanned() before use (this is a library bug — please report)".to_string()))?
            .len())
    }

    /// Async sibling of [`Self::message_layouts`].
    #[cfg(feature = "async")]
    pub async fn message_layouts_async(&self) -> Result<Vec<MessageLayout>> {
        #[cfg(feature = "remote")]
        if let Backend::Remote(remote) = &self.backend {
            return remote.message_layouts_async().await;
        }

        if self.message_offsets.get().is_none() {
            let p = self.local_path()?.clone();
            let offsets = tokio::task::spawn_blocking(move || {
                let mut file = fs::File::open(&p)?;
                framing::scan_file(&mut file)
            })
            .await
            .map_err(|e| TensogramError::Io(std::io::Error::other(e)))??;
            let _ = self.message_offsets.set(offsets);
        }

        Ok(self
            .message_offsets
            .get()
            .ok_or_else(|| TensogramError::Framing("internal invariant violated: message_offsets was not populated by ensure_scanned() before use (this is a library bug — please report)".to_string()))?
            .iter()
            .map(|&(offset, length)| MessageLayout {
                offset: offset as u64,
                length: length as u64,
            })
            .collect())
    }

    #[cfg(feature = "async")]
    pub async fn read_message_async(&self, index: usize) -> Result<Vec<u8>> {
        #[cfg(feature = "remote")]
        if let Backend::Remote(remote) = &self.backend {
            return remote.read_message_async(index).await;
        }

        if self.message_offsets.get().is_none() {
            let p = self.local_path()?.clone();
            let offsets = tokio::task::spawn_blocking(move || {
                let mut file = fs::File::open(&p)?;
                framing::scan_file(&mut file)
            })
            .await
            .map_err(|e| TensogramError::Io(std::io::Error::other(e)))??;
            let _ = self.message_offsets.set(offsets);
        }

        let (offset, length) = self.checked_offsets(index)?;

        let p = self.local_path()?.clone();
        tokio::task::spawn_blocking(move || {
            let mut file = fs::File::open(&p)?;
            file.seek(SeekFrom::Start(offset as u64))?;
            let mut buf = vec![0u8; length];
            file.read_exact(&mut buf)?;
            Ok(buf)
        })
        .await
        .map_err(|e| TensogramError::Io(std::io::Error::other(e)))?
    }

    #[cfg(feature = "async")]
    pub async fn decode_message_async(
        &self,
        index: usize,
        options: &DecodeOptions,
    ) -> Result<(GlobalMetadata, Vec<DecodedObject>)> {
        let msg = self.read_message_async(index).await?;
        let opts = options.clone();
        tokio::task::spawn_blocking(move || decode::decode(&msg, &opts))
            .await
            .map_err(|e| TensogramError::Io(std::io::Error::other(e)))?
    }

    /// Async sibling of [`Self::open_source`].  See that method for
    /// the `scan_opts` contract.
    #[cfg(all(feature = "remote", feature = "async"))]
    pub async fn open_source_async(
        source: impl AsRef<str>,
        scan_opts: Option<crate::RemoteScanOptions>,
    ) -> Result<Self> {
        let source = source.as_ref();

        if crate::remote::is_remote_url(source) {
            return Self::open_remote_async(source, &std::collections::BTreeMap::new(), scan_opts)
                .await;
        }

        Self::open_async(source).await
    }

    /// Async sibling of [`Self::open_remote`].  See that method for
    /// the `scan_opts` contract.
    #[cfg(all(feature = "remote", feature = "async"))]
    pub async fn open_remote_async(
        source: &str,
        storage_options: &std::collections::BTreeMap<String, String>,
        scan_opts: Option<crate::RemoteScanOptions>,
    ) -> Result<Self> {
        let opts = scan_opts.unwrap_or_default();
        let remote =
            crate::remote::RemoteBackend::open_async_with_scan_opts(source, storage_options, opts)
                .await?;
        Ok(TensogramFile {
            backend: Backend::Remote(remote),
            message_offsets: OnceLock::new(),
        })
    }

    #[cfg(feature = "async")]
    pub async fn decode_metadata_async(&self, msg_idx: usize) -> Result<GlobalMetadata> {
        #[cfg(feature = "remote")]
        if let Backend::Remote(remote) = &self.backend {
            return remote.read_metadata_async(msg_idx).await;
        }

        let msg = self.read_message_async(msg_idx).await?;
        tokio::task::spawn_blocking(move || decode::decode_metadata(&msg))
            .await
            .map_err(|e| TensogramError::Io(std::io::Error::other(e)))?
    }

    #[cfg(feature = "async")]
    pub async fn decode_descriptors_async(
        &self,
        msg_idx: usize,
    ) -> Result<(GlobalMetadata, Vec<DataObjectDescriptor>)> {
        self.decode_descriptors_with_hashes_async(msg_idx)
            .await
            .map(without_hashes)
    }

    /// Async sibling of
    /// [`decode_descriptors_with_hashes`](Self::decode_descriptors_with_hashes).
    #[cfg(feature = "async")]
    pub async fn decode_descriptors_with_hashes_async(
        &self,
        msg_idx: usize,
    ) -> Result<(GlobalMetadata, Vec<DescriptorWithHash>)> {
        #[cfg(feature = "remote")]
        if let Backend::Remote(remote) = &self.backend {
            return remote.read_descriptors_async(msg_idx).await;
        }

        let msg = self.read_message_async(msg_idx).await?;
        tokio::task::spawn_blocking(move || decode::decode_descriptors_with_hashes(&msg))
            .await
            .map_err(|e| TensogramError::Io(std::io::Error::other(e)))?
    }

    #[cfg(feature = "async")]
    pub async fn decode_object_async(
        &self,
        msg_idx: usize,
        obj_idx: usize,
        options: &DecodeOptions,
    ) -> Result<(GlobalMetadata, DataObjectDescriptor, Vec<u8>)> {
        self.decode_object_with_hash_async(msg_idx, obj_idx, options)
            .await
            .map(without_hash)
    }

    /// Async sibling of
    /// [`decode_object_with_hash`](Self::decode_object_with_hash).
    #[cfg(feature = "async")]
    pub async fn decode_object_with_hash_async(
        &self,
        msg_idx: usize,
        obj_idx: usize,
        options: &DecodeOptions,
    ) -> Result<ObjectWithHash> {
        #[cfg(feature = "remote")]
        if let Backend::Remote(remote) = &self.backend {
            return remote.read_object_async(msg_idx, obj_idx, options).await;
        }

        let msg = self.read_message_async(msg_idx).await?;
        let opts = options.clone();
        tokio::task::spawn_blocking(move || decode::decode_object_with_hash(&msg, obj_idx, &opts))
            .await
            .map_err(|e| TensogramError::Io(std::io::Error::other(e)))?
    }

    #[cfg(feature = "async")]
    pub async fn decode_range_async(
        &self,
        msg_idx: usize,
        obj_idx: usize,
        ranges: &[(u64, u64)],
        options: &DecodeOptions,
    ) -> Result<(DataObjectDescriptor, Vec<Vec<u8>>)> {
        #[cfg(feature = "remote")]
        if let Backend::Remote(remote) = &self.backend {
            return remote
                .read_range_async(msg_idx, obj_idx, ranges, options)
                .await;
        }

        let msg = self.read_message_async(msg_idx).await?;
        let ranges = ranges.to_vec();
        let opts = options.clone();
        tokio::task::spawn_blocking(move || decode::decode_range(&msg, obj_idx, &ranges, &opts))
            .await
            .map_err(|e| TensogramError::Io(std::io::Error::other(e)))?
    }

    #[cfg(all(feature = "remote", feature = "async"))]
    pub async fn prefetch_layouts_async(&self, msg_indices: &[usize]) -> Result<()> {
        if let Backend::Remote(remote) = &self.backend {
            return remote.ensure_all_layouts_batch_async(msg_indices).await;
        }
        Ok(())
    }

    #[cfg(all(feature = "remote", feature = "async"))]
    pub async fn decode_object_batch_async(
        &self,
        msg_indices: &[usize],
        obj_idx: usize,
        options: &DecodeOptions,
    ) -> Result<Vec<(GlobalMetadata, DataObjectDescriptor, Vec<u8>)>> {
        self.decode_object_batch_with_hashes_async(msg_indices, obj_idx, options)
            .await
            .map(without_batch_hashes)
    }

    /// Async sibling of
    /// [`decode_object_batch_with_hashes`](Self::decode_object_batch_with_hashes).
    #[cfg(all(feature = "remote", feature = "async"))]
    pub async fn decode_object_batch_with_hashes_async(
        &self,
        msg_indices: &[usize],
        obj_idx: usize,
        options: &DecodeOptions,
    ) -> Result<Vec<ObjectWithHash>> {
        if let Backend::Remote(remote) = &self.backend {
            return remote
                .read_object_batch_async(msg_indices, obj_idx, options)
                .await;
        }
        Err(TensogramError::Io(std::io::Error::other(
            "batch object decode requires a remote backend",
        )))
    }

    #[cfg(all(feature = "remote", feature = "async"))]
    pub async fn decode_range_batch_async(
        &self,
        msg_indices: &[usize],
        obj_idx: usize,
        ranges: &[(u64, u64)],
        options: &DecodeOptions,
    ) -> Result<Vec<(DataObjectDescriptor, Vec<Vec<u8>>)>> {
        if let Backend::Remote(remote) = &self.backend {
            return remote
                .read_range_batch_async(msg_indices, obj_idx, ranges, options)
                .await;
        }
        Err(TensogramError::Io(std::io::Error::other(
            "batch range decode requires a remote backend",
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::Dtype;
    use crate::types::ByteOrder;
    use std::collections::BTreeMap;

    fn make_global_meta() -> GlobalMetadata {
        GlobalMetadata {
            extra: BTreeMap::new(),
            ..Default::default()
        }
    }

    fn make_descriptor(shape: Vec<u64>) -> DataObjectDescriptor {
        let strides = if shape.is_empty() {
            vec![]
        } else {
            let mut s = vec![1u64; shape.len()];
            for i in (0..shape.len() - 1).rev() {
                s[i] = s[i + 1] * shape[i + 1];
            }
            s
        };

        DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: shape.len() as u64,
            shape,
            strides,
            dtype: Dtype::Float32,
            byte_order: ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "none".to_string(),
            params: BTreeMap::new(),
            masks: None,
        }
    }

    #[test]
    fn test_file_create_append_read() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("test.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        assert_eq!(file.message_count()?, 2);

        #[allow(deprecated)]
        let msgs = file.messages()?;
        assert_eq!(msgs.len(), 2);

        let (_decoded_meta, objects) = file.decode_message(0, &DecodeOptions::default())?;
        assert_eq!(objects.len(), 1);
        assert_eq!(objects[0].1, data);
        Ok(())
    }

    #[test]
    fn test_file_lazy_read() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("lazy.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);

        let data0 = vec![0u8; 16];
        let data1 = vec![1u8; 16];
        let data2 = vec![2u8; 16];

        file.append(
            &meta,
            &[(&desc, data0.as_slice())],
            &EncodeOptions::default(),
        )?;
        file.append(
            &meta,
            &[(&desc, data1.as_slice())],
            &EncodeOptions::default(),
        )?;
        file.append(
            &meta,
            &[(&desc, data2.as_slice())],
            &EncodeOptions::default(),
        )?;

        assert_eq!(file.message_count()?, 3);

        let (_, obj1) = file.decode_message(1, &DecodeOptions::default())?;
        assert_eq!(obj1[0].1, data1);

        let (_, obj0) = file.decode_message(0, &DecodeOptions::default())?;
        assert_eq!(obj0[0].1, data0);

        let (_, obj2) = file.decode_message(2, &DecodeOptions::default())?;
        assert_eq!(obj2[0].1, data2);
        Ok(())
    }

    #[test]
    fn test_file_decode_metadata() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("meta.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let _decoded_meta = file.decode_metadata(0)?;
        Ok(())
    }

    #[test]
    fn test_file_decode_descriptors() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("descs.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let (_decoded_meta, descriptors) = file.decode_descriptors(0)?;
        assert_eq!(descriptors.len(), 1);
        assert_eq!(descriptors[0].shape, vec![4]);
        Ok(())
    }

    #[test]
    fn test_file_decode_object() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("obj.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![42u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let (_decoded_meta, decoded_desc, decoded_data) =
            file.decode_object(0, 0, &DecodeOptions::default())?;
        assert_eq!(decoded_desc.shape, vec![4]);
        assert_eq!(decoded_data, data);
        Ok(())
    }

    // ── mmap tests ───────────────────────────────────────────────────────

    #[cfg(feature = "mmap")]
    #[test]
    fn test_mmap_open_and_read() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mmap.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data0 = vec![10u8; 16];
        let data1 = vec![20u8; 16];
        file.append(
            &meta,
            &[(&desc, data0.as_slice())],
            &EncodeOptions::default(),
        )?;
        file.append(
            &meta,
            &[(&desc, data1.as_slice())],
            &EncodeOptions::default(),
        )?;

        let mmap_file = TensogramFile::open_mmap(&path)?;
        assert_eq!(mmap_file.message_count()?, 2);

        let (_decoded_meta, objects) = mmap_file.decode_message(0, &DecodeOptions::default())?;
        assert_eq!(objects[0].1, data0);

        let (_, objects1) = mmap_file.decode_message(1, &DecodeOptions::default())?;
        assert_eq!(objects1[0].1, data1);
        Ok(())
    }

    #[cfg(feature = "mmap")]
    #[test]
    fn test_mmap_matches_regular_open() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mmap_vs_regular.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![42u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let regular = TensogramFile::open(&path)?;
        let regular_msg = regular.read_message(0)?;

        let mmap = TensogramFile::open_mmap(&path)?;
        let mmap_msg = mmap.read_message(0)?;

        assert_eq!(regular_msg, mmap_msg);
        Ok(())
    }

    #[test]
    fn test_file_iter_via_tensogram_file() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("iter.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);

        let data0 = vec![0u8; 16];
        let data1 = vec![1u8; 16];
        let data2 = vec![2u8; 16];

        file.append(
            &meta,
            &[(&desc, data0.as_slice())],
            &EncodeOptions::default(),
        )?;
        file.append(
            &meta,
            &[(&desc, data1.as_slice())],
            &EncodeOptions::default(),
        )?;
        file.append(
            &meta,
            &[(&desc, data2.as_slice())],
            &EncodeOptions::default(),
        )?;

        let raw_messages: Vec<Vec<u8>> =
            file.iter()?.collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(raw_messages.len(), 3);

        for (i, raw) in raw_messages.iter().enumerate() {
            let (_, objects) = crate::decode::decode(raw, &DecodeOptions::default())?;
            assert_eq!(objects[0].1, vec![i as u8; 16]);
        }
        Ok(())
    }

    // ── async tests ──────────────────────────────────────────────────────

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn test_async_open_and_read() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("async.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data0 = vec![10u8; 16];
        let data1 = vec![20u8; 16];
        file.append(
            &meta,
            &[(&desc, data0.as_slice())],
            &EncodeOptions::default(),
        )?;
        file.append(
            &meta,
            &[(&desc, data1.as_slice())],
            &EncodeOptions::default(),
        )?;

        let async_file = TensogramFile::open_async(&path).await?;
        assert_eq!(async_file.message_count()?, 2);

        let msg0 = async_file.read_message_async(0).await?;
        let (_meta0, objects0) = crate::decode::decode(&msg0, &DecodeOptions::default())?;
        assert_eq!(objects0[0].1, data0);

        let (_, objects1) = async_file
            .decode_message_async(1, &DecodeOptions::default())
            .await?;
        assert_eq!(objects1[0].1, data1);
        Ok(())
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn test_async_matches_sync() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("async_vs_sync.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![42u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let sync_file = TensogramFile::open(&path)?;
        let sync_msg = sync_file.read_message(0)?;

        let async_file = TensogramFile::open_async(&path).await?;
        let async_msg = async_file.read_message_async(0).await?;

        assert_eq!(sync_msg, async_msg);
        Ok(())
    }

    // ── decode_range on local files ──────────────────────────────────────

    #[test]
    fn test_local_decode_range_valid() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("range.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![10]);
        let data: Vec<u8> = (0..40).collect(); // 10 float32s = 40 bytes
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        // Decode elements 2..5 (3 elements)
        let (ret_desc, parts) = file.decode_range(0, 0, &[(2, 3)], &DecodeOptions::default())?;
        assert_eq!(ret_desc.shape, vec![10]);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].len(), 3 * 4); // 3 float32s = 12 bytes
        Ok(())
    }

    #[test]
    fn test_local_decode_range_multiple_ranges()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("range_multi.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![16]);
        let data: Vec<u8> = (0..64).collect(); // 16 float32s = 64 bytes
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let ranges = vec![(0u64, 4u64), (8u64, 4u64)];
        let (_, parts) = file.decode_range(0, 0, &ranges, &DecodeOptions::default())?;
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].len(), 4 * 4);
        assert_eq!(parts[1].len(), 4 * 4);
        Ok(())
    }

    #[test]
    fn test_local_decode_range_invalid_object_index()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("range_bad_obj.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let result = file.decode_range(0, 5, &[(0, 1)], &DecodeOptions::default());
        assert!(result.is_err());
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("out of range"),
            "expected 'out of range', got: {msg}"
        );
        Ok(())
    }

    #[test]
    fn test_local_decode_range_invalid_message_index()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("range_bad_msg.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let result = file.decode_range(5, 0, &[(0, 1)], &DecodeOptions::default());
        assert!(result.is_err());
        Ok(())
    }

    // ── mmap append → Unsupported error ──────────────────────────────────

    #[cfg(feature = "mmap")]
    #[test]
    fn test_mmap_append_returns_unsupported() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mmap_append.tgm");

        // Create and populate a file first
        {
            let mut file = TensogramFile::create(&path)?;
            let meta = make_global_meta();
            let desc = make_descriptor(vec![4]);
            let data = vec![0u8; 16];
            file.append(
                &meta,
                &[(&desc, data.as_slice())],
                &EncodeOptions::default(),
            )?;
        }

        // Open with mmap and try to append
        let mut mmap_file = TensogramFile::open_mmap(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        let result = mmap_file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        );
        match result {
            Ok(_) => panic!("expected error for append on mmap file"),
            Err(e) => {
                let err_msg = e.to_string();
                assert!(
                    err_msg.contains("memory-mapped") || err_msg.contains("mmap"),
                    "expected mmap-related error, got: {err_msg}"
                );
            }
        }
        Ok(())
    }

    // ── Async error cases ────────────────────────────────────────────────

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn test_async_open_nonexistent_file()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let result = TensogramFile::open_async("/tmp/nonexistent_tensogram_file_12345.tgm").await;
        match result {
            Ok(_) => panic!("expected error for nonexistent file"),
            Err(e) => {
                let err_msg = e.to_string();
                assert!(
                    err_msg.contains("not found") || err_msg.contains("NotFound"),
                    "expected not-found error, got: {err_msg}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn test_async_message_index_out_of_range()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("async_oor.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let async_file = TensogramFile::open_async(&path).await?;
        let result = async_file.read_message_async(5).await;
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("out of range"),
            "expected 'out of range', got: {err_msg}"
        );
        Ok(())
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn test_async_decode_metadata_out_of_range()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("async_meta_oor.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let async_file = TensogramFile::open_async(&path).await?;
        let result = async_file.decode_metadata_async(10).await;
        assert!(result.is_err());
        Ok(())
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn test_async_decode_descriptors() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("async_descs.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let async_file = TensogramFile::open_async(&path).await?;
        let (_decoded_meta, descriptors) = async_file.decode_descriptors_async(0).await?;
        assert_eq!(descriptors.len(), 1);
        assert_eq!(descriptors[0].shape, vec![4]);
        Ok(())
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn test_async_decode_object() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("async_obj.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![42u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let async_file = TensogramFile::open_async(&path).await?;
        let (_decoded_meta, decoded_desc, decoded_data) = async_file
            .decode_object_async(0, 0, &DecodeOptions::default())
            .await?;
        assert_eq!(decoded_desc.shape, vec![4]);
        assert_eq!(decoded_data, data);
        Ok(())
    }

    // ── open_source with local path ──────────────────────────────────────

    #[test]
    fn test_open_source_local_path() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("local_source.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let path_str = path.to_str().unwrap();
        let opened = TensogramFile::open_source(path_str, None)?;
        assert!(!opened.is_remote());
        assert_eq!(opened.message_count()?, 1);
        Ok(())
    }

    // ── path() and source() for local files ──────────────────────────────

    #[test]
    fn test_path_returns_some_for_local() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("path_test.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let opened = TensogramFile::open(&path)?;
        assert!(opened.path().is_some());
        assert_eq!(opened.path().unwrap(), path.as_path());
        Ok(())
    }

    #[test]
    fn test_source_returns_path_string_for_local()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("source_test.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let opened = TensogramFile::open(&path)?;
        let source = opened.source();
        assert!(
            source.contains("source_test.tgm"),
            "source() should contain the filename, got: {source}"
        );
        Ok(())
    }

    // ── open nonexistent file (sync) ─────────────────────────────────────

    #[test]
    fn test_open_nonexistent_file() {
        let result = TensogramFile::open("/tmp/nonexistent_tensogram_9999.tgm");
        match result {
            Ok(_) => panic!("expected error for nonexistent file"),
            Err(e) => {
                let err_msg = e.to_string();
                assert!(
                    err_msg.contains("not found"),
                    "expected 'not found', got: {err_msg}"
                );
            }
        }
    }

    // ── Coverage closers ─────────────────────────────────────────────────

    #[test]
    fn test_create_in_nested_path_creates_parent()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        // Exercises the `fs::create_dir_all(parent)` branch in `create()`.
        let dir = tempfile::tempdir()?;
        let deep_path = dir.path().join("a").join("b").join("c").join("deep.tgm");
        let mut file = TensogramFile::create(&deep_path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 8];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;
        assert_eq!(file.message_count()?, 1);
        assert!(deep_path.exists());
        Ok(())
    }

    /// Create a temp directory, drop its write bit, attempt to create a
    /// `.tgm` file inside, and assert that a typed `Io` error comes back.
    /// Restores the mode at the end so the tempdir cleans up correctly.
    ///
    /// Unix-only because Windows's permission model does not honour
    /// `chmod` in the same way. Skips gracefully if we detect that the
    /// current user bypasses directory-mode permission checks (running
    /// as root in a container, CAP_DAC_OVERRIDE set, etc.) — in those
    /// environments the test's premise cannot be deterministically met.
    #[cfg(unix)]
    #[test]
    fn test_create_in_nonwritable_location_returns_io_error()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir()?;
        let dir_path = dir.path().to_path_buf();

        // Drop all write bits (mode 0o555 = r-xr-xr-x).
        let original = std::fs::metadata(&dir_path)?.permissions();
        let mut readonly = original.clone();
        readonly.set_mode(0o555);
        std::fs::set_permissions(&dir_path, readonly)?;

        // Probe: try to write to the chmod'd dir via std::fs. If the
        // probe succeeds, we're in an environment where dir-mode checks
        // are bypassed (root, CAP_DAC_OVERRIDE, etc.) — skip gracefully.
        let probe_path = dir_path.join(".perm_probe");
        let probe_result = std::fs::File::create(&probe_path);
        if probe_result.is_ok() {
            // Clean up and skip.
            let _ = std::fs::remove_file(&probe_path);
            std::fs::set_permissions(&dir_path, original)?;
            return Ok(());
        }
        drop(probe_result);

        let target = dir_path.join("nope.tgm");
        let result = TensogramFile::create(&target);

        // Always restore permissions so tempdir can clean up.
        std::fs::set_permissions(&dir_path, original)?;

        // TensogramFile doesn't implement Debug, so use match instead of expect_err.
        let msg = match result {
            Ok(_) => panic!("expected Io error creating in non-writable dir, got Ok"),
            Err(e) => e.to_string(),
        };
        assert!(
            msg.contains("cannot create")
                || msg.contains("permission")
                || msg.contains("read-only"),
            "expected permission-related error, got: {msg}"
        );
        Ok(())
    }

    #[test]
    fn test_read_message_from_deleted_file_errors()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        // TensogramFile is path-backed: each read reopens the file. If the
        // underlying path disappears out from under an open handle, the
        // next read_message call must surface a typed I/O error rather
        // than panic.
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("deleted.tgm");

        // Phase 1 — scope a write handle and let it flush on drop so the
        // file exists on disk before we delete it.
        {
            let mut writer = TensogramFile::create(&path)?;
            let meta = make_global_meta();
            let desc = make_descriptor(vec![2]);
            writer.append(
                &meta,
                &[(&desc, vec![0u8; 8].as_slice())],
                &EncodeOptions::default(),
            )?;
        }

        // Phase 2 — open a read handle, cache the message offsets, then
        // delete the underlying file. The handle is still alive; the next
        // disk-backed operation should fail.
        let reader = TensogramFile::open(&path)?;
        assert_eq!(reader.message_count()?, 1);

        std::fs::remove_file(&path)?;

        // read_message must return an Io error because the path is gone.
        let read_result = reader.read_message(0);
        assert!(
            read_result.is_err(),
            "expected read_message to fail after underlying file was deleted, got Ok"
        );
        let err_msg = read_result.unwrap_err().to_string();
        assert!(
            err_msg.contains("not found")
                || err_msg.contains("No such")
                || err_msg.contains("cannot"),
            "expected I/O error mentioning missing file, got: {err_msg}"
        );

        // Reopening the deleted path must also fail.
        assert!(TensogramFile::open(&path).is_err());
        Ok(())
    }

    /// Appending a message with zero descriptors produces a valid
    /// header-only message (preamble + metadata + postamble). Exercises
    /// the edge case in `encode_inner` where the data-objects loop runs
    /// zero times.
    #[test]
    fn test_append_empty_message() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("empty_append.tgm");
        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        file.append(&meta, &[], &EncodeOptions::default())?;
        assert_eq!(file.message_count()?, 1);
        // The one message has zero objects.
        let (_decoded_meta, objects) = file.decode_message(0, &DecodeOptions::default())?;
        assert_eq!(objects.len(), 0);
        Ok(())
    }

    #[test]
    fn test_file_iter_after_modification() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("modified.tgm");
        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 8];
        for _ in 0..3 {
            file.append(
                &meta,
                &[(&desc, data.as_slice())],
                &EncodeOptions::default(),
            )?;
        }
        assert_eq!(file.message_count()?, 3);
        drop(file);

        // Reopen and verify count persists
        let reopened = TensogramFile::open(&path)?;
        assert_eq!(reopened.message_count()?, 3);
        Ok(())
    }

    #[test]
    fn test_decode_message_out_of_range_clearly_errors()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("oor.tgm");
        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![2]);
        file.append(
            &meta,
            &[(&desc, vec![0u8; 8].as_slice())],
            &EncodeOptions::default(),
        )?;
        let result = file.decode_message(99, &DecodeOptions::default());
        assert!(result.is_err());
        Ok(())
    }

    // ── invalidate_offsets ────────────────────────────────────────────────

    #[test]
    fn test_invalidate_offsets_forces_rescan() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("invalidate.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        assert_eq!(file.message_count()?, 1);

        // Append another message
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;
        // After append, offsets are invalidated internally; verify rescan
        assert_eq!(file.message_count()?, 2);
        Ok(())
    }

    // ── open_source dispatches to local backend ──────────────────────────

    #[test]
    fn test_open_source_local_path_source_and_path_accessors()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("open_src_acc.tgm");

        // Create a file with one message
        {
            let mut file = TensogramFile::create(&path)?;
            let meta = make_global_meta();
            let desc = make_descriptor(vec![4]);
            let data = vec![7u8; 16];
            file.append(
                &meta,
                &[(&desc, data.as_slice())],
                &EncodeOptions::default(),
            )?;
        }

        let path_str = path.to_str().unwrap();
        let opened = TensogramFile::open_source(path_str, None)?;

        // source() should include the filename
        assert!(
            opened.source().contains("open_src_acc.tgm"),
            "source() = {}",
            opened.source()
        );
        // path() should return the exact path for local files
        assert_eq!(opened.path().unwrap(), path.as_path());
        // is_remote() is false for local files
        assert!(!opened.is_remote());
        // Can read the message back
        let count = opened.message_count()?;
        assert_eq!(count, 1);
        Ok(())
    }

    // ── open nonexistent via open_source ──────────────────────────────────

    #[test]
    fn test_open_source_nonexistent() {
        let result = TensogramFile::open_source("/tmp/no_such_file_tensogram_abc.tgm", None);
        match result {
            Ok(_) => panic!("expected error for nonexistent file"),
            Err(e) => {
                let msg = e.to_string();
                assert!(
                    msg.contains("not found"),
                    "expected 'not found', got: {msg}"
                );
            }
        }
    }

    // ── message index out of range (sync) ────────────────────────────────

    #[test]
    fn test_read_message_index_out_of_range() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("oor.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        // Index 0 works
        assert!(file.read_message(0).is_ok());

        // Index 1 is out of range
        let result = file.read_message(1);
        assert!(result.is_err());
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("out of range"),
            "expected 'out of range', got: {msg}"
        );

        // Large index
        let result = file.read_message(999);
        assert!(result.is_err());
        Ok(())
    }

    // ── decode_range valid extraction ─────────────────────────────────────

    #[test]
    fn test_local_decode_range_full_tensor() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("range_full.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![8]);
        let data: Vec<u8> = (0..32).collect(); // 8 float32s = 32 bytes
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        // Decode the entire range
        let (ret_desc, parts) = file.decode_range(0, 0, &[(0, 8)], &DecodeOptions::default())?;
        assert_eq!(ret_desc.shape, vec![8]);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].len(), 32); // all 8 float32s
        assert_eq!(parts[0], data);
        Ok(())
    }

    // ── decode_object on local file ──────────────────────────────────────

    #[test]
    fn test_local_decode_object_valid() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("dec_obj.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![99u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let (_decoded_meta, decoded_desc, decoded_data) =
            file.decode_object(0, 0, &DecodeOptions::default())?;
        assert_eq!(decoded_desc.shape, vec![4]);
        assert_eq!(decoded_data, data);
        Ok(())
    }

    #[test]
    fn test_local_decode_object_out_of_range() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("dec_obj_oor.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        // Object index 5 doesn't exist (only object 0)
        let result = file.decode_object(0, 5, &DecodeOptions::default());
        assert!(result.is_err());
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("out of range"),
            "expected 'out of range', got: {msg}"
        );
        Ok(())
    }

    // ── Backend::Local — is_remote() returns false ────────────────────────

    #[test]
    fn test_is_remote_false_for_local() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("not_remote.tgm");
        let file = TensogramFile::create(&path)?;
        assert!(!file.is_remote());
        Ok(())
    }

    #[test]
    fn test_is_remote_false_for_opened_local() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("not_remote2.tgm");
        {
            let mut f = TensogramFile::create(&path)?;
            let meta = make_global_meta();
            let desc = make_descriptor(vec![2]);
            f.append(&meta, &[(&desc, &[0u8; 8])], &EncodeOptions::default())?;
        }
        let opened = TensogramFile::open(&path)?;
        assert!(!opened.is_remote());
        Ok(())
    }

    // ── decode_descriptors via file ──────────────────────────────────────

    #[test]
    fn test_file_decode_descriptors_msg_out_of_range()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("desc_oor.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        // Message index 10 is out of range
        let result = file.decode_descriptors(10);
        assert!(result.is_err());
        Ok(())
    }

    // ── decode_metadata via file with out-of-range index ─────────────────

    #[test]
    fn test_file_decode_metadata_out_of_range()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("meta_oor.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let result = file.decode_metadata(99);
        assert!(result.is_err());
        Ok(())
    }

    // ── invalidate_offsets explicit ───────────────────────────────────────

    #[test]
    fn test_invalidate_offsets_explicit() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("inv_explicit.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;
        assert_eq!(file.message_count()?, 1);

        // Manually invalidate and verify rescan works
        file.invalidate_offsets();
        assert_eq!(file.message_count()?, 1);
        Ok(())
    }

    // ── open file then re-open and read ──────────────────────────────────

    #[test]
    fn test_open_existing_file_and_read() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("reopen.tgm");

        // Create and write
        {
            let mut file = TensogramFile::create(&path)?;
            let meta = make_global_meta();
            let desc = make_descriptor(vec![4]);
            let data = vec![55u8; 16];
            file.append(
                &meta,
                &[(&desc, data.as_slice())],
                &EncodeOptions::default(),
            )?;
        }

        // Re-open with open()
        let file = TensogramFile::open(&path)?;
        assert_eq!(file.message_count()?, 1);
        let (_meta, objs) = file.decode_message(0, &DecodeOptions::default())?;
        assert_eq!(objs[0].1, vec![55u8; 16]);
        Ok(())
    }

    // ── decode_range out-of-bounds element range ─────────────────────────

    #[test]
    fn test_local_decode_range_out_of_bounds_elements()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("range_oob.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]); // 4 float32s
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        // Request range that exceeds the tensor: offset=2, count=10 but only 4 elements
        let result = file.decode_range(0, 0, &[(2, 10)], &DecodeOptions::default());
        assert!(result.is_err(), "expected error for out-of-bounds range");
        Ok(())
    }

    // ── path() returns None for remote-like scenarios ────────────────────
    // (We can only test the local branch here since remote requires feature)

    #[test]
    fn test_path_some_for_created_file() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("path_created.tgm");
        let file = TensogramFile::create(&path)?;
        assert!(file.path().is_some());
        assert_eq!(file.path().unwrap(), path.as_path());
        Ok(())
    }

    // ── async decode_range ───────────────────────────────────────────────

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn test_async_decode_range() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("async_range.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![10]);
        let data: Vec<u8> = (0..40).collect(); // 10 float32s
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let async_file = TensogramFile::open_async(&path).await?;
        let (ret_desc, parts) = async_file
            .decode_range_async(0, 0, &[(0, 5)], &DecodeOptions::default())
            .await?;
        assert_eq!(ret_desc.shape, vec![10]);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].len(), 5 * 4); // 5 float32s = 20 bytes
        Ok(())
    }

    // ── async decode_object ──────────────────────────────────────────────

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn test_async_decode_object_out_of_range()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("async_obj_oor.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let async_file = TensogramFile::open_async(&path).await?;
        let result = async_file
            .decode_object_async(0, 99, &DecodeOptions::default())
            .await;
        assert!(result.is_err());
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("out of range"),
            "expected 'out of range', got: {msg}"
        );
        Ok(())
    }

    // ── async message_count_async ────────────────────────────────────────

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn test_async_message_count() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("async_count.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let async_file = TensogramFile::open_async(&path).await?;
        let count = async_file.message_count_async().await?;
        assert_eq!(count, 2);
        Ok(())
    }

    // ── async decode_descriptors ─────────────────────────────────────────

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn test_async_decode_descriptors_out_of_range()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("async_descs_oor.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let async_file = TensogramFile::open_async(&path).await?;
        let result = async_file.decode_descriptors_async(10).await;
        assert!(result.is_err());
        Ok(())
    }

    // ── ensure_scanned() open failure (214-218) ──────────────────────────

    /// Opening a handle defers scanning until first use. If the backing
    /// file is deleted before that first scan, `ensure_scanned()`'s
    /// `File::open` `map_err` closure must yield a path-tagged `Io` error
    /// rather than panicking.
    #[test]
    fn test_ensure_scanned_open_failure_returns_io_error()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scan_then_gone.tgm");

        {
            let mut writer = TensogramFile::create(&path)?;
            let meta = make_global_meta();
            let desc = make_descriptor(vec![2]);
            writer.append(
                &meta,
                &[(&desc, vec![0u8; 8].as_slice())],
                &EncodeOptions::default(),
            )?;
        }

        // Open a fresh handle but do NOT scan it yet, then delete the file.
        let reader = TensogramFile::open(&path)?;
        std::fs::remove_file(&path)?;

        // First use triggers ensure_scanned(), whose File::open must fail.
        let result = reader.message_count();
        let msg = match result {
            Ok(_) => panic!("expected message_count to fail after file deletion"),
            Err(e) => e.to_string(),
        };
        assert!(
            msg.contains("scan_then_gone.tgm")
                || msg.contains("No such")
                || msg.contains("not found"),
            "expected path-tagged I/O error, got: {msg}"
        );
        Ok(())
    }

    // ── create() parent-directory creation failure (148-153) ─────────────

    /// When a path component that should become a directory is already a
    /// regular file, `fs::create_dir_all(parent)` fails. `create()` must
    /// wrap that into a typed `Io` error mentioning the parent directory.
    #[test]
    fn test_create_parent_is_a_file_returns_io_error()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        // Make `blocker` a regular file, then ask create() to put a file
        // *inside* it — create_dir_all must fail because the parent path
        // traverses through a non-directory.
        let blocker = dir.path().join("blocker");
        std::fs::write(&blocker, b"i am a file, not a dir")?;
        let target = blocker.join("sub").join("out.tgm");

        let result = TensogramFile::create(&target);
        let msg = match result {
            Ok(_) => panic!("expected Io error: parent component is a file, got Ok"),
            Err(e) => e.to_string(),
        };
        assert!(
            msg.contains("cannot create parent directory") || msg.contains("cannot create"),
            "expected parent-directory creation error, got: {msg}"
        );
        Ok(())
    }

    // ── append() open failure (300-304) ──────────────────────────────────

    /// `append()` opens the backing path with `OpenOptions`. If the path
    /// can no longer be opened for append (its parent directory has been
    /// removed), the open `map_err` closure must produce a typed `Io`
    /// error tagged with the path.
    #[test]
    fn test_append_open_failure_returns_io_error()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let subdir = dir.path().join("gone");
        std::fs::create_dir(&subdir)?;
        let path = subdir.join("doomed.tgm");

        let mut file = TensogramFile::create(&path)?;
        // Remove the whole parent directory out from under the handle so the
        // OpenOptions::open() inside append() fails.
        std::fs::remove_dir_all(&subdir)?;

        let meta = make_global_meta();
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 8];
        let result = file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        );
        assert!(
            result.is_err(),
            "expected append to fail when parent dir is gone"
        );
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("doomed.tgm") || msg.contains("No such") || msg.contains("not found"),
            "expected path-tagged I/O error, got: {msg}"
        );
        Ok(())
    }

    // ── open_mmap() open failure (178-182) ───────────────────────────────

    /// `open_mmap()` on a path that does not exist must surface the
    /// `File::open` error through its `map_err` closure (path-tagged Io).
    #[cfg(feature = "mmap")]
    #[test]
    fn test_open_mmap_nonexistent_returns_io_error() {
        // A fresh tempdir plus a name we never create is guaranteed-missing
        // regardless of environment (no reliance on a hard-coded /tmp path
        // that could coincidentally exist on shared/self-hosted runners).
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("no_such_mmap_tensogram.tgm");
        let result = TensogramFile::open_mmap(&missing);
        match result {
            Ok(_) => panic!("expected error for nonexistent mmap file"),
            Err(e) => {
                let msg = e.to_string();
                assert!(
                    msg.contains("no_such_mmap_tensogram.tgm")
                        || msg.contains("No such")
                        || msg.contains("not found"),
                    "expected path-tagged I/O error, got: {msg}"
                );
            }
        }
    }

    // ── batch decode on local backend → error arm (449-479) ──────────────

    /// `decode_range_batch` and `decode_object_batch` are only meaningful
    /// for remote backends. Invoking them on a local file must hit the
    /// non-remote error arm and return a typed `Io` error.
    #[cfg(feature = "remote")]
    #[test]
    fn test_batch_decode_on_local_backend_errors()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("local_batch.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let range_result = file.decode_range_batch(&[0], 0, &[(0, 1)], &DecodeOptions::default());
        assert!(range_result.is_err());
        assert!(
            range_result
                .unwrap_err()
                .to_string()
                .contains("requires a remote backend"),
            "expected remote-backend requirement error from decode_range_batch"
        );

        let obj_result = file.decode_object_batch(&[0], 0, &DecodeOptions::default());
        assert!(obj_result.is_err());
        assert!(
            obj_result
                .unwrap_err()
                .to_string()
                .contains("requires a remote backend"),
            "expected remote-backend requirement error from decode_object_batch"
        );
        Ok(())
    }

    // ── async batch decode on local backend → error arm (756-788) ────────

    /// Async batch decode helpers on a local file must hit the non-remote
    /// error arm and return a typed `Io` error.
    #[cfg(all(feature = "remote", feature = "async"))]
    #[tokio::test]
    async fn test_async_batch_decode_on_local_backend_errors()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("local_async_batch.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let async_file = TensogramFile::open_async(&path).await?;

        // prefetch_layouts_async is a no-op (Ok) on local backends.
        async_file.prefetch_layouts_async(&[0]).await?;

        let obj_result = async_file
            .decode_object_batch_async(&[0], 0, &DecodeOptions::default())
            .await;
        assert!(obj_result.is_err());
        assert!(
            obj_result
                .unwrap_err()
                .to_string()
                .contains("requires a remote backend"),
            "expected remote-backend requirement error from decode_object_batch_async"
        );

        let range_result = async_file
            .decode_range_batch_async(&[0], 0, &[(0, 1)], &DecodeOptions::default())
            .await;
        assert!(range_result.is_err());
        assert!(
            range_result
                .unwrap_err()
                .to_string()
                .contains("requires a remote backend"),
            "expected remote-backend requirement error from decode_range_batch_async"
        );
        Ok(())
    }

    // ── read_message_async lazy-scan branch (600-611) ────────────────────

    /// `read_message_async` on a handle whose offsets have not yet been
    /// populated must run the blocking scan branch before reading.
    #[cfg(feature = "async")]
    #[tokio::test]
    async fn test_read_message_async_lazy_scan()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("read_async_lazy.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![77u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        // Fresh handle 1: message_count_async on an unscanned handle drives
        // its own spawn_blocking scan branch.
        let h1 = TensogramFile::open(&path)?;
        assert_eq!(h1.message_count_async().await?, 1);

        // Fresh handle 2: open() (sync) leaves message_offsets unpopulated,
        // so the first read_message_async hits the spawn_blocking scan branch.
        let reopened = TensogramFile::open(&path)?;
        let msg = reopened.read_message_async(0).await?;
        let (_meta, objs) = crate::decode::decode(&msg, &DecodeOptions::default())?;
        assert_eq!(objs[0].1, data);

        // Out-of-range index now goes through checked_offsets on the
        // freshly-populated offsets.
        let oor = reopened.read_message_async(9).await;
        assert!(oor.is_err());
        Ok(())
    }

    // ── message_layouts_async on local backend (567-593) ─────────────────

    /// `message_layouts_async` on a freshly-opened (unscanned) local file
    /// must trigger the blocking scan path and return correct layouts.
    #[cfg(feature = "async")]
    #[tokio::test]
    async fn test_message_layouts_async_local()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("layouts_async.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        // Open fresh so message_offsets is unpopulated, forcing the
        // spawn_blocking scan branch inside message_layouts_async.
        let async_file = TensogramFile::open(&path)?;
        let layouts = async_file.message_layouts_async().await?;
        assert_eq!(layouts.len(), 2);
        assert_eq!(layouts[0].offset, 0);
        assert!(layouts[0].length > 0);
        assert_eq!(layouts[1].offset, layouts[0].length);

        // Sync message_layouts must agree.
        let sync_layouts = async_file.message_layouts()?;
        assert_eq!(sync_layouts, layouts);
        Ok(())
    }

    // ── open_async() open failure (520-524) ──────────────────────────────

    /// `open_async()` checks existence first, then opens the file. A path
    /// that exists but cannot be opened for reading (mode 000) drives the
    /// `File::open` `map_err` closure inside the blocking task.
    #[cfg(all(unix, feature = "async"))]
    #[tokio::test]
    async fn test_open_async_unreadable_file_errors()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("unreadable_async.tgm");

        {
            let mut file = TensogramFile::create(&path)?;
            let meta = make_global_meta();
            let desc = make_descriptor(vec![2]);
            file.append(
                &meta,
                &[(&desc, vec![0u8; 8].as_slice())],
                &EncodeOptions::default(),
            )?;
        }

        // Strip all read permissions on the file itself.
        let original = std::fs::metadata(&path)?.permissions();
        let mut noperm = original.clone();
        noperm.set_mode(0o000);
        std::fs::set_permissions(&path, noperm)?;

        // Probe: if we can still open it (root / CAP_DAC_OVERRIDE), the
        // test premise cannot be met — restore and skip gracefully.
        let can_read = std::fs::File::open(&path).is_ok();
        if can_read {
            std::fs::set_permissions(&path, original)?;
            return Ok(());
        }

        let result = TensogramFile::open_async(&path).await;

        // Restore so the tempdir cleans up regardless of outcome.
        std::fs::set_permissions(&path, original)?;

        let msg = match result {
            Ok(_) => panic!("expected open_async to fail on a mode-000 file"),
            Err(e) => e.to_string(),
        };
        assert!(
            msg.contains("unreadable_async.tgm")
                || msg.contains("permission")
                || msg.contains("denied"),
            "expected permission-related I/O error, got: {msg}"
        );
        Ok(())
    }

    // ── open_source_async() local dispatch (650-655) ─────────────────────

    /// `open_source_async` with a non-URL path must dispatch to
    /// `open_async` and yield a working local handle.
    #[cfg(all(feature = "remote", feature = "async"))]
    #[tokio::test]
    async fn test_open_source_async_local_path()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("open_source_async_local.tgm");

        let mut file = TensogramFile::create(&path)?;
        let meta = make_global_meta();
        let desc = make_descriptor(vec![4]);
        let data = vec![3u8; 16];
        file.append(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        )?;

        let path_str = path.to_str().unwrap();
        let opened = TensogramFile::open_source_async(path_str, None).await?;
        assert!(!opened.is_remote());
        assert_eq!(opened.message_count_async().await?, 1);
        let (_meta, objs) = opened
            .decode_message_async(0, &DecodeOptions::default())
            .await?;
        assert_eq!(objs[0].1, data);
        Ok(())
    }

    // ── Local descriptor reads (metadata, index and descriptors only) ──

    fn text(v: &str) -> ciborium::Value {
        ciborium::Value::Text(v.to_string())
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_ne_bytes()).collect()
    }

    /// A file of: a message without objects, a buffered message with three
    /// objects (one with a NaN mask), a streamed message and a streamed
    /// message with caller metadata in a preceder.
    fn write_descriptor_cases(path: &Path) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let mut bytes = Vec::new();

        let mut header = make_global_meta();
        header.extra.insert("kind".to_string(), text("header"));
        bytes.extend(encode::encode(&header, &[], &EncodeOptions::default())?);

        let mut meta = make_global_meta();
        meta.extra
            .insert("step".to_string(), ciborium::Value::Integer(6.into()));
        meta.base = ["t", "u", "v"]
            .iter()
            .map(|n| BTreeMap::from([("name".to_string(), text(n))]))
            .collect();
        let d0 = make_descriptor(vec![4]);
        let d1 = make_descriptor(vec![2, 3]);
        let mut d2 = make_descriptor(vec![5]);
        d2.filter = "shuffle".to_string();
        d2.params.insert(
            "shuffle_element_size".to_string(),
            ciborium::Value::Integer(4.into()),
        );
        let p0 = f32_bytes(&[1.0, f32::NAN, 3.0, 4.0]);
        let p1 = f32_bytes(&[0.5; 6]);
        let p2 = f32_bytes(&[2.0; 5]);
        let opts = EncodeOptions {
            allow_nan: true,
            ..Default::default()
        };
        bytes.extend(encode::encode(
            &meta,
            &[
                (&d0, p0.as_slice()),
                (&d1, p1.as_slice()),
                (&d2, p2.as_slice()),
            ],
            &opts,
        )?);

        let mut enc = crate::streaming::StreamingEncoder::new(
            Vec::new(),
            &make_global_meta(),
            &EncodeOptions::default(),
        )?;
        enc.write_object(&d0, &f32_bytes(&[1.0; 4]))?;
        enc.write_object(&d1, &p1)?;
        bytes.extend(enc.finish()?);

        let mut enc = crate::streaming::StreamingEncoder::new(
            Vec::new(),
            &make_global_meta(),
            &EncodeOptions::default(),
        )?;
        enc.write_preceder(BTreeMap::from([("units".to_string(), text("K"))]))?;
        enc.write_object(&d0, &f32_bytes(&[1.0; 4]))?;
        bytes.extend(enc.finish()?);

        fs::write(path, bytes)?;
        Ok(())
    }

    fn check_local_descriptors(
        file: &TensogramFile,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        assert_eq!(file.message_count()?, 4);
        for i in 0..4 {
            let full = decode::decode_descriptors(&file.read_message(i)?)?;
            let got = file.decode_descriptors(i)?;
            assert_eq!(format!("{got:?}"), format!("{full:?}"), "message {i}");
        }
        // Read without the payloads where the layout allows it.
        assert!(file.read_local_descriptors(0)?.is_none(), "no index frame");
        assert!(file.read_local_descriptors(1)?.is_some(), "header index");
        assert!(file.read_local_descriptors(2)?.is_some(), "footer index");
        assert!(file.read_local_descriptors(3)?.is_some(), "caller metadata");

        let (meta, descs) = file.decode_descriptors(1)?;
        assert_eq!(descs.len(), 3);
        assert!(descs[0].masks.is_some());
        assert_eq!(descs[1].shape, vec![2, 3]);
        assert_eq!(descs[2].filter, "shuffle");
        assert_eq!(meta.base.len(), 3);
        assert_eq!(meta.base[2].get("name"), Some(&text("v")));
        let (meta, _) = file.decode_descriptors(3)?;
        assert_eq!(meta.base[0].get("units"), Some(&text("K")));
        Ok(())
    }

    #[test]
    fn test_local_descriptors_match_full_decode()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("descriptors.tgm");
        write_descriptor_cases(&path)?;
        check_local_descriptors(&TensogramFile::open(&path)?)
    }

    #[cfg(feature = "mmap")]
    #[test]
    fn test_local_descriptors_match_full_decode_mmap()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("descriptors.tgm");
        write_descriptor_cases(&path)?;
        check_local_descriptors(&TensogramFile::open_mmap(&path)?)
    }

    type Entry = BTreeMap<String, ciborium::Value>;

    fn units(value: &str) -> Entry {
        BTreeMap::from([("units".to_string(), text(value))])
    }

    /// A message laid out as a stream: each object behind a preceder with the
    /// `base` entries given for it, if any, then a preceder of its own when
    /// `dangling`, then the footer metadata, holding `footer_base`, and the
    /// footer index.
    fn preceded_message(
        preceders: &[Vec<Entry>],
        footer_base: Vec<Entry>,
        dangling: bool,
        declared_length: bool,
    ) -> std::result::Result<Vec<u8>, Box<dyn std::error::Error>> {
        let frame = |kind, payload: &[u8]| crate::streaming::build_frame(kind, 1, 0, payload, true);
        let metadata_frame = |kind, base: Vec<Entry>| -> Result<Vec<u8>> {
            let meta = GlobalMetadata {
                base,
                ..Default::default()
            };
            Ok(frame(kind, &metadata::global_metadata_to_cbor(&meta)?))
        };
        fn push(out: &mut Vec<u8>, frame: &[u8]) {
            out.extend_from_slice(frame);
            out.resize(out.len().next_multiple_of(8), 0);
        }
        let object =
            framing::encode_data_object_frame(&make_descriptor(vec![4]), &[0; 16], false, true)?;

        let mut out = vec![0; PREAMBLE_SIZE];
        push(
            &mut out,
            &metadata_frame(FrameType::HeaderMetadata, vec![])?,
        );
        let mut index = IndexFrame {
            offsets: vec![],
            lengths: vec![],
        };
        for entries in preceders {
            if !entries.is_empty() {
                let preceder = metadata_frame(FrameType::PrecederMetadata, entries.clone())?;
                push(&mut out, &preceder);
            }
            index.offsets.push(out.len() as u64);
            index.lengths.push(object.len() as u64);
            push(&mut out, &object);
        }
        if dangling {
            let preceder = metadata_frame(FrameType::PrecederMetadata, vec![units("K")])?;
            push(&mut out, &preceder);
        }
        let first_footer_offset = out.len() as u64;
        push(
            &mut out,
            &metadata_frame(FrameType::FooterMetadata, footer_base)?,
        );
        let index = metadata::index_to_cbor(&index)?;
        push(&mut out, &frame(FrameType::FooterIndex, &index));

        let total_length = match declared_length {
            true => (out.len() + POSTAMBLE_SIZE) as u64,
            false => 0,
        };
        Postamble {
            first_footer_offset,
            total_length,
        }
        .write_to(&mut out);
        let mut flags = wire::MessageFlags::default();
        for flag in [
            wire::MessageFlags::HEADER_METADATA,
            wire::MessageFlags::FOOTER_METADATA,
            wire::MessageFlags::FOOTER_INDEX,
            wire::MessageFlags::PRECEDER_METADATA,
        ] {
            flags.set(flag);
        }
        let mut preamble = Vec::new();
        Preamble {
            version: wire::WIRE_VERSION,
            flags,
            reserved: 0,
            total_length,
        }
        .write_to(&mut preamble);
        out[..PREAMBLE_SIZE].copy_from_slice(&preamble);
        Ok(out)
    }

    /// Write `message` twice to a file and check that both copies give what a
    /// full decode gives, error included, and whether the payloads were left
    /// unread.
    fn assert_descriptors_like_full_decode(
        case: &str,
        message: &[u8],
        fast: bool,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("preceders.tgm");
        fs::write(&path, [message, message].concat())?;
        let file = TensogramFile::open(&path)?;
        assert_eq!(file.message_count()?, 2, "{case}");
        for i in 0..2 {
            let full = decode::decode_descriptors(&file.read_message(i)?);
            let got = file.decode_descriptors(i);
            assert_eq!(format!("{got:?}"), format!("{full:?}"), "{case}");
            let read = file.read_local_descriptors(i);
            assert_eq!(matches!(read, Ok(Some(_))), fast, "{case}: {read:?}");
        }
        Ok(())
    }

    #[test]
    fn test_local_descriptors_merge_preceders_like_the_full_decode()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let mut with_reserved = units("K");
        with_reserved.insert(crate::metadata::RESERVED_KEY.to_string(), text("rogue"));
        let both = || vec![units("C"), units("C")];
        // The preceder entries of each object, the footer `base`, whether a
        // preceder dangles, and whether the payloads can stay unread.
        let cases = [
            (
                "every object",
                [vec![units("K")], vec![units("m")]],
                both(),
                false,
                true,
            ),
            (
                "over the footer's keys",
                [vec![with_reserved], vec![]],
                both(),
                false,
                true,
            ),
            (
                "not in the footer",
                [vec![units("K")], vec![units("m")]],
                vec![],
                false,
                true,
            ),
            (
                "before one object only",
                [vec![], vec![units("m")]],
                both(),
                false,
                true,
            ),
            (
                "two entries",
                [vec![units("K"), units("m")], vec![]],
                both(),
                false,
                false,
            ),
            ("dangling", [vec![units("K")], vec![]], both(), true, false),
        ];
        for (case, preceders, footer_base, dangling, fast) in cases {
            for declared_length in [true, false] {
                let message =
                    preceded_message(&preceders, footer_base.clone(), dangling, declared_length)?;
                assert_descriptors_like_full_decode(case, &message, fast)?;
            }
        }

        // The preceder's keys are the ones read.
        let message = preceded_message(&[vec![units("K")]], vec![units("C")], false, true)?;
        let (meta, _) = decode::decode_descriptors(&message)?;
        assert_eq!(meta.base[0].get("units"), Some(&text("K")));

        // A preceder without its end marker.
        let mut damaged = preceded_message(&[vec![units("K")]], vec![], false, true)?;
        let preceder = crate::frames(&damaged)?
            .filter_map(Result::ok)
            .find(|f| f.frame_type == FrameType::PrecederMetadata)
            .map(|f| f.offset + f.length)
            .ok_or("no preceder")?;
        damaged[preceder - FRAME_END.len()..preceder].copy_from_slice(b"XXXX");
        assert_descriptors_like_full_decode("damaged", &damaged, false)
    }

    #[test]
    fn test_local_descriptors_fall_back_on_damaged_descriptor()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("damaged.tgm");
        write_descriptor_cases(&path)?;
        // Overwrite the ENDF of the first data object frame of message 1:
        // the fast path declines it and the full decode reports the error.
        let file = TensogramFile::open(&path)?;
        let msg = file.read_message(1)?;
        let (msg_off, _) = file.checked_offsets(1)?;
        let index = framing::decode_message(&msg)?.index.ok_or("no index")?;
        let endf = msg_off + (index.offsets[0] + index.lengths[0]) as usize - FRAME_END.len();
        let mut bytes = fs::read(&path)?;
        bytes[endf..endf + FRAME_END.len()].copy_from_slice(b"XXXX");
        fs::write(&path, bytes)?;

        let file = TensogramFile::open(&path)?;
        assert!(file.read_local_descriptors(1)?.is_none());
        assert!(file.decode_descriptors(1).is_err());
        Ok(())
    }

    #[test]
    fn test_local_descriptors_fall_back_on_objects_past_the_footer_start()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("footer_start.tgm");
        write_descriptor_cases(&path)?;
        // Point message 1's first_footer_offset, the first field of the
        // postamble, before its data objects: they no longer end there.
        let file = TensogramFile::open(&path)?;
        file.read_message(1)?;
        let (msg_off, msg_len) = file.checked_offsets(1)?;
        let at = msg_off + msg_len - POSTAMBLE_SIZE;
        let mut bytes = fs::read(&path)?;
        bytes[at..at + 8].copy_from_slice(&(PREAMBLE_SIZE as u64).to_be_bytes());
        fs::write(&path, bytes)?;

        let file = TensogramFile::open(&path)?;
        assert!(file.read_local_descriptors(1)?.is_none());
        let full = decode::decode_descriptors(&file.read_message(1)?)?;
        let got = file.decode_descriptors(1)?;
        assert_eq!(format!("{got:?}"), format!("{full:?}"));
        Ok(())
    }
}
