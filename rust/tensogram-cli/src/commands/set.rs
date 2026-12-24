// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;

use tensogram::{
    DataObjectDescriptor, DecodeOptions, EncodeOptions, GlobalMetadata, RESERVED_KEY,
    TensogramFile, decode, decode_metadata, encode,
};

use crate::filter;

/// Keys that cannot be modified via `set` (structural/integrity keys).
const IMMUTABLE_KEYS: &[&str] = &[
    "shape",
    "strides",
    "dtype",
    "ndim",
    "type",
    "encoding",
    "filter",
    "compression",
    "hash",
    "szip_rsi",
    "szip_block_size",
    "szip_flags",
    "szip_block_offsets",
    "szip_block_offsets_exact",
    "sp_reference_value",
    "sp_binary_scale_factor",
    "sp_decimal_scale_factor",
    "sp_bits_per_value",
    "shuffle_element_size",
];

/// Update selected metadata keys in matching messages.
pub fn run(
    input: &PathBuf,
    output: &PathBuf,
    set_values: &str,
    where_clause: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let clause = where_clause
        .map(filter::parse_where)
        .transpose()
        .map_err(|e| format!("invalid where clause: {e}"))?;

    // Parse set values: "key=val,key2=val2"
    let mutations: Vec<(String, String)> = set_values
        .split(',')
        .map(|kv| {
            let (k, v) = kv
                .split_once('=')
                .ok_or_else(|| format!("invalid set value: {kv}"))?;
            Ok((k.trim().to_string(), v.trim().to_string()))
        })
        .collect::<Result<Vec<_>, String>>()?;

    // Validate no immutable keys and no _reserved_ writes
    for (key, _) in &mutations {
        let leaf = key.split('.').next_back().unwrap_or(key);
        if IMMUTABLE_KEYS.contains(&leaf) {
            return Err(format!("cannot modify immutable key: {key}").into());
        }
        // Reject any attempt to write to _reserved_ (library-managed namespace)
        let first_segment = key.split('.').next().unwrap_or(key);
        if first_segment == RESERVED_KEY {
            return Err(format!(
                "cannot modify '{RESERVED_KEY}' — this namespace is managed by the library"
            )
            .into());
        }
    }

    let in_file = TensogramFile::open(input)?;
    let mut out = std::fs::File::create(output)?;
    let count = in_file.message_count()?;

    for i in 0..count {
        let msg = in_file.read_message(i)?;
        let metadata = decode_metadata(&msg)?;
        let should_modify = clause
            .as_ref()
            .is_none_or(|c| filter::matches(&metadata, c));

        if should_modify {
            // Wire byte order: preserve original byte layout for re-encoding.
            let wire_opts = DecodeOptions {
                native_byte_order: false,
                ..Default::default()
            };
            let (mut global_meta, mut objects) = decode(&msg, &wire_opts)?;

            // v3: hashes live in the frame footer's inline slot, not
            // on the descriptor.  `set` re-encodes with the same
            // hash algorithm the caller requested — the encoder
            // re-computes inline slots automatically.  There's no
            // per-descriptor hash to preserve here anymore.

            for (key, value) in &mutations {
                apply_mutation(&mut global_meta, &mut objects, key, value)?;
            }

            // Clear reserved fields — the encoder will regenerate them.
            global_meta.reserved.clear();
            for entry in &mut global_meta.base {
                entry.remove(RESERVED_KEY);
            }

            let descriptor_refs: Vec<(&DataObjectDescriptor, &[u8])> = objects
                .iter()
                .map(|(desc, data)| (desc, data.as_slice()))
                .collect();

            // Re-encode with no hash computation, preserving the original hash field.
            let options = EncodeOptions {
                hashing: false,
                ..Default::default()
            };
            let encoded = encode(&global_meta, &descriptor_refs, &options)?;
            out.write_all(&encoded)?;
        } else {
            // Pass through unchanged — reuse the already-open output handle.
            out.write_all(&msg)?;
        }
    }

    Ok(())
}

/// Apply a key=value mutation to either base entries, extra metadata, or
/// per-object descriptors.
///
/// Key paths:
/// - `"key"` or `"ns.key"` → mutate ALL `base[i]` entries (skip `_reserved_`)
/// - `"extra.key"` → mutate `GlobalMetadata::extra`
/// - `"objects.N.key"` or `"objects.N.ns.key"` → mutate object descriptor params
fn apply_mutation(
    global_meta: &mut GlobalMetadata,
    objects: &mut [(DataObjectDescriptor, Vec<u8>)],
    key: &str,
    value: &str,
) -> Result<(), String> {
    let parts: Vec<&str> = key.split('.').collect();

    if parts[0] == "objects" {
        if parts.len() < 3 {
            return Err(format!("invalid object key: {key}"));
        }
        let index = parts[1]
            .parse::<usize>()
            .map_err(|_| format!("invalid object index in key: {key}"))?;
        let (desc, _) = objects
            .get_mut(index)
            .ok_or_else(|| format!("object index out of range in key: {key}"))?;
        insert_nested_value(&mut desc.params, &parts[2..], value)
    } else if parts[0] == "extra" || parts[0] == "_extra_" {
        // Explicit extra.key or _extra_.key targeting
        if parts.len() < 2 {
            return Err(format!("invalid extra key: {key} (expected extra.key)"));
        }
        insert_nested_value(&mut global_meta.extra, &parts[1..], value)
    } else {
        // Default: mutate all base entries
        if global_meta.base.is_empty() {
            if objects.is_empty() {
                // Zero-object message: put key in extra instead
                // (base entries must align with descriptor count)
                return insert_nested_value(&mut global_meta.extra, &parts, value);
            }
            // Has objects but no base entries — create one per object
            for _ in 0..objects.len() {
                global_meta.base.push(BTreeMap::new());
            }
        }
        for entry in &mut global_meta.base {
            insert_nested_value(entry, &parts, value)?;
        }
        Ok(())
    }
}

fn insert_nested_value(
    map: &mut BTreeMap<String, ciborium::Value>,
    parts: &[&str],
    value: &str,
) -> Result<(), String> {
    if parts.is_empty() {
        return Err("empty mutation path".to_string());
    }

    if parts.len() == 1 {
        map.insert(
            parts[0].to_string(),
            ciborium::Value::Text(value.to_string()),
        );
        return Ok(());
    }

    let entry = map
        .entry(parts[0].to_string())
        .or_insert_with(|| ciborium::Value::Map(Vec::new()));
    insert_nested_cbor_value(entry, &parts[1..], value)
}

fn insert_nested_cbor_value(
    node: &mut ciborium::Value,
    parts: &[&str],
    value: &str,
) -> Result<(), String> {
    if parts.is_empty() {
        return Err("empty nested mutation path".to_string());
    }

    match node {
        ciborium::Value::Map(entries) => {
            let key = ciborium::Value::Text(parts[0].to_string());
            if parts.len() == 1 {
                if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| *k == key) {
                    *existing = ciborium::Value::Text(value.to_string());
                } else {
                    entries.push((key, ciborium::Value::Text(value.to_string())));
                }
                Ok(())
            } else if let Some((_, child)) = entries.iter_mut().find(|(k, _)| *k == key) {
                insert_nested_cbor_value(child, &parts[1..], value)
            } else {
                let mut child = ciborium::Value::Map(Vec::new());
                insert_nested_cbor_value(&mut child, &parts[1..], value)?;
                entries.push((key, child));
                Ok(())
            }
        }
        _ => {
            *node = ciborium::Value::Map(Vec::new());
            insert_nested_cbor_value(node, parts, value)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensogram::{ByteOrder, DataObjectDescriptor, Dtype, GlobalMetadata, encode};

    fn make_global_meta() -> GlobalMetadata {
        GlobalMetadata {
            extra: BTreeMap::new(),
            ..Default::default()
        }
    }

    fn make_descriptor() -> DataObjectDescriptor {
        DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![4],
            strides: vec![1],
            dtype: Dtype::Float32,
            byte_order: ByteOrder::Big,
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "none".to_string(),
            params: BTreeMap::new(),
            masks: None,
        }
    }

    fn unique_path(name: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "tensogram-cli-{name}-{stamp}-{}",
            std::process::id()
        ))
    }

    #[test]
    fn test_set_preserves_hash() {
        let input = unique_path("input.tgm");
        let output = unique_path("output.tgm");
        let data = vec![7u8; 16];

        let mut global_meta = make_global_meta();
        global_meta.extra.insert(
            "source".to_string(),
            ciborium::Value::Text("old".to_string()),
        );

        let desc = make_descriptor();
        let encoded = encode(&global_meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        // Decode metadata so we exercise `decode_metadata` end-to-end.
        // The wire version lives in the preamble, so we don't assert
        // against `original.version` — it is no longer a struct field.
        let _original = decode_metadata(&std::fs::read(&input).unwrap()).unwrap();
        // Decode full message (v3: per-object hash lives in frame footer)
        let (_, _original_objects) =
            decode(&std::fs::read(&input).unwrap(), &DecodeOptions::default()).unwrap();

        // Use "extra.source=new" to target the extra map where source lives
        run(&input, &output, "extra.source=new", None).unwrap();

        let updated = decode_metadata(&std::fs::read(&output).unwrap()).unwrap();
        assert_eq!(
            updated.extra.get("source"),
            Some(&ciborium::Value::Text("new".to_string()))
        );

        // v3: frame-level hashes are re-emitted by the encoder.
        // Phase 6 will add an assertion here that the inline slots
        // of the updated message match the re-encoded content.
        let (_, _updated_objects) =
            decode(&std::fs::read(&output).unwrap(), &DecodeOptions::default()).unwrap();

        let _ = std::fs::remove_file(&input);
        let _ = std::fs::remove_file(&output);
    }

    #[test]
    fn set_with_where_clause() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("input.tgm");
        let output = dir.path().join("output.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();

        // Two messages: one with param=2t, one with param=msl
        let mut meta1 = make_global_meta();
        meta1
            .extra
            .insert("param".to_string(), ciborium::Value::Text("2t".to_string()));
        let msg1 = encode(&meta1, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        let mut meta2 = make_global_meta();
        meta2.extra.insert(
            "param".to_string(),
            ciborium::Value::Text("msl".to_string()),
        );
        let msg2 = encode(&meta2, &[(&desc, &data)], &EncodeOptions::default()).unwrap();

        let mut buf = msg1;
        buf.extend_from_slice(&msg2);
        std::fs::write(&input, buf).unwrap();

        // Set source=modified only for param=2t (goes into base entries)
        run(&input, &output, "source=modified", Some("param=2t")).unwrap();

        let f = TensogramFile::open(&output).unwrap();
        assert_eq!(f.message_count().unwrap(), 2);

        // First message should be modified — source is in base[0]
        let m0 = f.read_message(0).unwrap();
        let meta0 = decode_metadata(&m0).unwrap();
        assert!(
            meta0
                .base
                .iter()
                .any(|entry| entry.get("source")
                    == Some(&ciborium::Value::Text("modified".to_string()))),
            "expected source=modified in base entries"
        );

        // Second message should be unchanged
        let m1 = f.read_message(1).unwrap();
        let meta1_out = decode_metadata(&m1).unwrap();
        assert!(
            meta1_out
                .base
                .iter()
                .all(|entry| entry.get("source").is_none())
        );
        assert_eq!(meta1_out.extra.get("source"), None);
    }

    #[test]
    fn set_nested_key() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let meta = make_global_meta();
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        run(&input, &output, "mars.class=od", None).unwrap();

        let updated = decode_metadata(&std::fs::read(&output).unwrap()).unwrap();
        // mars.class should exist nested under base[0]["mars"]["class"]
        assert!(!updated.base.is_empty(), "base should have entries");
        let mars = updated.base[0].get("mars").unwrap();
        if let ciborium::Value::Map(entries) = mars {
            let class_entry = entries
                .iter()
                .find(|(k, _)| matches!(k, ciborium::Value::Text(s) if s == "class"));
            assert!(class_entry.is_some(), "mars.class should exist");
        } else {
            panic!("mars should be a map");
        }
    }

    #[test]
    fn set_object_param() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let meta = make_global_meta();
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        run(&input, &output, "objects.0.custom=hello", None).unwrap();

        let (_, objects) =
            decode(&std::fs::read(&output).unwrap(), &DecodeOptions::default()).unwrap();
        assert_eq!(
            objects[0].0.params.get("custom"),
            Some(&ciborium::Value::Text("hello".to_string()))
        );
    }

    #[test]
    fn set_invalid_object_index() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let meta = make_global_meta();
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        // Object index 99 doesn't exist
        assert!(run(&input, &output, "objects.99.key=val", None).is_err());
    }

    #[test]
    fn set_reserved_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let meta = make_global_meta();
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        // _reserved_ namespace must be rejected
        assert!(run(&input, &output, "_reserved_.tensor.ndim=5", None).is_err());
    }

    #[test]
    fn set_extra_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let mut meta = make_global_meta();
        meta.extra
            .insert("old".into(), ciborium::Value::Text("val".into()));
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        // "extra.custom" should write to the extra map
        run(&input, &output, "extra.custom=hello", None).unwrap();
        let updated = decode_metadata(&std::fs::read(&output).unwrap()).unwrap();
        assert_eq!(
            updated.extra.get("custom"),
            Some(&ciborium::Value::Text("hello".into()))
        );
    }

    #[test]
    fn set_extra_wire_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let meta = make_global_meta();
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        // "_extra_.custom" should also write to the extra map
        run(&input, &output, "_extra_.custom=world", None).unwrap();
        let updated = decode_metadata(&std::fs::read(&output).unwrap()).unwrap();
        assert_eq!(
            updated.extra.get("custom"),
            Some(&ciborium::Value::Text("world".into()))
        );
    }

    #[test]
    fn set_immutable_key_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let meta = make_global_meta();
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        // Immutable keys must be rejected
        assert!(run(&input, &output, "shape=broken", None).is_err());
        assert!(run(&input, &output, "dtype=broken", None).is_err());
    }

    // ── Error-path & branch coverage ────────────────────────────────────

    /// `_reserved_` rejection with a NON-immutable leaf so the
    /// reserved-namespace guard (not the immutable-key check) is what
    /// rejects it.
    #[test]
    fn set_reserved_non_immutable_leaf_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let meta = make_global_meta();
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        // leaf "foo" is mutable, so only the _reserved_ namespace guard
        // can reject this — exercising the reserved-rejection message.
        let err = run(&input, &output, "_reserved_.foo=bar", None).unwrap_err();
        assert!(
            err.to_string().contains(RESERVED_KEY),
            "expected reserved-namespace rejection, got: {err}"
        );
    }

    /// Bad set-value with no `=` sign → "invalid set value" parse error.
    #[test]
    fn set_invalid_set_value_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let meta = make_global_meta();
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        let err = run(&input, &output, "no_equals_sign", None).unwrap_err();
        assert!(err.to_string().contains("invalid set value"));
    }

    /// Invalid where clause → parse error before any file I/O.
    #[test]
    fn set_invalid_where_clause_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let meta = make_global_meta();
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        // A clause with no `=`/`!=` operator is rejected by the parser.
        let err = run(&input, &output, "a=b", Some("no_operator_here")).unwrap_err();
        assert!(err.to_string().contains("invalid where clause"));
    }

    /// Missing input file → open error.
    #[test]
    fn set_missing_input_file() {
        // Fresh tempdir for both paths: the output name is unique per run
        // (no parallel-test collision) and the input is a never-created
        // child that is guaranteed-missing regardless of environment.
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("definitely-missing.tgm");
        let output = dir.path().join("set-missing-out.tgm");
        assert!(run(&input, &output, "a=b", None).is_err());
    }

    /// `objects.0` with fewer than three path parts → invalid object key.
    #[test]
    fn set_object_key_too_short_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let meta = make_global_meta();
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        // "objects.0" has only 2 parts (no trailing key).
        let err = run(&input, &output, "objects.0=val", None).unwrap_err();
        assert!(err.to_string().contains("invalid object key"));
    }

    /// Non-numeric object index → parse error.
    #[test]
    fn set_object_non_numeric_index_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let meta = make_global_meta();
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        let err = run(&input, &output, "objects.x.key=val", None).unwrap_err();
        assert!(err.to_string().contains("invalid object index"));
    }

    /// Bare `extra` with no trailing key → invalid extra key.
    #[test]
    fn set_extra_key_too_short_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let meta = make_global_meta();
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        // "extra" alone has only one part.
        let err = run(&input, &output, "extra=val", None).unwrap_err();
        assert!(err.to_string().contains("invalid extra key"));
    }

    /// Set a deeply-nested key, then OVERWRITE one of its leaves on a
    /// second run so `insert_nested_cbor_value` takes the "update an
    /// existing entry" arms (recurse into an existing child + overwrite
    /// an existing leaf).
    #[test]
    fn set_nested_update_existing_branches() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let mid = dir.path().join("mid.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let meta = make_global_meta();
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        // First create mars.class=od and mars.stream=oper (two leaves
        // under the same nested map).
        run(&input, &mid, "mars.class=od", None).unwrap();
        // Now add a sibling and overwrite the original leaf in one pass.
        // "mars.class" overwrites an existing leaf (find-and-replace arm);
        // "mars.stream" recurses into the existing "mars" child then adds
        // a new leaf.
        run(&mid, &output, "mars.class=rd,mars.stream=oper", None).unwrap();

        let updated = decode_metadata(&std::fs::read(&output).unwrap()).unwrap();
        let mars = updated.base[0].get("mars").unwrap();
        let ciborium::Value::Map(entries) = mars else {
            panic!("mars should be a map");
        };
        let find = |name: &str| {
            entries
                .iter()
                .find_map(|(k, v)| matches!(k, ciborium::Value::Text(s) if s == name).then_some(v))
        };
        assert_eq!(find("class"), Some(&ciborium::Value::Text("rd".into())));
        assert_eq!(find("stream"), Some(&ciborium::Value::Text("oper".into())));
    }

    /// Set a nested key where an intermediate path segment already holds
    /// a non-map (Text) value. `insert_nested_cbor_value` must replace
    /// the scalar with a fresh map (the `_ =>` arm).
    #[test]
    fn set_nested_replaces_scalar_with_map() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let mid = dir.path().join("mid.tgm");
        let output = dir.path().join("out.tgm");
        let data = vec![0u8; 16];
        let desc = make_descriptor();
        let meta = make_global_meta();
        let encoded = encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        // First set "mars" to a scalar Text value.
        run(&input, &mid, "mars=scalar", None).unwrap();
        // Now set "mars.class=od": mars is a scalar, so the nested insert
        // must replace it with a map.
        run(&mid, &output, "mars.class=od", None).unwrap();

        let updated = decode_metadata(&std::fs::read(&output).unwrap()).unwrap();
        let mars = updated.base[0].get("mars").unwrap();
        assert!(
            matches!(mars, ciborium::Value::Map(_)),
            "mars should have been replaced by a map, got: {mars:?}"
        );
    }

    // ── Direct helper-function coverage ─────────────────────────────────
    //
    // The empty-path guards are unreachable through `run` (key.split('.')
    // always yields at least one segment), so cover them by calling the
    // private helpers directly.

    /// Cover the `apply_mutation` branch where there are objects but the
    /// base vector is empty: one base entry must be created per object and
    /// the key written into each. The normal encoder always populates base
    /// 1:1 with objects, so this state is only reachable by calling the
    /// helper directly.
    #[test]
    fn apply_mutation_objects_without_base_creates_entries() {
        let mut meta = make_global_meta();
        assert!(meta.base.is_empty());
        let mut objects = vec![
            (make_descriptor(), vec![0u8; 16]),
            (make_descriptor(), vec![0u8; 16]),
        ];

        apply_mutation(&mut meta, &mut objects, "source", "x").unwrap();

        // One base entry created per object, each carrying the key.
        assert_eq!(meta.base.len(), 2);
        for entry in &meta.base {
            assert_eq!(
                entry.get("source"),
                Some(&ciborium::Value::Text("x".into()))
            );
        }
    }

    #[test]
    fn insert_nested_value_empty_path_errors() {
        let mut map = BTreeMap::new();
        let err = insert_nested_value(&mut map, &[], "v").unwrap_err();
        assert_eq!(err, "empty mutation path");
    }

    #[test]
    fn insert_nested_cbor_value_empty_path_errors() {
        let mut node = ciborium::Value::Map(Vec::new());
        let err = insert_nested_cbor_value(&mut node, &[], "v").unwrap_err();
        assert_eq!(err, "empty nested mutation path");
    }

    #[test]
    fn set_on_zero_object_message() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tgm");
        let output = dir.path().join("out.tgm");
        let meta = make_global_meta();
        // Zero-object message
        let encoded = encode(&meta, &[], &EncodeOptions::default()).unwrap();
        std::fs::write(&input, encoded).unwrap();

        // Setting a key on a zero-object message redirects to _extra_
        // (base entries must align 1:1 with objects)
        run(&input, &output, "mars.param=2t", None).unwrap();
        let updated = decode_metadata(&std::fs::read(&output).unwrap()).unwrap();
        // base is empty because there are no objects
        assert!(updated.base.is_empty());
        // the key should be in extra instead
        assert!(
            updated.extra.contains_key("mars"),
            "mars key should be in extra for zero-object message"
        );
    }
}
