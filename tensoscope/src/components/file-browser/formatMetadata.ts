// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * `JSON.stringify` for decoded metadata, which may hold `bigint` integers
 * (those beyond the JS safe range).  They are written as JSON numbers with
 * every digit.
 */
export function formatMetadata(metadata: unknown, indent?: number): string {
  // JSON.stringify cannot emit a bigint, so each one goes out as a tagged
  // string that is unquoted afterwards.  The random tag keeps text in the
  // metadata from being mistaken for one.
  const tag = `bigint-${Math.random().toString(36).slice(2)}:`;
  const json = JSON.stringify(
    metadata,
    (_key, value: unknown) => (typeof value === 'bigint' ? `${tag}${value}` : value),
    indent,
  );
  return json.replace(new RegExp(`"${tag}(-?\\d+)"`, 'g'), '$1');
}
