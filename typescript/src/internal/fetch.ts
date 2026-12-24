// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

/**
 * The one place this package takes a `fetch` from.
 *
 * `@internal` — not re-exported from `index.ts`.
 */

/**
 * The `fetch` to call: `custom` when given, else the runtime's own.
 * `undefined` when there is none.
 *
 * The returned function calls it without a receiver, however it is itself
 * called.  A browser's `fetch` throws `TypeError: Illegal invocation` when it
 * is called as a method of another object; Node's does not.
 */
export function resolveFetch(
  custom?: typeof globalThis.fetch,
): typeof globalThis.fetch | undefined {
  const fetchImpl = custom ?? globalThis.fetch;
  if (typeof fetchImpl !== 'function') return undefined;
  return (input, init) => fetchImpl(input, init);
}
