/**
 * Identities for field and coordinate arrays, for caches of what is drawn
 * from them. Two arrays with the same identity hold the same values.
 */

const identities = new WeakMap<Float32Array, string>();
let numbered = 0;

/**
 * Record what an array was decoded from. A field that is decoded again, into a
 * new array, then keeps its identity.
 */
export function setArraySource(array: Float32Array, source: string): void {
  identities.set(array, source);
}

/** The array's source if one was recorded, else a number of its own. */
export function arrayIdentity(array: Float32Array): string {
  let identity = identities.get(array);
  if (identity === undefined) {
    identity = `array ${++numbered}`;
    identities.set(array, identity);
  }
  return identity;
}
