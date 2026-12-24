// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * Example 22 — Simple packing (TypeScript)
 *
 * `simple_packing` stores float32 or float64 values as N-bit integers, with a
 * bounded error.  The object decodes to the type it was encoded from, and the
 * parameters of float32 values are those of the same values as float64.
 *
 * Run:
 *   cd typescript && npm run build
 *   cd ../examples/typescript
 *   npm install
 *   npx tsx 22_simple_packing.ts
 */

import {
  decode,
  encode,
  init,
  simplePackingComputeParams,
  type DataObjectDescriptor,
} from '@ecmwf.int/tensogram';

const N = 1000;

function descriptor(dtype: 'float32' | 'float64'): DataObjectDescriptor {
  return {
    type: 'ntensor',
    ndim: 1,
    shape: [N],
    strides: [1],
    dtype,
    byte_order: 'little',
    encoding: 'simple_packing',
    filter: 'none',
    compression: 'none',
    // Only the width is needed: the encoder computes the other parameters.
    sp_bits_per_value: 16,
  };
}

function roundTrip(values: Float32Array | Float64Array): void {
  const dtype = values instanceof Float32Array ? 'float32' : 'float64';
  const params = simplePackingComputeParams(values, 16);
  const message = encode({}, [{ descriptor: descriptor(dtype), data: values }]);

  const decoded = decode(message);
  try {
    const object = decoded.objects[0];
    const out = object.data() as Float32Array | Float64Array;
    let maxError = 0;
    for (let i = 0; i < values.length; i++) {
      maxError = Math.max(maxError, Math.abs(out[i] - values[i]));
    }
    console.log(
      `${object.descriptor.dtype}: ${out.constructor.name}, ` +
        `${values.byteLength} bytes raw, ${message.byteLength} bytes encoded, ` +
        `reference ${params.sp_reference_value.toFixed(3)}, max error ${maxError.toFixed(6)}`,
    );
    if (out.constructor !== values.constructor || maxError > 0.01) {
      throw new Error(`${dtype} round trip failed`);
    }
  } finally {
    decoded.close();
  }
}

async function main(): Promise<void> {
  await init();

  const temperatures = new Float64Array(N);
  for (let i = 0; i < N; i++) temperatures[i] = 249.15 + i * 0.1;

  roundTrip(temperatures);
  roundTrip(Float32Array.from(temperatures));
}

main().catch((err: unknown) => {
  console.error(err);
  process.exit(1);
});
