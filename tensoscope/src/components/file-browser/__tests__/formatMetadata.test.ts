// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * Metadata integers beyond the JS safe range decode as `bigint`, which plain
 * `JSON.stringify` refuses.  The metadata panel and the field search must
 * still show and match their exact digits.
 */

import { describe, expect, it } from 'vitest';
import { formatMetadata } from '../formatMetadata';

describe('formatMetadata', () => {
  it('writes a large integer as a JSON number with every digit', () => {
    const metadata = {
      mars: { id: 18446744073709551615n, levels: [-9223372036854775808n, 850] },
    };
    expect(formatMetadata(metadata, 2)).toBe(
      [
        '{',
        '  "mars": {',
        '    "id": 18446744073709551615,',
        '    "levels": [',
        '      -9223372036854775808,',
        '      850',
        '    ]',
        '  }',
        '}',
      ].join('\n'),
    );
  });

  it('matches JSON.stringify when there is no large integer', () => {
    const metadata = { name: '2t', note: 'bigint:5', values: [1, 2.5, null, true] };
    expect(formatMetadata(metadata, 2)).toBe(JSON.stringify(metadata, null, 2));
    expect(formatMetadata(metadata)).toBe(JSON.stringify(metadata));
  });
});
