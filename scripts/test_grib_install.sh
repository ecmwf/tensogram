#!/usr/bin/env bash
# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

# Install the command line program and the Python wheel with GRIB support, take
# their build folder away, and use them: each must work with the ecCodes that
# was built for it.
#
#   scripts/test_grib_install.sh WORKDIR
#
# WORKDIR must not exist; it is left behind. Needs what a GRIB build needs, and
# uv.

set -euo pipefail

if [ $# -ne 1 ] || [ -e "$1" ]; then
	echo "usage: $0 WORKDIR (a folder that does not exist yet)" >&2
	exit 2
fi
cd "$(dirname "$0")/.."
mkdir -p "$1"
work=$(cd "$1" && pwd -P)
export CARGO_TARGET_DIR="$work/build"
testdata=$PWD/rust/tensogram-grib/testdata

# The command line program, installed and then moved.
CARGO_INSTALL_ROOT="$work/root" cargo install --path rust/tensogram-cli --features grib --locked

# The Python wheel, with the libraries inside it.
uv venv "$work/venv" --python 3.13
# shellcheck disable=SC1091
. "$work/venv/bin/activate"
uv pip install "maturin[patchelf]>=1.13,<2.0" numpy pytest eccodes
(cd python/bindings && CARGO_INSTALL_ROOT="$work/wheel-libs" \
	maturin build --release --features grib --auditwheel repair --out "$work/wheels")
uv pip install "$work"/wheels/*.whl

mv "$work/root" "$work/moved"
rm -rf "$work/build" "$work/wheel-libs"

program=$work/moved/bin/tensogram
"$program" doctor

# Every library of ecCodes that the program loads must be its own.
case "$(uname)" in
Darwin) loaded=$(DYLD_PRINT_LIBRARIES=1 "$program" --version 2>&1) ;;
*) loaded=$(ldd "$program") ;;
esac
libraries=$(grep -E 'lib(eccodes|eckit|aec)' <<<"$loaded")
echo "$libraries"
if grep -vF "$work/moved/" <<<"$libraries"; then
	echo "the program loads a library that is not its own" >&2
	exit 1
fi

# The fixture holds the values 0 to 495; read from a file and from a pipe.
"$program" convert-grib "$testdata/small.grib2" -o "$work/file.tgm"
cat "$testdata/small.grib2" | "$program" convert-grib - -o "$work/dash.tgm"
cat "$testdata/small.grib2" | "$program" convert-grib /dev/stdin -o "$work/stdin.tgm"
for name in file dash stdin; do
	python -I -c 'import struct, sys
assert struct.pack("<496d", *range(496)) in open(sys.argv[1], "rb").read(), sys.argv[1]' \
		"$work/$name.tgm"
done

# CCSDS of ECMWF open data and szip in one program.
cat "$testdata/2t.grib2" "$testdata/q_150.grib2" |
	"$program" convert-grib - --encoding simple_packing --compression szip -o "$work/szip.tgm"
"$program" validate --full "$work/szip.tgm"

python -m pytest python/tests/test_grib_with_eccodes.py -v -p no:cacheprovider
echo "the installed program and wheel work without their build folder"
