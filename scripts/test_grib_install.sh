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
# was built for it. None of their files may make the loader look into the build
# folder or a temporary folder. The program is built from the sources as its
# package on crates.io holds them (scripts/package_sources.sh).
#
#   scripts/test_grib_install.sh WORKDIR
#
# WORKDIR must not exist; it is left behind. Needs what a GRIB build needs, and
# uv.

set -euo pipefail

if [ $# -ne 1 ]; then
	echo "usage: $0 WORKDIR (a folder that does not exist yet)" >&2
	exit 2
fi
# An absolute path before the folder changes, and a folder that only this run
# creates: what is removed below was never there before.
case $1 in
/*) work=$1 ;;
*) work=$PWD/$1 ;;
esac
cd "$(dirname "$0")/.."
mkdir -p "$(dirname "$work")"
mkdir "$work"
work=$(cd "$work" && pwd -P)
version=$(tr -d '[:space:]' <VERSION)
export CARGO_TARGET_DIR="$work/build"
testdata=$PWD/rust/tensogram-grib/testdata

# The command line program, built from the packaged sources, installed and then
# moved.
scripts/package_sources.sh "$work/packaged"
CARGO_INSTALL_ROOT="$work/root" cargo install --path "$work/packaged/rust/tensogram-cli" \
	--features grib --locked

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

# The search paths of a program or a library, one for each line.
search_paths() {
	case "$(uname)" in
	Darwin) otool -l "$1" | awk '$1 == "cmd" { rpath = $2 == "LC_RPATH" }
		rpath && $1 == "path" { sub(/^ *path /, ""); sub(/ \(offset [0-9]+\)$/, ""); print }' ;;
	*) readelf -d "$1" | sed -n 's/.*(R[UN]*PATH).*\[\(.*\)\]$/\1/p' | tr ':' '\n' ;;
	esac
}

# Fail when a file has a search path into the work folder, where the build
# folder is, or into a temporary folder, or one that starts at the current
# folder. $1 is the one folder that is allowed anyway: where the program was
# installed.
check_search_paths() {
	local installed=$1 file entries entry
	shift
	for file in "$@"; do
		entries=$(search_paths "$file")
		[ -n "$entries" ] || continue
		while IFS= read -r entry; do
			case $entry in
			"$installed" | '$ORIGIN' | '$ORIGIN/'* | @loader_path* | @executable_path*) continue ;;
			"$work"/* | /tmp/* | /private/tmp/* | /var/tmp/* | /var/folders/* | /private/var/folders/*) ;;
			"${TMPDIR:-/tmp}"/*) ;;
			/*) continue ;;
			esac
			echo "$file looks for libraries in '$entry'" >&2
			exit 1
		done <<<"$entries"
	done
}

program=$work/moved/bin/tensogram
libraries_of_program=()
while IFS= read -r file; do
	libraries_of_program+=("$file")
done < <(find "$work/moved/lib/tensogram-cli" -type f)
check_search_paths "$work/root/lib/tensogram-cli/$version" "$program" "${libraries_of_program[@]}"
# The check reads what it should: the program looks beside itself, in the folder
# of its version.
search_paths "$program" | grep -xF -e "\$ORIGIN/../lib/tensogram-cli/$version" \
	-e "@executable_path/../lib/tensogram-cli/$version"

# The libraries that a Mach-O file loads by way of its search paths. Only for
# these does macOS use the search paths.
loaded_by_search_path() {
	otool -l "$1" | awk '$1 == "cmd" { load = $2 ~ /^LC_(LOAD|LOAD_WEAK|REEXPORT|LAZY_LOAD)_DYLIB$/ }
		load && $1 == "name" && $2 ~ /^@rpath\// { print $2 }'
}

# The module of the wheel and its libraries look nowhere outside the wheel. On
# macOS maturin leaves the search path of the build in the module, but names
# each library by its place in the wheel, so that nothing is searched for.
packages=$(python -c 'import os, tensogram; print(os.path.dirname(os.path.dirname(tensogram.__file__)))')
files_of_wheel=0
while IFS= read -r file; do
	files_of_wheel=$((files_of_wheel + 1))
	case "$(uname)" in
	Darwin) entries=$(loaded_by_search_path "$file") ;;
	*) entries=$(search_paths "$file") ;;
	esac
	if grep -vE '^$|^\$ORIGIN$|^\$ORIGIN/\.\./tensogram\.libs$|^@loader_path' <<<"$entries"; then
		echo "$file looks for libraries outside the wheel" >&2
		exit 1
	fi
done < <(find "$packages"/tensogram* -type f \( -name '*.so*' -o -name '*.dylib' \))
# The module, and at least ecCodes beside it.
[ "$files_of_wheel" -ge 2 ]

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
