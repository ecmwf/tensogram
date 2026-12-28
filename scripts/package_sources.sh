#!/usr/bin/env bash
# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

# Lay out the Rust sources as users of crates.io get them: the workspace
# manifest and lock file, and of every crate only the files that `cargo package`
# puts into its package. A build there fails when a crate needs a file that its
# package does not hold.
#
#   scripts/package_sources.sh DIR
#
# DIR must not exist. The crates keep their places, so that they find each other
# by path, also before their version is published.

set -euo pipefail

if [ $# -ne 1 ]; then
	echo "usage: $0 DIR (a folder that does not exist yet)" >&2
	exit 2
fi
case $1 in
/*) destination=$1 ;;
*) destination=$PWD/$1 ;;
esac
cd "$(dirname "$0")/.."
mkdir -p "$(dirname "$destination")"
mkdir "$destination"

cp Cargo.toml Cargo.lock rust-toolchain.toml "$destination/"
for manifest in rust/*/Cargo.toml examples/rust/Cargo.toml; do
	crate=${manifest%/Cargo.toml}
	files=$(cargo package --manifest-path "$manifest" --list --allow-dirty)
	while IFS= read -r file; do
		case $file in
		# Written by `cargo package` itself.
		.cargo_vcs_info.json | Cargo.toml.orig) continue ;;
		# Also written by it, but for the crates that have their own.
		Cargo.lock) [ -e "$crate/$file" ] || continue ;;
		esac
		mkdir -p "$destination/$crate/$(dirname "$file")"
		cp "$crate/$file" "$destination/$crate/$file"
	done <<<"$files"
	# A crate with a lock file of its own is built on its own: make it its own
	# root, as it is from crates.io, also when DIR lies inside a workspace.
	if [ -e "$crate/Cargo.lock" ]; then
		printf '\n[workspace]\n' >>"$destination/$crate/Cargo.toml"
	fi
done
