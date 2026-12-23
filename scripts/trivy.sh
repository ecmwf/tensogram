#!/usr/bin/env bash
# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.
#
# Run the pinned Trivy: scripts/trivy.sh ARGS...
#
# The official release archive is downloaded once and checked against the
# SHA-256 below. Only a program from a verified archive is kept, in
# $TENSOGRAM_TRIVY_DIR (default: $XDG_CACHE_HOME/tensogram/trivy, or
# ~/.cache/tensogram/trivy).
set -euo pipefail

TRIVY_VERSION=0.77.0

die() {
	echo "trivy.sh: error: $*" >&2
	exit 1
}

# Each SHA-256 belongs to the version above: change them together. The release
# lists them in trivy_<version>_checksums.txt.
platform="$(uname -s) $(uname -m)"
case "$platform" in
"Linux x86_64")
	asset=Linux-64bit
	sha256=c9504e6ff8184b91e8e7266c84ad8538f76347f1e5488e07cb083855883cd9a6
	;;
"Linux aarch64" | "Linux arm64")
	asset=Linux-ARM64
	sha256=fd74c0251b136a68532f1cdbe38c3a52c2da1b4f11b0b81f643babfbc36ca595
	;;
"Darwin arm64")
	asset=macOS-ARM64
	sha256=83a0ed9b360e31c07b9bdfed3dadea01136f83fbe3b7f6f57112b2aa033783c5
	;;
"Darwin x86_64")
	asset=macOS-64bit
	sha256=80418b41b3371b2013a28d438f6051e0d430ba6619a71efb4bcb423b367fdfd7
	;;
*)
	die "no Trivy release is pinned for this platform: $platform"
	;;
esac

if [[ -n "${TENSOGRAM_TRIVY_DIR:-}" ]]; then
	cache=$TENSOGRAM_TRIVY_DIR
elif [[ "${XDG_CACHE_HOME:-}" == /* ]]; then
	cache=$XDG_CACHE_HOME/tensogram/trivy
else
	cache=${HOME:?}/.cache/tensogram/trivy
fi
folder=$cache/$TRIVY_VERSION/$asset
program=$folder/trivy

sha256_of() {
	if command -v sha256sum >/dev/null; then
		sha256sum "$1" | cut -d ' ' -f 1
	elif command -v shasum >/dev/null; then
		shasum -a 256 "$1" | cut -d ' ' -f 1
	else
		die "neither sha256sum nor shasum is installed"
	fi
}

if [[ ! -x "$program" ]]; then
	url=https://github.com/aquasecurity/trivy/releases/download/v$TRIVY_VERSION/trivy_${TRIVY_VERSION}_$asset.tar.gz
	mkdir -p "$folder"
	# Everything is prepared aside, and the program is moved into place in one
	# step: an interrupted run leaves nothing that a later run would use.
	work=$(mktemp -d "$folder/download.XXXXXX")
	trap 'rm -rf "$work"' EXIT
	echo "trivy.sh: downloading $url" >&2
	curl --proto '=https' --tlsv1.2 -fsSL --retry 3 -o "$work/trivy.tar.gz" "$url" ||
		die "download failed: $url"
	actual=$(sha256_of "$work/trivy.tar.gz")
	[[ "$actual" == "$sha256" ]] ||
		die "checksum mismatch for $url: expected $sha256, got $actual"
	tar -xzf "$work/trivy.tar.gz" -C "$work" trivy || die "cannot unpack $url"
	chmod +x "$work/trivy"
	mv -f "$work/trivy" "$program"
	rm -rf "$work"
	trap - EXIT
fi

exec "$program" "$@"
