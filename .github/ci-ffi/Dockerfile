# ────────────────────────────────────────────────────────────────
# tensogram FFI publish image
#
# AlmaLinux 8 ships glibc 2.28 — the same ABI floor the manylinux_2_28
# image guarantees — at ~80 MB instead of ~1.5 GB.  The manylinux image
# adds Python interpreters + PyPy + a manylinux-audited build-tool
# stack none of which a pure Rust C-API .so consumes; libtensogram
# only links against glibc / libstdc++ / libgcc.  The
# manylinux_2_28 ABI contract reduces here to "glibc <= 2.28", which
# AlmaLinux 8 satisfies natively.  Python wheel auditwheel runs
# against publish-pypi.yml's own image, not this one.
#
# Pre-bakes everything publish-ffi.yml's Linux leg used to install on
# every run:
#
#   - Rust toolchain pinned by rust-toolchain.toml (same as
#     .github/ci/), with the components that file lists, so rustup
#     downloads nothing inside a checkout
#   - cargo-c with --features vendored-openssl (~4 min cold install
#     compiling openssl + ~50 transitive crates), so the publish job
#     no longer rebuilds it on every tag push
#   - sccache (S3-backed, same bucket as .github/ci/), so the actual
#     `cargo cinstall -p tensogram-ffi` step is incrementally cached
#     across runs
#   - clang-libs + clang-resource-filesystem — needed for bindgen-driven
#     *-sys crates.  `clang-libs` ships the runtime libclang.so that bindgen
#     dlopens; `clang-resource-filesystem` ships clang's standard C
#     headers (stddef.h, stdarg.h, ...) which bindgen needs at parse
#     time when libclang traverses `#include <stddef.h>` in headers
#     like zstd.h.  The resource dir is `/usr/lib/clang/<major>/`, and
#     <major> moves when AlmaLinux moves its LLVM module; libclang's
#     resource-dir auto-discovery (compile-time-baked-in path + relative-
#     path-from-libclang.so heuristic) doesn't find it on this packaging.
#     Two belt-and-suspenders fixes below:
#     (a) symlink /usr/lib64/clang -> /usr/lib/clang so the relative-
#         path heuristic resolves;
#     (b) symlink /usr/lib/clang/current to the installed version, and
#         point ENV BINDGEN_EXTRA_CLANG_ARGS at its include/, so that
#         bindgen's libclang invocation has the path explicitly
#         regardless of discovery.  The build fails unless exactly one
#         version is installed and it has stddef.h.
#     `clang-devel` would also drag in the full Clang dev environment
#     (~250 MB) we never use.
#   - gcc + gcc-c++ + make + cmake + pkg-config: cargo cinstall's
#     transitive C/C++ compilation (zstd-sys, blosc2-rs-sys, libaec-sys
#     for szip, sz3-sys, final cdylib link).
#     Provided implicitly by manylinux; on AlmaLinux they are explicit
#     dnf installs.  cmake covers libaec/blosc2/sz3; gcc-c++ covers
#     anything pulling in C++ (libaec, sz3, blosc2 internals).
#   - which: AlmaLinux 8 base ships without /usr/bin/which; some
#     autoconf-style configure scripts in transitive C deps shell out
#     to it.  ~80 KB defensive insurance.
#
# Perl is not in the image.  Compiling cargo-c's vendored openssl needs it,
# so it is installed for that step only and removed in the same layer.  A
# publish job that came to compile openssl itself would need it added back.
#
# x86_64 only.  Any change here (or to rust-toolchain.toml) needs a
# higher number in .github/ci-ffi/VERSION.
#
#   docker build -t tensogram-ci-ffi:test .github/ci-ffi/
# ────────────────────────────────────────────────────────────────

ARG BASE=almalinux:8
FROM ${BASE}

# rust-toolchain.toml is the source of truth for the Rust version: the
# image workflow passes it in, and fails if this default differs.
ARG RUST_VERSION=1.100.1
ARG CARGO_C_VERSION=0.10.21
# Each SHA-256 belongs to the version above it: change them together.
ARG RUSTUP_VERSION=1.29.4
ARG RUSTUP_INIT_SHA256=dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13
ARG SCCACHE_VERSION=0.10.0
ARG SCCACHE_SHA256=1fbb35e135660d04a2d5e42b59c7874d39b3deb17de56330b25b713ec59f849b

ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH \
    BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/clang/current/include"

# The upgrade takes the security updates that the base image does not have yet.
# It stays within AlmaLinux 8, and so within glibc 2.28.
RUN set -eux \
 && dnf upgrade -y --setopt=install_weak_deps=False \
 && dnf install -y --setopt=install_weak_deps=False \
      gcc gcc-c++ make cmake pkg-config which \
      curl ca-certificates tar gzip \
      clang-libs clang-resource-filesystem \
 && dnf clean all \
 && rm -rf /var/cache/dnf \
 && ln -sfn /usr/lib/clang /usr/lib64/clang \
 && set -- /usr/lib/clang/[0-9]*/include \
 && test "$#" -eq 1 && test -f "$1/stddef.h" \
 && ln -sfn "${1%/include}" /usr/lib/clang/current

RUN set -eux \
 && if [ -z "${RUST_VERSION}" ]; then echo "error: the RUST_VERSION build argument is empty" >&2; exit 1; fi \
 && curl --proto '=https' --tlsv1.2 -fsSL -o /tmp/rustup-init \
      "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init" \
 && echo "${RUSTUP_INIT_SHA256}  /tmp/rustup-init" | sha256sum -c - \
 && chmod +x /tmp/rustup-init \
 && /tmp/rustup-init -y --default-toolchain "${RUST_VERSION}" \
      --profile minimal -c clippy -c rustfmt \
 && rm /tmp/rustup-init \
 && rustup target add x86_64-unknown-linux-gnu \
 && rm -rf "${RUSTUP_HOME}"/toolchains/*/share/doc \
           "${RUSTUP_HOME}"/toolchains/*/share/man

RUN set -eux \
 && dnf install -y --setopt=install_weak_deps=False perl-core \
 && cargo install cargo-c --version "${CARGO_C_VERSION}" --locked --features vendored-openssl \
 && strip "${CARGO_HOME}"/bin/cargo-cbuild \
          "${CARGO_HOME}"/bin/cargo-capi \
          "${CARGO_HOME}"/bin/cargo-cinstall \
 && dnf remove -y perl-interpreter perl-libs \
 && dnf clean all \
 && rm -rf /var/cache/dnf "${CARGO_HOME}"/registry "${CARGO_HOME}"/git /tmp/*

RUN set -eux \
 && curl --proto '=https' --tlsv1.2 -fsSL -o /tmp/sccache.tar.gz \
      "https://github.com/mozilla/sccache/releases/download/v${SCCACHE_VERSION}/sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl.tar.gz" \
 && echo "${SCCACHE_SHA256}  /tmp/sccache.tar.gz" | sha256sum -c - \
 && tar xzf /tmp/sccache.tar.gz --strip-components=1 -C /usr/local/bin \
      "sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl/sccache" \
 && rm /tmp/sccache.tar.gz

RUN set -eux \
 && rustc --version | grep -F "rustc ${RUST_VERSION} " \
 && cargo --version \
 && cargo clippy --version \
 && cargo fmt --version \
 && cargo cbuild --help >/dev/null \
 && sccache --version \
 && ldd --version | head -1

WORKDIR /workspace
