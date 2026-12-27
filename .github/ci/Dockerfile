# ────────────────────────────────────────────────────────────────
# tensogram CI image
#
# Pre-bakes Rust toolchain, wasm-pack, Node.js, and system libs.
# Python is installed at CI runtime by uv.
#
# x86_64 only.  Any change here (or to rust-toolchain.toml) needs a
# higher number in .github/ci/VERSION.
#
#   docker build -t tensogram-ci:test .github/ci/
# ────────────────────────────────────────────────────────────────

# ── Pinned versions (edit here to bump) ─────────────────────────
# rust-toolchain.toml is the source of truth for the Rust version: the
# image workflow passes it in, and fails if this default differs.
ARG RUST_VERSION=1.100.1
ARG UV_VERSION=0.13.15
# Each SHA-256 belongs to the version above it: change them together.
ARG SCCACHE_VERSION=0.10.0
ARG SCCACHE_SHA256=1fbb35e135660d04a2d5e42b59c7874d39b3deb17de56330b25b713ec59f849b

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM ubuntu:24.04 AS builder

ARG RUST_VERSION
ARG RUSTUP_VERSION=1.29.4
ARG RUSTUP_INIT_SHA256=dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13
ARG WASM_PACK_VERSION=0.14.0

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH

RUN set -eux \
 && if [ -z "${RUST_VERSION}" ]; then echo "error: the RUST_VERSION build argument is empty" >&2; exit 1; fi \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential pkg-config curl ca-certificates \
 && curl --proto '=https' --tlsv1.2 -fsSL -o /tmp/rustup-init \
      "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init" \
 && echo "${RUSTUP_INIT_SHA256}  /tmp/rustup-init" | sha256sum -c - \
 && chmod +x /tmp/rustup-init \
 && /tmp/rustup-init -y --default-toolchain "${RUST_VERSION}" \
      --profile minimal -c clippy -c rustfmt \
 && rustup target add wasm32-unknown-unknown \
 && cargo install wasm-pack --version "${WASM_PACK_VERSION}" --locked \
 && rm -rf "${CARGO_HOME}"/registry "${CARGO_HOME}"/git /tmp/* \
           "${RUSTUP_HOME}"/toolchains/*/share/doc \
           "${RUSTUP_HOME}"/toolchains/*/share/man

# ── Final image ─────────────────────────────────────────────────
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    LIBCLANG_PATH=/usr/lib/x86_64-linux-gnu \
    PATH=/usr/local/cargo/bin:$PATH

# ── System packages ─────────────────────────────────────────────
# Ubuntu 24.04 ships cmake 3.28 and LLVM 18 — zero PPAs needed.
# The upgrade takes the security updates that the base image does not have yet.
# Only the strip step may fail (it skips linker scripts among lib*.so*).
RUN set -eux \
 && apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && apt-get install -y --no-install-recommends \
      build-essential pkg-config git curl ca-certificates \
      cmake \
      libclang1-18 libclang-common-18-dev \
 && rm -f /usr/lib/x86_64-linux-gnu/libicu*.a \
         /usr/lib/x86_64-linux-gnu/libssl.a \
         /usr/lib/x86_64-linux-gnu/libcrypto.a \
         /usr/lib/x86_64-linux-gnu/libxml2.a \
         /usr/lib/x86_64-linux-gnu/libcurl*.a \
 && rm -rf /usr/lib/llvm-18/include \
 && { strip --strip-unneeded /usr/lib/x86_64-linux-gnu/lib*.so* 2>/dev/null || true; } \
 && apt-get clean \
 && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/* \
           /usr/share/doc /usr/share/man /usr/share/info \
           /usr/share/lintian /usr/share/cmake-3.28/Help

# ── Rust toolchain + wasm-pack (from builder) ──────────────────
COPY --from=builder /usr/local/rustup /usr/local/rustup
COPY --from=builder /usr/local/cargo  /usr/local/cargo

# ── uv (Python installed at CI runtime) ────────────────────────
COPY --from=uv /uv /uvx /usr/local/bin/

# ── sccache (S3-backed compilation cache) ──────────────────────
ARG SCCACHE_VERSION
ARG SCCACHE_SHA256
RUN set -eux \
 && curl --proto '=https' --tlsv1.2 -fsSL -o /tmp/sccache.tar.gz \
      "https://github.com/mozilla/sccache/releases/download/v${SCCACHE_VERSION}/sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl.tar.gz" \
 && echo "${SCCACHE_SHA256}  /tmp/sccache.tar.gz" | sha256sum -c - \
 && tar xzf /tmp/sccache.tar.gz --strip-components=1 -C /usr/local/bin \
      "sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl/sccache" \
 && rm /tmp/sccache.tar.gz

# ── Node.js (full distribution — node, npm, npx) ───────────────
# The npm that Node.js brings carries packages with known security problems,
# so a newer release replaces it.  npm's own copy of tar is then moved to a
# newer patch release of the same line, which npm does not bundle yet: drop
# that step once an npm release brings this tar or a newer one.
ARG NODE_VERSION=22.24.0
ARG NODE_SHA256=d97f6cf3dcda8aac8401ffc168b0e6b6debb387a10816752e40e4bc88de33fa2
ARG NPM_VERSION=11.21.3
ARG NPM_SHA256=ee5fc68e724c4bdba38db9d96d9c661d4e736e4be7001ae44d2fbbaa52159514
ARG NPM_TAR_VERSION=7.5.24
ARG NPM_TAR_SHA256=c6720e7bb10839d1bc01261741b12ec0e5f46d16f15f5e5691ce6bae561d85f6
RUN set -eux \
 && curl --proto '=https' --tlsv1.2 -fsSL -o /tmp/node.tar.xz \
      "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.xz" \
 && echo "${NODE_SHA256}  /tmp/node.tar.xz" | sha256sum -c - \
 && tar xJf /tmp/node.tar.xz --strip-components=1 -C /usr/local \
 && curl --proto '=https' --tlsv1.2 -fsSL -o /tmp/npm.tgz \
      "https://registry.npmjs.org/npm/-/npm-${NPM_VERSION}.tgz" \
 && echo "${NPM_SHA256}  /tmp/npm.tgz" | sha256sum -c - \
 && curl --proto '=https' --tlsv1.2 -fsSL -o /tmp/npm-tar.tgz \
      "https://registry.npmjs.org/tar/-/tar-${NPM_TAR_VERSION}.tgz" \
 && echo "${NPM_TAR_SHA256}  /tmp/npm-tar.tgz" | sha256sum -c - \
 && npm_dir=/usr/local/lib/node_modules/npm \
 && rm -rf "${npm_dir}" \
 && mkdir "${npm_dir}" \
 && tar xzf /tmp/npm.tgz --no-same-owner --strip-components=1 -C "${npm_dir}" \
 && rm -rf "${npm_dir}/node_modules/tar" \
 && mkdir "${npm_dir}/node_modules/tar" \
 && tar xzf /tmp/npm-tar.tgz --no-same-owner --strip-components=1 -C "${npm_dir}/node_modules/tar" \
 && rm -rf /tmp/node.tar.xz /tmp/npm.tgz /tmp/npm-tar.tgz \
           /usr/local/share/doc /usr/local/share/man /usr/local/share/systemtap

# ── Smoke test ──────────────────────────────────────────────────
ARG RUST_VERSION
RUN set -eux \
 && rustc --version | grep -F "rustc ${RUST_VERSION} " \
 && cargo --version \
 && cargo clippy --version \
 && cargo fmt --version \
 && rustup target list --installed | grep -x wasm32-unknown-unknown \
 && cmake --version \
 && wasm-pack --version \
 && uv --version \
 && sccache --version \
 && node --version \
 && npm --version | grep -xF "${NPM_VERSION}" \
 && npx --version

WORKDIR /workspace
