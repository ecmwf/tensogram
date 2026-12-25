# syntax=docker/dockerfile:1
# Build context must be the repo root:
#   podman build -f tensoscope/Dockerfile -t tensoscope:latest .
# Or from within tensoscope/:
#   podman build -f Dockerfile -t tensoscope:latest ..

# Both base images are pinned to a version and a digest.  Dependabot proposes
# the updates (.github/dependabot.yml).

# ── Stage 1: build frontend ──────────────────────────────────────────────────
FROM node:26.15.0-alpine3.24@sha256:5ad993aa6dbdfde1ee44f2e9d3cfba127e9985815965d4269b7ade77b54a8392 AS builder

WORKDIR /workspace

# Copy only the pre-built @ecmwf.int/tensogram artifacts (not the whole tree —
# tensoscope/node_modules/@ecmwf.int/tensogram is a symlink back to typescript/ which
# causes a cycle if we copy the directory recursively).
COPY typescript/package.json typescript/package.json
COPY typescript/dist/ typescript/dist/
COPY typescript/wasm/ typescript/wasm/

# Copy only package files first for layer caching
COPY tensoscope/package.json tensoscope/package-lock.json tensoscope/

WORKDIR /workspace/tensoscope
RUN npm ci

# Copy the rest of the frontend source and the canonical version file
COPY VERSION /workspace/VERSION
COPY tensoscope/ .

# Replace the host symlink with the real pre-built package
RUN rm -rf node_modules/@ecmwf.int/tensogram && \
    mkdir -p node_modules/@ecmwf.int/tensogram && \
    cp /workspace/typescript/package.json node_modules/@ecmwf.int/tensogram/ && \
    cp -r /workspace/typescript/dist node_modules/@ecmwf.int/tensogram/ && \
    cp -r /workspace/typescript/wasm node_modules/@ecmwf.int/tensogram/

RUN npm run build

# ── Stage 2: serve with nginx ─────────────────────────────────────────────────
FROM nginx:1.30.9-alpine3.24@sha256:83cc137be6094da4a311e2882a048eb15d463ff06250f4c05dd611d27468bdce

# The pinned base image lags behind Alpine's security updates.
RUN apk upgrade --no-cache

# Replace the default nginx.conf — routes all temp dirs to /tmp so the
# container works rootless (podman, non-root Docker, Kubernetes)
COPY tensoscope/docker/nginx.conf /etc/nginx/nginx.conf

# Keep server-block templates outside /etc/nginx/templates/ so nginx's own
# 20-envsubst-on-templates.sh does not try to process them
COPY tensoscope/docker/nginx.conf.template /etc/tensogram/nginx.conf.template
COPY tensoscope/docker/nginx.root.template /etc/tensogram/nginx.root.template

# Entrypoint writes the final server-block to /tmp/nginx/conf.d/ at runtime
COPY tensoscope/docker/entrypoint.sh /docker-entrypoint.d/40-base-path.sh
RUN chmod +x /docker-entrypoint.d/40-base-path.sh

# Static assets from the build stage
COPY --from=builder /workspace/tensoscope/dist/ /usr/share/nginx/html

# The WebAssembly among them holds third-party crates.
COPY THIRD_PARTY_LICENSES /usr/share/doc/tensogram/

EXPOSE 8000
