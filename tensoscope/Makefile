# Configurable via env or command line:
#   make build
#   BASE_PATH=/subpath make run
#
# There is no target that pushes the image. The workflow build-tensoscope.yml
# scans the image and publishes it (see docs/src/dev/releasing.md).
IMAGE_NAME ?= tensoscope
TAG        ?= latest
BASE_PATH  ?= /

LOCAL_IMAGE := $(IMAGE_NAME):$(TAG)

# Build context is the repo root so both typescript/ and tensoscope/ are accessible
BUILD_CONTEXT := ..

.PHONY: build run stop logs

## Build the image locally
build:
	podman build \
	  -f Dockerfile \
	  -t $(LOCAL_IMAGE) \
          --platform linux/amd64 \
	  $(BUILD_CONTEXT)

## Run the container locally (exposes port 8000)
run:
	podman run --rm \
	  -p 8000:8000 \
	  -e BASE_PATH=$(BASE_PATH) \
	  --name $(IMAGE_NAME) \
	  $(LOCAL_IMAGE)

## Stop the running container
stop:
	podman stop $(IMAGE_NAME) 2>/dev/null || true

## Follow container logs
logs:
	podman logs -f $(IMAGE_NAME)
