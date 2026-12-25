# Summary

[Introduction](introduction.md)

---

# Concepts

- [What is a Message?](concepts/messages.md)
- [Metadata](concepts/metadata.md)
- [Objects and Dtypes](concepts/objects.md)
- [The Encoding Pipeline](concepts/pipeline.md)

---

# Wire Format

- [Message Layout](format/wire-format.md)
- [CBOR Metadata Schema](format/cbor-metadata.md)
- [Metadata Value Types](format/metadata-values.md)
- [Data Types](format/dtypes.md)

---

# Developer Guide

- [Quick Start](guide/quickstart.md)
- [Vocabularies](guide/vocabularies.md)
- [Jupyter Notebook Walk-through](guide/jupyter-notebooks.md)
- [Encoding Data](guide/encoding.md)
- [Pre-Encoded Data API (Advanced)](guide/encode-pre-encoded.md)
- [Decoding Data](guide/decoding.md)
- [NaN / Inf Handling](guide/nan-inf-handling.md)
- [Working with Files](guide/file-api.md)
- [Remote Access (S3, GCS, Azure, HTTP)](guide/remote-access.md)
- [Iterators](guide/iterators.md)
- [Reading Metadata](guide/metadata.md)
- [Frame Introspection](guide/frame-introspection.md)
- [Python API](guide/python-api.md)
- [C API](guide/c-api.md)
- [C++ API](guide/cpp-api.md)
- [C++ Async API](guide/cpp-async.md)
- [C++ Async Streaming (Producer / Consumer)](guide/cpp-streaming-async.md)
- [Fortran API](guide/fortran-api.md)
- [TypeScript API](guide/typescript-api.md)
- [Tensoscope (Web Viewer)](guide/tensoscope.md)
- [xarray Integration](guide/xarray-integration.md)
- [Dask Integration](guide/dask-integration.md)
- [Zarr v3 Backend](guide/zarr-backend.md)
- [anemoi-inference Integration](guide/anemoi-integration.md)
- [earthkit-data Integration](guide/earthkit-integration.md)
- [Free-Threaded Python](guide/free-threaded-python.md)
- [Multi-Threaded Coding Pipeline](guide/multi-threaded-pipeline.md)
- [Benchmarks](guide/benchmarks.md)
- [Benchmark Results](guide/benchmark-results.md)

---

# Encodings

- [Simple Packing](encodings/simple-packing.md)
- [Byte Shuffle Filter](encodings/shuffle.md)
- [Compression](encodings/compression.md)

---

# CLI Reference

- [tensogram info](cli/info.md)
- [tensogram ls](cli/ls.md)
- [tensogram dump](cli/dump.md)
- [tensogram get](cli/get.md)
- [tensogram set](cli/set.md)
- [tensogram copy](cli/copy.md)
- [tensogram merge](cli/merge.md)
- [tensogram split](cli/split.md)
- [tensogram reshuffle](cli/reshuffle.md)
- [tensogram doctor](cli/doctor.md)
- [tensogram validate](cli/validate.md)

---

# GRIB Import

- [Overview](grib/overview.md)
- [MARS Key Mapping](grib/metadata-mapping.md)

---

# NetCDF Import

- [Overview](guide/convert-netcdf.md)
- [CF Metadata Mapping](reference/netcdf-cf-mapping.md)

---

# Reference

- [Error Handling](guide/error-handling.md)
- [Edge Cases](edge-cases.md)
- [Check Data from 0.24.0 and Earlier](guide/files-of-older-releases.md)
- [Mutation Testing](dev/mutation-testing.md)
- [Releasing](dev/releasing.md)
- [Internals](internals.md)
