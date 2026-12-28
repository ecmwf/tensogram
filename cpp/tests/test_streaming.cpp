// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ECMWF
//
// Tests for tensogram::streaming_encoder.

#include <gtest/gtest.h>
#include <tensogram.hpp>
#include "test_helpers.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifndef _WIN32
#include <csignal>
#include <fcntl.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#endif

using test_helpers::TempFile;

// ---------------------------------------------------------------------------
// Helper: descriptor JSON
// ---------------------------------------------------------------------------

namespace {

/// Per-object descriptor JSON for a 1-D float32 array.
std::string f32_descriptor(std::size_t count) {
    return R"({"type":"ndarray","ndim":1,"shape":[)" +
           std::to_string(count) +
           R"(],"strides":[4],"dtype":"float32","byte_order":"little","encoding":"none","filter":"none","compression":"none"})";
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// Create, write objects, finish, then open and decode
// ---------------------------------------------------------------------------

TEST(StreamingTest, CreateWriteFinishDecode) {
    TempFile tmp;

    std::string meta_json = R"({"version":3})";
    {
        tensogram::streaming_encoder enc(tmp.path, meta_json);

        std::vector<float> values = {1.0f, 2.0f, 3.0f};
        enc.write_object(
            f32_descriptor(values.size()),
            reinterpret_cast<const std::uint8_t*>(values.data()),
            values.size() * sizeof(float));

        enc.finish();
    }

    // Open the file and decode
    auto f = tensogram::file::open(tmp.path);
    EXPECT_EQ(f.message_count(), 1u);

    auto msg = f.decode_message(0);
    EXPECT_EQ(msg.num_objects(), 1u);

    auto obj = msg.object(0);
    EXPECT_EQ(obj.dtype_string(), "float32");
    EXPECT_EQ(obj.element_count<float>(), 3u);
    const float* p = obj.data_as<float>();
    EXPECT_FLOAT_EQ(p[0], 1.0f);
    EXPECT_FLOAT_EQ(p[1], 2.0f);
    EXPECT_FLOAT_EQ(p[2], 3.0f);
}

// ---------------------------------------------------------------------------
// object_count increments after each write
// ---------------------------------------------------------------------------

TEST(StreamingTest, ObjectCountIncrements) {
    TempFile tmp;

    std::string meta_json = R"({"version":3})";
    tensogram::streaming_encoder enc(tmp.path, meta_json);

    EXPECT_EQ(enc.object_count(), 0u);

    std::vector<float> v1 = {1.0f};
    enc.write_object(
        f32_descriptor(v1.size()),
        reinterpret_cast<const std::uint8_t*>(v1.data()),
        v1.size() * sizeof(float));
    EXPECT_EQ(enc.object_count(), 1u);

    std::vector<float> v2 = {2.0f, 3.0f};
    enc.write_object(
        f32_descriptor(v2.size()),
        reinterpret_cast<const std::uint8_t*>(v2.data()),
        v2.size() * sizeof(float));
    EXPECT_EQ(enc.object_count(), 2u);

    enc.finish();
}

// ---------------------------------------------------------------------------
// Multi-object streaming write
// ---------------------------------------------------------------------------

TEST(StreamingTest, MultiObjectStreaming) {
    TempFile tmp;

    std::string meta_json = R"({"version":3})";
    tensogram::streaming_encoder enc(tmp.path, meta_json);

    for (int i = 0; i < 5; ++i) {
        std::vector<float> values = {static_cast<float>(i * 10)};
        enc.write_object(
            f32_descriptor(values.size()),
            reinterpret_cast<const std::uint8_t*>(values.data()),
            values.size() * sizeof(float));
    }
    enc.finish();

    auto f = tensogram::file::open(tmp.path);
    auto msg = f.decode_message(0);
    ASSERT_EQ(msg.num_objects(), 5u);

    for (std::size_t i = 0; i < 5; ++i) {
        auto obj = msg.object(i);
        EXPECT_FLOAT_EQ(obj.data_as<float>()[0],
                        static_cast<float>(i * 10));
    }
}

// ---------------------------------------------------------------------------
// Read back the streamed file and verify data
// ---------------------------------------------------------------------------

TEST(StreamingTest, ReadBackVerifyData) {
    TempFile tmp;

    std::string meta_json = R"({"version":3})";
    {
        tensogram::streaming_encoder enc(tmp.path, meta_json);

        std::vector<float> v1 = {42.0f, 43.0f};
        std::vector<float> v2 = {99.0f};
        enc.write_object(
            f32_descriptor(v1.size()),
            reinterpret_cast<const std::uint8_t*>(v1.data()),
            v1.size() * sizeof(float));
        enc.write_object(
            f32_descriptor(v2.size()),
            reinterpret_cast<const std::uint8_t*>(v2.data()),
            v2.size() * sizeof(float));
        enc.finish();
    }

    // Read raw bytes, then decode
    auto f = tensogram::file::open(tmp.path);
    auto raw = f.read_message(0);
    ASSERT_FALSE(raw.empty());

    auto msg = tensogram::decode(raw.data(), raw.size());
    ASSERT_EQ(msg.num_objects(), 2u);

    auto obj0 = msg.object(0);
    EXPECT_EQ(obj0.element_count<float>(), 2u);
    EXPECT_FLOAT_EQ(obj0.data_as<float>()[0], 42.0f);

    auto obj1 = msg.object(1);
    EXPECT_EQ(obj1.element_count<float>(), 1u);
    EXPECT_FLOAT_EQ(obj1.data_as<float>()[0], 99.0f);
}

// ---------------------------------------------------------------------------
// Streaming encoder RAII (destructor frees without crash)
// ---------------------------------------------------------------------------

TEST(StreamingTest, StreamingEncoderRAII) {
    TempFile tmp;

    // Create and immediately destroy WITHOUT calling finish()
    {
        std::string meta_json = R"({"version":3})";
        tensogram::streaming_encoder enc(tmp.path, meta_json);

        std::vector<float> values = {1.0f};
        enc.write_object(
            f32_descriptor(values.size()),
            reinterpret_cast<const std::uint8_t*>(values.data()),
            values.size() * sizeof(float));
        // enc goes out of scope without finish() — destructor should free
    }

    // If we get here without crash, RAII is working
    SUCCEED();
}

// ---------------------------------------------------------------------------
// Streaming with hash algorithm
// ---------------------------------------------------------------------------

TEST(StreamingTest, StreamingWithHash) {
    TempFile tmp;

    std::string meta_json = R"({"version":3})";
    tensogram::encode_options opts;
    opts.hash_algo = "xxh3";

    {
        tensogram::streaming_encoder enc(tmp.path, meta_json, opts);

        std::vector<float> values = {1.0f, 2.0f};
        enc.write_object(
            f32_descriptor(values.size()),
            reinterpret_cast<const std::uint8_t*>(values.data()),
            values.size() * sizeof(float));
        enc.finish();
    }

    auto f = tensogram::file::open(tmp.path);
    tensogram::decode_options dec_opts;
    auto msg = f.decode_message(0, dec_opts);
    EXPECT_EQ(msg.num_objects(), 1u);

    auto obj = msg.object(0);
    EXPECT_TRUE(obj.has_hash());
    EXPECT_EQ(obj.hash_type(), "xxh3");
    EXPECT_FALSE(obj.hash_value().empty());
}

// ---------------------------------------------------------------------------
// Preceder metadata: write_preceder + write_object round-trip
// ---------------------------------------------------------------------------

TEST(StreamingTest, PrecederRoundTrip) {
    TempFile tmp;

    std::string meta_json = R"({"version":3})";
    {
        tensogram::streaming_encoder enc(tmp.path, meta_json);

        // Write preceder for first object
        enc.write_preceder(R"({"mars":{"param":"2t"},"units":"K"})");

        std::vector<float> values = {1.0f, 2.0f, 3.0f};
        enc.write_object(
            f32_descriptor(values.size()),
            reinterpret_cast<const std::uint8_t*>(values.data()),
            values.size() * sizeof(float));

        enc.finish();
    }

    // Open and decode — verify data survives the preceder + data object path.
    // (Preceder metadata merges into base[0] on the Rust side;
    // the C++ metadata API accesses per-object keys via base entries.)
    auto f = tensogram::file::open(tmp.path);
    auto msg = f.decode_message(0);
    EXPECT_EQ(msg.num_objects(), 1u);

    auto obj = msg.object(0);
    EXPECT_EQ(obj.dtype_string(), "float32");
    EXPECT_EQ(obj.element_count<float>(), 3u);
    EXPECT_FLOAT_EQ(obj.data_as<float>()[0], 1.0f);
    EXPECT_FLOAT_EQ(obj.data_as<float>()[1], 2.0f);
    EXPECT_FLOAT_EQ(obj.data_as<float>()[2], 3.0f);
}

// ---------------------------------------------------------------------------
// Preceder: mixed objects (some with, some without)
// ---------------------------------------------------------------------------

TEST(StreamingTest, PrecederMixedObjects) {
    TempFile tmp;

    std::string meta_json = R"({"version":3})";
    {
        tensogram::streaming_encoder enc(tmp.path, meta_json);

        // Object 0: with preceder
        enc.write_preceder(R"({"note":"obj0"})");
        std::vector<float> v0 = {10.0f};
        enc.write_object(
            f32_descriptor(v0.size()),
            reinterpret_cast<const std::uint8_t*>(v0.data()),
            v0.size() * sizeof(float));

        // Object 1: no preceder
        std::vector<float> v1 = {20.0f};
        enc.write_object(
            f32_descriptor(v1.size()),
            reinterpret_cast<const std::uint8_t*>(v1.data()),
            v1.size() * sizeof(float));

        enc.finish();
    }

    auto f = tensogram::file::open(tmp.path);
    auto msg = f.decode_message(0);
    ASSERT_EQ(msg.num_objects(), 2u);
    EXPECT_FLOAT_EQ(msg.object(0).data_as<float>()[0], 10.0f);
    EXPECT_FLOAT_EQ(msg.object(1).data_as<float>()[0], 20.0f);
}

// ---------------------------------------------------------------------------
// A preceder before every object, and the flag that says so
// ---------------------------------------------------------------------------

TEST(StreamingTest, EveryObjectHasAPrecederAndTheKeysComeBack) {
    TempFile tmp;
    const std::vector<float> values = {1.0f};
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(values.data());
    {
        tensogram::streaming_encoder enc(tmp.path, "{}");
        enc.write_preceder(R"({"station":"here"})");
        enc.write_object(f32_descriptor(1), bytes, sizeof(float));
        enc.write_object(f32_descriptor(1), bytes, sizeof(float));
        enc.finish();
    }

    auto f = tensogram::file::open(tmp.path);
    const auto raw = f.read_message(0);
    std::vector<tensogram::frame_type> types;
    for (const auto& frame : tensogram::frames(raw.data(), raw.size())) {
        types.push_back(frame.type());
    }
    using tensogram::frame_type;
    const std::vector<frame_type> expected{
        frame_type::header_metadata,
        frame_type::preceder_metadata,
        frame_type::ntensor,
        frame_type::preceder_metadata,
        frame_type::ntensor,
        frame_type::footer_hash,
        frame_type::footer_index,
        frame_type::footer_metadata,
    };
    EXPECT_EQ(types, expected);
    EXPECT_TRUE(tensogram::read_message_header(raw.data(), raw.size()).has_preceder_metadata());
    const auto report = tensogram::validate(raw.data(), raw.size());
    EXPECT_NE(report.find(R"("issues":[])"), std::string::npos) << report;

    const auto meta = tensogram::decode_metadata(raw.data(), raw.size());
    EXPECT_EQ(meta.get_string_at(0, "station"), "here");
    EXPECT_EQ(meta.get_string_at(1, "station"), "");
}

// ---------------------------------------------------------------------------
// A write that fails half-way leaves the encoder unusable
// ---------------------------------------------------------------------------

#ifndef _WIN32
TEST(StreamingTest, RefusesEveryCallAfterAFailedWrite) {
    // A named pipe whose reader has gone: writing into it fails with EPIPE,
    // once SIGPIPE is ignored.
    TempFile pipe;
    ASSERT_EQ(mkfifo(pipe.path.c_str(), 0600), 0);
    auto* previous = std::signal(SIGPIPE, SIG_IGN);
    {
        // Each side's open waits for the other's.
        std::thread reader([&] { ::close(::open(pipe.path.c_str(), O_RDONLY)); });
        tensogram::streaming_encoder enc(pipe.path, "{}");
        reader.join();

        // Larger than any buffer in front of the pipe.
        const std::vector<float> values(1 << 16, 1.0f);
        const auto descriptor = f32_descriptor(values.size());
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(values.data());
        const std::size_t size = values.size() * sizeof(float);
        EXPECT_THROW(enc.write_object(descriptor, bytes, size), tensogram::io_error);
        EXPECT_EQ(enc.object_count(), 0u);
        EXPECT_THROW(enc.write_preceder("{}"), tensogram::framing_error);
        EXPECT_THROW(enc.write_object(descriptor, bytes, size), tensogram::framing_error);
        EXPECT_THROW(enc.write_object_pre_encoded(descriptor, bytes, size),
                     tensogram::framing_error);
        EXPECT_THROW(enc.finish(), tensogram::framing_error);
    }
    // The encoder is gone, and with it the last write into the pipe.
    std::signal(SIGPIPE, previous);
}
#endif

// ---------------------------------------------------------------------------
// Preceder: consecutive write_preceder without write_object throws
// ---------------------------------------------------------------------------

TEST(StreamingTest, PrecederDoubleWriteThrows) {
    TempFile tmp;

    std::string meta_json = R"({"version":3})";
    tensogram::streaming_encoder enc(tmp.path, meta_json);

    enc.write_preceder(R"({})");
    EXPECT_THROW(enc.write_preceder(R"({})"), tensogram::framing_error);
}

// ---------------------------------------------------------------------------
// Preceder: non-object JSON throws
// ---------------------------------------------------------------------------

TEST(StreamingTest, PrecederNonObjectJsonThrows) {
    TempFile tmp;

    std::string meta_json = R"({"version":3})";
    tensogram::streaming_encoder enc(tmp.path, meta_json);

    EXPECT_THROW(enc.write_preceder(R"([1,2,3])"), tensogram::metadata_error);
}

// ---------------------------------------------------------------------------
// Footer metadata: set_footer_metadata overrides the header value
// ---------------------------------------------------------------------------

TEST(StreamingTest, FooterMetadataOverridesHeaderValue) {
    TempFile tmp;

    std::string meta_json = R"({"_extra_":{"status":"provisional","centre":"ecmwf"}})";
    {
        tensogram::streaming_encoder enc(tmp.path, meta_json);

        std::vector<float> values = {1.0f, 2.0f};
        enc.write_object(
            f32_descriptor(values.size()),
            reinterpret_cast<const std::uint8_t*>(values.data()),
            values.size() * sizeof(float));

        enc.set_footer_metadata(R"({"status":"complete","written":2})");
        enc.finish();
    }

    auto f = tensogram::file::open(tmp.path);
    auto msg = f.decode_message(0);
    auto meta = msg.get_metadata();

    EXPECT_EQ(meta.get_string("status"), "complete");
    EXPECT_EQ(meta.get_string("centre"), "ecmwf");
    EXPECT_EQ(meta.get_int("written", 0), 2);
}

// ---------------------------------------------------------------------------
// Footer metadata: repeated calls accumulate, later keys winning
// ---------------------------------------------------------------------------

TEST(StreamingTest, FooterMetadataAccumulatesOverCalls) {
    TempFile tmp;

    std::string meta_json = R"({"version":3})";
    {
        tensogram::streaming_encoder enc(tmp.path, meta_json);

        enc.set_footer_metadata(R"({"first":"a","shared":"old"})");
        std::vector<float> values = {1.0f};
        enc.write_object(
            f32_descriptor(values.size()),
            reinterpret_cast<const std::uint8_t*>(values.data()),
            values.size() * sizeof(float));
        enc.set_footer_metadata(R"({"second":"b","shared":"new"})");
        enc.finish();
    }

    auto f = tensogram::file::open(tmp.path);
    auto msg = f.decode_message(0);
    auto meta = msg.get_metadata();

    EXPECT_EQ(meta.get_string("first"), "a");
    EXPECT_EQ(meta.get_string("second"), "b");
    EXPECT_EQ(meta.get_string("shared"), "new");
}

// ---------------------------------------------------------------------------
// Footer metadata: non-object JSON throws
// ---------------------------------------------------------------------------

TEST(StreamingTest, FooterMetadataNonObjectJsonThrows) {
    TempFile tmp;

    std::string meta_json = R"({"version":3})";
    tensogram::streaming_encoder enc(tmp.path, meta_json);

    EXPECT_THROW(enc.set_footer_metadata(R"([1,2,3])"), tensogram::metadata_error);
}

// ---------------------------------------------------------------------------
// Footer metadata: the names of metadata sections are refused
// ---------------------------------------------------------------------------

TEST(StreamingTest, FooterMetadataRefusesSectionNames) {
    TempFile tmp;
    {
        tensogram::streaming_encoder enc(tmp.path, "{}");
        for (const std::string key : {"_reserved_", "base", "_extra_", "extra"}) {
            EXPECT_THROW(enc.set_footer_metadata("{\"kept_out\":1,\"" + key + "\":{}}"),
                         tensogram::metadata_error)
                << key;
        }
        enc.set_footer_metadata(R"({"big":18446744073709551615})");
        enc.finish();
    }

    auto f = tensogram::file::open(tmp.path);
    auto meta = f.decode_message(0).get_metadata();
    EXPECT_EQ(meta.get_int("kept_out", -1), -1);
    EXPECT_NE(meta.to_json().find("18446744073709551615"), std::string::npos)
        << meta.to_json();
}
