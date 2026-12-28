// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

// szip_rsi, szip_block_size and szip_flags have defaults for encoding.  The
// values used are written into the object, so writing bytes that are already
// encoded still needs all three.

#include <gtest/gtest.h>
#include <tensogram.hpp>
#ifdef TENSOGRAM_ASYNC
#include <tensogram/async/callback.hpp>
#endif
#include "test_helpers.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using test_helpers::TempFile;

namespace {

constexpr std::size_t kCount = 1000;

std::string descriptor(const std::string& extra = "") {
    return R"({"type":"ntensor","ndim":1,"shape":[1000],"strides":[1],"dtype":"float32",)"
           R"("encoding":"none","filter":"none","compression":"szip")" +
           extra + "}";
}

std::string message_json(const std::string& extra = "") {
    return R"({"descriptors":[)" + descriptor(extra) + "]}";
}

std::vector<float> field() {
    std::vector<float> values(kCount);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(250.0 + std::sin(static_cast<double>(i) / 100.0));
    }
    return values;
}

const std::uint8_t* bytes_of(const std::vector<float>& values) {
    return reinterpret_cast<const std::uint8_t*>(values.data());
}

std::vector<std::pair<const std::uint8_t*, std::size_t>> slices(const std::vector<float>& values) {
    return {{bytes_of(values), values.size() * sizeof(float)}};
}

/// The canonical CBOR of the entry `key: value`, for keys below 24 bytes and
/// values below 256.
std::string cbor_entry(const std::string& key, unsigned value) {
    std::string out(1, static_cast<char>(0x60 + key.size()));
    out += key;
    if (value >= 24) out += static_cast<char>(0x18);
    out += static_cast<char>(value);
    return out;
}

/// `wire` holds the three settings and the values of field().
void expect_settings(const std::vector<std::uint8_t>& wire, unsigned rsi = 128,
                     unsigned block_size = 16, unsigned flags = 8) {
    std::string object;
    for (const auto& frame : tensogram::frames(wire.data(), wire.size())) {
        if (frame.is_data_object()) object = frame.payload();
    }
    ASSERT_FALSE(object.empty());
    EXPECT_NE(object.find(cbor_entry("szip_rsi", rsi)), std::string::npos) << rsi;
    EXPECT_NE(object.find(cbor_entry("szip_block_size", block_size)), std::string::npos)
        << block_size;
    EXPECT_NE(object.find(cbor_entry("szip_flags", flags)), std::string::npos) << flags;

    const auto values = field();
    auto message = tensogram::decode(wire.data(), wire.size());
    auto decoded = message.object(0);
    ASSERT_EQ(decoded.data_size(), values.size() * sizeof(float));
    EXPECT_EQ(std::memcmp(decoded.data(), values.data(), decoded.data_size()), 0);
}

std::vector<std::uint8_t> first_message(const std::string& path) {
    return tensogram::file::open(path).read_message(0);
}

}  // namespace

TEST(SzipDefaults, EncodeFillsThemIn) {
    const auto values = field();
    expect_settings(tensogram::encode(message_json(), slices(values)));
}

TEST(SzipDefaults, EncodeKeepsAGivenOne) {
    const auto values = field();
    expect_settings(tensogram::encode(message_json(R"(,"szip_rsi":64)"), slices(values)), 64);
    expect_settings(tensogram::encode(message_json(R"(,"szip_block_size":32)"), slices(values)),
                    128, 32);
    expect_settings(tensogram::encode(message_json(R"(,"szip_flags":72)"), slices(values)), 128,
                    16, 72);
}

TEST(SzipDefaults, FileAppendFillsThemIn) {
    TempFile tmp;
    const auto values = field();
    tensogram::file::create(tmp.path).append(message_json(), slices(values));
    expect_settings(first_message(tmp.path));
}

TEST(SzipDefaults, StreamingEncoderFillsThemIn) {
    TempFile tmp;
    const auto values = field();
    {
        tensogram::streaming_encoder encoder(tmp.path, "{}");
        encoder.write_object(descriptor(), bytes_of(values), values.size() * sizeof(float));
        encoder.finish();
    }
    expect_settings(first_message(tmp.path));
}

TEST(SzipDefaults, PreEncodedBytesNeedThem) {
    const auto values = field();
    try {
        (void)tensogram::encode_pre_encoded(message_json(), slices(values));
        FAIL() << "accepted";
    } catch (const tensogram::error& e) {
        EXPECT_NE(std::string(e.what()).find("szip_rsi"), std::string::npos) << e.what();
    }
}

TEST(SzipDefaults, AMissingNumberOfBitsSaysWhatToAdd) {
    const std::vector<float> values = field();
    const std::string json =
        R"({"descriptors":[{"type":"ntensor","ndim":1,"shape":[1000],"strides":[1],)"
        R"("dtype":"float32","encoding":"simple_packing","filter":"none",)"
        R"("compression":"szip"}]})";
    try {
        (void)tensogram::encode(json, slices(values));
        FAIL() << "accepted";
    } catch (const tensogram::error& e) {
        EXPECT_NE(std::string(e.what()).find("add sp_bits_per_value to the descriptor"),
                  std::string::npos)
            << e.what();
    }
}

#ifdef TENSOGRAM_ASYNC
namespace tac = tensogram::async_callback;

namespace {

template <typename T>
tac::result<T> wait_for(std::function<void(std::function<void(tac::result<T>)>)> launch) {
    auto promise = std::make_shared<std::promise<tac::result<T>>>();
    auto future = promise->get_future();
    launch([promise](tac::result<T> r) { promise->set_value(std::move(r)); });
    return future.get();
}

}  // namespace

TEST(SzipDefaults, AsyncStreamingEncoderFillsThemIn) {
    TempFile tmp;
    const auto values = field();
    {
        auto created = wait_for<tac::async_streaming_encoder>([&](auto cb) {
            tac::async_streaming_encoder::create(tmp.path, "{}", std::move(cb));
        });
        ASSERT_TRUE(created.ok()) << created.message();
        auto encoder = created.take();
        auto written = wait_for<void>([&](auto cb) {
            encoder.write_object(descriptor(), bytes_of(values), values.size() * sizeof(float),
                                 std::move(cb));
        });
        ASSERT_TRUE(written.ok()) << written.message();
        auto finished = wait_for<void>([&](auto cb) { encoder.finish(std::move(cb)); });
        ASSERT_TRUE(finished.ok()) << finished.message();
    }
    expect_settings(first_message(tmp.path));
}
#endif
