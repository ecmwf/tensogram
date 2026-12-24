// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

// simple_packing with szip at 12 bits, which do not fill whole bytes: stored as
// simple_packing_aligned, and read back whole and in parts.

#include <gtest/gtest.h>
#include <tensogram.hpp>
#include "test_helpers.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using slices = std::vector<std::pair<const std::uint8_t*, std::size_t>>;

constexpr std::size_t kRows = 6;
constexpr std::size_t kColumns = 40;
constexpr std::size_t kCount = kRows * kColumns;
// The field spans 40 units, so a 12-bit step is at most 2^-6.
constexpr double kBound = 1.0 / 128.0 + 1.0 / 65536.0;

template <typename T>
const char* dtype_name() {
    return std::is_same_v<T, float> ? "float32" : "float64";
}

/// Intervals of 64 values: three whole ones and a short one of 48.
template <typename T>
std::string descriptor(int bits) {
    return std::string(R"({"type":"ntensor","ndim":2,"shape":[6,40],"strides":[40,1],"dtype":")") +
           dtype_name<T>() +
           R"(","encoding":"simple_packing","filter":"none","compression":"szip",)"
           R"("szip_rsi":4,"szip_block_size":16,"szip_flags":8,"sp_bits_per_value":)" +
           std::to_string(bits) + "}";
}

template <typename T>
std::string message_json(int bits) {
    return R"({"version":3,"descriptors":[)" + descriptor<T>(bits) + "]}";
}

template <typename T>
std::vector<T> field() {
    std::vector<T> values(kCount);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<T>(273.15 + 20.0 * std::sin(static_cast<double>(i) / 7.0));
    }
    return values;
}

template <typename T>
slices as_slices(const std::vector<T>& values) {
    return {{reinterpret_cast<const std::uint8_t*>(values.data()),
             values.size() * sizeof(T)}};
}

/// `bytes` hold `count` values of the field, from element `first` on.
template <typename T>
void expect_values(const std::uint8_t* bytes, std::size_t len, std::size_t first,
                   std::size_t count) {
    ASSERT_EQ(len, count * sizeof(T));
    std::vector<T> actual(count);
    std::memcpy(actual.data(), bytes, len);
    const auto expected = field<T>();
    for (std::size_t i = 0; i < count; ++i) {
        EXPECT_NEAR(actual[i], expected[first + i], kBound) << "element " << first + i;
    }
}

template <typename T>
void expect_field(const tensogram::decoded_object& object) {
    EXPECT_EQ(object.encoding(), "simple_packing_aligned");
    EXPECT_EQ(object.compression(), "szip");
    EXPECT_EQ(object.dtype_string(), dtype_name<T>());
    EXPECT_EQ(object.shape(), (std::vector<std::uint64_t>{kRows, kColumns}));
    expect_values<T>(object.data(), object.data_size(), 0, kCount);
}

}  // namespace

template <typename T>
class SzipSimplePackingTest : public ::testing::Test {};

using FloatTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(SzipSimplePackingTest, FloatTypes);

TYPED_TEST(SzipSimplePackingTest, ReadsWholeAndInParts) {
    const auto values = field<TypeParam>();
    const auto encoded = tensogram::encode(message_json<TypeParam>(12), as_slices(values));

    const auto whole = tensogram::decode(encoded.data(), encoded.size());
    expect_field<TypeParam>(whole.object(0));

    const auto one = tensogram::decode_object(encoded.data(), encoded.size(), 0, {});
    expect_field<TypeParam>(one.object(0));

    const auto parts = tensogram::decode_range(encoded.data(), encoded.size(), 0,
                                               {{0, 3}, {60, 10}, {232, 8}});
    ASSERT_EQ(parts.size(), 3u);
    expect_values<TypeParam>(parts[0].data(), parts[0].size(), 0, 3);
    expect_values<TypeParam>(parts[1].data(), parts[1].size(), 60, 10);
    expect_values<TypeParam>(parts[2].data(), parts[2].size(), 232, 8);
}

TYPED_TEST(SzipSimplePackingTest, ReadsFromTheStreamingEncoderAndAFile) {
    const auto values = field<TypeParam>();
    test_helpers::TempFile path;
    {
        tensogram::streaming_encoder encoder(path.path, R"({"version":3})");
        encoder.write_object(descriptor<TypeParam>(12),
                             reinterpret_cast<const std::uint8_t*>(values.data()),
                             values.size() * sizeof(TypeParam));
        encoder.finish();
    }
    auto in = tensogram::file::open(path.path);
    ASSERT_EQ(in.message_count(), 1u);
    const auto decoded = in.decode_message(0);
    expect_field<TypeParam>(decoded.object(0));
}

TYPED_TEST(SzipSimplePackingTest, RefusesMoreThan32Bits) {
    const auto values = field<TypeParam>();
    EXPECT_THROW((void)tensogram::encode(message_json<TypeParam>(40), as_slices(values)),
                 tensogram::encoding_error);
}
