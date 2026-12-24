// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

// simple_packing of float32 data: the object decodes to float32 through every
// reading call, and its parameters are those of the same values as float64.

#include <gtest/gtest.h>
#include <tensogram.hpp>
#include "test_helpers.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using slices = std::vector<std::pair<const std::uint8_t*, std::size_t>>;

constexpr std::size_t kRows = 6;
constexpr std::size_t kColumns = 40;
constexpr std::size_t kCount = kRows * kColumns;

const char* const kDescriptor =
    R"({"type":"ntensor","ndim":2,"shape":[6,40],"strides":[40,1],"dtype":"float32","encoding":"simple_packing","filter":"none","compression":"none","sp_bits_per_value":16})";

std::string message_json() {
    return std::string(R"({"version":3,"descriptors":[)") + kDescriptor + "]}";
}

std::vector<float> field() {
    std::vector<float> values(kCount);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = 273.15f + 20.0f * std::sin(static_cast<float>(i) / 7.0f);
    }
    return values;
}

slices as_slices(const std::vector<float>& values) {
    return {{reinterpret_cast<const std::uint8_t*>(values.data()),
             values.size() * sizeof(float)}};
}

std::vector<std::uint8_t> packed_message(const std::vector<float>& values) {
    return tensogram::encode(message_json(), as_slices(values));
}

/// Half a packing step plus the rounding to float32.
double bound() {
    const auto params = tensogram::compute_simple_packing_params(field(), 16);
    return std::ldexp(1.0, params.binary_scale_factor) / 2.0 + std::ldexp(1.0, -16);
}

void expect_floats(const std::uint8_t* bytes, std::size_t len,
                   const std::vector<float>& expected, std::size_t first,
                   std::size_t count) {
    ASSERT_EQ(len, count * sizeof(float));
    std::vector<float> actual(count);
    std::memcpy(actual.data(), bytes, len);
    for (std::size_t i = 0; i < count; ++i) {
        EXPECT_NEAR(actual[i], expected[first + i], bound()) << "element " << first + i;
    }
}

void expect_field(const tensogram::decoded_object& object,
                  const std::vector<float>& expected) {
    EXPECT_EQ(object.encoding(), "simple_packing");
    EXPECT_EQ(object.dtype_string(), "float32");
    EXPECT_EQ(object.dtype_enum(), tensogram::dtype::float32);
    EXPECT_EQ(object.shape(), (std::vector<std::uint64_t>{kRows, kColumns}));
    expect_floats(object.data(), object.data_size(), expected, 0, kCount);
}

}  // namespace

TEST(Float32PackingTest, ParametersAreThoseOfTheSameValuesAsFloat64) {
    const auto narrow = field();
    const std::vector<double> wide(narrow.begin(), narrow.end());
    const std::pair<int, int> settings[] = {{1, 0}, {16, 0}, {24, 2}, {32, -1}, {0, 0}};
    for (const auto& [bits, decimal] : settings) {
        const auto from_narrow =
            tensogram::compute_simple_packing_params(narrow, bits, decimal);
        const auto from_wide =
            tensogram::compute_simple_packing_params(wide, bits, decimal);
        EXPECT_EQ(from_narrow.reference_value, from_wide.reference_value) << bits;
        EXPECT_EQ(from_narrow.binary_scale_factor, from_wide.binary_scale_factor) << bits;
        EXPECT_EQ(from_narrow.decimal_scale_factor, decimal) << bits;
    }
}

TEST(Float32PackingTest, ParameterErrorsAreThoseOfFloat64) {
    const std::vector<float> with_nan{1.0f, std::numeric_limits<float>::quiet_NaN()};
    EXPECT_THROW((void)tensogram::compute_simple_packing_params(with_nan, 16),
                 tensogram::encoding_error);
    EXPECT_THROW((void)tensogram::compute_simple_packing_params(with_nan.data(),
                                                                with_nan.size(), -1),
                 tensogram::invalid_arg_error);
}

TEST(Float32PackingTest, DecodesToFloat32) {
    const auto values = field();
    const auto encoded = packed_message(values);

    const auto whole = tensogram::decode(encoded.data(), encoded.size());
    expect_field(whole.object(0), values);

    const auto one = tensogram::decode_object(encoded.data(), encoded.size(), 0, {});
    expect_field(one.object(0), values);

    tensogram::object_iterator objects(encoded.data(), encoded.size());
    auto next = tensogram::decode(encoded.data(), encoded.size());
    ASSERT_TRUE(objects.next(next));
    expect_field(next.object(0), values);
}

TEST(Float32PackingTest, DecodesRangesToFloat32) {
    const auto values = field();
    const auto encoded = packed_message(values);

    const auto parts = tensogram::decode_range(encoded.data(), encoded.size(), 0,
                                               {{0, 3}, {100, 5}});
    ASSERT_EQ(parts.size(), 2u);
    expect_floats(parts[0].data(), parts[0].size(), values, 0, 3);
    expect_floats(parts[1].data(), parts[1].size(), values, 100, 5);

    const auto joined = tensogram::decode_range_joined(encoded.data(), encoded.size(), 0,
                                                       {{10, 4}, {14, 4}});
    expect_floats(joined.data(), joined.size(), values, 10, 8);
}

TEST(Float32PackingTest, DecodesToFloat32FromAFile) {
    const auto values = field();
    test_helpers::TempFile path;
    {
        auto out = tensogram::file::create(path.path);
        out.append(message_json(), as_slices(values));
    }
    auto in = tensogram::file::open(path.path);
    ASSERT_EQ(in.message_count(), 1u);
    const auto decoded = in.decode_message(0);
    expect_field(decoded.object(0), values);
}

TEST(Float32PackingTest, DecodesToFloat32FromTheStreamingEncoder) {
    const auto values = field();
    test_helpers::TempFile path;
    {
        tensogram::streaming_encoder encoder(path.path, R"({"version":3})");
        encoder.write_object(kDescriptor,
                             reinterpret_cast<const std::uint8_t*>(values.data()),
                             values.size() * sizeof(float));
        encoder.finish();
    }
    auto in = tensogram::file::open(path.path);
    ASSERT_EQ(in.message_count(), 1u);
    const auto decoded = in.decode_message(0);
    expect_field(decoded.object(0), values);
}
