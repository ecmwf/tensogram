// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

// allow_nan and allow_inf work with simple_packing parameters that the encoder
// computes: it computes them from the other values.

#include <gtest/gtest.h>
#include <tensogram.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

/// Values from 250 to 300, some of them missing.
std::vector<double> field() {
    std::vector<double> values(1000);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = 250.0 + 50.0 * static_cast<double>(i * 7919 % 2003) / 2002.0;
    }
    for (std::size_t i = 0; i < values.size(); i += 7) {
        values[i] = std::numeric_limits<double>::quiet_NaN();
    }
    values[2] = std::numeric_limits<double>::infinity();
    values[3] = -std::numeric_limits<double>::infinity();
    return values;
}

}  // namespace

TEST(PackingMissingValues, ComputedParametersLeaveThemOut) {
    const auto values = field();
    const std::string json =
        R"({"descriptors":[{"type":"ntensor","ndim":1,"shape":[1000],"strides":[1],)"
        R"("dtype":"float64","encoding":"simple_packing","filter":"none",)"
        R"("compression":"szip","sp_bits_per_value":16}]})";
    tensogram::encode_options options;
    options.allow_nan = true;
    options.allow_inf = true;
    const auto wire = tensogram::encode(
        json,
        {{reinterpret_cast<const std::uint8_t*>(values.data()), values.size() * sizeof(double)}},
        options);

    const auto message = tensogram::decode(wire.data(), wire.size());
    const auto object = message.object(0);
    ASSERT_EQ(object.data_size(), values.size() * sizeof(double));
    std::vector<double> decoded(values.size());
    std::memcpy(decoded.data(), object.data(), object.data_size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (std::isnan(values[i])) {
            EXPECT_TRUE(std::isnan(decoded[i])) << i;
        } else if (std::isinf(values[i])) {
            EXPECT_EQ(decoded[i], values[i]) << i;
        } else {
            // 16 bits over a range of 50: steps of 2^-10.
            EXPECT_NEAR(decoded[i], values[i], 1.0 / 1024.0) << i;
        }
    }
}
