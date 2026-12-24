// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

// Every decode entry point which takes tensogram::decode_options honours
// restore_non_finite and verify_hash.

#include <gtest/gtest.h>
#include <tensogram.hpp>

#include "test_helpers.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using namespace test_helpers;

namespace {

using bytes = std::vector<std::uint8_t>;

/// `{1.0, NaN, 3.0, 4.0}` in one float32 object, the NaN kept in a mask.
bytes masked_message(bool hashing = true) {
    const std::vector<float> values = {1.0f, std::numeric_limits<float>::quiet_NaN(),
                                       3.0f, 4.0f};
    tensogram::encode_options opts;
    opts.allow_nan = true;
    opts.small_mask_threshold_bytes = 0;
    if (!hashing) {
        opts.hash_algo.clear();
    }
    return tensogram::encode(
        simple_f32_json(values.size()),
        {{reinterpret_cast<const std::uint8_t*>(values.data()),
          values.size() * sizeof(float)}},
        opts);
}

float element_1(const std::uint8_t* data) {
    return reinterpret_cast<const float*>(data)[1];
}

float element_1(const tensogram::message& msg) {
    return element_1(msg.object(0).data());
}

/// Decode `msg` one way and give element 1 of its object.
struct entry_point {
    const char* name;
    float (*second)(const bytes& msg, const tensogram::decode_options& opts);
};

const std::vector<std::pair<std::uint64_t, std::uint64_t>> kAll = {{0, 4}};

const entry_point kEntryPoints[] = {
    {"decode",
     [](const bytes& msg, const tensogram::decode_options& opts) {
         return element_1(tensogram::decode(msg.data(), msg.size(), opts));
     }},
    {"decode_object",
     [](const bytes& msg, const tensogram::decode_options& opts) {
         return element_1(tensogram::decode_object(msg.data(), msg.size(), 0, opts));
     }},
    {"decode_range",
     [](const bytes& msg, const tensogram::decode_options& opts) {
         auto parts = tensogram::decode_range(msg.data(), msg.size(), 0, kAll, opts);
         return element_1(parts.at(0).data());
     }},
    {"decode_range_joined",
     [](const bytes& msg, const tensogram::decode_options& opts) {
         auto joined =
             tensogram::decode_range_joined(msg.data(), msg.size(), 0, kAll, opts);
         return element_1(joined.data());
     }},
    {"file::decode_message",
     [](const bytes& msg, const tensogram::decode_options& opts) {
         TempFile path;
         auto file = tensogram::file::create(path.path);
         file.append_raw(msg);
         return element_1(file.decode_message(0, opts));
     }},
    {"object_iterator",
     [](const bytes& msg, const tensogram::decode_options& opts) {
         tensogram::object_iterator it(msg.data(), msg.size(), opts);
         // next() fills an existing message.
         const bytes other = encode_simple_f32({-1.0f, -1.0f});
         auto object = tensogram::decode(other.data(), other.size());
         if (!it.next(object)) {
             throw std::logic_error("no object");
         }
         return element_1(object);
     }},
};

/// A copy of `msg` with a byte of the first object's payload changed.
bytes tampered(bytes msg) {
    for (const auto& frame : tensogram::frames(msg.data(), msg.size())) {
        if (frame.is_data_object()) {
            msg.at(frame.offset() + 16) ^= 0xFF;
            break;
        }
    }
    return msg;
}

template <typename Error>
void expect_integrity_error(const entry_point& entry, const bytes& msg) {
    tensogram::decode_options opts;
    opts.verify_hash = true;
    try {
        (void)entry.second(msg, opts);
        ADD_FAILURE() << entry.name << " did not verify";
    } catch (const Error& e) {
        EXPECT_EQ(e.object_index(), 0) << entry.name;
    }
}

}  // namespace

TEST(DecodeOptionsTest, NonFiniteValuesAreRestoredByDefault) {
    const bytes msg = masked_message();
    for (const auto& entry : kEntryPoints) {
        EXPECT_TRUE(std::isnan(entry.second(msg, {}))) << entry.name;
    }
}

TEST(DecodeOptionsTest, RestoreNonFiniteFalseGivesTheStoredZero) {
    const bytes msg = masked_message();
    tensogram::decode_options opts;
    opts.restore_non_finite = false;
    for (const auto& entry : kEntryPoints) {
        EXPECT_EQ(entry.second(msg, opts), 0.0f) << entry.name;
    }
}

TEST(DecodeOptionsTest, VerifyHashAcceptsAnIntactMessage) {
    const bytes msg = masked_message();
    tensogram::decode_options opts;
    opts.verify_hash = true;
    for (const auto& entry : kEntryPoints) {
        EXPECT_NO_THROW((void)entry.second(msg, opts)) << entry.name;
    }
    EXPECT_NO_THROW((void)tensogram::decode_with_masks(msg.data(), msg.size(), opts));
}

TEST(DecodeOptionsTest, VerifyHashReportsAChangedPayload) {
    const bytes msg = tampered(masked_message());
    for (const auto& entry : kEntryPoints) {
        expect_integrity_error<tensogram::hash_mismatch_error>(entry, msg);
    }
    expect_integrity_error<tensogram::hash_mismatch_error>(
        {"decode_with_masks",
         [](const bytes& m, const tensogram::decode_options& o) {
             return element_1(tensogram::decode_with_masks(m.data(), m.size(), o));
         }},
        msg);
}

TEST(DecodeOptionsTest, VerifyHashReportsAMissingHash) {
    const bytes msg = masked_message(/*hashing=*/false);
    for (const auto& entry : kEntryPoints) {
        expect_integrity_error<tensogram::missing_hash_error>(entry, msg);
    }
    expect_integrity_error<tensogram::missing_hash_error>(
        {"decode_with_masks",
         [](const bytes& m, const tensogram::decode_options& o) {
             return element_1(tensogram::decode_with_masks(m.data(), m.size(), o));
         }},
        msg);
}

TEST(DecodeOptionsTest, ObjectIteratorTakesAThreadBudget) {
    const bytes msg = masked_message();
    tensogram::decode_options opts;
    opts.threads = 4;
    EXPECT_TRUE(std::isnan(kEntryPoints[5].second(msg, opts)));
}
