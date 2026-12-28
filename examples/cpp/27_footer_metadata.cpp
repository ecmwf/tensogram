// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

// Example 27 — Message metadata known only at the end of a stream
//
// The header of a streamed message is written before any object exists, so it
// can only hold what was asked for.  `set_footer_metadata` records what was
// written; a key given there replaces the header's value.  A reader of the
// finished message gets the final value: the header value shows only while
// the stream is unfinished.

#include <tensogram.hpp>

#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

int main() {
    const std::string path = "footer_metadata.tgm";
    const std::string descriptor =
        R"({"type":"ntensor","ndim":1,"shape":[4],"strides":[1],)"
        R"("dtype":"float32","byte_order":"little","encoding":"none",)"
        R"("filter":"none","compression":"none"})";

    {
        tensogram::streaming_encoder enc(
            path, R"({"requested_params":["2t","10u","tp"],"status":"provisional"})");

        const std::vector<float> values = {250.0f, 251.0f, 252.0f, 253.0f};
        // "2t" and "10u" have data, "tp" has none.
        for (int i = 0; i < 2; ++i) {
            enc.write_object(descriptor,
                             reinterpret_cast<const std::uint8_t*>(values.data()),
                             values.size() * sizeof(float));
        }

        // Known only now.
        enc.set_footer_metadata(R"({"status":"complete","written_params":["2t","10u"]})");
        enc.finish();
    }

    {
        auto file = tensogram::file::open(path);
        const auto message = file.decode_message(0);
        const auto metadata = message.get_metadata();

        std::cout << "objects:  " << message.num_objects() << "\n"
                  << "status:   " << metadata.get_string("status") << "\n"
                  << "metadata: " << metadata.to_json() << "\n";
    }

    std::remove(path.c_str());
    return 0;
}
