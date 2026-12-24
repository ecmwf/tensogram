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
// What happens when something throws at the boundary between the FFI and
// the C++ async frontends: a failed allocation while a result is converted,
// and an exception that escapes a user's completion callback.  Failed
// conversions of synchronous calls are here too.
//
// A failed conversion must also release what the FFI handed over.  On
// Linux the test counts those releases: CMake links it with `--wrap`, which
// sends the wrapper's calls to the functions below.  Elsewhere the counts
// are not checked; to check by hand, run the binary under a leak checker,
// e.g.
//   valgrind --soname-synonyms=somalloc=nouserintercepts --leak-check=full
//       tensogram_async_boundary_tests
// as one command (the first option leaves this file's operator new in
// charge).
//
// This is its own executable (and C++20, to reach the coroutine frontend)
// because it replaces the global operator new to make one chosen
// allocation fail.  The Rust side allocates with malloc, so only C++
// allocations are affected.

#include <gtest/gtest.h>
#include <tensogram.hpp>
#include <tensogram/async/callback.hpp>
#include <tensogram/async/coro.hpp>
#include <tensogram/async/std_future.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tac = tensogram::async_callback;
namespace tco = tensogram::coro;
namespace tsf = tensogram::stdfuture;

// ── one-shot allocation failure ──────────────────────────────────────

namespace {

/// The next allocation of exactly this many bytes fails.  Zero: disarmed.
std::atomic<std::size_t> g_fail_size{0};
/// When set, allocations made by this thread are exempt.
thread_local bool t_exempt = false;

void* allocate(std::size_t size) {
    std::size_t expected = size;
    if (size != 0 && !t_exempt && g_fail_size.compare_exchange_strong(expected, 0)) {
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(size != 0 ? size : 1)) return p;
    throw std::bad_alloc();
}

/// Arm the failure for the lifetime of the guard.
class failing_allocation {
public:
    explicit failing_allocation(std::size_t size, bool exempt_this_thread = false) {
        t_exempt = exempt_this_thread;
        g_fail_size = size;
    }
    ~failing_allocation() {
        g_fail_size = 0;
        t_exempt = false;
    }
    failing_allocation(const failing_allocation&) = delete;
    failing_allocation& operator=(const failing_allocation&) = delete;

    /// True once an allocation has actually been refused.
    [[nodiscard]] bool fired() const { return g_fail_size.load() == 0; }
};

/// Calls of the two functions that release FFI byte buffers.
std::atomic<int> g_bytes_released{0};
std::atomic<int> g_byte_arrays_released{0};

/// Expects one call of the release function behind `counter` between the
/// construction of this guard and released_once().
class release_count {
public:
    explicit release_count(const std::atomic<int>& counter)
        : counter_(counter), before_(counter.load()) {}

    void released_once() const {
#ifdef TENSOGRAM_COUNT_RELEASES
        EXPECT_EQ(counter_.load() - before_, 1) << "the FFI buffer was not released";
#endif
    }

private:
    const std::atomic<int>& counter_;
    int before_;
};

}  // namespace

#ifdef TENSOGRAM_COUNT_RELEASES
extern "C" {
void __real_tgm_bytes_free(tgm_bytes_t buf);
void __real_tgm_multi_bytes_free(tgm_bytes_t* bufs, size_t count);

void __wrap_tgm_bytes_free(tgm_bytes_t buf) {
    ++g_bytes_released;
    __real_tgm_bytes_free(buf);
}

void __wrap_tgm_multi_bytes_free(tgm_bytes_t* bufs, size_t count) {
    ++g_byte_arrays_released;
    __real_tgm_multi_bytes_free(bufs, count);
}
}
#endif

// Every unaligned form is replaced, so that a sanitizer sees each block
// allocated and released by the same family.
void* operator new(std::size_t size) { return allocate(size); }
void* operator new[](std::size_t size) { return allocate(size); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    try {
        return allocate(size);
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}
void* operator new[](std::size_t size, const std::nothrow_t& tag) noexcept {
    return operator new(size, tag);
}
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

// ── fixtures ─────────────────────────────────────────────────────────

namespace {

/// Element count of the test object.  Large and unusual so that the
/// allocation of a buffer of exactly this many bytes identifies itself.
constexpr std::size_t kElements = 40009;

std::filesystem::path make_test_file() {
    auto t = std::chrono::steady_clock::now().time_since_epoch().count();
    auto path = std::filesystem::temp_directory_path() /
                ("tensogram_boundary_" + std::to_string(t) + ".tgm");
    const std::string meta = R"({"version":3,"descriptors":[{"type":"ntensor","ndim":1,)"
                             R"("shape":[40009],"strides":[1],"dtype":"uint8",)"
                             R"("encoding":"none","filter":"none","compression":"none"}],)"
                             R"("base":[{}]})";
    std::vector<std::uint8_t> data(kElements, 7);
    auto f = tensogram::file::create(path.string());
    f.append(meta, {{data.data(), data.size()}});
    return path;
}

template <typename T>
std::future<tac::result<T>> as_future(
    std::function<void(std::function<void(tac::result<T>)>)> launch) {
    auto promise = std::make_shared<std::promise<tac::result<T>>>();
    auto fut = promise->get_future();
    launch([promise](tac::result<T> r) { promise->set_value(std::move(r)); });
    return fut;
}

tac::async_file open_file(const std::filesystem::path& path) {
    return as_future<tac::async_file>(
        [&](auto cb) { tac::async_file::open(path.string(), std::move(cb)); }).get().take();
}

void wait_until_ready(const tac::task<std::vector<std::vector<std::uint8_t>>>& task) {
    while (!task.ready()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

const std::vector<std::pair<std::uint64_t, std::uint64_t>> kWholeObject = {{0, kElements}};

class AsyncBoundary : public ::testing::Test {
protected:
    void SetUp() override { path_ = make_test_file(); }
    void TearDown() override { std::filesystem::remove(path_); }
    std::filesystem::path path_;
};

}  // namespace

// ── failed allocation while a result is converted ────────────────────

TEST_F(AsyncBoundary, PullJoinReportsFailedRangeConversion) {
    auto file = open_file(path_);
    auto task = file.decode_range_task(0, 0, kWholeObject);
    wait_until_ready(task);

    const release_count released(g_byte_arrays_released);
    failing_allocation fail(kElements);
    auto r = task.join();
    released.released_once();
    EXPECT_TRUE(fail.fired());
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.code(), TGM_ERROR_IO);
    EXPECT_NE(r.message().find("convert"), std::string::npos) << r.message();
}

TEST_F(AsyncBoundary, CallbackReportsFailedRangeConversion) {
    auto file = open_file(path_);

    const release_count released(g_byte_arrays_released);
    failing_allocation fail(kElements);
    auto r = as_future<std::vector<std::vector<std::uint8_t>>>(
        [&](auto cb) { file.decode_range(0, 0, kWholeObject, std::move(cb)); }).get();
    released.released_once();
    EXPECT_TRUE(fail.fired());
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.code(), TGM_ERROR_IO);
}

TEST_F(AsyncBoundary, CallbackReportsFailedByteBufferConversion) {
    auto file = open_file(path_);
    const std::size_t length =
        tensogram::file::open(path_.string()).read_message(0).size();

    const release_count released(g_bytes_released);
    failing_allocation fail(length);
    auto r = as_future<std::vector<std::uint8_t>>(
        [&](auto cb) { file.read_message(0, std::move(cb)); }).get();
    released.released_once();
    EXPECT_TRUE(fail.fired());
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.code(), TGM_ERROR_IO);
}

// The std::future and coroutine frontends wrap the callback frontend's
// handle in their own.  A failure there must reach the caller too, not
// leave the future broken or the coroutine suspended for ever.  The
// allocation refused is the shared_ptr block that holds the handle; this
// thread is exempt because the block is made on a dispatcher thread.

/// Records how many bytes the last allocation made through it asked for.
/// Stateless, so that it adds nothing to the block it measures.
std::size_t g_measured = 0;

template <typename T>
struct measuring_allocator {
    using value_type = T;

    measuring_allocator() = default;
    template <typename U>
    measuring_allocator(const measuring_allocator<U>&) {}

    T* allocate(std::size_t n) {
        g_measured = n * sizeof(T);
        return std::allocator<T>().allocate(n);
    }
    void deallocate(T* p, std::size_t n) { std::allocator<T>().deallocate(p, n); }
};

/// Size of the block std::make_shared uses for a frontend's handle, which
/// owns one pointer and a function pointer to release it.
std::size_t shared_handle_block_size() {
    using handle = std::unique_ptr<void, void (*)(void*)>;
    auto block = std::allocate_shared<handle>(measuring_allocator<handle>(),
                                              nullptr, +[](void*) {});
    return g_measured;
}

TEST_F(AsyncBoundary, StdFutureReportsFailedHandleWrapping) {
    const std::size_t size = shared_handle_block_size();

    failing_allocation fail(size, /*exempt_this_thread=*/true);
    auto pending = tsf::async_file::open(path_.string());
    EXPECT_THROW((void)pending.get(), tensogram::io_error);
    EXPECT_TRUE(fail.fired());
}

TEST_F(AsyncBoundary, CoroutineReportsFailedHandleWrapping) {
    const std::size_t size = shared_handle_block_size();
    auto run = [this]() -> tco::task<void> {
        auto file = co_await tco::async_file::open(path_.string());
    };
    auto pending = run();

    failing_allocation fail(size, /*exempt_this_thread=*/true);
    EXPECT_THROW(pending.sync_run(), tensogram::io_error);
    EXPECT_TRUE(fail.fired());
}

// ── failed allocation in a synchronous conversion ────────────────────
//
// The exception reaches the caller, and the buffer the FFI handed over is
// released on the way out.

TEST_F(AsyncBoundary, SyncRangeDecodeThrowsOnFailedConversion) {
    const auto msg = tensogram::file::open(path_.string()).read_message(0);

    const release_count released(g_bytes_released);
    failing_allocation fail(kElements);
    EXPECT_THROW((void)tensogram::decode_range(msg.data(), msg.size(), 0, kWholeObject),
                 std::bad_alloc);
    released.released_once();
    EXPECT_TRUE(fail.fired());
}

TEST_F(AsyncBoundary, SyncJoinedRangeDecodeThrowsOnFailedConversion) {
    const auto msg = tensogram::file::open(path_.string()).read_message(0);

    const release_count released(g_bytes_released);
    failing_allocation fail(kElements);
    EXPECT_THROW((void)tensogram::decode_range_joined(msg.data(), msg.size(), 0, kWholeObject),
                 std::bad_alloc);
    released.released_once();
    EXPECT_TRUE(fail.fired());
}

TEST_F(AsyncBoundary, SyncReadMessageReleasesTheBufferOnFailedConversion) {
    auto file = tensogram::file::open(path_.string());
    const std::size_t length = file.read_message(0).size();

    const release_count released(g_bytes_released);
    failing_allocation fail(length);
    EXPECT_THROW((void)file.read_message(0), std::bad_alloc);
    released.released_once();
    EXPECT_TRUE(fail.fired());
}

// ── exceptions that escape a user's callback ─────────────────────────

TEST_F(AsyncBoundary, ExceptionFromCallbackIsReportedAndDiscarded) {
    auto file = open_file(path_);

    ::testing::internal::CaptureStderr();
    {
        // The promise is kept alive by the callback alone, so its
        // destruction marks the moment the library has finished with the
        // callback, its exception included.
        std::promise<void> released;
        auto done = released.get_future();
        auto marker = std::shared_ptr<void>(
            nullptr, [&released](void*) { released.set_value(); });
        file.message_count([marker = std::move(marker)](tac::result<std::size_t>) {
            throw std::runtime_error("thrown by the callback");
        });
        done.wait();
    }
    const std::string log = ::testing::internal::GetCapturedStderr();
    EXPECT_NE(log.find("tensogram:"), std::string::npos) << log;
    EXPECT_NE(log.find("thrown by the callback"), std::string::npos) << log;

    // The process lives and later completions are delivered.
    auto r = as_future<std::size_t>(
        [&](auto cb) { file.message_count(std::move(cb)); }).get();
    ASSERT_TRUE(r.ok()) << r.message();
    EXPECT_EQ(r.value(), 1u);
}

TEST_F(AsyncBoundary, NonStandardExceptionFromCallbackIsContained) {
    ::testing::internal::CaptureStderr();
    {
        std::promise<void> released;
        auto done = released.get_future();
        auto marker = std::shared_ptr<void>(
            nullptr, [&released](void*) { released.set_value(); });
        tac::async_file::open(path_.string(),
                              [marker = std::move(marker)](tac::result<tac::async_file>) {
                                  throw 42;
                              });
        done.wait();
    }
    const std::string log = ::testing::internal::GetCapturedStderr();
    EXPECT_NE(log.find("tensogram:"), std::string::npos) << log;
}
