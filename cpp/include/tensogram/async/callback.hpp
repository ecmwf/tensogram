// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ECMWF

/// @file tensogram/async/callback.hpp
/// @brief Callback-based asynchronous frontend.
///
/// Header-only, C++17, always available wherever the FFI ships
/// `--features async`.  The minimum-viable async surface that all
/// other frontends (`coro.hpp`, `std_future.hpp`) layer on top of.
///
/// Exceptions never cross the FFI boundary:
///   - If an operation succeeds but its result cannot be turned into C++
///     values (in practice, a failed allocation), the callback, or
///     `task<T>::join()`, receives an error result with `TGM_ERROR_IO`.
///   - An exception that escapes a completion callback on a dispatcher
///     thread is caught, written to `stderr` and discarded.
///   - A launch that is refused outright calls the callback on the calling
///     thread, before the launching method returns; an exception thrown
///     there reaches the caller.

#ifndef TENSOGRAM_ASYNC_CALLBACK_HPP
#define TENSOGRAM_ASYNC_CALLBACK_HPP

// The async frontends call `tgm_async_*` symbols that exist only when the
// FFI is built with the `async` Cargo feature.  CMake defines
// `TENSOGRAM_ASYNC=1` on the `tensogram` target exactly when that build is
// selected (`-DTENSOGRAM_ASYNC=ON`, the default).  Including an async
// header in an async-disabled build would otherwise fail at link time with
// undefined `tgm_async_*` references; fail fast with a clear message
// instead.  (coro.hpp and std_future.hpp include this header, so the guard
// covers the whole `async/` family.)
#if !defined(TENSOGRAM_ASYNC)
#  error "tensogram/async/*.hpp requires the async build: configure CMake with -DTENSOGRAM_ASYNC=ON (the default), or define TENSOGRAM_ASYNC if you build the FFI with --features=async by hand."
#endif

#include "../../tensogram.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace tensogram::async_callback {

// ============================================================
// result<T> — never-throw discriminated union
// ============================================================

/// Lightweight success/error union for callback results.  Doesn't
/// throw on construction or access; consumers check `.ok()` before
/// reading `.value()`.
template <typename T>
class result {
public:
    static result<T> ok_value(T v) {
        result<T> r;
        r.ok_ = true;
        r.value_ = std::make_unique<T>(std::move(v));
        return r;
    }
    static result<T> err(tgm_error code, std::string msg) {
        result<T> r;
        r.ok_ = false;
        r.code_ = code;
        r.message_ = std::move(msg);
        return r;
    }

    [[nodiscard]] bool ok() const noexcept { return ok_; }
    [[nodiscard]] tgm_error code() const noexcept { return code_; }
    [[nodiscard]] const std::string& message() const noexcept { return message_; }
    /// Move-out the error message, without the allocation a copy makes.
    std::string take_message() noexcept { return std::move(message_); }

    /// Access the success value.  Caller must check `.ok()` first;
    /// calling `.value()` on a failed result is undefined behaviour.
    T& value() noexcept { return *value_; }
    const T& value() const noexcept { return *value_; }

    /// Move-out the success value.
    T take() noexcept { return std::move(*value_); }

private:
    bool ok_ = false;
    tgm_error code_ = TGM_ERROR_OK;
    std::string message_;
    std::unique_ptr<T> value_;
};

template <>
class result<void> {
public:
    static result<void> ok_value() {
        result<void> r;
        r.ok_ = true;
        return r;
    }
    static result<void> err(tgm_error code, std::string msg) {
        result<void> r;
        r.ok_ = false;
        r.code_ = code;
        r.message_ = std::move(msg);
        return r;
    }
    [[nodiscard]] bool ok() const noexcept { return ok_; }
    [[nodiscard]] tgm_error code() const noexcept { return code_; }
    [[nodiscard]] const std::string& message() const noexcept { return message_; }
    /// Move-out the error message, without the allocation a copy makes.
    std::string take_message() noexcept { return std::move(message_); }
private:
    bool ok_ = false;
    tgm_error code_ = TGM_ERROR_OK;
    std::string message_;
};

// ============================================================
// cancellation_token
// ============================================================

class cancellation_token {
public:
    cancellation_token()
        : handle_(tgm_cancellation_token_create(),
                  &tgm_cancellation_token_free) {}

    void cancel() noexcept {
        tgm_cancellation_token_cancel(handle_.get());
    }
    [[nodiscard]] bool cancelled() const noexcept {
        return tgm_cancellation_token_is_cancelled(handle_.get());
    }

    cancellation_token(const cancellation_token&) = delete;
    cancellation_token& operator=(const cancellation_token&) = delete;
    cancellation_token(cancellation_token&&) noexcept = default;
    cancellation_token& operator=(cancellation_token&&) noexcept = default;

    /// Internal: raw handle for FFI plumbing.
    [[nodiscard]] tgm_cancellation_token_t* raw() noexcept { return handle_.get(); }

private:
    using deleter_t = void (*)(tgm_cancellation_token_t*);
    std::unique_ptr<tgm_cancellation_token_t, deleter_t> handle_;
};

// ============================================================
// detail — task adapters
// ============================================================

namespace detail {

/// Snapshot the FFI's thread-local last-error string into a `std::string`.
///
/// The dispatcher worker calls this immediately after the join
/// returns an error; the FFI's thread-local error slot is shared
/// with any tgm_* call on the same OS thread, so the snapshot must
/// happen before any other FFI call on that thread.
inline std::string error_message_from_last() {
    const char* m = tgm_last_error();
    return m ? std::string(m) : std::string();
}

struct task_deleter {
    void operator()(tgm_async_task_t* t) const noexcept { tgm_async_task_free(t); }
};
using task_handle = std::unique_ptr<tgm_async_task_t, task_deleter>;

/// Waits for a task and turns its outcome into C++ values.
template <typename T>
using joiner = result<T> (*)(tgm_async_task_t*);

/// The result reported when an exception (in practice a failed allocation)
/// stops the outcome of an operation from being turned into C++ values.
template <typename T>
inline result<T> conversion_failure(const char* what) noexcept {
    std::string message;
    try {
        message = std::string("could not convert the result of an async operation: ") + what;
    } catch (const std::bad_alloc&) {
        // No memory for the text either: the code alone reports the failure.
    }
    return result<T>::err(TGM_ERROR_IO, std::move(message));
}

/// Run `produce`, which returns a `result<T>`, turning anything it throws
/// into an error result.
template <typename T, typename Produce>
inline result<T> guarded_result(Produce&& produce) noexcept {
    try {
        return produce();
    } catch (const std::exception& e) {
        return conversion_failure<T>(e.what());
    } catch (...) {
        return conversion_failure<T>("unknown exception");
    }
}

inline void report_discarded_exception(const char* what) noexcept {
    std::fprintf(stderr,
                 "tensogram: a completion callback threw and the exception was "
                 "discarded: %s\n",
                 what);
}

/// Hand `outcome` to the user's callback on a dispatcher thread.  Nothing
/// is there to catch what the callback throws, so it stops here.
template <typename T>
inline void deliver(const std::function<void(result<T>)>& cb, result<T> outcome) noexcept {
    try {
        cb(std::move(outcome));
    } catch (const std::exception& e) {
        report_discarded_exception(e.what());
    } catch (...) {
        report_discarded_exception("not derived from std::exception");
    }
}

/// State held alive across the FFI completion callback.
template <typename T>
struct completion_state {
    std::function<void(result<T>)> cb;
    task_handle task;
    joiner<T> join;
};

/// Invoked once by the FFI dispatcher pool when the task completes.
template <typename T>
inline void complete(void* userdata) noexcept {
    const std::unique_ptr<completion_state<T>> state(
        static_cast<completion_state<T>*>(userdata));
    deliver<T>(state->cb,
               guarded_result<T>([&] { return state->join(state->task.get()); }));
}

/// Join `task` with `join` once it completes and hand the result to `cb`.
template <typename T>
inline void complete_when_ready(task_handle task, std::function<void(result<T>)> cb,
                                joiner<T> join) {
    auto* state = new completion_state<T>{std::move(cb), std::move(task), join};
    tgm_async_task_set_completion(state->task.get(), &complete<T>, state);
}

/// What a launch with a negative timeout is refused with.  The C ABI takes
/// an unsigned count, which would turn one into an enormous timeout.
inline constexpr const char* negative_timeout_message = "timeout must not be negative";

/// Make the C call `start(timeout_ms, out_task)` and hand the outcome of the
/// task it launches to `cb`.  A refused launch is reported to `cb` at once.
template <typename T, typename Start>
inline void launch_with_callback(std::chrono::milliseconds timeout,
                                 std::function<void(result<T>)> cb, joiner<T> join,
                                 Start start) {
    if (timeout.count() < 0) {
        cb(result<T>::err(TGM_ERROR_INVALID_ARG, negative_timeout_message));
        return;
    }
    tgm_async_task_t* task = nullptr;
    tgm_error err = TGM_ERROR_OK;
    try {
        err = start(static_cast<std::uint64_t>(timeout.count()), &task);
    } catch (const tensogram::invalid_arg_error& refused) {
        // An argument that cannot be passed to C, refused before the call.
        cb(result<T>::err(refused.code(), refused.what()));
        return;
    }
    if (err != TGM_ERROR_OK) {
        cb(result<T>::err(err, error_message_from_last()));
        return;
    }
    complete_when_ready<T>(task_handle(task), std::move(cb), join);
}

/// As launch_with_callback(), for the pull model: returns the task, and
/// throws if the launch is refused.
template <typename Start>
inline task_handle launch_task(std::chrono::milliseconds timeout, Start start) {
    if (timeout.count() < 0) {
        throw tensogram::invalid_arg_error(TGM_ERROR_INVALID_ARG, negative_timeout_message);
    }
    tgm_async_task_t* task = nullptr;
    tensogram::detail::check(start(static_cast<std::uint64_t>(timeout.count()), &task));
    return task_handle(task);
}

/// Owned array of byte buffers returned by an async range decode.
using range_buffers = std::vector<std::vector<std::uint8_t>>;

/// A list of `(element_offset, element_count)` ranges as the parallel arrays
/// the C ABI takes.  It refuses a NULL array even for no ranges, so an empty
/// list points at a spare element.
class range_arrays {
public:
    explicit range_arrays(
        const std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) {
        offsets_.reserve(ranges.size());
        counts_.reserve(ranges.size());
        for (const auto& r : ranges) {
            offsets_.push_back(r.first);
            counts_.push_back(r.second);
        }
    }
    [[nodiscard]] const std::uint64_t* offsets() const noexcept {
        return offsets_.empty() ? &spare_ : offsets_.data();
    }
    [[nodiscard]] const std::uint64_t* counts() const noexcept {
        return counts_.empty() ? &spare_ : counts_.data();
    }
    [[nodiscard]] std::size_t size() const noexcept { return offsets_.size(); }

private:
    static constexpr std::uint64_t spare_ = 0;
    std::vector<std::uint64_t> offsets_;
    std::vector<std::uint64_t> counts_;
};

}  // namespace detail

// ============================================================
// async_file
// ============================================================

namespace detail {

// -- typed joiners ----------------------------------------------------
//
// The same joiner serves the completion (push) model and the `task<T>`
// (pull) model.  Each returns a `result<T>`, snapshotting the FFI
// last-error message on the joining thread before it can be clobbered.
// Each owns what the FFI hands over before it allocates anything, so a
// failed conversion releases it; callers run them inside
// `guarded_result`.

/// Releases the FFI array of byte buffers it holds.
struct owned_byte_array {
    tgm_bytes_t* data = nullptr;
    std::size_t count = 0;
    owned_byte_array() = default;
    owned_byte_array(const owned_byte_array&) = delete;
    owned_byte_array& operator=(const owned_byte_array&) = delete;
    ~owned_byte_array() { tgm_multi_bytes_free(data, count); }
};

inline result<void> join_void_result(tgm_async_task_t* task) {
    const tgm_error e = tgm_async_task_join_void(task);
    if (e == TGM_ERROR_OK) return result<void>::ok_value();
    return result<void>::err(e, error_message_from_last());
}

inline result<std::size_t> join_size_result(tgm_async_task_t* task) {
    std::uint64_t n = 0;
    tgm_error e = tgm_async_task_join_size(task, &n);
    if (e == TGM_ERROR_OK) return result<std::size_t>::ok_value(static_cast<std::size_t>(n));
    return result<std::size_t>::err(e, error_message_from_last());
}

inline result<tensogram::message> join_message_result(tgm_async_task_t* task) {
    tgm_message_t* raw = nullptr;
    tgm_error e = tgm_async_task_join_message(task, &raw);
    if (e == TGM_ERROR_OK) {
        return result<tensogram::message>::ok_value(tensogram::detail::message_from_raw(raw));
    }
    return result<tensogram::message>::err(e, error_message_from_last());
}

inline result<tensogram::metadata> join_metadata_result(tgm_async_task_t* task) {
    tgm_metadata_t* raw = nullptr;
    tgm_error e = tgm_async_task_join_metadata(task, &raw);
    if (e == TGM_ERROR_OK) {
        return result<tensogram::metadata>::ok_value(tensogram::detail::metadata_from_raw(raw));
    }
    return result<tensogram::metadata>::err(e, error_message_from_last());
}

inline result<std::vector<std::uint8_t>> join_bytes_result(tgm_async_task_t* task) {
    tensogram::detail::owned_bytes bytes;
    const tgm_error e = tgm_async_task_join_bytes(task, &bytes.raw);
    if (e == TGM_ERROR_OK) {
        return result<std::vector<std::uint8_t>>::ok_value(
            std::vector<std::uint8_t>(bytes.raw.data, bytes.raw.data + bytes.raw.len));
    }
    return result<std::vector<std::uint8_t>>::err(e, error_message_from_last());
}

inline result<range_buffers> join_multi_bytes_result(tgm_async_task_t* task) {
    owned_byte_array array;
    const tgm_error e = tgm_async_task_join_multi_bytes(task, &array.data, &array.count);
    if (e != TGM_ERROR_OK) {
        return result<range_buffers>::err(e, error_message_from_last());
    }
    range_buffers out;
    out.reserve(array.count);
    for (std::size_t i = 0; i < array.count; ++i) {
        out.emplace_back(array.data[i].data, array.data[i].data + array.data[i].len);
    }
    return result<range_buffers>::ok_value(std::move(out));
}

/// For the frontends that wrap a handle of this one in their own: a callback
/// taking `result<From>` which hands `cb` a `result<To>` built by `wrap`.
template <typename To, typename From, typename Callback, typename Wrap>
inline std::function<void(result<From>)> adapt_callback(Callback cb, Wrap wrap) {
    return [cb = std::move(cb), wrap = std::move(wrap)](result<From> r) mutable {
        cb(guarded_result<To>([&] {
            if (r.ok()) return result<To>::ok_value(wrap(r.take()));
            return result<To>::err(r.code(), r.take_message());
        }));
    };
}

}  // namespace detail

// ============================================================
// task<T> — pull-model (poll / cancel / join) task handle
// ============================================================

/// Move-only RAII owner of a single in-flight FFI task in the *pull*
/// model.  Where the completion-based `async_file` methods hand the task
/// to a dispatcher trampoline, `task<T>` keeps ownership so the caller
/// can poll `ready()`, optionally `cancel()`, and then `join()` exactly
/// once to consume the typed result.
///
/// Obtain one from the `*_task` launchers on async_file (e.g.
/// `decode_object_task`).  This is the C++ surface for the FFI's
/// `tgm_async_task_is_ready` / `tgm_async_task_cancel`; the completion
/// frontends (coro / std_future) instead consume readiness through their
/// awaiter / future and cancellation through `cancellation_token`.
///
/// @note Not thread-safe: poll / cancel / join from one thread at a time.
template <typename T>
class task {
public:
    task(task&&) noexcept = default;
    task& operator=(task&&) noexcept = default;
    task(const task&) = delete;
    task& operator=(const task&) = delete;

    /// Non-blocking readiness poll (`tgm_async_task_is_ready`).  Returns
    /// true once the task has resolved (success, error, timeout, or
    /// cancellation), so a subsequent join() will not block.
    [[nodiscard]] bool ready() const noexcept {
        return tgm_async_task_is_ready(handle_.get());
    }

    /// Request cooperative cancellation (`tgm_async_task_cancel`).  The
    /// task transitions to `TGM_ERROR_CANCELLED` at its next yield point.
    /// Idempotent; safe after the task has already resolved.
    void cancel() noexcept { tgm_async_task_cancel(handle_.get()); }

    /// Block until ready, then consume the typed result exactly once.
    /// A second join() returns an `invalid_arg` result rather than
    /// double-joining the underlying task.  Does not throw for a result
    /// that cannot be converted: that is an error result too.
    result<T> join() {
        if (joined_) {
            return result<T>::err(TGM_ERROR_INVALID_ARG, "task result already consumed");
        }
        joined_ = true;
        return detail::guarded_result<T>([&] { return joiner_(handle_.get()); });
    }

private:
    friend class async_file;

    task(detail::task_handle handle, detail::joiner<T> joiner)
        : handle_(std::move(handle)), joiner_(joiner) {}

    detail::task_handle handle_;
    detail::joiner<T> joiner_;
    bool joined_ = false;
};

class async_file {
public:
    async_file(async_file&&) noexcept = default;
    async_file& operator=(async_file&&) noexcept = default;
    async_file(const async_file&) = delete;
    async_file& operator=(const async_file&) = delete;

    /// Open a local file asynchronously.  `cb` is invoked once on the
    /// FFI dispatcher pool when the open completes.
    ///
    /// `timeout` is in milliseconds; pass `0` for no timeout.
    static void open(const std::string& path,
                     std::function<void(result<async_file>)> cb,
                     cancellation_token* token = nullptr,
                     std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) {
        detail::launch_with_callback<async_file>(
            timeout, std::move(cb), &async_file::join_result,
            [&](std::uint64_t timeout_ms, tgm_async_task_t** task) {
                return tgm_async_file_open(tensogram::detail::c_string(path, "path"), token ? token->raw() : nullptr,
                                           timeout_ms, task);
            });
    }

    /// Open a remote `.tgm` over S3 / GCS / Azure / HTTP asynchronously.
    ///
    /// `url` is an object-store URL (`s3://bucket/key.tgm`, `gs://…`,
    /// `az://…`, `https://…`) or a `file://…` URL routed through the
    /// same object-store backend.  `storage_options` carries backend
    /// credentials / configuration as key→value pairs (e.g.
    /// `{{"aws_region", "eu-west-1"}}`); pass an empty vector to rely
    /// on ambient credentials (environment, instance role).
    /// `bidirectional` selects the pipelined two-ended remote scan.
    ///
    /// Requires the FFI to be built with the `async-remote` Cargo
    /// feature.  Without it the callback fires with `TGM_ERROR_REMOTE`
    /// and a diagnostic naming the missing feature — the symbol is
    /// always linkable, so this never becomes an undefined reference.
    /// `timeout` is in milliseconds; pass `0` for no timeout.
    static void open_remote(
        const std::string& url,
        const std::vector<std::pair<std::string, std::string>>& storage_options,
        bool bidirectional,
        std::function<void(result<async_file>)> cb,
        cancellation_token* token = nullptr,
        std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) {
        detail::launch_with_callback<async_file>(
            timeout, std::move(cb), &async_file::join_result,
            [&](std::uint64_t timeout_ms, tgm_async_task_t** task) {
                // The FFI copies every key/value string into an owned map
                // before returning, so these views only need to stay valid
                // across the call below.
                std::vector<const char*> keys;
                std::vector<const char*> values;
                keys.reserve(storage_options.size());
                values.reserve(storage_options.size());
                for (const auto& [k, v] : storage_options) {
                    keys.push_back(tensogram::detail::c_string(k, "storage option key"));
                    values.push_back(tensogram::detail::c_string(v, "storage option value"));
                }
                return tgm_async_file_open_remote(
                    tensogram::detail::c_string(url, "url"),
                    keys.empty() ? nullptr : keys.data(),
                    values.empty() ? nullptr : values.data(),
                    storage_options.size(),
                    bidirectional,
                    token ? token->raw() : nullptr,
                    timeout_ms,
                    task);
            });
    }

    /// Async message-count.
    void message_count(std::function<void(result<std::size_t>)> cb,
                       cancellation_token* token = nullptr,
                       std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) const {
        detail::launch_with_callback<std::size_t>(
            timeout, std::move(cb), &detail::join_size_result,
            [&](std::uint64_t timeout_ms, tgm_async_task_t** task) {
                return tgm_async_file_message_count(
                    handle_.get(), token ? token->raw() : nullptr, timeout_ms, task);
            });
    }

    /// Async decode of message at `index`, returning a `tensogram::message`.
    void decode_message(std::size_t index,
                        std::function<void(result<tensogram::message>)> cb,
                        cancellation_token* token = nullptr,
                        std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) const {
        detail::launch_with_callback<tensogram::message>(
            timeout, std::move(cb), &detail::join_message_result,
            [&](std::uint64_t timeout_ms, tgm_async_task_t** task) {
                return tgm_async_file_decode_message(
                    handle_.get(), index,
                    true,   // native_byte_order
                    0,      // threads
                    true,   // restore_non_finite
                    false,  // verify_hash
                    token ? token->raw() : nullptr, timeout_ms, task);
            });
    }

    /// Async decode of metadata only.
    void decode_metadata(std::size_t index,
                         std::function<void(result<tensogram::metadata>)> cb,
                         cancellation_token* token = nullptr,
                         std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) const {
        detail::launch_with_callback<tensogram::metadata>(
            timeout, std::move(cb), &detail::join_metadata_result,
            [&](std::uint64_t timeout_ms, tgm_async_task_t** task) {
                return tgm_async_file_decode_metadata(
                    handle_.get(), index, token ? token->raw() : nullptr, timeout_ms, task);
            });
    }

    /// Async raw read of message bytes.
    void read_message(std::size_t index,
                      std::function<void(result<std::vector<std::uint8_t>>)> cb,
                      cancellation_token* token = nullptr,
                      std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) const {
        detail::launch_with_callback<std::vector<std::uint8_t>>(
            timeout, std::move(cb), &detail::join_bytes_result,
            [&](std::uint64_t timeout_ms, tgm_async_task_t** task) {
                return tgm_async_file_read_message(
                    handle_.get(), index, token ? token->raw() : nullptr, timeout_ms, task);
            });
    }

    /// Async decode of a single object `obj_index` from message
    /// `msg_index`, returning a single-object `tensogram::message` so the
    /// usual object accessors apply.  Flags mirror decode_message().
    void decode_object(std::size_t msg_index, std::size_t obj_index,
                       std::function<void(result<tensogram::message>)> cb,
                       cancellation_token* token = nullptr,
                       std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) const {
        detail::launch_with_callback<tensogram::message>(
            timeout, std::move(cb), &detail::join_message_result,
            [&](std::uint64_t timeout_ms, tgm_async_task_t** task) {
                return tgm_async_file_decode_object(
                    handle_.get(), msg_index, obj_index,
                    true,   // native_byte_order
                    0,      // threads
                    true,   // restore_non_finite
                    false,  // verify_hash
                    token ? token->raw() : nullptr, timeout_ms, task);
            });
    }

    /// Async decode of partial ranges from object `obj_index` in message
    /// `msg_index`.  Each `(element_offset, element_count)` pair resolves
    /// to one byte buffer (split mode), returned as a vector of vectors.
    void decode_range(std::size_t msg_index, std::size_t obj_index,
                      const std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges,
                      std::function<void(result<std::vector<std::vector<std::uint8_t>>>)> cb,
                      cancellation_token* token = nullptr,
                      std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) const {
        // The FFI copies the offset/count arrays before returning, so
        // they only need to outlive the synchronous launch call.
        const detail::range_arrays arrays(ranges);
        detail::launch_with_callback<detail::range_buffers>(
            timeout, std::move(cb), &detail::join_multi_bytes_result,
            [&](std::uint64_t timeout_ms, tgm_async_task_t** task) {
                return tgm_async_file_decode_range(
                    handle_.get(), msg_index, obj_index,
                    arrays.offsets(), arrays.counts(), arrays.size(),
                    true,   // native_byte_order
                    0,      // threads
                    token ? token->raw() : nullptr, timeout_ms, task);
            });
    }

    /// Borrowed file path (`tgm_async_file_path`).  Valid until this
    /// handle is closed; empty for a null handle.
    [[nodiscard]] std::string path() const {
        const char* p = tgm_async_file_path(handle_.get());
        return p ? p : "";
    }

    // -- pull-model launchers (poll / cancel / join) --------------------
    //
    // Return a `task<T>` the caller owns and consumes with ready() /
    // cancel() / join(), instead of a dispatcher completion.  They throw
    // the typed `tensogram::error` hierarchy if the launch itself fails
    // (unlike the completion methods, which report launch errors through
    // the callback).

    /// Pull-model message count.  Join yields the count.
    [[nodiscard]] task<std::size_t> message_count_task(
        cancellation_token* token = nullptr,
        std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) const {
        return task<std::size_t>(
            detail::launch_task(
                timeout,
                [&](std::uint64_t timeout_ms, tgm_async_task_t** out) {
                    return tgm_async_file_message_count(
                        handle_.get(), token ? token->raw() : nullptr, timeout_ms, out);
                }),
            &detail::join_size_result);
    }

    /// Pull-model decode of message `index`.  Join yields a message.
    [[nodiscard]] task<tensogram::message> decode_message_task(
        std::size_t index, cancellation_token* token = nullptr,
        std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) const {
        return task<tensogram::message>(
            detail::launch_task(
                timeout,
                [&](std::uint64_t timeout_ms, tgm_async_task_t** out) {
                    return tgm_async_file_decode_message(
                        handle_.get(), index, true, 0, true, false,
                        token ? token->raw() : nullptr, timeout_ms, out);
                }),
            &detail::join_message_result);
    }

    /// Pull-model decode of object `obj_index` from message `msg_index`.
    /// Join yields a single-object message.
    [[nodiscard]] task<tensogram::message> decode_object_task(
        std::size_t msg_index, std::size_t obj_index,
        cancellation_token* token = nullptr,
        std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) const {
        return task<tensogram::message>(
            detail::launch_task(
                timeout,
                [&](std::uint64_t timeout_ms, tgm_async_task_t** out) {
                    return tgm_async_file_decode_object(
                        handle_.get(), msg_index, obj_index, true, 0, true, false,
                        token ? token->raw() : nullptr, timeout_ms, out);
                }),
            &detail::join_message_result);
    }

    /// Pull-model partial-range decode.  Join yields one byte buffer per
    /// `(element_offset, element_count)` range (split mode).
    [[nodiscard]] task<std::vector<std::vector<std::uint8_t>>> decode_range_task(
        std::size_t msg_index, std::size_t obj_index,
        const std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges,
        cancellation_token* token = nullptr,
        std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) const {
        const detail::range_arrays arrays(ranges);
        return task<detail::range_buffers>(
            detail::launch_task(
                timeout,
                [&](std::uint64_t timeout_ms, tgm_async_task_t** out) {
                    return tgm_async_file_decode_range(
                        handle_.get(), msg_index, obj_index,
                        arrays.offsets(), arrays.counts(), arrays.size(), true, 0,
                        token ? token->raw() : nullptr, timeout_ms, out);
                }),
            &detail::join_multi_bytes_result);
    }

    /// Internal helper: raw FFI handle.  Reserved for the
    /// other frontends.
    [[nodiscard]] tgm_async_file_t* raw() const noexcept { return handle_.get(); }

private:
    using deleter_t = void (*)(tgm_async_file_t*);
    std::unique_ptr<tgm_async_file_t, deleter_t> handle_;

    explicit async_file(tgm_async_file_t* raw)
        : handle_(raw, &tgm_async_file_close) {}

    /// The joiner of an open.  A member, to reach the private constructor.
    static result<async_file> join_result(tgm_async_task_t* task) {
        tgm_async_file_t* raw = nullptr;
        const tgm_error e = tgm_async_task_join_async_file(task, &raw);
        if (e == TGM_ERROR_OK) return result<async_file>::ok_value(async_file(raw));
        return result<async_file>::err(e, detail::error_message_from_last());
    }
};

// ============================================================
// async_streaming_encoder
// ============================================================

class async_streaming_encoder {
public:
    async_streaming_encoder(async_streaming_encoder&&) noexcept = default;
    async_streaming_encoder& operator=(async_streaming_encoder&&) noexcept = default;
    async_streaming_encoder(const async_streaming_encoder&) = delete;
    async_streaming_encoder& operator=(const async_streaming_encoder&) = delete;

    /// Create an async streaming encoder writing to a local file.
    /// `cb` fires once on the FFI dispatcher pool with the
    /// constructed handle (or an error).
    static void create(const std::string& path,
                       const std::string& metadata_json,
                       std::function<void(result<async_streaming_encoder>)> cb,
                       const std::string& hash_algo = "xxh3",
                       std::uint32_t threads = 0,
                       cancellation_token* token = nullptr,
                       std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) {
        detail::launch_with_callback<async_streaming_encoder>(
            timeout, std::move(cb), &async_streaming_encoder::join_result,
            [&](std::uint64_t timeout_ms, tgm_async_task_t** task) {
                return tgm_async_streaming_encoder_create(
                    tensogram::detail::c_string(path, "path"),
                    tensogram::detail::c_string(metadata_json, "metadata_json"),
                    hash_algo.empty() ? nullptr : hash_algo.c_str(), threads,
                    token ? token->raw() : nullptr, timeout_ms, task);
            });
    }

    /// Async write of an encoded data object.  `cb` fires with void
    /// success or an error.
    ///
    /// When the output fails (`TGM_ERROR_IO`), or the operation is cancelled
    /// or times out while the object is going out, the file ends inside the
    /// object: every later write and finish() on this encoder fails with
    /// `TGM_ERROR_FRAMING`.  One cancelled or timed out before it started on
    /// the output has written nothing and leaves the encoder usable; the
    /// error does not tell the two apart, so after `TGM_ERROR_CANCELLED` or
    /// `TGM_ERROR_TIMEOUT` discard the encoder and its file.
    void write_object(const std::string& descriptor_json,
                      const std::uint8_t* data, std::size_t len,
                      std::function<void(result<void>)> cb,
                      cancellation_token* token = nullptr,
                      std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) {
        launch_void(timeout, std::move(cb),
                    [&](std::uint64_t timeout_ms, tgm_async_task_t** task) {
                        return tgm_async_streaming_encoder_write_object(
                            handle_.get(),
                            tensogram::detail::c_string(descriptor_json, "descriptor_json"), data, len,
                            token ? token->raw() : nullptr, timeout_ms, task);
                    });
    }

    /// Async write of a pre-encoded data object (descriptor must
    /// describe the payload's encoding/compression accurately).
    void write_pre_encoded(const std::string& descriptor_json,
                           const std::uint8_t* data, std::size_t len,
                           std::function<void(result<void>)> cb,
                           cancellation_token* token = nullptr,
                           std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) {
        launch_void(timeout, std::move(cb),
                    [&](std::uint64_t timeout_ms, tgm_async_task_t** task) {
                        return tgm_async_streaming_encoder_write_pre_encoded(
                            handle_.get(),
                            tensogram::detail::c_string(descriptor_json, "descriptor_json"), data, len,
                            token ? token->raw() : nullptr, timeout_ms, task);
                    });
    }

    /// Add metadata to the preceder of the next data object.  The encoder
    /// writes a preceder before every object; the keys are only held here,
    /// and the frame goes out with its object.
    void write_preceder(const std::string& metadata_json,
                        std::function<void(result<void>)> cb,
                        cancellation_token* token = nullptr,
                        std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) {
        launch_void(timeout, std::move(cb),
                    [&](std::uint64_t timeout_ms, tgm_async_task_t** task) {
                        return tgm_async_streaming_encoder_write_preceder(
                            handle_.get(),
                            tensogram::detail::c_string(metadata_json, "metadata_json"),
                            token ? token->raw() : nullptr, timeout_ms, task);
                    });
    }

    /// Async merge of message-level annotations into the footer metadata
    /// frame.  Keys override same-named keys from the constructor
    /// metadata; repeated calls accumulate.  The keys `_reserved_`,
    /// `base`, `_extra_` and `extra` are refused with a metadata error.
    /// Wait for the callback before you call finish().
    void set_footer_metadata(const std::string& metadata_json,
                             std::function<void(result<void>)> cb,
                             cancellation_token* token = nullptr,
                             std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) {
        launch_void(timeout, std::move(cb),
                    [&](std::uint64_t timeout_ms, tgm_async_task_t** task) {
                        return tgm_async_streaming_encoder_set_footer_metadata(
                            handle_.get(),
                            tensogram::detail::c_string(metadata_json, "metadata_json"),
                            token ? token->raw() : nullptr, timeout_ms, task);
                    });
    }

    /// Async finish — writes footer frames + postamble.  When
    /// `backfill = true` (default) and the sink supports seek (local
    /// files do), the preamble + postamble `total_length` slots are
    /// patched.
    void finish(std::function<void(result<void>)> cb,
                bool backfill = true,
                cancellation_token* token = nullptr,
                std::chrono::milliseconds timeout = std::chrono::milliseconds::zero()) {
        launch_void(timeout, std::move(cb),
                    [&](std::uint64_t timeout_ms, tgm_async_task_t** task) {
                        return tgm_async_streaming_encoder_finish(
                            handle_.get(), backfill, token ? token->raw() : nullptr,
                            timeout_ms, task);
                    });
    }

    /// Outcome of `try_object_count`.  Distinguishes the four cases
    /// the convenience accessor (`object_count`) collapses to a
    /// single `static_cast<std::size_t>(-1)` sentinel.
    enum class object_count_status {
        ok = 0,           ///< `value` is the current object count.
        null_handle = 1,  ///< Handle is null/invalid.
        busy = 2,         ///< Encoder locked by another in-flight call.
        finished = 3,     ///< `finish` already consumed the encoder.
    };

    /// Discriminated `try` accessor: returns both the status and (if
    /// `status == ok`) the current count.  Use this in preference to
    /// `object_count()` when you need to distinguish "0 written" from
    /// "busy" or "finished".
    struct object_count_result {
        object_count_status status;
        std::size_t value;
    };

    [[nodiscard]] object_count_result try_object_count() const noexcept {
        std::size_t count = 0;
        TgmObjectCountStatus s =
            tgm_async_streaming_encoder_try_object_count(handle_.get(), &count);
        return object_count_result{
            static_cast<object_count_status>(static_cast<int>(s)),
            count,
        };
    }

    /// Best-effort object-count snapshot.  Returns
    /// `static_cast<std::size_t>(-1)` if the handle is null, the
    /// encoder is currently busy with another in-flight call, or
    /// `finish` has already been called.  See `try_object_count`
    /// for a typed version that distinguishes those cases.
    [[nodiscard]] std::size_t object_count() const noexcept {
        return tgm_async_streaming_encoder_object_count(handle_.get());
    }

    /// Borrowed encoder output path (`tgm_async_streaming_encoder_path`).
    /// Valid for the lifetime of the handle; empty for a null handle.
    [[nodiscard]] std::string path() const {
        const char* p = tgm_async_streaming_encoder_path(handle_.get());
        return p ? p : "";
    }

private:
    using deleter_t = void (*)(tgm_async_streaming_encoder_t*);
    std::unique_ptr<tgm_async_streaming_encoder_t, deleter_t> handle_;

    explicit async_streaming_encoder(tgm_async_streaming_encoder_t* raw)
        : handle_(raw, &tgm_async_streaming_encoder_free) {}

    template <typename Start>
    static void launch_void(std::chrono::milliseconds timeout,
                            std::function<void(result<void>)> cb, Start start) {
        detail::launch_with_callback<void>(timeout, std::move(cb),
                                           &detail::join_void_result, start);
    }

    /// The joiner of a create.  A member, to reach the private constructor.
    static result<async_streaming_encoder> join_result(tgm_async_task_t* task) {
        tgm_async_streaming_encoder_t* raw = nullptr;
        const tgm_error e = tgm_async_task_join_async_streaming_encoder(task, &raw);
        if (e == TGM_ERROR_OK) {
            return result<async_streaming_encoder>::ok_value(async_streaming_encoder(raw));
        }
        return result<async_streaming_encoder>::err(e, detail::error_message_from_last());
    }
};

// ============================================================
// runtime — one-shot configuration
// ============================================================

/// Configure the FFI tokio runtime.  Must be called before any other
/// async call; subsequent calls throw `invalid_arg_error`.
///
/// Pass `0` for any field to use the default.
inline void runtime_configure(std::uint32_t workers = 0,
                              std::uint32_t dispatcher_workers = 0,
                              std::uint64_t multipart_part_size_bytes = 0) {
    tgm_error e = tgm_runtime_configure(workers, dispatcher_workers,
                                        multipart_part_size_bytes);
    tensogram::detail::check(e);
}

/// Drain in-flight tasks and return the count that did not finish
/// within `timeout`.
inline std::uint64_t runtime_shutdown_blocking(std::chrono::milliseconds timeout) {
    return tgm_runtime_shutdown_blocking(static_cast<uint64_t>(timeout.count()));
}

}  // namespace tensogram::async_callback

// ============================================================
// Helpers exposed back to ::tensogram for friend access
// ============================================================

namespace tensogram::detail {

/// Construct a `tensogram::message` from a raw FFI handle.  Used by
/// the async frontend to convert join results.  Uses the `message`'s
/// private constructor through friend access.
inline tensogram::message message_from_raw(tgm_message_t* raw) {
    return tensogram::message(raw);
}

inline tensogram::metadata metadata_from_raw(tgm_metadata_t* raw) {
    return tensogram::metadata(raw);
}

inline std::string error_string(tgm_error err) {
    const char* s = tgm_error_string(err);
    return s ? std::string(s) : std::string();
}

}  // namespace tensogram::detail

#endif  // TENSOGRAM_ASYNC_CALLBACK_HPP
