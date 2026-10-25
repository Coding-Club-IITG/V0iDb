#pragma once

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace vdb {

enum class StatusCode {
    ok,
    invalid_argument,
    not_found,
    already_exists,
    io_error,
    corrupt_data,
    resource_exhausted,
    failed_precondition,
    unavailable,
    unimplemented,
    internal,
};

class [[nodiscard]] Status {
  public:
    Status() = default;
    Status(StatusCode code, std::string message) : code_(code), message_(std::move(message)) {
        if (code_ == StatusCode::ok && !message_.empty()) {
            throw std::invalid_argument("an OK status cannot carry an error message");
        }
    }

    [[nodiscard]] bool ok() const noexcept { return code_ == StatusCode::ok; }
    [[nodiscard]] StatusCode code() const noexcept { return code_; }
    [[nodiscard]] const std::string& message() const noexcept { return message_; }

  private:
    StatusCode code_ = StatusCode::ok;
    std::string message_;
};

template <typename T> class [[nodiscard]] StatusOr {
    static_assert(!std::is_reference_v<T> && !std::is_void_v<T> && !std::is_same_v<T, Status>);

  public:
    StatusOr(T value) : state_(std::in_place_index<0>, std::move(value)) {}
    StatusOr(Status error) : state_(std::in_place_index<1>, checked(std::move(error))) {}
    StatusOr(const StatusOr&) = default;
    StatusOr(StatusOr&&) = default;
    // Assignment could leave the variant valueless if T throws.
    StatusOr& operator=(const StatusOr&) = delete;
    StatusOr& operator=(StatusOr&&) = delete;

    [[nodiscard]] bool ok() const noexcept { return state_.index() == 0; }
    [[nodiscard]] const Status& status() const {
        static const Status success;
        return ok() ? success : std::get<1>(state_);
    }

    T& value() & {
        check_value();
        return std::get<0>(state_);
    }
    const T& value() const& {
        check_value();
        return std::get<0>(state_);
    }
    T&& value() && {
        check_value();
        return std::get<0>(std::move(state_));
    }
    const T&& value() const&& {
        check_value();
        return std::get<0>(std::move(state_));
    }

  private:
    static Status checked(Status error) {
        if (error.ok()) {
            throw std::invalid_argument("StatusOr requires a value or a non-OK status");
        }
        return error;
    }
    void check_value() const {
        if (!ok()) {
            throw std::logic_error("StatusOr::value() called without a value");
        }
    }
    std::variant<T, Status> state_;
};

} // namespace vdb
