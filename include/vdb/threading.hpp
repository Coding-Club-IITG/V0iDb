#pragma once

#include "vdb/status.hpp"

#include <cstddef>
#include <functional>
#include <future>

namespace vdb {

class ThreadPool {
  public:
    using Task = std::function<Status()>;
    using ChunkTask =
        std::function<Status(std::size_t begin, std::size_t end, std::size_t chunk_index)>;
    virtual ~ThreadPool() = default;

    // Processes fixed-grain chunks and joins all started work.
    // On failure, returns the error from the lowest-index chunk.
    // Nested calls from this pool's workers must make progress.
    virtual Status parallel_for(std::size_t count, std::size_t grain, const ChunkTask& task) = 0;
    // Returns scheduling errors directly and task errors through the future.
    virtual StatusOr<std::future<Status>> submit(Task task) = 0;
    virtual std::size_t size() const noexcept = 0;
};

struct ExecutionContext {
    ThreadPool& foreground;
    ThreadPool& background;
};

} // namespace vdb
