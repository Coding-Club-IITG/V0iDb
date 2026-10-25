#pragma once

#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <memory>
#include <optional>

namespace vdb {

enum class WalOperation { insert, remove };

struct WalRecordView {
    Lsn sequence = 0; // Positive and monotonic, including across truncation.
    WalOperation operation = WalOperation::insert;
    VecId id = 0;
    VectorView vector; // Unpadded insert data, empty for remove.
    Blob metadata;
};

class WalReplay {
  public:
    virtual ~WalReplay() = default;
    // Returns nullopt at EOF and an error for corruption.
    // Record views expire on the next call or iterator destruction.
    virtual StatusOr<std::optional<WalRecordView>> next() = 0;
};

class Wal {
  public:
    virtual ~Wal() = default;
    // Copies input and assigns the LSN, ignoring record.sequence. Durability requires flush().
    virtual StatusOr<Lsn> append(const WalRecordView& record) = 0;
    // Makes all records <= through durable.
    virtual Status flush(Lsn through) = 0;
    // Snapshots (after, current tail].
    virtual StatusOr<std::unique_ptr<WalReplay>> replay(Lsn after) const = 0;
    // Requires all operations <= through, including deletes, to be durable elsewhere.
    virtual Status truncate(Lsn through) = 0;
};

} // namespace vdb
