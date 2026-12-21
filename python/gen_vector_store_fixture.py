"""Generate the Python-built VectorStore and sealed segment differential fixture."""

import argparse
from pathlib import Path
import random
import struct


def make_crc32c_table():
    table = []
    for i in range(256):
        val = i
        for _ in range(8):
            val = (val >> 1) ^ (0x82F63B78 if (val & 1) else 0)
        table.append(val)
    return table


CRC32C_TABLE = make_crc32c_table()


def crc32c(data: bytes, previous: int = 0) -> int:
    crc = previous ^ 0xFFFFFFFF
    for b in data:
        crc = CRC32C_TABLE[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def align64(buf: bytearray) -> int:
    rem = len(buf) % 64
    if rem:
        buf.extend(b"\x00" * (64 - rem))
    return len(buf)


def build_segment_binary(kind: int, count: int, aux_count: int, payload: bytes) -> bytes:
    header = bytearray(
        struct.pack(
            "<8sIIQQQQQII",
            b"V0IDBSEG",
            1,
            kind,
            64,
            len(payload),
            count,
            aux_count,
            0,
            0,
            0,
        )
    )
    hdr_crc = crc32c(bytes(header))
    struct.pack_into("<I", header, 56, hdr_crc)
    return bytes(header) + payload


def generate_files() -> dict[str, bytes]:
    seed = 20261221
    rng = random.Random(seed)

    n = 6
    k = 2
    dim = 37
    padded_dim = 64

    # Deterministic uint8 vectors with strictly zeroed [dim, padded_dim) padding.
    vec_payload = bytearray()
    raw_rows: list[list[int]] = []
    for _ in range(n):
        row = [rng.randrange(256) for _ in range(dim)]
        raw_rows.append(row)
        vec_payload.extend(row)
        vec_payload.extend(b"\x00" * (padded_dim - dim))

    # External 64-bit IDs including values beyond IEEE-754 float64 precision.
    ext_ids = [
        0xFFFFFFFFFFFFFFFF,
        0x0020000000000001,
        0x0020000000000000,
        1000003,
        42,
        7,
    ]
    ids_payload = b"".join(struct.pack("<Q", x) for x in ext_ids)

    owned_offsets = [0, 3, 6]
    owned_rows = [0, 1, 2, 3, 4, 5]
    owned_offsets_payload = b"".join(struct.pack("<Q", x) for x in owned_offsets)
    owned_rows_payload = b"".join(struct.pack("<I", x) for x in owned_rows)

    overlap_offsets = [0, 1, 2]
    overlap_rows = [3, 2]
    overlap_dists = [12.5, 18.25]
    overlap_payload = bytearray()
    overlap_payload.extend(b"".join(struct.pack("<Q", x) for x in overlap_offsets))
    align64(overlap_payload)
    overlap_payload.extend(b"".join(struct.pack("<I", x) for x in overlap_rows))
    align64(overlap_payload)
    overlap_payload.extend(b"".join(struct.pack("<f", x) for x in overlap_dists))

    # Exact float32 leaf centroids (zero padded) and unsquared radii.
    leaf_centroids: list[list[float]] = []
    for posting_rows in (owned_rows[0:3], owned_rows[3:6]):
        c = [0.0] * padded_dim
        for d in range(dim):
            c[d] = float(sum(raw_rows[r][d] for r in posting_rows)) / float(len(posting_rows))
        leaf_centroids.append(c)
    radii = [1.5, 2.25]

    centroids_payload = bytearray()
    for c in leaf_centroids:
        centroids_payload.extend(b"".join(struct.pack("<f", v) for v in c))
    align64(centroids_payload)
    centroids_payload.extend(b"".join(struct.pack("<f", r) for r in radii))

    # 2-level hierarchy: level 0 = 2 leaf centroids, level 1 = 1 root centroid.
    root_centroid = [0.0] * padded_dim
    for d in range(dim):
        root_centroid[d] = 0.5 * (leaf_centroids[0][d] + leaf_centroids[1][d])
    hier_payload = bytearray(64)  # 1 upper-level directory record
    off_centroids = align64(hier_payload)
    hier_payload.extend(b"".join(struct.pack("<f", v) for v in root_centroid))
    off_owned_off = align64(hier_payload)
    hier_payload.extend(struct.pack("<QQ", 0, 2))
    off_owned_rows = align64(hier_payload)
    hier_payload.extend(struct.pack("<II", 0, 1))
    off_ovl_off = align64(hier_payload)
    hier_payload.extend(struct.pack("<QQ", 0, 0))
    off_ovl_rows = align64(hier_payload)
    struct.pack_into(
        "<8Q",
        hier_payload,
        0,
        1,
        2,
        0,
        off_centroids,
        off_owned_off,
        off_owned_rows,
        off_ovl_off,
        off_ovl_rows,
    )

    core_specs = [
        (1, "base.vecs", n, padded_dim, bytes(vec_payload)),
        (2, "base.ids", n, 0, ids_payload),
        (3, "postings.offsets", k, n, owned_offsets_payload),
        (4, "postings.owned", n, 0, owned_rows_payload),
        (5, "postings.overlap", k, len(overlap_rows), bytes(overlap_payload)),
        (6, "centroids.bin", k, padded_dim, bytes(centroids_payload)),
        (7, "hierarchy.bin", 2, k, bytes(hier_payload)),
    ]

    files: dict[str, bytes] = {}
    manifest_file_entries = []
    for kind, name, count, aux_count, payload in core_specs:
        blob = build_segment_binary(kind, count, aux_count, payload)
        files[f"segment/{name}"] = blob
        manifest_file_entries.append(
            f'{{"name":"{name}","size":{len(blob)},"crc32c":{crc32c(blob)}}}'
        )

    manifest = (
        '{"format_version":1,"segment_id":7,"level":1,'
        f'"n":{n},"K":{k},"dim":{dim},"padded_dim":{padded_dim},'
        f'"seal_threshold":1000,"seed":{seed},"branching_factor":4,"T":2,'
        '"foreground_threads":1,"background_threads":1,"max_pending_merges":2,'
        '"metadata_size_cap":65536,"metadata_populated":0,"L":300,'
        '"delta":0.2,"lambda":0.25,"alpha_cap":1.5,"distance":"squared_l2",'
        '"rows_clustered":true,"metadata_mode":"NONE",'
        '"durability":"explicit_flush","backpressure":"block_inserts",'
        '"hierarchy_nodes":[2,1],"files":['
        + ",".join(manifest_file_entries)
        + "]}\n"
    )
    files["segment/manifest.json"] = manifest.encode("ascii")

    # Matching ingest-only `.vdbvec` (`VDBVEC01`) file for the same vectors.
    vdbvec_prefix = struct.pack(
        "<8sIIIIIB3s",
        b"VDBVEC01",
        1,
        0x01020304,
        n,
        dim,
        padded_dim,
        0,
        b"\x00\x00\x00",
    )
    assert len(vdbvec_prefix) == 32
    vdbvec_header = vdbvec_prefix + struct.pack("<I", crc32c(vdbvec_prefix)) + (b"\x00" * 28)
    assert len(vdbvec_header) == 64
    files["sample.vdbvec"] = vdbvec_header + bytes(vec_payload)

    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "tests/fixtures/vector_store"
    expected = generate_files()
    if args.check:
        for rel_path, content in expected.items():
            path = root / rel_path
            if not path.exists() or path.read_bytes() != content:
                raise SystemExit(
                    f"VectorStore fixture differs at {rel_path}; regenerate and review the change."
                )
        print("VectorStore fixture reproduces byte for byte.")
    else:
        for rel_path, content in expected.items():
            path = root / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(f"Wrote {len(expected)} fixture files under {root}")


if __name__ == "__main__":
    main()
