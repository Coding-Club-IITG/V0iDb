"""Generate the padding and result-ordering fixture described in docs/fixtures.md."""

import argparse
import math
from pathlib import Path
import random
import struct


def generate():
    seed = 20261025
    rng = random.Random(seed)
    dimensions = [0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 129,
                  33023, 33024, 33025, 2**32 - 1]
    dimensions += [rng.randrange(1, 33025) for _ in range(100)]
    # Include ties, IDs beyond float64 precision, and the maximum supported distance.
    vectors = [[], [0], [1], [1], [255] * 128, [255] * 33024]
    ids = [2**64 - 1, 0, 2**53 + 1, 2**53, 9, 7]
    results = [(id_, sum(component**2 for component in vector))
               for id_, vector in zip(ids, vectors)]
    for id_ in range(10, 110):
        vector = [rng.randrange(256) for _ in range(128)]
        results.append((id_, sum(component**2 for component in vector)))
    rng.shuffle(results)
    expected = sorted(results, key=lambda item: (item[1], item[0]))
    data = bytearray(struct.pack("<8sQII", b"VDBIFC01", seed, len(dimensions), len(results)))
    for dimension in dimensions:
        padded = math.ceil(dimension / 32) * 32 if 1 <= dimension <= 33024 else 0
        data.extend(struct.pack("<II", dimension, padded))
    for id_, distance in results + expected:
        data.extend(struct.pack("<Qi", id_, distance))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/foundation.vdbfixture"
    expected = generate()
    if args.check:
        if not path.exists() or path.read_bytes() != expected:
            raise SystemExit("Foundation fixture differs; regenerate and review the change.")
        print("Foundation fixture reproduces byte for byte.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(expected)
        print(f"Wrote {len(expected)} bytes to {path}")


if __name__ == "__main__":
    main()
