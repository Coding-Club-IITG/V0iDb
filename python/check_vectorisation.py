#!/usr/bin/env python3
"""Fail when a designated hot loop was not vectorised by the compiler.

Hot loops are marked in the source with a comment on the line before the loop:

    // VDB_HOT_LOOP            checked on every compiler
    // VDB_HOT_LOOP gcc msvc   checked only on the listed compilers

The compiler's vectorisation report is produced by building with
-DVDB_VECTORISATION_REPORT=ON; pass the captured build output as --log.
Recognised success reports (the loop's own source line must be named):

    gcc    file.cpp:L:C: optimized: loop vectorized ...
           file.cpp:L:C: optimized: basic block (part) vectorized ...
    clang  file.cpp:L:C: remark: vectorized loop ...
    msvc   file.cpp(L) : info C5001: loop vectorized
"""

import argparse
import re
import sys
from pathlib import Path

MARKER = re.compile(r"^\s*//\s*VDB_HOT_LOOP((?:[\s,]+(?:gcc|clang|msvc))*)\s*$")
COMPILERS = ("gcc", "clang", "msvc")


def find_hot_loops(source: Path, compiler: str):
    """Return [(loop_line, marker_line)] for markers that apply to `compiler`."""
    lines = source.read_text(encoding="utf-8").splitlines()
    loops = []
    for index, text in enumerate(lines):
        match = MARKER.match(text)
        if not match:
            continue
        only = re.findall(r"gcc|clang|msvc", match.group(1))
        target = index + 1
        while target < len(lines) and (
            not lines[target].strip() or lines[target].lstrip().startswith("//")
        ):
            target += 1
        if target >= len(lines):
            sys.exit(f"{source}:{index + 1}: VDB_HOT_LOOP marker is not followed by code")
        if only and compiler not in only:
            continue
        loops.append((target + 1, index + 1))
    return loops


def vectorised_lines(log: str, source: Path, compiler: str):
    name = re.escape(source.name)
    if compiler == "gcc":
        pattern = rf"{name}:(\d+):\d+: optimized: (?:loop|basic block(?: part)?) vectorized"
    elif compiler == "clang":
        pattern = rf"{name}:(\d+):\d+: remark: vectorized loop"
    else:
        pattern = rf"{name}\((\d+)\)\s*:\s*info C5001"
    return {int(m.group(1)) for m in re.finditer(pattern, log)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--compiler", required=True, choices=COMPILERS)
    parser.add_argument("--log", required=True, type=Path, help="captured build output")
    parser.add_argument("--source", required=True, type=Path, nargs="+")
    args = parser.parse_args()

    log = args.log.read_text(encoding="utf-8", errors="replace")
    failures = 0
    checked = 0
    for source in args.source:
        loops = find_hot_loops(source, args.compiler)
        vectorised = vectorised_lines(log, source, args.compiler)
        if loops and not vectorised:
            print(
                f"{source}: no vectorisation report lines found for {args.compiler}; "
                "was the build run with -DVDB_VECTORISATION_REPORT=ON and the file recompiled?"
            )
            failures += len(loops)
            continue
        for loop_line, marker_line in loops:
            checked += 1
            if loop_line in vectorised:
                print(f"ok    {source}:{loop_line} vectorised ({args.compiler})")
            else:
                print(
                    f"FAIL  {source}:{loop_line} (VDB_HOT_LOOP at line {marker_line}) "
                    f"was not vectorised by {args.compiler}"
                )
                failures += 1
    if checked == 0 and failures == 0:
        print("no VDB_HOT_LOOP markers apply to this compiler", file=sys.stderr)
        return 1
    print(f"{checked} hot loop(s) checked, {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
