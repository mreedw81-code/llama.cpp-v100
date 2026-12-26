#!/usr/bin/env python3
"""Enumerate GGUF tensor types without loading weights (spec 17 investigation)."""

import struct
import sys
from collections import Counter

TYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
}

READERS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    8: "<s",
    9: "<s",
    10: "<Q",
    11: "<q",
    12: "<d",
}


def rd(f, fmt):
    n = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(n))[0]


def rstr(f):
    n = rd(f, "<Q")
    return f.read(n).decode("utf-8", "replace")


def skip_val(f, t):
    if t in (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12):
        rd(f, READERS[t])
    elif t == 8:
        rstr(f)
    elif t == 9:
        et = rd(f, "<I")
        n = rd(f, "<Q")
        for _ in range(n):
            skip_val(f, et)
    else:
        raise SystemExit(f"unknown metadata type {t}")


def main(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        ver = rd(f, "<I")
        n_tensors = rd(f, "<Q")
        n_kv = rd(f, "<Q")
        for _ in range(n_kv):
            rstr(f)
            skip_val(f, rd(f, "<I"))
        counts = Counter()
        bytes_by = Counter()
        ex_names = {}
        for _ in range(n_tensors):
            name = rstr(f)
            n_dims = rd(f, "<I")
            dims = [rd(f, "<Q") for _ in range(n_dims)]
            ttype = rd(f, "<I")
            off = rd(f, "<Q")
            counts[ttype] += 1
            ex_names.setdefault(ttype, name)
        print(f"gguf version : {ver}")
        print(f"tensors      : {n_tensors}")
        print(f"{'type':10s} {'count':>6s}  example")
        for t, c in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"{TYPE_NAMES.get(t, str(t)):10s} {c:6d}  {ex_names[t]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "models/gpt-oss-20b-MXFP4.gguf")
