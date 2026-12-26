#!/usr/bin/env python3
"""gguf-bytes.py — exact per-tensor byte accounting for the decode roofline.

Spec §20 requires profiling the actual runtime rather than assuming which kernel
matters. The companion `bench/bw_roofline` measures how fast this GPU can stream
weights; this script measures how many bytes a single generated token must
stream. Together they give a hard upper bound on batch-1 decode:

    tok/s_max = stream_read_GB/s / bytes_per_token_GB

Nothing is loaded or dequantized — only the GGUF header/tensor table is read, so
this is safe to run at any time and cannot perturb a benchmark.

Usage:
    python3 bench/gguf-bytes.py models/gpt-oss-20b-MXFP4.gguf [--top N]
"""

import struct
import sys
from collections import defaultdict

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

# (elements per block, bytes per block) for the types present in this file.
BLOCK = {
    0: (1, 4),  # F32
    1: (1, 2),  # F16
    2: (32, 18),  # Q4_0
    3: (32, 20),  # Q4_1
    8: (32, 34),  # Q8_0
    12: (256, 144),  # Q4_K
    14: (256, 210),  # Q6_K
    39: (32, 17),  # MXFP4: 16 bytes of E2M1 + 1 byte ue8m0 scale per 32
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
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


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
        for _ in range(rd(f, "<Q")):
            skip_val(f, et)
    else:
        raise SystemExit(f"unknown metadata type {t}")


def nbytes(dims, ttype):
    per, size = BLOCK[ttype]
    n = 1
    for d in dims:
        n *= d
    if n % per:
        raise SystemExit(f"element count {n} not a multiple of block {per}")
    return (n // per) * size, n


def main(argv):
    path = argv[1] if len(argv) > 1 else "models/gpt-oss-20b-MXFP4.gguf"
    top = 15
    if "--top" in argv:
        top = int(argv[argv.index("--top") + 1])

    tensors = []
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        rd(f, "<I")
        n_tensors = rd(f, "<Q")
        for _ in range(rd(f, "<Q")):
            rstr(f)
            skip_val(f, rd(f, "<I"))
        for _ in range(n_tensors):
            name = rstr(f)
            dims = [rd(f, "<Q") for _ in range(rd(f, "<I"))]
            ttype = rd(f, "<I")
            rd(f, "<Q")  # offset, unused: sizes are derived from dims+type
            b, n = nbytes(dims, ttype)
            tensors.append((name, ttype, dims, b, n))

    total = sum(t[3] for t in tensors)
    by_type = defaultdict(int)
    by_type_n = defaultdict(int)
    for _, ttype, _, b, n in tensors:
        by_type[ttype] += b
        by_type_n[ttype] += n

    print(f"file        : {path}")
    print(f"tensors     : {len(tensors)}")
    print(f"total       : {total} bytes  ({total / 2**30:.2f} GiB)")
    print()
    print(f"{'type':8s} {'count':>6s} {'bytes':>14s} {'GiB':>8s} {'params':>14s}")
    for ttype in sorted(by_type, key=lambda k: -by_type[k]):
        print(
            f"{TYPE_NAMES.get(ttype, ttype):8s} "
            f"{sum(1 for x in tensors if x[1] == ttype):6d} "
            f"{by_type[ttype]:14d} {by_type[ttype] / 2**30:8.2f} {by_type_n[ttype]:14,}"
        )

    # Split expert tensors from shared/dense ones. Only expert tensors are read
    # partially (n_expert_used of n_expert); everything else is read every token.
    def is_expert(name):
        return "exps" in name or "expert" in name

    exps = [t for t in tensors if is_expert(t[0])]
    rest = [t for t in tensors if not is_expert(t[0])]
    exp_bytes = sum(t[3] for t in exps)
    rest_bytes = sum(t[3] for t in rest)

    print()
    print(
        f"expert tensors        : {len(exps):4d}  {exp_bytes:14d} bytes  "
        f"({exp_bytes / 2**30:.2f} GiB)"
    )
    print(
        f"shared/dense tensors  : {len(rest):4d}  {rest_bytes:14d} bytes  "
        f"({rest_bytes / 2**30:.2f} GiB)"
    )

    print()
    print(f"{'largest tensors':40s} {'type':8s} {'dims':28s} {'MiB':>9s}")
    for name, ttype, dims, b, _ in sorted(tensors, key=lambda t: -t[3])[:top]:
        d = "x".join(str(x) for x in dims)
        print(f"{name:40s} {TYPE_NAMES.get(ttype, ttype):8s} {d:28s} {b / 2**20:9.2f}")

    # Expert routing: GPT-OSS-20B activates 4 of 32 experts per token per layer.
    for used, total_e in ((4, 32),):
        active = exp_bytes * used / total_e
        per_tok = rest_bytes + active
        print()
        print(
            f"=== bytes streamed per generated token "
            f"({used} of {total_e} experts active) ==="
        )
        print(f"  expert weights      : {active / 2**20:9.1f} MiB")
        print(f"  shared/dense weights: {rest_bytes / 2**20:9.1f} MiB")
        print("  KV cache (per token, ctx-independent increment) is extra")
        print(
            f"  TOTAL per token     : {per_tok / 2**20:9.1f} MiB "
            f"({per_tok / 2**30:.3f} GiB)"
        )
        print()
        print(f"  {'GB/s':>8s}  {'tok/s ceiling':>14s}  {'%=roofline':>11s}")
        for gbs in (823.9, 700.0, 600.0, 500.0, 400.0, 300.0):
            print(
                f"  {gbs:8.1f}  {gbs * 1e9 / per_tok:14.1f}  {gbs / 823.9 * 100:10.0f}%"
            )


if __name__ == "__main__":
    main(sys.argv)
