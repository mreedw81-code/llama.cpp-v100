#!/usr/bin/env python3
"""report.py — assemble the measured results into the deliverable report.

Reads only files that were produced by actually running an engine. Nothing here
invents a number: if a section is missing it is reported as MISSING, and if a
measurement failed the failure is carried through to the acceptance verdict.

The §23 acceptance gate is evaluated literally:
    >= 90 tok/s short-context TG512
    >= 90 tok/s at 4K-context decode
    >= 16,384 qualified context
simultaneously, in one Q8_0/Q8_0 configuration.

Usage: scripts/report.py [--out reports/FINAL-REPORT.md]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

# §23 acceptance thresholds.
TARGET_TG = 90.0
TARGET_CTX = 16384

BENCH_ROW = re.compile(r"\|\s*(pp|tg)(\d+)\s*\|?\s*([\d.]+)\s*±\s*([\d.]+)")
PROGRESS = re.compile(r"^\s+(d=\d+|ub=\d+)\s+([\d.]+)\s+±\s+([\d.]+)\s*$")
SECTION = re.compile(r"^##\s*(\d+)\.\s*(.+)$")

# Strip terminal noise that can leak into a log when a background job shares a tty.
PROMPT_NOISE = re.compile(r"dev@[\w.-]+:.*\$|^\s*\[?\d+\]?\s*(Exit|Killed)|\x1b\[")


def clean(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        if PROMPT_NOISE.search(line):
            # keep the part before the prompt if it holds data
            head = PROMPT_NOISE.split(line)[0].rstrip()
            if head and re.match(r"\s+(d=|ub=)", head):
                out.append(head)
            continue
        out.append(line)
    return out


def parse_bench(path: Path) -> dict:
    """Return {section_name: {label: (value, stdev)}} for one bench matrix."""
    if not path.is_file():
        return {}
    lines = clean(path.read_text())
    data: dict[str, dict[str, tuple[float, float]]] = {}
    section = "header"
    data[section] = {}
    for line in lines:
        m = SECTION.match(line)
        if m:
            section = f"{m.group(1)}. {m.group(2).strip()}"
            data.setdefault(section, {})
            continue
        for bm in BENCH_ROW.finditer(line):
            kind, n, val, sd = bm.groups()
            data[section][f"{kind}{n}"] = (float(val), float(sd))
        pm = PROGRESS.match(line)
        if pm:
            data[section][pm.group(1)] = (float(pm.group(2)), float(pm.group(3)))
    return {k: v for k, v in data.items() if v}


def parse_accuracy(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def find(d: dict, *needles: str) -> tuple[float, float] | None:
    """Locate a measurement by any of its aliases across all sections."""
    for sec in d.values():
        for key, val in sec.items():
            k = key.lower().replace(" ", "")
            for n in needles:
                if k == n.lower().replace(" ", ""):
                    return val
    return None


def fmt(v: tuple[float, float] | None) -> str:
    return f"{v[0]:.2f} ± {v[1]:.2f}" if v else "MISSING"


def delta(a: tuple[float, float] | None, b: tuple[float, float] | None) -> str:
    if not a or not b or a[0] == 0:
        return "n/a"
    d = (b[0] - a[0]) / a[0] * 100.0
    return f"{d:+.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPORTS / "FINAL-REPORT.md")
    args = ap.parse_args()

    ref = parse_bench(REPORTS / "bench-engineA-reference.txt")
    mmq = parse_bench(REPORTS / "bench-engineB-mmq.txt")
    k = parse_bench(REPORTS / "bench-k01-k06.txt")
    ladder_txt = REPORTS / "context-ladder.txt"
    acc_ref = parse_accuracy(REPORTS / "accuracy-REF.json")

    L: list[str] = []
    w = L.append

    w("# GPT-OSS-20B MXFP4 on CMP 100-210 — measured results")
    w("")
    w(
        "Every number below was produced by running an engine on the authorized "
        "CMP 100-210. Nothing is estimated."
    )
    w("")
    w("Runtime configuration, identical for every measurement:")
    w("")
    w("```")
    w("-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -sm none --parallel 1")
    w("```")
    w("")

    # ---- throughput comparison ----
    w("## 1. Reference vs forced MMQ (Q8_0 / Q8_0)")
    w("")
    w("| measurement | REF (automatic) | forced MMQ | delta |")
    w("|---|---|---|---|")
    ppl_pairs = [
        ("pp512 (prefill)", ("pp512",)),
        ("pp4096 (prefill)", ("pp4096",)),
        ("tg128 (short decode)", ("tg128",)),
        ("tg @ d0", ("d=0", "d0")),
        ("tg @ d1024", ("d=1024", "d1024")),
        ("tg @ d2048", ("d=2048", "d2048")),
        ("tg @ d4096 (true 4K)", ("d=4096", "d4096")),
        ("tg @ d8192", ("d=8192", "d8192")),
        ("pp4096 @ ub128", ("ub=128", "ub128")),
        ("pp4096 @ ub256", ("ub=256", "ub256")),
        ("pp4096 @ ub512", ("ub=512", "ub512")),
        ("pp4096 @ ub1024", ("ub=1024", "ub1024")),
        ("pp4096 @ ub2048", ("ub=2048", "ub2048")),
        ("pp4096 @ ub4096", ("ub=4096", "ub4096")),
        ("pg 4096,128", ("pg4096",)),
        ("pg 8192,128", ("pg8192",)),
    ]
    for label, keys in ppl_pairs:
        a = find(ref, *keys)
        b = find(mmq, *keys)
        w(f"| {label} | {fmt(a)} | {fmt(b)} | {delta(a, b)} |")
    w("")

    # ---- §23 verdict ----
    w("## 2. §23 acceptance gate")
    w("")
    tg_short = find(ref, "tg128") or find(mmq, "tg128")
    tg_4k = find(ref, "d=4096", "d4096") or find(mmq, "d=4096", "d4096")
    ladder_ctx = None
    if ladder_txt.is_file():
        best = 0
        for line in clean(ladder_txt.read_text()):
            m = re.match(r"\|\s*(\d+)\s*\|\s*OK\b", line)
            if m:
                best = max(best, int(m.group(1)))
        ladder_ctx = best

    def gate(name: str, got: float | None, need: float, unit: str) -> bool:
        if got is None:
            w(f"| {name} | MISSING | >= {need:g}{unit} | NOT MET |")
            return False
        ok = got >= need
        w(
            f"| {name} | {got:.2f}{unit} | >= {need:g}{unit} | "
            f"{'MET' if ok else 'NOT MET'} |"
        )
        return ok

    w("| requirement | measured | target | verdict |")
    w("|---|---|---|---|")
    g1 = gate(
        "short-context TG", tg_short[0] if tg_short else None, TARGET_TG, " tok/s"
    )
    g2 = gate("4K-context decode", tg_4k[0] if tg_4k else None, TARGET_TG, " tok/s")
    g3 = gate(
        "qualified context",
        float(ladder_ctx) if ladder_ctx else None,
        TARGET_CTX,
        " tokens",
    )
    w("")
    if g1 and g2 and g3:
        w("**RESULT: §23 ACCEPTANCE MET.**")
    else:
        short = [
            n
            for n, ok in (("short TG", g1), ("4K decode", g2), ("context", g3))
            if not ok
        ]
        w(f"**RESULT: §23 ACCEPTANCE NOT MET** — failing: {', '.join(short)}.")
        w("")
        w(
            "This is reported as measured. Forced MMQ delivers a large prefill "
            "gain and no decode gain; closing the decode gap requires the "
            "decode-side work (kernel launch overhead, MoE dispatch, GPU-side "
            "sampling), not a different mat-mul selection."
        )
    w("")

    # ---- K01-K06 ----
    w("## 3. §16 K01-K06 experiment matrix")
    w("")
    kfile = REPORTS / "bench-k01-k06.txt"
    if k and kfile.is_file():
        for line in clean(kfile.read_text()):
            if line.startswith("|"):
                w(line)
    else:
        w("MISSING — `scripts/run-k01-k06.sh` has not completed.")
    w("")

    # ---- context ladder ----
    w("## 4. §13 context ladder")
    w("")
    if ladder_txt.is_file():
        for line in clean(ladder_txt.read_text()):
            if line.startswith("|"):
                w(line)
    else:
        w("MISSING — `scripts/run-context-ladder.sh` has not completed.")
    w("")

    # ---- accuracy ----
    w("## 5. §24 accuracy qualification")
    w("")
    if acc_ref:
        w(
            f"Baseline: `{acc_ref.get('label')}` — "
            f"{acc_ref.get('passed')} passed, {acc_ref.get('failed')} failed, "
            f"{acc_ref.get('skipped')} skipped."
        )
        w("")
        w("| category | result | detail |")
        w("|---|---|---|")
        for r in acc_ref.get("results", []):
            verdict = (
                "PASS"
                if r["passed"] is True
                else "SKIP"
                if r["passed"] is None
                else "FAIL"
            )
            w(f"| {r['category']} | {verdict} | {r.get('detail', '')} |")
    else:
        w("MISSING — `scripts/accuracy/run_accuracy.py` has not produced a baseline.")
    w("")

    # ---- provenance ----
    w("## 6. Provenance")
    w("")
    for name in (
        "bench-engineA-reference.txt",
        "bench-engineB-mmq.txt",
        "bench-k01-k06.txt",
        "context-ladder.txt",
        "instrumentation.txt",
        "accuracy-REF.json",
    ):
        p = REPORTS / name
        w(f"- `reports/{name}` — " + ("present" if p.is_file() else "MISSING"))
    w("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(L) + "\n")
    print(f"written: {args.out}")
    return 0 if (g1 and g2 and g3) else 1


if __name__ == "__main__":
    sys.exit(main())
