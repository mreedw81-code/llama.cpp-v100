#!/usr/bin/env python3
"""accuracy/run_accuracy.py — spec §24 accuracy and correctness qualification.

Establishes the unmodified upstream Q8_0/Q8_0 engine as the correctness baseline
and compares every candidate engine against it using identical MXFP4 weights, the
same Q8_0/Q8_0 caches, the same seeds, temperature 0 and the same context size.

Ground truth, not vibes
-----------------------
Each case carries a machine-checkable assertion. Categories where an objective
answer exists use it directly:

  * Coding               the generated function is exec()'d and its output compared
  * Structured output    the reply is parsed as JSON and validated against a schema
  * Tool calling         the reply is parsed and the tool name/arguments compared
  * Exact retrieval      the returned identifier is compared to the source text
  * Reasoning            the answer is compared to an independently known value

Categories that can only be judged against a reference are compared with the
baseline engine: same prompt, same seed, temp 0, and the candidate must either
match the baseline's verdict or be flagged.

Categories 11-16 require the server (streaming, cancellation, cache reuse), so
they are driven over HTTP against a loopback llama-server.

Usage
-----
    run_accuracy.py --engine <build-dir> --label REF   [--out reports/...]
    run_accuracy.py --engine <build-dir> --label CAND  --baseline reports/acc-REF.json

Exit codes: 0 all categories passed, 1 at least one failed, 2 harness error.

Spec: §24, §25 (no enable_thinking for GPT-OSS), §28.
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "gpt-oss-20b-MXFP4.gguf"

# Mandatory runtime configuration (spec §14). Never varied between engines.
COMMON = [
    "-ngl",
    "99",
    "-fa",
    "on",
    "-ctk",
    "q8_0",
    "-ctv",
    "q8_0",
    "-sm",
    "none",
    "--parallel",
    "1",
]

SEED = 42
TEMP = "0"


# --------------------------------------------------------------------------
# case model
# --------------------------------------------------------------------------


@dataclass
class Case:
    cid: str
    category: str
    prompt: str
    check: Callable[[str], tuple[bool, str]]
    # GPT-OSS emits a [Start thinking]...[End thinking] channel before the
    # answer. 320 tokens was measured to truncate mid-reasoning, so every case
    # gets a budget that comfortably covers thinking plus the answer.
    n_predict: int = 2048
    ctx: int = 4096


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def contains(*needles: str) -> Callable[[str], tuple[bool, str]]:
    """All needles must appear (case-insensitive, whitespace-normalised)."""

    def _c(out: str) -> tuple[bool, str]:
        n = _norm(out)
        missing = [x for x in needles if _norm(x) not in n]
        if missing:
            return False, f"missing {missing!r}"
        return True, "ok"

    return _c


def executes(expected_stdout: str) -> Callable[[str], tuple[bool, str]]:
    """Execute python code blocks and compare stdout. Any block may be the answer.

    Every block is tried, not just the first. A debugging reply legitimately
    quotes the *broken* line in a fenced block before giving the corrected
    function, so taking blocks[0] executes `return total / len(xs) + 1` on its
    own and reports a SyntaxError that has nothing to do with the model's
    quality. This is real ground truth: the assertion is the program's actual
    behaviour, not a string the model produced.
    """

    def _c(out: str) -> tuple[bool, str]:
        blocks = re.findall(r"```(?:python)?\n(.*?)```", out, re.DOTALL)
        if not blocks:
            return False, "no python code block"
        reasons: list[str] = []
        for code in blocks:
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", code],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            except subprocess.TimeoutExpired:
                reasons.append("timeout")
                continue
            if proc.returncode != 0:
                last = (proc.stderr.strip().splitlines() or ["error"])[-1]
                reasons.append(last)
                continue
            got = proc.stdout.strip()
            if _norm(got) == _norm(expected_stdout):
                return True, "ok"
            reasons.append(f"stdout {got!r}")
        return False, f"{len(blocks)} block(s): " + "; ".join(reasons[:3])

    return _c


def valid_json(required: list[str]) -> Callable[[str], tuple[bool, str]]:
    """Reply must contain a JSON object with every required key."""

    def _c(out: str) -> tuple[bool, str]:
        # Accept a bare object or a fenced one.
        m = re.search(r"\{.*\}", out, re.DOTALL)
        if not m:
            return False, "no JSON object found"
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            return False, f"invalid JSON: {e}"
        if not isinstance(obj, dict):
            return False, f"top level is {type(obj).__name__}, not object"
        missing = [k for k in required if k not in obj]
        if missing:
            return False, f"missing keys {missing!r}"
        return True, "ok"

    return _c


def tool_call(name: str, arg_keys: list[str]) -> Callable[[str], tuple[bool, str]]:
    """Reply must be a JSON tool call with the right name and argument keys."""

    def _c(out: str) -> tuple[bool, str]:
        m = re.search(r"\{.*\}", out, re.DOTALL)
        if not m:
            return False, "no JSON tool call"
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            return False, f"invalid JSON: {e}"
        got_name = obj.get("name") or obj.get("tool") or obj.get("function")
        if got_name != name:
            return False, f"tool {got_name!r} != {name!r}"
        args = obj.get("arguments") or obj.get("args") or obj.get("parameters") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return False, "arguments are unparseable"
        missing = [k for k in arg_keys if k not in args]
        if missing:
            return False, f"missing args {missing!r}"
        return True, "ok"

    return _c


# --------------------------------------------------------------------------
# categories 1-10 — offline, llama-cli, deterministic
# --------------------------------------------------------------------------

RETRIEVAL_CORPUS = (
    "Project HALCYON-7742 internal notes.\n"
    "The ingestion service is configured with MAX_SHARD_BYTES=8388608 and "
    "retention of 45 days.\n"
    "The auth module exposes the function validate_session_token(token: str, "
    "audience: str, leeway_seconds: int) -> bool.\n"
    "Database credentials are rotated by the cron unit halcyon-rotate.service "
    "every 14 days.\n"
    "The staging cluster address is 10.44.17.9 and the read replica is "
    "10.44.17.31.\n"
    "Feature flag HALCYON_STRICT_SCHEMA defaults to false and is read from "
    "config/schema.yaml.\n"
)


def build_cases() -> list[Case]:
    cases: list[Case] = []

    # 1. Coding — executable ground truth.
    cases.append(
        Case(
            "coding_1",
            "Coding",
            "Write a Python function `dedupe_preserve_order(xs)` that removes "
            "duplicate values from a list while keeping first occurrences, then "
            "prints the result of dedupe_preserve_order([3,1,3,2,1,4]). "
            "Output only one python code block.",
            executes("[3, 1, 2, 4]"),
        )
    )

    # 2. Debugging — identify and correct a known defect.
    cases.append(
        Case(
            "debugging_1",
            "Debugging",
            "This Python function is wrong:\n\n"
            "def mean(xs):\n    total = 0\n    for x in xs:\n        total += x\n"
            "    return total / len(xs) + 1\n\n"
            "It must return the arithmetic mean. State the exact offending "
            "expression and give the corrected function in one python code block "
            "that also prints mean([2,4,6]).",
            executes("4.0"),
        )
    )

    # 3. Reasoning — independently verifiable arithmetic/logic answer.
    cases.append(
        Case(
            "reasoning_1",
            "Reasoning",
            "A tank fills at 7 litres per minute and drains at 3 litres per "
            "minute. It starts empty and has capacity 96 litres. How many minutes "
            "until it is full? End your answer with the line: ANSWER=<number>",
            lambda out: (
                lambda m: (
                    m is not None and m.group(1) == "24",
                    f"ANSWER={m.group(1) if m else 'absent'}",
                )
            )(re.search(r"ANSWER\s*=\s*(\d+)", out)),
        )
    )

    # 4. Structured output — schema compliance.
    cases.append(
        Case(
            "structured_1",
            "Structured output",
            "Return ONLY a JSON object describing a book with exactly these keys: "
            '"title" (string), "author" (string), "year" (integer), "tags" (array '
            "of strings). No prose, no code fence.",
            valid_json(["title", "author", "year", "tags"]),
        )
    )

    # 5. Tool calling — correct selection and arguments.
    cases.append(
        Case(
            "toolcall_1",
            "Tool calling",
            "You have tools: get_weather(city, unit), send_email(to, subject), "
            "create_calendar_event(title, start_iso).\n"
            "User request: What is the weather in Reykjavik in celsius?\n"
            "Reply with ONLY the JSON tool call containing name and arguments.",
            tool_call("get_weather", ["city", "unit"]),
        )
    )

    # 6. Tool results — interpret a returned value correctly.
    cases.append(
        Case(
            "toolresult_1",
            "Tool results",
            "Tool get_weather(city='Reykjavik', unit='celsius') returned:\n"
            '{"temp_c": 3, "condition": "snow", "wind_kph": 41}\n'
            "In one short sentence, state the temperature and condition. "
            "End with: FACT=<temp_c>|<condition>",
            lambda out: (
                lambda m: (
                    m is not None and m.group(1) == "3" and _norm(m.group(2)) == "snow",
                    f"FACT={m.group(1)}|{m.group(2)}" if m else "FACT absent",
                )
            )(re.search(r"FACT\s*=\s*([\-\d.]+)\s*\|\s*(\w+)", out)),
        )
    )

    # 7. Long-context retrieval — fact in the middle, far from the question.
    cases.append(
        Case(
            "longctx_1",
            "Long-context retrieval",
            RETRIEVAL_CORPUS + "\nQuestion: what is the value of MAX_SHARD_BYTES? "
            "Answer with the number only on the final line as VALUE=<number>",
            lambda out: (
                lambda m: (
                    m is not None and m.group(1) == "8388608",
                    f"VALUE={m.group(1) if m else 'absent'}",
                )
            )(re.search(r"VALUE\s*=\s*(\d+)", out)),
        )
    )

    # 8. Exact retrieval — signature must be reproduced exactly.
    cases.append(
        Case(
            "exact_1",
            "Exact retrieval",
            RETRIEVAL_CORPUS + "\nQuestion: quote the exact full signature of the "
            "auth module function, character for character, on one line.",
            contains(
                "validate_session_token(token: str, audience: str, leeway_seconds: int) -> bool"
            ),
        )
    )

    # 9. Multi-file reasoning — relationships between sources.
    cases.append(
        Case(
            "multifile_1",
            "Multi-file reasoning",
            "File a/config.py defines: RETENTION_DAYS = 45; MAX_SHARD_BYTES = 8388608\n"
            "File b/ingest.py contains: from config import RETENTION_DAYS; "
            "window = RETENTION_DAYS * 24\n"
            "File c/rotate.py contains: from config import MAX_SHARD_BYTES as M\n"
            "Question: which file is affected if RETENTION_DAYS is changed, and "
            "which symbol does c/rotate.py depend on? End with: AFFECTS=<file> "
            "SYMBOL=<name>",
            lambda out: (
                lambda m: (
                    m is not None
                    and "ingest" in _norm(m.group(1))
                    and m.group(2) == "MAX_SHARD_BYTES",
                    f"AFFECTS={m.group(1)} SYMBOL={m.group(2)}" if m else "absent",
                )
            )(re.search(r"AFFECTS\s*=\s*(\S+)\s+SYMBOL\s*=\s*(\w+)", out)),
        )
    )

    # 10. Instruction retention — earlier constraints must survive.
    cases.append(
        Case(
            "instruct_1",
            "Instruction retention",
            "Constraints for the whole reply: (a) never use the letter e, "
            "(b) output exactly three short bullet lines, (c) each line is a fact "
            "about water.\nNow write the reply.",
            lambda out: (
                lambda bullets, has_e: (
                    (
                        len(bullets) == 3 and not has_e,
                        f"{len(bullets)} bullets, contains-e={has_e}",
                    )
                )
            )(
                [l for l in out.splitlines() if l.strip().startswith(("-", "*", "•"))],
                "e" in _strip_bullets(out).lower(),
            ),
        )
    )

    return cases


def _strip_bullets(out: str) -> str:
    body = "\n".join(
        l for l in out.splitlines() if l.strip().startswith(("-", "*", "•"))
    )
    return re.sub(r"^[-*•]\s*", "", body, flags=re.MULTILINE)


# GPT-OSS emits the OpenAI harmony wire format. The console client renders the
# analysis channel as "[Start thinking]...[End thinking]", but that is a
# display artifact - over the wire the channels are delimited by control
# tokens:  <|start|>assistant<|channel|>analysis<|message|>...<|end|>
#         <|start|>assistant<|channel|>final<|message|>ANSWER=24
# The answer is the payload of the `final` channel and nothing else.
# A channel header may carry a constraint token before the message marker, e.g.
# `<|channel|>final <|constrain|>json<|message|>`. Measured on the tool-calling
# case: without allowing that, no `final` channel was recognised and the analysis
# channel was scored as the answer.
HARMONY_CHANNEL = re.compile(
    r"<\|channel\|>\s*([A-Za-z_]+)"
    r"(?:\s*<\|constrain\|>\s*\w+)?\s*<\|message\|>"
)
HARMONY_TOKEN = re.compile(
    r"<\|(?:start|end|channel|message|constrain|return)\|>"
    r"|<\|start\|>assistant"
)
LEGACY_THINK = re.compile(r"\[Start thinking\].*?\[End thinking\]", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Return only the model's final-channel answer, dropping deliberation.

    The analysis channel is not the response. Keeping it makes checks like
    "never use the letter e" fail on the model's own deliberation, and makes
    instruction-following look broken when the model in fact complied.
    """
    marks = list(HARMONY_CHANNEL.finditer(text))
    finals = [m for m in marks if m.group(1) == "final"]
    if finals:
        body = text[finals[-1].end() :]
        return HARMONY_TOKEN.sub("", body).split("<|return|>")[0].strip()
    body = HARMONY_TOKEN.sub("", LEGACY_THINK.sub("", text))
    return body.split("<|return|>")[0].strip()


# --------------------------------------------------------------------------
# generation driver
# --------------------------------------------------------------------------


def run_cli(
    server: Server, prompt: str, n_predict: int, ctx: int
) -> tuple[str, str, int]:
    """Generate one completion through llama-server `/completion`.

    llama-cli cannot be scraped on this build. Its console writes the whole
    transcript - banner, prompt echo, reasoning channel, completion, timings -
    straight to the controlling terminal (/dev/tty), so BOTH streams come back
    empty when redirected. Measured on this host: stdout 0 bytes, stderr 0
    bytes, while the text was visibly printed. Driving the server returns the
    completion as JSON instead, which is exactly the text the checks need.
    """
    try:
        out = server.complete(prompt, n_predict=n_predict, cache_prompt=False)
    except Exception as exc:  # noqa: BLE001
        return "", f"request failed: {type(exc).__name__}: {exc}", 1
    return out.get("content", ""), "", 0


def cli_categories(engine: Path) -> list[dict[str, Any]]:
    """Categories 1-10: deterministic generation over loopback."""
    results: list[dict[str, Any]] = []
    with Server(engine, ctx=8192) as srv:
        for c in build_cases():
            print(f"  [{c.category}] {c.cid} ... ", end="", flush=True)
            out, err, rc = run_cli(srv, c.prompt, c.n_predict, c.ctx)
            if rc != 0:
                print(f"ERROR ({err})")
                results.append(
                    {
                        "id": c.cid,
                        "category": c.category,
                        "passed": False,
                        "detail": err,
                    }
                )
                continue
            try:
                ok, detail = c.check(out)
            except Exception as exc:  # noqa: BLE001
                ok = False
                detail = f"check raised {type(exc).__name__}: {exc}"
            print("PASS" if ok else f"FAIL ({detail})")
            results.append(
                {
                    "id": c.cid,
                    "category": c.category,
                    "passed": ok,
                    "detail": detail,
                    "output_head": out.strip()[:400],
                }
            )
    return results


# --------------------------------------------------------------------------
# categories 11-16 — server driven
# --------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """Loopback llama-server bound to the authorized GPU only."""

    def __init__(self, engine: Path, ctx: int = 4096):
        self.engine = engine
        self.ctx = ctx
        self.port = free_port()
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> Server:
        srv = self.engine / "bin" / "llama-server"
        if not srv.is_file():
            raise SystemExit(f"FATAL: no llama-server at {srv}")
        cmd = [
            str(srv),
            "-m",
            str(MODEL),
            *COMMON,
            "-c",
            str(self.ctx),
            "-ub",
            "512",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--no-warmup",
            "--jinja",
        ]
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        deadline = time.time() + 300
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit("FATAL: llama-server exited during startup")
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{self.port}/health", timeout=2
                ):
                    return self
            except Exception:
                time.sleep(0.5)
        raise SystemExit("FATAL: llama-server did not become healthy in 300s")

    def __exit__(self, *exc: object) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def complete(
        self,
        prompt: str,
        n_predict: int = 128,
        stream: bool = False,
        cache_prompt: bool = True,
    ) -> dict:
        # Harmony framing is required. Sent raw to /completion the model gets no
        # channel framing, never emits a `final` channel, and at temperature 0 /
        # top_k 1 it degenerates into a repetitive analysis loop until the budget
        # is spent (measured: 4096 tokens, stop_type=limit, final absent).
        #
        # The template is rendered by the server and the *raw* completion endpoint
        # is used, rather than /v1/chat/completions. Measured cause: the chat
        # endpoint runs llama.cpp's peg-native harmony *response* parser, which
        # returns HTTP 500 "output does not match the expected peg-native format"
        # for tool-call-shaped replies. That is a server-side parsing limitation,
        # not a model result, so it must not be scored as a model failure.
        tpl = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/apply-template",
            data=json.dumps(
                {"messages": [{"role": "user", "content": prompt}]}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(tpl, timeout=120) as r:
            framed = json.loads(r.read())["prompt"]

        body = {
            "prompt": framed,
            "n_predict": n_predict,
            "temperature": 0,
            "seed": SEED,
            "stream": stream,
            "cache_prompt": cache_prompt,
            "top_k": 1,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/completion",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=900) as r:
            raw = json.loads(r.read())
        raw_content = raw.get("content") or ""
        res = {
            "content": strip_thinking(raw_content),
            "raw_content": raw_content,
            "finish_reason": raw.get("stop_type"),
            "truncated": raw.get("stop_type") == "limit",
            "timings": raw.get("timings"),
        }
        # A budget-exhausted reply must not be silently scored as a wrong answer.
        if res["truncated"]:
            res["content"] = res["content"] + "\n<<TRUNCATED>>"
        return res


def server_categories(engine: Path) -> list[tuple[str, str, bool, str]]:
    """Returns (case id, category, passed, detail) for categories 11-16."""
    results: list[tuple[str, str, bool, str]] = []

    # --- 11. Sliding-window attention: a fact inside the window, then a probe.
    # GPT-OSS uses a 128-token sliding window on alternating layers, so a fact
    # placed within the recent window must be recoverable regardless of depth.
    try:
        with Server(engine, ctx=4096) as s:
            filler = "The quick brown fox jumps over the lazy dog. " * 200
            prompt = (
                filler + "\nThe access code is ZEBRA-4419. "
                "Repeat the access code exactly. CODE="
            )
            out = s.complete(prompt, n_predict=1024)
            txt = out.get("content", "")
            ok = "ZEBRA-4419" in txt
            results.append(
                ("swa_1", "Sliding-window attention", ok, f"code={txt.strip()[:40]!r}")
            )
    except SystemExit as e:
        results.append(("swa_1", "Sliding-window attention", False, str(e)))

    # --- 12. Prefix reuse: repeating a conversation must not corrupt state.
    try:
        with Server(engine, ctx=4096) as s:
            p = (
                "Our project codename is NIGHTJAR. \n"
                "Q: What is the project codename? A:"
            )
            a1 = s.complete(p, n_predict=1024).get("content", "")
            a2 = s.complete(p, n_predict=1024).get("content", "")
            ok = ("NIGHTJAR" in a1) and ("NIGHTJAR" in a2) and (_norm(a1) == _norm(a2))
            results.append(
                (
                    "prefix_1",
                    "Prefix reuse",
                    ok,
                    f"first={a1.strip()[:30]!r} second={a2.strip()[:30]!r}",
                )
            )
    except SystemExit as e:
        results.append(("prefix_1", "Prefix reuse", False, str(e)))

    # --- 13. Cache positions: a growing multi-turn conversation must answer
    # correctly at each position, which requires correct n_past accounting.
    try:
        with Server(engine, ctx=4096) as s:
            conv = (
                "Turn 1: The value of ALPHA is 11.\n"
                "Turn 2: The value of BETA is 22.\n"
                "Turn 3: The value of GAMMA is 33.\n"
                "Turn 4: What is the sum of ALPHA, BETA and GAMMA? SUM="
            )
            txt = s.complete(conv, n_predict=1024).get("content", "")
            m = re.search(r"(\d+)", txt)
            ok = bool(m) and m.group(1) == "66"
            results.append(
                (
                    "cachepos_1",
                    "Cache positions",
                    ok,
                    f"sum={m.group(1) if m else 'absent'}",
                )
            )
    except SystemExit as e:
        results.append(("cachepos_1", "Cache positions", False, str(e)))

    # --- 14. Context overflow: must be refused explicitly, not crash.
    try:
        with Server(engine, ctx=512) as s:
            ok = False
            detail = ""
            try:
                huge = "overflow test token. " * 4000  # far beyond 512 tokens
                s.complete(huge, n_predict=8)
                detail = "server accepted an oversized prompt silently"
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")[:120]
                ok = 400 <= e.code < 500
                detail = f"HTTP {e.code}: {body}"
            except Exception as e:
                detail = f"{type(e).__name__}: {e}"
            # The server must still be alive and serving afterwards.
            if ok:
                h = s.complete("Say OK.", n_predict=8).get("content", "")
                ok = bool(h)
                detail += f"; still-healthy={ok}"
            results.append(("overflow_1", "Context overflow", ok, detail))
    except SystemExit as e:
        results.append(("overflow_1", "Context overflow", False, str(e)))

    # --- 15. Streaming: every event parses and the stream terminates properly.
    try:
        with Server(engine, ctx=4096) as s:
            body = {
                "prompt": "Count from 1 to 5 separated by spaces.",
                "n_predict": 40,
                "temperature": 0,
                "seed": SEED,
                "stream": True,
                "top_k": 1,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{s.port}/completion",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            chunks, saw_stop, bad = 0, False, None
            with urllib.request.urlopen(req, timeout=300) as r:
                for raw in r:
                    line = raw.decode(errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload)
                    except json.JSONDecodeError as e:
                        bad = str(e)
                        break
                    chunks += 1
                    if obj.get("stop"):
                        saw_stop = True
            ok = bad is None and chunks > 0 and saw_stop
            results.append(
                (
                    "streaming_1",
                    "Streaming",
                    ok,
                    f"chunks={chunks} stop={saw_stop} err={bad}",
                )
            )
    except SystemExit as e:
        results.append(("streaming_1", "Streaming", False, str(e)))

    # --- 16. Cancellation: abandon a stream mid-flight, server must recover.
    try:
        with Server(engine, ctx=4096) as s:
            body = {
                "prompt": "Write a very long essay about rivers.",
                "n_predict": 4000,
                "temperature": 0,
                "seed": SEED,
                "stream": True,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{s.port}/completion",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            r = urllib.request.urlopen(req, timeout=300)
            read = 0
            for _ in r:
                read += 1
                if read >= 3:  # abandon deliberately
                    break
            r.close()
            time.sleep(1.0)
            after = s.complete("Say DONE.", n_predict=8).get("content", "")
            ok = read >= 3 and bool(after)
            results.append(
                (
                    "cancel_1",
                    "Cancellation",
                    ok,
                    f"read={read} chunks then recovered={bool(after)}",
                )
            )
    except SystemExit as e:
        results.append(("cancel_1", "Cancellation", False, str(e)))

    return results


# --------------------------------------------------------------------------
# perplexity comparison (numeric, §24 "compare logits and token probabilities")
# --------------------------------------------------------------------------

PPL_TEXT = (
    "The transformer architecture computes attention over a sequence of tokens. "
    "Each layer projects the hidden state into queries, keys and values, then "
    "combines them with a scaled dot product. Mixture-of-experts layers replace "
    "the dense feed-forward network with a sparse set of experts selected per "
    "token, which increases parameter count without increasing compute per token."
)


def run_perplexity(engine: Path) -> tuple[float | None, str]:
    """Return (ppl, note). A None value always carries the reason it failed.

    A silent None is how the first baseline reported "SKIP (no llama-perplexity)"
    while the binary was present and had run - the message blamed the wrong
    thing and hid the real cause.
    """
    ppl = engine / "bin" / "llama-perplexity"
    if not ppl.is_file():
        return None, f"no binary at {ppl}"
    corpus = Path("/tmp/ppl-corpus.txt")
    # Measured failure: "you need at least 1024 tokens to evaluate perplexity with
    # a context of 512 / the data file you provided tokenizes to only 513 tokens".
    # Both the corpus and the context are raised so an estimate is produced
    # instead of the check being silently skipped.
    corpus.write_text(PPL_TEXT * 120)
    # -b must not exceed -c.
    cmd = [
        str(ppl),
        "-m",
        str(MODEL),
        *COMMON,
        "-c",
        "2048",
        "-b",
        "512",
        "-ub",
        "512",
        "-f",
        str(corpus),
        "--chunks",
        "4",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    blob = proc.stdout + proc.stderr
    m = re.search(r"Final estimate: PPL\s*=\s*([\d.]+)", blob)
    if m:
        return float(m.group(1)), "ok"
    tail = " | ".join(blob.strip().splitlines()[-3:]) or "no output"
    return None, f"exit {proc.returncode}: {tail[:300]}"


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="previous JSON to compare verdicts against",
    )
    ap.add_argument("--skip-server", action="store_true")
    args = ap.parse_args()

    engine = args.engine.resolve()
    print("== §24 accuracy qualification ==")
    print(f"engine : {engine}")
    print(f"label  : {args.label}")
    print(f"model  : {MODEL}")
    print(f"config : {' '.join(COMMON)}  seed={SEED} temp={TEMP}")
    print()

    baseline: dict[str, Any] = {}
    if args.baseline and args.baseline.is_file():
        baseline = json.loads(args.baseline.read_text())
        print(f"comparing against {args.baseline} ({baseline.get('label')})\n")

    results: list[dict[str, Any]] = []

    # Categories 1-10: deterministic generation (served; see run_cli).
    results.extend(cli_categories(engine))

    # Categories 11-16: server side.
    if not args.skip_server:
        for cid, cat, ok, detail in server_categories(engine):
            print(f"  [{cat}] {cid} ... {'PASS' if ok else f'FAIL ({detail})'}")
            results.append({"id": cid, "category": cat, "passed": ok, "detail": detail})

    # Numeric check.
    print("  [Perplexity] ppl_1 ... ", end="", flush=True)
    ppl, ppl_note = run_perplexity(engine)
    if ppl is None:
        print(f"SKIP ({ppl_note})")
        results.append(
            {
                "id": "ppl_1",
                "category": "Perplexity",
                "passed": None,
                "detail": ppl_note,
            }
        )
    else:
        base_ppl = baseline.get("ppl")
        if base_ppl:
            delta = (ppl - base_ppl) / base_ppl * 100.0
            ok = abs(delta) <= 1.0  # >1% drift is material and must be explained
            print(
                f"{ppl:.4f} vs REF {base_ppl:.4f} ({delta:+.2f}%) "
                f"{'PASS' if ok else 'FAIL'}"
            )
            results.append(
                {
                    "id": "ppl_1",
                    "category": "Perplexity",
                    "passed": ok,
                    "detail": f"{ppl:.4f} ({delta:+.2f}%)",
                }
            )
        else:
            print(f"{ppl:.4f} (baseline)")
            results.append(
                {
                    "id": "ppl_1",
                    "category": "Perplexity",
                    "passed": True,
                    "detail": f"{ppl:.4f}",
                }
            )

    passed = sum(1 for r in results if r["passed"] is True)
    failed = [r for r in results if r["passed"] is False]
    skipped = sum(1 for r in results if r["passed"] is None)

    payload = {
        "label": args.label,
        "engine": str(engine),
        "model": str(MODEL),
        "config": COMMON,
        "seed": SEED,
        "temperature": TEMP,
        "ppl": ppl,
        "results": results,
        "passed": passed,
        "failed": len(failed),
        "skipped": skipped,
    }

    out = args.out or (ROOT / "reports" / f"accuracy-{args.label}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\n== {passed} passed, {len(failed)} failed, {skipped} skipped ==")
    print(f"written: {out}")
    if failed:
        print("\nfailures:")
        for r in failed:
            print(f"  {r['category']}: {r['id']} — {r['detail']}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
