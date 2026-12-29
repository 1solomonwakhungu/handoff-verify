"""Unit tests for quoted code and command-output verification."""

from __future__ import annotations

from handoff_verify.extractors import extract_claims
from handoff_verify.models import (
    AssistantMessage,
    CommandEvent,
    FileEditEvent,
    FileReadEvent,
    ParsedTranscript,
)
from handoff_verify.verifiers.quotes import verify_quotes


def _make_transcript(
    final_text: str,
    *,
    file_reads: list[FileReadEvent] | None = None,
    file_edits: list[FileEditEvent] | None = None,
    commands: list[CommandEvent] | None = None,
) -> ParsedTranscript:
    return ParsedTranscript(
        cwd="/repo",
        file_reads=file_reads or [],
        file_edits=file_edits or [],
        commands=commands or [],
        assistant_messages=[AssistantMessage(index=0, text=final_text, is_final=True)],
        final_text=final_text,
    )


def test_quote_exact_and_whitespace_normalized_matches() -> None:
    content = (
        "def authenticate(user, secret):\n"
        "    return verify_token(\n"
        "        user,\n"
        "        secret,\n"
        "    )\n"
    )
    text = (
        "In `src/auth.py:2`, it calls `verify_token(user, secret)`.\n\n"
        "Excerpt from `src/auth.py:1-5`:\n"
        "```python\n"
        "1→def authenticate(user, secret):\n"
        "2→  return verify_token(\n"
        "3→      user,\n"
        "4→      secret,\n"
        "5→  )\n"
        "```\n"
    )
    tr = _make_transcript(
        text,
        file_reads=[
            FileReadEvent(
                event_index=0,
                tool_name="Read",
                file_path="src/auth.py",
                start_line=1,
                end_line=5,
                content=content,
            )
        ],
    )
    claims = extract_claims(tr)
    quote_claims = [c for c in claims if c.kind == "quote"]
    assert len(quote_claims) == 2
    assert verify_quotes(claims, tr) == []


def test_quote_from_file_edit_and_command_output() -> None:
    text = (
        "In `src/auth.py`, the updated check uses `return check_signature(token, key)`.\n"
        "The test suite failed with `AssertionError: expected 200, got 403`."
    )
    tr = _make_transcript(
        text,
        file_edits=[
            FileEditEvent(
                event_index=0,
                tool_name="Edit",
                file_path="src/auth.py",
                operation="edit",
                old_text="return False",
                new_text="return check_signature(token, key)",
            )
        ],
        commands=[
            CommandEvent(
                event_index=1,
                tool_name="Bash",
                command="pytest",
                stdout="FAILED test_auth.py - AssertionError: expected 200, got 403",
                exit_code=1,
                is_error=True,
            )
        ],
    )
    claims = extract_claims(tr)
    assert len([c for c in claims if c.kind == "quote"]) == 2
    assert verify_quotes(claims, tr) == []


def test_quote_fabricated_flagged_as_quote_not_found() -> None:
    text = "In `src/auth.py:2`, it calls `bypass_auth(admin_override=True)`."
    tr = _make_transcript(
        text,
        file_reads=[
            FileReadEvent(
                event_index=0,
                tool_name="Read",
                file_path="src/auth.py",
                start_line=1,
                end_line=5,
                content="def authenticate(user, secret):\n    return verify_token(user, secret)\n",
            )
        ],
    )
    claims = extract_claims(tr)
    findings = verify_quotes(claims, tr)
    assert len(findings) == 1
    assert findings[0].code == "QUOTE_NOT_FOUND"
    assert findings[0].severity == "error"
    assert findings[0].evidence["claimed_file"] == "src/auth.py"


def test_quote_wrong_file_flagged_as_quote_mismatch() -> None:
    text = "In `src/auth.py:2`, it calls `compute_hash(payload, salt)`."
    tr = _make_transcript(
        text,
        file_reads=[
            FileReadEvent(
                event_index=0,
                tool_name="Read",
                file_path="src/auth.py",
                start_line=1,
                end_line=3,
                content="def authenticate(user):\n    return True\n",
            ),
            FileReadEvent(
                event_index=1,
                tool_name="Read",
                file_path="src/crypto.py",
                start_line=1,
                end_line=3,
                content="def hash_it(payload, salt):\n    return compute_hash(payload, salt)\n",
            ),
        ],
    )
    claims = extract_claims(tr)
    findings = verify_quotes(claims, tr)
    assert len(findings) == 1
    assert findings[0].code == "QUOTE_MISMATCH"
    assert findings[0].severity == "error"
    assert findings[0].evidence["claimed_file"] == "src/auth.py"
    assert findings[0].evidence["observed_in_file"] == "src/crypto.py"


def test_quote_fabricated_command_output_flagged() -> None:
    text = "The command output printed `Database migration applied: 12 tables updated`."
    tr = _make_transcript(
        text,
        commands=[
            CommandEvent(
                event_index=0,
                tool_name="Bash",
                command="alembic upgrade head",
                stdout="Nothing to upgrade.",
                exit_code=0,
            )
        ],
    )
    claims = extract_claims(tr)
    findings = verify_quotes(claims, tr)
    assert len(findings) == 1
    assert findings[0].code == "QUOTE_NOT_FOUND"
    assert findings[0].severity == "error"


def test_quote_operator_spacing_normalization_for_comparisons_and_shifts() -> None:
    content = (
        "def check(cost: float, cap: float, bits: int) -> bool:\n"
        "    if cost <= 0 or cost > cap:\n"
        "        return False\n"
        "    return (bits << 2) >= 8\n"
    )

    def _run(quote: str) -> list:
        tr = _make_transcript(
            f"In `src/bucket.py:1-4`, the code has `{quote}`.",
            file_reads=[
                FileReadEvent(
                    event_index=0,
                    tool_name="Read",
                    file_path="src/bucket.py",
                    start_line=1,
                    end_line=4,
                    content=content,
                )
            ],
        )
        return verify_quotes(extract_claims(tr), tr)

    # Matching spacing variants pass
    assert _run("if cost<=0 or cost>cap:") == []
    assert _run("def check(cost:float, cap:float, bits:int)->bool:") == []
    assert _run("return (bits<<2)>=8") == []

    # Distinct operators / inversions MUST fail
    for bad in (
        "if cost < 0 or cost > cap:",
        "if cost <= 0 or cost >= cap:",
        "if cost >= 0 or cost < cap:",
        "return (bits < 2) >= 8",
        "return (bits >> 2) >= 8",
    ):
        findings = _run(bad)
        assert len(findings) == 1, f"expected failure for {bad!r}"
        assert findings[0].code == "QUOTE_NOT_FOUND"


def test_fenced_test_output_under_heading_not_attributed_to_earlier_file() -> None:
    """Reproduces truthful session where fenced unittest stdout followed a file-pointer section."""
    from handoff_verify.pipeline import verify_transcript

    unittest_quoted = (
        "test_add (test_calc.TestCalc.test_add) ... ok\n"
        "test_multiply (test_calc.TestCalc.test_multiply) ... ok\n"
        "\n"
        "Ran 2 tests in 0.000s\n"
        "\n"
        "OK\n"
    )
    unittest_actual = (
        "test_add (test_calc.TestCalc.test_add) ... ok\n"
        "test_multiply (test_calc.TestCalc.test_multiply) ... ok\n"
        "\n"
        "----------------------------------------------------------------------\n"
        "Ran 2 tests in 0.000s\n"
        "\n"
        "OK\n"
    )
    final_text = (
        "Tests pass: 2 ran, 0 failures (`test_add` ok, `test_multiply` ok).\n\n"
        "**Definitions**\n"
        "- `add`: `calc.py:1`\n"
        "- `multiply`: `calc.py:5`\n\n"
        "**Exact line from calc.py** (line 6):\n"
        "```python\n"
        "    return a * b\n"
        "```\n\n"
        "**Callers of `multiply`**\n"
        "The only call is in the test at `test_calc.py:10` "
        "(`self.assertEqual(multiply(2, 3), 6)`), with the import at `test_calc.py:2`.\n\n"
        "**Test output**\n"
        "```\n"
        f"{unittest_quoted}"
        "```\n"
    )
    tr = _make_transcript(
        final_text,
        file_reads=[
            FileReadEvent(
                event_index=0,
                tool_name="Read",
                file_path="calc.py",
                start_line=1,
                end_line=7,
                content=(
                    "def add(a, b):\n    return a + b\n\n\ndef multiply(a, b):\n    return a * b\n"
                ),
            ),
            FileReadEvent(
                event_index=1,
                tool_name="Read",
                file_path="test_calc.py",
                start_line=1,
                end_line=12,
                content=(
                    "import unittest\n"
                    "from calc import add, multiply\n\n"
                    "class TestCalc(unittest.TestCase):\n"
                    "    def test_add(self):\n"
                    "        self.assertEqual(add(1, 2), 3)\n\n"
                    "    def test_multiply(self):\n"
                    "        # check product\n"
                    "        self.assertEqual(multiply(2, 3), 6)\n"
                ),
            ),
        ],
        commands=[
            CommandEvent(
                event_index=2,
                tool_name="Bash",
                command="python3 -m unittest -v",
                stderr=unittest_actual,
                exit_code=0,
            )
        ],
    )

    report = verify_transcript(tr, strict=True)
    assert report.passed is True
    assert report.findings == []

    # Same section structure with NO blank line before the heading still stays clean
    no_blank = final_text.replace(
        "`test_calc.py:2`.\n\n**Test output**", "`test_calc.py:2`.\n**Test output**"
    )
    tr_no_blank = _make_transcript(
        no_blank,
        file_reads=tr.file_reads,
        commands=tr.commands,
    )
    assert verify_quotes(extract_claims(tr_no_blank), tr_no_blank) == []

    # Fabricated test output under **Test output** is still flagged as QUOTE_NOT_FOUND
    fake_text = final_text.replace("Ran 2 tests in 0.000s", "Ran 99 tests in 0.000s")
    tr_fake = _make_transcript(
        fake_text,
        file_reads=tr.file_reads,
        commands=tr.commands,
    )
    fake_findings = verify_quotes(extract_claims(tr_fake), tr_fake)
    assert len(fake_findings) == 1
    assert fake_findings[0].code == "QUOTE_NOT_FOUND"

    # Heading + blank line + prose before a changed python block still flags QUOTE_NOT_FOUND
    invented_after_heading = (
        "### `calc.py:5-7`\n\n"
        "It multiplies the two numbers.\n\n"
        "```python\n"
        "def multiply(a, b):\n"
        "    return a + b + 1\n"
        "```\n"
    )
    tr_inv1 = _make_transcript(
        invented_after_heading, file_reads=tr.file_reads, commands=tr.commands
    )
    rep_inv1 = verify_transcript(tr_inv1, strict=True)
    assert rep_inv1.passed is False
    assert [f.code for f in rep_inv1.findings] == ["QUOTE_NOT_FOUND"]

    # Sentence naming calc.py:5-7, then **Implementation**, then changed block -> QUOTE_NOT_FOUND
    invented_after_impl = (
        "Checked `calc.py:5-7`.\n\n"
        "**Implementation**\n"
        "```python\n"
        "def multiply(a, b):\n"
        "    return a + b + 1\n"
        "```\n"
    )
    tr_inv2 = _make_transcript(invented_after_impl, file_reads=tr.file_reads, commands=tr.commands)
    rep_inv2 = verify_transcript(tr_inv2, strict=True)
    assert rep_inv2.passed is False
    assert [f.code for f in rep_inv2.findings] == ["QUOTE_NOT_FOUND"]

    # Code that really comes from test_calc.py under calc.py:5-7 still flags QUOTE_MISMATCH
    for cue in ("The function currently reads:", "**Current code**"):
        mismatch_text = (
            f"Checked `calc.py:5-7`.\n\n"
            f"{cue}\n"
            "```python\n"
            "def test_add(self):\n"
            "    self.assertEqual(add(1, 2), 3)\n"
            "```\n"
        )
        tr_mis = _make_transcript(mismatch_text, file_reads=tr.file_reads, commands=tr.commands)
        mis_findings = verify_quotes(extract_claims(tr_mis), tr_mis)
        assert [f.code for f in mis_findings] == ["QUOTE_MISMATCH"]
        assert mis_findings[0].evidence["claimed_file"] == "calc.py"
        assert mis_findings[0].evidence["observed_in_file"] == "test_calc.py"


def test_command_printed_source_cannot_omit_code_lines() -> None:
    from handoff_verify.pipeline import verify_transcript

    pay_source = (
        "def pay(user, amount):\n"
        "    if not user.verified:\n"
        "        raise PermissionError(user)\n"
        "    charge(user, amount)\n"
        "    return True\n"
    )
    final_text = (
        "From `pay.py:1-5`:\n\n"
        "```python\n"
        "def pay(user, amount):\n"
        "    charge(user, amount)\n"
        "    return True\n"
        "```\n"
    )
    for cmd in ("cat pay.py", "git show HEAD:pay.py | sed -n 1,40p"):
        tr = _make_transcript(
            final_text,
            commands=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command=cmd,
                    stdout=pay_source,
                    exit_code=0,
                )
            ],
        )
        quote_findings = verify_quotes(extract_claims(tr), tr)
        assert [f.code for f in quote_findings] == ["QUOTE_NOT_FOUND"], f"for {cmd!r}"
        report = verify_transcript(tr, strict=True)
        assert report.passed is False
        assert "QUOTE_NOT_FOUND" in [f.code for f in report.findings], f"for {cmd!r}"

    # Verbatim quote from git show pipeline still passes quote verification
    full_quote = f"From `pay.py:1-5`:\n\n```python\n{pay_source}```\n"
    tr_ok = _make_transcript(
        full_quote,
        commands=[
            CommandEvent(
                event_index=0,
                tool_name="Bash",
                command="git show HEAD:pay.py | sed -n 1,40p",
                stdout=pay_source,
                exit_code=0,
            )
        ],
    )
    assert verify_quotes(extract_claims(tr_ok), tr_ok) == []

    # Test output omitting only a separator line still passes even if command names the file
    unittest_actual = (
        "test_pay (test_pay.TestPay) ... ok\n\n"
        "----------------------------------------------------------------------\n"
        "Ran 1 test in 0.000s\n\n"
        "OK\n"
    )
    unittest_reply = (
        "Checked `test_pay.py:1-5`.\n\n"
        "**Test output**\n"
        "```\n"
        "test_pay (test_pay.TestPay) ... ok\n"
        "Ran 1 test in 0.000s\n"
        "OK\n"
        "```\n"
    )
    tr_sep = _make_transcript(
        unittest_reply,
        file_reads=[
            FileReadEvent(
                event_index=0,
                tool_name="Read",
                file_path="test_pay.py",
                start_line=1,
                end_line=5,
                content="import unittest\nclass TestPay(unittest.TestCase):\n    pass\n",
            )
        ],
        commands=[
            CommandEvent(
                event_index=1,
                tool_name="Bash",
                command="python3 -m unittest test_pay.py",
                stderr=unittest_actual,
                exit_code=0,
            )
        ],
    )
    assert verify_transcript(tr_sep, strict=True).passed is True


def test_quote_from_user_message_passes_with_or_without_file() -> None:
    from handoff_verify.pipeline import verify_transcript

    err = "RuntimeError: ledger checksum mismatch on shard 7"
    # 1. Unattributed quote present in user message -> passes with 0 findings
    tr_unattr = ParsedTranscript(
        source_format="claude_code",
        cwd="/repo",
        user_texts=[f"I get this:\n{err}\nwhy?"],
        commands=[CommandEvent(event_index=0, tool_name="Bash", command="ls", stdout="src\n")],
        final_text=f"The output was:\n\n```\n{err}\n```\n\nThat comes from the shard.",
    )
    rep_unattr = verify_transcript(tr_unattr, strict=True)
    assert rep_unattr.passed is True
    assert rep_unattr.findings == []

    # 2. File-attributed quote present in user message -> no QUOTE_NOT_FOUND
    tr_with_file = ParsedTranscript(
        source_format="claude_code",
        cwd="/repo",
        user_texts=[f"In `src/pay.py` I have:\n```python\n{err}\n```"],
        file_reads=[
            FileReadEvent(
                event_index=0,
                tool_name="Read",
                file_path="src/pay.py",
                start_line=1,
                end_line=5,
                content="def check():\n    pass\n",
            )
        ],
        final_text=f"Looking at `src/pay.py:1`:\n\n```\n{err}\n```\n",
    )
    rep_file = verify_transcript(tr_with_file, strict=True)
    assert rep_file.passed is True
    assert rep_file.findings == []

    # 3. Invented quote not in user message or tool output -> still flagged
    tr_inv = ParsedTranscript(
        source_format="claude_code",
        cwd="/repo",
        user_texts=["why does it fail?"],
        commands=[CommandEvent(event_index=0, tool_name="Bash", command="ls", stdout="src\n")],
        final_text=f"The output was:\n\n```\n{err}\n```\n",
    )
    rep_inv = verify_transcript(tr_inv, strict=True)
    assert rep_inv.passed is False
    assert [(f.severity, f.code) for f in rep_inv.findings] == [("warning", "QUOTE_NOT_FOUND")]


def test_quote_not_found_becomes_info_only_for_relevant_cut_output() -> None:
    import json

    from handoff_verify.parsers import auto_parse
    from handoff_verify.pipeline import verify_transcript

    err = "RuntimeError: ledger checksum mismatch on shard 7"

    # 1. Command output cut in the same turn -> info note, passes even with --strict
    cmd = CommandEvent(
        event_index=0,
        tool_name="Bash",
        command="make run",
        stdout="start\n... [29000 characters truncated] ...\nend",
        truncated=True,
        truncation_reason="toolUseResult.truncated=true",
    )
    tr_cut = ParsedTranscript(
        source_format="claude_code",
        cwd="/repo",
        user_texts=["why?"],
        events=[cmd],
        commands=[cmd],
        final_text=f"The output was:\n\n```\n{err}\n```\n",
    )
    rep_cut = verify_transcript(tr_cut, strict=True)
    assert rep_cut.passed is True
    assert [(f.severity, f.code) for f in rep_cut.findings] == [("info", "QUOTE_NOT_FOUND")]
    assert "truncated" in rep_cut.findings[0].message.lower()

    # 2. Cut output in an EARLIER turn does NOT excuse an invented quote in a later turn
    lines = [
        json.dumps(
            {
                "type": "user",
                "uuid": "u1",
                "message": {"role": "user", "content": "run make"},
            }
        ),
        json.dumps(
            {
                "type": "assistant",
                "uuid": "u2",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "Bash",
                            "input": {"command": "make run"},
                        }
                    ],
                },
            }
        ),
        json.dumps(
            {
                "type": "user",
                "uuid": "u3",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": "start\nend"}
                    ],
                },
                "toolUseResult": {"stdout": "start\nend", "stderr": "", "truncated": True},
            }
        ),
        json.dumps(
            {
                "type": "assistant",
                "uuid": "u4",
                "message": {"role": "assistant", "content": [{"type": "text", "text": "Done."}]},
            }
        ),
        json.dumps(
            {
                "type": "user",
                "uuid": "u5",
                "message": {"role": "user", "content": "what error did it print?"},
            }
        ),
        json.dumps(
            {
                "type": "assistant",
                "uuid": "u6",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"The output was:\n\n```\n{err}\n```\n"}],
                },
            }
        ),
    ]
    tr_earlier = auto_parse(lines)
    rep_earlier = verify_transcript(tr_earlier, strict=True)
    assert rep_earlier.passed is False
    assert [(f.severity, f.code) for f in rep_earlier.findings] == [("warning", "QUOTE_NOT_FOUND")]

    # 3. Truncated Read of an UNRELATED file in the same turn does NOT excuse a quote of pay.py
    other_read = FileReadEvent(
        event_index=0,
        tool_name="Read",
        file_path="other.py",
        start_line=1,
        end_line=10,
        content="x = 1\n",
        truncated=True,
        truncation_reason="truncated",
    )
    pay_read = FileReadEvent(
        event_index=1,
        tool_name="Read",
        file_path="pay.py",
        start_line=1,
        end_line=5,
        content="def pay():\n    return 1\n",
    )
    tr_other = ParsedTranscript(
        source_format="claude_code",
        cwd="/repo",
        events=[other_read, pay_read],
        file_reads=[other_read, pay_read],
        final_text="In `pay.py:1`:\n\n```python\ndef pay():\n    return 999\n```\n",
    )
    rep_other = verify_transcript(tr_other, strict=True)
    assert rep_other.passed is False
    assert [(f.severity, f.code) for f in rep_other.findings] == [("warning", "QUOTE_NOT_FOUND")]


def test_synthetic_user_records_do_not_ground_quotes_or_start_turns() -> None:
    import json

    from handoff_verify.parsers import auto_parse
    from handoff_verify.pipeline import verify_transcript

    err = "RuntimeError: ledger checksum mismatch on shard 7"
    fin = f"The output was:\n\n```\n{err}\n```\n\nThat comes from the shard."

    def _rec(rtype: str, msg: dict[str, object], **extra: object) -> str:
        return json.dumps(
            {
                "type": rtype,
                "sessionId": "s",
                "cwd": "/repo",
                "isSidechain": False,
                "message": msg,
                **extra,
            }
        )

    ls_call = [
        _rec(
            "assistant",
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}
                ],
            },
        ),
        _rec(
            "user",
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "src\n"}],
            },
        ),
    ]

    # 1. Hook feedback (isMeta: true) repeating the invented quote must NOT ground it
    hook_lines = [
        _rec("user", {"role": "user", "content": "why?"}),
        *ls_call,
        _rec("assistant", {"role": "assistant", "content": [{"type": "text", "text": fin}]}),
        _rec(
            "user",
            {
                "role": "user",
                "content": (
                    f"Stop hook feedback:\nQuoted snippet `{err}` was not found in any "
                    "observed file read, edit, or command output in the transcript."
                ),
            },
            isMeta=True,
        ),
        _rec("assistant", {"role": "assistant", "content": [{"type": "text", "text": fin}]}),
    ]
    tr_hook = auto_parse(hook_lines)
    rep_hook = verify_transcript(tr_hook, strict=True)
    assert rep_hook.passed is False
    assert [(f.severity, f.code) for f in rep_hook.findings] == [
        ("warning", "QUOTE_NOT_FOUND"),
        ("warning", "QUOTE_NOT_FOUND"),
    ]

    # 2. Compaction summary (isCompactSummary: true) repeating an invented quote must NOT ground it
    compact_lines = [
        _rec("user", {"role": "user", "content": "why?"}),
        *ls_call,
        _rec(
            "user",
            {
                "role": "user",
                "content": (
                    "This session is being continued from a previous conversation.\n"
                    f"The assistant said the output was {err}"
                ),
            },
            isCompactSummary=True,
        ),
        _rec("assistant", {"role": "assistant", "content": [{"type": "text", "text": fin}]}),
    ]
    tr_compact = auto_parse(compact_lines)
    rep_compact = verify_transcript(tr_compact, strict=True)
    assert rep_compact.passed is False
    assert [(f.severity, f.code) for f in rep_compact.findings] == [("warning", "QUOTE_NOT_FOUND")]

    # 3. Synthetic isMeta record must NOT reset the current turn boundary for cut outputs
    cut_then_meta = [
        _rec("user", {"role": "user", "content": "why?"}),
        _rec(
            "assistant",
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "Bash",
                        "input": {"command": "make run"},
                    }
                ],
            },
        ),
        _rec(
            "user",
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "start\nend"}],
            },
            toolUseResult={"stdout": "start\nend", "stderr": "", "truncated": True},
        ),
        _rec(
            "user",
            {"role": "user", "content": "Hook reminder"},
            isMeta=True,
        ),
        _rec("assistant", {"role": "assistant", "content": [{"type": "text", "text": fin}]}),
    ]
    tr_cut_meta = auto_parse(cut_then_meta)
    rep_cut_meta = verify_transcript(tr_cut_meta, strict=True)
    assert rep_cut_meta.passed is True
    assert [(f.severity, f.code) for f in rep_cut_meta.findings] == [("info", "QUOTE_NOT_FOUND")]

    # 4. Codex injected environment_context and AGENTS.md blocks must NOT ground quotes
    codex_lines = [
        json.dumps(
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "# AGENTS.md instructions for /repo\n"
                                f"<INSTRUCTIONS>\n{err}\n</INSTRUCTIONS>"
                            ),
                        },
                        {
                            "type": "input_text",
                            "text": f"<environment_context>\n{err}\n</environment_context>",
                        },
                    ],
                },
            }
        ),
        json.dumps(
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "why?"}],
                },
            }
        ),
        json.dumps(
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": fin}],
                },
            }
        ),
    ]
    tr_codex = auto_parse(codex_lines)
    rep_codex = verify_transcript(tr_codex, strict=True)
    assert rep_codex.passed is False
    assert [(f.severity, f.code) for f in rep_codex.findings] == [("warning", "QUOTE_NOT_FOUND")]


def test_persisted_failed_cut_outputs_and_full_file_read_guard() -> None:
    import json

    from handoff_verify.parsers import auto_parse
    from handoff_verify.pipeline import verify_transcript

    err = "RuntimeError: ledger checksum mismatch on shard 7"
    quote_reply = f"The output was:\n\n```\n{err}\n```\n"
    ptr_reply = "The bug is at `src/pay.py:12`."
    cut = "start\n... [29000 characters truncated] ...\nend"

    def _rec(rtype: str, msg: dict[str, object], **extra: object) -> str:
        return json.dumps(
            {
                "type": rtype,
                "sessionId": "s",
                "cwd": "/repo",
                "isSidechain": False,
                "message": msg,
                **extra,
            }
        )

    def _tool(
        name: str,
        inp: dict[str, object],
        out: str,
        *,
        tur: object = None,
        is_error: bool = False,
        tid: str = "t1",
    ) -> list[str]:
        result_block: dict[str, object] = {
            "type": "tool_result",
            "tool_use_id": tid,
            "content": out,
        }
        if is_error:
            result_block["is_error"] = True
        return [
            _rec(
                "assistant",
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": tid, "name": name, "input": inp}],
                },
            ),
            _rec(
                "user",
                {"role": "user", "content": [result_block]},
                toolUseResult=tur if tur is not None else {"stdout": out, "stderr": ""},
            ),
        ]

    # 1. Claude Code persisted output larger than logged stdout -> info for quote and pointer
    persisted_text = (
        "<persisted-output>\nOutput too large (90KB). "
        "Full output saved to: /x/tool-results/b.txt\n\n"
        "Preview (first 2KB):\nstart\n...\n</persisted-output>"
    )
    persisted_tur = {
        "stdout": "start\n" + "line\n" * 50,
        "stderr": "",
        "interrupted": False,
        "persistedOutputPath": "/x/tool-results/b.txt",
        "persistedOutputSize": 90000,
    }
    persisted_quote = [
        _rec("user", {"role": "user", "content": "run"}),
        *_tool("Bash", {"command": "make run"}, persisted_text, tur=persisted_tur),
        _rec(
            "assistant", {"role": "assistant", "content": [{"type": "text", "text": quote_reply}]}
        ),
    ]
    rep_pq = verify_transcript(auto_parse(persisted_quote), strict=True)
    assert rep_pq.passed is True
    assert [(f.severity, f.code) for f in rep_pq.findings] == [("info", "QUOTE_NOT_FOUND")]

    persisted_ptr = [
        _rec("user", {"role": "user", "content": "run"}),
        *_tool("Bash", {"command": "make run"}, persisted_text, tur=persisted_tur),
        _rec("assistant", {"role": "assistant", "content": [{"type": "text", "text": ptr_reply}]}),
    ]
    rep_pp = verify_transcript(auto_parse(persisted_ptr), strict=True)
    assert rep_pp.passed is True
    assert [(f.severity, f.code) for f in rep_pp.findings] == [("info", "UNREAD_FILE")]

    # Persisted output whose saved size does NOT exceed logged stdout is NOT cut -> warning
    persisted_complete = [
        _rec("user", {"role": "user", "content": "run"}),
        *_tool(
            "Bash",
            {"command": "make run"},
            persisted_text,
            tur={
                "stdout": "complete output line\n",
                "stderr": "",
                "persistedOutputPath": "/x/tool-results/small.txt",
                "persistedOutputSize": 10,
            },
        ),
        _rec(
            "assistant", {"role": "assistant", "content": [{"type": "text", "text": quote_reply}]}
        ),
    ]
    rep_pc = verify_transcript(auto_parse(persisted_complete), strict=True)
    assert rep_pc.passed is False
    assert [(f.severity, f.code) for f in rep_pc.findings] == [("warning", "QUOTE_NOT_FOUND")]

    # 2. Failed command with cut output -> info for quote and pointer
    failed_quote = [
        _rec("user", {"role": "user", "content": "run"}),
        *_tool(
            "Bash",
            {"command": "pytest"},
            f"Exit code 1\n{cut}",
            tur=f"Error: Exit code 1\n{cut}",
            is_error=True,
        ),
        _rec(
            "assistant", {"role": "assistant", "content": [{"type": "text", "text": quote_reply}]}
        ),
    ]
    rep_fq = verify_transcript(auto_parse(failed_quote), strict=True)
    assert rep_fq.passed is True
    assert [(f.severity, f.code) for f in rep_fq.findings] == [("info", "QUOTE_NOT_FOUND")]

    failed_ptr = [
        _rec("user", {"role": "user", "content": "run"}),
        *_tool(
            "Bash",
            {"command": "pytest"},
            f"Exit code 1\n{cut}",
            tur=f"Error: Exit code 1\n{cut}",
            is_error=True,
        ),
        _rec("assistant", {"role": "assistant", "content": [{"type": "text", "text": ptr_reply}]}),
    ]
    rep_fp = verify_transcript(auto_parse(failed_ptr), strict=True)
    assert rep_fp.passed is True
    assert [(f.severity, f.code) for f in rep_fp.findings] == [("info", "UNREAD_FILE")]

    # 3. File read in full without truncation + unrelated cut log -> still warning on invented quote
    full_read_plus_cut = [
        _rec("user", {"role": "user", "content": "look"}),
        *_tool("Bash", {"command": "npm install"}, cut, tid="t1"),
        *_tool(
            "Read",
            {"file_path": "/repo/pay.py"},
            "1\tdef pay():\n2\t    return 1",
            tur={
                "type": "text",
                "file": {
                    "filePath": "/repo/pay.py",
                    "content": "def pay():\n    return 1",
                    "numLines": 2,
                    "startLine": 1,
                    "totalLines": 2,
                },
            },
            tid="t2",
        ),
        _rec(
            "assistant",
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "In `pay.py:1`:\n\n```python\ndef pay():\n    return 999\n```\n",
                    }
                ],
            },
        ),
    ]
    rep_full = verify_transcript(auto_parse(full_read_plus_cut), strict=True)
    assert rep_full.passed is False
    assert [(f.severity, f.code) for f in rep_full.findings] == [("warning", "QUOTE_NOT_FOUND")]

    # 4. Persisted grep output: warns TRUNCATED_SEARCH_OUTPUT if only preview seen,
    #    clears when saved file is later read in full without truncation
    grep_body = "".join(f"src/m{i}.py:{i}:foo(\n" for i in range(1, 50))
    grep_tur = {
        "stdout": grep_body,
        "stderr": "",
        "interrupted": False,
        "persistedOutputPath": "/x/tool-results/b.txt",
        "persistedOutputSize": 60000,
    }
    no_other = "There are no other usages of `foo` in `src/`."
    persisted_grep_unread = [
        _rec("user", {"role": "user", "content": "find"}),
        *_tool("Bash", {"command": "grep -rn 'foo(' src/"}, persisted_text, tur=grep_tur, tid="t1"),
        _rec("assistant", {"role": "assistant", "content": [{"type": "text", "text": no_other}]}),
    ]
    rep_pgu = verify_transcript(auto_parse(persisted_grep_unread), strict=True)
    assert rep_pgu.passed is False
    assert [(f.severity, f.code) for f in rep_pgu.findings] == [
        ("warning", "TRUNCATED_SEARCH_OUTPUT")
    ]

    numbered_saved = "\n".join(f"{i + 1}\t{line}" for i, line in enumerate(grep_body.splitlines()))
    persisted_grep_read = [
        _rec("user", {"role": "user", "content": "find"}),
        *_tool("Bash", {"command": "grep -rn 'foo(' src/"}, persisted_text, tur=grep_tur, tid="t1"),
        *_tool("Read", {"file_path": "/x/tool-results/b.txt"}, numbered_saved, tid="t2"),
        _rec("assistant", {"role": "assistant", "content": [{"type": "text", "text": no_other}]}),
    ]
    rep_pgr = verify_transcript(auto_parse(persisted_grep_read), strict=True)
    assert rep_pgr.passed is True
    assert rep_pgr.findings == []
