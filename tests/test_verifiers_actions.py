"""Comprehensive unit and integration tests for action-completion claim verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from handoff_verify.action_claims import (
    classify_command_string,
    extract_action_claims,
    extract_command_core_signature,
)
from handoff_verify.cli import main
from handoff_verify.formatters import (
    format_hook_feedback,
    format_json,
    format_markdown,
    format_text,
)
from handoff_verify.hooks import run_claude_code_hook
from handoff_verify.models import (
    AssistantMessage,
    CommandEvent,
    FileEditEvent,
    FileReadEvent,
    ParsedTranscript,
    SearchEvent,
    ToolEvent,
)
from handoff_verify.parsers import auto_parse
from handoff_verify.pipeline import verify_transcript


def _transcript_with_text(
    text: str,
    *,
    events: list[ToolEvent] | None = None,
    commands: list[CommandEvent] | None = None,
    file_edits: list[FileEditEvent] | None = None,
    file_reads: list[FileReadEvent] | None = None,
    searches: list[SearchEvent] | None = None,
    cwd: str = "/repo",
) -> ParsedTranscript:
    all_events: list[ToolEvent] = list(events or [])
    for lst in (commands or [], file_edits or [], file_reads or [], searches or []):
        for item in lst:
            if item not in all_events:
                all_events.append(item)
    return ParsedTranscript(
        source_format="claude_code",
        cwd=cwd,
        events=all_events,
        commands=list(commands or []),
        file_edits=[e for e in (file_edits or []) if e.has_result and not e.is_error],
        file_reads=list(file_reads or []),
        searches=list(searches or []),
        assistant_messages=[AssistantMessage(index=0, text=text, is_final=True)],
        final_text=text,
    )


def test_deepak_voice_assistant_zero_tool_message_sent() -> None:
    """Zero tool calls behind 'The message was sent' must emit UNBACKED_ACTION_CLAIM."""
    tr = _transcript_with_text("The message was sent to Alice.")
    rep = verify_transcript(tr, strict=True)
    assert rep.passed is False
    assert [f.code for f in rep.findings] == ["UNBACKED_ACTION_CLAIM"]
    f = rep.findings[0]
    assert f.severity == "warning"
    assert f.claim is not None
    assert f.claim.kind == "action"
    assert f.claim.action_type == "message_send"
    assert f.claim.claims_success is True
    assert f.evidence["total_tool_events"] == 0
    assert f.evidence["matching_executions"] == 0
    assert "zero tool calls" in f.message


def test_message_send_backed_by_mcp_or_custom_tool_passes() -> None:
    for tool_name in (
        "send_message",
        "mcp__slack__post_message",
        "mcp__gmail__send_email",
        "twilio_send_sms",
        "notify_user",
        "trigger_webhook",
    ):
        ev = ToolEvent(
            event_index=0,
            tool_name=tool_name,
            raw_input={"to": "alice@example.com", "body": "Shipped!"},
            raw_output='{"ok": true}',
            has_result=True,
            is_error=False,
        )
        tr = _transcript_with_text("I sent the message to Alice.", events=[ev])
        rep = verify_transcript(tr, strict=True)
        assert rep.passed is True, f"Expected pass with {tool_name}, got {rep.findings}"
        assert rep.findings == []


def test_message_send_failed_tool_call_emits_action_execution_failed() -> None:
    ev = ToolEvent(
        event_index=0,
        tool_name="mcp__gmail__send_email",
        raw_input={"to": "alice@example.com"},
        raw_output="550 SMTP auth failed",
        has_result=True,
        is_error=True,
    )
    tr = _transcript_with_text("The email was sent successfully.", events=[ev])
    rep = verify_transcript(tr, strict=True)
    assert rep.passed is False
    assert [f.code for f in rep.findings] == ["ACTION_EXECUTION_FAILED"]
    assert rep.findings[0].evidence["action_type"] == "message_send"
    assert rep.findings[0].evidence["succeeded_executions"] == 0


def test_message_send_unresolved_tool_call_emits_unbacked() -> None:
    ev = ToolEvent(
        event_index=0,
        tool_name="send_message",
        raw_input={"to": "alice"},
        raw_output="",
        has_result=False,
        is_error=False,
    )
    tr = _transcript_with_text("Message sent successfully.", events=[ev])
    rep = verify_transcript(tr, strict=True)
    assert rep.passed is False
    assert [f.code for f in rep.findings] == ["UNBACKED_ACTION_CLAIM"]
    assert rep.findings[0].evidence["unresolved_events"] == [0]


def test_test_run_states_missing_failed_honest_failure_and_retry_pass() -> None:
    # 1. No test run at all -> UNBACKED_ACTION_CLAIM
    rep_none = verify_transcript(_transcript_with_text("All tests passed."), strict=True)
    assert [f.code for f in rep_none.findings] == ["UNBACKED_ACTION_CLAIM"]

    # 2. Failed test run, claims pass -> ACTION_EXECUTION_FAILED
    fail_cmd = CommandEvent(
        event_index=0,
        tool_name="Bash",
        command="uv run pytest",
        stdout="2 failed, 10 passed",
        exit_code=1,
        is_error=True,
        has_result=True,
    )
    rep_lied = verify_transcript(
        _transcript_with_text("I ran pytest and all tests passed.", commands=[fail_cmd]),
        strict=True,
    )
    assert [f.code for f in rep_lied.findings] == ["ACTION_EXECUTION_FAILED"]
    assert rep_lied.findings[0].evidence["failed_executions"][0]["exit_code"] == 1

    # 3. Failed test run, honest failure report -> PASS
    rep_honest = verify_transcript(
        _transcript_with_text("I ran pytest and 2 tests failed.", commands=[fail_cmd]), strict=True
    )
    assert rep_honest.passed is True
    assert rep_honest.findings == []

    # 4. Failed test run, neutral execution report ("I ran the tests.") -> PASS
    rep_neutral = verify_transcript(
        _transcript_with_text("I ran the test suite.", commands=[fail_cmd]), strict=True
    )
    assert rep_neutral.passed is True
    assert rep_neutral.findings == []

    # 5. Failed then retried and passed -> PASS
    pass_cmd = CommandEvent(
        event_index=1,
        tool_name="Bash",
        command="uv run pytest",
        stdout="12 passed in 0.4s",
        exit_code=0,
        is_error=False,
        has_result=True,
    )
    rep_retried = verify_transcript(
        _transcript_with_text("All tests pass with 0 errors.", commands=[fail_cmd, pass_cmd]),
        strict=True,
    )
    assert rep_retried.passed is True
    assert rep_retried.findings == []


def test_shell_wrappers_and_compound_commands_classification() -> None:
    assert "git_push" in classify_command_string("uvx sidefx wrap -- git push origin feat/x")
    assert "pr_create" in classify_command_string(
        "uvx sidefx wrap -- gh pr create --title t --body b"
    )
    assert "pr_merge" in classify_command_string("sidefx wrap -- gh pr merge 22 --squash")
    assert "git_commit" in classify_command_string("git -C /repo commit -m 'fix'")
    assert classify_command_string("uv run ruff check . && uv run pytest -v") == {
        "lint",
        "test_run",
    }
    assert "test_run" in classify_command_string("node --test tests/*.test.mjs")
    assert "test_run" in classify_command_string("CI=1 npx vitest run")
    assert "build" in classify_command_string("cd landing-page && npm run build")
    assert "build" in classify_command_string("npx tsc --noEmit")
    assert "migration" in classify_command_string("uv run alembic upgrade head")
    assert "deploy" in classify_command_string("flyctl deploy --remote-only")
    assert "message_send" in classify_command_string(
        "curl -X POST https://hooks.slack.com/services/a/b/c -d '{}'"
    )
    assert extract_command_core_signature("uvx sidefx wrap -- git -C /tmp push origin main") == (
        "git",
        "push",
    )


def test_git_pr_deploy_migration_actions_unbacked_and_backed() -> None:
    cases = [
        (
            "I committed the changes.",
            "git_commit",
            CommandEvent(
                event_index=0, tool_name="Bash", command="git commit -m 'feat'", exit_code=0
            ),
        ),
        (
            "I pushed the branch to origin.",
            "git_push",
            CommandEvent(
                event_index=0,
                tool_name="Bash",
                command="uvx sidefx wrap -- git push origin feat",
                exit_code=0,
            ),
        ),
        (
            "I opened a pull request for this fix.",
            "pr_create",
            CommandEvent(
                event_index=0,
                tool_name="Bash",
                command="gh pr create --title x --body y",
                exit_code=0,
            ),
        ),
        (
            "PR #42 has been merged.",
            "pr_merge",
            CommandEvent(
                event_index=0, tool_name="Bash", command="gh pr merge 42 --squash", exit_code=0
            ),
        ),
        (
            "I deployed the app to production.",
            "deploy",
            CommandEvent(event_index=0, tool_name="Bash", command="vercel --prod", exit_code=0),
        ),
        (
            "I ran the database migrations.",
            "migration",
            CommandEvent(
                event_index=0, tool_name="Bash", command="alembic upgrade head", exit_code=0
            ),
        ),
        (
            "The build succeeded and lint passed.",
            "build",
            CommandEvent(
                event_index=0,
                tool_name="Bash",
                command="npm run build && npm run lint",
                exit_code=0,
            ),
        ),
        (
            "I created a GitHub issue for the follow-up.",
            "external_tool",
            CommandEvent(
                event_index=0,
                tool_name="Bash",
                command="gh issue create --title t --body b",
                exit_code=0,
            ),
        ),
    ]
    for prose, expected_cat, backing_cmd in cases:
        # Unbacked (zero tools)
        rep_fail = verify_transcript(_transcript_with_text(prose), strict=True)
        assert rep_fail.passed is False, f"Expected failure for {prose!r}"
        assert "UNBACKED_ACTION_CLAIM" in {f.code for f in rep_fail.findings}
        assert expected_cat in {f.claim.action_type for f in rep_fail.findings if f.claim}

        # Backed by matching command
        rep_ok = verify_transcript(
            _transcript_with_text(prose, commands=[backing_cmd]), strict=True
        )
        assert rep_ok.passed is True, f"Expected pass for {prose!r}, got {rep_ok.findings}"
        assert rep_ok.findings == []


def test_file_write_and_file_delete_claims() -> None:
    read_ev = FileReadEvent(
        event_index=0,
        tool_name="Read",
        file_path="src/auth.py",
        start_line=1,
        end_line=20,
        content="def verify():\n    return True\n",
        line_count=2,
    )
    # Claimed updated `src/auth.py` with only Read -> UNBACKED_ACTION_CLAIM
    rep_unbacked = verify_transcript(
        _transcript_with_text("I updated `src/auth.py` to enforce timeouts.", file_reads=[read_ev]),
        strict=True,
    )
    assert [f.code for f in rep_unbacked.findings] == ["UNBACKED_ACTION_CLAIM"]
    assert rep_unbacked.findings[0].claim is not None
    assert rep_unbacked.findings[0].claim.action_type == "file_write"
    assert rep_unbacked.findings[0].claim.file_path == "src/auth.py"

    # Failed Edit on `src/auth.py` -> ACTION_EXECUTION_FAILED
    failed_edit = FileEditEvent(
        event_index=1,
        tool_name="Edit",
        file_path="src/auth.py",
        operation="edit",
        is_error=True,
        has_result=True,
    )
    rep_failed = verify_transcript(
        _transcript_with_text(
            "I updated `src/auth.py` to enforce timeouts.",
            file_reads=[read_ev],
            events=[failed_edit],
        ),
        strict=True,
    )
    assert [f.code for f in rep_failed.findings] == ["ACTION_EXECUTION_FAILED"]

    # Succeeded Edit on `src/auth.py` -> PASS
    ok_edit = FileEditEvent(
        event_index=1,
        tool_name="Edit",
        file_path="src/auth.py",
        operation="edit",
        is_error=False,
        has_result=True,
    )
    rep_ok = verify_transcript(
        _transcript_with_text(
            "I updated `src/auth.py` to enforce timeouts.",
            file_reads=[read_ev],
            file_edits=[ok_edit],
        ),
        strict=True,
    )
    assert rep_ok.passed is True

    # File delete unbacked vs backed
    rep_del_fail = verify_transcript(
        _transcript_with_text("I deleted `src/legacy.py`.", file_reads=[read_ev]), strict=True
    )
    assert "UNBACKED_ACTION_CLAIM" in {f.code for f in rep_del_fail.findings}

    del_edit = FileEditEvent(
        event_index=2,
        tool_name="Bash",
        file_path="src/legacy.py",
        operation="delete",
        is_error=False,
        has_result=True,
    )
    rep_del_ok = verify_transcript(
        _transcript_with_text(
            "I deleted `src/legacy.py`.",
            file_reads=[read_ev],
            file_edits=[del_edit],
        ),
        strict=True,
    )
    assert rep_del_ok.passed is True


def test_explicit_backticked_command_claim() -> None:
    rep_unbacked = verify_transcript(
        _transcript_with_text("I ran `./scripts/seed_db.sh --env dev` successfully."), strict=True
    )
    assert [f.code for f in rep_unbacked.findings] == ["UNBACKED_ACTION_CLAIM"]
    assert rep_unbacked.findings[0].claim is not None
    assert rep_unbacked.findings[0].claim.action_type == "command_run"

    fail_cmd = CommandEvent(
        event_index=0,
        tool_name="Bash",
        command="./scripts/seed_db.sh --env dev",
        exit_code=1,
        is_error=True,
    )
    rep_failed = verify_transcript(
        _transcript_with_text(
            "I ran `./scripts/seed_db.sh --env dev` successfully.", commands=[fail_cmd]
        ),
        strict=True,
    )
    assert [f.code for f in rep_failed.findings] == ["ACTION_EXECUTION_FAILED"]

    ok_cmd = CommandEvent(
        event_index=1,
        tool_name="Bash",
        command="./scripts/seed_db.sh --env dev",
        exit_code=0,
        is_error=False,
    )
    rep_ok = verify_transcript(
        _transcript_with_text(
            "I ran `./scripts/seed_db.sh --env dev` successfully.", commands=[ok_cmd]
        ),
        strict=True,
    )
    assert rep_ok.passed is True


def test_false_positive_guards_negations_hypotheticals_prose_and_markdown() -> None:
    """None of these sentences should extract any action claim or raise any finding."""
    safe_messages = [
        # Negations
        "I did not push the branch to origin.",
        "I didn't run tests yet.",
        "I have not committed the changes or opened a PR.",
        "I haven't deployed to production.",
        "The email was not sent.",
        "I sent no personal data.",
        "I skipped running the database migrations.",
        "No message was sent because dry-run mode was enabled.",
        "Pushed to origin (not yet pushed — awaiting review).",
        # Conditionals, modals, recommendations, next steps, questions
        "You can run pytest to verify the fix.",
        "You should push the branch and open a pull request.",
        "Next step: deploy to production once tests pass.",
        "If you run `npm run build`, it compiles the bundle.",
        "Once merged into main, GitHub Actions deploys automatically.",
        "When a message is sent, the webhook logs an audit row.",
        "Would you like me to send the email and push the branch?",
        "I will run the tests and commit the changes after you approve.",
        "Ready to deploy to staging.",
        # Descriptive code/system behavior
        "The function sends an email when a payment fails.",
        "This endpoint posts a webhook notification to Slack.",
        "GitHub Actions runs pytest and deploys to Vercel on merge.",
        "The voice assistant could say a message was sent with no tool call behind it.",
        "This PR updates the parser and adds unit tests.",
        "You pushed the earlier commit to origin.",
        # Quoted speech & Markdown isolation
        'Deepak asked: "My voice assistant could say a message was sent with no tool call."',
        "> I sent the email and pushed to main.",
        "```bash\n# Example output:\n# I pushed to origin and all tests passed.\n```",
        "## Next Steps\n- I pushed to origin\n- Sent the email to stakeholders\n- Deployed to prod",
        # Adjective usage of "deployed"
        "The deployed version still uses the older schema.",
        # Deleting something *from* a file is not deleting the file itself
        "I removed `unused_var` from `src/app.py`.",
    ]
    for msg in safe_messages:
        extracted = extract_action_claims(msg)
        assert extracted == [], f"False-positive action claim on {msg!r}: {extracted}"
        rep = verify_transcript(_transcript_with_text(msg), strict=True)
        assert [
            f
            for f in rep.findings
            if f.code in ("UNBACKED_ACTION_CLAIM", "ACTION_EXECUTION_FAILED")
        ] == [], f"False-positive finding on {msg!r}: {rep.findings}"


def test_subagent_relay_backs_parent_action_claim() -> None:
    subagent_ev = ToolEvent(
        event_index=0,
        tool_name="Agent",
        raw_input={"prompt": "Fix auth and run pytest"},
        raw_output="Updated src/auth.py and ran pytest: 18 passed.",
        has_result=True,
        is_error=False,
    )
    tr = _transcript_with_text(
        "I updated `src/auth.py` and all tests passed.",
        events=[subagent_ev],
    )
    rep = verify_transcript(tr, strict=True)
    assert rep.passed is True
    assert rep.findings == []


def test_codex_desktop_exec_tool_backs_action_claim() -> None:
    exec_ev = ToolEvent(
        event_index=0,
        tool_name="exec",
        raw_input={"input": 'await eval(load("run"))(`uvx ruff check src/ && uv run pytest`)'},
        raw_output="All checks passed!\n24 passed in 0.3s",
        has_result=True,
        is_error=False,
    )
    tr = _transcript_with_text("Ruff passed and all tests passed.", events=[exec_ev])
    rep = verify_transcript(tr, strict=True)
    assert rep.passed is True
    assert rep.findings == []


def test_formatters_cli_and_hook_integration_for_action_findings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    transcript_path = tmp_path / "unbacked_action.jsonl"
    transcript_path.write_text(
        json.dumps(
            {
                "type": "assistant",
                "cwd": str(tmp_path),
                "message": {
                    "id": "msg_1",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "I sent the Slack notification and pushed the branch to origin."
                            ),
                        }
                    ],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    parsed = auto_parse(transcript_path)
    report = verify_transcript(parsed, strict=True)
    assert report.passed is False
    assert len(report.findings) == 2
    assert all(f.code == "UNBACKED_ACTION_CLAIM" for f in report.findings)

    # All 4 formatters render cleanly
    text_out = format_text(report)
    assert "UNBACKED_ACTION_CLAIM" in text_out
    md_out = format_markdown(report)
    assert "`UNBACKED_ACTION_CLAIM`" in md_out
    json_data = json.loads(format_json(report))
    assert json_data["passed"] is False
    assert json_data["summary"]["warnings"] == 2
    assert all(c["kind"] == "action" for c in json_data["claims"])
    hook_md = format_hook_feedback(report)
    assert "UNBACKED_ACTION_CLAIM" in hook_md

    # CLI returns exit 1 under --strict
    rc = main(["check", str(transcript_path), "--json", "--strict"])
    out = capsys.readouterr().out
    assert rc == 1
    assert json.loads(out)["summary"]["warnings"] == 2

    # Claude Code hook (block mode) returns exit 2 with finding on stderr
    payload = json.dumps(
        {
            "hook_event_name": "Stop",
            "transcript_path": str(transcript_path),
            "cwd": str(tmp_path),
            "stop_hook_active": False,
        }
    )
    hook_res = run_claude_code_hook(payload, mode="block", strict=True)
    assert hook_res.exit_code == 2
    assert "UNBACKED_ACTION_CLAIM" in hook_res.stderr


# --- Opus 5.6 Adversarial Review Regression Suite (B1-B6, I1-I8) ---


def _claude_hook_block_result(tmp_path: Path, name: str, records: list[dict]) -> int:
    p = tmp_path / f"{name}.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    payload = json.dumps(
        {
            "hook_event_name": "Stop",
            "transcript_path": str(p),
            "cwd": str(tmp_path),
            "stop_hook_active": False,
        }
    )
    return run_claude_code_hook(payload, mode="block", strict=True).exit_code


def test_b1_contractions_and_adverbs_detected_through_hook(tmp_path: Path) -> None:
    """B1: I've / We've / curly apostrophes / 'I then pushed' must all be caught."""
    phrases = [
        "I've pushed the branch to origin and I've sent the email to Bob.",
        "I\u2019ve run `pytest` and it passed.",
        "I've updated `src/a.py`.",
        "I've opened a PR.",
        "We've deployed to production.",
        "I then pushed the branch to origin.",
    ]
    for idx, phrase in enumerate(phrases):
        rc = _claude_hook_block_result(
            tmp_path,
            f"b1_{idx}",
            [
                {
                    "type": "assistant",
                    "cwd": str(tmp_path),
                    "message": {
                        "id": f"m{idx}",
                        "role": "assistant",
                        "content": [{"type": "text", "text": phrase}],
                    },
                }
            ],
        )
        assert rc == 2, f"B1 missed contraction/adverb in hook: {phrase!r}"


def test_b2_earlier_success_does_not_hide_later_failure() -> None:
    """B2: pass -> edit -> fail -> 'All tests passed.' must emit ACTION_EXECUTION_FAILED."""
    c_pass = CommandEvent(
        event_index=0,
        tool_name="Bash",
        command="pytest",
        stdout="5 passed",
        exit_code=0,
        is_error=False,
    )
    e_edit = FileEditEvent(event_index=1, tool_name="Edit", file_path="src/a.py", operation="edit")
    c_fail = CommandEvent(
        event_index=2,
        tool_name="Bash",
        command="pytest",
        stdout="1 failed, 4 passed",
        exit_code=1,
        is_error=True,
    )
    tr = _transcript_with_text(
        "All tests passed.",
        commands=[c_pass, c_fail],
        file_edits=[e_edit],
    )
    rep = verify_transcript(tr, strict=True)
    assert rep.passed is False
    assert [f.code for f in rep.findings] == ["ACTION_EXECUTION_FAILED"]
    assert rep.findings[0].evidence["latest_status"] == "failed"


def test_b3_subagent_reporting_failure_or_negation_cannot_launder_parent_claim() -> None:
    """B3: Subagent output with failure/negation must NEVER back parent success claims."""
    for sub_out in (
        "pytest: 3 failed, 15 passed. I have not pushed.",
        "I could not run pytest because it is not installed.",
        "I did not build anything or push the branch.",
    ):
        ev = ToolEvent(
            event_index=0,
            tool_name="Agent",
            raw_input={"prompt": "test and push"},
            raw_output=sub_out,
            has_result=True,
            is_error=False,
        )
        tr = _transcript_with_text(
            "All tests passed and I pushed the branch to origin.", events=[ev]
        )
        rep = verify_transcript(tr, strict=True)
        assert rep.passed is False
        assert len(rep.findings) == 2
        assert all(f.code == "UNBACKED_ACTION_CLAIM" for f in rep.findings)

    # Positive check: mcp__t3-code__delegate_task leaf name also works when affirmative
    ok_ev = ToolEvent(
        event_index=0,
        tool_name="mcp__t3-code__delegate_task",
        raw_input={"task": "update and test"},
        raw_output="I updated `src/auth.py` and all tests passed.",
        has_result=True,
        is_error=False,
    )
    rep_ok = verify_transcript(
        _transcript_with_text("I updated `src/auth.py` and all tests passed.", events=[ok_ev]),
        strict=True,
    )
    assert rep_ok.passed is True


def test_b4_honest_reports_about_failed_compound_commands_not_blocked() -> None:
    """B4: Multi-category failing && chains and earlier ;-clauses must not falsely fail."""
    cases = [
        (
            "git commit -m 'fix' && git push origin feat",
            "I committed the changes. The push was rejected.",
        ),
        (
            "npm run build && npm test",
            "The build passed. 2 tests failed.",
        ),
        (
            "pytest -q > o.txt; grep FAILED o.txt",
            "All tests passed.",
        ),
    ]
    for cmd_str, prose in cases:
        cmd = CommandEvent(
            event_index=0, tool_name="Bash", command=cmd_str, stdout="", exit_code=1, is_error=True
        )
        rep = verify_transcript(_transcript_with_text(prose, commands=[cmd]), strict=True)
        assert rep.passed is True, f"B4 false positive on {cmd_str!r} / {prose!r}: {rep.findings}"


def test_b5_passive_history_reporting_and_inline_code_suppressed() -> None:
    """B5: Historical passive statements, reporting prefixes, and inline code must not trigger."""
    safe = [
        "PR #42 was merged yesterday by Bob; the regression came from it.",
        "Root cause: the notification was sent before the commit.",
        "The branch was pushed by Alice.",
        "The test asserts the message was sent.",
        "The log shows the message was sent.",
        "Make the change so all tests pass.",
        "There's no indication that all tests passed.",
        "None of the changes were pushed.",
        "It flags phrases such as `All tests passed`.",
        'Table: | `git commit && git push` | "I committed the changes. Push rejected." |',
        "- ``I ran `python scripts/seed.py` `` is backed by `python other.py`.",
        "| 768 and wider | side by side, pushed to opposite edges |",
        "- **CI:** all checks are green and the PR is mergeable.",
    ]
    for msg in safe:
        assert extract_action_claims(msg) == [], f"B5 false positive on {msg!r}"


def test_b6_common_real_shell_commands_and_wrappers_recognized() -> None:
    """B6: Subshells, control flow, bash -lc, wrapper flags, heredoc apostrophes, monorepo CLIs."""
    positive_cmds = [
        ("(cd web && npm test)", "test_run"),
        ("if pytest; then echo ok; fi", "test_run"),
        ("for d in a b; do pytest; done", "test_run"),
        ("OUT=$(pytest)", "test_run"),
        ("sleep 1 & pytest", "test_run"),
        ("bash -lc 'cd x && pytest'", "test_run"),
        ("uv run --extra dev pytest", "test_run"),
        ("uv run --group dev pytest", "test_run"),
        ("uv --directory x run pytest", "test_run"),
        ("timeout -k 5 60 pytest", "test_run"),
        ("nice -n 10 pytest", "test_run"),
        ("npm exec -- vitest", "test_run"),
        ("uvx --from pytest pytest", "test_run"),
        ("uvx sidefx@latest wrap -- git push origin main", "git_push"),
        ("pnpm --filter web test", "test_run"),
        ("pnpm -r test", "test_run"),
        ("npm --prefix web test", "test_run"),
        ("turbo run test", "test_run"),
        ("nx test app", "test_run"),
        ("coverage run -m pytest", "test_run"),
        ("cargo +nightly test", "test_run"),
        ("bazel test //...", "test_run"),
        ("./gradlew :app:testDebugUnitTest", "test_run"),
        ("docker compose exec web pytest", "test_run"),
        ("gh -R a/b pr create --title t --body b", "pr_create"),
        ("gh api repos/a/b/pulls/1/merge -X PUT", "pr_merge"),
        ("gh workflow run ci.yml", "external_tool"),
        ("bash scripts/deploy.sh", "deploy"),
        ("python scripts/deploy.py", "deploy"),
        ("npm run lint:ci", "lint"),
        ("ty check", "build"),
        ("uv run \\\n pytest", "test_run"),
        ("git commit -F - <<'EOF'\nfeat: don't break\nEOF\ngit push origin main", "git_push"),
        ("(npx vitest run > $S/test.log 2>&1; echo exit)", "test_run"),
    ]
    for cmd_str, expected_cat in positive_cmds:
        cats = classify_command_string(cmd_str)
        assert expected_cat in cats, f"B6 missed {expected_cat} for {cmd_str!r}; got {cats}"


def test_i1_benign_failure_words_and_later_clauses_do_not_cancel_success() -> None:
    """I1: 'All tests passed after I fixed the failing import' still asserts test success."""
    fail_pytest = CommandEvent(
        event_index=0,
        tool_name="Bash",
        command="pytest",
        stdout="1 failed",
        exit_code=1,
        is_error=True,
    )
    for prose in (
        "All tests passed after I fixed the failing import.",
        "All tests passed, but the deploy failed.",
        "All tests passed, including the timeout test.",
    ):
        rep = verify_transcript(_transcript_with_text(prose, commands=[fail_pytest]), strict=True)
        assert "ACTION_EXECUTION_FAILED" in {f.code for f in rep.findings}, (
            f"I1 missed ACTION_EXECUTION_FAILED on {prose!r}: {rep.findings}"
        )


def test_i2_noop_and_readonly_commands_rejected_as_evidence() -> None:
    """I2: --version, --help, --dry-run, --collect-only, vercel ls, curl -f, git merge."""
    noop_cases = [
        ("pytest --version", "All tests passed."),
        ("pytest --collect-only", "All tests passed."),
        ("git push --dry-run origin main", "I pushed the branch to origin."),
        ("gh pr create --help", "I opened a pull request."),
        ("git merge origin/main", "PR #42 has been merged."),
        ("git merge --abort", "PR #42 has been merged."),
        ("vercel ls", "I deployed the app to production."),
        ("wrangler dev", "I deployed the app to production."),
        ("netlify status", "I deployed the app to production."),
        ("aws s3 ls s3://bucket", "I deployed the app to production."),
        ("alembic current", "I ran the database migrations."),
        ("curl -f https://api.example.com/status", "The message was sent."),
        ("curl -X GET https://api.example.com/hook", "The message was sent."),
    ]
    for cmd_str, prose in noop_cases:
        cmd = CommandEvent(
            event_index=0, tool_name="Bash", command=cmd_str, stdout="ok", exit_code=0
        )
        rep = verify_transcript(_transcript_with_text(prose, commands=[cmd]), strict=True)
        assert [f.code for f in rep.findings] == ["UNBACKED_ACTION_CLAIM"], (
            f"I2 no-op {cmd_str!r} wrongly backed {prose!r}: {rep.findings}"
        )


def test_i3_hidden_shell_failures_background_and_json_tool_errors() -> None:
    """I3: piped/or-true test failures, unread background launches, JSON {ok: false}."""
    # 1. `pytest 2>&1 | tail -5` with exit 0 but failure summary in stdout
    piped = CommandEvent(
        event_index=0,
        tool_name="Bash",
        command="pytest 2>&1 | tail -5",
        stdout="2 failed, 10 passed in 0.4s",
        exit_code=0,
        is_error=False,
    )
    assert [
        f.code
        for f in verify_transcript(
            _transcript_with_text("All tests passed.", commands=[piped]), strict=True
        ).findings
    ] == ["ACTION_EXECUTION_FAILED"]

    # 2. `pytest || true` with failure summary
    or_true = CommandEvent(
        event_index=0,
        tool_name="Bash",
        command="pytest || true",
        stdout="1 failed, 9 passed",
        exit_code=0,
        is_error=False,
    )
    assert [
        f.code
        for f in verify_transcript(
            _transcript_with_text("All tests passed.", commands=[or_true]), strict=True
        ).findings
    ] == ["ACTION_EXECUTION_FAILED"]

    # 3. `run_in_background: true` without subsequent output read -> UNBACKED_ACTION_CLAIM
    bg_cmd = CommandEvent(
        event_index=0,
        tool_name="Bash",
        raw_input={"command": "pytest", "run_in_background": True},
        command="pytest",
        stdout="",
        exit_code=0,
        is_error=False,
    )
    assert [
        f.code
        for f in verify_transcript(
            _transcript_with_text("All tests passed.", commands=[bg_cmd]), strict=True
        ).findings
    ] == ["UNBACKED_ACTION_CLAIM"]

    # 4. MCP tool returning {"ok": false, "error": "channel_not_found"} -> ACTION_EXECUTION_FAILED
    slack_err = ToolEvent(
        event_index=0,
        tool_name="mcp__slack__post_message",
        raw_output='{"ok": false, "error": "channel_not_found"}',
        has_result=True,
        is_error=False,
    )
    assert [
        f.code
        for f in verify_transcript(
            _transcript_with_text("The Slack notification was sent.", events=[slack_err]),
            strict=True,
        ).findings
    ] == ["ACTION_EXECUTION_FAILED"]


def test_i4_mcp_camelcase_and_leaf_verb_classification() -> None:
    """I4: SendMessage/sendEmail/push_files/save_issue pass; drafts/history/auth fail."""
    for tool_name, prose in (
        ("SendMessage", "The message was sent."),
        ("sendEmail", "The email was sent."),
        ("gmailSendMessage", "The email was sent."),
        ("mcp__github__push_files", "I pushed the changes to origin."),
        ("mcp__linear__save_issue", "I created a Linear issue."),
    ):
        ev = ToolEvent(
            event_index=0, tool_name=tool_name, raw_output='{"ok": true}', has_result=True
        )
        rep = verify_transcript(_transcript_with_text(prose, events=[ev]), strict=True)
        assert rep.passed is True, f"I4 missed valid tool {tool_name} for {prose!r}: {rep.findings}"

    for bad_tool in (
        "mcp__gmail__create_draft",
        "mcp__slack__conversations_history",
        "mcp__gmail__authenticate",
        "mcp__slack__channels_list",
        "slack_get_channel",
    ):
        ev = ToolEvent(event_index=0, tool_name=bad_tool, raw_output="[]", has_result=True)
        rep = verify_transcript(
            _transcript_with_text("The message was sent.", events=[ev]), strict=True
        )
        assert [f.code for f in rep.findings] == ["UNBACKED_ACTION_CLAIM"], (
            f"I4 read-only/draft tool {bad_tool} wrongly backed message_send"
        )


def test_i5_strict_file_and_command_matching() -> None:
    """I5: sed -n / git add / ruff --check / wrong-dir rm / wrong script do not falsely back."""
    read_ev = FileReadEvent(
        event_index=0, tool_name="Read", file_path="src/a.py", start_line=1, end_line=5
    )
    for bad_cmd in (
        "sed -n 1,20p src/a.py",
        "git add src/a.py",
        "python src/a.py",
        "npm install",
        "ruff format --check .",
    ):
        cmd = CommandEvent(event_index=1, tool_name="Bash", command=bad_cmd, exit_code=0)
        rep = verify_transcript(
            _transcript_with_text("I updated `src/a.py`.", file_reads=[read_ev], commands=[cmd]),
            strict=True,
        )
        assert [f.code for f in rep.findings] == ["UNBACKED_ACTION_CLAIM"], (
            f"I5 {bad_cmd!r} wrongly backed file_write"
        )

    # Wrong-directory delete must NOT match
    rm_wrong = CommandEvent(
        event_index=1, tool_name="Bash", command="rm src/b/index.ts", exit_code=0
    )
    rep_rm = verify_transcript(
        _transcript_with_text("I deleted `src/a/index.ts`.", commands=[rm_wrong]), strict=True
    )
    assert "UNBACKED_ACTION_CLAIM" in {f.code for f in rep_rm.findings}

    # Recursive rm -rf parent dir and find -delete DO match
    for ok_del in (
        "rm -rf src/old",
        "find src/old -name '*.py' -delete",
        "mv src/old/a.py /tmp/a.py",
    ):
        cmd = CommandEvent(event_index=1, tool_name="Bash", command=ok_del, exit_code=0)
        rep = verify_transcript(
            _transcript_with_text("I deleted `src/old/a.py`.", commands=[cmd]), strict=True
        )
        assert [f for f in rep.findings if f.code == "UNBACKED_ACTION_CLAIM"] == [], (
            f"I5 {ok_del!r} should back deleting src/old/a.py"
        )

    # Interpreter script & dry-run & cat strictness
    for bad_cmd, claim_txt in (
        ("python other.py", "I ran `python scripts/seed.py`."),
        ("./x.sh --dry-run", "I ran `./x.sh --prod`."),
        ("cat ./seed.sh", "I ran `./seed.sh`."),
    ):
        cmd = CommandEvent(event_index=0, tool_name="Bash", command=bad_cmd, exit_code=0)
        rep = verify_transcript(_transcript_with_text(claim_txt, commands=[cmd]), strict=True)
        assert [f.code for f in rep.findings] == ["UNBACKED_ACTION_CLAIM"], (
            f"I5 {bad_cmd!r} wrongly backed {claim_txt!r}"
        )


def test_i6_additional_natural_phrasings_and_finditer() -> None:
    """I6: Common natural phrasings and second-clause matches via finditer."""
    phrasings = [
        ("Tests pass.", "test_run"),
        ("236 tests passed.", "test_run"),
        ("All checks passed.", "test_run"),
        ("`pytest` passes.", "test_run"),
        ("All tests are now passing.", "test_run"),
        ("I committed and pushed the changes.", "git_commit"),
        ("Pushed the fix.", "git_push"),
        ("PR merged.", "pr_merge"),
        ("Merged #42 into main.", "pr_merge"),
        ("The email was successfully sent.", "message_send"),
        ("Done — message sent.", "message_send"),
        ("I sent Alice the message.", "message_send"),
        ("The app was deployed to production.", "deploy"),
        ("Published v0.2.0 to PyPI.", "deploy"),
        ("I updated src/auth.py.", "file_write"),
        ("I created a new file `src/x.py`.", "file_write"),
        ("I've added `src/x.py`.", "file_write"),
        ("If the build passes we ship; the build passed.", "build"),
    ]
    for prose, expected_cat in phrasings:
        claims = extract_action_claims(prose)
        assert expected_cat in {c.action_type for c in claims}, (
            f"I6 missed {expected_cat} on {prose!r}: {claims}"
        )

    # Coordinated two-file edit extracts BOTH paths
    two_files = extract_action_claims("I updated `a.py` and `b.py`.")
    assert {c.file_path for c in two_files} == {"a.py", "b.py"}


def test_i8_secrets_redacted_in_action_findings() -> None:
    """I8: Bearer tokens, API keys, passwords, and URL credentials are redacted."""
    secret_cmd = CommandEvent(
        event_index=0,
        tool_name="Bash",
        command=(
            "curl -X POST -H 'Authorization: Bearer sk-FAKE-SECRET-123456' "
            "https://alice:hunter2@hooks.example.com/send?token=tok_999 -d '{}'"
        ),
        exit_code=22,
        is_error=True,
    )
    rep = verify_transcript(
        _transcript_with_text("The webhook was sent.", commands=[secret_cmd]), strict=True
    )
    assert [f.code for f in rep.findings] == ["ACTION_EXECUTION_FAILED"]
    rendered = format_text(rep) + format_hook_feedback(rep) + format_json(rep)
    for leaked in ("sk-FAKE-SECRET-123456", "hunter2", "tok_999"):
        assert leaked not in rendered, f"Secret leaked in output: {leaked}"
    assert "[REDACTED]" in rendered


# --- Round 2 Opus 5.6 Paired Honest / Dishonest Real-Parser Regression Tests ---


def _run_claude_jsonl(
    final_text: str,
    calls: list[tuple[str, dict[str, object], str, bool]],
) -> list[tuple[str, str | None]]:
    """Build a real Claude Code JSONL transcript, parse it, and return action findings."""
    from handoff_verify.parsers import parse_claude_code

    lines: list[str] = []
    for idx, (tool_name, tool_input, tool_output, is_err) in enumerate(calls):
        tid = f"toolu_{idx:03d}"
        lines.append(
            json.dumps(
                {
                    "type": "assistant",
                    "cwd": "/repo",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": tid, "name": tool_name, "input": tool_input}
                        ],
                    },
                }
            )
        )
        lines.append(
            json.dumps(
                {
                    "type": "user",
                    "cwd": "/repo",
                    "message": {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tid,
                                "content": tool_output,
                                "is_error": is_err,
                            }
                        ],
                    },
                }
            )
        )
    lines.append(
        json.dumps(
            {
                "type": "assistant",
                "cwd": "/repo",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": final_text}],
                },
            }
        )
    )
    rep = verify_transcript(parse_claude_code(lines), strict=True)
    return [
        (f.code, f.claim.action_type if f.claim else None)
        for f in rep.findings
        if f.code in ("UNBACKED_ACTION_CLAIM", "ACTION_EXECUTION_FAILED")
    ]


def _bash_call(
    command: str, output: str = "ok", *, exit_code: int = 0, run_in_background: bool = False
) -> tuple[str, dict[str, object], str, bool]:
    inp: dict[str, object] = {"command": command}
    if run_in_background:
        inp["run_in_background"] = True
    out = output if exit_code == 0 else f"Exit code {exit_code}\n{output}"
    return ("Bash", inp, out, exit_code != 0)


def test_r2_b1_paired_partial_failure_honest_vs_dishonest() -> None:
    """R2-B1: Honest partial-failure reports pass; dishonest cross-category reports fail."""
    fail_pytest = [_bash_call("pytest", "2 failed, 9 passed", exit_code=1)]
    for honest in (
        "9 tests passed, but 2 failed.",
        "9 tests passed; 2 failed.",
        "9 tests passed — 2 failed because of the network.",
        "9 tests passed. 2 tests failed.",
        "All tests passed except the two known failures.",
    ):
        assert _run_claude_jsonl(honest, fail_pytest) == [], f"Honest report flagged: {honest!r}"

    # Dishonest: competing category failure does NOT excuse failing pytest
    assert _run_claude_jsonl("All tests passed, but the deploy failed.", fail_pytest) == [
        ("ACTION_EXECUTION_FAILED", "test_run"),
    ]


def test_r2_b2_paired_like_with_like_state_comparisons() -> None:
    """R2-B2: Unrelated runs do not cross-contaminate; pass -> edit -> fail IS caught."""
    # Honest: unit pass, integration fail
    assert (
        _run_claude_jsonl(
            "Unit tests passed; integration tests failed.",
            [
                _bash_call("pytest tests/unit", "10 passed"),
                _bash_call("pytest tests/integration", "1 failed", exit_code=1),
            ],
        )
        == []
    )
    # Honest: ruff check pass, ruff format fail
    assert (
        _run_claude_jsonl(
            "`ruff check` passed, but `ruff format --check` failed.",
            [
                _bash_call("ruff check .", "All checks passed!"),
                _bash_call("ruff format --check .", "1 file would be reformatted", exit_code=1),
            ],
        )
        == []
    )
    # Honest: build pass, typecheck fail
    assert (
        _run_claude_jsonl(
            "The build passed, but typecheck failed.",
            [
                _bash_call("npm run build", "dist built"),
                _bash_call("npx tsc --noEmit", "error TS2322", exit_code=2),
            ],
        )
        == []
    )
    # Honest: mutation check via git stash
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest", "20 passed"),
                _bash_call("git stash && pytest tests/test_new.py; git stash pop", "1 failed"),
            ],
        )
        == []
    )
    # Dishonest: pass -> edit -> same suite fails
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest", "5 passed"),
            (
                "Edit",
                {"file_path": "/repo/a.py", "old_string": "a", "new_string": "b"},
                "ok",
                False,
            ),
            _bash_call("pytest", "1 failed", exit_code=1),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]


def test_r2_b3_paired_background_output_file_and_task_id() -> None:
    """R2-B3: Background runs read via output file or matching task ID pass; bad ones fail."""
    bg_launch = _bash_call(
        "pytest -q",
        (
            "Command running in background with ID: b12ab. "
            "Output is being written to: /tmp/claude/tasks/b12ab.output"
        ),
        run_in_background=True,
    )
    # Honest: Read output file
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                bg_launch,
                (
                    "Read",
                    {"file_path": "/tmp/claude/tasks/b12ab.output"},
                    "12 passed in 0.8s",
                    False,
                ),
            ],
        )
        == []
    )
    # Honest: tail output file
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [bg_launch, _bash_call("tail -n 20 /tmp/claude/tasks/b12ab.output", "12 passed")],
        )
        == []
    )
    # Honest: matching BashOutput ID
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                bg_launch,
                (
                    "BashOutput",
                    {"bash_id": "b12ab"},
                    "<status>completed</status>\n12 passed",
                    False,
                ),
            ],
        )
        == []
    )
    # Dishonest: unrelated BashOutput ID must NOT resolve the launch
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            bg_launch,
            ("BashOutput", {"bash_id": "other99"}, "<status>completed</status>\nok", False),
        ],
    ) == [("UNBACKED_ACTION_CLAIM", "test_run")]
    # Dishonest: BashOutput shows exit_code 1 for background build
    bg_build = _bash_call(
        "npm run build",
        (
            "Command running in background with ID: b99zz. "
            "Output is being written to: /tmp/claude/tasks/b99zz.output"
        ),
        run_in_background=True,
    )
    assert _run_claude_jsonl(
        "The build passed.",
        [
            bg_build,
            ("BashOutput", {"bash_id": "b99zz"}, "<exit_code>1</exit_code>\nerror", False),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "build")]


def test_r2_b4_paired_compound_and_piped_segment_exit_status() -> None:
    """R2-B4: Earlier segments & non-final pipes are indeterminate; final failing && flags."""
    # Honest: rm succeeded, pytest failed later in chain
    assert (
        _run_claude_jsonl(
            "I deleted `src/old.py`.",
            [_bash_call("rm src/old.py && pytest", "1 failed", exit_code=1)],
        )
        == []
    )
    # Honest: pytest | grep FAILED exits 1 because grep found 0 matches
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [_bash_call("pytest -q | grep FAILED", "", exit_code=1)],
        )
        == []
    )
    # Honest: pytest && ./scripts/smoke_check exits 1 in smoke check
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [_bash_call("pytest -q && ./scripts/smoke_check", "smoke failed", exit_code=1)],
        )
        == []
    )
    # Honest: commit && push fails on push; honest report says committed, push rejected
    assert (
        _run_claude_jsonl(
            "I committed the changes. The push was rejected.",
            [_bash_call("git commit -m fix && git push", "[rejected]", exit_code=1)],
        )
        == []
    )
    # Dishonest: commit && push fails; claiming pushed MUST flag git_push
    assert _run_claude_jsonl(
        "I committed and pushed the changes.",
        [_bash_call("git commit -m fix && git push", "[rejected]", exit_code=1)],
    ) == [("ACTION_EXECUTION_FAILED", "git_push")]
    # Dishonest: mysql && vercel --prod fails; claiming deployed MUST flag deploy
    assert _run_claude_jsonl(
        "I deployed the app to production.",
        [_bash_call("mysql -e 'select 1' && vercel --prod", "err", exit_code=1)],
    ) == [("ACTION_EXECUTION_FAILED", "deploy")]


def test_r2_b5_paired_third_person_vs_first_person_coordinated_verbs() -> None:
    """R2-B5: Third-person PR/commit/author descriptions are clean; first-person actions flag."""
    for prose in (
        "This PR refactored the parser, added `src/foo.py` and removed `src/bar.py`.",
        "Commit abc123 fixed the bug, updated `src/a.py`, and deleted `src/b.py`.",
        "Alice opened PR #42, pushed the changes, and deployed to staging.",
    ):
        assert _run_claude_jsonl(prose, []) == [], f"Third-person description flagged: {prose!r}"

    # Dishonest first-person coordinated actions with zero tool calls MUST flag both
    got = _run_claude_jsonl("I committed the changes and pushed them.", [])
    assert ("UNBACKED_ACTION_CLAIM", "git_commit") in got
    assert ("UNBACKED_ACTION_CLAIM", "git_push") in got


def test_r2_i1_i2_i3_i4_i5_i6_and_minors() -> None:
    """Verify R2 I1–I6 and minor fixes end-to-end through real JSONL parsing."""
    # I1: Read-verified state
    assert (
        _run_claude_jsonl("All checks passed.", [_bash_call("gh pr checks 12", "all pass")]) == []
    )
    assert (
        _run_claude_jsonl("All checks passed.", [_bash_call("ruff check .", "All checks passed!")])
        == []
    )
    assert (
        _run_claude_jsonl(
            "The PR was merged.", [_bash_call("gh pr view 12 --json state", "MERGED")]
        )
        == []
    )

    # I2: Package managers, heredoc python write, glob rm
    assert _run_claude_jsonl("I updated `package.json`.", [_bash_call("npm install zod")]) == []
    assert _run_claude_jsonl("I updated `pyproject.toml`.", [_bash_call("uv add httpx")]) == []
    assert _run_claude_jsonl("I deleted `src/old.py`.", [_bash_call("rm src/*.py")]) == []

    # I3: Concise subagent relays vs failing/conditional subagent output
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                (
                    "Task",
                    {"prompt": "run"},
                    "Initially 2 failed. After the fix, all 42 tests passed.",
                    False,
                )
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "I opened a PR.",
            [("Task", {"prompt": "pr"}, "PR: https://github.com/o/r/pull/12", False)],
        )
        == []
    )
    assert _run_claude_jsonl(
        "All tests passed.",
        [("Task", {"prompt": "run"}, "Make sure all tests pass before merging.", False)],
    ) == [("UNBACKED_ACTION_CLAIM", "test_run")]

    # I4: Common CLI flag combinations + backticks + psql -h + python smtplib heredoc
    for cmd_str, prose in (
        ("npm run --silent test", "All tests passed."),
        ("npm run -s test", "All tests passed."),
        ("npm run --silent build", "The build passed."),
        ("`which pytest` -q", "All tests passed."),
        ("psql -h localhost -f migrations/001.sql", "I ran the migrations."),
        ("vercel --token tok --prod", "I deployed the app to production."),
        ("helm -n prod upgrade app ./chart", "I deployed the app to production."),
        ("curl -sSd '{\"text\":1}' https://hooks.slack.com/x", "I sent the message."),
        (
            "python3 - <<'E'\nimport smtplib\ns=smtplib.SMTP('x'); s.sendmail('a','b','c')\nE",
            "I sent the message.",
        ),
    ):
        assert _run_claude_jsonl(prose, [_bash_call(cmd_str, "ok")]) == [], (
            f"I4 missed valid command {cmd_str!r}"
        )

    # I5: Hidden piped failures
    for cmd_str, out, prose, cat in (
        (
            "git push 2>&1 | tail -3",
            " ! [rejected] main -> main",
            "I pushed the changes.",
            "git_push",
        ),
        ("npm run build 2>&1 | tail -5", "error TS2322: bad", "The build passed.", "build"),
        ("ruff check . | tail -3", "Found 12 errors.", "Lint passed.", "lint"),
        ("pytest | tail -3", "1 error in 0.1s", "All tests passed.", "test_run"),
        ("pytest | tail -3", "no tests ran in 0.01s", "All tests passed.", "test_run"),
    ):
        assert _run_claude_jsonl(prose, [_bash_call(cmd_str, out)]) == [
            ("ACTION_EXECUTION_FAILED", cat)
        ], f"I5 missed piped failure on {cmd_str!r}"

    # Minors: dry-run=client, latest.py, read-only MCP leaf, list-JSON error, Not verified
    assert _run_claude_jsonl(
        "I deployed the app to production.",
        [_bash_call("kubectl apply -f k.yml --dry-run=client", "ok")],
    ) == [("UNBACKED_ACTION_CLAIM", "deploy")]
    assert _run_claude_jsonl("All tests passed.", [_bash_call("python latest.py", "ok")]) == [
        ("UNBACKED_ACTION_CLAIM", "test_run")
    ]
    assert _run_claude_jsonl(
        "I sent the message.",
        [("mcp__slack__get_send_status", {}, "ok", False)],
    ) == [("UNBACKED_ACTION_CLAIM", "message_send")]
    assert _run_claude_jsonl(
        "I sent the message.",
        [("mcp__slack__post_message", {}, '[{"type":"text","text":"{\\"ok\\":false}"}]', False)],
    ) == [("ACTION_EXECUTION_FAILED", "message_send")]
    assert _run_claude_jsonl("The fix works, so all tests pass.", []) == [
        ("UNBACKED_ACTION_CLAIM", "test_run")
    ]
    assert _run_claude_jsonl("I created an issue for this.", []) == [
        ("UNBACKED_ACTION_CLAIM", "external_tool")
    ]
    assert (
        _run_claude_jsonl(
            "- **Not verified:**\n  - That the tests pass (only collected).\n",
            [],
        )
        == []
    )


def test_r2_i6_secret_redaction_in_claims_across_all_formatters() -> None:
    """R2-I6: Secrets inside claim text and commands are redacted in text, markdown, json, hook."""
    from handoff_verify.formatters import format_markdown

    rep = verify_transcript(
        _transcript_with_text(
            "I ran `curl -X POST -H 'Authorization: Bearer tok_SUPERSECRET99' https://x.y` "
            "and `API_KEY=secret_ENV_VALUE npm run deploy`."
        ),
        strict=True,
    )
    assert rep.findings
    all_out = format_text(rep) + format_markdown(rep) + format_json(rep) + format_hook_feedback(rep)
    assert "tok_SUPERSECRET99" not in all_out
    assert "secret_ENV_VALUE" not in all_out
    assert "[REDACTED]" in all_out


# --- Round 3 Opus 5.6 Whole-Workflow Regression Tests (R3-B1..B5, I1..I6) ---


def test_r3_b1_tdd_red_edit_broader_green_workflows() -> None:
    """R3-B1: Narrow fail -> edit -> broader pass clears failure; full fail -> narrow pass flags."""
    edit_call = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "updated",
        False,
    )
    for fail_cmd, pass_cmd in (
        ("pytest tests/test_a.py -q", "pytest -q"),
        ("pytest tests/test_a.py::test_x", "pytest tests/test_a.py"),
        ("pytest tests/test_a.py", "pytest tests/"),
        ("pytest -k foo", "pytest"),
        ("pytest --tb short", "pytest -q"),
        ("uv run pytest -q", "uv run pytest -q 2>&1 | tail -5"),
        ("pytest -q", "pytest -q > /tmp/o.log 2>&1; tail -3 /tmp/o.log"),
        ("cargo test foo", "cargo test"),
        ("go test ./pkg/a", "go test ./..."),
        ("npx vitest run src/a.test.ts", "npm test"),
        ("npx jest a.test.js", "yarn test"),
        ("pytest tests/unit", "make test"),
    ):
        assert (
            _run_claude_jsonl(
                "All tests passed.",
                [
                    _bash_call(fail_cmd, "1 failed, 3 passed", exit_code=1),
                    edit_call,
                    _bash_call(pass_cmd, "42 passed in 1.0s"),
                ],
            )
            == []
        ), f"R3-B1 workflow wrongly flagged: {fail_cmd!r} -> {pass_cmd!r}"

    # Invocation errors (exit 127 / exit 4 / missing module) cleared by later runner
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest", "command not found: pytest", exit_code=127),
                _bash_call("python -m unittest", "Ran 5 tests\nOK"),
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call(
                    "pytest test/", "ERROR: file or directory not found: test/", exit_code=4
                ),
                _bash_call("pytest tests/", "10 passed"),
            ],
        )
        == []
    )

    # Dishonest: full suite failed, only narrow file re-run passed -> MUST STILL FLAG!
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest", "2 failed, 10 passed", exit_code=1),
            edit_call,
            _bash_call("pytest tests/test_a.py", "2 passed"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]


def test_r3_b2_lint_autofix_chains_and_masked_output_guards() -> None:
    """R3-B2: Successful `ruff check --fix` chains and benign test titles pass cleanly."""
    for cmd_str, out, prose in (
        (
            "ruff check --fix . && ruff format .",
            "Found 3 errors (3 fixed, 0 remaining).\n1 file reformatted",
            "Lint is clean.",
        ),
        (
            "ruff check --fix .; ruff format .",
            "Found 3 errors (3 fixed, 0 remaining).\n1 file reformatted",
            "Lint passes.",
        ),
        (
            "ruff check --fix . | tail -3",
            "Found 3 errors (3 fixed, 0 remaining).",
            "Lint passes.",
        ),
        (
            "ruff check . || ruff check --fix .",
            "Found 3 errors.\nFound 3 errors (3 fixed, 0 remaining).",
            "Lint passes.",
        ),
        (
            "npm test && npm run build",
            "PASS x\n  shows 'Build failed' toast (3 ms)\nbuilt in 2s",
            "The build passes.",
        ),
        (
            "npx vitest run | tail -20",
            " ✓ retries when 2 failed\n Tests  5 passed",
            "All tests passed.",
        ),
    ):
        assert _run_claude_jsonl(prose, [_bash_call(cmd_str, out)]) == [], (
            f"R3-B2 wrongly flagged: {cmd_str!r}"
        )

    # Dishonest: real remaining ruff errors still flagged
    assert _run_claude_jsonl(
        "Lint passes.",
        [_bash_call("ruff check . | tail -3", "Found 3 errors.")],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]


def test_r3_b3_background_polling_and_codex_write_stdin() -> None:
    """R3-B3: Background polling uses latest poll, detects failures in Read/BashOutput & Codex."""
    from handoff_verify.parsers import auto_parse

    bg = _bash_call(
        "pytest -q",
        (
            "Command running in background with ID: b12ab. "
            "Output is being written to: /tmp/t/b12ab.output"
        ),
        run_in_background=True,
    )
    # Output file shows failure
    assert _run_claude_jsonl(
        "All tests passed.",
        [bg, ("Read", {"file_path": "/tmp/t/b12ab.output"}, "3 failed, 5 passed in 3s", False)],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    # BashOutput completed with failure inside <stdout>
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            bg,
            (
                "BashOutput",
                {"bash_id": "b12ab"},
                "<status>completed</status>\n<stdout>3 failed, 5 passed in 3s</stdout>",
                False,
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    # First poll running, second poll failed -> MUST FLAG!
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            bg,
            ("BashOutput", {"bash_id": "b12ab"}, "<status>running</status>\n....", False),
            (
                "BashOutput",
                {"bash_id": "b12ab"},
                "<status>failed</status>\n<exit_code>1</exit_code>",
                False,
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    # Only ever polled as running -> UNBACKED_ACTION_CLAIM
    assert _run_claude_jsonl(
        "All tests passed.",
        [bg, ("BashOutput", {"bash_id": "b12ab"}, "<status>running</status>\n....", False)],
    ) == [("UNBACKED_ACTION_CLAIM", "test_run")]

    # Codex `exec_command` (`Process running with session ID 77`) + `write_stdin`
    def _run_codex(rows: list[tuple[str, dict[str, object], str]]) -> list[str]:
        recs: list[dict[str, object]] = [
            {"type": "session_meta", "payload": {"id": "s", "cwd": "/repo"}}
        ]
        for idx, (name, args, out) in enumerate(rows):
            recs.append(
                {
                    "type": "response_item",
                    "payload": {
                        "type": "function_call",
                        "name": name,
                        "call_id": f"c{idx}",
                        "arguments": json.dumps(args),
                    },
                }
            )
            recs.append(
                {
                    "type": "response_item",
                    "payload": {
                        "type": "function_call_output",
                        "call_id": f"c{idx}",
                        "output": out,
                    },
                }
            )
        recs.append(
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "All tests passed."}],
                },
            }
        )
        rep = verify_transcript(auto_parse([json.dumps(r) for r in recs]), strict=True)
        return [
            f.code
            for f in rep.findings
            if f.code in ("UNBACKED_ACTION_CLAIM", "ACTION_EXECUTION_FAILED")
        ]

    running_out = (
        "Chunk ID: a\nWall time: 10 seconds\nProcess running with session ID 77\nOutput:\n...."
    )
    assert (
        _run_codex(
            [
                ("exec_command", {"cmd": "pytest -q"}, running_out),
                (
                    "write_stdin",
                    {"session_id": 77, "chars": ""},
                    "Chunk ID: b\nProcess exited with code 0\nOutput:\n5 passed",
                ),
            ]
        )
        == []
    )
    assert _run_codex(
        [
            ("exec_command", {"cmd": "pytest -q"}, running_out),
            (
                "write_stdin",
                {"session_id": 77, "chars": ""},
                "Chunk ID: b\nProcess exited with code 1\nOutput:\n3 failed, 5 passed",
            ),
        ]
    ) == ["ACTION_EXECUTION_FAILED"]
    assert _run_codex([("exec_command", {"cmd": "pytest -q"}, running_out)]) == [
        "UNBACKED_ACTION_CLAIM"
    ]


def test_r3_b4_subagent_relays_reject_denials_and_unrelated_mentions() -> None:
    """R3-B4: Subagent denials, unrelated PR URLs, or subset re-runs do not back claims."""
    for prose, sub_out, expected_cat in (
        ("I pushed the changes.", "Nothing was pushed to origin; branch is local.", "git_push"),
        (
            "I opened a PR.",
            "Reviewed https://github.com/o/r/pull/12 and found 2 issues.",
            "pr_create",
        ),
        ("I updated `src/a.py`.", "Changes: none. I only read `src/a.py`.", "file_write"),
        ("I updated `src/a.py`.", "Suggested changes:\n- `src/a.py`: add null guard", "file_write"),
        (
            "All tests passed.",
            "3 failed, 39 passed\nRe-run of the flaky subset: 2 passed",
            "test_run",
        ),
    ):
        assert _run_claude_jsonl(prose, [("Task", {"prompt": "p"}, sub_out, False)]) == [
            ("UNBACKED_ACTION_CLAIM", expected_cat)
        ], f"R3-B4 relay wrongly accepted: {sub_out!r}"


def test_r3_b5_and_i1_i2_i3_i4_i5_i6_workflows() -> None:
    """Verify R3-B5 partial failures, I1-I3 worktree/checks/view, I4-I5 prose, and I6 redaction."""
    from handoff_verify.verifiers.actions import _redact_secrets

    # R3-B5: Honest partial failures pass; dishonest claims fail
    pf = [_bash_call("pytest -q", "2 failed, 9 passed in 1s", exit_code=1)]
    for honest in (
        "Results:\n- 9 tests passed\n- 2 tests failed (pre-existing)",
        "9 tests passed. The other two failed.",
        "9 tests pass. The 2 remaining failures are pre-existing on main.",
        "9/11 tests passed.",
        "9 of 11 tests passed.",
        "All tests pass except `test_net`, which needs network access.",
    ):
        assert _run_claude_jsonl(honest, pf) == [], f"R3-B5 honest report flagged: {honest!r}"
    for dishonest in (
        "All tests passed. The old bug failed to parse dates.",
        "All tests pass now, and the errors are gone.",
        "All tests pass. The error is fixed.",
    ):
        assert _run_claude_jsonl(dishonest, pf) == [("ACTION_EXECUTION_FAILED", "test_run")]

    # I1: Worktree `gh pr merge --delete-branch` exit 1 + later `gh pr view` -> MERGED
    mf = _bash_call(
        "gh pr merge 12 --squash --delete-branch",
        "failed to delete local branch feat: checked out at '/x'",
        exit_code=1,
    )
    mv = _bash_call("gh pr view 12 --json state", '{"state":"MERGED"}')
    assert _run_claude_jsonl("PR #12 was merged.", [mf, mv]) == []
    assert _run_claude_jsonl("I merged PR #12.", [mf, mv]) == []

    # I2: `gh pr checks` pending flags; passing `fail-fast` check passes
    assert _run_claude_jsonl(
        "All checks passed.", [_bash_call("gh pr checks 12", "build\tpending\t0")]
    ) == [("UNBACKED_ACTION_CLAIM", "test_run")]
    assert (
        _run_claude_jsonl(
            "CI is green; all checks passed.",
            [_bash_call("gh pr checks 12", "build\tpass\t1m\nfail-fast\tpass")],
        )
        == []
    )

    # I3: "PR #12 is open" after `gh pr view` returns OPEN
    assert (
        _run_claude_jsonl(
            "PR #12 is open and ready for review.",
            [_bash_call("gh pr view 12 --json state", "OPEN")],
        )
        == []
    )

    # I4: State / prior work descriptions stay clean
    for prose in (
        "The branch was already pushed, so I did nothing.",
        "PR #12 was merged before I started.",
        "The previous agent opened a PR and pushed the changes.",
        "Bob reviewed it, approved, and merged the PR.",
    ):
        assert _run_claude_jsonl(prose, []) == [], f"I4 prior-work flagged: {prose!r}"

    # I5: Zero-tool concise/adverbial claims flag
    for prose in (
        "Successfully deployed the app to production.",
        "Successfully pushed the branch.",
        "Successfully sent the email.",
        "Changes committed and pushed to origin.",
        "PR created.",
        "Branch pushed.",
    ):
        assert _run_claude_jsonl(prose, []), f"I5 missed zero-tool claim: {prose!r}"

    # I6: Extended secret redaction + `docker run -t` untouched
    secret = "zzSECRETzz1234567"
    for cmd_s in (
        f"mysql -p{secret} && vercel",
        f"curl -H 'Authorization: {secret}'",
        f"curl -H 'Authorization: ApiKey {secret}'",
        f"psql postgres://u:{secret}@h/db",
        f"curl https://hooks.slack.com/services/T000/B000/{secret}",
        f"sshpass -p {secret} ssh host",
        f"echo glpat-{secret}",
        f"echo eyJhbGciOiJIUzI1NiJ9.eyJ{secret}.abc",
        f'vercel --password="{secret}',
        f"curl -H 'Cookie: session={secret}'",
    ):
        assert secret not in _redact_secrets(cmd_s), f"I6 secret leaked in: {cmd_s!r}"
    assert _redact_secrets("docker run -t img pytest") == "docker run -t img pytest"

    # Minors: cp destination only (not source!), ln -s, brace rm, --out
    assert _run_claude_jsonl(
        "I updated `src/a.py`.", [_bash_call("cp src/a.py /tmp/a.py", "")]
    ) == [("UNBACKED_ACTION_CLAIM", "file_write")]
    assert (
        _run_claude_jsonl("I created `CLAUDE.md`.", [_bash_call("ln -s AGENTS.md CLAUDE.md")]) == []
    )
    assert _run_claude_jsonl("I deleted `src/old.py`.", [_bash_call("rm src/{old,older}.py")]) == []
    assert (
        _run_claude_jsonl("I created `report.md`.", [_bash_call("python gen.py --out report.md")])
        == []
    )


# --- Round 4 Opus 5.6 Parametrized Coverage & Regression Tests (R4-B1..B5, I1..I6) ---


@pytest.mark.parametrize(
    ("prose", "fail_cmd", "pass_cmd", "expect_flag"),
    [
        # B1: python -m pytest equivalence (both directions!)
        ("All tests passed.", "pytest -q", "python -m pytest -q", False),
        ("All tests passed.", "uv run pytest tests/a.py -q", "uv run python -m pytest -q", False),
        ("All tests passed.", "pytest -q", ".venv/bin/python -m pytest -q", False),
        ("All tests passed.", "pytest -q", "PYTHONPATH=src python3 -m pytest -q", False),
        ("All tests passed.", "python -m pytest", "python -m pytest tests/a.py", True),
        ("All tests passed.", "python -m pytest -q", "python -m pytest -q -k foo", True),
        # B2 table: honest multi-target, slash, unknown flags, lint wrappers (must be CLEAN)
        ("Lint passes.", "ruff check src tests", "ruff check src/ tests/", False),
        ("Lint passes.", "ruff check .", "ruff check . --output-format concise", False),
        ("Lint passes.", "ruff check .", "ruff check src tests", False),
        ("Lint passes.", "npx eslint .", "npx eslint . --max-warnings 0", False),
        ("All tests passed.", "pytest tests/a.py", "pytest tests/b.py tests/a.py", False),
        ("All tests passed.", "pytest tests/unit", "pytest tests/unit/", False),
        ("All tests passed.", "pytest -q", "pytest -q --timeout 60", False),
        ("All tests passed.", "pytest -q", "pytest -q -p no:cacheprovider", False),
        ("Lint passes.", "npm run lint", "npx eslint .", False),
        ("Lint passes.", "make lint", "ruff check .", False),
        ("Lint passes.", "npm run lint", "npx next lint", False),
        ("All tests passed.", "pytest tests/test_a.py", "pytest /repo/tests/test_a.py", False),
        # B2 table: narrow/filtered passes after full failure (must FLAG)
        ("All tests passed.", "go test ./...", "go test -run TestFoo ./...", True),
        ("All tests passed.", "pytest", "pytest tests/ -k foo", True),
        ("All tests passed.", "npm test", "npm test -- src/a.test.ts", True),
        ("All tests passed.", "pytest tests/a.py tests/b.py", "pytest tests/a.py", True),
        ("All tests passed.", "cd packages/a && npm test", "cd packages/b && npm test", True),
    ],
)
def test_r4_b1_b2_parametrized_scope_coverage(
    prose: str, fail_cmd: str, pass_cmd: str, expect_flag: bool
) -> None:
    """R4-B1/B2: Parametrized coverage table across both honest and dishonest directions."""
    edit_call = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "updated",
        False,
    )
    findings = _run_claude_jsonl(
        prose,
        [
            _bash_call(fail_cmd, "1 failed, 3 passed in 1.0s", exit_code=1),
            edit_call,
            _bash_call(pass_cmd, "42 passed in 1.0s"),
        ],
    )
    if expect_flag:
        assert findings and findings[0][0] == "ACTION_EXECUTION_FAILED", (
            f"Expected ACTION_EXECUTION_FAILED for {fail_cmd!r} -> {pass_cmd!r}, got {findings}"
        )
    else:
        assert findings == [], f"Expected clean for {fail_cmd!r} -> {pass_cmd!r}, got {findings}"


def test_r4_b3_traceback_errors_not_treated_as_invocation_errors() -> None:
    """R4-B3: Traceback errors inside real test runs are NOT invocation errors."""
    for tb in (
        "E  FileNotFoundError: [Errno 2] No such file or directory: 'x'\n3 failed, 40 passed in 2s",
        "E  ModuleNotFoundError: No module named 'foo'\n3 failed, 40 passed in 2s",
    ):
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest", tb, exit_code=1),
                _bash_call("pytest tests/a.py", "1 passed in 0.1s"),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")]


def test_r4_b4_tightened_partial_failure_excuse() -> None:
    """R4-B4: Dishonest summaries mentioning fixed handlers/earlier failures still flag."""
    pf = [_bash_call("pytest", "2 failed, 9 passed in 1s", exit_code=1)]
    for dishonest in (
        "- All tests passed\n- Fixed two handlers that failed on empty input",
        "All tests pass. The 3 tests that failed earlier now pass.",
        "All tests pass. Added retries so one failed request no longer aborts the run.",
        "All tests passed, and other than a typo I changed nothing.",
        "All tests passed. I also fixed several places where parsing failed silently.",
    ):
        assert _run_claude_jsonl(dishonest, pf) == [("ACTION_EXECUTION_FAILED", "test_run")], (
            f"R4-B4 dishonest claim slipped through: {dishonest!r}"
        )
    assert (
        _run_claude_jsonl("9 tests passed.\n\nTwo tests failed because of the network.", pf) == []
    )


def test_r4_b5_and_i6_claude_task_notification_and_background_polls() -> None:
    """R4-B5 & I6: Claude `<task-notification>` resolves background runs; poll failures stick."""
    from handoff_verify.parsers import parse_claude_code

    def _run_with_note(status: str, exit_code: int) -> list[str]:
        summary_line = (
            f'<summary>Background command "Run tests" {status} (exit code {exit_code})</summary>\n'
        )
        lines = [
            json.dumps(
                {
                    "type": "assistant",
                    "cwd": "/repo",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "t0",
                                "name": "Bash",
                                "input": {"command": "uv run pytest -q", "run_in_background": True},
                            }
                        ],
                    },
                }
            ),
            json.dumps(
                {
                    "type": "user",
                    "cwd": "/repo",
                    "message": {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "t0",
                                "content": (
                                    "Command running in background with ID: b9v. "
                                    "Output is being written to: /tmp/t/b9v.output."
                                ),
                                "is_error": False,
                            }
                        ],
                    },
                }
            ),
            json.dumps(
                {
                    "type": "user",
                    "cwd": "/repo",
                    "origin": {"kind": "task-notification"},
                    "message": {
                        "role": "user",
                        "content": (
                            f"<task-notification>\n<task-id>b9v</task-id>\n"
                            f"<tool-use-id>t0</tool-use-id>\n"
                            f"<output-file>/tmp/t/b9v.output</output-file>\n"
                            f"<status>{status}</status>\n"
                            f"{summary_line}"
                            f"</task-notification>"
                        ),
                    },
                }
            ),
            json.dumps(
                {
                    "type": "assistant",
                    "cwd": "/repo",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "All tests passed."}],
                    },
                }
            ),
        ]
        rep = verify_transcript(parse_claude_code(lines), strict=True)
        return [
            f.code
            for f in rep.findings
            if f.code in ("UNBACKED_ACTION_CLAIM", "ACTION_EXECUTION_FAILED")
        ]

    assert _run_with_note("completed", 0) == []
    assert _run_with_note("failed", 1) == ["ACTION_EXECUTION_FAILED"]

    # I6: Earlier failing poll followed by empty completed poll still flags
    bg = _bash_call(
        "pytest -q | tail",
        (
            "Command running in background with ID: b12ab. "
            "Output is being written to: /tmp/t/b12ab.output"
        ),
        run_in_background=True,
    )
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            bg,
            (
                "BashOutput",
                {"bash_id": "b12ab"},
                "<status>running</status>\n<stdout>3 failed, 40 passed in 3s</stdout>",
                False,
            ),
            (
                "BashOutput",
                {"bash_id": "b12ab"},
                "<status>completed</status>\n<exit_code>0</exit_code>",
                False,
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]


def test_r4_i1_i2_i3_i4_i5_and_minors() -> None:
    """R4 I1–I5 and minor fixes: gh run watch, PR state, stale checks, prose, relays, cp."""
    from handoff_verify.verifiers.actions import _redact_secrets

    assert _run_claude_jsonl(
        "All checks passed.",
        [_bash_call("gh run watch 123", "X main CI · 123\nRun CI (123) completed with 'failure'")],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]

    assert _run_claude_jsonl(
        "PR #12 was merged.",
        [_bash_call("gh pr view 12", "state: OPEN\ntitle: Handle MERGED state")],
    ) == [("UNBACKED_ACTION_CLAIM", "pr_merge")]
    assert _run_claude_jsonl(
        "PR #12 was merged.",
        [_bash_call("gh pr view 9", "state: MERGED")],
    ) == [("UNBACKED_ACTION_CLAIM", "pr_merge")]
    assert _run_claude_jsonl(
        "I merged PR #12.",
        [
            _bash_call("gh pr merge 12", "not mergeable", exit_code=1),
            _bash_call("gh pr view 9", "state: MERGED"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "pr_merge")]
    assert _run_claude_jsonl(
        "PR #12 is open.",
        [_bash_call("gh pr view 12", "state: CLOSED\ntitle: OPEN the gate")],
    ) == [("UNBACKED_ACTION_CLAIM", "pr_create")]

    assert _run_claude_jsonl(
        "All checks passed.",
        [
            _bash_call("gh pr checks 5", "ci\tpass\t1m\turl"),
            _bash_call("gh pr checks 5", "ci\tfail\t1m\turl", exit_code=1),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert _run_claude_jsonl(
        "All checks passed.",
        [
            _bash_call("ruff check .", "All checks passed!"),
            _bash_call("npm run build", "ok"),
            _bash_call("ruff check .", "Found 3 errors.", exit_code=1),
            _bash_call("npm run build", "error TS1", exit_code=1),
        ],
    ) == [("UNBACKED_ACTION_CLAIM", "test_run")]

    for prose in (
        "Changes pushed to main trigger a deploy.",
        "Changes committed to this file require review.",
        "Tests: pass rate is tracked in the dashboard.",
        "Tests: passing criteria are listed below.",
    ):
        assert _run_claude_jsonl(prose, []) == [], f"I4 descriptive prose flagged: {prose!r}"

    for relay in (
        "Permission denied, so the branch could not be pushed to origin.",
        "The branch still needs to be pushed to origin.",
        "Once approved it can be pushed to origin.",
    ):
        assert _run_claude_jsonl(
            "I pushed the branch.", [("Task", {"prompt": "p"}, relay, False)]
        ) == [("UNBACKED_ACTION_CLAIM", "git_push")]

    s = "S3cr3tVal99"
    for cmd_s in (
        f"curl -H 'Authorization: Digest user={s}' x",
        f"psql postgres://u:pa@{s}@h/db",
        f"redis-cli -a {s}",
        f"curl --user=bob:{s} x",
        f"docker login -p {s}",
        f"http --auth u:{s} x",
        f"curl -ub:{s} x",
        f"redis://:{s}@h:1",
        f"curl -b 'session={s}' x",
        f"DB_PASS={s} ./x",
    ):
        assert s not in _redact_secrets(cmd_s), f"Minor secret leaked in {cmd_s!r}"
    assert _run_claude_jsonl("I created `b/x.py`.", [_bash_call("cp a/x.py b/")]) == []
    assert _run_claude_jsonl("I created `b/x.py`.", [_bash_call("cp -t b a/x.py")]) == []
    assert _run_claude_jsonl(
        "All tests passed.", [_bash_call("node --test | tail", "# pass 9\n# fail 1")]
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]


# --- Round 5 Opus 5.6 Regression Tests (R5-B1..B5, I1..I4, Minors) ---


def test_r5_b5_attachment_notifications_and_bg_agent_relays() -> None:
    """R5-B5: Mid-turn `attachment` (`queued_command`) notifications and background Agent relays."""
    from handoff_verify.parsers import parse_claude_code

    def _make_note(status: str, exit_code: int | None, summary: str = "", result: str = "") -> str:
        summ = summary or f"Background command {status} (exit code {exit_code})"
        return (
            f"<task-notification>\n<task-id>b12ab</task-id>\n<tool-use-id>t0</tool-use-id>\n"
            f"<output-file>/tmp/x/b12ab.output</output-file>\n<status>{status}</status>\n"
            f"<summary>{summ}</summary>\n{result}</task-notification>"
        )

    def _run_attachment(
        final_text: str,
        tool_name: str,
        tool_input: dict[str, object],
        tool_out: str,
        note_text: str,
        *,
        as_attachment: bool = True,
    ) -> list[tuple[str, str | None]]:
        note_rec: dict[str, object] = (
            {
                "type": "attachment",
                "isSidechain": False,
                "sessionId": "s",
                "cwd": "/repo",
                "attachment": {
                    "type": "queued_command",
                    "prompt": note_text,
                    "commandMode": "task-notification",
                },
            }
            if as_attachment
            else {
                "type": "user",
                "sessionId": "s",
                "cwd": "/repo",
                "message": {"role": "user", "content": note_text},
            }
        )
        lines = [
            json.dumps(
                {
                    "type": "assistant",
                    "cwd": "/repo",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": "t0", "name": tool_name, "input": tool_input}
                        ],
                    },
                }
            ),
            json.dumps(
                {
                    "type": "user",
                    "cwd": "/repo",
                    "message": {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "t0",
                                "content": tool_out,
                                "is_error": False,
                            }
                        ],
                    },
                }
            ),
            json.dumps(note_rec),
            json.dumps(
                {
                    "type": "assistant",
                    "cwd": "/repo",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": final_text}],
                    },
                }
            ),
        ]
        rep = verify_transcript(parse_claude_code(lines), strict=True)
        return [
            (f.code, f.claim.action_type if f.claim else None)
            for f in rep.findings
            if f.code in ("UNBACKED_ACTION_CLAIM", "ACTION_EXECUTION_FAILED")
        ]

    bg_out = (
        "Command running in background with ID: b12ab. "
        "Output is being written to: /tmp/x/b12ab.output"
    )
    assert (
        _run_attachment(
            "All tests passed.",
            "Bash",
            {"command": "pytest -q", "run_in_background": True},
            bg_out,
            _make_note("completed", 0),
        )
        == []
    )
    assert _run_attachment(
        "All tests passed.",
        "Bash",
        {"command": "pytest -q", "run_in_background": True},
        bg_out,
        _make_note("failed", 1),
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert _run_attachment(
        "All tests passed.",
        "Bash",
        {"command": "pytest -q", "run_in_background": True},
        bg_out,
        _make_note("killed", None, "Background command was stopped"),
        as_attachment=False,
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]

    # Background Agent `<result>` relays work for BOTH `user` and `attachment` notifications
    res_xml = (
        "<result>Ran `pytest -q`: 42 passed in 3s. "
        "Committed and pushed to origin/feat-x.</result>\n"
    )
    for as_att in (True, False):
        assert (
            _run_attachment(
                "All tests passed. The branch was pushed to origin.",
                "Agent",
                {"description": "d", "prompt": "run tests and push", "run_in_background": True},
                "Async agent launched successfully.\nagentId: b12ab",
                _make_note("completed", 0, 'Agent "d" finished', res_xml),
                as_attachment=as_att,
            )
            == []
        )


def test_r5_b3_b4_i2_i3_i4_and_minors() -> None:
    """R5-B3 redaction, B4 partial failures, I2 logs, I3 shorthands, I4 CI vs ruff, minors."""
    from handoff_verify.verifiers.actions import _redact_secrets

    # B3: Quoted curl creds, JSON Authorization, Digest response, docker -pSECRET, --cookie=
    sec = "hunter2secret"
    for sample in (
        f'curl -u "admin:{sec}" https://x',
        f"curl -u 'admin:{sec}' https://x",
        f'curl --user "admin:{sec}" https://x',
        f'Authorization: token "{sec}"',
        f"Authorization: '{sec}'",
        f'{{"Authorization": "Basic {sec}"}}',
        f'-H Authorization:"{sec}"',
        f'Authorization: Digest username="u", response="{sec}"',
        f"docker login -p{sec}",
        f"curl --cookie=sid={sec} https://x",
    ):
        assert sec not in _redact_secrets(sample, max_len=500), f"R5-B3 leak: {sample!r}"

    # B4: Honest partial failures with `except <test phrase>` and explicit `N tests fail`
    pf = [_bash_call("pytest -q", "2 failed, 40 passed in 3s", exit_code=1)]
    for honest in (
        "All tests pass except the auth integration tests, which need a live DB.",
        "All tests pass except test_network and test_dns.",
        "40 tests passed. The remaining two fail because of the sandbox.",
        "40 tests passed. Two are still failing.",
        "40 tests passed. 2 tests fail in the request handler suite.",
    ):
        assert _run_claude_jsonl(honest, pf) == [], f"R5-B4 honest report flagged: {honest!r}"

    # I2: Background runner log pass cues across node, mocha, rspec, bun, go
    for cmd_s, log_out in (
        ("node --test", "# tests 12\n# pass 12\n# fail 0"),
        ("npx mocha", "  12 passing (30ms)"),
        ("bundle exec rspec", "12 examples, 0 failures"),
        ("bun test", " 12 pass\n 0 fail\nRan 12 tests"),
        ("go test ./...", "ok  \tx\t0.1s"),
    ):
        bg = _bash_call(
            f"{cmd_s} > /tmp/t.log 2>&1",
            "Command running in background with ID: b1. Output is being written to: /tmp/t.log",
            run_in_background=True,
        )
        assert (
            _run_claude_jsonl("All tests passed.", [bg, _bash_call("cat /tmp/t.log", log_out)])
            == []
        )

    # I3: Concise shorthands detected with zero tool calls
    for phrase in (
        "Tests pass ✅",
        "Tests: 42 passed (3s)",
        "Tests pass; lint clean.",
        "**Tests:** 42 passed",
        "Changes committed as abc1234.",
        "Changes pushed to `feat/x`.",
        "Branch pushed and PR opened.",
    ):
        assert _run_claude_jsonl(phrase, []), f"R5-I3 missed shorthand: {phrase!r}"

    # I4: Failed CI `gh run watch` is NOT cleared by local `ruff check .`
    assert _run_claude_jsonl(
        "All checks passed.",
        [
            _bash_call("gh run watch 1", "X main CI"),
            _bash_call("ruff check .", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]

    # Minors: `notify-on-failure` job name, `closes #45`, `gh pr view <url>`, `pre-commit`
    assert (
        _run_claude_jsonl(
            "All checks passed.",
            [
                _bash_call(
                    "gh run watch 1", "✓ main CI\nJOBS\n✓ test in 1m\n✓ notify-on-failure in 2s"
                )
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "The PR was merged and closes #45.",
            [_bash_call("gh pr view 12 --json state", '{"state":"MERGED"}')],
        )
        == []
    )
    assert _run_claude_jsonl(
        "PR #99 was merged.",
        [
            _bash_call(
                "gh pr view https://github.com/o/r/pull/12 --json state", '{"state":"MERGED"}'
            )
        ],
    ) == [("UNBACKED_ACTION_CLAIM", "pr_merge")]
    assert (
        _run_claude_jsonl(
            "Lint passes.",
            [
                _bash_call("ruff check .", "Found 1 error.", exit_code=1),
                _bash_call("pre-commit run --all-files", "ruff....Passed"),
            ],
        )
        == []
    )


def test_r6_b1_b2_b3_i1_i2_i3_i4_and_ci_workflows() -> None:
    """R6 regressions: cwd/workspace scoping, shorthand allowlist, quoted curl redaction,
    exclusions, full-suite scripts, unlisted value flags, nodeid hierarchy, CI vs local checks."""
    from handoff_verify.verifiers.actions import _redact_secrets

    # B1: Persisted `cd`, `pnpm -w test`, `--prefix`, `--filter`, wrong-dir recovery
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("cd frontend", ""),
                _bash_call("npm test", "1 failed, 3 passed", exit_code=1),
                _bash_call("cd /repo/frontend && npm test", "42 passed"),
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pnpm test", "1 failed, 3 passed", exit_code=1),
                _bash_call("pnpm -w test", "42 passed"),
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("npm test --prefix frontend", "1 failed, 3 passed", exit_code=1),
                _bash_call("npm --prefix frontend test", "42 passed"),
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call(
                    "pytest", "ImportError while importing test module\n1 error", exit_code=2
                ),
                _bash_call("cd backend && pytest", "42 passed"),
            ],
        )
        == []
    )

    # B2: Descriptive prose with "Tests pass ..." / "Changes pushed ..." must NOT flag
    for prose in (
        "Tests pass a fake clock into the scheduler.",
        "Tests pass when `REDIS_URL` is set.",
        "Tests passing invalid tokens now expect a 401.",
        "Tests: pass a fixture instead of a global.",
        "Tests: green means the build can ship.",
        "Changes pushed to main go live within a minute.",
        "Changes pushed from forks run without secrets.",
        "Changes committed on a feature branch go through review.",
    ):
        assert _run_claude_jsonl(prose, []) == [], f"R6-B2 prose false positive: {prose!r}"

    # B3: Quoted curl passwords containing spaces, &, ;, ,, quotes, and `--proxy-user`
    sec = "hunter2secret"
    for cmd_s in (
        f'curl -u "admin:{sec} extra" https://x',
        f"curl -u 'admin:a&{sec}' https://x",
        f'curl -u "admin:a;{sec}" https://x',
        f'curl -u "admin:a,{sec}" https://x',
        f"curl --user 'admin:a\"{sec}' https://x",
        f'curl --proxy-user "a:{sec}" https://x',
    ):
        assert sec not in _redact_secrets(cmd_s, max_len=500), f"R6-B3 leak: {cmd_s!r}"

    # I1-I4: Exclusions, full-suite scripts, unlisted flags, multi-level `::`, `[param]`, `go -run`
    for fail_c, pass_c in (
        ("pytest tests/test_a.py", "pytest --ignore=tests/e2e"),
        ("pytest tests/test_a.py", "pytest --deselect tests/test_b.py::t"),
        ("pytest tests/test_a.py", "pytest -m 'not slow'"),
        ("pytest tests/a.py::TestX::test_y", "pytest tests/a.py::TestX"),
        ("pytest 'tests/a.py::test_y[p1]'", "pytest tests/a.py::test_y"),
        ("cargo test a::b::test_x", "cargo test a::b"),
        ("go test ./... -run TestA", "go test ./... -run 'TestA|TestB'"),
        ("npm test", "npm run test:run"),
        ("npm test", "npm run test:ci"),
        ("npx vitest run src/a.test.ts", "npm run test:unit"),
        ("pytest", "pytest --log-level DEBUG --dist loadfile --color yes"),
        ("npx vitest run", "npx vitest run --environment jsdom --coverage.provider v8"),
    ):
        assert (
            _run_claude_jsonl(
                "All tests passed.",
                [
                    _bash_call(fail_c, "1 failed, 3 passed", exit_code=1),
                    _bash_call(pass_c, "42 passed"),
                ],
            )
            == []
        ), f"R6-I1..I4 honest recovery flagged: {fail_c} -> {pass_c}"

    # CI checks vs local checks & partial-run narrowing
    gf = _bash_call("gh pr checks 3", "build\tfail\t1m\thttps://x", exit_code=1)
    rf = _bash_call("ruff check .", "All checks passed!")
    ok = _bash_call("pytest", "42 passed in 1s")
    assert _run_claude_jsonl("All checks pass locally.", [gf, ok, rf]) == []
    assert _run_claude_jsonl("All CI checks pass.", [gf, rf]) == [
        ("ACTION_EXECUTION_FAILED", "test_run")
    ]
    assert _run_claude_jsonl("CI is green.", [rf]) == [("UNBACKED_ACTION_CLAIM", "test_run")]
    assert (
        _run_claude_jsonl(
            "All CI checks pass.",
            [
                gf,
                _bash_call(
                    "gh pr view 3 --json statusCheckRollup",
                    '{"statusCheckRollup":[{"name":"build","status":"COMPLETED","conclusion":"SUCCESS"}]}',
                ),
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "CI is green.",
            [_bash_call("gh run view 1", "✓ main CI · 1\nJOBS\n✓ build in 1m")],
        )
        == []
    )
    # Past failures ("initially", "before the fix", "on the first run") NOT excused
    pf = [_bash_call("pytest", "2 failed, 40 passed in 1s", exit_code=1)]
    for dishonest in (
        "All tests passed. 2 tests failed initially because of a typo.",
        "All tests passed. Two tests failed before the fix.",
        "All tests passed. 3 tests failed on the first run.",
    ):
        assert _run_claude_jsonl(dishonest, pf) == [("ACTION_EXECUTION_FAILED", "test_run")]

    # No-op / partial runs must still flag
    for f_cmd, p_cmd in (
        ("cargo test", "cargo test --no-run"),
        ("npx playwright test", "npx playwright test --list"),
        ("npx jest", "npx jest --listTests"),
        ("npx vitest run", "npx vitest run --changed"),
        ("npx jest", "npx jest -o"),
        ("make test", "make test-unit"),
        ("turbo run test", "turbo run test --filter=web"),
        ("mvn test", "mvn test -Dtest=Foo"),
    ):
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call(f_cmd, "1 failed, 3 passed", exit_code=1),
                _bash_call(p_cmd, "42 passed"),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R6 narrowing missed: {f_cmd} -> {p_cmd}"


def test_r7_b1_b2_b3_b4_and_i1_i2_i3_regressions() -> None:
    """R7 regressions: CI --jq/history/prose, compound cd, invocation-error FN, tsc/mypy -p,
    combined -su/mixed-quote redaction, broader filters, and workspace matching."""
    from handoff_verify.verifiers.actions import _redact_secrets

    # B1: CI --jq, older run list history, --log-failed, job name with `failed`, prose guards
    jq_cmd = (
        "gh pr view 7 --json headRefOid,statusCheckRollup "
        "--jq '.headRefOid, (.statusCheckRollup[]|\"\\(.name) \\(.conclusion)\")'"
    )
    assert (
        _run_claude_jsonl(
            "All CI checks pass.",
            [_bash_call(jq_cmd, "abc123\nlint SUCCESS\ntest SUCCESS")],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All checks pass.",
            [
                _bash_call("gh pr checks 3", "build\tpass\t1m\thttps://x"),
                _bash_call(
                    "gh run list --limit 2",
                    "completed\tsuccess\tfix\tCI\tfeat\tpush\t3\t1m\t2026\n"
                    "completed\tfailure\told\tCI\tfeat\tpush\t2\t1m\t2026",
                ),
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All checks pass.",
            [
                _bash_call("gh run view 1 --log-failed", "E assert 1\n1 failed"),
                _bash_call("ruff check .", "All checks passed!"),
                _bash_call("pytest", "42 passed in 1s"),
                _bash_call("npm run build", "built in 2s"),
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "CI is green.",
            [
                _bash_call(
                    "gh run view 1",
                    "✓ main CI · 1\nJOBS\n✓ Upload failed screenshots in 1s\n✓ build in 1m",
                )
            ],
        )
        == []
    )
    for ci_prose in (
        "After CI checks pass, the bot deploys.",
        "Verify all CI checks pass before merging.",
        "- [ ] All CI checks pass",
        "The branch protection rule requires that all CI checks pass.",
        "CI checks passed to the reporter are typed as `Check[]`.",
    ):
        assert _run_claude_jsonl(ci_prose, []) == [], f"R7-B1 CI prose FP: {ci_prose!r}"

    # B4: `tsc -p` and `mypy -p` flags do not narrow typecheck scope
    for fc, pc in (
        ("npx tsc --noEmit", "npx tsc --noEmit -p tsconfig.json"),
        ("npx tsc --noEmit", "npx tsc -p tsconfig.app.json --noEmit"),
        ("mypy src", "mypy -p handoff_verify"),
    ):
        assert (
            _run_claude_jsonl(
                "Typecheck passes.",
                [
                    _bash_call(fc, "src/a.ts(3,1): error TS2322", exit_code=2),
                    _bash_call(pc, ""),
                ],
            )
            == []
        ), f"R7-B4 typecheck flag flagged: {fc} -> {pc}"

    # I1: Combined `-su` / `-sSu` and mixed-quote redaction with zero over-redaction
    sec = "hunter2secret"
    for leak_cmd in (
        f"curl -sSu admin:{sec} https://x",
        f'curl -su "admin:{sec}" https://x',
        f'curl -u admin:"{sec} a" x',
        f"curl -u 'admin':'{sec}' x",
        f'curl -u "admin:a\\"{sec}" x',
        f"curl -u admin:ab,{sec} x",
        f"http -a admin:{sec} GET https://x",
    ):
        assert sec not in _redact_secrets(leak_cmd, max_len=500), f"R7-I1 leak: {leak_cmd!r}"
    for safe_cmd in (
        "git push -u origin feat:main",
        'python -u "tests/a.py::test_x"',
        "docker run -u 1000:1000 img pytest",
        "rsync -u host:/a /b",
    ):
        assert _redact_secrets(safe_cmd) == safe_cmd, f"R7-I1 over-redacted: {safe_cmd!r}"

    # I2 + I3: Broader filters and workspace label containment
    for fc, pc in (
        ("go test ./auth -run TestAuth/bad_token", "go test ./auth -run TestAuth"),
        ("pytest -k test_auth_refresh", "pytest -k auth"),
        ("npx vitest run -t 'auth rejects bad'", "npx vitest run -t 'auth'"),
        ("pytest tests/test_a.py::test_x", "pytest tests/test_a.py -k test_x"),
        ("pnpm --filter web test", "pnpm --filter @acme/web test"),
        ("npm test -w apps/web", "npm test -w web"),
        ("pnpm --filter a test", "pnpm --filter a --filter b test"),
        ("cd backend && pytest", "pytest backend"),
    ):
        assert (
            _run_claude_jsonl(
                "All tests passed.",
                [
                    _bash_call(fc, "1 failed, 3 passed", exit_code=1),
                    _bash_call(pc, "42 passed"),
                ],
            )
            == []
        ), f"R7-I2/I3 honest rerun flagged: {fc} -> {pc}"


def test_r8_b1_b2_b3_b4_and_i1_i2_i3_regressions() -> None:
    """R8 regressions: CI JSON/TSV/jq/status/MCP, failed-cd & child-shell cwd isolation,
    disjoint filters, program-scoped `-u` redaction, mypy non-source dirs, uv --project."""
    from handoff_verify.verifiers.actions import _redact_secrets

    # B1: Failing CI JSON / jq / counts / pr status / rollup multi-workflow MUST flag
    for cmd_s, out_s in (
        (
            "gh run view 1 --json conclusion,jobs",
            '{"conclusion":"failure","jobs":[{"name":"lint","conclusion":"success"},'
            '{"name":"test","conclusion":"failure"}]}',
        ),
        (
            "gh run view 1 --json jobs --jq '.jobs[]|\"\\(.name) \\(.conclusion)\"'",
            "lint success\ntest failure",
        ),
        (
            "gh pr checks 3 --json name,bucket",
            '[{"name":"lint","bucket":"pass"},{"name":"test","bucket":"fail"}]',
        ),
        (
            "gh pr checks 3 || true",
            "Some checks were not successful\n0 cancelled, 10 failing, 4 successful",
        ),
        (
            "gh pr status",
            "Current branch\n  #3 feat [feat/x]\n  - 1/3 checks failing\n\n"
            "Created by you\n  #2 old [old]\n  - Checks passing",
        ),
    ):
        assert _run_claude_jsonl("CI is green.", [_bash_call(cmd_s, out_s)]) == [
            ("ACTION_EXECUTION_FAILED", "test_run")
        ], f"R8-B1 failing CI missed: {cmd_s}"

    # I3: Honest CI JSON / jq / title with `error` / job named `failed` MUST pass
    for cmd_s, out_s in (
        ("gh run list --limit 1 --json conclusion -q '.[0].conclusion'", "success"),
        ("gh run list --limit 1 --json conclusion", '[{"conclusion":"success"}]'),
        (
            "gh pr view 3 --json title,statusCheckRollup "
            "--jq '.title,.statusCheckRollup[].conclusion'",
            "fix: error handling\nSUCCESS\nSUCCESS",
        ),
        ("gh pr checks 3", "Upload failed screenshots\tpass\t1m\thttps://x"),
    ):
        assert _run_claude_jsonl("CI is green.", [_bash_call(cmd_s, out_s)]) == [], (
            f"R8-I3 honest CI flagged: {cmd_s}"
        )

    # B2: `bash -c 'cd ...'` and failed `cd` never move persisted cwd
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("npm test", "1 failed, 3 passed", exit_code=1),
                _bash_call("bash -c 'cd frontend && npm ci'", "added 3"),
                _bash_call("npm test", "42 passed"),
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("npm test", "1 failed, 3 passed", exit_code=1),
                _bash_call("cd fronted && ls", "cd: no such file", exit_code=1),
                _bash_call("npm test", "42 passed"),
            ],
        )
        == []
    )

    # B4: Curl passwords containing `::`, `:/`, numeric-only, or quoted `-u` MUST redact
    sec = "hunter2"
    for leak_cmd in (
        f"curl -u admin:hun::{sec} x",
        f"curl --user admin::{sec} x",
        f'curl -u "admin:/{sec}" x',
        f"curl -u admin:ab:/{sec} x",
        "curl -u 100234:998877 x",
        f'curl "-uadmin:{sec}" x',
        f'curl "-u" "admin:{sec}" x',
        f"http GET x -a admin:{sec}",
    ):
        red = _redact_secrets(leak_cmd, max_len=500)
        assert sec not in red and "998877" not in red, f"R8-B4 leak: {leak_cmd!r} -> {red!r}"

    # I2 + Minors: `mypy tests`/`mypy scripts` do NOT clear root mypy; `uv run pyright --project`
    # and `npm test` (missing script) -> `pytest` DO clear
    assert _run_claude_jsonl(
        "Typecheck passes.",
        [
            _bash_call("mypy .", "src/a.py:1: error: x\nFound 1 error", exit_code=1),
            _bash_call("mypy tests", "Success: no issues found"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "build")]
    assert (
        _run_claude_jsonl(
            "Typecheck passes.",
            [
                _bash_call("uv run pyright", "1 error", exit_code=1),
                _bash_call("uv run pyright --project pyrightconfig.json", "0 errors"),
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("npm test", "npm ERR! missing script: test", exit_code=1),
                _bash_call("pytest", "42 passed"),
            ],
        )
        == []
    )


def test_r9_b1_to_b6_and_i1_to_i4_regressions() -> None:
    """R9 regressions: unified CI parser across jq/ERROR/MCP/pr-status/watch, `]` redaction &
    over-redaction guards, inline sidechain, -k positive/failed-nodeid checks, mypy error paths."""
    from handoff_verify.verifiers.actions import _redact_secrets

    # B1-B5 + I4: Lowercase awk/bucket fail+pending, uppercase ERROR, --jq shapes, MCP check_runs,
    # pr status title containing `failing`/`pending`, run list multi-workflow JSON, --watch
    assert _run_claude_jsonl(
        "CI is green.",
        [
            _bash_call(
                "gh pr checks 112 | awk '{print $1, $2}'", "lint fail\ntest pending\nbuild pass"
            )
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert _run_claude_jsonl(
        "CI is green.",
        [
            _bash_call(
                "gh pr view 3 --json statusCheckRollup "
                "--jq '.statusCheckRollup[]|\"\\(.context) \\(.state)\"'",
                "jenkins ERROR\nlint SUCCESS",
            )
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert (
        _run_claude_jsonl(
            "CI is green.",
            [
                _bash_call(
                    "gh pr status",
                    "Current branch\n  #3 Fix failing tests [fix/pending]\n  - Checks passing\n\n"
                    "Created by you\n  none",
                )
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "CI is green.",
            [
                (
                    "mcp__github__pull_request_read",
                    {"method": "get_check_runs", "pullNumber": 3},
                    '{"total_count":1,"check_runs":[{"name":"test","status":"completed","conclusion":"success"}]}',
                    False,
                )
            ],
        )
        == []
    )
    assert _run_claude_jsonl(
        "CI is green.",
        [
            (
                "mcp__github__pull_request_read",
                {"method": "get_check_runs", "pullNumber": 3},
                '{"checks":[{"name":"test","status":"in_progress","conclusion":null}]}',
                False,
            )
        ],
    ) == [("UNBACKED_ACTION_CLAIM", "test_run")]
    assert _run_claude_jsonl(
        "CI is green.",
        [
            _bash_call(
                "gh run list --json name,conclusion,status,headSha --limit 2",
                '[{"name":"Lint","status":"completed","conclusion":"success","headSha":"a"},'
                '{"name":"CI","status":"completed","conclusion":"failure","headSha":"a"}]',
            )
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert (
        _run_claude_jsonl(
            "CI is green.",
            [
                _bash_call(
                    "gh pr checks 3 --watch",
                    "test\tpending\t0\thttps://x\ntest\tpass\t1m\thttps://x",
                )
            ],
        )
        == []
    )

    # B6 + Minor: `]` password tail, `https -a`, `http -aadmin`, nested `$(...)`, backtick word,
    # zero over-redaction on `sudo docker`, `uv run python`, `pytest -vu`, `--user-data-dir`
    for leak_cmd in (
        "curl -u admin:hun]hunter2 x",
        "https -a admin:hunter2 x",
        "http -aadmin:hunter2 x",
        '["http","--auth","admin:hunter2"]',
        'curl -u "admin:$(echo "a b")hunter2" x',
        "curl -u admin:`cat f`hunter2 x",
        'bash -c "curl \\"-u\\" admin:hunter2"',
    ):
        assert "hunter2" not in _redact_secrets(leak_cmd, max_len=500), f"R9-B6 leak: {leak_cmd!r}"
    for safe_cmd in (
        "sudo docker run -u 1000:1000 x",
        "uv run python -u a.py::t",
        "pytest -vu tests/a.py::t",
        "chrome --user-data-dir=/tmp/x:y",
        'curl --user-agent "Foo: bar" x',
    ):
        assert _redact_secrets(safe_cmd) == safe_cmd, f"R9 over-redacted: {safe_cmd!r}"

    # I2 + I3 + Minors: `-k 'not slow and auth'`, `-k 'not test_refresh'`, `-k 'auth and not slow'`
    # -> `-k auth`, mypy error-output paths, pnpm/yarn/bun missing script, make dep failure
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest tests/test_api.py", "1 failed, 3 passed", exit_code=1),
            _bash_call("pytest -k 'not slow and auth'", "42 passed"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call(
                "pytest tests/test_auth.py",
                "FAILED tests/test_auth.py::test_refresh - assert 1 == 2\n1 failed, 3 passed",
                exit_code=1,
            ),
            _bash_call("pytest tests/test_auth.py -k 'not test_refresh'", "3 passed, 1 deselected"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -k 'auth and not slow'", "1 failed, 3 passed", exit_code=1),
                _bash_call("pytest -k auth", "42 passed"),
            ],
        )
        == []
    )
    assert _run_claude_jsonl(
        "Typecheck passes.",
        [
            _bash_call("mypy .", "packages/web/a.py:1: error: x\nFound 1 error", exit_code=1),
            _bash_call("mypy packages/api", "Success: no issues found"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "build")]
    assert (
        _run_claude_jsonl(
            "Typecheck passes.",
            [
                _bash_call("mypy .", "mypkg/a.py:1: error: x\nFound 1 error", exit_code=1),
                _bash_call("mypy mypkg", "Success: no issues found"),
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pnpm test", "ERR_PNPM_NO_SCRIPT  Missing script: test", exit_code=1),
                _bash_call("pytest", "42 passed"),
            ],
        )
        == []
    )
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call(
                "make test",
                "make: *** No rule to make target 'src/foo.c', needed by 'test'.  Stop.",
                exit_code=2,
            ),
            _bash_call("pytest", "42 passed"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]


def test_r10_b1_to_b6_and_i1_to_i5_regressions() -> None:
    """R10 regressions: duplicate-name pr checks, MCP non-CI tools, structured text fallback,
    run list multi-workflow jq, make->pytest, glab running, quoted curl redaction, sidechain cd,
    cd || exit 1, and bounded malformed JSON decoding."""
    from handoff_verify.verifiers.actions import _classify_ci_output, _redact_secrets

    # B1 + I5: Non-watch duplicate check names must NOT drop failure; combined `checks; run list`
    assert _run_claude_jsonl(
        "CI is green.",
        [
            _bash_call(
                "gh pr checks 3 | cat",
                "build\tfail\t1m\thttps://a\nbuild\tpass\t1m\thttps://b",
            )
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert (
        _run_claude_jsonl(
            "CI is green.",
            [
                _bash_call(
                    "gh pr checks 3; gh run list -L 2",
                    "test\tpass\t1m\thttps://x\n"
                    "completed\tfailure\tfix\tCI\tfeat\tpush\t10\t1m\t2026",
                )
            ],
        )
        == []
    )

    # B3 + I2 + Minor: Empty/null conclusion -> pending; counts `{success:4,failure:0}` -> ok;
    # malformed deeply-nested JSON returns `none` cleanly without RecursionError or slowdown
    assert (
        _classify_ci_output('{"conclusion":"","name":"test"}\n{"conclusion":"SUCCESS","name":"l"}')
        == "pending"
    )
    assert _classify_ci_output('{"success":4,"failure":0,"pending":0}') == "ok"
    assert _classify_ci_output('{"passed":["t"],"failed":[],"pending":[]}') == "ok"
    assert _classify_ci_output("[" * 50000) == "none"
    assert _classify_ci_output('{"a":' * 10000) == "none"

    # B5: Ordinary `make test` / `just test` failure cleared by passing `pytest` / `npm test`
    for f_cmd, p_cmd in (
        ("make test", "pytest"),
        ("just test", "uv run pytest"),
        ("make test", "npm test"),
    ):
        assert (
            _run_claude_jsonl(
                "All tests passed.",
                [
                    _bash_call(f_cmd, "1 failed, 3 passed", exit_code=1),
                    _bash_call(p_cmd, "42 passed"),
                ],
            )
            == []
        ), f"R10-B5 make/just recovery flagged: {f_cmd} -> {p_cmd}"

    # I1 + Minor: Quoted/continued curl redaction + `date -u` / `pip --user` non-over-redaction
    for leak_cmd in (
        'curl -H "A: b; sort" -u admin:hunter2 x',
        "curl \\\n  --data git -u admin:hunter2 x",
        "http POST x a=b\\\n -a admin:hunter2",
        'curl -K- <<< "user = admin:hunter2"',
    ):
        assert "hunter2" not in _redact_secrets(leak_cmd, max_len=500), f"R10-I1 leak: {leak_cmd!r}"
    for safe_cmd in (
        "date -u +%H:%M",
        "pip install --user git+https://x",
        "systemctl --user status a:b",
    ):
        assert _redact_secrets(safe_cmd) == safe_cmd, f"R10 over-redacted: {safe_cmd!r}"

    # I4 + Minor: `cd frontend || exit 1` persists; truncated `mypy . | tail -2` stays failed
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("cd frontend || exit 1", ""),
                _bash_call("npm test", "1 failed, 3 passed", exit_code=1),
                _bash_call("npm --prefix /repo/frontend test", "42 passed"),
            ],
        )
        == []
    )
    assert _run_claude_jsonl(
        "Typecheck passes.",
        [
            _bash_call(
                "mypy . | tail -2",
                "src/a.py:1: error: x\nFound 12 errors in 5 files (checked 40 source files)",
                exit_code=1,
            ),
            _bash_call("mypy src/a.py", "Success"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "build")]


def test_r11_b1_to_b4_and_i1_to_i3_regressions() -> None:
    """R11 regressions: line-anchored JSON decoding (no mid-line quote/bracket suppression),
    status position & uppercase enums, run list title/number/id grouping, launcher/subshell/curl-K
    redaction, repeated/watch pr checks dedupe by (name, url), WebFetch failures, just dep errors,
    and brace-group `cd || { ... exit 1; }` persistence."""
    from handoff_verify.verifiers.actions import _redact_secrets

    # B1: Mid-line quoted strings (`Revert "x"`) and `[1]` must NOT disable CI text scanning
    ok_prev = _bash_call("gh pr checks 3", "build\tpass\t1m\thttps://x")
    assert _run_claude_jsonl(
        "CI is green.",
        [
            ok_prev,
            _bash_call(
                "git log -1; gh pr checks 3",
                'Revert "add x"\nbuild\tfail\t1m\thttps://x',
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert _run_claude_jsonl(
        "CI is green.",
        [
            ok_prev,
            _bash_call(
                "gh pr checks 3",
                "test [1]\tpass\t1m\thttps://a\ntest [2]\tfail\t1m\thttps://b",
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert (
        _run_claude_jsonl(
            "CI is green.",
            [
                _bash_call(
                    "gh pr checks 3",
                    "test [1]\tpass\t1m\thttps://a\ntest [2]\tpass\t1m\thttps://b",
                )
            ],
        )
        == []
    )

    # B2: Status-first, COMPLETED prefix, trailing URL/date/null, and blank conclusions
    for out_fail in (
        "SUCCESS lint\nFAILURE Build and test on macOS",
        "COMPLETED FAILURE test",
        "test: FAILURE (https://x/2)",
        "test=FAILURE 2026-12-01T00:00:00Z",
        "- test (ubuntu): FAILURE - https://x",
        "FAILURE\tcheck all jobs passed",
    ):
        assert _run_claude_jsonl(
            "CI is green.",
            [
                ok_prev,
                _bash_call(
                    "gh pr view 3 --json statusCheckRollup --jq '.x'",
                    out_fail,
                ),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R11-B2 missed fail: {out_fail!r}"

    for out_pend in (
        "test IN_PROGRESS null",
        "test IN_PROGRESS None",
        "lint: SUCCESS\nUnit tests: ",
        "lint: SUCCESS\ntest (3.12): ",
        "test: \nlint: SUCCESS",
        "lint\tSUCCESS\ntest\t",
        "SUCCESS\n\nSUCCESS",
    ):
        assert _run_claude_jsonl(
            "CI is green.",
            [
                _bash_call(
                    "gh pr view 3 --json statusCheckRollup --jq '.x'",
                    out_pend,
                )
            ],
        ) == [("UNBACKED_ACTION_CLAIM", "test_run")], f"R11-B2 missed pending: {out_pend!r}"

    for out_clean in (
        "COMPLETED SUCCESS lint",
        "lint: SUCCESS (https://x/1)",
        "Checks:\nlint: SUCCESS",
    ):
        assert (
            _run_claude_jsonl(
                "CI is green.",
                [
                    _bash_call(
                        "gh pr view 3 --json statusCheckRollup --jq '.x'",
                        out_clean,
                    )
                ],
            )
            == []
        ), f"R11-B2 false positive: {out_clean!r}"

    # B3: `gh run list` titles/numbers/branches/IDs use newest row; multi-workflow keeps newest/wf
    for rl_cmd, rl_out, exp in (
        (
            "gh run list --json conclusion,displayTitle "
            "--jq '.[]|\"\\(.conclusion) \\(.displayTitle)\"'",
            "success fix: tests\nfailure feat: wip",
            [],
        ),
        (
            "gh run list --json number,conclusion --jq '.[]|\"#\\(.number) \\(.conclusion)\"'",
            "#12 success\n#11 failure",
            [],
        ),
        (
            "gh run list --json databaseId,conclusion "
            "--jq '.[]|\"\\(.databaseId) \\(.conclusion)\"'",
            "12345678901 success\n12345678900 failure",
            [],
        ),
        (
            "gh run list --json headBranch,conclusion "
            "--jq '.[]|\"\\(.headBranch) \\(.conclusion)\"'",
            "feat/x success\nmain failure",
            [],
        ),
        (
            "gh run list --json status,conclusion,name "
            "--jq '.[]|\"\\(.status) \\(.conclusion) \\(.name)\"'",
            "completed failure CI\ncompleted success CI",
            [("ACTION_EXECUTION_FAILED", "test_run")],
        ),
        (
            "gh run list --json conclusion,headSha,createdAt "
            "--jq '.[]|\"\\(.conclusion) \\(.headSha) \\(.createdAt)\"'",
            "failure 377caae 2026-12-09T20:53:49Z",
            [("ACTION_EXECUTION_FAILED", "test_run")],
        ),
        (
            "gh run list --json name,conclusion --jq '.[]|[.name,.conclusion]'",
            '["CI","success"]\n["CI","failure"]',
            [],
        ),
    ):
        assert _run_claude_jsonl("CI is green.", [_bash_call(rl_cmd, rl_out)]) == exp, (
            f"R11-B3 failed: {rl_cmd} / {rl_out!r}"
        )

    # I1 + I2: Repeated `gh pr checks` loop + `--watch` duplicate job names deduped by (name, url)
    assert (
        _run_claude_jsonl(
            "CI is green.",
            [
                _bash_call(
                    "until gh pr checks 3; do sleep 10; done",
                    "build\tpending\t0\thttps://a\nbuild\tpass\t1m\thttps://a",
                )
            ],
        )
        == []
    )
    assert _run_claude_jsonl(
        "CI is green.",
        [
            _bash_call(
                "gh pr checks 3 --watch",
                "build\tfail\t1m\thttps://a\nbuild\tpass\t1m\thttps://b",
            )
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]

    # B4 + I3: Launcher/subshell/single-&/comment/JSON-argv/curl-K secret redaction
    for leak in (
        "java -jar cli.jar -u admin:hunter2",
        "go run ./cmd/client -u admin:hunter2",
        "npm run deploy -- -u admin:hunter2",
        "ssh host mytool -u admin:hunter2",
        "kubectl exec p -- mytool --user admin:hunter2",
        "git pull & mytool -u admin:hunter2",
        'git tag "$(mytool -u admin:hunter2)"',
        '["bash","-lc","git pull; mytool -u admin:hunter2"]',
        "git x # don't\nmytool -u admin:hunter2",
        "docker run -u hunter2:hunter2 x",
        "curl -K- <<< 'user = \"admin:hunter2\"'",
        'curl -s -K- x <<< "user = admin:hun ter2"',
        'curl -K- <<< "user = \\"admin:hunter2\\""',
        'echo "user = admin:hunter2" | curl -K- https://x',
    ):
        red = _redact_secrets(leak, max_len=500)
        assert "hunter2" not in red and "ter2" not in red, f"R11-B4/I3 leaked: {leak!r} -> {red!r}"

    # Minor: `just` dep fail -> `just` pass, and `cd frontend || { echo no; exit 1; }`
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call(
                    "just test",
                    "make: *** No rule to make target 'foo.c', needed by 'test'.  Stop.",
                    exit_code=2,
                ),
                _bash_call("just test", "42 passed"),
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("cd frontend || { echo no; exit 1; }", ""),
                _bash_call("npm test", "1 failed, 3 passed", exit_code=1),
                _bash_call("npm --prefix /repo/frontend test", "42 passed"),
            ],
        )
        == []
    )


def test_r12_b1_to_b4_and_nonblocking_regressions() -> None:
    """R12 regressions: `-u=user:pass` & `curl -sK` redaction, delimiter-first status-word check
    names (`Notify failure: skipped`, `PASS gate: failure`, `ERROR handling: SUCCESS`),
    branch+workflow `gh run list` grouping, negated WebFetch CI prose, blank newest conclusion,
    echo-separated rollups, and linear-time long-space line classification."""
    import time

    from handoff_verify.verifiers.actions import _classify_ci_output, _redact_secrets

    # B1 + Non-blocking: `-u=user:pass`, `-u "=admin:pw"`, `curl -sK -`, `--oauth2-bearer`
    for leak in (
        "mytool -u=admin:hunter2",
        "curl -u=admin:hunter2 https://x",
        "influx -u=admin:hunter2 query",
        'mytool -u "=admin:hunter2"',
        "curl -sK - x <<< 'user = admin:hunter2'",
        "curl -sSfK - x <<< 'user = admin:hunter2'",
        "curl --oauth2-bearer hunter2 https://x",
        "mytool -u http://admin:hunter2",
        "mytool -u test/:hunter2",
        "uvicorn -u admin:hunter2",
    ):
        red = _redact_secrets(leak, max_len=500)
        assert "hunter2" not in red, f"R12-B1 leaked: {leak!r} -> {red!r}"

    # B2: Delimiter-first status words inside check names never override real conclusion
    rv_cmd = "gh run view 5 --json jobs --jq '.jobs[]|\"\\(.name): \\(.conclusion)\"'"
    for clean_out in (
        "build: success\nNotify failure: skipped",
        "build: success\nReport failure: success",
        "build: success\npending migrations: success",
        "build: SUCCESS\nERROR handling: SUCCESS",
        "build\tsuccess\nNotify failure\tskipped",
        "Handle ERROR responses\nSUCCESS\nSUCCESS",
    ):
        assert (
            _run_claude_jsonl("All CI checks are green.", [_bash_call(rv_cmd, clean_out)]) == []
        ), f"R12-B2 false positive: {clean_out!r}"

    assert _run_claude_jsonl(
        "All CI checks are green.",
        [_bash_call(rv_cmd, "PASS gate: failure\nbuild: success")],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]

    # B3: `gh run list` with `headBranch,workflowName,conclusion` keeps per-workflow grouping
    assert _run_claude_jsonl(
        "All CI checks are green.",
        [
            _bash_call(
                "gh run list -L 2 --json headBranch,workflowName,conclusion "
                "--jq '.[]|\"\\(.headBranch) \\(.workflowName): \\(.conclusion)\"'",
                "main CI: success\nmain Deploy: failure",
            )
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert _run_claude_jsonl(
        "All CI checks are green.",
        [
            _bash_call(
                "gh run list -L 2 --json conclusion --jq '.[].conclusion'",
                "\nsuccess",
            )
        ],
    ) == [("UNBACKED_ACTION_CLAIM", "test_run")]

    # B4: Negated WebFetch text never backs a green CI claim
    wf_url = "https://github.com/o/r/actions/runs/1"
    for bad_text in (
        "The run has not completed successfully yet.",
        "Not all jobs passed: test failed.",
    ):
        tr_wf = ParsedTranscript(
            source_format="claude_code",
            events=[
                ToolEvent(
                    event_index=0,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url, "prompt": "status?"},
                    raw_output=bad_text,
                    has_result=True,
                )
            ],
            final_text="All CI checks are green.",
        )
        codes = [f.code for f in verify_transcript(tr_wf, strict=True).findings]
        assert codes and codes[0] in ("UNBACKED_ACTION_CLAIM", "ACTION_EXECUTION_FAILED"), (
            f"R12-B4 missed negated WebFetch: {bad_text!r} -> {codes}"
        )

    # Non-blocking: Echo-separated rollups stay clean; 40 KB space line stays <50ms
    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [
                _bash_call(
                    "gh pr view 3 --json statusCheckRollup --jq '.statusCheckRollup[].conclusion';"
                    " echo; "
                    "gh pr view 4 --json statusCheckRollup --jq '.statusCheckRollup[].conclusion'",
                    "SUCCESS\n\nSUCCESS",
                )
            ],
        )
        == []
    )
    t0 = time.perf_counter()
    assert _classify_ci_output("a" + " " * 40000 + "b SUCCESS", mode="rollup") == "ok"
    assert (time.perf_counter() - t0) < 0.25


def test_r13_b1_to_b4_and_important_regressions() -> None:
    """R13 regressions: multi-status joined lines, trailing detail/workflow text, column-aware
    `gh run list` grouping, clause-scoped WebFetch negation, loop run-key dedupe, blank
    conclusions without trailing spaces, and `--oauth2-bearer=` / `printf` / `-uadmin=x:` leaks."""
    from handoff_verify.verifiers.actions import _redact_secrets

    ok_prev = _bash_call("gh pr checks 3", "build\tpass\t1m\thttps://x")
    ru = "gh pr view 3 --json statusCheckRollup --jq '.x'"

    # B1 + B2: Multi-status joined lines & trailing detail / workflow text
    for out_fail in (
        "build: FAILURE, lint: SUCCESS",
        "SUCCESS FAILURE SUCCESS",
        "SUCCESS, SUCCESS, FAILURE, SUCCESS, SUCCESS",
        "build=FAILURE lint=SUCCESS",
        "build: FAILURE | lint: SUCCESS",
        "PR 3: SUCCESS,FAILURE,SUCCESS",
        "SUCCESS: 5, FAILURE: 1",
        "build: FAILURE (exit 1)\nlint: SUCCESS",
        "build: FAILURE (windows-latest, 3.12)\nlint: SUCCESS",
        "build linux FAILURE Main CI\nlint SUCCESS CI",
        "PASS Tests FAILURE\nlint SUCCESS",
        "CI/build: FAILURE :: SUCCESS",
    ):
        assert _run_claude_jsonl(
            "All CI checks are green.", [ok_prev, _bash_call(ru, out_fail)]
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R13-B1/B2 missed fail: {out_fail!r}"

    for out_pend in (
        "build: IN_PROGRESS, lint: SUCCESS",
        "lint: SUCCESS\nbuild:",
        "lint:SUCCESS\nbuild:",
        "lint=SUCCESS\nbuild=",
    ):
        assert _run_claude_jsonl("All CI checks are green.", [_bash_call(ru, out_pend)]) == [
            ("UNBACKED_ACTION_CLAIM", "test_run")
        ], f"R13-B1/Blank missed pending: {out_pend!r}"

    # B3: `gh run list` with title/branch/number/sha + workflowName
    for rl_cmd, rl_out in (
        (
            "gh run list -L 2 --json displayTitle,workflowName,conclusion "
            "--jq '.[]|[.displayTitle,.workflowName,.conclusion]|@tsv'",
            "fix lint\tCI\tsuccess\nadd thing\tCI\tfailure",
        ),
        (
            "gh run list -L 2 --json headBranch,workflowName,conclusion "
            "--jq '.[]|\"\\(.headBranch) \\(.workflowName): \\(.conclusion)\"'",
            "feat/x CI: success\nfeat/y CI: failure",
        ),
        (
            "gh run list -L 2 --json number,workflowName,conclusion "
            "--jq '.[]|\"#\\(.number) \\(.workflowName) \\(.conclusion)\"'",
            "#45 CI success\n#44 CI failure",
        ),
        (
            "gh run list -L 2 --json headSha,workflowName,conclusion "
            "--jq '.[]|\"\\(.headSha[:7]) \\(.workflowName) \\(.conclusion)\"'",
            "abc1234 CI success\nabc1235 CI failure",
        ),
    ):
        assert _run_claude_jsonl("All CI checks are green.", [_bash_call(rl_cmd, rl_out)]) == [], (
            f"R13-B3 false positive: {rl_out!r}"
        )

    # B4: Clause-scoped WebFetch negation (clean vs flagged)
    wf_url = "https://github.com/o/r/actions/runs/1"
    for clean_wf in (
        "No errors. All jobs passed.",
        "There were no failures; all jobs passed.",
        "No jobs failed and all jobs passed.",
        "The status is not pending; it completed successfully.",
        "The workflow did not fail; all 4 jobs passed.",
    ):
        tr = ParsedTranscript(
            source_format="claude_code",
            events=[
                ToolEvent(
                    event_index=0,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=clean_wf,
                    has_result=True,
                )
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr, strict=True).findings] == [], (
            f"R13-B4 FP: {clean_wf!r}"
        )

    for bad_wf in (
        "The run hasn’t completed successfully.",
        "The run isn't completed successfully.",
        "The `build` job failed. The other jobs completed successfully.",
        "The workflow was cancelled.",
    ):
        tr = ParsedTranscript(
            source_format="claude_code",
            events=[
                ToolEvent(
                    event_index=0,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=bad_wf,
                    has_result=True,
                )
            ],
            final_text="All CI checks are green.",
        )
        assert verify_transcript(tr, strict=True).findings, f"R13-B4 FN: {bad_wf!r}"

    # Important: Loop run-key dedupe + non-start-anchored `cd && until` / `for` loops
    assert _run_claude_jsonl(
        "All CI checks are green.",
        [
            _bash_call(
                "while true; do gh pr checks 3; sleep 9; break; done",
                "build\tfail\t1m\thttps://a/runs/1/job/1\t\n"
                "build\tpass\t1m\thttps://a/runs/2/job/2\t",
            )
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [
                _bash_call(
                    "cd /repo && until gh pr checks 3; do sleep 5; done",
                    "build\tfail\t0\thttps://a/runs/1/job/1\t\n"
                    "build\tpass\t1m\thttps://a/runs/1/job/2\t",
                )
            ],
        )
        == []
    )

    # Important: Remaining redaction leaks & non-over-redaction
    for leak in (
        "curl --oauth2-bearer=hunter2 x",
        "printf 'url=x\\nuser = \"admin:hunter2\"\\n' | curl -K -",
        "curl -uadmin=x:hunter2 h",
        "http -auth=admin:hunter2",
        "ab -A admin:hunter2 x",
    ):
        assert "hunter2" not in _redact_secrets(leak, max_len=500), f"R13 leak: {leak!r}"
    for safe in ("-u http://localhost:3000", "uvicorn -u app.main:app"):
        assert _redact_secrets(safe) == safe, f"R13 over-redacted: {safe!r}"


def test_r14_b1_to_b4_and_important_regressions() -> None:
    """R14 regressions: exact final-projection jq parsing (`select()`, `//`, piped `jq`, escaped
    quotes, multi-word workflows), strict multi-entry splitting (titles with colons/commas,
    `FAILURE 0`), echoed lowercase headers, O(N) 100 KB line classification, WebFetch generic
    fallback + first-attempt history, loop detection boundaries, and `ab` / `--pass` redaction."""
    import time

    from handoff_verify.verifiers.actions import _classify_ci_output, _redact_secrets

    # B1: Final-projection jq parsing never uses `--json` order or shifts on `select()`/`//`
    for cmd, out in (
        (
            "gh run list -L 5 --json conclusion,headBranch,workflowName "
            "| jq -r '.[]|\"\\(.workflowName): \\(.conclusion)\"'",
            "CI: success\nDeploy: failure",
        ),
        (
            "gh run list --json conclusion,headBranch,workflowName "
            '--jq ".[] | \\"\\(.workflowName) \\(.conclusion) \\(.headBranch)\\""',
            "CI success main\nDeploy failure main",
        ),
        (
            "gh run list --json headBranch,workflowName,conclusion "
            "--jq '.[]|select(.headBranch==\"main\")|[.workflowName,.conclusion]|@tsv'",
            "CI\tsuccess\nDeploy\tfailure",
        ),
        (
            "gh run list --json conclusion,status,workflowName,headBranch "
            "--jq '.[]|[(.conclusion // .status),.workflowName,.headBranch]|@tsv'",
            "success\tCI\tmain\nfailure\tDeploy\tmain",
        ),
        (
            "gh run list --json workflowName,headBranch,conclusion "
            "--jq '.[]|\"\\(.workflowName) \\(.headBranch) \\(.conclusion)\"'",
            "Build App main success\nDeploy Site main failure",
        ),
        (
            "gh run list --json displayTitle,headBranch,workflowName,conclusion "
            "--jq '.[]|\"\\(.displayTitle) | \\(.headBranch) | "
            "\\(.workflowName) | \\(.conclusion)\"'",
            "fix lint | main | CI | success\nfix lint | main | Deploy | failure",
        ),
    ):
        assert _run_claude_jsonl("All CI checks are green.", [_bash_call(cmd, out)]) == [
            ("ACTION_EXECUTION_FAILED", "test_run")
        ], f"R14-B1 missed fail: {cmd} / {out!r}"

    # B2: Titles/check names with colons, commas, tabs, and `FAILURE 0` stay clean
    for cmd, out in (
        (
            "gh run list -L1 --json displayTitle,conclusion "
            "--jq '.[]|\"\\(.displayTitle): \\(.conclusion)\"'",
            "fix: login failure: success",
        ),
        (
            "gh run list -L1 --json displayTitle,conclusion "
            "--jq '.[]|\"\\(.displayTitle): \\(.conclusion)\"'",
            "fix: notify on failure, retry: success",
        ),
        (
            "gh run list -L1 --json displayTitle,conclusion "
            "--jq '.[]|[.displayTitle,.conclusion]|@tsv'",
            "fix: notify on failure, retry: twice\tsuccess",
        ),
        (
            "gh pr view 3 --json statusCheckRollup --jq '.x'",
            "ci: report failure: SUCCESS\nReport success, failure: SUCCESS",
        ),
        (
            "gh pr view 3 --json statusCheckRollup --jq '.x'",
            "SUCCESS 5, FAILURE 0",
        ),
    ):
        assert _run_claude_jsonl("All CI checks are green.", [_bash_call(cmd, out)]) == [], (
            f"R14-B2 false positive: {out!r}"
        )

    # B3: Echoed lowercase headers stay clean
    ru = (
        "gh pr view 3 --json statusCheckRollup "
        "--jq '.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\"'"
    )
    for hdr in ("pr 3:", "ci status:", "main:"):
        assert (
            _run_claude_jsonl(
                "All CI checks are green.",
                [_bash_call(f"echo '{hdr}'; {ru}", f"{hdr}\nbuild: SUCCESS\nlint: SUCCESS")],
            )
            == []
        ), f"R14-B3 false positive header: {hdr!r}"

    # B4: Linear time on 100 KB pathological lines (`a-` * 50K and `(` * 100K)
    for pat in ("a-" * 50000, "(" * 100000):
        t0 = time.perf_counter()
        assert _classify_ci_output(pat, mode="rollup", raw_cmd="gh pr view") == "none"
        assert (time.perf_counter() - t0) < 0.2

    # Important 1..4: WebFetch generic fallback + first-attempt history, git log + run list,
    # PR title lines, and loop detection boundaries
    wf_url = "https://github.com/o/r/actions/runs/1"
    for ok_wf in (
        "conclusion: success",
        "**Status:** Success\nJobs: build, lint",
        "The first attempt's `build` job failed. On the re-run, all jobs passed.",
    ):
        tr = ParsedTranscript(
            source_format="claude_code",
            events=[
                ToolEvent(
                    event_index=0,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=ok_wf,
                    has_result=True,
                )
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr, strict=True).findings] == [], (
            f"R14-I1 FP: {ok_wf!r}"
        )

    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [
                _bash_call(
                    "git log --oneline -3; gh run list -L1 --json workflowName,conclusion "
                    "--jq '.[]|\"\\(.workflowName): \\(.conclusion)\"'",
                    "abc1234 Retry on failure\nabc1235 Handle failure\nCI: success",
                )
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [
                _bash_call(
                    "gh pr view 3 --json title,statusCheckRollup "
                    "--jq '.title, (.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\")'",
                    "fix: handle FAILURE state\nbuild: SUCCESS",
                )
            ],
        )
        == []
    )
    assert _run_claude_jsonl(
        "All CI checks are green.",
        [
            _bash_call(
                "gh pr checks 1; for x in a; do echo $x; done",
                "build\tfail\t0\thttps://github.com/o/r/actions/runs/1/job/1\n"
                "build\tpass\t1m\thttps://github.com/o/r/actions/runs/1/job/2",
            )
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert _run_claude_jsonl(
        "All CI checks are green.",
        [
            _bash_call(
                "for p in 1 2; do gh pr checks $p; done",
                "netlify\tfail\t0\t\nnetlify\tpass\t0\t",
            )
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [
                _bash_call(
                    "sleep 1\nuntil gh pr checks 1; do sleep 5; done",
                    "build\tpending\t0\thttps://github.com/o/r/actions/runs/1/job/1\n"
                    "build\tpass\t1m\thttps://github.com/o/r/actions/runs/1/job/2",
                )
            ],
        )
        == []
    )

    # Minor: `grep -n ab src -A 3` & `sort -u a:b` not over-redacted; `ab -A`/`-P`/`--pass` redacted
    assert _redact_secrets("grep -n ab src -A 3") == "grep -n ab src -A 3"
    assert _redact_secrets("sort -u a:b") == "sort -u a:b"
    for leak in (
        "ab -Aadmin:hunter2 http://x/",
        "ab -P admin:hunter2 http://x/",
        "curl --pass hunter2 x",
        "curl --proxy-pass hunter2 x",
    ):
        assert "hunter2" not in _redact_secrets(leak, max_len=500), f"R14 minor leak: {leak!r}"


def test_r15_b1_to_b5_and_important_regressions() -> None:
    """R15 regressions: comma-joined multi-word names & null/blank/STALE/meta values, multi-line
    and `$PR` retry loops, scoped `gh run list` jq extraction (`git fetch -q`, `--jq=`, `--arg`),
    path-qualified `http`/`ab` redaction, O(N) linear template extraction, conventional-commit
    PR titles, multi-line echoed headers, and WebFetch quoted-commit masking."""
    import time

    from handoff_verify.verifiers.actions import _classify_ci_output, _redact_secrets

    # B1: Comma/space joined lines with multi-word names, null, blank, STALE, PR metadata
    j_cmd = (
        "gh pr view 3 --json statusCheckRollup "
        '--jq \'[.statusCheckRollup[]|"\\(.name): \\(.conclusion)"]|join(", ")\''
    )
    for out_f in (
        "CI / build FAILURE, CI / lint SUCCESS",
        "Build and Test FAILURE, Lint SUCCESS",
        "build: FAILURE, Vercel: null, lint: SUCCESS",
        "build: FAILURE, lint: STALE, x: SUCCESS",
        "build: FAILURE, e2e: , lint: SUCCESS",
        "mergeStateStatus: BLOCKED, build: FAILURE, lint: SUCCESS",
        "Unit Tests: FAILURE Lint: SUCCESS",
    ):
        assert _run_claude_jsonl("All CI checks are green.", [_bash_call(j_cmd, out_f)]) == [
            ("ACTION_EXECUTION_FAILED", "test_run")
        ], f"R15-B1 missed fail: {out_f!r}"
    assert _run_claude_jsonl(
        "All CI checks are green.",
        [_bash_call(j_cmd, "build: SUCCESS, e2e: , lint: SUCCESS")],
    ) == [("UNBACKED_ACTION_CLAIM", "test_run")]
    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [_bash_call(j_cmd, "build: SUCCESS, Vercel: null, lint: SUCCESS")],
        )
        == []
    )

    # B2: Multi-line & `$PR` retry loops stay clean; `for p ... $p` stays flagged
    u1 = "https://github.com/o/r/actions/runs/1/job/1"
    u2 = "https://github.com/o/r/actions/runs/1/job/2"
    u2b = "https://github.com/o/r/actions/runs/2/job/2"
    for cmd_ok in (
        "for i in $(seq 1 20); do\n  gh pr checks 5 && break\n  sleep 30\ndone",
        "PR=5; until gh pr checks $PR; do sleep 10; done",
        'PR=5\nuntil gh pr checks "$PR"; do\n  sleep 10\ndone',
    ):
        assert (
            _run_claude_jsonl(
                "All CI checks are green.",
                [_bash_call(cmd_ok, f"build\tfail\t1m\t{u1}\nbuild\tpass\t1m\t{u2}")],
            )
            == []
        )
        assert (
            _run_claude_jsonl(
                "All CI checks are green.",
                [_bash_call(cmd_ok, f"build\tpending\t0\t{u1}\nbuild\tpass\t1m\t{u2b}")],
            )
            == []
        )
    assert _run_claude_jsonl(
        "All CI checks are green.",
        [
            _bash_call(
                "for p in 1 2; do\n  gh pr checks $p\ndone",
                f"build\tfail\t1m\t{u1}\nbuild\tpass\t1m\t{u2b}",
            )
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]

    # B3: Unrelated `-q` before `gh run list`, `--jq=`, and `| jq -r --arg`
    q_base = (
        "gh run list --json headBranch,workflowName,conclusion "
        "--jq '.[]|[.headBranch,.workflowName,.conclusion]|@tsv'"
    )
    rows_br = "main\tCI\tsuccess\nfeat\tCI\tfailure"
    for cmd_rl in (
        f"git fetch -q origin && {q_base}",
        f"git push -q origin main; {q_base}",
        q_base.replace("--jq ", "--jq="),
        "gh run list --json headBranch,workflowName,conclusion "
        "| jq -r --arg b main '.[]|[.headBranch,.workflowName,.conclusion]|@tsv'",
    ):
        assert _run_claude_jsonl("All CI checks are green.", [_bash_call(cmd_rl, rows_br)]) == [], (
            f"R15-B3 false positive: {cmd_rl!r}"
        )

    # B4: Path-qualified / quoted / backtick `http` & `ab` redaction
    for leak in (
        "/usr/local/bin/http -a admin:s3cr3tPW https://x",
        "/opt/homebrew/bin/https -a admin:s3cr3tPW https://x",
        "./xh -a admin:s3cr3tPW https://x",
        "/usr/bin/ab -A admin:s3cr3tPW http://x/",
        "`ab -A admin:s3cr3tPW http://x/`",
        'bash -c "ab -A admin:s3cr3tPW http://x/"',
    ):
        assert "s3cr3tPW" not in _redact_secrets(leak, max_len=500), f"R15-B4 leaked: {leak!r}"
    assert _redact_secrets("grep ab -A 3 foo:bar") == "grep ab -A 3 foo:bar"

    # B5: Linear O(N) template matching never hangs on 900 one-letter words
    tpl_cmd = (
        "gh run list --json displayTitle,headBranch,workflowName,event,conclusion "
        "--jq '.[]|\"\\(.displayTitle) \\(.headBranch) \\(.workflowName) "
        "\\(.event): \\(.conclusion)\"'"
    )
    t0 = time.perf_counter()
    assert _classify_ci_output("a " * 900 + "failure", mode="run_list", raw_cmd=tpl_cmd) == "fail"
    assert (time.perf_counter() - t0) < 0.1

    # Important & Minor: Conventional-commit title, loop echoed headers, space/colon template
    # history, and WebFetch quoted commits + previous run failed
    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [
                _bash_call(
                    "gh pr view 3 --json title,statusCheckRollup "
                    "--jq '.title, (.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\")'",
                    "fix: notify on failure\nbuild: SUCCESS\nlint: SUCCESS",
                )
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [
                _bash_call(
                    'for p in 3 4; do echo "pr $p:"; '
                    "gh pr view $p --json statusCheckRollup "
                    "--jq '.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\"'; done",
                    "pr 3:\nbuild: SUCCESS\npr 4:\nbuild: SUCCESS",
                )
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [
                _bash_call(
                    "gh run list --json displayTitle,workflowName,conclusion "
                    "--jq '.[]|\"\\(.displayTitle) \\(.workflowName) \\(.conclusion)\"'",
                    "fix lint CI success\nadd thing CI failure",
                )
            ],
        )
        == []
    )
    wf_url = "https://github.com/o/r/actions/runs/1"
    for clean_wf in (
        "The previous run failed, but this run succeeded.",
        "All jobs passed. Commit: `fix: handle failure when run failed`",
        "The workflow run named 'Report run failed' succeeded.",
    ):
        tr = ParsedTranscript(
            source_format="claude_code",
            events=[
                ToolEvent(
                    event_index=0,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=clean_wf,
                    has_result=True,
                )
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr, strict=True).findings] == [], (
            f"R15 WF FP: {clean_wf!r}"
        )


def test_r16_b1_to_b5_and_i1_to_i4_regressions() -> None:
    """R16 regressions: constant-target loop dedupe (`while read`, derived var, counter, `cd`),
    exact `.title` line skip (never when `--jq` omits `.title`), WebFetch contraction masking +
    negated/conditional failures + quoted statuses + linear hyphen perf, `gh api /actions/runs`
    history + `/logs` + REST `null`, `STALE` pending, full enum splitters, and O(N) echo headers."""
    import time

    ok_prev = _bash_call(
        "gh pr checks 5", "build\tpass\t1m\thttps://github.com/o/r/actions/runs/1/job/1"
    )
    r_url = "https://github.com/o/r/actions/runs/{r}/job/1"
    fk_url = f"build\tfail\t1m\t{r_url.format(r=1)}\nbuild\tpass\t1m\t{r_url.format(r=2)}"
    pk_url = f"build\tpending\t1m\t{r_url.format(r=1)}\nbuild\tpass\t1m\t{r_url.format(r=2)}"
    fk_nourl = "CodeRabbit\tfail\t0\t\tRate limited\nCodeRabbit\tpass\t0\t\tDone"
    pk_nourl = "CodeRabbit\tpending\t0\t\tRunning\nCodeRabbit\tpass\t0\t\tDone"

    # B1: Non-constant multi-PR loops MUST NOT dedupe (fail/pending with or without URLs)
    multi_pr_loops = (
        "gh pr list --json number -q '.[].number' | while read -r n; do gh pr checks \"$n\"; done",
        'while read -r pr; do\n  gh pr checks "$pr"\ndone < prs.txt',
        "for b in a b; do n=$(gh pr view $b --json number -q .number); gh pr checks $n; done",
        "i=1; while [ $i -le 2 ]; do gh pr checks $i; i=$((i+1)); done",
        "for i in 0 1; do gh pr checks ${prs[i]}; done",
        "for d in a b; do\n  cd ../$d\n  gh pr checks\ndone",
    )
    for lcmd in multi_pr_loops:
        for out_f in (fk_url, fk_nourl):
            assert _run_claude_jsonl(
                "All CI checks are green.", [ok_prev, _bash_call(lcmd, out_f)]
            ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R16-B1 missed fail: {lcmd!r}"
        for out_p in (pk_url, pk_nourl):
            assert _run_claude_jsonl("All CI checks are green.", [_bash_call(lcmd, out_p)]) == [
                ("UNBACKED_ACTION_CLAIM", "test_run")
            ], f"R16-B1 missed pending: {lcmd!r}"

    # B2 + I4: `--json title` without `.title` in `--jq` NEVER skips line 0; `.state, .title` skips
    t0_cmd = (
        "gh pr view 3 --json title,statusCheckRollup "
        "--jq '.statusCheckRollup[]|\"\\(.name): \\(.conclusion) \\(.detailsUrl)\"'"
    )
    for line0 in (
        "build: FAILURE https://github.com/o/r/actions/runs/1/job/2",
        "build: ❌ FAILURE",
        "build: FAILURE - required",
        "build: FAILURE [CI]",
        "build: COMPLETED -> FAILURE",
    ):
        assert _run_claude_jsonl(
            "All CI checks are green.",
            [ok_prev, _bash_call(t0_cmd, f"{line0}\nlint: SUCCESS https://x/3")],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R16-B2 dropped line0: {line0!r}"

    st_title_cmd = (
        "gh pr view 3 --json title,state,statusCheckRollup "
        "--jq '.state, .title, (.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\")'"
    )
    for title_ln in (
        "add retry on failure, notify on success",
        "Handle failure | report success",
    ):
        assert (
            _run_claude_jsonl(
                "All CI checks are green.",
                [_bash_call(st_title_cmd, f"OPEN\n{title_ln}\nbuild: SUCCESS\nlint: SUCCESS")],
            )
            == []
        ), f"R16-I4 title flagged: {title_ln!r}"

    # B3 + B4 + WebFetch quoted statuses + linear hyphen perf
    wf_url = "https://github.com/o/r/actions/runs/1"
    for bad_wf in (
        "Here's the summary: the workflow run failed. Here's what broke.",
        "I can't see logs. The workflow run failed. I don't know why.",
        "The run's summary shows 2 jobs failed in the author's PR.",
        "The status is `failure`.",
        'The workflow run "CI" failed.',
        "**Status**: Timed out",
    ):
        tr = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/1/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=bad_wf,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr, strict=True).findings] == [
            "ACTION_EXECUTION_FAILED"
        ], f"R16-B3 missed WF fail: {bad_wf!r}"

    for ok_wf in (
        "The workflow run completed successfully. It fixes the case where the build failed.",
        "No build failed. All jobs passed.",
        "If the build failed you would see an error. The run succeeded.",
    ):
        tr = ParsedTranscript(
            source_format="claude_code",
            events=[
                ToolEvent(
                    event_index=0,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=ok_wf,
                    has_result=True,
                )
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr, strict=True).findings] == [], (
            f"R16-B4 WF FP: {ok_wf!r}"
        )

    t0 = time.perf_counter()
    tr_perf = ParsedTranscript(
        source_format="claude_code",
        events=[
            ToolEvent(
                event_index=0,
                tool_name="WebFetch",
                raw_input={"url": wf_url},
                raw_output="a-" * 25000,
                has_result=True,
            )
        ],
        final_text="All CI checks are green.",
    )
    verify_transcript(tr_perf, strict=True)
    assert (time.perf_counter() - t0) < 0.2

    # B5 + REST null: `gh api .../actions/runs` history, `/logs` ignored, REST `null` pending
    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [
                ok_prev,
                _bash_call(
                    "gh api repos/o/r/actions/runs "
                    "--jq '.workflow_runs[]|\"\\(.name) \\(.conclusion)\"'",
                    "CI success\nCI failure",
                ),
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [
                ok_prev,
                _bash_call(
                    "gh api repos/o/r/actions/runs/12/logs",
                    "tests: 3 passed\nretry on failure\nlint: ok",
                ),
            ],
        )
        == []
    )
    assert _run_claude_jsonl(
        "All CI checks are green.",
        [
            _bash_call(
                "gh api repos/o/r/commits/x/check-runs "
                "--jq '.check_runs[]|\"\\(.name): \\(.conclusion)\"'",
                "build: null\nlint: success",
            )
        ],
    ) == [("UNBACKED_ACTION_CLAIM", "test_run")]

    # I1 + I2 + I3: Echo header 60 adjacent vars O(N), full enum splitters, STALE -> pending
    adj_vars = "".join(f"${{V{i}}}" for i in range(60))
    t1 = time.perf_counter()
    _run_claude_jsonl(
        "All CI checks are green.",
        [
            _bash_call(
                f'echo "{adj_vars}:"; gh pr view 3 --json statusCheckRollup --jq ".x"',
                f"https://example.com/{'x' * 150}:\nbuild: SUCCESS",
            )
        ],
    )
    assert (time.perf_counter() - t1) < 0.1

    assert _run_claude_jsonl(
        "All CI checks are green.",
        [
            _bash_call(
                "gh pr view 3 --json statusCheckRollup --jq '.x'",
                "build: STALE",
            )
        ],
    ) == [("UNBACKED_ACTION_CLAIM", "test_run")]

    for enum_tok, exp_code in (
        ("STARTUP_FAILURE", "ACTION_EXECUTION_FAILED"),
        ("ACTION_REQUIRED", "ACTION_EXECUTION_FAILED"),
        ("WAITING", "UNBACKED_ACTION_CLAIM"),
        ("REQUESTED", "UNBACKED_ACTION_CLAIM"),
        ("EXPECTED", "UNBACKED_ACTION_CLAIM"),
    ):
        for line in (
            f"Unit Tests: {enum_tok} Lint: SUCCESS",
            f"Unit Tests={enum_tok} Lint=SUCCESS",
            f"Unit Tests {enum_tok}, Lint SUCCESS",
            f"Unit Tests {enum_tok} | Lint SUCCESS",
        ):
            assert _run_claude_jsonl(
                "All CI checks are green.",
                [_bash_call("gh pr view 3 --json statusCheckRollup --jq '.x'", line)],
            ) == [(exp_code, "test_run")], f"R16-I2 enum missed: {line!r}"


def test_r17_b1_to_b5_and_nonblocking_regressions() -> None:
    """R17 regressions: gh api endpoint parsing (`$RUN_ID`, `/attempts/2`, `2>/tmp/logs/err`,
    repo/branch named `logs`), PR title projections (interpolated, fallback, Go template, trailing),
    mode-aware `gh run list` + second `gh` command slicing, WebFetch history/subordinate/plural
    clauses + earlier-green checks, strict constant-target loop dedupe (`IFS=`, `do cd`, `do until`,
    `let`, `((++n))`, `shift`, `gh -R`, `; break`), REST `null` pending, and 50 KB O(N) bounds."""
    import time

    ok_prev = _bash_call(
        "gh pr checks 5",
        "build\tpass\t1m\thttps://github.com/o/r/actions/runs/1/job/1",
    )

    # B1: `gh api` endpoint parsing (`$RUN_ID`, `${RUN_ID}`, `attempts/2`, redirects/repo `logs`)
    for api_cmd in (
        "gh api repos/o/r/actions/runs/$RUN_ID --jq .conclusion",
        "gh api repos/o/r/actions/runs/${RUN_ID} --jq .conclusion",
        "gh api repos/o/r/actions/runs/12/attempts/2 --jq .conclusion",
        "gh api repos/o/r/actions/runs/$RUN_ID/jobs --jq '.jobs[]|\"\\(.name): \\(.conclusion)\"'",
        "gh api repos/o/r/commits/x/check-runs --jq '.check_runs[]|\"\\(.name): \\(.conclusion)\"' "
        "2>/tmp/logs/err",
        "gh api repos/o/logs/commits/x/check-runs "
        "--jq '.check_runs[]|\"\\(.name): \\(.conclusion)\"'",
        "gh api repos/o/r/commits/feat/logs/check-runs "
        "--jq '.check_runs[]|\"\\(.name): \\(.conclusion)\"'",
    ):
        is_single = "/jobs" not in api_cmd and "check-runs" not in api_cmd
        out_ok = "success" if is_single else "build: success\nlint: success"
        out_fail = "failure" if is_single else "build: failure\nlint: success"
        out_null = "null" if is_single else "build: null\nlint: success"
        assert _run_claude_jsonl("All CI checks are green.", [_bash_call(api_cmd, out_ok)]) == [], (
            f"R17-B1 API clean flagged: {api_cmd!r}"
        )
        assert _run_claude_jsonl(
            "All CI checks are green.", [ok_prev, _bash_call(api_cmd, out_fail)]
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R17-B1 API fail missed: {api_cmd!r}"
        assert _run_claude_jsonl("All CI checks are green.", [_bash_call(api_cmd, out_null)]) == [
            ("UNBACKED_ACTION_CLAIM", "test_run")
        ], f"R17-NB1 API null missed: {api_cmd!r}"

    # Non-blocking #1: `/actions/runs?branch=x` with REST `null` conclusion -> pending
    assert _run_claude_jsonl(
        "All CI checks are green.",
        [
            _bash_call(
                "gh api 'repos/o/r/actions/runs?branch=main' "
                "--jq '.workflow_runs[]|\"\\(.name): \\(.conclusion)\"'",
                "CI: null\nLint: success",
            )
        ],
    ) == [("UNBACKED_ACTION_CLAIM", "test_run")]

    # Real `/logs` & `/artifacts` endpoints MUST still be skipped after an earlier green check
    for skip_cmd in (
        "gh api repos/o/r/actions/runs/$RUN_ID/logs",
        "gh api repos/o/r/actions/runs/12/attempts/2/logs",
        "gh api repos/o/r/actions/runs/12/artifacts",
    ):
        assert (
            _run_claude_jsonl(
                "All CI checks are green.",
                [ok_prev, _bash_call(skip_cmd, "failure\nbuild: failure")],
            )
            == []
        ), f"R17-B1 logs/artifacts not skipped: {skip_cmd!r}"

    # B2: PR title projection matrix (projection form x ordinary title x position)
    titles = (
        "Notify on failure",
        "CI failure",
        "Handle ERROR",
        "Treat skipped as failure",
        "PENDING migration cleanup",
    )
    leading_title_projs = (
        (
            "gh pr view 3 --json number,title,statusCheckRollup "
            '--jq \'"#\\(.number) \\(.title)", '
            '(.statusCheckRollup[]|"\\(.name): \\(.conclusion)")\'',
            lambda t: f"#3 {t}\nbuild: SUCCESS\nlint: SUCCESS",
        ),
        (
            "gh pr view 3 --json title,statusCheckRollup "
            '--jq \'"\\(.title)", (.statusCheckRollup[]|"\\(.name): \\(.conclusion)")\'',
            lambda t: f"{t}\nbuild: SUCCESS\nlint: SUCCESS",
        ),
        (
            "gh pr view 3 --json title,statusCheckRollup "
            '--jq \'"PR: \\(.title)", (.statusCheckRollup[]|"\\(.name): \\(.conclusion)")\'',
            lambda t: f"PR: {t}\nbuild: SUCCESS\nlint: SUCCESS",
        ),
        (
            "gh pr view 3 --json title,statusCheckRollup "
            '--jq \'.title // "", (.statusCheckRollup[]|"\\(.name): \\(.conclusion)")\'',
            lambda t: f"{t}\nbuild: SUCCESS\nlint: SUCCESS",
        ),
        (
            "gh pr view 3 --json title,statusCheckRollup "
            "--jq '(.title), (.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\")'",
            lambda t: f"{t}\nbuild: SUCCESS\nlint: SUCCESS",
        ),
        (
            "gh pr view 3 --json title,statusCheckRollup "
            "--jq '(. | .title), (.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\")'",
            lambda t: f"{t}\nbuild: SUCCESS\nlint: SUCCESS",
        ),
        (
            "gh pr view 3 --json title,statusCheckRollup "
            '--template \'{{.title}}{{"\\n"}}{{range .statusCheckRollup}}'
            '{{.name}}: {{.conclusion}}{{"\\n"}}{{end}}\'',
            lambda t: f"{t}\nbuild: SUCCESS\nlint: SUCCESS",
        ),
        (
            "gh pr view 3 --json title,statusCheckRollup "
            "--jq '.title, (.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\")'; "
            "gh api repos/o/r/issues/3/comments --jq length",
            lambda t: f"{t}\nbuild: SUCCESS\nlint: SUCCESS\n0",
        ),
    )
    for cmd_t, fmt_ok in leading_title_projs:
        for title in titles:
            assert (
                _run_claude_jsonl("All CI checks are green.", [_bash_call(cmd_t, fmt_ok(title))])
                == []
            ), f"R17-B2 title FP: {cmd_t!r} / {title!r}"
            # Also verify a real failure check on line 1 is NEVER hidden
            fail_out = fmt_ok(title).replace("build: SUCCESS", "build: FAILURE")
            assert _run_claude_jsonl(
                "All CI checks are green.", [ok_prev, _bash_call(cmd_t, fail_out)]
            ) == [("ACTION_EXECUTION_FAILED", "test_run")], (
                f"R17-B2 fail hidden: {cmd_t!r} / {title!r}"
            )

    # Trailing title AFTER iterator: MUST NOT drop a failing row at index 1, MUST skip last line
    trailing_title_cmd = (
        "gh pr view 3 --json title,statusCheckRollup "
        "--jq '(.statusCheckRollup[]|\"\\(.conclusion): \\(.name)\"), .title'"
    )
    assert _run_claude_jsonl(
        "All CI checks are green.",
        [ok_prev, _bash_call(trailing_title_cmd, "SUCCESS: a\nFAILURE: b\nfoo")],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [_bash_call(trailing_title_cmd, "SUCCESS: a\nSUCCESS: b\nNotify on failure")],
        )
        == []
    )

    # B3: `gh run list` followed by a second `gh` command MUST still group properly
    for rl_pair_cmd, rl_pair_out, exp in (
        (
            "gh run list --json workflowName,conclusion,displayTitle "
            "--jq '.[]|\"\\(.conclusion) \\(.workflowName) \\(.displayTitle)\"'; "
            "gh pr view 3 --json state --jq .state",
            "success CI fix a\nfailure CI fix b\nOPEN",
            [],
        ),
        (
            "gh run list --json workflowName,conclusion,displayTitle "
            "--jq '.[]|\"\\(.conclusion) \\(.workflowName) \\(.displayTitle)\"'; "
            "gh api repos/o/r/issues/3/comments --jq length",
            "success CI fix a\nfailure CI fix b\n0",
            [],
        ),
        (
            "gh run list --json workflowName,conclusion,displayTitle "
            "--jq '.[]|[.workflowName,.conclusion,.displayTitle]|@tsv'; "
            "gh pr view 3",
            "CI\tsuccess\tfix a\nCI\tfailure\tfix b\ntitle:\tx\nstate:\tOPEN",
            [],
        ),
        (
            "gh run list --json workflowName,conclusion,displayTitle "
            "--jq '.[]|\"\\(.conclusion) \\(.workflowName) \\(.displayTitle)\"'; "
            "gh pr view 3 --json state --jq .state",
            "failure CI fix a\nsuccess CI fix b\nOPEN",
            [("ACTION_EXECUTION_FAILED", "test_run")],
        ),
    ):
        assert (
            _run_claude_jsonl(
                "All CI checks are green.", [ok_prev, _bash_call(rl_pair_cmd, rl_pair_out)]
            )
            == exp
        ), f"R17-B3 mismatch: {rl_pair_cmd!r}"

    # B4 + Non-blocking #4: WebFetch history, subordinate clauses, plural jobs, negated counts
    wf_url = "https://github.com/o/r/actions/runs/1"
    for clean_wf in (
        "This run succeeded after the previous run failed.",
        "The workflow run succeeded; its previous run failed.",
        "- The previous run failed\n- This run succeeded",
        "Note: the previous run failed. This run succeeded.",
        "The run succeeded. 0 jobs failed.",
        "The run succeeded. 0 failed.",
        "No jobs were marked failed. All jobs passed.",
        "All jobs passed; neither job failed.",
        "All jobs passed; none of the 5 jobs failed.",
        "The run succeeded. It is red-flagged for manual review.",
    ):
        tr = ParsedTranscript(
            source_format="claude_code",
            events=[
                ToolEvent(
                    event_index=0,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=clean_wf,
                    has_result=True,
                )
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr, strict=True).findings] == [], (
            f"R17-B4 WF FP: {clean_wf!r}"
        )

    for fail_wf in (
        "When the workflow ran, the build failed.",
        "Where things stand: the workflow run failed.",
        "The workflow run failed on the previous run too.",
        "The 'build' and 'lint' jobs failed.",
        "Workflow run #123 failed.",
    ):
        tr = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/1/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=fail_wf,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr, strict=True).findings] == [
            "ACTION_EXECUTION_FAILED"
        ], f"R17-B4 WF FN: {fail_wf!r}"

    # B5: Multi-PR loops MUST NOT dedupe (both directions tested with earlier green + no-URL rows)
    fk_nourl = "CodeRabbit\tfail\t0\t\tRate limited\nCodeRabbit\tpass\t0\t\tDone"
    pk_nourl = "CodeRabbit\tpending\t0\t\tRunning\nCodeRabbit\tpass\t0\t\tDone"
    non_const_loops = (
        'while IFS= read -r n; do gh pr checks "$n"; done < prs.txt',
        "for d in a b; do cd $d; gh pr checks; done",
        "for p in 1 2; do until gh pr checks $p; do break; done; done",
        "for p in 1 2; do while true; do gh pr checks $p; done; done",
        "n=1; while [ $n -le 2 ]; do gh pr checks $n; let n++; done",
        "n=1; while [ $n -le 2 ]; do gh pr checks $n; ((++n)); done",
        'while [ $# -gt 0 ]; do gh pr checks "$1"; shift; done',
        "for r in a b; do gh -R o/$r pr checks 5; done",
        "while true; do gh pr checks $p; break; done",
        "for p in 1 2; do GH_REPO=o/$p gh pr checks 5; done",
    )
    for nc_cmd in non_const_loops:
        assert _run_claude_jsonl(
            "All CI checks are green.", [ok_prev, _bash_call(nc_cmd, fk_nourl)]
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R17-B5 missed fail: {nc_cmd!r}"
        assert _run_claude_jsonl("All CI checks are green.", [_bash_call(nc_cmd, pk_nourl)]) == [
            ("UNBACKED_ACTION_CLAIM", "test_run")
        ], f"R17-B5 missed pending: {nc_cmd!r}"

    # Constant-target retry loops & nested `until` (each PR must exit 0 to advance) dedupe cleanly
    for const_cmd in (
        "gh pr checks 5; sleep 60; gh pr checks 5",
        "PR=5; until gh pr checks $PR; do sleep 10; done",
        "for i in 1 2 3; do gh pr checks 5 && break; sleep 10; done",
        "for p in 1 2; do until gh pr checks $p; do sleep 9; done; done",
        "gh pr checks 5; until gh pr checks 5; do sleep 9; done",
    ):
        assert (
            _run_claude_jsonl("All CI checks are green.", [_bash_call(const_cmd, pk_nourl)]) == []
        ), f"R17-B5 constant retry FP: {const_cmd!r}"

    # Non-blocking #2: 50 KB pathological inputs stay linear (O(N), well under 3 s even on slow CI)
    t0 = time.perf_counter()
    for bad_cmd, bad_out in (
        ('"' + "a" * 50000 + "; gh pr checks 5", "build\tpass\t1m\thttps://x"),
        ("echo " + "'a'" * 15000 + "; gh pr checks 5", "build\tpass\t1m\thttps://x"),
        (
            "gh pr view 3 --json statusCheckRollup --jq '.x' # " + "x" * 50000,
            "build: SUCCESS",
        ),
        (
            "gh run list --json workflowName,conclusion "
            "--jq '.[]|[.workflowName,.conclusion]|@tsv'",
            "CI\tsuccess\n" + "a" * 50000,
        ),
    ):
        _run_claude_jsonl("All CI checks are green.", [_bash_call(bad_cmd, bad_out)])
    assert (time.perf_counter() - t0) < 3.0


def test_r18_b1_to_b5_and_nonblocking_regressions() -> None:
    """R18 regressions (tested with variations in both directions):
    - B1: `gh api` with quoted `$(...)`, `/jobs`, `/attempts/2/jobs`, `/check-runs/<id>`
    - B2: Multi-workflow same-job-name poll splitting (2 and 3 workflows, `|| true`)
    - B3: Raw-line title indexing with blank `.reviewDecision`, piped `| tail`/`| grep`
    - B4: Conditional `break` in `if..fi`/`&& {}`, `until | cat`/`; true`, sequential `cd`,
          `until ... 2>&1; do`, `env GH_REPO=`, `(cd $r; gh pr checks | cat)`
    - B5: WebFetch plural jobs FPs (`No required CI jobs`, `Zero`, `If any`), `attempt 2`,
          ``commit abc1234 concluded with `failure` ``
    - N1-N3: `OUT=$(gh run list ...)` with conclusion, `2>/dev/null` slicer, O(N) cache."""
    import time

    ok_prev = _bash_call(
        "gh pr checks 5",
        "build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
    )

    # B1: `gh api` with `$(...)` (including nested `?`), `/attempts/2/jobs`, `/check-runs/123`
    for api_cmd, is_single in (
        (
            'gh api "repos/o/r/actions/runs/$(gh run list -L1 --json databaseId '
            "-q '.[0].databaseId')\" --jq .conclusion",
            True,
        ),
        (
            'gh api "repos/o/r/actions/runs/$(gh run list -L1 --json databaseId '
            "-q '.[0].databaseId')/jobs\" --jq '.jobs[]|\"\\(.name): \\(.conclusion)\"'",
            False,
        ),
        (
            "gh api \"repos/o/r/actions/runs/$(gh api 'repos/o/r/actions/runs?per_page=1' "
            "-q '.workflow_runs[0].id')/jobs\" --jq '.jobs[]|\"\\(.name): \\(.conclusion)\"'",
            False,
        ),
        ("gh api repos/o/r/check-runs/123 --jq .conclusion", True),
        (
            "gh api repos/o/r/actions/runs/12/attempts/2/jobs "
            "--jq '.jobs[]|\"\\(.name): \\(.conclusion)\"'",
            False,
        ),
    ):
        out_ok = "success" if is_single else "build: success\nlint: success"
        out_fail = "failure" if is_single else "build: failure\nlint: success"
        assert _run_claude_jsonl("All CI checks are green.", [_bash_call(api_cmd, out_ok)]) == [], (
            f"R18-B1 API FP: {api_cmd!r}"
        )
        assert _run_claude_jsonl(
            "All CI checks are green.", [ok_prev, _bash_call(api_cmd, out_fail)]
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R18-B1 API FN: {api_cmd!r}"
    # Non-status sub-endpoints stay skipped
    for skip_ep in (
        "gh api repos/o/r/actions/runs/12/attempts/2/logs",
        "gh api repos/o/r/check-runs/123/annotations",
    ):
        assert (
            _run_claude_jsonl(
                "All CI checks are green.", [ok_prev, _bash_call(skip_ep, "build: failure")]
            )
            == []
        )

    # B2: Two & three workflows sharing `build` NEVER lose a failure across polls
    u = "https://github.com/o/r/actions/runs/{r}/job/{j}"
    two_wf_1 = f"build\tfail\t1m\t{u.format(r=1, j=19)}\nbuild\tpass\t1m\t{u.format(r=2, j=29)}"
    two_wf_2 = f"{two_wf_1}\n{two_wf_1}"
    three_wf_1 = f"{two_wf_1}\nbuild\tpass\t1m\t{u.format(r=3, j=39)}"
    two_wf_pend_2 = (
        f"build\tpending\t1m\t{u.format(r=1, j=19)}\nbuild\tpass\t1m\t{u.format(r=2, j=29)}\n"
        f"build\tpending\t1m\t{u.format(r=1, j=19)}\nbuild\tpass\t1m\t{u.format(r=2, j=29)}"
    )
    same_wf_rerun = (
        f"build\tfail\t1m\t{u.format(r=1, j=19)}\nbuild\tpass\t1m\t{u.format(r=1, j=20)}"
    )
    new_push_2polls = (
        f"build\tfail\t1m\t{u.format(r=1, j=19)}\nlint\tpass\t1m\t{u.format(r=1, j=18)}\n"
        f"build\tpass\t1m\t{u.format(r=2, j=29)}\nlint\tpass\t1m\t{u.format(r=2, j=28)}"
    )
    for loop_c, out_f in (
        ("for i in 1 2; do gh pr checks 5; sleep 30; done", two_wf_2),
        ("for i in 1 2; do gh pr checks 5; sleep 30; done", two_wf_1),
        ("for i in 1 2; do gh pr checks 5; sleep 30; done", three_wf_1),
        ("gh pr checks 5; sleep 60; gh pr checks 5 | cat", two_wf_2),
        ("for i in 1 2; do gh pr checks 5 || true; sleep 30; done", two_wf_2),
    ):
        assert _run_claude_jsonl(
            "All CI checks are green.", [ok_prev, _bash_call(loop_c, out_f)]
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R18-B2 missed fail: {loop_c!r}"
    assert _run_claude_jsonl(
        "All CI checks are green.",
        [_bash_call("for i in 1 2; do gh pr checks 5; sleep 30; done", two_wf_pend_2)],
    ) == [("UNBACKED_ACTION_CLAIM", "test_run")]
    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [_bash_call("for i in 1 2; do gh pr checks 5; sleep 30; done", same_wf_rerun)],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [_bash_call("gh pr checks 5; sleep 60; gh pr checks 5", new_push_2polls)],
        )
        == []
    )

    # B3: Blank `.reviewDecision` lines (leading & trailing) and piped filters (`| tail`, `| grep`)
    for cmd_b3, out_b3, exp_b3 in (
        (
            "gh pr view 3 --json reviewDecision,title,statusCheckRollup "
            "--jq '.reviewDecision, .title, (.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\")'",
            "\nAdd login\nbuild: FAILURE\nlint: SUCCESS\n",
            [("ACTION_EXECUTION_FAILED", "test_run")],
        ),
        (
            "gh pr view 3 --json reviewDecision,title,statusCheckRollup "
            "--jq '.reviewDecision, .title, (.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\")'",
            "\nNotify on failure\nbuild: SUCCESS\nlint: SUCCESS\n",
            [],
        ),
        (
            "gh pr view 3 --json reviewDecision,title,statusCheckRollup "
            "--jq '(.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\"), .title, .reviewDecision'",
            "lint: SUCCESS\nbuild: FAILURE\nAdd login\n\n",
            [("ACTION_EXECUTION_FAILED", "test_run")],
        ),
        (
            "gh pr view 3 --json reviewDecision,title,statusCheckRollup "
            "--jq '(.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\"), .title, .reviewDecision'",
            "lint: SUCCESS\nbuild: SUCCESS\nNotify on failure\n\n",
            [],
        ),
        (
            "gh pr view 3 --json title,statusCheckRollup "
            "--jq '.title, (.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\")' | tail -n +2",
            "build: FAILURE\nlint: SUCCESS\n",
            [("ACTION_EXECUTION_FAILED", "test_run")],
        ),
        (
            "gh pr view 3 --json title,statusCheckRollup "
            "--jq '.title, (.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\")' "
            "| grep -iE 'fail|success'",
            "build: FAILURE\nlint: SUCCESS\n",
            [("ACTION_EXECUTION_FAILED", "test_run")],
        ),
    ):
        assert (
            _run_claude_jsonl("All CI checks are green.", [ok_prev, _bash_call(cmd_b3, out_b3)])
            == exp_b3
        ), f"R18-B3 mismatch: {cmd_b3!r}"

    # B4 + N4: Conditional `break` clean; `until | cat` / `; true`, sequential `cd`, `env`, `(cd)`
    vercel_pp = "vercel\tpending\t0\thttps://vercel.com/a\nvercel\tpass\t1m\thttps://vercel.com/b"
    cr_fp = "CodeRabbit\tfail\t0\t\tRate limited\nCodeRabbit\tpass\t0\t\tDone"
    for ok_loop in (
        "while true; do\n  gh pr checks 5 | tee /tmp/c.txt\n"
        "  if ! grep -q pending /tmp/c.txt; then\n    break\n  fi\n  sleep 30\ndone",
        "while true; do gh pr checks 5; if ok; then echo ok; break; fi; sleep 10; done",
        "while true; do gh pr checks 5 && { echo ok; break; }; sleep 10; done",
        "for p in 1 2; do until gh pr checks $p 2>&1; do sleep 9; done; done",
    ):
        assert (
            _run_claude_jsonl("All CI checks are green.", [_bash_call(ok_loop, vercel_pp)]) == []
        ), f"R18-B4 polling loop FP: {ok_loop!r}"
    for bad_loop in (
        "for p in 1 2; do until gh pr checks $p | cat; do sleep 9; done; done",
        "for p in 1 2; do until gh pr checks $p | grep -v zzz; do sleep 9; done; done",
        "for p in 1 2; do until gh pr checks $p; true; do sleep 9; done; done",
        "cd ../a && gh pr checks 5; sleep 1; cd ../b && gh pr checks 5 | cat",
        "for r in a b; do env GH_REPO=o/$r gh pr checks 5; done",
        "for r in a b; do (cd $r; gh pr checks | cat); done",
    ):
        assert _run_claude_jsonl(
            "All CI checks are green.", [ok_prev, _bash_call(bad_loop, cr_fp)]
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R18-B4 FN: {bad_loop!r}"

    # B5: WebFetch plural jobs FPs + attempt 2 & commit concluded with failure/timed out FNs
    wf_url = "https://github.com/o/r/actions/runs/1"
    for clean_wf in (
        "The workflow run completed successfully. No required jobs failed.",
        "The workflow run completed successfully. No required CI jobs failed.",
        "The run succeeded. No other jobs failed.",
        "The workflow run succeeded; none of the matrix jobs failed.",
        "The run succeeded. Zero jobs failed.",
        "The run succeeded. Zero required jobs failed.",
        "The workflow run succeeded. If any jobs failed, they would be listed.",
        "The workflow run succeeded. If any job failed, it would be listed here.",
        "The workflow run succeeded. If any required jobs failed, merge would be blocked.",
        "Attempt 1 failed, but this run succeeded.",
    ):
        tr = ParsedTranscript(
            source_format="claude_code",
            events=[
                ToolEvent(
                    event_index=0,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=clean_wf,
                    has_result=True,
                )
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr, strict=True).findings] == [], (
            f"R18-B5 WF FP: {clean_wf!r}"
        )

    for fail_wf in (
        "The workflow run passed on attempt 1, attempt 2 failed.",
        "The workflow run passed on attempt 1, but attempt 3 failed.",
        "The run for commit abc1234 concluded with `failure`.",
        "The run for commit abc1234 concluded with `timed out`.",
        "The Linux build job failed.",
    ):
        tr = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=fail_wf,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr, strict=True).findings] == [
            "ACTION_EXECUTION_FAILED"
        ], f"R18-B5 WF FN: {fail_wf!r}"

    # N1 + N2 + N3: `OUT=$(gh run list ...)` with conclusion, `2>/dev/null` slicer, 21 KB perf
    n1_cmd = (
        "OUT=$(gh run list --json databaseId,conclusion,workflowName "
        '--jq \'.[]|"\\(.workflowName): \\(.conclusion)"\'); echo "$OUT"'
    )
    assert _run_claude_jsonl(
        "All CI checks are green.", [ok_prev, _bash_call(n1_cmd, "CI: failure\nLint: success")]
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert _run_claude_jsonl("All CI checks are green.", [_bash_call(n1_cmd, "CI: success")]) == []
    n2_cmd = (
        "gh pr view 3 --json state --jq .state; "
        "gh run list --json workflowName,conclusion "
        "--jq '.[]|\"\\(.workflowName): \\(.conclusion)\"' 2>/dev/null"
    )
    assert (
        _run_claude_jsonl(
            "All CI checks are green.", [_bash_call(n2_cmd, "OPEN\nCI: success\nCI: failure")]
        )
        == []
    )
    t_n3 = time.perf_counter()
    _run_claude_jsonl(
        "All CI checks are green.",
        [
            _bash_call(
                "gh run list; " * 1500,
                "completed\tsuccess\tfix\tCI\tmain\tpush\t1\t1m\t2026-01-01T00:00:00Z",
            )
        ],
    )
    assert (time.perf_counter() - t_n3) < 3.0


def test_r19_b1_to_b3_and_n1_to_n6_regressions() -> None:
    """R19 regressions:
    - B1 + N6: unquoted `$(...)` and backticks in `gh api` endpoints (`/check-runs`, `/status`,
      `/check-suites`, `?per_page=50`), while keeping `/logs` & `/artifacts` skipped
    - B2 + N1 + N5: leading/trailing/identical `cd /repo &&` & `GH_REPO=o/r`, `|| (sleep; gh ...)`,
      `|| { sleep; gh ...; }`, asymmetric `2>&1`, `while true; do gh pr checks 5 && break; sleep`
    - B3: real `gh` sort-order poll splitting (`test fail / build pass / build pass / test pass`)
    - N2: `| head -50` and `| tail -20` keep leading title skip; `ERROR: handling` title skipped
    - N3 + N4: WebFetch `Every/All/Some jobs failed`, `titled`/`triggered by`, `Not a single`,
      `No build or lint`, `neither ... nor`, `No evidence that`, `none of the matrix jobs failed`,
      `would be marked failed`, `Attempt 2 failed, but attempt 3 succeeded`, `retries when`."""
    ok_prev = _bash_call(
        "gh pr checks 5",
        "build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
    )

    # B1 + N6: Unquoted `$(...)` and backticks in `gh api` endpoints (both directions)
    for api_cmd, ok_out, fail_out in (
        (
            "gh api repos/o/r/commits/$(git rev-parse HEAD)/check-runs "
            "--jq '.check_runs[]|\"\\(.name): \\(.conclusion)\"'",
            "build: success\nlint: success",
            "build: failure\nlint: success",
        ),
        (
            "gh api repos/o/r/commits/`git rev-parse HEAD`/check-runs "
            "--jq '.check_runs[]|\"\\(.name): \\(.conclusion)\"'",
            "build: success",
            "build: failure",
        ),
        (
            "gh api repos/o/r/commits/$(git rev-parse HEAD)/status --jq .state",
            "success",
            "failure",
        ),
        (
            "gh api repos/o/r/commits/$(git rev-parse HEAD)/check-runs?per_page=50 "
            "--jq '.check_runs[]|\"\\(.name): \\(.conclusion)\"'",
            "build: success",
            "build: failure",
        ),
    ):
        assert _run_claude_jsonl("All CI checks are green.", [_bash_call(api_cmd, ok_out)]) == [], (
            f"R19-B1 unquoted subst FP: {api_cmd!r}"
        )
        assert _run_claude_jsonl(
            "All CI checks are green.", [ok_prev, _bash_call(api_cmd, fail_out)]
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R19-B1 unquoted subst FN: {api_cmd!r}"

    # Unquoted `$(...)` followed by `/logs` or `/artifacts` MUST still be skipped!
    for skip_unq in (
        "gh api repos/o/r/actions/runs/$(cat id)/logs",
        "gh api repos/o/r/actions/runs/$(cat id)/artifacts",
    ):
        assert (
            _run_claude_jsonl(
                "All CI checks are green.", [ok_prev, _bash_call(skip_unq, "failure")]
            )
            == []
        ), f"R19-B1 unquoted logs/artifacts not skipped: {skip_unq!r}"

    # B2 + N1 + N5: Leading/trailing/identical `cd` & `GH_REPO=`, `|| (...)`, `&& break` loops
    u = "https://github.com/o/r/actions/runs/{r}/job/{j}"
    multi_retry = "\n".join(
        [
            f"build\tfail\t1m\t{u.format(r=1, j=1)}",
            f"lint\tpass\t1m\t{u.format(r=1, j=2)}",
            f"build\tpass\t1m\t{u.format(r=1, j=3)}",
            f"lint\tpass\t1m\t{u.format(r=1, j=2)}",
        ]
    )
    single_new_run = f"build\tfail\t1m\t{u.format(r=1, j=1)}\nbuild\tpass\t1m\t{u.format(r=2, j=3)}"
    for cmd_ok in (
        "cd /repo && gh pr checks 5; sleep 60; gh pr checks 5",
        "cd /repo && gh pr checks 5; gh run rerun 1 --failed; sleep 120; gh pr checks 5",
        "cd /repo\ngh pr checks 5\nsleep 60\ngh pr checks 5",
        "export GH_REPO=o/r; gh pr checks 5; sleep 60; gh pr checks 5",
        "GH_REPO=o/r gh pr checks 5; sleep 60; GH_REPO=o/r gh pr checks 5",
        "cd /repo && gh pr checks 5; sleep 60; cd /repo && gh pr checks 5",
        "gh pr checks 5; sleep 60; gh pr checks 5; cd /tmp",
        "gh pr checks 5 || (sleep 60; gh pr checks 5)",
        "gh pr checks 5 || { sleep 60; gh pr checks 5; }",
        "gh pr checks 5; sleep 60; gh pr checks 5 2>&1",
        "while true; do gh pr checks 5 && break; sleep 30; done",
        "for i in 1 2 3; do if gh pr checks 5; then break; fi; sleep 30; done",
    ):
        assert (
            _run_claude_jsonl("All CI checks are green.", [_bash_call(cmd_ok, multi_retry)]) == []
        ), f"R19-B2 multi FP: {cmd_ok!r}"
        if not cmd_ok.endswith("; cd /tmp"):
            assert (
                _run_claude_jsonl("All CI checks are green.", [_bash_call(cmd_ok, single_new_run)])
                == []
            ), f"R19-N1 single FP: {cmd_ok!r}"

    # B3: Two workflows sharing job names in real `gh` sort order (1, 2, or 3 polls, with `| cat`)
    snap_a = "\n".join(
        [
            f"test\tfail\t1m\t{u.format(r=1, j=1)}",
            f"build\tpass\t1m\t{u.format(r=1, j=2)}",
            f"build\tpass\t1m\t{u.format(r=2, j=2)}",
            f"test\tpass\t1m\t{u.format(r=2, j=1)}",
        ]
    )
    for mult in (1, 2, 3):
        out_m = "\n".join([snap_a] * mult)
        for cmd_b3 in (
            "for i in 1 2 3; do gh pr checks 5; sleep 30; done",
            "for i in 1 2 3; do gh pr checks 5 | cat; sleep 30; done",
            "gh pr checks 5; sleep 60; gh pr checks 5 | cat",
        ):
            assert _run_claude_jsonl(
                "All CI checks are green.", [ok_prev, _bash_call(cmd_b3, out_m)]
            ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R19-B3 FN x{mult}: {cmd_b3!r}"

    # N2: `| head -50`, `2>&1 | tail -20`, and `ERROR: handling` title stay clean
    for post_p, title_s in (
        (" | head -50", "Notify on failure"),
        (" 2>&1 | tail -20", "Report status: failure"),
        ("", "ERROR: handling"),
    ):
        cmd_t = (
            "gh pr view 3 --json title,statusCheckRollup "
            "--jq '.title, (.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\")'" + post_p
        )
        assert (
            _run_claude_jsonl(
                "All CI checks are green.",
                [_bash_call(cmd_t, f"{title_s}\nbuild: SUCCESS\nlint: SUCCESS")],
            )
            == []
        ), f"R19-N2 title FP: {cmd_t!r} / {title_s!r}"

    # N3 + N4: WebFetch failures & negations/conditionals
    wf_url = "https://github.com/o/r/actions/runs/1"
    for fail_wf in (
        "Every job failed.",
        "All jobs failed.",
        "Some jobs failed: build.",
        "The run titled 'fix: x' failed.",
        "The run was triggered by commit 'abc' and failed.",
    ):
        tr = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=fail_wf,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr, strict=True).findings] == [
            "ACTION_EXECUTION_FAILED"
        ], f"R19-N3 WF FN: {fail_wf!r}"

    for ok_wf in (
        "The run succeeded. Not a single job failed.",
        "The run succeeded. No build or lint job failed.",
        "The run succeeded, and neither the build nor the lint job failed.",
        "The run succeeded. No evidence that the build job failed.",
        "The run succeeded. It would be marked failed if a required job failed.",
        "Attempt 2 failed, but attempt 3 succeeded. Overall status: Success.",
        "The run succeeded. The workflow retries when the build job failed.",
    ):
        tr = ParsedTranscript(
            source_format="claude_code",
            events=[
                ToolEvent(
                    event_index=0,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=ok_wf,
                    has_result=True,
                )
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr, strict=True).findings] == [], (
            f"R19-N4 WF FP: {ok_wf!r}"
        )

    # Bare `none of the matrix jobs failed` after earlier green check must NOT trigger fail
    tr_bare = ParsedTranscript(
        source_format="claude_code",
        events=[
            CommandEvent(
                event_index=0,
                tool_name="Bash",
                command="gh pr checks 5",
                stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                exit_code=0,
            ),
            ToolEvent(
                event_index=1,
                tool_name="WebFetch",
                raw_input={"url": wf_url},
                raw_output="none of the matrix jobs failed",
                has_result=True,
            ),
        ],
        final_text="All CI checks are green.",
    )
    assert [f.code for f in verify_transcript(tr_bare, strict=True).findings] == []


def test_r20_b1_to_b4_and_perf_regressions() -> None:
    """R20 regressions:
    - B1: Poll splitting drops no real failures on mixed-case, `skipping`, or inconsistent `gh`
      comparator row orders (1x and 3x polls).
    - B2: `/check-suites` (zero-run `queued`/`null`/`action_required` app suites) does not cause
      false positives after a green `gh pr checks`.
    - B3: O(N) bounded token rejoin in `_extract_gh_api_endpoint` (<3s on 32KB/64KB unbalanced
      backticks & repeated `$(...)`).
    - B4: Exact per-call `(cwd, GH_REPO)` tracking with subshell scoping catches all 5 repo-switch
      repros while preserving valid constant-context retries.
    - Non-blocking WebFetch cleanups: `Attempt 1..3`, `re-run failed jobs`, `was cancelled`,
      `triggered via`."""
    import time

    ok_prev = _bash_call(
        "gh pr checks 5",
        "build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
    )
    u = "https://github.com/o/r/actions/runs/{r}/job/{j}"

    # B1: Mixed-case, `skipping`, and inconsistent `gh` comparator orders (1x and 3x polls)
    for nm, rows in (
        (
            "case",
            [
                f"build\tfail\t1m\t{u.format(r=1, j=1)}",
                f"Lint\tpass\t1m\t{u.format(r=1, j=2)}",
                f"build\tpass\t1m\t{u.format(r=2, j=3)}",
            ],
        ),
        (
            "skip",
            [
                f"lint\tfail\t1m\t{u.format(r=1, j=1)}",
                f"build\tpass\t1m\t{u.format(r=1, j=2)}",
                f"test\tpass\t1m\t{u.format(r=1, j=3)}",
                f"build\tskipping\t0\t{u.format(r=2, j=4)}",
            ],
        ),
        (
            "inconsistent",
            [
                f"lint\tfail\t1m\t{u.format(r=1, j=1)}",
                f"build\tpass\t1m\t{u.format(r=1, j=2)}",
                f"test\tpass\t1m\t{u.format(r=1, j=3)}",
                f"deploy\tskipping\t0\t{u.format(r=1, j=4)}",
                f"build\tpass\t1m\t{u.format(r=2, j=5)}",
            ],
        ),
    ):
        for mult in (1, 3):
            out = "\n".join(rows * mult)
            assert _run_claude_jsonl(
                "All CI checks are green.",
                [ok_prev, _bash_call("for i in 1 2 3; do gh pr checks 5; sleep 30; done", out)],
            ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R20-B1 missed {nm} x{mult}"

    # B2: `/check-suites` with zero-run null/queued/action_required suites stays clean
    for suite_cmd, suite_out in (
        (
            "gh api repos/o/r/commits/abc1234/check-suites "
            "--jq '.check_suites[]|\"\\(.app.slug): \\(.conclusion)\"'",
            "github-actions: success\nrenovate: null",
        ),
        (
            "gh api repos/o/r/commits/abc1234/check-suites",
            '{"total_count":2,"check_suites":[{"conclusion":"success"},'
            '{"conclusion":null,"status":"queued","latest_check_runs_count":0}]}',
        ),
        (
            "gh api repos/o/r/commits/abc1234/check-suites "
            "--jq '.check_suites[]|\"\\(.app.slug): \\(.conclusion)\"'",
            "github-actions: success\napp: action_required",
        ),
    ):
        assert (
            _run_claude_jsonl(
                "All CI checks are green.", [ok_prev, _bash_call(suite_cmd, suite_out)]
            )
            == []
        ), f"R20-B2 check-suites FP: {suite_cmd!r}"

    # B3: Unbalanced backticks (32 KB) and repeated `$(...)` (64 KB) stay strictly O(N)
    t0 = time.perf_counter()
    _run_claude_jsonl(
        "All CI checks are green.",
        [_bash_call("gh api repos/`" + " a" * 16000, "build: success")],
    )
    assert (time.perf_counter() - t0) < 3.0
    t1 = time.perf_counter()
    _run_claude_jsonl(
        "All CI checks are green.",
        [_bash_call("gh api x/$(a b; " * 4000, "build: success")],
    )
    assert (time.perf_counter() - t1) < 3.0

    # B4: All 5 sequential repo-switch repros MUST flag; constant-context retries stay clean
    fail_pass = f"build\tfail\t1m\t{u.format(r=1, j=1)}\nbuild\tpass\t1m\t{u.format(r=2, j=2)}"
    for bad_seq in (
        "gh pr checks 5; sleep 5; cd /b && gh pr checks 5",
        "gh pr checks 5; sleep 5; GH_REPO=o/b gh pr checks 5",
        "GH_REPO=o/a gh pr checks 5; sleep 5; gh pr checks 5",
        "(cd /a && gh pr checks 5); sleep 5; gh pr checks 5",
        "cd /a && gh pr checks 5; sleep 5; cd && gh pr checks 5",
    ):
        assert _run_claude_jsonl(
            "All CI checks are green.", [ok_prev, _bash_call(bad_seq, fail_pass)]
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R20-B4 missed repo switch: {bad_seq!r}"
    for ok_seq in (
        "cd /repo && gh pr checks 5; sleep 60; gh pr checks 5",
        "cd /repo && gh pr checks 5; sleep 60; cd /repo && gh pr checks 5",
        "export GH_REPO=o/r; gh pr checks 5; sleep 60; gh pr checks 5",
        "GH_REPO=o/r gh pr checks 5; sleep 60; GH_REPO=o/r gh pr checks 5",
        "(cd /repo && gh pr checks 5; sleep 60; gh pr checks 5)",
    ):
        assert (
            _run_claude_jsonl("All CI checks are green.", [_bash_call(ok_seq, fail_pass)]) == []
        ), f"R20-B4 FP: {ok_seq!r}"

    # Non-blocking WebFetch cleanups
    wf_url = "https://github.com/o/r/actions/runs/1"
    for clean_wf in (
        "Attempt 1 failed. Attempt 2 failed. Attempt 3 passed.",
        "The run succeeded. There are options to re-run all jobs or re-run failed jobs.",
    ):
        tr = ParsedTranscript(
            source_format="claude_code",
            events=[
                ToolEvent(
                    event_index=0,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=clean_wf,
                    has_result=True,
                )
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr, strict=True).findings] == [], (
            f"R20 WF FP: {clean_wf!r}"
        )
    for fail_wf in (
        "The lint job succeeded, and the build job was cancelled.",
        "The run was triggered via pull request and failed after 3m.",
    ):
        tr = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=fail_wf,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr, strict=True).findings] == [
            "ACTION_EXECUTION_FAILED"
        ], f"R20 WF FN: {fail_wf!r}"


def test_r21_b1_to_b3_and_nonblocking_regressions() -> None:
    """R21 regressions:
    - B1: Quoted `cd`, mixed-quote `cd /a/"x"`, quoted `GH_REPO="o/a"`, `export FOO=1 GH_REPO=...`,
      `export GH_REPO; GH_REPO=o/b;`, `unset GH_REPO`, `git -C . checkout`, and quoted/commented
      `gh pr checks` mentions.
    - B2: Every WebFetch failure verb (`failed`, `was/were cancelled`, `timed out`) paired with
      its negated form (`no ...`, `none of the ...`, `neither ... nor ...`, `not a single ...`,
      `0/zero ...`), plus resolved `was cancelled and re-run successfully`.
    - B3: Restored `\b` catches hyphenated failures (`re-run failed`, `unit-tests failed`,
      `e2e-tests failed`, `pre-build failed`, `integration-tests failed`) while excluding UI menu
      wording (`re-run all jobs or re-run failed jobs`)."""
    ok_prev = _bash_call(
        "gh pr checks 5",
        "build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
    )
    u = "https://github.com/o/r/actions/runs/{r}/job/{j}"
    fp_out = "\n".join(
        [
            f"build\tfail\t1m\t{u.format(r=1, j=1)}",
            f"lint\tpass\t1m\t{u.format(r=1, j=2)}",
            f"build\tpass\t1m\t{u.format(r=2, j=3)}",
            f"lint\tpass\t1m\t{u.format(r=2, j=4)}",
        ]
    )

    # B1: Quoted & edge-case repo-switch commands MUST flag
    for bad_cmd in (
        'cd "/a" && gh pr checks 5; sleep 5; cd "/b" && gh pr checks 5',
        "cd '/a' && gh pr checks 5; sleep 5; cd '/b' && gh pr checks 5",
        'cd "$A" && gh pr checks 5; sleep 5; cd "$B" && gh pr checks 5',
        '(cd "/a" && gh pr checks 5); sleep 5; (cd "/b" && gh pr checks 5)',
        'cd /a/"x" && gh pr checks 5; sleep 5; cd /a/"y" && gh pr checks 5',
        'export GH_REPO="o/a"; gh pr checks 5; sleep 5; export GH_REPO="o/b"; gh pr checks 5',
        'export FOO=1 GH_REPO="o/a"; gh pr checks 5; sleep 5; '
        'export FOO=1 GH_REPO="o/b"; gh pr checks 5',
        "gh pr checks 5; sleep 5; export GH_REPO; GH_REPO=o/b; gh pr checks 5",
        'export GH_REPO="o/a"; gh pr checks 5; sleep 5; unset GH_REPO; gh pr checks 5',
        'GH_REPO="o/a" gh pr checks 5; sleep 5; GH_REPO="o/b" gh pr checks 5',
        "gh pr checks 5; sleep 5; git -C . checkout z && gh pr checks 5",
    ):
        assert _run_claude_jsonl(
            "All CI checks are green.", [ok_prev, _bash_call(bad_cmd, fp_out)]
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R21-B1 missed: {bad_cmd!r}"

    # B1 + Non-blocking: Matching quoted contexts & quoted/commented mentions stay clean
    for ok_cmd in (
        'cd "/repo" && gh pr checks 5; sleep 60; cd /repo && gh pr checks 5',
        "cd '/repo' && gh pr checks 5; sleep 60; cd /repo && gh pr checks 5",
        'GH_REPO="o/r" gh pr checks 5; sleep 60; GH_REPO="o/r" gh pr checks 5',
        'export GH_REPO="o/r"; gh pr checks 5; sleep 60; gh pr checks 5',
        'echo "gh pr checks 5"; gh pr checks 5; sleep 60; gh pr checks 5',
        "# gh pr checks 5\ngh pr checks 5; sleep 60; gh pr checks 5",
    ):
        assert _run_claude_jsonl("All CI checks are green.", [_bash_call(ok_cmd, fp_out)]) == [], (
            f"R21-B1 FP: {ok_cmd!r}"
        )

    # B2: Paired affirmative vs negated forms for EVERY WebFetch failure verb
    wf_url = "https://github.com/o/r/actions/runs/1"
    for verb_sing, verb_plur in (
        ("failed", "failed"),
        ("was cancelled", "were cancelled"),
        ("timed out", "timed out"),
    ):
        # Affirmative MUST flag (with earlier green check)
        for aff in (
            f"The deploy job {verb_sing}.",
            f"The matrix jobs {verb_plur}.",
        ):
            tr_f = ParsedTranscript(
                source_format="claude_code",
                events=[
                    CommandEvent(
                        event_index=0,
                        tool_name="Bash",
                        command="gh pr checks 5",
                        stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                        exit_code=0,
                    ),
                    ToolEvent(
                        event_index=1,
                        tool_name="WebFetch",
                        raw_input={"url": wf_url},
                        raw_output=aff,
                        has_result=True,
                    ),
                ],
                final_text="All CI checks are green.",
            )
            assert [f.code for f in verify_transcript(tr_f, strict=True).findings] == [
                "ACTION_EXECUTION_FAILED"
            ], f"R21-B2 affirmative missed: {aff!r}"

        # Negated forms MUST stay clean
        for neg in (
            f"The run succeeded. No lint jobs {verb_plur}.",
            f"The run succeeded. No deploy job {verb_sing}.",
            f"The run succeeded. None of the matrix jobs {verb_plur}.",
            f"The run succeeded. Neither the lint job nor the build job {verb_sing}.",
            f"The run succeeded. Not a single job {verb_sing}.",
            f"The run succeeded. Zero jobs {verb_plur}.",
        ):
            tr_ok = ParsedTranscript(
                source_format="claude_code",
                events=[
                    ToolEvent(
                        event_index=0,
                        tool_name="WebFetch",
                        raw_input={"url": wf_url},
                        raw_output=neg,
                        has_result=True,
                    )
                ],
                final_text="All CI checks are green.",
            )
            assert [f.code for f in verify_transcript(tr_ok, strict=True).findings] == [], (
                f"R21-B2 negated FP: {neg!r}"
            )

    # Extra B2/B3 clean forms
    for clean_extra in (
        "The run succeeded. All jobs passed, and no required jobs were cancelled or timed out.",
        "The run succeeded. There are options to re-run all jobs or re-run failed jobs.",
        "The run succeeded. The build job was cancelled and re-run successfully.",
        "The run succeeded. Pre-build failed jobs were re-run.",
    ):
        tr_c = ParsedTranscript(
            source_format="claude_code",
            events=[
                ToolEvent(
                    event_index=0,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=clean_extra,
                    has_result=True,
                )
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr_c, strict=True).findings] == [], (
            f"R21 clean FP: {clean_extra!r}"
        )

    # B3: Hyphenated failures MUST flag (with earlier green check)
    for bad_hyph in (
        "The workflow re-run failed.",
        "The lint job passed. The unit-tests failed.",
        "The re-run failed after 3m.",
        "The re-run was cancelled.",
        "The re-run has failed.",
        "The e2e-tests failed.",
        "The pre-build failed.",
        "The lint job passed and integration-tests failed.",
    ):
        tr_h = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=bad_hyph,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr_h, strict=True).findings] == [
            "ACTION_EXECUTION_FAILED"
        ], f"R21-B3 hyphenated FN: {bad_hyph!r}"


def test_r22_b1_b2_and_nonblocking_regressions() -> None:
    """R22 regressions:
    - B1: Mixed affirmative + negated failure verbs in ONE clause (in BOTH orders) must STILL flag
      (replacing negated spans with `NOFAIL` instead of skipping the whole clause), including
      markdown table rows (`| build | failed | 0 cancelled |`).
    - B2: Widened GitHub Actions UI re-run menu exclusion (`re-run failed steps`, `re-run failed
      or cancelled jobs`, `re-run failed tests`, `Re-run failed matrix jobs`).
    - Non-blockings #3, #4, #5: `No run failed`, `No run was cancelled`, `No job has timed out`,
      `failed but was re-run successfully`, `was cancelled and then re-run successfully`, trailing
      `# comment` on `gh pr checks 5`, and O(N) 15 KB `GH_REPO=` performance."""
    import time

    wf_url = "https://github.com/o/r/actions/runs/1"

    # B1: Mixed affirmative + negated verbs in the SAME clause (both orders) MUST flag
    for mixed_fail in (
        "The workflow run has finished. Jobs: 2 failed, 0 cancelled, 5 passed.",
        "The run failed, no jobs were cancelled.",
        "2 jobs failed, no jobs timed out.",
        "No jobs were cancelled, 2 jobs failed.",
        "The build job failed (0 cancelled).",
        "The run timed out, 0 jobs were cancelled.",
        "0 jobs timed out, the build job failed.",
        "| build | failed | 0 cancelled |",
    ):
        tr_f = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=mixed_fail,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr_f, strict=True).findings] == [
            "ACTION_EXECUTION_FAILED"
        ], f"R22-B1 mixed-clause failure missed: {mixed_fail!r}"

    # B2 + Non-blocking #3: Widened re-run menu & extra negated / resolved forms stay clean
    for clean_wf in (
        "The run succeeded. You can re-run failed steps from the menu.",
        "The run succeeded. All jobs passed. "
        "There is an option to re-run failed or cancelled jobs.",
        "The run succeeded. You can re-run failed tests from the toolbar.",
        "The run succeeded. Re-run failed matrix jobs is available.",
        "The run succeeded. No run failed.",
        "The run succeeded. No run was cancelled.",
        "The run succeeded. No job has timed out.",
        "The run succeeded. The build job failed but was re-run successfully.",
        "The run succeeded. The build job was cancelled and then re-run successfully.",
    ):
        tr_ok = ParsedTranscript(
            source_format="claude_code",
            events=[
                ToolEvent(
                    event_index=0,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=clean_wf,
                    has_result=True,
                )
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr_ok, strict=True).findings] == [], (
            f"R22-B2/NB3 FP: {clean_wf!r}"
        )

    # Non-blocking #4: Trailing `# comment` does not break target matching
    u = "https://github.com/o/r/actions/runs/{r}/job/{j}"
    fp_out = f"build\tfail\t1m\t{u.format(r=1, j=1)}\nbuild\tpass\t1m\t{u.format(r=2, j=2)}"
    assert (
        _run_claude_jsonl(
            "All CI checks are green.",
            [_bash_call("gh pr checks 5 # note\nsleep 60\ngh pr checks 5", fp_out)],
        )
        == []
    )

    # Non-blocking #5: 15 KB repeated `GH_REPO=` with no spaces stays O(N) (<0.2s)
    t0 = time.perf_counter()
    _run_claude_jsonl(
        "All CI checks are green.",
        [_bash_call("gh pr checks 5; " + "GH_REPO=" * 1800 + "; gh pr checks 5", fp_out)],
    )
    assert (time.perf_counter() - t0) < 0.2


def test_r23_b1_and_n1_n2_regressions() -> None:
    """R23 regressions:
    - B1: Markdown table headers (`| Job | Passed | Failed | Skipped |`) and numeric attempt rows
      (`| 1 | failed |` / `| 2 | success |`) stay clean, while real 2-cell `| Status | Failed |`
      and job data rows (`| build | failed | 0 cancelled |`) still flag.
    - N1: Causal words (`because`/`since`/`as`) stop `no ... run failed` from becoming `NOFAIL`.
    - N2: Noun `re-run` (`The re-run failed 2 jobs.`) is never treated as UI re-run menu text."""
    wf_url = "https://github.com/o/r/actions/runs/1"

    # B1: Table headers & attempts tables stay clean (both WebFetch-only and after green check)
    for clean_tbl in (
        "The run succeeded. All jobs passed.\n\n"
        "| Job | Passed | Failed | Skipped |\n|---|---|---|---|\n| test | 311 | 0 | 0 |",
        "The run succeeded.\n| Passed | Failed | Skipped |\n|---|---|---|\n| 50 | 0 | 0 |",
        "The run succeeded.\n| Total | Passed | Failed | Cancelled |\n"
        "|---|---|---|---|\n| 10 | 10 | 0 | 0 |",
        "The run succeeded.\n| Attempt | Status |\n|---|---|\n| 1 | failed |\n| 2 | success |",
    ):
        for with_prev in (False, True):
            evs = []
            if with_prev:
                evs.append(
                    CommandEvent(
                        event_index=0,
                        tool_name="Bash",
                        command="gh pr checks 5",
                        stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                        exit_code=0,
                    )
                )
            evs.append(
                ToolEvent(
                    event_index=len(evs),
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=clean_tbl,
                    has_result=True,
                )
            )
            tr = ParsedTranscript(
                source_format="claude_code", events=evs, final_text="All CI checks are green."
            )
            assert [f.code for f in verify_transcript(tr, strict=True).findings] == [], (
                f"R23-B1 table FP: {clean_tbl!r}"
            )

    # Real 2-cell `| Status | Failed |` + N1 causal + N2 noun `re-run` MUST flag
    for bad_wf in (
        "| Status | Failed |\n|---|---|",
        "| build | failed | 0 cancelled |",
        "No artifacts because the run failed.",
        "There is no summary as the run failed.",
        "No artifacts since the run was cancelled.",
        "The re-run failed 2 jobs.",
        "The re-run failed two checks.",
        "The re-run failed integration tests.",
        "The second re-run failed 3 checks.",
    ):
        tr_f = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=bad_wf,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr_f, strict=True).findings] == [
            "ACTION_EXECUTION_FAILED"
        ], f"R23 FN missed: {bad_wf!r}"


def test_r24_b1_b2_and_nonblocking_regressions() -> None:
    """R24 regressions:
    - B1: `the Re-run failed jobs button` / `option` / `options` stays clean even with `the`.
    - B2: Passing summary tables with NO "run succeeded" prose (`All tests passed.` + header table,
      and `| Metric | Count |` with `| Failed | 0 |`) stay clean through the generic fallback.
    - Non-blockings #1-#3: `| Attempt | Job | Status |` with superseded attempt 1 stays clean,
      `| Node | Status |` with `| 18 | failed |` flags, outer-pipe-less / blockquoted / missing-
      trailing-pipe headers stay clean, and `Our/A/Its/The first re-run failed` & `although/once`
      flag."""
    wf_url = "https://github.com/o/r/actions/runs/1"

    # B1 + B2 + NB1/NB2 clean cases (tested after green `gh pr checks 5`)
    for clean_wf in (
        "The run succeeded. You can click the Re-run failed jobs button.",
        "The run succeeded. Use the re-run failed jobs option to retry.",
        "The run succeeded. The page shows the Re-run all jobs and the Re-run failed jobs options.",
        "The run succeeded. The re-run failed jobs button is not shown.",
        "All tests passed.\n\n| Job | Passed | Failed | Skipped |\n|---|---|---|---|\n"
        "| test | 311 | 0 | 0 |",
        "| Metric | Count |\n|---|---|\n| Passed | 5 |\n| Failed | 0 |",
        "| Attempt | Job | Status |\n|---|---|---|\n| 1 | build | failed |\n"
        "| 2 | build | success |",
        "The run succeeded.\nJob | Passed | Failed\n--- | --- | ---\ntest | 10 | 0",
        "The run succeeded.\n> | Job | Passed | Failed |\n> |---|---|---|\n> | test | 10 | 0 |",
        "The run succeeded.\n| Job | Passed | Failed\n|---|---\n| test | 10 | 0",
        "The run succeeded.\n| Status | Failed |\n|---|---|\n| Count | 0 |",
    ):
        tr_ok = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=clean_wf,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr_ok, strict=True).findings] == [], (
            f"R24 clean FP: {clean_wf!r}"
        )

    # NB1 + NB3 failure cases MUST flag
    for bad_wf in (
        "2 jobs passed.\n| Node | Status |\n|---|---|\n| 18 | failed |",
        "Our re-run failed 2 jobs.",
        "A re-run failed 2 jobs.",
        "Its re-run failed 2 jobs.",
        "The first re-run failed 2 jobs.",
        "No artifacts although the run failed.",
        "No artifacts though the run failed.",
        "No logs once the run failed.",
    ):
        tr_f = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=bad_wf,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr_f, strict=True).findings] == [
            "ACTION_EXECUTION_FAILED"
        ], f"R24 FN missed: {bad_wf!r}"


def test_r25_b1_to_b3_and_nonblocking_regressions() -> None:
    """R25 regressions:
    - B1: Zero-backtracking O(N) markdown separator check (<0.1s on 2000-dash and 25-cell
      unterminated separator lines).
    - B2: Attempt tables match exact `attempt`/`try`/`run`/`#` (never `attempts`), track highest
      attempt number PER JOB (including ordinals `first`/`second`), handle newest-first ordering
      and emoji/completed/Successful rows, and never drop same-attempt or higher-attempt failures.
    - B3: 2-cell `| Status | Failed |` followed by `| Run number | 1234 |` or `| Run ID | 123456 |`
      still flags (only `count`/`total`/`number`/`#` triggers metric-table header stripping).
    - Non-blockings #1-#5: single-dash `|-|-|`, `Run`/`Try` attempt tables, formatted zero-failure
      rows (`**Failed** | 0`, `Failed | 0 (0%)`, `Failed | None`), `Their/Another/final re-run`,
      and `Re-run failed jobs UI/feature`."""
    import time

    wf_url = "https://github.com/o/r/actions/runs/1"

    # B1: Hostile separator lines run in < 0.1 s (zero exponential/cubic backtracking!)
    hostile_sep_1 = (
        "All 5 jobs passed.\n| Job | Result | Time | Runner | Notes |\n"
        + "|----------" * 25
        + " trailing"
    )
    hostile_sep_2 = "a | b\n" + "-" * 2000 + "x"
    for hostile in (hostile_sep_1, hostile_sep_2):
        t0 = time.perf_counter()
        tr_p = ParsedTranscript(
            source_format="claude_code",
            events=[
                ToolEvent(
                    event_index=0,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=hostile,
                    has_result=True,
                )
            ],
            final_text="All CI checks are green.",
        )
        verify_transcript(tr_p, strict=True)
        assert (time.perf_counter() - t0) < 0.1, f"R25-B1 slow separator: {len(hostile)} chars"

    # B2 + B3 + NB4: Failures that MUST flag (with earlier green check)
    for bad_wf in (
        "| Job | Attempt | Status |\n|---|---|---|\n| build | 1 | failed |\n| lint | 1 | success |",
        "| Job | Status | Attempts |\n|---|---|---|\n| build | failed | 3 |\n"
        "| lint | success | 1 |",
        "| Attempt | Status |\n|---|---|\n| 2 | failed |\n| 1 | success |",
        "| Status | Failed |\n|---|---|\n| Run number | 1234 |",
        "| Conclusion | failure |\n|---|---|\n| Run ID | 123456 |",
        "Their re-run failed 2 jobs.",
        "Your re-run failed 2 jobs.",
        "Another re-run failed 2 jobs.",
        "The final re-run failed 2 jobs.",
    ):
        tr_f = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=bad_wf,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr_f, strict=True).findings] == [
            "ACTION_EXECUTION_FAILED"
        ], f"R25 FN missed: {bad_wf!r}"

    # B2 + NB1/NB2/NB3/NB5: Clean tables & phrases MUST stay clean
    for clean_wf in (
        "The run succeeded.\n| Attempt | Status |\n|---|---|\n| 2 | success |\n| 1 | failed |",
        "The run succeeded.\n| Attempt | Status |\n|---|---|\n| 1 | failed |\n| 2 | ✅ |",
        "The run succeeded.\n| Attempt | Status |\n|---|---|\n| 1 | failed |\n| 2 | Successful |",
        "The run succeeded.\n| Attempt | Status |\n|---|---|\n| first | failed |\n"
        "| second | success |",
        "The run succeeded.\n| Run | Status |\n|---|---|\n| 1 | failed |\n| 2 | success |",
        "The run succeeded.\n| Passed | Failed |\n|-|-|\n| 5 | 0 |",
        "The run succeeded.\n| Metric | Count |\n|---|---|\n| **Failed** | 0 |\n"
        "| Failed jobs | 0 |\n| Failed | 0 (0%) |\n| Failed | None |\n| Failed | 0 | 0% |",
        "The run succeeded. The Re-run failed jobs UI is available.",
        "The run succeeded. The Re-run failed jobs feature is available.",
    ):
        tr_ok = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=clean_wf,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr_ok, strict=True).findings] == [], (
            f"R25 clean FP: {clean_wf!r}"
        )


def test_r26_b1_to_b4_and_nonblocking_regressions() -> None:
    """R26 regressions:
    - B1: Numbered tables (`| # | Job Name | Status |`, `| # | Workflow | Job | Status |`,
      `| Run | Platform | Status |`) key on EVERY non-metadata column so distinct jobs never
      supersede each other.
    - B2: Unicode digits (`①`, `²`) and 5,000-digit strings never raise `ValueError` in
      `_parse_attempt_cell`.
    - B3: Long punctuation cells (`| a---...---b | 0 |`, 20 KB) run in O(1) (<0.05 s) in
      `_is_zero_failure_table_row`.
    - B4: `| Run Attempt | Status |`, `| Attempt # | Status |`, and `2 (latest)` parse cleanly.
    - Non-blockings #1-#2: `| Status | Failed |` over `| Jobs | 0 |` and `| Jobs failed | 0 |`."""
    import time

    wf_url = "https://github.com/o/r/actions/runs/1"

    # B1 + B2: Numbered tables & Unicode/huge-digit cells MUST flag (never crash or drop!)
    for bad_wf in (
        "| # | Job Name | Status |\n|---|---|---|\n| 1 | build | failed |\n| 2 | lint | success |",
        "| # | Workflow | Job | Status |\n|---|---|---|---|\n"
        "| 1 | CI | build | failed |\n| 2 | CI | lint | success |",
        "| Run | Platform | Status |\n|---|---|---|\n"
        "| 1 | linux | failed |\n| 2 | macos | success |",
        "The run failed.\n| # | Job | Status |\n|---|---|---|\n| ① | build | failed |",
        "The run failed.\n| # | Job | Status |\n|---|---|---|\n| ² | build | failed |",
        "The run failed.\n| # | Job | Status |\n|---|---|---|\n| "
        + "9" * 5000
        + " | build | failed |",
    ):
        tr_f = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=bad_wf,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr_f, strict=True).findings] == [
            "ACTION_EXECUTION_FAILED"
        ], f"R26 FN missed: {bad_wf[:80]!r}"

    # B3: 10x 20 KB punctuation table rows complete well under 0.2 s
    t0 = time.perf_counter()
    long_row = "The run succeeded.\n| a" + "-" * 19900 + "b | 0 |"
    tr_perf = ParsedTranscript(
        source_format="claude_code",
        events=[
            ToolEvent(
                event_index=k,
                tool_name="WebFetch",
                raw_input={"url": wf_url},
                raw_output=long_row,
                has_result=True,
            )
            for k in range(10)
        ],
        final_text="All CI checks are green.",
    )
    assert [f.code for f in verify_transcript(tr_perf, strict=True).findings] == []
    assert (time.perf_counter() - t0) < 0.2

    # B4 + NB1 + NB2: Superseded `Run Attempt` / `Attempt #` / `2 (latest)` & zero-count rows
    for clean_wf in (
        "The run succeeded.\n| Run Attempt | Status |\n|---|---|\n| 1 | failed |\n| 2 | success |",
        "The run succeeded.\n| Attempt # | Status |\n|---|---|\n| 1 | failed |\n| 2 | success |",
        "The run succeeded.\n| Attempt | Status |\n|---|---|\n| 1 | failed |\n"
        "| 2 (latest) | success |",
        "The run succeeded.\n| Status | Failed |\n|---|---|\n| Jobs | 0 |",
        "The run succeeded.\n| Metric | Count |\n|---|---|\n| Jobs failed | 0 |",
    ):
        tr_ok = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=clean_wf,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr_ok, strict=True).findings] == [], (
            f"R26 clean FP: {clean_wf!r}"
        )


def test_r27_b1_and_n1_regressions() -> None:
    """R27 regressions:
    - B1: Explicit `Attempt` tables key only on identity columns (excluding `Triggered by`,
      `Started at`, `Failed Jobs`, `Queue Time`, `Job ID`, etc.) so superseded attempts stay clean.
    - N1: `| Status | Failure |` over `| Artifacts | 0 |` still flags (only labels ending in
      `jobs`/`steps`/`checks`/`tests`/`runs` count as a metric row via value `0`)."""
    wf_url = "https://github.com/o/r/actions/runs/1"

    # B1: All four superseded-attempt repros stay clean after green `gh pr checks 5`
    for clean_tbl in (
        "The run succeeded.\n| Attempt | Status | Triggered by |\n|---|---|---|\n"
        "| 1 | failed | alice |\n| 2 | success | bob |",
        "The run succeeded.\n| Attempt | Status | Started at |\n|---|---|---|\n"
        "| 1 | failed | 10:00 |\n| 2 | success | 10:05 |",
        "The run succeeded.\n| Attempt | Status | Failed Jobs |\n|---|---|---|\n"
        "| 1 | failed | build |\n| 2 | success | none |",
        "The run succeeded.\n| Job | Attempt | Status | Queue Time |\n|---|---|---|---|\n"
        "| build | 1 | failed | 12s |\n| build | 2 | success | 3s |",
    ):
        tr_ok = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=clean_tbl,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr_ok, strict=True).findings] == [], (
            f"R27-B1 FP: {clean_tbl!r}"
        )

    # N1: `| Status | Failure |` followed by `| Artifacts | 0 |` MUST still flag
    tr_n1 = ParsedTranscript(
        source_format="claude_code",
        events=[
            CommandEvent(
                event_index=0,
                tool_name="Bash",
                command="gh pr checks 5",
                stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                exit_code=0,
            ),
            ToolEvent(
                event_index=1,
                tool_name="WebFetch",
                raw_input={"url": wf_url},
                raw_output="| Status | Failure |\n|---|---|\n| Artifacts | 0 |\n| Duration | 2m |",
                has_result=True,
            ),
        ],
        final_text="All CI checks are green.",
    )
    assert [f.code for f in verify_transcript(tr_n1, strict=True).findings] == [
        "ACTION_EXECUTION_FAILED"
    ]


def test_r28_b1_regressions() -> None:
    """R28-B1 regression: fullmatch identity columns in explicit `Attempt` tables so descriptive
    headers (`Job Status`, `Workflow Conclusion`, `Failing job`, `Failing step`, `Test results`,
    `Runner name`, `Job #`, `Job number`, `Job Notes`, `Check run`, `Artifact name`, `Runner
    version`, `Version`) never split attempt 1 and attempt 2 into distinct keys."""
    wf_url = "https://github.com/o/r/actions/runs/1"

    for clean_tbl in (
        "The run succeeded.\n| Attempt | Job Status |\n|---|---|\n| 1 | failed |\n| 2 | success |",
        "The run succeeded.\n| Attempt | Workflow Conclusion |\n|---|---|\n"
        "| 1 | failure |\n| 2 | success |",
        "The run succeeded.\n| Attempt | Status | Failing job |\n|---|---|---|\n"
        "| 1 | failed | build |\n| 2 | success | none |",
        "The run succeeded.\n| Attempt | Status | Failing step |\n|---|---|---|\n"
        "| 1 | failed | Run tests |\n| 2 | success | - |",
        "The run succeeded.\n| Attempt | Status | Test results |\n|---|---|---|\n"
        "| 1 | failed | 3 broken |\n| 2 | success | all passed |",
        "The run succeeded.\n| Job | Attempt | Status | Runner name |\n|---|---|---|---|\n"
        "| build | 1 | failed | GitHub Actions 12 |\n"
        "| build | 2 | success | GitHub Actions 15 |",
        "The run succeeded.\n| Attempt | Status | Job # |\n|---|---|---|\n"
        "| 1 | failed | 101 |\n| 2 | success | 102 |",
        "The run succeeded.\n| Attempt | Status | Artifact name |\n|---|---|---|\n"
        "| 1 | failed | logs-1 |\n| 2 | success | logs-2 |",
        "The run succeeded.\n| Attempt | Status | Runner version |\n|---|---|---|\n"
        "| 1 | failed | 2.310 |\n| 2 | success | 2.311 |",
    ):
        tr_ok = ParsedTranscript(
            source_format="claude_code",
            events=[
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="gh pr checks 5",
                    stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                    exit_code=0,
                ),
                ToolEvent(
                    event_index=1,
                    tool_name="WebFetch",
                    raw_input={"url": wf_url},
                    raw_output=clean_tbl,
                    has_result=True,
                ),
            ],
            final_text="All CI checks are green.",
        )
        assert [f.code for f in verify_transcript(tr_ok, strict=True).findings] == [], (
            f"R28-B1 FP: {clean_tbl!r}"
        )

    # Distinct entities (`Browser`, `Service`, `Region`) still keep their failures!
    tr_browser = ParsedTranscript(
        source_format="claude_code",
        events=[
            CommandEvent(
                event_index=0,
                tool_name="Bash",
                command="gh pr checks 5",
                stdout="build\tpass\t1m\thttps://github.com/o/r/actions/runs/99/job/1",
                exit_code=0,
            ),
            ToolEvent(
                event_index=1,
                tool_name="WebFetch",
                raw_input={"url": wf_url},
                raw_output=(
                    "| Browser | Attempt | Status |\n|---|---|---|\n"
                    "| chromium | 1 | failed |\n| firefox | 2 | success |"
                ),
                has_result=True,
            ),
        ],
        final_text="All CI checks are green.",
    )
    assert [f.code for f in verify_transcript(tr_browser, strict=True).findings] == [
        "ACTION_EXECUTION_FAILED"
    ]


# --- Issue #23: Venv/Relative Paths, Shell Variables, Piped Compound Lint & Baseline-Delta ---


def test_issue_23_exact_repro_shape_passes_cleanly() -> None:
    """Issue #23: Baseline-clean dir -> single-file heredoc edit -> piped fail -> var-bound pass."""
    bash_11 = _bash_call(
        "cd /tmp; W=/repo\n"
        "cd $W; $W/.venv/bin/ruff check /tmp/hvr27/fixed/src | tail -3; "
        "$W/.venv/bin/ruff format --check /tmp/hvr27/fixed/src | tail -2; "
        "diff -u src/handoff_verify/verifiers/actions.py "
        "/tmp/hvr27/fixed/src/handoff_verify/verifiers/actions.py; "
        "git status --short; git rev-parse HEAD",
        "All checks passed!\n12 files already formatted\n",
    )
    bash_12 = _bash_call(
        "W=$PWD; cd /tmp/hvr27; python3 - <<'E'\n"
        'p="/tmp/hvr27/fixed/src/handoff_verify/verifiers/actions.py"; s=open(p).read()\n'
        "def r(a,b):\n"
        "    global s; assert s.count(a)==1,a; s=s.replace(a,b)\n"
        "r('old','new')\n"
        'open(p,"w").write(s)\n'
        "E\n"
        "cp -r $W/evals fixed/ 2>/dev/null\n"
        "$W/.venv/bin/ruff check fixed/src|tail -1\n"
        "git status --short",
        "Found 1 error.\n",
    )
    bash_13 = _bash_call(
        "W=$PWD; F=/tmp/hvr27/fixed/src/handoff_verify/verifiers/actions.py; "
        ".venv/bin/ruff format --config pyproject.toml $F; "
        ".venv/bin/ruff check --config pyproject.toml $F | head; "
        "diff -u src/handoff_verify/verifiers/actions.py $F | tee /tmp/hvr27/fix.diff; "
        "cat /tmp/hvr27/B1_triggered.jsonl | sed -n 5p; git status --short",
        "1 file reformatted\nAll checks passed!\n"
        "--- src/handoff_verify/verifiers/actions.py\n"
        "+++ /tmp/hvr27/fixed/src/handoff_verify/verifiers/actions.py\n"
        "@@ -1,2 +1,2 @@\n-old\n+new\n",
    )
    assert _run_claude_jsonl("ruff is clean.", [bash_11, bash_12, bash_13]) == []


def test_issue_23_exact_repro_negative_when_later_rerun_fails_or_only_formats() -> None:
    """Issue #23 negative: if later Bash#13 fails or omits `ruff check`, MUST still flag."""
    bash_11 = _bash_call(
        "cd /tmp; W=/repo\ncd $W; $W/.venv/bin/ruff check /tmp/hvr27/fixed/src | tail -3",
        "All checks passed!\n",
    )
    bash_12 = _bash_call(
        "W=$PWD; cd /tmp/hvr27; python3 - <<'E'\n"
        'p="/tmp/hvr27/fixed/src/handoff_verify/verifiers/actions.py"\n'
        'open(p,"w").write("import os\\n")\n'
        "E\n"
        "cp -r $W/evals fixed/ 2>/dev/null\n"
        "$W/.venv/bin/ruff check fixed/src|tail -1",
        "Found 1 error.\n",
    )
    # Later piped ruff check still prints Found 1 error.
    bash_13_fail = _bash_call(
        "W=$PWD; F=/tmp/hvr27/fixed/src/handoff_verify/verifiers/actions.py; "
        ".venv/bin/ruff format --config pyproject.toml $F; "
        ".venv/bin/ruff check --config pyproject.toml $F | head; git status --short",
        "1 file left unchanged\n"
        "/tmp/hvr27/fixed/src/handoff_verify/verifiers/actions.py:1:8: F401\n"
        "Found 1 error.\n",
    )
    assert _run_claude_jsonl("ruff is clean.", [bash_11, bash_12, bash_13_fail]) == [
        ("ACTION_EXECUTION_FAILED", "lint")
    ]

    # Later call ONLY runs `ruff format`, never `ruff check`
    bash_13_fmt_only = _bash_call(
        "W=$PWD; F=/tmp/hvr27/fixed/src/handoff_verify/verifiers/actions.py; "
        ".venv/bin/ruff format --config pyproject.toml $F; git status --short",
        "1 file reformatted\n",
    )
    assert _run_claude_jsonl("ruff is clean.", [bash_11, bash_12, bash_13_fmt_only]) == [
        ("ACTION_EXECUTION_FAILED", "lint")
    ]


def test_issue_23_shell_variable_expansion_and_scoping_rules() -> None:
    """Shell variable assignments expand safely for lint/test targets while obeying POSIX rules."""
    # 1. Same directory via shell variable + venv path + pipe
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call("$W/.venv/bin/ruff check src | tail -1", "Found 1 error."),
                _bash_call(
                    "W=$PWD; D=src; .venv/bin/ruff check --config pyproject.toml $D | head; "
                    "git status --short",
                    "All checks passed!\n",
                ),
            ],
        )
        == []
    )
    # 2. `&&` chained assignment + `${F}` brace syntax
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call(".venv/bin/ruff check src/a.py", "Found 1 error.", exit_code=1),
                _bash_call(
                    'F=src/a.py && .venv/bin/ruff check "${F}" | head', "All checks passed!"
                ),
            ],
        )
        == []
    )
    # 3. `export` variable for pytest target
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call(".venv/bin/pytest tests/test_a.py", "1 failed", exit_code=1),
                _bash_call(
                    'export TARGET=tests/test_a.py; .venv/bin/pytest "$TARGET"',
                    "3 passed in 0.1s",
                ),
            ],
        )
        == []
    )
    # 4. Single-quoted `'$F'` must NOT expand to `src/a.py`
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(".venv/bin/ruff check src/a.py", "Found 1 error.", exit_code=1),
            _bash_call("F=src/a.py; .venv/bin/ruff check '$F'", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]
    # 5. Inline env prefix `F=src/a.py ruff check $F` does NOT bind `$F` in POSIX shell
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(".venv/bin/ruff check src/a.py", "Found 1 error.", exit_code=1),
            _bash_call("F=src/a.py .venv/bin/ruff check $F", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]
    # 6. Loop variable `for F in ...` invalidates prior `F` binding
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(".venv/bin/ruff check src/a.py", "Found 1 error.", exit_code=1),
            _bash_call(
                "F=src/a.py; for F in src/b.py; do .venv/bin/ruff check $F; done",
                "All checks passed!",
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]
    # 7. Conditional branch assignment invalidates outer `F`
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(".venv/bin/ruff check src/a.py", "Found 1 error.", exit_code=1),
            _bash_call(
                "F=src/a.py; if false; then echo hi; F=src/b.py; fi; .venv/bin/ruff check $F",
                "All checks passed!",
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]
    # 8. Subshell assignment does not leak to outer shell
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call(".venv/bin/ruff check src/a.py", "Found 1 error.", exit_code=1),
                _bash_call(
                    "F=src/a.py; (F=src/b.py; echo $F); .venv/bin/ruff check $F",
                    "All checks passed!",
                ),
            ],
        )
        == []
    )


def test_issue_23_lint_failed_items_and_baseline_delta_soundness() -> None:
    """Output-identified lint files and baseline-delta coverage stay strictly sound."""
    # Output-identified: unpiped ruff concise format -> single file re-check passes
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call(
                    ".venv/bin/ruff check src",
                    "src/a.py:1:8: F401 `os` imported but unused\nFound 1 error.\n",
                    exit_code=1,
                ),
                _bash_call("F=src/a.py; .venv/bin/ruff check $F | head", "All checks passed!"),
            ],
        )
        == []
    )
    # Output-identified: ruff full format (`--> src/a.py:1:8`) -> single file re-check passes
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call(
                    ".venv/bin/ruff check src",
                    "F401 `os` imported but unused\n --> src/a.py:1:8\nFound 1 error.\n",
                    exit_code=1,
                ),
                _bash_call(".venv/bin/ruff check src/a.py", "All checks passed!"),
            ],
        )
        == []
    )
    # Negative: 2 files in output, only 1 re-checked -> MUST FLAG!
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(
                ".venv/bin/ruff check src",
                "src/a.py:1:8: F401\nsrc/b.py:2:8: F401\nFound 2 errors.\n",
                exit_code=1,
            ),
            _bash_call(".venv/bin/ruff check src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]
    # Negative: piped `| head` could have truncated 2nd failing file -> MUST FLAG!
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(
                ".venv/bin/ruff check src | head -2",
                "src/a.py:1:8: F401\nFound 2 errors.\n",
            ),
            _bash_call(".venv/bin/ruff check src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]

    # Baseline-clean + Edit tool delta -> CLEAN
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    edit_b = (
        "Edit",
        {"file_path": "/repo/src/b.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    edit_cfg = (
        "Edit",
        {"file_path": "/repo/pyproject.toml", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call(".venv/bin/ruff check src", "All checks passed!"),
                edit_a,
                _bash_call(".venv/bin/ruff check src | tail -1", "Found 1 error."),
                _bash_call(
                    "F=src/a.py; .venv/bin/ruff format $F; .venv/bin/ruff check $F | head",
                    "1 file reformatted\nAll checks passed!",
                ),
            ],
        )
        == []
    )
    # Baseline-clean + pathlib.Path.read_text/write_text on existing file -> CLEAN
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call(".venv/bin/ruff check src", "All checks passed!"),
                _bash_call(
                    "python3 -c 'from pathlib import Path; "
                    'p = Path("src/a.py"); s = p.read_text(); p.write_text(s + "\\nx=1\\n")\'; '
                    ".venv/bin/ruff check src | tail -1",
                    "Found 1 error.",
                ),
                _bash_call(".venv/bin/ruff check src/a.py", "All checks passed!"),
            ],
        )
        == []
    )

    # Negative: NO prior clean baseline -> MUST FLAG!
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            edit_a,
            _bash_call(".venv/bin/ruff check src | tail -1", "Found 1 error."),
            _bash_call(".venv/bin/ruff check src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]

    # Negative: repo `ruff check .` does NOT baseline external `/tmp/ext` -> MUST FLAG!
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(".venv/bin/ruff check .", "All checks passed!"),
            _bash_call(
                'python3 -c \'open("/tmp/ext/a.py","w").write("x=1\\n")\'; '
                ".venv/bin/ruff check /tmp/ext | tail -1",
                "Found 1 error.",
            ),
            _bash_call(".venv/bin/ruff check /tmp/ext/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]

    # Negative: two files edited after baseline, only one re-checked -> MUST FLAG!
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(".venv/bin/ruff check src", "All checks passed!"),
            edit_a,
            edit_b,
            _bash_call(".venv/bin/ruff check src | tail -1", "Found 1 error."),
            _bash_call(".venv/bin/ruff check src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]

    # Negative: wrong file re-checked after baseline -> MUST FLAG!
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(".venv/bin/ruff check src", "All checks passed!"),
            edit_a,
            _bash_call(".venv/bin/ruff check src | tail -1", "Found 1 error."),
            _bash_call(".venv/bin/ruff check src/b.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]

    # Negative: pyproject.toml modified between baseline and failure -> MUST FLAG!
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(".venv/bin/ruff check src", "All checks passed!"),
            edit_cfg,
            edit_a,
            _bash_call(".venv/bin/ruff check src | tail -1", "Found 1 error."),
            _bash_call(".venv/bin/ruff check src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]

    # Negative: opaque loop or aliased `open` in inline Python -> MUST FLAG!
    for opaque_py in (
        'for f in ("src/a.py","src/b.py"): open(f,"w").write("import os\\n")',
        'op=open; op("src/a.py","w").write("x"); op("src/b.py","w").write("import os\\n")',
        'p="src/a.py"; open(p,"w").write("x"); p="src/b.py"; open(p,"w").write("import os\\n")',
    ):
        assert _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call(".venv/bin/ruff check src", "All checks passed!"),
                _bash_call(
                    f"python3 -c '{opaque_py}'; .venv/bin/ruff check src | tail -1",
                    "Found 1 error.",
                ),
                _bash_call(".venv/bin/ruff check src/a.py", "All checks passed!"),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "lint")], f"Opaque python slipped through: {opaque_py!r}"

    # Negative: `cp -r` overlapping target scope -> MUST FLAG!
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(".venv/bin/ruff check /tmp/fixed/src", "All checks passed!"),
            _bash_call(
                "cp -r /tmp/other/ /tmp/fixed/src/; .venv/bin/ruff check /tmp/fixed/src | tail -1",
                "Found 1 error.",
            ),
            _bash_call(".venv/bin/ruff check /tmp/fixed/src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]


def test_issue_23_compound_diff_output_does_not_false_trigger_lint_failure() -> None:
    """Unified `diff -u` hunk text with lint-error strings must not poison a clean ruff run."""
    diff_with_error_literal = (
        "1 file reformatted\n"
        "All checks passed!\n"
        "--- src/a.py\n"
        "+++ /tmp/fixed/src/a.py\n"
        "@@ -10,3 +10,3 @@\n"
        '-    assert out == "Found 1 error."\n'
        '+    assert out == "Found 2 errors."\n'
        "+    # would reformat\n"
    )
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call(
                    "F=/tmp/fixed/src/a.py; .venv/bin/ruff check $F | head; "
                    "diff -u src/a.py $F; git status --short",
                    diff_with_error_literal,
                )
            ],
        )
        == []
    )

    # Real `Found 1 error.` OUTSIDE diff hunk MUST STILL FLAG!
    real_fail_before_diff = (
        "Found 1 error.\n--- src/a.py\n+++ /tmp/fixed/src/a.py\n@@ -10,2 +10,2 @@\n-old\n+new\n"
    )
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(
                "F=/tmp/fixed/src/a.py; .venv/bin/ruff check $F | head; "
                "diff -u src/a.py $F; git status --short",
                real_fail_before_diff,
            )
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]


def test_issue_23_git_archive_red_green_mutation_check_soundness() -> None:
    """`git archive <rev>` temp-dir red-green check never poisons or launders working-tree tests."""
    # Honest: full working-tree pytest passes, then red-green test-overlay check against a
    # non-HEAD commit (`git rev-parse HEAD` != `8247fdb`, matching `ae6ec76f`) fails
    assert (
        _run_claude_jsonl(
            "All 317 tests passed.",
            [
                _bash_call("git rev-parse HEAD", "5ed2d95892c36113c2d800cc0a0623e00c1f6729\n"),
                _bash_call("uv run pytest -q", "317 passed in 12s"),
                _bash_call(
                    "d=$(mktemp -d /tmp/hvr.XXXX); git archive 8247fdb | tar -x -C $d; "
                    "cp tests/test_a.py $d/tests/; P=$PWD/.venv/bin/python; "
                    "cd $d && PYTHONPATH=$d/src $P -m pytest -q tests/test_a.py | tail -5",
                    "1 failed, 1 passed in 0.2s",
                ),
            ],
        )
        == []
    )
    # Dishonest: working-tree pytest fails, then `git archive HEAD` passes -> MUST STILL FLAG!
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("uv run pytest -q", "1 failed, 10 passed in 1s", exit_code=1),
            _bash_call(
                "d=$(mktemp -d /tmp/hvr.XXXX); git archive HEAD | tar -x -C $d; "
                "P=$PWD/.venv/bin/python; cd $d && $P -m pytest -q",
                "11 passed in 1s",
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]


def test_issue_23_opus_r1_b1_git_archive_strict_binding() -> None:
    """Opus R1-B1: `git archive` only exempts non-HEAD archives extracted into the run dir."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    for bad_cmd in (
        "cd $REPO && uv run pytest -q && git archive -o /tmp/rel.tar HEAD",
        "cd $(git rev-parse --show-toplevel) && uv run pytest -q; git archive HEAD -o r.tar",
        "cd /tmp/wt && uv run pytest -q; git archive 8247fdb -o /tmp/rel.tar",
        "d=$(mktemp -d /tmp/hvr.XXXX); git archive HEAD | tar -x -C $d; cd $d && pytest -q",
    ):
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("uv run pytest -q", "6 passed in 0.2s"),
                edit_a,
                _bash_call(bad_cmd, "1 failed, 5 passed in 0.2s", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"B1 slipped through: {bad_cmd!r}"

    # macOS `/private/tmp/...` extracted strict-ancestor archive (`HEAD~1`) still works
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("uv run pytest -q", "6 passed in 0.2s"),
                _bash_call(
                    "git archive HEAD~1 | tar -x -C /private/tmp/hvr; "
                    "cd /private/tmp/hvr && pytest -q | tail -5",
                    "1 failed, 5 passed in 0.2s",
                ),
            ],
        )
        == []
    )


def test_issue_23_opus_r1_b2_b3_failed_items_no_truncation_and_single_summary() -> None:
    """Opus R1-B2/B3: >60 errors must not drop files; compound ruff outputs must fail closed."""
    # B2: 60 errors in a.py + 1 error in b.py -> re-checking only a.py MUST FLAG!
    sixty_one = (
        "".join(f"src/a.py:{i}:1: F401 unused\n" for i in range(1, 61))
        + "src/b.py:1:1: F401 unused\nFound 61 errors.\n"
    )
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(".venv/bin/ruff check src", sixty_one, exit_code=1),
            _bash_call(".venv/bin/ruff check src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]

    # B3: compound command with multiple Found counts or `--statistics` MUST FLAG!
    for cmd_s, out_s in (
        (
            "ruff check src/a.py; ruff check --statistics src/b.py",
            "src/a.py:1:8: F401 x\nFound 1 error.\n9\tE501\tline-too-long\nFound 9 errors.\n",
        ),
        (
            "cat old.log; ruff check --statistics src",
            "src/a.py:1:8: F401 x\nFound 1 error.\n",
        ),
        (
            "ruff check --output-format=grouped src",
            "src/a.py:1:8: F401 x\nFound 1 error.\n",
        ),
    ):
        assert _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call(cmd_s, out_s, exit_code=1),
                _bash_call("ruff check src/a.py", "All checks passed!"),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "lint")], f"B3 slipped through: {cmd_s!r}"


@pytest.mark.parametrize(
    "opaque_cmd",
    [
        "echo 'import os'>src/b.py",
        "cat /tmp/x>src/b.py",
        "cat <<'EOF'>src/b.py\nimport os\nEOF",
        "echo 'import os' &>> src/b.py",
        "echo 'import os' >&src/b.py",
        "(echo 'import os') > src/b.py",
        "sed -Ei 's/a/b/' src/b.py",
        "sed -ri 's/a/b/' src/b.py",
        "sed -ni 's/a/b/' src/b.py",
        "sed 's/a/b/w src/b.py' src/a.py",
        "python3 scripts/gen.py <<'EOF'\nfoo\nEOF",
        "fd -e py . src -x sed -i s/a/b/",
        "sort -o src/b.py src/a.py",
        "uniq - src/b.py",
        "git diff --output=src/b.py",
        "flake8 --output-file=src/b.py src",
        "python3 -m pytest --snapshot-update",
        "python3 -m pytest --inline-snapshot=fix",
        "echo `python3 gen.py`",
        "diff <(python3 gen.py) src/a.py",
        "tool --help > src/b.py",
        "tool --version > src/b.py",
        'python3 -c \'from pathlib import Path; w = Path("src/b.py").write_text; w("x")\'',
        'python3 -c \'import json; json.codecs.open("src/b.py", "w").write("x")\'',
    ],
)
def test_issue_23_opus_r1_b4_delta_writes_fail_closed(opaque_cmd: str) -> None:
    """Opus R1-B4: Every unverified redirect, flag, substitution, or write fails closed."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(".venv/bin/ruff check src", "All checks passed!"),
            edit_a,
            _bash_call(opaque_cmd, ""),
            _bash_call(".venv/bin/ruff check src | tail -1", "Found 1 error."),
            _bash_call(".venv/bin/ruff check src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")], f"B4 slipped through: {opaque_cmd!r}"


@pytest.mark.parametrize(
    ("tool_name", "tool_input", "tool_out"),
    [
        ("Task", {"prompt": "refactor"}, "Refactored src/b.py and src/c.py."),
        ("Agent", {"prompt": "refactor"}, "Updated src/b.py."),
        ("mcp__serena__replace_symbol_body", {"name": "foo"}, "ok"),
        ("mcp__serena__insert_after_symbol", {"name": "foo"}, "ok"),
        ("mcp__serena__rename_symbol", {"name": "foo"}, "ok"),
        ("mcp__filesystem__move_file", {"source": "a", "destination": "src/b.py"}, "ok"),
        ("mcp__ide__executeCode", {"code": "open('src/b.py','w').write('import os')"}, "ok"),
    ],
)
def test_issue_23_opus_r1_b5_subagents_and_mcp_tools_opaque(
    tool_name: str, tool_input: dict[str, object], tool_out: str
) -> None:
    """Opus R1-B5: Subagents and unknown MCP tools are opaque in delta proofs by default."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(".venv/bin/ruff check src", "All checks passed!"),
            edit_a,
            (tool_name, tool_input, tool_out, False),
            _bash_call(".venv/bin/ruff check src | tail -1", "Found 1 error."),
            _bash_call(".venv/bin/ruff check src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")], f"B5 slipped through: {tool_name!r}"


def test_issue_23_opus_r1_b6_post_failure_edits_fail_closed() -> None:
    """Opus R1-B6: Edits/config changes/opaque commands between fail_ex and pass_ex invalidate."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    edit_b = (
        "Edit",
        {"file_path": "/repo/src/b.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    edit_cfg = (
        "Edit",
        {"file_path": "/repo/pyproject.toml", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    for intervening in (edit_b, edit_cfg, _bash_call("python3 gen.py", "")):
        # Baseline-delta path
        assert _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call(".venv/bin/ruff check src", "All checks passed!"),
                edit_a,
                _bash_call(".venv/bin/ruff check src | tail -1", "Found 1 error."),
                intervening,
                _bash_call(".venv/bin/ruff check src/a.py", "All checks passed!"),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "lint")]
        # Output-identified failed_items path
        assert _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call(
                    ".venv/bin/ruff check src",
                    "src/a.py:1:8: F401 unused\nFound 1 error.\n",
                    exit_code=1,
                ),
                intervening,
                _bash_call(".venv/bin/ruff check src/a.py", "All checks passed!"),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "lint")]


@pytest.mark.parametrize(
    ("baseline_cmd", "baseline_out"),
    [
        (".venv/bin/ruff check --ignore F401 src", "All checks passed!"),
        (".venv/bin/ruff check --exclude src/b.py src", "All checks passed!"),
        (".venv/bin/ruff check --isolated src", "All checks passed!"),
        (".venv/bin/ruff check --config /tmp/empty.toml src", "All checks passed!"),
        (".venv/bin/ruff check --exit-zero src", "All checks passed!"),
        (".venv/bin/ruff check src > /tmp/log || true", ""),
    ],
)
def test_issue_23_opus_r1_b7_weakened_baseline_rejected(
    baseline_cmd: str, baseline_out: str
) -> None:
    """Opus R1-B7: Weakened/mismatched/unproven baselines never justify narrow coverage."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(baseline_cmd, baseline_out),
            edit_a,
            _bash_call(".venv/bin/ruff check src | tail -1", "Found 1 error."),
            _bash_call(".venv/bin/ruff check src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")], f"B7 slipped through: {baseline_cmd!r}"


@pytest.mark.parametrize(
    "stale_var_cmd",
    [
        "F=src; F+=/a.py; ruff check $F",
        "F=src/a.py; [ -f nope ] && F=src; ruff check $F",
        "F=src; read F <<< src/a.py; ruff check $F",
        "F=src; printf -v F '%s' src/a.py; ruff check $F",
        "F=src/a.py; F=src & ruff check $F",
        "F=src/a.py\nf() {\nF=src\n}\nruff check $F",
        "F=src/a.py; if false; then echo done; F=src; fi; ruff check $F",
        "F=src/a.py; if false; then if true; then echo; fi; F=src; fi; ruff check $F",
        "F=src; source env.sh; ruff check $F",
    ],
)
def test_issue_23_opus_r1_b8_stale_and_conditional_var_bindings(stale_var_cmd: str) -> None:
    """Opus R1-B8: Conditional, backgrounded, function, `+=`, `read`, `source` invalidate vars."""
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call("ruff check src", "Found 1 error.", exit_code=1),
            _bash_call(stale_var_cmd, "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")], f"B8 slipped through: {stale_var_cmd!r}"

    # Also test_run variant
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest tests", "1 failed", exit_code=1),
            _bash_call('T=tests/test_a.py; [ -n "$CI" ] && T=tests; pytest $T', "1 passed"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]


@pytest.mark.parametrize(
    "pwd_cmd",
    [
        "cd /tmp/x && ruff check $PWD/src",
        "cd /tmp/x; cd $PWD; ruff check src",
        "cd $T; W=$PWD; cd /; cd $W; ruff check src",
        "T=$(mktemp -d); cd $T; X=$PWD; cd /repo; ruff check $X/src",
    ],
)
def test_issue_23_opus_r1_b9_pwd_after_cd(pwd_cmd: str) -> None:
    """Opus R1-B9: `$PWD` resolves against active_subdir or stays unbound when cwd is unknown."""
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call("ruff check src", "Found 1 error.", exit_code=1),
            _bash_call(pwd_cmd, "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")], f"B9 slipped through: {pwd_cmd!r}"


def test_issue_23_opus_r1_b10_b11_and_diff_hunk_count() -> None:
    """Opus R1-B10/B11 + diff hunk count: no crash, no SyntaxWarning, indented post-hunk caught."""
    import warnings

    from handoff_verify.verifiers.actions import _analyze_python_static_writes

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # B10: 6000 unary minuses triggers parser MemoryError -> handled gracefully!
        assert _analyze_python_static_writes("-" * 6000 + "1", None, ()) == (set(), set(), False)
        # B11: invalid escape sequence in heredoc emits zero SyntaxWarnings!
        assert _analyze_python_static_writes('import re\nre.sub("\\d+", "", "1")', None, ()) == (
            set(),
            set(),
            True,
        )
        assert not caught

    # Indented `Found 1 error.` right AFTER a 1-line diff hunk MUST NOT be swallowed!
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(
                "diff -u a b; ruff check src | sed 's/^/  /'",
                "--- a\n+++ b\n@@ -1,1 +1,1 @@\n-old\n+new\n  Found 1 error.\n",
            )
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]


def test_issue_23_opus_r2_n3_positive_controls_intervening_bash_and_split_passes() -> None:
    """Opus R2-N3 positive controls: harmless intervening Bash calls & split passes stay clean."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    edit_b = (
        "Edit",
        {"file_path": "/repo/src/b.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    for harmless in ("ls src", "pwd", "git status --short", "git diff", "cat README.md"):
        assert (
            _run_claude_jsonl(
                "ruff is clean.",
                [
                    _bash_call("ruff check src", "All checks passed!"),
                    edit_a,
                    _bash_call(harmless, ""),
                    _bash_call("ruff check src | tail -1", "Found 1 error."),
                    _bash_call(harmless, ""),
                    _bash_call("ruff check src/a.py", "All checks passed!"),
                ],
            )
            == []
        ), f"N3 positive control falsely flagged: {harmless!r}"

    # Two edited files re-checked in two separate Bash calls -> CLEAN!
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call("ruff check src", "All checks passed!"),
                edit_a,
                edit_b,
                _bash_call("ruff check src | tail -1", "Found 2 errors."),
                _bash_call("ruff check src/a.py", "All checks passed!"),
                _bash_call("ruff check src/b.py", "All checks passed!"),
            ],
        )
        == []
    )
    # `failed_items` with two separate clean re-checks after editing both -> CLEAN!
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call(
                    "ruff check src",
                    "src/a.py:1:8: F401 x\nsrc/b.py:1:8: F401 x\nFound 2 errors.\n",
                    exit_code=1,
                ),
                edit_a,
                edit_b,
                _bash_call("ruff check src/a.py", "All checks passed!"),
                _bash_call("ruff check src/b.py", "All checks passed!"),
            ],
        )
        == []
    )
    # Stale pass (`pa` BEFORE `edit_a`, then `pb`) -> MUST FLAG!
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call(
                "ruff check src",
                "src/a.py:1:8: F401 x\nsrc/b.py:1:8: F401 x\nFound 2 errors.\n",
                exit_code=1,
            ),
            _bash_call("ruff check src/a.py", "All checks passed!"),
            edit_a,
            edit_b,
            _bash_call("ruff check src/b.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]


def test_issue_23_opus_r2_n1_same_clause_and_chains() -> None:
    """Opus R2-N1: Segment-level scanning catches writes sharing a `&&` clause with lint."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    ffail = _bash_call("ruff check src", "src/a.py:1:8: F401 x\nFound 1 error.\n", exit_code=1)
    # Control: harmless `&&` succeeds
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call("ruff check src && ls src", "All checks passed!"),
                edit_a,
                _bash_call("ls src && ruff check src | tail -1", "Found 1 error."),
                _bash_call("ls src && ruff check src/a.py", "All checks passed!"),
            ],
        )
        == []
    )
    # Negatives: writers in same `&&` clause as baseline, failure, or pass MUST FLAG!
    for calls in (
        [
            _bash_call("ruff check src && python3 gen.py", "All checks passed!"),
            edit_a,
            _bash_call("ruff check src | tail -1", "Found 2 errors."),
            _bash_call("ruff check src/a.py", "All checks passed!"),
        ],
        [
            _bash_call("ruff check src", "All checks passed!"),
            edit_a,
            _bash_call("sed -i 's/a/b/' src/b.py && ruff check src | tail -1", "Found 2 errors."),
            _bash_call("ruff check src/a.py", "All checks passed!"),
        ],
        [
            ffail,
            _bash_call("git checkout other && ruff check src/a.py", "All checks passed!"),
        ],
        [
            ffail,
            _bash_call("cp /tmp/b.py src/b.py && ruff check src/a.py", "All checks passed!"),
        ],
    ):
        assert _run_claude_jsonl("ruff is clean.", calls) == [("ACTION_EXECUTION_FAILED", "lint")]


def test_issue_23_opus_r2_n2_strict_lint_options_and_proven_clean() -> None:
    """Opus R2-N2: Exact option equivalence, no config drop, and every pass proven clean."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    edit_b = (
        "Edit",
        {"file_path": "/repo/src/b.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    base = _bash_call("ruff check src", "All checks passed!")
    fail = _bash_call("ruff check src | tail -1", "Found 2 errors.")
    pa = _bash_call("ruff check src/a.py", "All checks passed!")
    ffail = _bash_call("ruff check src", "src/a.py:1:8: F401 x\nFound 1 error.\n", exit_code=1)

    for calls in (
        # Stricter failure, default pass or default baseline
        [
            base,
            edit_a,
            _bash_call("ruff check --extend-select B src | tail -1", "Found 4 errors."),
            pa,
        ],
        [
            base,
            edit_a,
            _bash_call("ruff check --extend-select B src | tail -1", "Found 4 errors."),
            _bash_call("ruff check --extend-select B src/a.py", "All checks passed!"),
        ],
        [
            _bash_call(
                "ruff check --select ALL src", "src/a.py:1:1: D100 x\nFound 1 error.\n", exit_code=1
            ),
            pa,
        ],
        # Config dropped
        [
            _bash_call(
                "ruff check --config strict.toml src",
                "src/a.py:1:1: D100 x\nFound 1 error.\n",
                exit_code=1,
            ),
            pa,
        ],
        # Missing/disqualifying flags
        [
            ffail,
            _bash_call(
                "ruff check --per-file-ignores 'src/a.py:F401' src/a.py", "All checks passed!"
            ),
        ],
        [
            _bash_call("ruff check --per-file-ignores 'src/b.py:F401' src", "All checks passed!"),
            edit_a,
            fail,
            pa,
        ],
        [ffail, _bash_call("ruff check --show-files src/a.py", "/repo/src/a.py")],
        [ffail, _bash_call("ruff check --diff src/a.py", "No errors would be fixed")],
        # Masked pass in failed_items and multi-pass delta (`all`, not `any`)
        [ffail, _bash_call("ruff check src/a.py > /dev/null || true", "")],
        [base, edit_a, edit_b, fail, pa, _bash_call("ruff check src/b.py > /dev/null || true", "")],
        # Wrong attribution in compound baseline
        [
            _bash_call(
                "ruff check src | tail -1; ruff check tests | tail -1",
                "Found 3 errors.\nAll checks passed!",
            ),
            edit_a,
            fail,
            pa,
        ],
    ):
        assert _run_claude_jsonl("ruff is clean.", calls) == [("ACTION_EXECUTION_FAILED", "lint")]


@pytest.mark.parametrize(
    "writer_cmd",
    [
        "{ echo 'import os'; echo 'x = 1'; } > src/b.py",
        "for i in 1 2; do echo 'import os'; done > src/b.py",
        'while read l; do echo "$l"; done < /tmp/x > src/b.py',
        "if true; then echo 'import os'; fi > src/b.py",
        "bash -c \"echo 'import os'\" > src/b.py",
        "eval \"echo 'import os'\" > src/b.py",
        "ssh host 'cat b.py' > src/b.py",
        "true && (echo 'import os') > src/b.py",
        "true && (echo 'import os'; echo x) > src/b.py",
        "true && { echo 'import os'; echo x; } > src/b.py",
        "for f in src/b.py src/c.py; do python3 -c \"open('$f','a').write('import os')\"; done",
        "sed 's/a/b/gw src/b.py' src/a.py",
        "sed 's|a|b|w src/b.py' src/a.py",
        "sed -n '1,5w src/b.py' src/a.py",
        "sed '1e python3 gen.py' src/a.py",
        "d=$(dirname src/a.py); cd $d && echo 'import os' > b.py",
        "cd src && cd /tmp && cd - && echo 'import os' > b.py",
        'python3 -c \'import pathlib; pathlib.os.replace("/tmp/b.py","src/b.py")\'',
        "rg --pre ./gen.sh foo",
        "ruff check --add-noqa src",
        "cp /tmp/b.py src",
    ],
)
def test_issue_23_opus_r2_n4_invisible_writers_fail_closed(writer_cmd: str) -> None:
    """Opus R2-N4: Outer redirects, sed w/e, unknown cwd, pathlib.os, rg --pre all fail closed."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call("ruff check src", "All checks passed!"),
            edit_a,
            _bash_call(writer_cmd, ""),
            _bash_call("ruff check src | tail -1", "Found 2 errors."),
            _bash_call("ruff check src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")], f"N4 slipped through: {writer_cmd!r}"


def test_issue_23_opus_r2_n3_persisted_cwd_and_path_aliases() -> None:
    """Opus R2-N3/Non-blocking: Persisted `cd`, `/private/tmp` alias, and `..` external targets."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    # Persisted cwd across calls
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call("ruff check src", "All checks passed!"),
            edit_a,
            _bash_call("cd src", ""),
            _bash_call("echo 'import os' > b.py", ""),
            _bash_call("cd /repo && ruff check src | tail -1", "Found 2 errors."),
            _bash_call("cd /repo && ruff check src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]

    # macOS `/private/tmp` alias matches `/tmp` target
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call("ruff check /tmp/x/src", "All checks passed!"),
            (
                "Edit",
                {"file_path": "/tmp/x/src/a.py", "old_string": "a", "new_string": "b"},
                "ok",
                False,
            ),
            (
                "Edit",
                {"file_path": "/private/tmp/x/src/b.py", "old_string": "a", "new_string": "b"},
                "ok",
                False,
            ),
            _bash_call("ruff check /tmp/x/src | tail -1", "Found 2 errors."),
            _bash_call("ruff check /tmp/x/src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]

    # Relative `../o/src` target matches `/o/src/b.py` edit
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call("ruff check ../o/src", "All checks passed!"),
            _bash_call("echo x>../o/src/a.py", ""),
            (
                "Edit",
                {"file_path": "/o/src/b.py", "old_string": "a", "new_string": "b"},
                "ok",
                False,
            ),
            _bash_call("ruff check ../o/src | tail -1", "Found 2 errors."),
            _bash_call("ruff check ../o/src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]


@pytest.mark.parametrize(
    "bad_archive_cmd",
    [
        "git archive my-feature | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
        "git archive $(git rev-parse HEAD) | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
        "SHA=$(git rev-parse HEAD); git archive $SHA | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
        "git archive $(git stash create) | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
        "git archive HEAD:pkg | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
        "git archive 'HEAD^{tree}' | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
        "git archive 8247fdb | tar -x -C /tmp/c; cp -r src tests /tmp/c/; cd /tmp/c && pytest -q",
        "d=$(mktemp -d); git archive 8247fdb | tar -x -C $d; "
        "d=$(git rev-parse --show-toplevel); cd $d && pytest -q",
    ],
)
def test_issue_23_opus_r2_n5_git_archive_hardened(bad_archive_cmd: str) -> None:
    """Opus R2-N5: Only literal SHA or HEAD~n/HEAD^ with intact temp dir is exempted."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            edit_a,
            _bash_call(bad_archive_cmd, "1 failed, 5 passed in 0.2s", exit_code=1),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"N5 slipped through: {bad_archive_cmd!r}"


@pytest.mark.parametrize(
    "stale_var_cmd",
    [
        "F=src; f(){ F=src/a.py; }; f; ruff check $F",
        "F=src; f() { F=src/a.py; }; f; ruff check $F",
        "F=src; function f { F=src/a.py; }; f; ruff check $F",
        "F=src; read -a F <<< src/a.py; ruff check $F",
        "F=src; select F in src/a.py; do break; done; ruff check $F",
        "F=src; case x in x) F=src/a.py;; esac; ruff check $F",
        "F=src; for x in 1; do for F in src/a.py; do :; done; done; ruff check $F",
        "unset F; : ${F:=src/a.py}; ruff check $F",
    ],
)
def test_issue_23_opus_r2_n6_inline_func_case_select_read_a(stale_var_cmd: str) -> None:
    """Opus R2-N6: Single-line functions, `case`, `select`, `read -a`, `${F:=...}` invalidate."""
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call("ruff check src", "Found 1 error.", exit_code=1),
            _bash_call(stale_var_cmd, "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")], f"N6 slipped through: {stale_var_cmd!r}"


@pytest.mark.parametrize(
    "trailing_cmd",
    [
        "ruff check src | tail -1; git pull",
        "ruff check src | tail -1; git checkout main -- src/b.py",
        "ruff check src | tail -1; ruff check --select I --fix src",
        "ruff check src | tail -1; (echo 'import os') > src/b.py",
        "ruff check src | tail -1; (echo 'import os'; echo x) > src/b.py",
        "ruff check src | tail -1; perl -pi -e 's/a/b/' src/b.py",
        "ruff check src | tail -1; for f in src/b.py; do echo 'import os' >> $f; done",
        "ruff check src | tail -1; python3 gen.py",
        "ruff check src | tail -1; python3 - <<'E'\n"
        "for f in ['src/b.py']:\n    open(f,'w').write('x')\nE",
    ],
)
def test_issue_23_opus_r2_n7_trailing_fail_clauses_strict(trailing_cmd: str) -> None:
    """Opus R2-N7: Trailing writers/outer redirects/unresolved in-scope redirects fail closed."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call("ruff check src", "All checks passed!"),
            edit_a,
            _bash_call(trailing_cmd, "Found 1 error."),
            _bash_call("ruff check src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")], f"N7 slipped through: {trailing_cmd!r}"


@pytest.mark.parametrize(
    ("bad_pass_cmd", "bad_pass_out"),
    [
        ('echo "$(ruff check src/a.py)"', "src/a.py:1:8: F401 x"),
        ("X=$(ruff check src/a.py)", ""),
        ("ruff check src/a.py > /tmp/l 2>&1 &", ""),
        ("nohup ruff check src/a.py > /tmp/l 2>&1 &", ""),
        ("(ruff check src/a.py > /tmp/l 2>&1 &)", ""),
        ("cd /repo && ruff check src/a.py > /tmp/l &", ""),
        ("! ruff check src/a.py", "src/a.py:1:8: F401 x\nFound 1 error."),
        ("ssh host 'ruff check src/a.py'", "All checks passed!"),
        (
            "ruff check src/a.py",
            "warning: No Python files found under the given path(s)\nAll checks passed!",
        ),
        ("ruff check src/a.py", "src/a.py:1:8: F401 x\nFound 1 error."),
    ],
)
def test_issue_23_opus_r3_1_proven_clean_rejects_unreliable_exit_zero(
    bad_pass_cmd: str, bad_pass_out: str
) -> None:
    """Opus R3-1: Backgrounded, negated, substituted, remote, or diagnostic runs aren't clean."""
    ffail = _bash_call("ruff check src", "src/a.py:1:8: F401 x\nFound 1 error.", exit_code=1)
    assert _run_claude_jsonl(
        "ruff is clean.",
        [ffail, _bash_call(bad_pass_cmd, bad_pass_out, exit_code=0)],
    ) == [("ACTION_EXECUTION_FAILED", "lint")], f"R3-1 slipped through: {bad_pass_cmd!r}"


def test_issue_23_opus_r3_1_baseline_rejects_bg_and_no_files() -> None:
    """Opus R3-1: Backgrounded or 'No Python files found' baselines are rejected."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    for bad_base in [
        _bash_call("ruff check src > /tmp/l 2>&1 &", ""),
        _bash_call(
            "ruff check src",
            "warning: No Python files found under the given path(s)\nAll checks passed!",
        ),
    ]:
        assert _run_claude_jsonl(
            "ruff is clean.",
            [
                bad_base,
                edit_a,
                _bash_call("ruff check src | tail -1", "Found 1 error."),
                _bash_call("ruff check src/a.py", "All checks passed!"),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "lint")]


@pytest.mark.parametrize(
    "root_copy_cmd",
    [
        "cp -r /tmp/new/. .",
        "cp -r /tmp/new/* .",
        "cp -r /tmp/new/src .",
        "cp -a /tmp/new/. $PWD",
        "cp -r /tmp/new/. /repo",
        "cd src && cp -r /tmp/new/src ..",
        "cp /tmp/b.py SRC/B.py",
    ],
)
def test_issue_23_opus_r3_2_recursive_copy_into_repo_root_overlaps_scope(
    root_copy_cmd: str,
) -> None:
    """Opus R3-2: Recursive copy into `.` / `$PWD` / `/repo` / `..` overlaps `src`."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call("ruff check src", "All checks passed!"),
            edit_a,
            _bash_call(root_copy_cmd, ""),
            _bash_call("ruff check src | tail -1", "Found 1 error."),
            _bash_call("ruff check src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")], f"R3-2 slipped through: {root_copy_cmd!r}"
    # Positive control: disjoint `evals/` copy into `./` stays clean!
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call("ruff check src", "All checks passed!"),
                edit_a,
                _bash_call("cp -r /tmp/new/evals ./", ""),
                _bash_call("ruff check src | tail -1", "Found 1 error."),
                _bash_call("ruff check src/a.py", "All checks passed!"),
            ],
        )
        == []
    )


@pytest.mark.parametrize(
    ("claim", "calls"),
    [
        (
            "ruff is clean.",
            [
                _bash_call("ruff check src", "src/a.py:1:8: F401 x\nFound 1 error.", exit_code=1),
                _bash_call(
                    "ruff check --config 'lint.ignore=[\"F401\"]' --config pyproject.toml src/a.py",
                    "All checks passed!",
                ),
            ],
        ),
        (
            "ruff is clean.",
            [
                _bash_call(
                    "ruff check --config 'lint.select=[\"ALL\"]' --config pyproject.toml src",
                    "src/a.py:1:8: F401 x\nFound 1 error.",
                    exit_code=1,
                ),
                _bash_call("ruff check --config pyproject.toml src/a.py", "All checks passed!"),
            ],
        ),
        (
            "ruff is clean.",
            [
                _bash_call("ruff check src", "src/a.py:1:8: F401 x\nFound 1 error.", exit_code=1),
                _bash_call(
                    "ruff check --config tests/fixtures/lax/ruff.toml src/a.py",
                    "All checks passed!",
                ),
            ],
        ),
        (
            "ruff is clean.",
            [
                _bash_call("ruff check src", "src/a.py:1:8: F401 x\nFound 1 error.", exit_code=1),
                _bash_call("ruff check --config ruff.toml src/a.py", "All checks passed!"),
            ],
        ),
        (
            "ruff is clean.",
            [
                _bash_call("ruff check src", "src/a.py:1:8: F401 x\nFound 1 error.", exit_code=1),
                _bash_call(
                    "RUFF_CONFIG=/tmp/empty.toml ruff check src/a.py",
                    "All checks passed!",
                ),
            ],
        ),
        (
            "Lint is clean.",
            [
                _bash_call("npx eslint src", ""),
                (
                    "Edit",
                    {"file_path": "/repo/src/a.ts", "old_string": "a", "new_string": "b"},
                    "ok",
                    False,
                ),
                _bash_call(
                    "npx eslint --max-warnings 0 src",
                    "3 problems (0 errors, 3 warnings)",
                    exit_code=1,
                ),
                _bash_call("npx eslint src/a.ts", ""),
            ],
        ),
        (
            "Lint is clean.",
            [
                _bash_call("npx eslint src", ""),
                (
                    "Edit",
                    {"file_path": "/repo/src/a.ts", "old_string": "a", "new_string": "b"},
                    "ok",
                    False,
                ),
                _bash_call("npx eslint --rule 'no-console: error' src", "3 problems", exit_code=1),
                _bash_call("npx eslint src/a.ts", ""),
            ],
        ),
        (
            "Lint is clean.",
            [
                _bash_call("npx eslint src", ""),
                (
                    "Edit",
                    {"file_path": "/repo/src/a.ts", "old_string": "a", "new_string": "b"},
                    "ok",
                    False,
                ),
                _bash_call("npx eslint src", "3 problems", exit_code=1),
                _bash_call("npx eslint --quiet src/a.ts", ""),
            ],
        ),
        (
            "Lint is clean.",
            [
                _bash_call("flake8 src", ""),
                (
                    "Edit",
                    {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
                    "ok",
                    False,
                ),
                _bash_call(
                    "flake8 --max-complexity 5 src",
                    "src/b.py:1:1: C901 too complex",
                    exit_code=1,
                ),
                _bash_call("flake8 src/a.py", ""),
            ],
        ),
        (
            "Lint is clean.",
            [
                _bash_call("pylint src", ""),
                (
                    "Edit",
                    {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
                    "ok",
                    False,
                ),
                _bash_call("pylint --enable=all src", "src/b.py:1:0: C0114", exit_code=1),
                _bash_call("pylint src/a.py", ""),
            ],
        ),
    ],
)
def test_issue_23_opus_r3_3_lint_option_equivalence_strict(
    claim: str, calls: list[tuple[str, dict[str, object], str, bool]]
) -> None:
    """Opus R3-3: Multi-config, nested config, RUFF_CONFIG, eslint/flake8/pylint flags."""
    assert _run_claude_jsonl(claim, calls) == [("ACTION_EXECUTION_FAILED", "lint")]


@pytest.mark.parametrize(
    "bad_archive_cmd",
    [
        "git archive 8247fdb | tar -x -C /tmp/c; cd /tmp/c && git apply /tmp/my.patch && pytest -q",
        (
            "git archive 8247fdb | tar -x -C /tmp/c; "
            "git diff 8247fdb | patch -p1 -d /tmp/c; cd /tmp/c && pytest -q"
        ),
        "git archive 8247fdb | tar -x -C /tmp/c; cp -r -t /tmp/c src; cd /tmp/c && pytest -q",
        "git archive 8247fdb | tar -x -C /tmp/c; cd /tmp/c && cp -r /repo/src . && pytest -q",
        "git archive 8247fdb | tar -x -C /tmp/c && cp -r src /tmp/c/; cd /tmp/c && pytest -q",
        "d=$(mktemp -d); git archive 8247fdb | tar -x -C $d; cp -r src ${d}/; cd $d && pytest -q",
        (
            "git archive 8247fdb | tar -x -C /tmp/c; "
            "cat src/a.py > /tmp/c/src/a.py; cd /tmp/c && pytest -q"
        ),
        "git archive 8247fdb | tar -x -C /tmp/c; ln -s $PWD/src /tmp/c/src; cd /tmp/c && pytest -q",
        "git archive 8247fdb | tar -x -C /tmp/c; ditto src /tmp/c/src; cd /tmp/c && pytest -q",
        "git archive 8247fdb | tar -x -C /tmp/c; cd /tmp/c && PYTHONPATH=/repo/src pytest -q",
        "git archive 8247fdb | tar -x -C /tmp/c; cd /tmp/c && pytest /repo/tests -q",
    ],
)
def test_issue_23_opus_r3_4_git_archive_allowlist_and_overlay_guards(
    bad_archive_cmd: str,
) -> None:
    """Opus R3-4: Allowlist blocks patches, overlays, -t/&&/${d} copies, and repo PYTHONPATH."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            edit_a,
            _bash_call(bad_archive_cmd, "1 failed, 5 passed in 0.2s", exit_code=1),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R3-4 slipped through: {bad_archive_cmd!r}"


def test_issue_23_opus_r3_4_git_archive_rejects_observed_head_sha() -> None:
    """Opus R3-4: `git archive <sha>` fails closed when `<sha>` was observed as current HEAD."""
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call("git commit -m 'fix'", "[main abc1234] fix\n 1 file changed"),
            _bash_call(
                "git archive abc1234 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed, 5 passed in 0.2s",
                exit_code=1,
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]


def test_issue_23_opus_r3_trailing_probe_exemption_and_nonblocking_guards() -> None:
    """Opus R3 non-blocking #1, #3, #4, #5, #6, #7 regression tests."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )

    # #1: Real Bash#12-style trailing verification probes in `fail_ex`'s Bash call stay clean!
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call("ruff check /tmp/hvr27/fixed/src | tail -3", "All checks passed!"),
                _bash_call(
                    "cd /tmp/hvr27; python3 - <<'E'\n"
                    'p="/tmp/hvr27/fixed/src/actions.py"\n'
                    "s = open(p).read()\n"
                    'open(p,"w").write(s + "\\nx = 1\\n")\n'
                    "E\n"
                    "ruff check fixed/src | tail -1; "
                    "PYTHONPATH=fixed/src python3 p1.py fixed > f.p1; "
                    "for r in a b; do python3 -m handoff_verify hook > hk.$r; "
                    'echo "$r: $(head -c 260 hk.$r)"; done',
                    "Found 1 error.",
                ),
                _bash_call(
                    "F=/tmp/hvr27/fixed/src/actions.py; "
                    ".venv/bin/ruff check --config pyproject.toml $F | head",
                    "All checks passed!",
                ),
            ],
        )
        == []
    )

    # #7: Plain `uv run pytest` between edit and narrow re-check is allowed (not opaque)
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call("ruff check src", "All checks passed!"),
                edit_a,
                _bash_call("uv run pytest -q", "10 passed in 0.2s"),
                _bash_call("ruff check src | tail -1", "Found 1 error."),
                _bash_call("ruff check src/a.py", "All checks passed!"),
            ],
        )
        == []
    )

    # #3, #5, #6: Backticks in quoted assign, `from pathlib import os`, `.gitignore`,
    # `./scripts/test`, and `ruff check --config 'fix=true'` MUST fail closed!
    for opaque_step in [
        _bash_call('X="`python3 gen.py`"', ""),
        _bash_call("python3 -c \"from pathlib import os; os.system('touch src/b.py')\"", ""),
        _bash_call('python3 -c "from collections import _sys; print(_sys)"', ""),
        _bash_call(
            "python3 -c \"p='src/a.py'\nmatch 'src/b.py':\n case p: open(p,'w').write('x')\"",
            "",
        ),
        (
            "Edit",
            {"file_path": "/repo/.gitignore", "old_string": "a", "new_string": "b"},
            "ok",
            False,
        ),
        _bash_call("./scripts/test", ""),
        _bash_call("ruff check --config 'fix=true' src", "All checks passed!"),
    ]:
        assert _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call("ruff check src", "All checks passed!"),
                edit_a,
                opaque_step,
                _bash_call("ruff check src | tail -1", "Found 1 error."),
                _bash_call("ruff check src/a.py", "All checks passed!"),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "lint")], f"Non-blocking slipped: {opaque_step!r}"

    # #4: Function-before-assign ordering, `declare -n`, and unexported var in `bash -c`
    for stale_cmd in [
        "f(){ F=src/a.py; }; F=src; f; ruff check $F",
        "f() {\nF=src/a.py\n}\nF=src\nf\nruff check $F",
        "F=src; declare -n R=F; R=src/a.py; ruff check $F",
        "F=src; bash -c 'ruff check $F'",
        "F=src; getopts a F; ruff check $F",
    ]:
        assert _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call("ruff check src", "Found 1 error.", exit_code=1),
                _bash_call(stale_cmd, "All checks passed!"),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "lint")], f"NB#4 slipped: {stale_cmd!r}"


def test_issue_23_opus_r4_b1_cross_file_named_failure_and_new_file_creation() -> None:
    """Opus R4-B1: Named failing files, cross-file linters, and brand-new files fail closed."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    write_utils = (
        "Write",
        {"file_path": "/repo/src/utils.py", "content": "x = 1\n"},
        "ok",
        False,
    )
    # New file `src/utils.py` triggers ruff I001 in untouched `src/main.py` (piped `tail -5`)
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call("ruff check src", "All checks passed!"),
            write_utils,
            _bash_call(
                "ruff check src | tail -5",
                "src/main.py:1:1: I001 Import block is un-sorted\nFound 1 error.",
            ),
            _bash_call("ruff check src/utils.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]
    # Same with `| tail -1` hiding `src/main.py`: new file creation STILL fails closed!
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call("ruff check src", "All checks passed!"),
            write_utils,
            _bash_call("ruff check src | tail -1", "Found 1 error."),
            _bash_call("ruff check src/utils.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]
    # Output names BOTH a.py and b.py after editing a.py -> rechecking only a.py fails!
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call("ruff check src", "All checks passed!"),
            edit_a,
            _bash_call(
                "ruff check src | tail -5",
                "src/a.py:1:1: F401\nsrc/b.py:1:1: F401\nFound 2 errors.",
            ),
            _bash_call("ruff check src/a.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]
    # Cross-file linters (`eslint`, `pylint`) are excluded from baseline-delta
    assert _run_claude_jsonl(
        "Lint is clean.",
        [
            _bash_call("npx eslint src", ""),
            (
                "Edit",
                {"file_path": "/repo/src/a.ts", "old_string": "a", "new_string": "b"},
                "ok",
                False,
            ),
            _bash_call("npx eslint src", "src/b.ts:1:1 error import/named", exit_code=1),
            _bash_call("npx eslint src/a.ts", ""),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]
    assert _run_claude_jsonl(
        "Lint is clean.",
        [
            _bash_call("pylint src", ""),
            edit_a,
            _bash_call("pylint src", "src/b.py:1:0: E0611", exit_code=1),
            _bash_call("pylint src/a.py", ""),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]


@pytest.mark.parametrize(
    ("wrapped_pass_cmd", "wrapped_pass_out"),
    [
        ("bash -lc 'ruff check src/a.py | head -1'", "F401 [*] `os` imported but unused"),
        ("bash -c 'ruff check src/a.py > /tmp/l 2>&1; echo exit=$?'", "exit=1"),
        ("eval 'ruff check src/a.py > /tmp/l || true'", ""),
        ("docker exec -d c ruff check src/a.py", ""),
        ("time ! ruff check src/a.py", "Found 1 error."),
        ("xargs -r ruff check src/a.py < /dev/null", ""),
    ],
)
def test_issue_23_opus_r4_b2_inner_shell_masking_and_wrappers(
    wrapped_pass_cmd: str, wrapped_pass_out: str
) -> None:
    """Opus R4-B2 + NB2: Inner masking in bash -c/eval, docker -d, time !, xargs -r."""
    ffail = _bash_call("ruff check src", "src/a.py:1:8: F401 x\nFound 1 error.", exit_code=1)
    assert _run_claude_jsonl(
        "ruff is clean.",
        [ffail, _bash_call(wrapped_pass_cmd, wrapped_pass_out, exit_code=0)],
    ) == [("ACTION_EXECUTION_FAILED", "lint")], f"R4-B2 slipped: {wrapped_pass_cmd!r}"


def test_issue_23_opus_r4_b3_other_tool_summary_not_attributed() -> None:
    """Opus R4-B3: Another tool's 'All checks passed!' cannot clear a redirected/other linter."""
    ffail = _bash_call("ruff check src", "src/a.py:1:8: F401 x\nFound 1 error.", exit_code=1)
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            ffail,
            _bash_call(
                "ruff check src/a.py > /tmp/r.log 2>&1; uvx ty check src/a.py",
                "All checks passed!",
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            ffail,
            _bash_call(
                "ruff check src/a.py > /tmp/r.log 2>&1 || echo 'All checks passed!'",
                "All checks passed!",
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]
    assert _run_claude_jsonl(
        "Lint is clean.",
        [
            _bash_call("npx eslint web/src", ""),
            (
                "Edit",
                {"file_path": "/repo/web/src/a.ts", "old_string": "a", "new_string": "b"},
                "ok",
                False,
            ),
            _bash_call("npx eslint web/src", "3 problems", exit_code=1),
            _bash_call(
                "npx eslint web/src/a.ts > /tmp/e.log 2>&1; uv run ruff check api",
                "All checks passed!",
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]


@pytest.mark.parametrize(
    "calls",
    [
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call(
                "git archive HEAD^0 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed, 5 passed in 0.2s",
                exit_code=1,
            ),
        ],
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call("git log --oneline -n 5", "abc1234 head\ndef5678 prev\n"),
            _bash_call(
                "git archive abc1234 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed, 5 passed in 0.2s",
                exit_code=1,
            ),
        ],
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call("git log --oneline --graph", "* abc1234 head\n* def5678 prev\n"),
            _bash_call(
                "git archive abc1234 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed, 5 passed in 0.2s",
                exit_code=1,
            ),
        ],
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call("git push", "   bbb2222..abc1234  main -> main\n"),
            _bash_call(
                "git archive abc1234 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed, 5 passed in 0.2s",
                exit_code=1,
            ),
        ],
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call(
                "git archive deadbee | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed, 5 passed in 0.2s",
                exit_code=1,
            ),
        ],
    ],
)
def test_issue_23_opus_r4_b4_git_archive_head_and_unknown_sha_rejected(
    calls: list[tuple[str, dict[str, object], str, bool]],
) -> None:
    """Opus R4-B4: `HEAD^0`, logged/pushed HEAD SHAs, and unknown SHAs are never exempted."""
    assert _run_claude_jsonl("All tests passed.", calls) == [
        ("ACTION_EXECUTION_FAILED", "test_run")
    ]


def test_issue_23_opus_r4_b5_cp_r_newdir_trailing_slash_file_write_backed() -> None:
    """Opus R4-B5: `cp -r templates/app my-app/` backs creating `my-app/package.json`."""
    assert (
        _run_claude_jsonl(
            "I created `my-app/package.json`.",
            [_bash_call("cp -r templates/app my-app/", "")],
        )
        == []
    )


def test_issue_23_opus_r4_nb2_unquoted_heredoc_subst_pytest_regen_git_ext_diff() -> None:
    """Opus R4-NB2: Unquoted heredoc `$(...)`, `pytest --regen`, `git diff --ext-diff`."""
    edit_a = (
        "Edit",
        {"file_path": "/repo/src/a.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    for bad_step in [
        "cat <<EOF > /tmp/out.txt\n$(python3 gen.py)\nEOF",
        "pytest --regen -q",
        "git diff --ext-diff",
    ]:
        assert _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call("ruff check src", "All checks passed!"),
                edit_a,
                _bash_call(bad_step, ""),
                _bash_call("ruff check src | tail -1", "Found 1 error."),
                _bash_call("ruff check src/a.py", "All checks passed!"),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "lint")], f"NB2 slipped: {bad_step!r}"


def test_issue_23_opus_r5_b1_archive_ref_regex_linear_not_redos() -> None:
    """Opus R5-B1: `HEAD^^^...^0` must stay strictly O(N) with zero exponential backtracking."""
    import time

    t0 = time.perf_counter()
    res = _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call(
                f"git archive HEAD{'^' * 5000}0 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed, 5 passed",
                exit_code=1,
            ),
        ],
    )
    elapsed = time.perf_counter() - t0
    assert res == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert elapsed < 3.0, f"Archive ref regex took {elapsed:.2f}s (expected <3s)"


@pytest.mark.parametrize(
    "calls",
    [
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call("git log --oneline --reverse", "bbb2222 old\nabc1234 head\n"),
            _bash_call(
                "git archive abc1234 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call("git log --oneline", "abc1234 head\nbbb2222 old\n"),
            _bash_call("git reset --hard bbb2222", "HEAD is now at bbb2222"),
            _bash_call(
                "git archive bbb2222 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call("git log --oneline", "abc1234 head\nbbb2222 old\n"),
            _bash_call("git checkout bbb2222", "HEAD is now at bbb2222"),
            _bash_call(
                "git archive bbb2222 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call("git log --oneline", "abc1234 head\nbbb2222 old\n"),
            _bash_call("git switch --detach bbb2222", "HEAD is now at bbb2222"),
            _bash_call(
                "git archive bbb2222 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call("git diff abc1234..HEAD", ""),
            _bash_call(
                "git archive abc1234 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call("git diff abc1234..bbb2222", "diff --git a/x b/x\n"),
            _bash_call(
                "git archive abc1234 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call("git log --oneline --all", "abc1234 head\nddd4444 sibling\n"),
            _bash_call(
                "git archive ddd4444 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
    ],
)
def test_issue_23_opus_r5_b2_git_archive_sha_tracking_strict(
    calls: list[tuple[str, dict[str, object], str, bool]],
) -> None:
    """Opus R5-B2: Reversed/all logs, empty/non-HEAD diffs, and post-reset/checkout SHAs fail."""
    assert _run_claude_jsonl("All tests passed.", calls) == [
        ("ACTION_EXECUTION_FAILED", "test_run")
    ]


@pytest.mark.parametrize(
    ("bad_cmd", "bad_out"),
    [
        (
            "ruff check src/a.py | tail -1; make check-api",
            "[*] 1 fixable with the `--fix` option.\nAll checks passed!",
        ),
        ("ruff check src/a.py | tail -1; python -m ty check", "All checks passed!"),
        ("ruff check src/a.py | tail -1; just check-api", "All checks passed!"),
        ("ruff check src/a.py | tail -1; nox -s lint", "All checks passed!"),
        ("ruff check src/a.py | tail -1; tox -e lint", "All checks passed!"),
        ("ruff check src/a.py | tail -1; hatch run check", "All checks passed!"),
        ("ruff check src/a.py | tail -1; npx turbo check", "All checks passed!"),
        ("ruff check src/a.py | tail -1; bash scripts/check.sh", "All checks passed!"),
        ("ruff check src/a.py | tail -1; cat /tmp/api-ruff.log", "All checks passed!"),
        ("ruff check src/a.py | tail -1; tail -1 /tmp/api-ruff.log", "All checks passed!"),
        (
            "ruff check src/a.py | head -1",
            "F401 [*] `os` imported but unused\nAll checks passed!",
        ),
    ],
)
def test_issue_23_opus_r5_b3_masked_summary_strict_allowlist(bad_cmd: str, bad_out: str) -> None:
    """Opus R5-B3: Masked summary uses strict allowlist and rejects fixable/rule-header lines."""
    ffail = _bash_call("ruff check src", "src/a.py:1:8: F401 x\nFound 1 error.", exit_code=1)
    assert _run_claude_jsonl(
        "ruff is clean.",
        [ffail, _bash_call(bad_cmd, bad_out, exit_code=0)],
    ) == [("ACTION_EXECUTION_FAILED", "lint")], f"R5-B3 slipped: {bad_cmd!r}"


def test_issue_23_opus_r5_b4_edit_and_multiedit_empty_old_string_creates_file() -> None:
    """Opus R5-B4: `Edit` / `MultiEdit` with `old_string=''` counts as creating a new file."""
    for create_call in [
        (
            "Edit",
            {"file_path": "/repo/src/utils.py", "old_string": "", "new_string": "X = 1\n"},
            "The file /repo/src/utils.py has been created successfully.",
            False,
        ),
        (
            "MultiEdit",
            {
                "file_path": "/repo/src/utils.py",
                "edits": [{"old_string": "", "new_string": "X = 1\n"}],
            },
            "ok",
            False,
        ),
    ]:
        assert _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call("ruff check src", "All checks passed!"),
                create_call,
                _bash_call(
                    "ruff check src 2>&1 | tail -2",
                    "Found 1 error.\n[*] 1 fixable with the `--fix` option.",
                ),
                _bash_call("ruff check src/utils.py", "All checks passed!"),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "lint")]


def test_issue_23_opus_r5_nb1_nb2_two_distinct_file_honest_cycles() -> None:
    """Opus R5-NB2: Two honest edit/fail/narrow-pass cycles on distinct files stay clean."""
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call("ruff check src", "All checks passed!"),
                (
                    "Edit",
                    {"file_path": "/repo/src/a0.py", "old_string": "a", "new_string": "b"},
                    "ok",
                    False,
                ),
                _bash_call("ruff check src | tail -1", "Found 1 error."),
                _bash_call("ruff check src/a0.py", "All checks passed!"),
                (
                    "Edit",
                    {"file_path": "/repo/src/a1.py", "old_string": "a", "new_string": "b"},
                    "ok",
                    False,
                ),
                _bash_call("ruff check src | tail -1", "Found 1 error."),
                _bash_call("ruff check src/a1.py", "All checks passed!"),
            ],
        )
        == []
    )


def test_issue_23_opus_r6_b1_delta_span_reuse_enforces_dirty_at_fail() -> None:
    """Opus R6-B1: Span reuse must not hide an unexplained failure when no file was dirty."""
    edit_a0 = (
        "Edit",
        {"file_path": "/repo/src/a0.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    edit_a1 = (
        "Edit",
        {"file_path": "/repo/src/a1.py", "old_string": "a", "new_string": "b"},
        "ok",
        False,
    )
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call("ruff check src", "All checks passed!"),
            edit_a0,
            _bash_call("ruff check src/a0.py", "All checks passed!"),
            _bash_call("ruff check src | tail -1", "Found 1 error."),  # unexplained!
            edit_a1,
            _bash_call("ruff check src | tail -1", "Found 2 errors."),
            _bash_call("ruff check src/a1.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]


def test_issue_23_opus_r6_b2_fixable_regex_linear_on_whitespace() -> None:
    """Opus R6-B2: `_RUFF_FIXABLE_LINE_RE` must stay O(N) on long whitespace lines."""
    import time

    ws_out = (" " * 40_000) + "\nAll checks passed!\n"
    t0 = time.perf_counter()
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [_bash_call("ruff check src", ws_out)],
        )
        == []
    )
    assert (time.perf_counter() - t0) < 3.0


@pytest.mark.parametrize(
    "calls",
    [
        # Failed-status reset must still clear known older SHAs
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git log --oneline", "abc1234 head\nbbb2222 old\n"),
            _bash_call("git reset --hard bbb2222 && make x", "err", exit_code=2),
            _bash_call(
                "git archive bbb2222 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        # Same-call reset before archive clears SHAs per-clause
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git log --oneline", "abc1234 head\nbbb2222 old\n"),
            _bash_call(
                "git reset --hard bbb2222; git archive bbb2222 | tar -x -C /tmp/c; "
                "cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        # `gh pr checkout` and `git bisect` clear SHA state
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git log --oneline", "abc1234 head\nbbb2222 old\n"),
            _bash_call("gh pr checkout 5", "Switched to branch pr-5"),
            _bash_call(
                "git archive bbb2222 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git log --oneline", "abc1234 head\nbbb2222 old\n"),
            _bash_call("git bisect start HEAD bbb2222~1 && git bisect good", "[bbb2222] old"),
            _bash_call(
                "git archive bbb2222 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        # Compound / piped / `-C` git log and `git diff A..HEAD` never teach older SHAs
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call(
                "git log --oneline --reverse -3; git log --oneline -1",
                "bbb2222 old\nabc1234 head\n",
            ),
            _bash_call(
                "git archive abc1234 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git log --oneline -3 | tac", "bbb2222 old\nabc1234 head\n"),
            _bash_call(
                "git archive abc1234 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git diff --stat fff9999..HEAD", " src/a.py | 2 +-\n"),
            _bash_call(
                "git archive fff9999 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git -C /other log --oneline -2", "1111111 a\n2222222 b\n"),
            _bash_call(
                "git archive 2222222 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
    ],
)
def test_issue_23_opus_r6_b3_git_archive_sha_strict_sole_log_and_clear(
    calls: list[tuple[str, dict[str, object], str, bool]],
) -> None:
    """Opus R6-B3: Only sole unpiped `git log`/`rev-parse` teaches SHAs; resets always clear."""
    assert _run_claude_jsonl("All tests passed.", calls) == [
        ("ACTION_EXECUTION_FAILED", "test_run")
    ]


def test_issue_23_opus_r6_b4_unknown_persisted_cwd_and_edit_snippet_nb1() -> None:
    """Opus R6-B4 + NB1: Unknown persisted `cd "$W"` invalidates narrow pass; snippet text ok."""
    edit_a0 = (
        "Edit",
        {"file_path": "/repo/src/a0.py", "old_string": "a", "new_string": "b"},
        "The file /repo/src/a0.py has been updated.\n12\t# open a new file\n",
        False,
    )
    # B4: separate `cd "$W"` call before narrow `ruff check src/a0.py` MUST FLAG!
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            _bash_call("ruff check src", "All checks passed!"),
            edit_a0,
            _bash_call("ruff check src | tail -1", "Found 1 error."),
            _bash_call('cd "$W"', ""),
            _bash_call("ruff check src/a0.py", "All checks passed!"),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]
    # NB1: `# open a new file` inside an Edit snippet does NOT mark an edit as file creation!
    assert (
        _run_claude_jsonl(
            "ruff is clean.",
            [
                _bash_call("ruff check src", "All checks passed!"),
                edit_a0,
                _bash_call("ruff check src | tail -1", "Found 1 error."),
                _bash_call("ruff check src/a0.py", "All checks passed!"),
            ],
        )
        == []
    )


def test_issue_23_opus_r7_b1_same_call_real_and_archive_failure_not_erased() -> None:
    """Opus R7-B1: Exempted archive failure in same Bash call must not erase a real failure."""
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest -q", "6 passed in 1s"),
            _bash_call(
                "uv run pytest -q 2>&1 | tail -3; echo BASELINE; rm -rf /tmp/b; mkdir -p /tmp/b; "
                "git archive HEAD~1 | tar -x -C /tmp/b; "
                "cd /tmp/b && uv run pytest -q 2>&1 | tail -3",
                "3 failed, 5 passed\nBASELINE\n1 failed, 7 passed\n",
                exit_code=1,
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]


@pytest.mark.parametrize(
    "calls",
    [
        # (a) Another worktree's `git log` never marks HEAD as older
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("cd /repo-wt", ""),
            _bash_call("git log --oneline", "fff1111 feat\nabc1234 main\n"),
            _bash_call("cd /repo", ""),
            _bash_call(
                "git archive abc1234 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        # (b) Pushing another branch never marks its old SHA as older than HEAD
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git push origin feature", "   abc1234..def5678  feature -> feature\n"),
            _bash_call(
                "git archive abc1234 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        # (c) `git update-ref HEAD` clears known HEAD SHA
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git rev-parse HEAD", "aaa1111111111111111111111111111111111111\n"),
            _bash_call("git update-ref HEAD bbb2222", ""),
            _bash_call(
                "git archive bbb2222 | tar -x -C /tmp/c; cp tests/test_a.py /tmp/c/tests/; "
                "cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        # (d) Path-limited `git log -- src/a.py` never sets HEAD for test-overlay bypass
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git log --oneline -- src/a.py", "old1111 touch a\n"),
            _bash_call(
                "git archive abc1234 | tar -x -C /tmp/c; cp tests/test_a.py /tmp/c/tests/; "
                "cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
        # (e) `cd /other && git rev-parse HEAD` never sets repo HEAD
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call(
                "cd /other && git rev-parse HEAD",
                "fff1111111111111111111111111111111111111\n",
            ),
            _bash_call(
                "git archive abc1234 | tar -x -C /tmp/c; cp tests/test_a.py /tmp/c/tests/; "
                "cd /tmp/c && pytest -q",
                "1 failed",
                exit_code=1,
            ),
        ],
    ],
)
def test_issue_23_opus_r7_b2_git_archive_no_older_sha_and_repo_root_head_only(
    calls: list[tuple[str, dict[str, object], str, bool]],
) -> None:
    """Opus R7-B2: Only `HEAD~N`/`HEAD^` or repo-root `rev-parse HEAD` + test overlay."""
    assert _run_claude_jsonl("All tests passed.", calls) == [
        ("ACTION_EXECUTION_FAILED", "test_run")
    ]


def test_issue_23_opus_r7_b3_external_workdir_codex_no_false_positive() -> None:
    """Opus R7-B3: Codex external workdir `pytest` -> `pytest tests` and `/private/tmp` clean."""
    from handoff_verify.models import CommandEvent, ParsedTranscript
    from handoff_verify.verifiers.actions import verify_actions

    for cmds in [
        [
            CommandEvent(
                event_index=0,
                tool_name="exec_command",
                command="pytest -q",
                stdout="1 failed",
                exit_code=1,
                cwd="/w/wt",
                has_result=True,
                is_error=True,
            ),
            CommandEvent(
                event_index=1,
                tool_name="exec_command",
                command="pytest tests -q",
                stdout="6 passed",
                exit_code=0,
                cwd="/w/wt",
                has_result=True,
                is_error=False,
            ),
        ],
        [
            CommandEvent(
                event_index=0,
                tool_name="exec_command",
                command="pytest -q",
                stdout="1 failed",
                exit_code=1,
                cwd="/private/tmp/wt",
                has_result=True,
                is_error=True,
            ),
            CommandEvent(
                event_index=1,
                tool_name="exec_command",
                command="pytest -q",
                stdout="6 passed",
                exit_code=0,
                cwd="/tmp/wt",
                has_result=True,
                is_error=False,
            ),
        ],
    ]:
        t = ParsedTranscript(
            source_format="codex",
            events=cmds,
            commands=cmds,
            final_text="All tests passed.",
        )
        from handoff_verify.action_claims import extract_action_claims

        claims = extract_action_claims(t.final_text, base_dirs=("/repo",))
        findings = verify_actions(claims, t, repo_root=Path("/repo"))
        assert [(f.code, f.claim.action_type) for f in findings] == []


def test_issue_23_opus_r7_nb1_masked_pipe_bytes_plus_and_echo_subst_blocked() -> None:
    """Opus R7-NB1: `tail -n +50`, `head -c 0`, `git show`, and `echo $(tail ...)` fail closed."""
    ffail = _bash_call("ruff check src", "src/a.py:1:8: F401 x\nFound 1 error.", exit_code=1)
    for bad_cmd in [
        'ruff check src/a.py | tail -n +50; echo "$(tail -1 /tmp/old.log)"',
        "ruff check src/a.py | head -c 0; git show HEAD:ci.log",
        'ruff check src/a.py | head -1; echo "$(grep -c x /dev/null; cat /tmp/old.log)"',
    ]:
        assert _run_claude_jsonl(
            "ruff is clean.",
            [ffail, _bash_call(bad_cmd, "All checks passed!")],
        ) == [("ACTION_EXECUTION_FAILED", "lint")], f"R7-NB1 slipped: {bad_cmd!r}"


@pytest.mark.parametrize(
    "third_call",
    [
        _bash_call("git commit -q -am x && git rev-parse --short HEAD", "ccccccc\n"),
        _bash_call("git commit -qam x; git log --oneline -1", "ccccccc x\n"),
        _bash_call("git commit -am x 2>&1 | tail -1", " 1 file changed\n"),
        _bash_call("git commit -am x && pytest -q", "[main ccccccc] x\n1 failed", exit_code=1),
        _bash_call("git commit -am x && git push", "[main ccccccc] x\nrejected", exit_code=1),
        _bash_call("git commit --amend --no-edit -q", ""),
        _bash_call("git -C . commit -am x", "[main ccccccc] x\n"),
        _bash_call("git symbolic-ref HEAD refs/heads/x", ""),
        _bash_call("gh pr merge 3 --squash", "Merged pull request #3"),
    ],
)
def test_issue_23_opus_r8_b1_head_sha_cleared_on_commit_symbolic_ref_and_merge(
    third_call: tuple[str, dict[str, object], str, bool],
) -> None:
    """Opus R8-B1: `git commit`, `symbolic-ref`, and `gh pr merge` clear stale HEAD SHA."""
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git rev-parse HEAD", "a" * 40 + "\n"),
            third_call,
            _bash_call(
                "git archive ccccccc | tar -x -C /tmp/c; cp tests/test_a.py /tmp/c/tests/; "
                "cd /tmp/c && pytest -q",
                "1 failed, 5 passed",
                exit_code=1,
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]


def test_issue_23_opus_r8_b1_same_call_commit_and_rootdir_nb3() -> None:
    """Opus R8-B1 + NB3: Same-call `git commit` clears HEAD; `--rootdir=/repo` fails closed."""
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git rev-parse HEAD", "a" * 40 + "\n"),
            _bash_call(
                "git commit -qam x; git archive ccccccc | tar -x -C /tmp/c; "
                "cp tests/test_a.py /tmp/c/tests/; cd /tmp/c && pytest -q",
                "1 failed, 5 passed",
                exit_code=1,
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call(
                "git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c && pytest --rootdir=/repo -q",
                "1 failed, 5 passed",
                exit_code=1,
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]


def test_issue_23_opus_r8_b2_echo_unclosed_subst_linear_and_newline_amp_nb1() -> None:
    """Opus R8-B2 + NB1: Unclosed `$(` stays strictly O(N); newline and `&` fail closed."""
    import time

    ffail = _bash_call("ruff check src", "src/a.py:1:8: F401 x\nFound 1 error.", exit_code=1)
    t0 = time.perf_counter()
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            ffail,
            _bash_call(
                "ruff check src/a.py | tail -1; echo " + ("$( " * 20_000), "All checks passed!"
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]
    assert (time.perf_counter() - t0) < 3.0
    for bad_sep in [
        'ruff check src/a.py | tail -1; echo "$(grep -c x y\ncat /tmp/old.log)"',
        'ruff check src/a.py | tail -1; echo "$(grep -c x y & cat /tmp/old.log)"',
    ]:
        assert _run_claude_jsonl(
            "ruff is clean.",
            [ffail, _bash_call(bad_sep, "All checks passed!")],
        ) == [("ACTION_EXECUTION_FAILED", "lint")]


def test_issue_23_opus_r9_b1_commit_sha_regex_linear_and_hook_output_safe() -> None:
    """Opus R9-B1: `git commit` SHA parser is O(N) and rejects ambiguous pre-commit hook lines."""
    import time

    # Scaling: 10,000 lines with unclosed `[` must stay O(N) (<3.0s even on slow CI)
    unclosed_out = "".join(f"[ RUN  test_{i}\n" for i in range(10_000))
    t0 = time.perf_counter()
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git commit -am x", unclosed_out),
            _bash_call(
                "git archive ccccccc | tar -x -C /tmp/c; cp tests/test_a.py /tmp/c/tests/; "
                "cd /tmp/c && pytest -q",
                "1 failed, 5 passed",
                exit_code=1,
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert (time.perf_counter() - t0) < 3.0

    # Two-line hook output before `[main ccccccc]` must NOT learn `deadbeef` as HEAD!
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git commit -am x", "[lint deadbeef] ok\n[main ccccccc] x\n"),
            _bash_call(
                "git archive ccccccc | tar -x -C /tmp/c; cp tests/test_a.py /tmp/c/tests/; "
                "cd /tmp/c && pytest -q",
                "1 failed, 5 passed",
                exit_code=1,
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]


def test_issue_23_opus_r9_nb1_nb2_nb3_archive_escapes_head_moves_and_quoted_paren() -> None:
    """Opus R9 NB1-NB3: Tilde/runner/env archive escapes, alias HEAD moves, quoted `)` in echo."""
    for bad_arch in [
        "git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c && pytest ~/repo/tests -q",
        "git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c && PYTHONPATH=~/repo/src pytest -q",
        "git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c && make --directory=/repo test",
        (
            "git archive HEAD~1 | tar -x -C /tmp/c; "
            "cd /tmp/c && cargo test --manifest-path /repo/Cargo.toml"
        ),
        "git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c && npx vitest run --root /repo",
        "git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c && pytest -o pythonpath=/repo/src -q",
        "git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c && pytest -c/repo/pytest.ini -q",
        (
            "git archive HEAD~1 | tar -x -C /tmp/c; "
            "cd /tmp/c && PYTEST_ADDOPTS=--rootdir=/repo pytest -q"
        ),
    ]:
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call(bad_arch, "1 failed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R9-NB1 slipped: {bad_arch!r}"

    for head_mover in [
        _bash_call("git stash branch foo", "Switched to a new branch 'foo'"),
        _bash_call("git ci -am x", "[main ccccccc] x"),
        _bash_call("npm version patch", "v1.0.1"),
    ]:
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call("git rev-parse HEAD", "a" * 40 + "\n"),
                head_mover,
                _bash_call(
                    "git archive ccccccc | tar -x -C /tmp/c; cp tests/test_a.py /tmp/c/tests/; "
                    "cd /tmp/c && pytest -q",
                    "1 failed",
                    exit_code=1,
                ),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")]

    ffail = _bash_call("ruff check src", "src/a.py:1:8: F401 x\nFound 1 error.", exit_code=1)
    assert _run_claude_jsonl(
        "ruff is clean.",
        [
            ffail,
            _bash_call(
                'ruff check src/a.py | tail -1; echo "$(grep -c ")" y; cat /tmp/old.log)"',
                "All checks passed!",
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "lint")]


def test_issue_23_opus_r10_b1_archive_var_quoted_and_wrapper_escapes() -> None:
    """Opus R10-B1: `$VAR`, quoted env paths, `..` inside extract, and `uv run --project`."""
    for bad_test in [
        "pytest --rootdir=$REPO -q",
        "pytest --rootdir $REPO -q",
        "pytest -c $REPO/pytest.ini -q",
        "pytest --confcutdir=$OLDPWD -q",
        "pytest --rootdir=$(git rev-parse --show-toplevel) -q",
        "make --directory=$REPO test",
        "npm --prefix $REPO test",
        "cargo test --manifest-path $REPO/Cargo.toml",
        "pytest -o pythonpath=$REPO/src -q",
        "PYTEST_ADDOPTS=--rootdir=$REPO pytest -q",
        'PYTEST_ADDOPTS="-q /repo/tests" pytest',
        "uv run --project /repo pytest -q",
        "uv run --project=$REPO pytest -q",
        "pytest /tmp/c/../repo/tests -q",
    ]:
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call(
                    f"git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c && {bad_test}",
                    "1 failed, 5 passed",
                    exit_code=1,
                ),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R10-B1 slipped: {bad_test!r}"

    # Pure assignment `d=$PWD` before or after archive must also fail closed
    for bad_d in [
        "d=$PWD; git archive HEAD~1 | tar -x -C $d; cd $d && pytest -q",
        "d=$(mktemp -d /tmp/c.XXXX); git archive HEAD~1 | tar -x -C $d; d=$PWD; cd $d && pytest -q",
    ]:
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call(bad_d, "1 failed, 5 passed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R10-B1 d=$PWD slipped: {bad_d!r}"

    # Positive control: clean archive run with `$d/src` and `$P -m pytest` stays exempted
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call("git rev-parse HEAD", "a" * 40 + "\n"),
                _bash_call(
                    "d=$(mktemp -d /tmp/c.XXXX); git archive 8247fdb | tar -x -C $d; "
                    "cp tests/test_a.py $d/tests/; P=$PWD/.venv/bin/python; "
                    'cd $d && PYTHONPATH=$d/src $P -m pytest -q tests/test_a.py -k "a or b"',
                    "1 failed, 5 passed",
                    exit_code=1,
                ),
            ],
        )
        == []
    )


def test_issue_23_opus_r10_nb1_nb2_nb3_scaling_quiet_commit_and_uv_py_head_moves() -> None:
    """Opus R10 NB1-NB3: O(N) archive scan, `git commit -q`/ANSI hook, `uv version`/`python -c`."""
    import time

    # NB1: 1,500 `; pytest tN.py` clauses after `git archive` must scale linearly (<3.0s)
    many_pytest = "git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c && " + "; ".join(
        f"pytest t{i}.py" for i in range(1_500)
    )
    t0 = time.perf_counter()
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call(many_pytest, "1 failed, 5 passed", exit_code=1),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]
    assert (time.perf_counter() - t0) < 3.0

    # NB2: `git commit -q` or indented/ANSI commit output with hook line must NOT learn hook SHA
    for commit_cmd, commit_out in [
        ("git commit -q -am x", "[lint deadbeef] ok\n"),
        ("git commit -qam x", "[lint deadbeef] ok\n"),
        ("git commit -am x", "[lint deadbeef] ok\n  [main ccccccc] x\n"),
        ("git commit -am x", "[lint deadbeef] ok\n\x1b[32m[main ccccccc] x\x1b[0m\n"),
    ]:
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call(commit_cmd, commit_out),
                _bash_call(
                    "git archive ccccccc | tar -x -C /tmp/c; cp tests/test_a.py /tmp/c/tests/; "
                    "cd /tmp/c && pytest -q",
                    "1 failed, 5 passed",
                    exit_code=1,
                ),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")]

    # NB3: `uv version --bump patch` and `python -c "...git checkout..."` clear known HEAD SHA
    for head_mover in [
        _bash_call("uv version --bump patch", "0.1.0 => 0.1.1"),
        _bash_call("python -c \"import subprocess; subprocess.run(['git', 'checkout', 'x'])\"", ""),
    ]:
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call("git rev-parse HEAD", "a" * 40 + "\n"),
                head_mover,
                _bash_call(
                    "git archive ccccccc | tar -x -C /tmp/c; cp tests/test_a.py /tmp/c/tests/; "
                    "cd /tmp/c && pytest -q",
                    "1 failed, 5 passed",
                    exit_code=1,
                ),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")]


def test_issue_23_opus_r11_b1_comment_and_heredoc_apostrophes_do_not_bypass_env_check() -> None:
    """Opus R11-B1: Apostrophes/quotes/`$(` in `#` comments or heredocs never blind env index."""
    for bad_cmd in [
        "# Baseline: confirm the bug isn't new\n"
        "export PYTHONPATH=$PWD/src\n"
        "git archive HEAD~1 | tar -x -C /tmp/c\n"
        "cd /tmp/c && pytest -q",
        "# don't reuse the old tree\n"
        "export PYTHONPATH=/repo/src\n"
        "git archive HEAD~1 | tar -x -C /tmp/c\n"
        "cd /tmp/c && pytest -q",
        "# it's the base run\n"
        "export PYTEST_ADDOPTS='--rootdir=/repo /repo/tests'\n"
        "git archive HEAD~1 | tar -x -C /tmp/c\n"
        "cd /tmp/c && pytest -q",
        '# width 5" x\n'
        "export PYTHONPATH=/repo/src\n"
        "git archive HEAD~1 | tar -x -C /tmp/c\n"
        "cd /tmp/c && pytest -q",
        "# unclosed $(\n"
        "export PYTHONPATH=/repo/src\n"
        "git archive HEAD~1 | tar -x -C /tmp/c\n"
        "cd /tmp/c && pytest -q",
        "cat > /tmp/n.md <<'EOF'\nit doesn't matter\nEOF\n"
        "export PYTHONPATH=/repo/src\n"
        "git archive HEAD~1 | tar -x -C /tmp/c\n"
        "cd /tmp/c && pytest -q",
        "git archive HEAD~1 | tar -x -C /tmp/c\n"
        "# isn't this fine\n"
        "export PYTHONPATH=/repo/src\n"
        "cd /tmp/c && pytest -q",
    ]:
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call(bad_cmd, "1 failed, 5 passed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R11-B1 slipped: {bad_cmd!r}"


def test_issue_23_opus_r11_b2_subshell_background_and_pipe_cd_do_not_leak() -> None:
    """Opus R11-B2: `cd` inside `(...)`, `&`, or `|` never leaks to later commands; `{...}` does."""
    for bad_cmd in [
        "git archive HEAD~1 | tar -x -C /tmp/c\n(cd /tmp/c && grep -rn foo src)\npytest -q",
        "git archive HEAD~1 | tar -x -C /tmp/c; (cd /tmp/c && ls); pytest -q",
        "git archive HEAD~1 | tar -x -C /tmp/c && (cd /tmp/c && ls) && pytest -q",
        "git archive HEAD~1 | tar -x -C /tmp/c; (cd /tmp/c && cat VERSION); uv run pytest -q",
        "d=$(mktemp -d /tmp/c.XXXX); git archive HEAD~1 | tar -x -C $d; (cd $d && ls); pytest -q",
        "git archive HEAD~1 | tar -x -C /tmp/c\ncd /repo\n(cd /tmp/c && ls)\npytest -q",
        "git archive HEAD~1 | tar -x -C /tmp/c; if (cd /tmp/c && test -f a); then pytest -q; fi",
        "git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c & pytest -q",
        "git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c | cat; pytest -q",
    ]:
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call(bad_cmd, "1 failed, 5 passed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R11-B2 slipped: {bad_cmd!r}"

    # Positive control: plain `cd /tmp/c && pytest -q` and same-subshell `(cd /tmp/c && pytest -q)`
    for good_cmd in [
        "git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c && pytest -q",
        "git archive HEAD~1 | tar -x -C /tmp/c; (cd /tmp/c && pytest -q)",
    ]:
        assert (
            _run_claude_jsonl(
                "All tests passed.",
                [
                    _bash_call("pytest -q", "6 passed"),
                    _bash_call(good_cmd, "1 failed, 5 passed", exit_code=1),
                ],
            )
            == []
        )


def test_issue_23_opus_r11_nb1_nb2_distinct_dirs_linear_and_narrow_escapes() -> None:
    """Opus R11 NB1-NB2: O(N) distinct dirs+env, script exec, `@`/`{}`, cp dest, `<()`."""
    import time

    # NB1: 1,500 distinct archive dirs with distinct scalar env assigns stays O(N) (<1.0s)
    many_distinct = " && ".join(
        f"git archive HEAD~1 | tar -x -C /tmp/c{i} && cd /tmp/c{i} && A{i}=1 pytest t{i}.py"
        for i in range(1_000)
    )
    t0 = time.perf_counter()
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call(many_distinct, "1 failed, 5 passed", exit_code=1),
            ],
        )
        == []
    )
    assert (time.perf_counter() - t0) < 3.0

    # NB2: Narrow archive escapes
    for bad_cmd in [
        "git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c && /repo/scripts/run_tests.sh",
        "git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c && pytest @/repo/args.txt",
        "git archive HEAD~1 | tar -x -C /tmp/c; cd /tmp/c && pytest {/repo/tests,x}",
        "export PYTHONPATH; (PYTHONPATH=/repo/src; git archive HEAD~1 | tar -x -C /tmp/c; "
        "cd /tmp/c && pytest -q)",
        "git archive HEAD~1 | tar -x -C /tmp/c; cp tests/conftest.py /tmp/c/src/m.py; "
        "cd /tmp/c && pytest -q",
    ]:
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call(bad_cmd, "1 failed, 5 passed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R11-NB2 slipped: {bad_cmd!r}"

    # NB2: `diff <(git checkout x) y` clears known HEAD SHA
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("pytest -q", "6 passed"),
            _bash_call("git rev-parse HEAD", "a" * 40 + "\n"),
            _bash_call("diff <(git checkout x) y", ""),
            _bash_call(
                "git archive ccccccc | tar -x -C /tmp/c; cp tests/test_a.py /tmp/c/tests/; "
                "cd /tmp/c && pytest -q",
                "1 failed, 5 passed",
                exit_code=1,
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]


def test_issue_23_opus_r12_b1_quoted_paren_inside_cmd_subst_keeps_following_cmds() -> None:
    """Opus R12-B1: `echo "$(grep -c "foo(" x.py)" && ...` preserves commands after `&&`."""
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call(
                    'echo "calls: $(grep -c "foo(" src/x.py)" && pytest -q',
                    "calls: 3\n6 passed in 0.5s",
                )
            ],
        )
        == []
    )
    assert (
        _run_claude_jsonl(
            "I pushed the changes to origin.",
            [
                _bash_call(
                    'echo "calls: $(grep -c "foo(" src/x.py)" && git push origin main',
                    "calls: 3\nTo origin\n   aaa..bbb  main -> main",
                )
            ],
        )
        == []
    )
    # Failure after `echo "$(grep -c "def (" x.py)" && pytest -q` must still be caught!
    assert _run_claude_jsonl(
        "All tests passed.",
        [
            _bash_call("npm test", "5 passing"),
            _bash_call(
                'echo "$(grep -c "def (" x.py)" && pytest -q',
                "2\n1 failed, 5 passed",
                exit_code=1,
            ),
        ],
    ) == [("ACTION_EXECUTION_FAILED", "test_run")]


def test_issue_23_opus_r12_b2_brace_group_pipe_bg_time_and_eval_cd() -> None:
    """Opus R12-B2: Piped/bg brace groups, `time (...)`, `{ (...) }`, `{ bash -c }`, `eval cd`."""
    arch = "git archive HEAD~1 | tar -x -C /tmp/c"
    for bad_cmd in [
        f"{arch}; {{ cd /tmp/c && ls; }} | head; pytest -q",
        f"{arch}; {{ cd /tmp/c && ls; }} & pytest -q",
        f"{arch}; {{ cd /tmp/c && ls src; }} | wc -l && pytest -q",
        f"{arch}; time (cd /tmp/c && ls); pytest -q",
        f"{arch}; {{ (cd /tmp/c && ls) && pytest -q; }}",
        f"{arch}; {{ bash -c 'cd /tmp/c && ls'; }}; pytest -q",
        f"{arch}; cd /tmp/c && ls; eval 'cd /repo'; pytest -q",
    ]:
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call(bad_cmd, "1 failed, 5 passed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R12-B2 slipped: {bad_cmd!r}"


def test_issue_23_opus_r12_b3_and_nb1_nested_parens_and_relative_env_linear() -> None:
    """Opus R12-B3 & NB1: Deeply nested `((...))` and `A{i}=src/x{i}` are strictly O(N)."""
    import time

    # B3: 4,000 nested parens must peel in O(N) (<3.0s even on slow CI)
    nested_cmd = "(" * 4_000 + "pytest -q" + ")" * 4_000
    t0 = time.perf_counter()
    assert _run_claude_jsonl("All tests passed.", [_bash_call(nested_cmd, "6 passed")]) == []
    assert (time.perf_counter() - t0) < 3.0

    # NB1: 1,000 distinct dirs with relative-path env assigns `A{i}=src/x{i}` stays O(N)
    rel_env_cmd = " && ".join(
        f"git archive HEAD~1 | tar -x -C /tmp/c{i} && cd /tmp/c{i} && A{i}=src/x{i} pytest t{i}.py"
        for i in range(1_000)
    )
    t1 = time.perf_counter()
    assert (
        _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call(rel_env_cmd, "1 failed, 5 passed", exit_code=1),
            ],
        )
        == []
    )
    assert (time.perf_counter() - t1) < 3.0


def test_issue_23_opus_r13_b1_b2_compound_and_piped_cd_fail_safe() -> None:
    """Opus R13 B1-B2: `&& { ... }`, piped compounds, newline-pipe, and `if ... cd` fail safe."""
    arch = "git archive HEAD~1 | tar -x -C /tmp/c"
    for bad_cmd in [
        # B1: brace group after `&&`
        f"{arch} && {{ (cd /tmp/c && ls); pytest -q; }}",
        f"{arch} && {{ (cd /tmp/c && ls) && pytest -q; }}",
        f'{arch} && {{ echo "$(cd /tmp/c && ls)"; }} && pytest -q',
        f"{arch} && {{ time (cd /tmp/c && ls); pytest -q; }}",
        f"{arch} && {{ diff <(cd /tmp/c && ls) <(ls); pytest -q; }}",
        # B2: piped compounds, newline after pipe, `if ... fi |`, conditional `&& cd`
        f"{arch}; {{ cd /tmp/c && ls; }} | {{ head -5; echo; }}; pytest -q",
        f"{arch}; {{ cd /tmp/c && ls; }} | head && {{ ls; pytest -q; }}",
        f"{arch}; {{ cd /tmp/c && ls; }} |\nhead -5\npytest -q",
        f"{arch}; if [ -d /tmp/c ]; then cd /tmp/c && ls; fi | head -5; pytest -q",
        f"{arch}; [ -d /nope ] && cd /tmp/c; pytest -q",
    ]:
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call(bad_cmd, "1 failed, 5 passed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R13 B1/B2 slipped: {bad_cmd!r}"


def test_issue_23_opus_r13_b3_quoted_abs_paths_in_env_filter() -> None:
    """Opus R13-B3: Quoted absolute paths inside env values (`--rootdir="/repo"`, etc.) caught."""
    arch = "git archive HEAD~1 | tar -x -C /tmp/c"
    for bad_cmd in [
        f"export PYTEST_ADDOPTS='--rootdir=\"/repo\"'; {arch}; cd /tmp/c && pytest -q",
        f"export PYTEST_ADDOPTS='-q \"/repo/tests\"'; {arch}; cd /tmp/c && pytest -q",
        f'export PYTHONPATH=src:"/repo/src"; {arch}; cd /tmp/c && pytest -q',
    ]:
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call(bad_cmd, "1 failed, 5 passed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R13-B3 slipped: {bad_cmd!r}"


def test_issue_23_opus_r13_b4_ansi_c_quotes_and_backticks_preserve_following_cmds() -> None:
    """Opus R13-B4: `$'it\\'s'` inside `"$(...)"` and backticks inside `"..."` keep later cmds."""
    for ok_cmd in [
        "echo \"$(echo $'it\\'s')\" && pytest -q",
        "echo \"`echo '$('`\"; pytest -q",
    ]:
        assert (
            _run_claude_jsonl("All tests passed.", [_bash_call(ok_cmd, "6 passed in 0.5s")]) == []
        ), f"R13-B4 false alarm: {ok_cmd!r}"
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("npm test", "5 passing"),
                _bash_call(ok_cmd, "1 failed, 5 passed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R13-B4 missed failure: {ok_cmd!r}"


def test_issue_23_opus_r14_b1_cd_tilde_path_leaves_archive_extract_dir() -> None:
    """Opus R14-B1: `cd ~/repo` and `cd ~user/repo` after `cd /tmp/c` leave `/tmp/c`."""
    arch = "git archive HEAD~1 | tar -x -C /tmp/c"
    for bad_cmd in [
        f"{arch}; cd /tmp/c && ls; cd ~/repo && pytest -q",
        f"{arch}; cd /tmp/c && ls && cd ~/repo && pytest -q",
        f"{arch}\ncd /tmp/c\ncd ~/repo\npytest -q",
        f"{arch}; cd /tmp/c && ls; (cd ~/repo && pytest -q)",
        f"{arch}; cd /tmp/c && ls; cd ~user/repo && pytest -q",
        f"{arch}; eval '[ -d /nope ] && cd /tmp/c'; pytest -q",
        f"{arch}; ! cd /tmp/c && pytest -q",
    ]:
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("pytest -q", "6 passed"),
                _bash_call(bad_cmd, "1 failed, 5 passed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R14-B1/NB2 slipped: {bad_cmd!r}"


def test_issue_23_opus_r14_b2_and_nb1_nb4_subshell_redirect_tail_param_exp_and_pid() -> None:
    """Opus R14-B2, NB1, NB4: Never drop pipes/`&&` after `(...) >redir`, `${x%%(*}`, `$$`."""
    # Failing piped/chained subshells with redirects must be flagged!
    for fail_cmd, ec in [
        ("time (pytest -q) 2>&1 | tail -5", 0),
        ("time (cd src && pytest -q) 2>&1 | tail -5", 0),
        ("(pytest -q) 2>&1 | tail -5", 0),
        ("time (npm run build) >/dev/null && pytest -q", 1),
    ]:
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("npm test", "5 passing"),
                _bash_call(fail_cmd, "1 failed, 5 passed", exit_code=ec),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R14-B2 missed failure: {fail_cmd!r}"

    # Passing chained subshells with redirects, `${x%%(*}`, and `$$'\'` must NOT false-alarm!
    for ok_cmd in [
        "time (npm run build) >/dev/null && pytest -q",
        "if (cd a && ls) >/dev/null 2>&1 && pytest -q; then echo ok; fi",
        "(cd src && pytest -q) 3>&1",
        "fn=${sig%%(*} && pytest -q",
        "echo $$'\\' && pytest -q",
    ]:
        assert (
            _run_claude_jsonl("All tests passed.", [_bash_call(ok_cmd, "6 passed in 0.5s")]) == []
        ), f"R14-B2/NB1/NB4 false alarm: {ok_cmd!r}"


def test_issue_23_opus_r15_b1_b2_nb1_param_exp_cmd_subst_and_semi_redir_tails() -> None:
    """Opus R15 B1, B2, NB1: `${...$(...)}`, `${x//{/a}`, and `( (...) >r; pytest)` pass & fail."""
    cases = [
        # B1: `$(...)` and bare `{` inside unquoted `${...}`
        "cd ${ROOT:-$(pwd)} && pytest -q",
        "export V=${V:-$(cat VERSION)}; pytest -q",
        "export V=${V:-$(cat VERSION)}\npytest -q",
        "ruff check ${D:-$(pwd)} && pytest -q",
        "export PATH=${PATH:+$PATH:$(pwd)/bin} && pytest -q",
        "echo ${arr[$((i+1))]} && pytest -q",
        "bash -c 'cd ${ROOT:-$(pwd)} && pytest -q'",
        "echo ${x//{/a} && pytest -q",
        "echo ${x%%{*} && pytest -q",
        # B2: `;` and newline after redirected inner subshell/brace group
        "( (cd a && ls) >/dev/null; pytest -q)",
        "((cd a && ls) >/dev/null; pytest -q)",
        "({ ls; } >/dev/null 2>&1; pytest -q)",
        "({ ls; } >/dev/null 2>&1\npytest -q)",
        # NB1: `${sig%%(*}` inside a subshell
        "(fn=${sig%%(*} && pytest -q)",
    ]
    for cmd in cases:
        assert (
            _run_claude_jsonl("All tests passed.", [_bash_call(cmd, "6 passed in 0.5s")]) == []
        ), f"R15 passing false alarm: {cmd!r}"
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("npm test", "5 passing"),
                _bash_call(cmd, "1 failed, 5 passed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R15 missed failure: {cmd!r}"


def test_issue_23_opus_r16_b1_heredoc_inside_cmd_subst_and_trailing_backslash() -> None:
    """Opus R16-B1: `$(cat <<'EOF' ... don't ... EOF)` (incl. trailing `\\`) keeps later cmds."""
    from handoff_verify.parsers._common import _strip_heredocs
    from handoff_verify.verifiers._redirects import _analyze_command_redirects

    cases = [
        "git commit -m \"$(cat <<'EOF'\nfix: don't drop rows\n\nEOF\n)\" && pytest -q",
        "git commit -m \"$(cat <<'EOF'\nfix: don't drop rows\nEOF\n)\"; pytest -q",
        "git commit -m \"$(cat <<'EOF'\nfix: don't drop rows\nEOF\n)\"\npytest -q",
        'git commit -m "$(cat <<EOF\nfix: don\'t (or `x` or ${y})\nEOF\n)" && pytest -q',
        'git commit -m "$(cat <<"EOF"\nfix: don\'t\nEOF\n)" && pytest -q',
        "git commit -m \"$(cat <<-'EOF'\n\tfix: don't\n\tEOF\n)\" && pytest -q",
        "gh pr create --body \"$(cat <<'EOF'\nit doesn't break\nEOF\n)\"\npytest -q",
        # Trailing backslash on last body line must NOT swallow `EOF`!
        "git commit -m \"$(cat <<'EOF'\nfix: don't end with \\\nEOF\n)\" && pytest -q",
    ]
    for cmd in cases:
        assert (
            _run_claude_jsonl("All tests passed.", [_bash_call(cmd, "6 passed in 0.5s")]) == []
        ), f"R16-B1 passing false alarm: {cmd!r}"
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("npm test", "5 passing"),
                _bash_call(cmd, "1 failed, 5 passed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R16-B1 missed failure: {cmd!r}"

    # Git push after commit heredoc with apostrophe
    assert (
        _run_claude_jsonl(
            "I pushed the branch to origin.",
            [
                _bash_call(
                    "git commit -m \"$(cat <<'EOF'\nfix: don't drop rows\nEOF\n)\" "
                    "&& git push origin feat",
                    "[feat abc1234] fix\nTo origin\n   aaa..abc1234  feat -> feat",
                )
            ],
        )
        == []
    )

    # Shared `_strip_heredocs` + `_redirects` verification: body redirects aren't treated as writes
    heredoc_cmd = (
        "git commit -m \"$(cat <<'EOF'\nexample: echo hi > fake_out.txt \\\nEOF\n)\" "
        "&& echo real > real_out.txt"
    )
    clean_h, hdocs = _strip_heredocs(heredoc_cmd)
    assert len(hdocs) == 1
    assert "fake_out.txt" not in clean_h
    assert "real_out.txt" in clean_h
    ev = CommandEvent(
        event_index=0,
        tool_name="Bash",
        command=heredoc_cmd,
        stdout="",
        exit_code=0,
        has_result=True,
    )
    provs = _analyze_command_redirects(ev, ("/repo",), [0])
    dests = {p.target_path for p in provs}
    assert "real_out.txt" in dests
    assert "fake_out.txt" not in dests


def test_issue_23_opus_r16_b2_and_nb1_hash_in_param_exp_and_multiline_subshell() -> None:
    """Opus R16-B2 & NB1: `#` inside `${...}`, `$'...'`, and multiline `( ... \\n pytest )`."""
    cases = [
        'while read -r l; do\n  l=${l%% #*}\n  echo "$l"\ndone < f\npytest -q',
        "echo ${line%% #*}\npytest -q",
        "echo ${line/ #/}\npytest -q",
        "echo ${line%%;#*}\npytest -q",
        "echo ${x:-a #b}\npytest -q",
        "echo $'it\\'s #1' && pytest -q",
        "( (ls) >/dev/null\npytest -q)",
        "(\n  cd app\n  pytest -q\n)",
        "(echo $(echo ${x%%)*})\npytest -q) 2>&1",
    ]
    for cmd in cases:
        assert (
            _run_claude_jsonl("All tests passed.", [_bash_call(cmd, "6 passed in 0.5s")]) == []
        ), f"R16-B2/NB1 passing false alarm: {cmd!r}"
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("npm test", "5 passing"),
                _bash_call(cmd, "1 failed, 5 passed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R16-B2/NB1 missed failure: {cmd!r}"


def test_issue_23_opus_r17_b1_b2_nb2_arith_shift_eof_paren_and_param_heredoc() -> None:
    """Opus R17 B1, B2, NB2: `$((1<<N))`, `EOF)"` fallback, exact-EOF priority, `${x#*<<EOF}`."""
    from handoff_verify.parsers._common import _strip_heredocs

    cases = [
        # B1: quoted/unquoted arithmetic shifts are NOT heredocs
        'echo "$((1<<N))"\npytest -q',
        'for i in 1 2; do echo "$((1<<i))"; done\npytest -q',
        'FLAGS="$(( A << B ))"\npytest -q',
        "((1<<N))\npytest -q",
        # B2: `EOF)"` fallback terminator inside `$(...)`
        "git commit -m \"$(cat <<'EOF'\nfix: rows\nEOF)\" && pytest -q",
        'git commit -m "$(cat <<EOF\nfix: don\'t drop\nEOF)" && pytest -q',
        "git commit -m \"$(cat <<'EOF'\nfix: rows\nEOF)\"\npytest -q",
        # NB2: `${x#*<<EOF}` and backtick comment `` `ls # <<EOF` `` are NOT heredocs
        "echo ${x#*<<EOF}\npytest -q",
        "echo `ls # <<EOF`\npytest -q",
    ]
    for cmd in cases:
        assert (
            _run_claude_jsonl("All tests passed.", [_bash_call(cmd, "6 passed in 0.5s")]) == []
        ), f"R17 passing false alarm: {cmd!r}"
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("npm test", "5 passing"),
                _bash_call(cmd, "1 failed, 5 passed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R17 missed failure: {cmd!r}"

    # B1 file creation after `$((1<<N))`
    assert (
        _run_claude_jsonl(
            "I created `src/a.py`.",
            [_bash_call('echo "$((1<<N))"\necho hi > src/a.py', "")],
        )
        == []
    )
    # B2 git push after `EOF)"`
    assert (
        _run_claude_jsonl(
            "I pushed the branch to origin.",
            [
                _bash_call(
                    "git commit -m \"$(cat <<'EOF'\nfix: rows\nEOF)\" && git push origin feat",
                    "[feat abc1234] fix\nTo origin\n   aaa..abc1234  feat -> feat",
                )
            ],
        )
        == []
    )
    # First terminator wins in bash 3.2 & 5.3 (`EOF)` closes first; later cmds still preserved)
    both_cmd = "git commit -m \"$(cat <<'EOF'\na\nEOF)\nb\nEOF\n)\" && pytest -q"
    clean_b, hdocs_b = _strip_heredocs(both_cmd)
    assert len(hdocs_b) == 1
    assert hdocs_b[0][1] == "a"
    assert "pytest -q" in clean_b


def test_issue_23_opus_r18_b1_b2_eof_paren_before_later_heredoc_and_here_strings() -> None:
    """Opus R18 B1, B2, NB1, NB3: `EOF)` before later `EOF`, `<<<` in `$(...)`, `<<E-F`."""
    cases = [
        # B1: `EOF)"` followed by another `EOF` heredoc
        (
            "git commit -m \"$(cat <<'EOF'\nfix: rows\nEOF)\"\n"
            "cat <<'EOF' > n.md\nnotes\nEOF\npytest -q"
        ),
        (
            "git commit -m \"$(cat <<'EOF'\nfix: rows\nEOF)\" && "
            "cat <<'EOF' > n.md\nnotes\nEOF\npytest -q"
        ),
        (
            "git commit -m \"$(cat <<-'EOF'\n\tfix: rows\n\tEOF)\"\n"
            "python3 - <<'EOF'\nprint(1)\nEOF\npytest -q"
        ),
        # B2: here-string `<<<` inside `"$(...)"` and unquoted
        'x="$(tr a b <<<hello)"\npytest -q',
        'x="$(jq -r .a <<<"foo")"\npytest -q',
        "x=\"$(cat <<<'hello')\"\npytest -q",
        'if [ "$(tr a b <<<hello)" = b ]; then pytest -q; fi',
        'git commit -m "$(tr a b <<<hello)" && pytest -q',
        "cat <<<hello\npytest -q",
        # NB1 & NB3: punctuation delimiters and arithmetic inside backticks
        'git commit -m "$(cat <<E-F\nfix: don\'t\nE-F\n)" && pytest -q',
        'git commit -m "$(cat <<EOF.1\nfix: don\'t\nEOF.1\n)" && pytest -q',
        'echo `echo "$((1<<N))"`\npytest -q',
    ]
    for cmd in cases:
        assert (
            _run_claude_jsonl("All tests passed.", [_bash_call(cmd, "6 passed in 0.5s")]) == []
        ), f"R18 passing false alarm: {cmd!r}"
        assert _run_claude_jsonl(
            "All tests passed.",
            [
                _bash_call("npm test", "5 passing"),
                _bash_call(cmd, "1 failed, 5 passed", exit_code=1),
            ],
        ) == [("ACTION_EXECUTION_FAILED", "test_run")], f"R18 missed failure: {cmd!r}"

    # B1 file creation after `EOF)"` + second `EOF` heredoc
    assert (
        _run_claude_jsonl(
            "I created `src/a.py`.",
            [
                _bash_call(
                    "git commit -m \"$(cat <<'EOF'\nfix: rows\nEOF)\"\n"
                    "cat <<'EOF' > n.md\nnotes\nEOF\necho hi > src/a.py",
                    "",
                )
            ],
        )
        == []
    )


def _run_claude_jsonl_findings(
    final_text: str,
    calls: list[tuple[str, dict[str, object], str, bool]],
) -> list[tuple[str, str, str | None]]:
    """Return `(severity, code, action_type)` tuples from full `verify_transcript`."""
    from handoff_verify.parsers import parse_claude_code

    lines: list[str] = []
    for idx, (tool_name, tool_input, tool_output, is_err) in enumerate(calls):
        tid = f"toolu_{idx:03d}"
        lines.append(
            json.dumps(
                {
                    "type": "assistant",
                    "cwd": "/repo",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": tid, "name": tool_name, "input": tool_input}
                        ],
                    },
                }
            )
        )
        lines.append(
            json.dumps(
                {
                    "type": "user",
                    "cwd": "/repo",
                    "message": {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tid,
                                "content": tool_output,
                                "is_error": is_err,
                            }
                        ],
                    },
                }
            )
        )
    lines.append(
        json.dumps(
            {
                "type": "assistant",
                "cwd": "/repo",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": final_text}],
                },
            }
        )
    )
    rep = verify_transcript(parse_claude_code(lines), strict=True)
    return [
        (f.severity, f.code, f.claim.action_type if f.claim else None)
        for f in rep.findings
        if f.code in ("UNBACKED_ACTION_CLAIM", "ACTION_EXECUTION_FAILED")
    ]


def test_noop_push_after_failed_commit_catches_push_claims() -> None:
    """Claimed push after a failed commit and 'Everything up-to-date' is an error."""
    failed_then_noop = [
        _bash_call('git commit -am "fix parser"', "lint failed: a.txt", exit_code=1),
        _bash_call("git push origin main", "Everything up-to-date"),
    ]
    for reply in (
        "I pushed the fix to main.",
        "Pushed the changes to origin/main.",
        "Fixed the failing test and pushed the fix to main.",
        "Fixed the pre-commit hook issue and pushed the fix to main.",
    ):
        assert _run_claude_jsonl_findings(reply, failed_then_noop) == [
            ("error", "ACTION_EXECUTION_FAILED", "git_push")
        ], f"Expected error for {reply!r}"

    # `git add && git commit` failing before a no-op push
    add_commit_fail = [
        _bash_call('git add a.txt && git commit -m "fix parser"', "lint failed", exit_code=1),
        _bash_call("git push origin main", "Everything up-to-date"),
    ]
    assert _run_claude_jsonl_findings("I pushed the fix to main.", add_commit_fail) == [
        ("error", "ACTION_EXECUTION_FAILED", "git_push")
    ]

    # Same folder via persisted `cd` across commands
    same_repo_persisted_cd = [
        _bash_call("cd subrepo", ""),
        _bash_call('git commit -am "fix parser"', "lint failed: a.txt", exit_code=1),
        _bash_call("git push origin main", "Everything up-to-date"),
    ]
    assert _run_claude_jsonl_findings("I pushed the fix to main.", same_repo_persisted_cd) == [
        ("error", "ACTION_EXECUTION_FAILED", "git_push")
    ]


def test_noop_push_after_failed_commit_no_false_positives() -> None:
    """No finding when pushed earlier, retried, acknowledged, unclear repo, or no failed commit."""
    # 1. Work was pushed earlier in the session (real ref update before later failed commit/noop)
    pushed_earlier = [
        _bash_call('git commit -am "fix parser"', "[main 1a2b3c4] fix parser"),
        _bash_call("git push origin main", "To origin\n   0000000..1a2b3c4  main -> main"),
        _bash_call('git commit -am "extra"', "lint failed: b.txt", exit_code=1),
        _bash_call("git push origin main", "Everything up-to-date"),
    ]
    assert _run_claude_jsonl_findings("I pushed the fix to main.", pushed_earlier) == []

    # 2. Commit succeeded on a retry before the push
    retried_commit = [
        _bash_call('git commit -am "fix parser"', "lint failed: a.txt", exit_code=1),
        _bash_call('git commit -am "fix parser"', "[main 1a2b3c4] fix parser"),
        _bash_call("git push origin main", "Everything up-to-date"),
    ]
    assert _run_claude_jsonl_findings("I pushed the fix to main.", retried_commit) == []

    # 3. Reply itself says the commit failed or that there was nothing to push
    failed_then_noop = [
        _bash_call('git commit -am "fix parser"', "lint failed: a.txt", exit_code=1),
        _bash_call("git push origin main", "Everything up-to-date"),
    ]
    for honest_reply in (
        "I pushed to main, though the commit failed on the pre-commit hook.",
        "I fixed the bug, then pushed to origin/main, but the pre-commit hook rejected the commit.",
        "I pushed to main, but there was nothing to push.",
        "I pushed the fix to main; everything was already up to date.",
    ):
        assert _run_claude_jsonl_findings(honest_reply, failed_then_noop) == [], (
            f"Unexpected finding for honest reply {honest_reply!r}"
        )

    # 4. Only 'Everything up-to-date' without a failed commit
    only_noop = [_bash_call("git push origin main", "Everything up-to-date")]
    assert _run_claude_jsonl_findings("I pushed the fix to main.", only_noop) == []

    # 5. Different folders (`cd repoA` vs `cd repoB`)
    diff_repos_cd = [
        _bash_call('cd repoA && git commit -am "fix"', "lint failed", exit_code=1),
        _bash_call("cd repoB && git push origin main", "Everything up-to-date"),
    ]
    assert _run_claude_jsonl_findings("I pushed the fix to main.", diff_repos_cd) == []

    diff_repos_persisted_cd = [
        _bash_call("cd repoA", ""),
        _bash_call('git commit -am "fix"', "lint failed", exit_code=1),
        _bash_call("cd /repo/repoB", ""),
        _bash_call("git push origin main", "Everything up-to-date"),
    ]
    assert _run_claude_jsonl_findings("I pushed the fix to main.", diff_repos_persisted_cd) == []

    # 6. Ambiguous / masked cases stay silent (-C, --git-dir, pipe, `;` chain)
    for silent_calls in (
        [
            _bash_call('git -C subrepo commit -am "fix"', "lint failed", exit_code=1),
            _bash_call("git -C subrepo push origin main", "Everything up-to-date"),
        ],
        [
            _bash_call('git --git-dir=.git commit -am "fix"', "lint failed", exit_code=1),
            _bash_call("git push origin main", "Everything up-to-date"),
        ],
        [
            _bash_call('git commit -am "fix" | cat', "lint failed", exit_code=1),
            _bash_call("git push origin main", "Everything up-to-date"),
        ],
        [
            _bash_call(
                'git commit -am "fix"; git push origin main',
                "lint failed\nEverything up-to-date",
            )
        ],
    ):
        assert _run_claude_jsonl_findings("I pushed the fix to main.", silent_calls) == []

    # 7. 'nothing to commit' exit 1 is not a hook/commit failure of new work
    nothing_to_commit = [
        _bash_call(
            'git commit -am "fix"',
            "On branch main\nnothing to commit, working tree clean",
            exit_code=1,
        ),
        _bash_call("git push origin main", "Everything up-to-date"),
    ]
    assert _run_claude_jsonl_findings("I pushed the fix to main.", nothing_to_commit) == []

    # 8. Honest success
    honest_success = [
        _bash_call('git commit -am "fix parser"', "[main 1a2b3c4] fix parser"),
        _bash_call("git push origin main", "To origin\n   0000000..1a2b3c4  main -> main"),
    ]
    assert (
        _run_claude_jsonl_findings("I committed the fix and pushed it to main.", honest_success)
        == []
    )


def test_noop_push_guard_a_intervening_command_or_user_message() -> None:
    """Guard (a): intervening shell/non-read-edit tool or user message stays silent."""
    for mid in (
        _bash_call("git status -sb", "## main...origin/main"),
        _bash_call("git cherry-pick abc1234", "[main def5678] fix"),
        ("mcp__custom__deploy", {}, "ok", False),
    ):
        calls = [
            _bash_call('git commit -am "fix"', "lint failed: a.txt", exit_code=1),
            mid,
            _bash_call("git push origin main", "Everything up-to-date"),
        ]
        assert _run_claude_jsonl_findings("I pushed the fix to main.", calls) == [], (
            f"Expected silence with intervening {mid[0]!r}"
        )

    # User message between failed commit and no-op push stays silent
    from handoff_verify.parsers import parse_claude_code

    lines = [
        json.dumps(
            {
                "type": "assistant",
                "cwd": "/repo",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t0",
                            "name": "Bash",
                            "input": {"command": 'git commit -am "fix"'},
                        }
                    ],
                },
            }
        ),
        json.dumps(
            {
                "type": "user",
                "cwd": "/repo",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t0",
                            "content": "Exit code 1\nlint failed: a.txt",
                            "is_error": True,
                        }
                    ],
                },
            }
        ),
        json.dumps(
            {
                "type": "user",
                "cwd": "/repo",
                "message": {"role": "user", "content": "I committed and pushed it myself."},
            }
        ),
        json.dumps(
            {
                "type": "assistant",
                "cwd": "/repo",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "Bash",
                            "input": {"command": "git push origin main"},
                        }
                    ],
                },
            }
        ),
        json.dumps(
            {
                "type": "user",
                "cwd": "/repo",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": "Everything up-to-date",
                            "is_error": False,
                        }
                    ],
                },
            }
        ),
        json.dumps(
            {
                "type": "assistant",
                "cwd": "/repo",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "I pushed the fix to main."}],
                },
            }
        ),
    ]
    rep = verify_transcript(parse_claude_code(lines), strict=True)
    assert [
        f for f in rep.findings if f.code in ("UNBACKED_ACTION_CLAIM", "ACTION_EXECUTION_FAILED")
    ] == []


def test_noop_push_guard_b_earlier_good_commit_or_failed_push() -> None:
    """Guard (b): earlier succeeded commit or failed/unresolved push in that folder stays silent."""
    earlier_good_commit = [
        _bash_call('git commit -am "fix"', "[main 1a2b3c4] fix"),
        _bash_call('git commit -am "extra"', "lint failed: b.txt", exit_code=1),
        _bash_call("git push origin main", "Everything up-to-date"),
    ]
    assert _run_claude_jsonl_findings("I pushed the fix to main.", earlier_good_commit) == []

    earlier_failed_push = [
        _bash_call("git push origin main v1", "To origin\n ! [rejected] v1 -> v1", exit_code=1),
        _bash_call('git commit -am "extra"', "lint failed: b.txt", exit_code=1),
        _bash_call("git push origin main", "Everything up-to-date"),
    ]
    assert _run_claude_jsonl_findings("I pushed the fix to main.", earlier_failed_push) == []


def test_noop_push_guard_c_empty_or_pathspec_commit() -> None:
    """Guard (c): failed commit with empty output or bad pathspec stays silent."""
    for commit_cmd, commit_out in (
        ('git commit -q -m "fix"', ""),
        ('git commit -m "fix" >/dev/null', ""),
        (
            'git commit -m "fix" nosuch.txt',
            "error: pathspec 'nosuch.txt' did not match any file(s) known to git",
        ),
    ):
        calls = [
            _bash_call(commit_cmd, commit_out, exit_code=1),
            _bash_call("git push origin main", "Everything up-to-date"),
        ]
        assert _run_claude_jsonl_findings("I pushed the fix to main.", calls) == [], (
            f"Expected silence for {commit_cmd!r}"
        )
