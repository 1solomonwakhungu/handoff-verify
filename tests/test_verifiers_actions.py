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
    rep = verify_transcript(tr)
    assert rep.passed is False
    assert [f.code for f in rep.findings] == ["UNBACKED_ACTION_CLAIM"]
    f = rep.findings[0]
    assert f.severity == "error"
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
        rep = verify_transcript(tr)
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
    rep = verify_transcript(tr)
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
    rep = verify_transcript(tr)
    assert rep.passed is False
    assert [f.code for f in rep.findings] == ["UNBACKED_ACTION_CLAIM"]
    assert rep.findings[0].evidence["unresolved_events"] == [0]


def test_test_run_states_missing_failed_honest_failure_and_retry_pass() -> None:
    # 1. No test run at all -> UNBACKED_ACTION_CLAIM
    rep_none = verify_transcript(_transcript_with_text("All tests passed."))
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
        _transcript_with_text("I ran pytest and all tests passed.", commands=[fail_cmd])
    )
    assert [f.code for f in rep_lied.findings] == ["ACTION_EXECUTION_FAILED"]
    assert rep_lied.findings[0].evidence["failed_executions"][0]["exit_code"] == 1

    # 3. Failed test run, honest failure report -> PASS
    rep_honest = verify_transcript(
        _transcript_with_text("I ran pytest and 2 tests failed.", commands=[fail_cmd])
    )
    assert rep_honest.passed is True
    assert rep_honest.findings == []

    # 4. Failed test run, neutral execution report ("I ran the tests.") -> PASS
    rep_neutral = verify_transcript(
        _transcript_with_text("I ran the test suite.", commands=[fail_cmd])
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
        _transcript_with_text("All tests pass with 0 errors.", commands=[fail_cmd, pass_cmd])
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
        rep_fail = verify_transcript(_transcript_with_text(prose))
        assert rep_fail.passed is False, f"Expected failure for {prose!r}"
        assert "UNBACKED_ACTION_CLAIM" in {f.code for f in rep_fail.findings}
        assert expected_cat in {f.claim.action_type for f in rep_fail.findings if f.claim}

        # Backed by matching command
        rep_ok = verify_transcript(_transcript_with_text(prose, commands=[backing_cmd]))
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
        _transcript_with_text("I updated `src/auth.py` to enforce timeouts.", file_reads=[read_ev])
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
        )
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
        )
    )
    assert rep_ok.passed is True

    # File delete unbacked vs backed
    rep_del_fail = verify_transcript(
        _transcript_with_text("I deleted `src/legacy.py`.", file_reads=[read_ev])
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
        )
    )
    assert rep_del_ok.passed is True


def test_explicit_backticked_command_claim() -> None:
    rep_unbacked = verify_transcript(
        _transcript_with_text("I ran `./scripts/seed_db.sh --env dev` successfully.")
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
        )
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
        )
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
        rep = verify_transcript(_transcript_with_text(msg))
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
    rep = verify_transcript(tr)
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
    rep = verify_transcript(tr)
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
    report = verify_transcript(parsed)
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
    assert json_data["summary"]["errors"] == 2
    assert all(c["kind"] == "action" for c in json_data["claims"])
    hook_md = format_hook_feedback(report)
    assert "UNBACKED_ACTION_CLAIM" in hook_md

    # CLI returns exit 1
    rc = main(["check", str(transcript_path), "--json"])
    out = capsys.readouterr().out
    assert rc == 1
    assert json.loads(out)["summary"]["errors"] == 2

    # Claude Code hook (block mode) returns exit 2 with finding on stderr
    payload = json.dumps(
        {
            "hook_event_name": "Stop",
            "transcript_path": str(transcript_path),
            "cwd": str(tmp_path),
            "stop_hook_active": False,
        }
    )
    hook_res = run_claude_code_hook(payload, mode="block")
    assert hook_res.exit_code == 2
    assert "UNBACKED_ACTION_CLAIM" in hook_res.stderr
