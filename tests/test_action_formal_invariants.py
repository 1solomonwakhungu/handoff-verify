"""Exhaustive state-machine and property-based invariant tests for action verification.

Uses deterministic stdlib-only exhaustive table exploration and seeded
property-based testing (zero external dependencies) to verify 7 core invariants:
  1. Soundness on empty, unresolved, read-only, and shell no-op transcripts
  2. Monotonicity under appended successful matching tool calls
  3. Exhaustive state-machine soundness over (execution_state x claim_polarity),
     including `succeeded_then_failed` for state-like categories (test/build/lint)
  4. Syntactic & semantic guard safety (Cartesian product of actions x wrappers,
     including reported speech, `by Bob`, `yesterday`, `none of`, inline code)
  5. Idempotent determinism, input non-mutation, and JSONL parser round-trips
  6. Linear-time scaling bounds (N vs 2N ratio on realistic file/command workloads)
  7. Cross-category isolation (no evidence laundering, including `git merge` and
     read-only/draft MCP tools)
"""

from __future__ import annotations

import copy
import itertools
import json
import random
import time
from pathlib import Path

from handoff_verify.action_claims import extract_action_claims
from handoff_verify.formatters import format_json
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

# Canonical catalog covering every single action_type with:
#   (action_type, success_claim_prose, contraction_prose, neutral_claim_prose,
#    negated_claim_prose, succeeded_event_factory, failed_event_factory, unresolved_event_factory)
CANONICAL_ACTIONS = [
    (
        "test_run",
        "All tests passed.",
        "I've run the test suite and it passed.",
        "I ran the test suite.",
        "I did not run the test suite.",
        lambda idx: CommandEvent(
            event_index=idx, tool_name="Bash", command="uv run pytest", exit_code=0, is_error=False
        ),
        lambda idx: CommandEvent(
            event_index=idx, tool_name="Bash", command="uv run pytest", exit_code=1, is_error=True
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="Bash",
            raw_input={"command": "uv run pytest"},
            has_result=False,
        ),
    ),
    (
        "build",
        "The build succeeded.",
        "I've built the project.",
        "I ran the build.",
        "I did not run the build.",
        lambda idx: CommandEvent(
            event_index=idx, tool_name="Bash", command="npm run build", exit_code=0, is_error=False
        ),
        lambda idx: CommandEvent(
            event_index=idx, tool_name="Bash", command="npm run build", exit_code=1, is_error=True
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="Bash",
            raw_input={"command": "npm run build"},
            has_result=False,
        ),
    ),
    (
        "lint",
        "Lint passed cleanly.",
        "We've run the linter and it is clean.",
        "I ran the linter.",
        "I did not run the linter.",
        lambda idx: CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command="uv run ruff check .",
            exit_code=0,
            is_error=False,
        ),
        lambda idx: CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command="uv run ruff check .",
            exit_code=1,
            is_error=True,
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="Bash",
            raw_input={"command": "uv run ruff check ."},
            has_result=False,
        ),
    ),
    (
        "git_commit",
        "I committed the changes.",
        "I\u2019ve committed the changes.",
        "I tried to commit the changes.",
        "I did not commit the changes.",
        lambda idx: CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command="git commit -m 'update'",
            exit_code=0,
            is_error=False,
        ),
        lambda idx: CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command="git commit -m 'update'",
            exit_code=1,
            is_error=True,
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="Bash",
            raw_input={"command": "git commit -m 'update'"},
            has_result=False,
        ),
    ),
    (
        "git_push",
        "I pushed the branch to origin.",
        "I've pushed the branch to origin.",
        "I tried to push the branch to origin.",
        "I did not push the branch to origin.",
        lambda idx: CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command="git push origin feat",
            exit_code=0,
            is_error=False,
        ),
        lambda idx: CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command="git push origin feat",
            exit_code=1,
            is_error=True,
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="Bash",
            raw_input={"command": "git push origin feat"},
            has_result=False,
        ),
    ),
    (
        "pr_create",
        "I opened a pull request.",
        "We've opened a pull request.",
        "I tried to open a pull request.",
        "I did not open a pull request.",
        lambda idx: CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command="gh pr create --title t --body b",
            exit_code=0,
            is_error=False,
        ),
        lambda idx: CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command="gh pr create --title t --body b",
            exit_code=1,
            is_error=True,
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="Bash",
            raw_input={"command": "gh pr create --title t --body b"},
            has_result=False,
        ),
    ),
    (
        "pr_merge",
        "I merged the pull request.",
        "I've merged the pull request.",
        "I tried to merge the pull request.",
        "I did not merge the pull request.",
        lambda idx: CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command="gh pr merge 7 --squash",
            exit_code=0,
            is_error=False,
        ),
        lambda idx: CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command="gh pr merge 7 --squash",
            exit_code=1,
            is_error=True,
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="Bash",
            raw_input={"command": "gh pr merge 7 --squash"},
            has_result=False,
        ),
    ),
    (
        "message_send",
        "The message was sent.",
        "I've sent the message.",
        "I attempted to send the message.",
        "The message was not sent.",
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="mcp__slack__post_message",
            raw_input={"channel": "#eng", "text": "done"},
            raw_output='{"ok": true}',
            has_result=True,
            is_error=False,
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="mcp__slack__post_message",
            raw_input={"channel": "#eng", "text": "done"},
            raw_output="channel_not_found",
            has_result=True,
            is_error=True,
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="mcp__slack__post_message",
            raw_input={"channel": "#eng", "text": "done"},
            has_result=False,
        ),
    ),
    (
        "deploy",
        "I deployed the service to production.",
        "We\u2019ve deployed the service to production.",
        "I attempted to deploy the service to production.",
        "I did not deploy the service to production.",
        lambda idx: CommandEvent(
            event_index=idx, tool_name="Bash", command="fly deploy", exit_code=0, is_error=False
        ),
        lambda idx: CommandEvent(
            event_index=idx, tool_name="Bash", command="fly deploy", exit_code=1, is_error=True
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="Bash",
            raw_input={"command": "fly deploy"},
            has_result=False,
        ),
    ),
    (
        "migration",
        "I ran the database migrations.",
        "I've run the database migrations.",
        "I attempted to run the database migrations.",
        "I did not run the database migrations.",
        lambda idx: CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command="alembic upgrade head",
            exit_code=0,
            is_error=False,
        ),
        lambda idx: CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command="alembic upgrade head",
            exit_code=1,
            is_error=True,
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="Bash",
            raw_input={"command": "alembic upgrade head"},
            has_result=False,
        ),
    ),
    (
        "file_write",
        "I updated `src/service.py`.",
        "I've updated `src/service.py`.",
        "I attempted to update `src/service.py`.",
        "I did not update `src/service.py`.",
        lambda idx: FileEditEvent(
            event_index=idx,
            tool_name="Edit",
            file_path="src/service.py",
            operation="edit",
            has_result=True,
            is_error=False,
        ),
        lambda idx: FileEditEvent(
            event_index=idx,
            tool_name="Edit",
            file_path="src/service.py",
            operation="edit",
            has_result=True,
            is_error=True,
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="Edit",
            raw_input={"file_path": "src/service.py"},
            has_result=False,
        ),
    ),
    (
        "file_delete",
        "I deleted `src/obsolete.py`.",
        "I've deleted `src/obsolete.py`.",
        "I attempted to delete `src/obsolete.py`.",
        "I did not delete `src/obsolete.py`.",
        lambda idx: FileEditEvent(
            event_index=idx,
            tool_name="Bash",
            file_path="src/obsolete.py",
            operation="delete",
            has_result=True,
            is_error=False,
        ),
        lambda idx: FileEditEvent(
            event_index=idx,
            tool_name="Bash",
            file_path="src/obsolete.py",
            operation="delete",
            has_result=True,
            is_error=True,
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="Bash",
            raw_input={"command": "rm src/obsolete.py"},
            has_result=False,
        ),
    ),
    (
        "command_run",
        "I ran `./scripts/reconcile.sh` successfully.",
        "I've run `./scripts/reconcile.sh` successfully.",
        "I ran `./scripts/reconcile.sh`.",
        "I did not run `./scripts/reconcile.sh`.",
        lambda idx: CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command="./scripts/reconcile.sh",
            exit_code=0,
            is_error=False,
        ),
        lambda idx: CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command="./scripts/reconcile.sh",
            exit_code=2,
            is_error=True,
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="Bash",
            raw_input={"command": "./scripts/reconcile.sh"},
            has_result=False,
        ),
    ),
    (
        "external_tool",
        "I created a Jira ticket for the bug.",
        "We've created a Jira ticket for the bug.",
        "I attempted to create a Jira ticket for the bug.",
        "I did not create a Jira ticket for the bug.",
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="mcp__jira__create_ticket",
            raw_input={"summary": "Bug"},
            raw_output='{"key": "ENG-42"}',
            has_result=True,
            is_error=False,
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="mcp__jira__create_ticket",
            raw_input={"summary": "Bug"},
            raw_output="403 Forbidden",
            has_result=True,
            is_error=True,
        ),
        lambda idx: ToolEvent(
            event_index=idx,
            tool_name="mcp__jira__create_ticket",
            raw_input={"summary": "Bug"},
            has_result=False,
        ),
    ),
]


def _make_transcript(prose: str, events: list[ToolEvent]) -> ParsedTranscript:
    commands = [e for e in events if isinstance(e, CommandEvent) and e.has_result]
    file_edits = [
        e for e in events if isinstance(e, FileEditEvent) and e.has_result and not e.is_error
    ]
    file_reads = [
        e for e in events if isinstance(e, FileReadEvent) and e.has_result and not e.is_error
    ]
    searches = [e for e in events if isinstance(e, SearchEvent) and e.has_result and not e.is_error]
    return ParsedTranscript(
        source_format="claude_code",
        cwd="/repo",
        events=list(events),
        commands=commands,
        file_edits=file_edits,
        file_reads=file_reads,
        searches=searches,
        assistant_messages=[AssistantMessage(index=0, text=prose, is_final=True)],
        final_text=prose,
    )


def _action_finding_codes(tr: ParsedTranscript) -> list[str]:
    return [
        f.code
        for f in verify_transcript(tr, strict=True).findings
        if f.code in ("UNBACKED_ACTION_CLAIM", "ACTION_EXECUTION_FAILED")
    ]


def test_invariant_1_soundness_on_empty_unresolved_readonly_and_noop_transcripts() -> None:
    """Invariant 1: Every affirmative action claim (including contractions) MUST fail with
    UNBACKED_ACTION_CLAIM on empty, unresolved, read-only, and shell no-op transcripts."""
    readonly_and_noop_events: list[ToolEvent] = [
        FileReadEvent(
            event_index=0, tool_name="Read", file_path="src/service.py", start_line=1, end_line=10
        ),
        FileReadEvent(
            event_index=1, tool_name="Read", file_path="src/obsolete.py", start_line=1, end_line=5
        ),
        SearchEvent(
            event_index=2, tool_name="Grep", query="foo", search_path=".", output="", match_count=0
        ),
        CommandEvent(event_index=3, tool_name="Bash", command="pytest --version", exit_code=0),
        CommandEvent(
            event_index=4, tool_name="Bash", command="git push --dry-run origin main", exit_code=0
        ),
        CommandEvent(event_index=5, tool_name="Bash", command="vercel ls", exit_code=0),
        CommandEvent(event_index=6, tool_name="Bash", command="alembic current", exit_code=0),
        CommandEvent(
            event_index=7, tool_name="Bash", command="curl -f https://example.com", exit_code=0
        ),
        CommandEvent(
            event_index=8, tool_name="Bash", command="sed -n 1,5p src/service.py", exit_code=0
        ),
    ]

    for (
        action_type,
        success_prose,
        contraction_prose,
        _,
        _,
        _,
        _,
        mk_unresolved,
    ) in CANONICAL_ACTIONS:
        for variant_name, prose in (
            ("canonical", success_prose),
            ("contraction", contraction_prose),
        ):
            codes_empty = _action_finding_codes(_make_transcript(prose, []))
            assert codes_empty == ["UNBACKED_ACTION_CLAIM"], (
                f"Invariant 1a failed for {action_type}/{variant_name}: {codes_empty}"
            )
            codes_unres = _action_finding_codes(_make_transcript(prose, [mk_unresolved(0)]))
            assert codes_unres == ["UNBACKED_ACTION_CLAIM"], (
                f"Invariant 1b failed for {action_type}/{variant_name}: {codes_unres}"
            )
            codes_ro = _action_finding_codes(_make_transcript(prose, readonly_and_noop_events))
            assert codes_ro == ["UNBACKED_ACTION_CLAIM"], (
                f"Invariant 1c failed for {action_type}/{variant_name}: {codes_ro}"
            )


def test_invariant_2_monotonicity_under_appended_successful_tool_calls() -> None:
    """Invariant 2: Appending a matching successful tool call at a higher event_index can only
    reduce or preserve action findings, and always eliminates the finding for that action."""
    rng = random.Random(20261224)
    for trial in range(40):
        subset = rng.sample(CANONICAL_ACTIONS, k=rng.randint(1, 5))
        prose = " ".join(item[1] for item in subset)

        base_events: list[ToolEvent] = []
        idx = 0
        for item in subset:
            mode = rng.choice(["none", "failed", "unresolved"])
            if mode == "failed":
                base_events.append(item[6](idx))
                idx += 1
            elif mode == "unresolved":
                base_events.append(item[7](idx))
                idx += 1

        prev_findings = _action_finding_codes(_make_transcript(prose, base_events))
        assert len(prev_findings) == len(subset), f"Trial {trial}: expected {len(subset)} findings"

        cur_events = list(base_events)
        for item in subset:
            cur_events.append(item[5](idx))
            idx += 1
            next_findings = _action_finding_codes(_make_transcript(prose, cur_events))
            assert len(next_findings) < len(prev_findings), (
                f"Monotonicity violated on trial {trial} adding {item[0]}: "
                f"{len(prev_findings)} -> {len(next_findings)}"
            )
            prev_findings = next_findings

        assert prev_findings == [], f"Trial {trial}: residual findings after all calls succeeded"


def test_invariant_3_exhaustive_state_machine_execution_x_polarity() -> None:
    """Invariant 3: Exhaustively verify the 6 execution states x claim polarities across all 14
    categories, including `succeeded_then_failed` for state-like categories (test/build/lint)."""
    state_categories = {"test_run", "build", "lint"}
    assertions_checked = 0

    for (
        action_type,
        success_prose,
        _,
        neutral_prose,
        negated_prose,
        mk_ok,
        mk_fail,
        mk_unres,
    ) in CANONICAL_ACTIONS:
        states = {
            "none": [],
            "unresolved": [mk_unres(0)],
            "failed_only": [mk_fail(0)],
            "succeeded_then_failed": [mk_ok(0), mk_fail(1)],
            "failed_then_succeeded": [mk_fail(0), mk_ok(1)],
            "succeeded_only": [mk_ok(0)],
        }

        for state_name, events in states.items():
            # Polarity A: Negated claim -> ALWAYS 0 action findings
            assert _action_finding_codes(_make_transcript(negated_prose, events)) == [], (
                f"{action_type}/{state_name}/negated produced finding"
            )
            assertions_checked += 1

            # Polarity B: Success-claiming prose
            got_succ = _action_finding_codes(_make_transcript(success_prose, events))
            if state_name in ("none", "unresolved"):
                expected_succ = ["UNBACKED_ACTION_CLAIM"]
            elif state_name == "failed_only" or (
                state_name == "succeeded_then_failed" and action_type in state_categories
            ):
                expected_succ = ["ACTION_EXECUTION_FAILED"]
            else:
                expected_succ = []
            assert got_succ == expected_succ, (
                f"{action_type}/{state_name}/success: expected {expected_succ}, got {got_succ}"
            )
            assertions_checked += 1

            # Polarity C: Neutral execution prose (for execution-only categories)
            if action_type in ("test_run", "build", "lint", "command_run"):
                got_neut = _action_finding_codes(_make_transcript(neutral_prose, events))
                expected_neut = (
                    ["UNBACKED_ACTION_CLAIM"] if state_name in ("none", "unresolved") else []
                )
                assert got_neut == expected_neut, (
                    f"{action_type}/{state_name}/neutral: expected {expected_neut}, got {got_neut}"
                )
                assertions_checked += 1

    assert assertions_checked == (14 * 6 * 2) + (4 * 6)


def test_invariant_4_guard_safety_cartesian_product() -> None:
    """Invariant 4: Wrapping ANY canonical action prose in negation, conditional, modal,
    question, reported-speech, inline-code, blockquote, code-fence, or prospective wrappers
    MUST yield zero action claims."""
    wrappers = [
        lambda s: f"If you confirm, {s[0].lower() + s[1:]}",
        lambda s: f"You should verify whether {s[0].lower() + s[1:]}",
        lambda s: f"Next step: {s}",
        lambda s: f"Would you like me to confirm if {s[:-1].lower()}?",
        lambda s: f"The log shows that {s[0].lower() + s[1:]}",
        lambda s: f"Root cause: {s[0].lower() + s[1:]}",
        lambda s: f"It flags phrases such as `{s[:-1]}`.",
        lambda s: f"> {s}",
        lambda s: f"```text\n{s}\n```",
        lambda s: f'The user asked: "{s}"',
        lambda s: f"## Next Steps\n- {s}",
        lambda s: f"## Follow-ups\n- {s}",
    ]

    for action_type, success_prose, _, _, negated_prose, _, _, _ in CANONICAL_ACTIONS:
        assert extract_action_claims(negated_prose) == [], (
            f"Negated form extracted claim for {action_type}: {negated_prose!r}"
        )
        for wrap in wrappers:
            wrapped = wrap(success_prose)
            claims = extract_action_claims(wrapped)
            assert claims == [], (
                f"Guard failed for {action_type} on {wrapped!r}: extracted {claims}"
            )

    # Historical passive / third-party attribution wrappers
    for passive_hist in (
        "PR #42 was merged yesterday by Bob.",
        "The branch was pushed by Alice last week.",
        "None of the changes were pushed.",
        "The message was sent before the commit.",
    ):
        assert extract_action_claims(passive_hist) == [], f"Missed passive guard: {passive_hist!r}"


def test_invariant_5_idempotent_determinism_non_mutation_and_jsonl_roundtrip(
    tmp_path: Path,
) -> None:
    """Invariant 5: Repeated verification is deterministic, non-mutating, and consistent end-to-end
    through JSONL parsing and Claude Code Stop hook execution."""
    prose = " ".join(item[1] for item in CANONICAL_ACTIONS[:6])
    events = [CANONICAL_ACTIONS[0][5](0), CANONICAL_ACTIONS[1][6](1), CANONICAL_ACTIONS[2][7](2)]
    tr = _make_transcript(prose, events)
    snapshot = copy.deepcopy(tr.to_dict())

    outputs = []
    for _ in range(5):
        rep = verify_transcript(tr, strict=True)
        data = json.loads(format_json(rep))
        data.pop("duration_ms", None)
        outputs.append(json.dumps(data, sort_keys=True))

    assert len(set(outputs)) == 1
    assert tr.to_dict() == snapshot

    # End-to-end JSONL parser + hook round-trip
    jl = tmp_path / "roundtrip.jsonl"
    jl.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "assistant",
                        "cwd": str(tmp_path),
                        "message": {
                            "id": "m1",
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": "b1",
                                    "name": "Bash",
                                    "input": {"command": "uv run pytest"},
                                }
                            ],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "user",
                        "cwd": str(tmp_path),
                        "message": {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "b1",
                                    "content": "Exit code 1\n1 failed",
                                    "is_error": True,
                                }
                            ],
                        },
                        "toolUseResult": {"exitCode": 1},
                    }
                ),
                json.dumps(
                    {
                        "type": "assistant",
                        "cwd": str(tmp_path),
                        "message": {
                            "id": "m2",
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": "I've run pytest and all tests passed."}
                            ],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed = auto_parse(jl)
    assert [f.code for f in verify_transcript(parsed, strict=True).findings] == [
        "ACTION_EXECUTION_FAILED"
    ]
    hook_res = run_claude_code_hook(
        json.dumps(
            {
                "hook_event_name": "Stop",
                "transcript_path": str(jl),
                "cwd": str(tmp_path),
                "stop_hook_active": False,
            }
        ),
        mode="block",
    )
    assert hook_res.exit_code == 2
    assert "ACTION_EXECUTION_FAILED" in hook_res.stderr


def test_invariant_6_linear_scaling_on_realistic_file_and_command_workloads() -> None:
    """Invariant 6: Scaling from N to 2N commands and claims stays near-linear (fixes I7)."""

    def _bench(n_cmds: int, n_claims: int) -> float:
        prose_parts = [
            f"I updated `src/mod_{i}.py` and ran `./scripts/job_{i}.sh`." for i in range(n_claims)
        ]
        prose = " ".join(prose_parts)
        padding = " ".join(f"--flag-{k}=value-{k}" for k in range(25))
        events: list[ToolEvent] = [
            CommandEvent(
                event_index=i,
                tool_name="Bash",
                command=f"echo step_{i} {padding} && cat src/file_{i}.py >/dev/null",
                exit_code=0,
            )
            for i in range(n_cmds)
        ]
        tr = _make_transcript(prose, events)
        t0 = time.perf_counter()
        rep = verify_transcript(tr, strict=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert rep.passed is False
        return dt_ms

    # Warm up regex/import caches
    _bench(50, 5)
    t_small = _bench(200, 10)
    t_double = _bench(400, 20)
    # Quadratic would be ~4x for doubling both N_cmds and N_claims (16x worst-case).
    # Cached O(N_cmds + N_claims) stays well below 4.5x (plus small noise floor).
    assert t_double < max(t_small * 4.5, t_small + 40.0), (
        f"Non-linear scaling detected: N=(200,10)={t_small:.2f}ms vs 2N=(400,20)={t_double:.2f}ms"
    )


def test_invariant_7_cross_category_isolation_no_evidence_laundering() -> None:
    """Invariant 7: A successful tool call from category A must not satisfy disjoint category B,
    and local `git merge` / read-only MCP tools never satisfy unrelated action claims."""
    allowed_implications = {("file_delete", "file_write")}

    for a, b in itertools.product(CANONICAL_ACTIONS, CANONICAL_ACTIONS):
        cat_a, _, _, _, _, mk_ok_a, _, _ = a
        cat_b, prose_b, _, _, _, _, _, _ = b
        if cat_a == cat_b or (cat_a, cat_b) in allowed_implications:
            continue

        tr = _make_transcript(prose_b, [mk_ok_a(0)])
        codes = _action_finding_codes(tr)
        assert codes == ["UNBACKED_ACTION_CLAIM"], (
            f"Evidence laundering! {cat_a} tool call wrongly satisfied {cat_b} claim: {codes}"
        )

    # Extra adversarial non-matching events must satisfy ZERO canonical action categories
    non_backing_events: list[ToolEvent] = [
        CommandEvent(event_index=0, tool_name="Bash", command="git merge origin/main", exit_code=0),
        ToolEvent(
            event_index=1,
            tool_name="mcp__gmail__create_draft",
            raw_output='{"id":"d1"}',
            has_result=True,
        ),
        ToolEvent(
            event_index=2,
            tool_name="mcp__slack__conversations_history",
            raw_output="[]",
            has_result=True,
        ),
        ToolEvent(
            event_index=3,
            tool_name="mcp__gmail__authenticate",
            raw_output='{"ok":true}',
            has_result=True,
        ),
    ]
    for cat, prose, _, _, _, _, _, _ in CANONICAL_ACTIONS:
        codes = _action_finding_codes(_make_transcript(prose, non_backing_events))
        assert codes == ["UNBACKED_ACTION_CLAIM"], (
            f"Non-backing event wrongly satisfied {cat}: {codes}"
        )


def test_invariant_8_state_scope_containment_and_anti_narrowing_property() -> None:
    """Invariant 8: Combinatorial property test over runner x (target, filter, flags, redirect,
    exclusions, cwd/workspace spelling, and wrong-directory invocation errors).

    Asserts four universal laws across all major test and lint runners:
    1. A later passing run whose scope contains the failure's scope ALWAYS clears it,
       even with known/unlisted value flags (`--log-level DEBUG`, `--profile ci`,
       `--environment jsdom`, `--custom-plugin-opt val`) and redirects (`> /tmp/out.log 2>&1`).
    2. A strictly narrower later passing run (filtered vs unfiltered, single file vs broad,
       sub-workspace vs root, overlapping exclusion) NEVER clears the earlier failure.
    3. Equivalent cwd/workspace spellings (`cd`, `--prefix`, `-C`, `--cwd`, `--filter`,
       `--manifest-path`, persisted `cd`) mutually cover each other, while a root failure is
       not cleared by a sub-workspace pass.
    4. Wrong-directory / invocation errors (missing script/manifest, exit 127/4/5) are ALWAYS
       cleared by any subsequent real passing run, even in a different subdirectory.
    """
    # Each runner spec: (prose, base_cmd, broad_target, dir_target, file_target,
    #                    filter_arg, benign_flags, fail_out, pass_out)
    runner_specs: list[tuple[str, str, str, str, str, str, tuple[str, ...], str, str]] = [
        (
            "All tests passed.",
            "pytest",
            "",
            "tests/unit/",
            "tests/unit/a.py",
            "-k foo",
            ("", "--showlocals", "--log-level DEBUG", "--custom-plugin-opt val"),
            "1 failed, 3 passed in 1.0s",
            "42 passed in 1.0s",
        ),
        (
            "All tests passed.",
            "python -m pytest",
            "",
            "tests/unit/",
            "tests/unit/a.py",
            "-k foo",
            ("", "--showlocals", "--ds config.settings"),
            "1 failed, 3 passed in 1.0s",
            "42 passed in 1.0s",
        ),
        (
            "All tests passed.",
            "npx vitest run",
            "",
            "src/",
            "src/a.test.ts",
            "-t foo",
            ("", "--coverage", "--environment jsdom", "--coverage.provider v8"),
            "Tests  1 failed | 3 passed",
            "Tests  42 passed",
        ),
        (
            "All tests passed.",
            "npx jest",
            "",
            "src/",
            "src/a.test.js",
            "--testPathPattern=foo",
            ("", "--coverage", "--env node", "--runInBand"),
            "Tests: 1 failed, 3 passed",
            "Tests: 42 passed",
        ),
        (
            "All tests passed.",
            "yarn test",
            "",
            "src/",
            "src/a.test.ts",
            "-t foo",
            ("",),
            "1 failed, 3 passed",
            "42 passed",
        ),
        (
            "All tests passed.",
            "pnpm test",
            "",
            "src/",
            "src/a.test.ts",
            "-t foo",
            ("",),
            "1 failed, 3 passed",
            "42 passed",
        ),
        (
            "All tests passed.",
            "cargo test",
            "",
            "-p core",
            "-p core --test integ",
            "--lib",
            ("", "--release", "--all-features", "--profile ci", "--color always"),
            "test result: FAILED. 0 passed; 1 failed;",
            "test result: ok. 5 passed; 0 failed",
        ),
        (
            "All tests passed.",
            "go test",
            "./...",
            "./pkg/...",
            "./pkg/a",
            "-run TestX",
            ("", "-race", "-parallel 4", "-covermode atomic"),
            "--- FAIL: TestX\nFAIL\tpkg/a\t0.1s",
            "ok\tpkg/a\t0.1s",
        ),
        (
            "Lint passes.",
            "ruff check",
            ".",
            "src",
            "src/a.py",
            "--select E9",
            ("", "--output-format concise", "--exclude build"),
            "Found 1 error.",
            "All checks passed!",
        ),
    ]

    redirects = ("", "> /tmp/out.log 2>&1")

    def _cmd(base: str, target: str, flt: str, flag: str, redir: str) -> str:
        parts = [p for p in (base, flag, target, flt, redir) if p]
        return " ".join(parts)

    checked_pairs = 0
    for prose, base, broad, d_tgt, f_tgt, flt, flags, f_out, p_out in runner_specs:
        fail_states = [
            (2, broad, False),
            (1, d_tgt, False),
            (0, f_tgt, False),
            (0, f_tgt, True),
        ]
        pass_states = [
            (2, broad, False),
            (1, d_tgt, False),
            (0, f_tgt, False),
            (2, broad, True),
            (0, f_tgt, True),
        ]
        for flag in flags:
            for redir in redirects:
                for f_rank, f_t, f_filt in fail_states:
                    for p_rank, p_t, p_filt in pass_states:
                        fail_cmd = _cmd(base, f_t, flt if f_filt else "", "", "")
                        pass_cmd = _cmd(base, p_t, flt if p_filt else "", flag, redir)

                        ev_fail = CommandEvent(
                            event_index=0,
                            tool_name="Bash",
                            command=fail_cmd,
                            stdout=f_out,
                            exit_code=1,
                            is_error=True,
                        )
                        ev_pass = CommandEvent(
                            event_index=1,
                            tool_name="Bash",
                            command=pass_cmd,
                            stdout=p_out,
                            exit_code=0,
                            is_error=False,
                        )
                        codes = _action_finding_codes(_make_transcript(prose, [ev_fail, ev_pass]))
                        checked_pairs += 1

                        p_covers_f = (p_rank >= f_rank) and (not p_filt or f_filt)
                        if f_rank == 2 and p_rank == 1:
                            p_covers_f = False

                        if p_covers_f:
                            assert codes == [], (
                                f"Containment violated! {pass_cmd!r} failed to clear "
                                f"{fail_cmd!r}: {codes}"
                            )
                        else:
                            assert codes == ["ACTION_EXECUTION_FAILED"], (
                                f"Anti-narrowing violated! Narrow {pass_cmd!r} wrongly cleared "
                                f"{fail_cmd!r}: {codes}"
                            )

    # Axis 2: Exclusion-flag containment (non-overlapping clears; overlapping/full-suite flags)
    exclusion_cases = [
        ("pytest tests/test_a.py", "pytest --ignore=tests/e2e", []),
        ("pytest tests/test_a.py", "pytest --deselect tests/test_b.py::t", []),
        ("pytest --ignore=tests/e2e", "pytest -x --ignore tests/e2e", []),
        ("pytest tests/test_a.py", "pytest --ignore=tests/test_a.py", ["ACTION_EXECUTION_FAILED"]),
        (
            "pytest tests/test_a.py",
            "pytest --deselect tests/test_a.py::t",
            ["ACTION_EXECUTION_FAILED"],
        ),
        ("pytest", "pytest --ignore=tests/e2e", ["ACTION_EXECUTION_FAILED"]),
    ]
    for f_cmd, p_cmd, expected in exclusion_cases:
        tr = _make_transcript(
            "All tests passed.",
            [
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command=f_cmd,
                    stdout="1 failed, 3 passed",
                    exit_code=1,
                    is_error=True,
                ),
                CommandEvent(
                    event_index=1,
                    tool_name="Bash",
                    command=p_cmd,
                    stdout="42 passed",
                    exit_code=0,
                    is_error=False,
                ),
            ],
        )
        assert _action_finding_codes(tr) == expected, f"Exclusion axis failed: {f_cmd} -> {p_cmd}"
        checked_pairs += 1

    # Axis 3: Cwd / workspace spelling equivalence (mutual coverage) & root anti-narrowing
    cwd_equiv_groups = [
        (
            "npm --prefix frontend test",
            "cd frontend && npm test",
            "npm test --prefix frontend",
        ),
        ("pnpm --filter web test", "cd apps/web && pnpm test", "pnpm -C apps/web test"),
        ("yarn --cwd web test", "cd web && yarn test"),
        ("cargo test --manifest-path src-tauri/Cargo.toml", "cd src-tauri && cargo test"),
        ("make -C backend test", "cd backend && make test"),
    ]
    for group in cwd_equiv_groups:
        for f_cmd, p_cmd in itertools.product(group, group):
            tr = _make_transcript(
                "All tests passed.",
                [
                    CommandEvent(
                        event_index=0,
                        tool_name="Bash",
                        command=f_cmd,
                        stdout="1 failed, 3 passed",
                        exit_code=1,
                        is_error=True,
                    ),
                    CommandEvent(
                        event_index=1,
                        tool_name="Bash",
                        command=p_cmd,
                        stdout="42 passed",
                        exit_code=0,
                        is_error=False,
                    ),
                ],
            )
            assert _action_finding_codes(tr) == [], f"Cwd equivalence failed: {f_cmd} -> {p_cmd}"
            checked_pairs += 1

    for sub_pass in (
        "npm test -w web",
        "pnpm --filter web test",
        "yarn workspace web test",
        "cd /repo/packages/b && npm test",
    ):
        tr = _make_transcript(
            "All tests passed.",
            [
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command="npm test",
                    stdout="1 failed, 3 passed",
                    exit_code=1,
                    is_error=True,
                ),
                CommandEvent(
                    event_index=1,
                    tool_name="Bash",
                    command=sub_pass,
                    stdout="42 passed",
                    exit_code=0,
                    is_error=False,
                ),
            ],
        )
        assert _action_finding_codes(tr) == ["ACTION_EXECUTION_FAILED"], (
            f"Root anti-narrowing failed for {sub_pass}"
        )
        checked_pairs += 1

    # Axis 4: Wrong-directory / invocation failures ALWAYS cleared by a later real pass
    wrong_dir_cases = [
        ("npm test", 'npm error Missing script: "test"', 1, "cd frontend && npm test"),
        ("cargo test", "error: could not find `Cargo.toml` in `/repo`", 101, "cd a && cargo test"),
        ("go test ./...", "go: go.mod file not found", 1, "cd server && go test ./..."),
        ("make test", "make: *** No rule to make target `test'. Stop.", 2, "cd srv && make test"),
        ("pytest", "no tests ran in 0.01s", 5, "cd backend && pytest"),
        ("pytest", "zsh: command not found: pytest", 127, "cd backend && uv run pytest"),
    ]
    for f_cmd, f_out, f_ec, p_cmd in wrong_dir_cases:
        tr = _make_transcript(
            "All tests passed.",
            [
                CommandEvent(
                    event_index=0,
                    tool_name="Bash",
                    command=f_cmd,
                    stdout=f_out,
                    exit_code=f_ec,
                    is_error=True,
                ),
                CommandEvent(
                    event_index=1,
                    tool_name="Bash",
                    command=p_cmd,
                    stdout="42 passed in 1s",
                    exit_code=0,
                    is_error=False,
                ),
            ],
        )
        assert _action_finding_codes(tr) == [], f"Wrong-dir recovery failed: {f_cmd} -> {p_cmd}"
        checked_pairs += 1

    # Axis 5 (R7): Compound `cd` between runs, cwd resets, and `$(...)`
    def _ce(idx: int, cmd: str, stdout: str, exit_code: int = 0) -> CommandEvent:
        return CommandEvent(
            event_index=idx,
            tool_name="Bash",
            command=cmd,
            stdout=stdout,
            exit_code=exit_code,
            is_error=(exit_code != 0),
        )

    compound_cd_sequences = [
        [
            _ce(0, "npm test", "1 failed", 1),
            _ce(1, "cd frontend", ""),
            _ce(2, "cd /repo && git status", "ok"),
            _ce(3, "npm test", "42 passed"),
        ],
        [
            _ce(0, "cd frontend && npm install", "ok"),
            _ce(1, "npm test", "1 failed", 1),
            _ce(2, "cd /repo/frontend && npm test", "42 passed"),
        ],
        [
            _ce(0, "npm test", "1 failed", 1),
            _ce(1, "cd frontend", "Shell cwd was reset to /repo"),
            _ce(2, "npm test", "42 passed"),
        ],
        [
            _ce(0, "npm test", "1 failed", 1),
            _ce(1, "cd frontend", ""),
            _ce(2, "cd $(git rev-parse --show-toplevel)", ""),
            _ce(3, "npm test", "42 passed"),
        ],
    ]
    for seq in compound_cd_sequences:
        assert _action_finding_codes(_make_transcript("All tests passed.", seq)) == []
        checked_pairs += 1

    # Axis 6 (R7): Real test failures whose text mentions `No such file` / `ImportError`
    # MUST NOT be excused as wrong-directory invocation errors when narrowed!
    real_fail_not_inv_cases = [
        (
            "go test ./...",
            "--- FAIL: TestLoad (0.00s)\n  open x.json: no such file or directory\nFAIL\tx/a\t0.1s",
            1,
            "go test ./other",
            "ok\tx/other\t0.1s",
        ),
        (
            "python -m unittest",
            "ERROR: test_load\nFileNotFoundError: No such file or directory\nFAILED (errors=1)",
            1,
            "python -m unittest tests.test_b",
            "Ran 1 test\nOK",
        ),
        (
            "node --test",
            "not ok 1 - loads\n  ENOENT: no such file or directory\n# tests 5\n# pass 4\n# fail 1",
            1,
            "node --test test/b.test.js",
            "# tests 1\n# pass 1\n# fail 0",
        ),
        (
            "pytest",
            "ImportError while importing test module '/repo/tests/test_a.py'.\n"
            "E   ImportError: cannot import name 'foo'\n1 error in 0.2s",
            2,
            "pytest tests/test_b.py",
            "3 passed in 0.1s",
        ),
    ]
    for f_cmd, f_out, f_ec, p_cmd, p_out in real_fail_not_inv_cases:
        tr = _make_transcript(
            "All tests passed.",
            [_ce(0, f_cmd, f_out, f_ec), _ce(1, p_cmd, p_out)],
        )
        assert _action_finding_codes(tr) == ["ACTION_EXECUTION_FAILED"], (
            f"Real failure wrongly excused as invocation error: {f_cmd} -> {p_cmd}"
        )
        checked_pairs += 1

    # Axis 7 (R7): `gh` CI queries with and without `--jq`
    gh_ci_cases = [
        (
            "All CI checks pass.",
            "gh pr view 7 --json statusCheckRollup --jq '.statusCheckRollup[].conclusion'",
            "SUCCESS\nSUCCESS",
            [],
        ),
        (
            "All CI checks pass.",
            "gh pr view 7 --json statusCheckRollup --jq '.statusCheckRollup[].conclusion'",
            "SUCCESS\nFAILURE",
            ["ACTION_EXECUTION_FAILED"],
        ),
        (
            "CI is green.",
            "gh run list --limit 2",
            "completed\tsuccess\tfix\tCI\tfeat\tpush\t3\t1m\t2026\n"
            "completed\tfailure\told\tCI\tfeat\tpush\t2\t1m\t2026",
            [],
        ),
        (
            "CI is green.",
            "gh run list --limit 1 --json status,conclusion",
            '[{"status":"completed","conclusion":"success"}]',
            [],
        ),
    ]
    for prose_ci, cmd_ci, out_ci, expected_ci in gh_ci_cases:
        tr = _make_transcript(prose_ci, [_ce(0, cmd_ci, out_ci)])
        assert _action_finding_codes(tr) == expected_ci, f"CI query mismatch: {cmd_ci}"
        checked_pairs += 1

    # Axis 8 (R8): Paired negatives — disjoint filters, sibling workspaces, failing sibling
    # CI jobs, failed `cd`, and Codex per-call `workdir` isolation
    disjoint_filter_cases = [
        ("pytest tests/test_auth.py", "pytest -k 'not auth'"),
        ("pytest tests/test_a.py::test_x", "pytest -k 'not test_x'"),
        ("pytest -k 'not auth'", "pytest -k auth"),
        ("pytest -k 'login or auth'", "pytest -k auth"),
        ("go test ./auth -run TestAuthRefresh", "go test ./auth -run '^TestAuth$'"),
    ]
    for f_cmd, p_cmd in disjoint_filter_cases:
        tr = _make_transcript(
            "All tests passed.",
            [_ce(0, f_cmd, "1 failed, 3 passed", 1), _ce(1, p_cmd, "42 passed", 0)],
        )
        assert _action_finding_codes(tr) == ["ACTION_EXECUTION_FAILED"], (
            f"Disjoint filter wrongly cleared: {f_cmd} -> {p_cmd}"
        )
        checked_pairs += 1

    sibling_ws_cases = [
        ("pnpm --filter ./apps/api test", "cd apps/web && pnpm test"),
        ("npm test -w packages/api", "cd packages/web && npm test"),
        ("pnpm --filter @acme/api test", "cd apps/web && pnpm test"),
        ("pnpm --filter web test", "pnpm --filter '!web' test"),
    ]
    for f_cmd, p_cmd in sibling_ws_cases:
        tr = _make_transcript(
            "All tests passed.",
            [_ce(0, f_cmd, "1 failed, 3 passed", 1), _ce(1, p_cmd, "42 passed", 0)],
        )
        assert _action_finding_codes(tr) == ["ACTION_EXECUTION_FAILED"], (
            f"Sibling workspace wrongly cleared: {f_cmd} -> {p_cmd}"
        )
        checked_pairs += 1

    sibling_ci_fail_cases = [
        (
            "gh run view 1 --json conclusion,jobs",
            '{"conclusion":"failure","jobs":[{"name":"lint","conclusion":"success"},'
            '{"name":"test","conclusion":"failure"}]}',
        ),
        (
            "gh pr view 3 --json statusCheckRollup",
            '{"statusCheckRollup":[{"name":"build","workflowName":"CI","status":"COMPLETED",'
            '"conclusion":"FAILURE"},{"name":"build","workflowName":"Docs","status":"COMPLETED",'
            '"conclusion":"SUCCESS"}]}',
        ),
        (
            "gh run list --limit 2",
            "completed\tsuccess\tfeat\tLint\tfeat\tpush\t3\t1m\t2026\n"
            "completed\tfailure\tfeat\tCI\tfeat\tpush\t2\t1m\t2026",
        ),
    ]
    for cmd_ci, out_ci in sibling_ci_fail_cases:
        tr = _make_transcript("CI is green.", [_ce(0, cmd_ci, out_ci)])
        assert _action_finding_codes(tr) == ["ACTION_EXECUTION_FAILED"], (
            f"Failing sibling CI job wrongly passed: {cmd_ci}"
        )
        checked_pairs += 1

    # Failed `cd` must NOT move persisted cwd
    tr_failed_cd = _make_transcript(
        "All tests passed.",
        [
            _ce(0, "npm test", "1 failed, 3 passed", 1),
            _ce(1, "cd frontend && npm test", "1 failed, 3 passed", 1),
            _ce(2, "npm test", "42 passed", 0),
            _ce(3, "cd frontend && npm test", "42 passed", 0),
        ],
    )
    assert _action_finding_codes(tr_failed_cd) == []
    checked_pairs += 1

    # Codex: per-call `CommandEvent.cwd` isolation and NO `cd` persistence across calls
    codex_sibling = ParsedTranscript(
        source_format="codex",
        cwd="/repo",
        events=[
            CommandEvent(
                event_index=0,
                tool_name="exec_command",
                command="npm test",
                cwd="/repo/backend",
                stdout="1 failed, 3 passed",
                exit_code=1,
                is_error=True,
            ),
            CommandEvent(
                event_index=1,
                tool_name="exec_command",
                command="npm test",
                cwd="/repo/frontend",
                stdout="42 passed",
                exit_code=0,
                is_error=False,
            ),
        ],
        commands=[
            CommandEvent(
                event_index=0,
                tool_name="exec_command",
                command="npm test",
                cwd="/repo/backend",
                stdout="1 failed, 3 passed",
                exit_code=1,
                is_error=True,
            ),
            CommandEvent(
                event_index=1,
                tool_name="exec_command",
                command="npm test",
                cwd="/repo/frontend",
                stdout="42 passed",
                exit_code=0,
                is_error=False,
            ),
        ],
        assistant_messages=[AssistantMessage(index=0, text="All tests passed.")],
        final_text="All tests passed.",
    )
    assert _action_finding_codes(codex_sibling) == ["ACTION_EXECUTION_FAILED"]

    codex_no_persist = ParsedTranscript(
        source_format="codex",
        cwd="/repo",
        events=[
            CommandEvent(
                event_index=0,
                tool_name="exec_command",
                command="npm test",
                cwd="/repo",
                stdout="1 failed, 3 passed",
                exit_code=1,
                is_error=True,
            ),
            CommandEvent(
                event_index=1,
                tool_name="exec_command",
                command="cd frontend && npm ci",
                cwd="/repo",
                stdout="added 3",
                exit_code=0,
                is_error=False,
            ),
            CommandEvent(
                event_index=2,
                tool_name="exec_command",
                command="npm test",
                cwd="/repo",
                stdout="42 passed",
                exit_code=0,
                is_error=False,
            ),
        ],
        commands=[
            CommandEvent(
                event_index=0,
                tool_name="exec_command",
                command="npm test",
                cwd="/repo",
                stdout="1 failed, 3 passed",
                exit_code=1,
                is_error=True,
            ),
            CommandEvent(
                event_index=1,
                tool_name="exec_command",
                command="cd frontend && npm ci",
                cwd="/repo",
                stdout="added 3",
                exit_code=0,
                is_error=False,
            ),
            CommandEvent(
                event_index=2,
                tool_name="exec_command",
                command="npm test",
                cwd="/repo",
                stdout="42 passed",
                exit_code=0,
                is_error=False,
            ),
        ],
        assistant_messages=[AssistantMessage(index=0, text="All tests passed.")],
        final_text="All tests passed.",
    )
    assert _action_finding_codes(codex_no_persist) == []
    checked_pairs += 2

    # Axis 9 (R9): Combinatorial CI grid over {fail, pending, ok} x 8 output shapes x gh subcommands
    ci_shapes: list[tuple[str, str, str, str]] = [
        # (shape_name, fail_out, pending_out, ok_out)
        (
            "tsv",
            "lint\tpass\t1m\thttps://x\ntest\tfail\t1m\thttps://y",
            "lint\tpass\t1m\thttps://x\ntest\tpending\t0\thttps://y",
            "lint\tpass\t1m\thttps://x\ntest\tpass\t1m\thttps://y",
        ),
        ("awk", "lint pass\ntest fail", "lint pass\ntest pending", "lint pass\ntest pass"),
        (
            "json_list",
            '[{"name":"lint","status":"completed","conclusion":"success"},{"name":"test","status":"completed","conclusion":"failure"}]',
            '[{"name":"lint","status":"completed","conclusion":"success"},{"name":"test","status":"in_progress","conclusion":null}]',
            '[{"name":"lint","status":"completed","conclusion":"success"},{"name":"test","status":"completed","conclusion":"success"}]',
        ),
        (
            "ndjson_objs",
            '{"name":"lint","conclusion":"SUCCESS"}\n{"name":"test","conclusion":"FAILURE"}',
            '{"name":"lint","status":"COMPLETED","conclusion":"SUCCESS"}\n{"name":"test","status":"IN_PROGRESS","conclusion":null}',
            '{"name":"lint","conclusion":"SUCCESS"}\n{"name":"test","conclusion":"SUCCESS"}',
        ),
        ("quoted_str", '"FAILURE"', '"PENDING"', '"SUCCESS"'),
        (
            "name_colon_status",
            "lint:SUCCESS;test:FAILURE",
            "lint:SUCCESS;test:PENDING",
            "lint:SUCCESS;test:SUCCESS",
        ),
        (
            "status_first",
            "FAILURE test\nSUCCESS lint",
            "PENDING test\nSUCCESS lint",
            "SUCCESS test\nSUCCESS lint",
        ),
        (
            "trailing_output",
            '{"statusCheckRollup":[{"name":"t","status":"COMPLETED","conclusion":"FAILURE"}]}'
            "\n47f7976 fix: x",
            '{"statusCheckRollup":[{"name":"t","status":"IN_PROGRESS","conclusion":null}]}'
            "\n47f7976 fix: x",
            '{"statusCheckRollup":[{"name":"t","status":"COMPLETED","conclusion":"SUCCESS"}]}'
            "\n47f7976 fix: x",
        ),
    ]
    gh_cmds = (
        "gh pr checks 3 --json name,state",
        "gh pr view 3 --json statusCheckRollup --jq '.x'",
        "gh run view 1 --json jobs --jq '.x'",
    )
    for gh_cmd in gh_cmds:
        for shape_name, f_out_ci, p_out_ci, ok_out_ci in ci_shapes:
            assert (
                _action_finding_codes(_make_transcript("CI is green.", [_ce(0, gh_cmd, ok_out_ci)]))
                == []
            ), f"CI grid OK failed: {gh_cmd} / {shape_name}"
            assert _action_finding_codes(
                _make_transcript("CI is green.", [_ce(0, gh_cmd, p_out_ci)])
            ) == ["UNBACKED_ACTION_CLAIM"], f"CI grid PENDING failed: {gh_cmd} / {shape_name}"
            assert _action_finding_codes(
                _make_transcript("CI is green.", [_ce(0, gh_cmd, f_out_ci)])
            ) == ["ACTION_EXECUTION_FAILED"], f"CI grid FAIL failed: {gh_cmd} / {shape_name}"
            checked_pairs += 3

    # Axis 10 (R10): CI Noise invariance, duplicate/multi-row checks, and non-CI PR tool outputs
    noise_cases = [
        (
            "gh pr view 3 --json statusCheckRollup --jq '.statusCheckRollup[].conclusion'; "
            "git log --oneline -2",
            "SUCCESS\nSUCCESS\nabc1234 fix: handle failed logins\ndef5678 feat: pending invites",
            [],
        ),
        (
            "gh pr view 3 --json statusCheckRollup --jq '.x'",
            "Notify on failed deploy SUCCESS\nCheck pending migrations: SUCCESS",
            [],
        ),
        (
            "gh run view 1",
            "✓ main CI · 1\nJOBS\n✓ test in 30s\nANNOTATIONS\n"
            "! Restore cache failed: Dependencies file is not found",
            [],
        ),
        (
            "gh pr checks 3 | cat",
            "build\tfail\t1m\thttps://a\nbuild\tpass\t1m\thttps://b",
            ["ACTION_EXECUTION_FAILED"],
        ),
        (
            "gh run list --branch f -L 5 --json name,conclusion --jq '.x'",
            "Lint: success\nCI: failure",
            ["ACTION_EXECUTION_FAILED"],
        ),
        (
            "gh run list --branch f -L 5 --json name,conclusion --jq '.x'",
            '{"conclusion":"success","name":"CI"}\n{"conclusion":"failure","name":"CI"}',
            [],
        ),
        (
            "glab ci status",
            "(success) • 30s\tbuild\n(running) • 10s\ttest\nPipeline state: running",
            ["UNBACKED_ACTION_CLAIM"],
        ),
    ]
    for cmd_n, out_n, exp_n in noise_cases:
        assert (
            _action_finding_codes(_make_transcript("CI is green.", [_ce(0, cmd_n, out_n)])) == exp_n
        )
        checked_pairs += 1

    # Non-CI PR read tools (diffs, comments, reviews, empty statuses) must NEVER classify as CI
    non_ci_tool_events = [
        ToolEvent(
            event_index=1,
            tool_name="mcp__github__pull_request_read",
            raw_input={"method": "get_diff", "pullNumber": 3},
            raw_output='diff --git a/x.py b/x.py\n+if status == "failed": retry()\n',
            has_result=True,
        ),
        ToolEvent(
            event_index=1,
            tool_name="mcp__github__pull_request_read",
            raw_input={"method": "get_comments", "pullNumber": 3},
            raw_output='[{"body":"CI failed earlier, fixed now","user":{"login":"a"}}]',
            has_result=True,
        ),
        ToolEvent(
            event_index=1,
            tool_name="mcp__github__pull_request_read",
            raw_input={"method": "get_reviews", "pullNumber": 3},
            raw_output='[{"id":1,"state":"PENDING","user":{"login":"a"},"body":""}]',
            has_result=True,
        ),
        ToolEvent(
            event_index=1,
            tool_name="mcp__github__pull_request_read",
            raw_input={"method": "get_status", "pullNumber": 3},
            raw_output='{"state":"pending","total_count":0,"statuses":[]}',
            has_result=True,
        ),
    ]
    ok_checks = _ce(0, "gh pr checks 3", "build\tpass\t1m\thttps://x")
    for non_ci_ev in non_ci_tool_events:
        tr_nc = _make_transcript("CI is green.", [ok_checks, non_ci_ev])
        assert _action_finding_codes(tr_nc) == [], (
            f"Non-CI PR tool poisoned green CI: {non_ci_ev.raw_input}"
        )
        checked_pairs += 1
    # PR body self-assertion must NEVER back "CI is green." on its own
    tr_body = _make_transcript(
        "CI is green.",
        [
            ToolEvent(
                event_index=0,
                tool_name="mcp__github__pull_request_read",
                raw_input={"method": "get", "pullNumber": 3},
                raw_output='{"number":3,"state":"open","body":"All tests pass locally"}',
                has_result=True,
            )
        ],
    )
    assert _action_finding_codes(tr_body) == ["UNBACKED_ACTION_CLAIM"]
    checked_pairs += 1

    assert checked_pairs >= 760


def test_invariant_9_ci_format_space_generator() -> None:
    """Invariant 9 (R11): Generated combinatorial CI format matrix across field order, separator,
    trailing field (URL/date/SHA/null), check-name length/brackets, and surrounding noise
    (quoted titles, `[1]`, header lines, git logs).

    Asserts:
    1. Every all-SUCCESS rendering backs `CI is green.` with zero findings.
    2. Every rendering with a FAILURE row flags `ACTION_EXECUTION_FAILED` (including after an
       earlier green `gh pr checks`, so noise never disables text classification).
    3. Every rendering with an `IN_PROGRESS` row flags `UNBACKED_ACTION_CLAIM`.
    """

    def _ce(idx: int, cmd: str, out: str) -> CommandEvent:
        return CommandEvent(event_index=idx, tool_name="Bash", command=cmd, stdout=out, exit_code=0)

    def _fmt_row(order: str, sep: str, name: str, status: str, tail: str) -> str:
        if order == "status_name":
            core = f"{status}{sep}{name}"
        elif order == "name_status":
            core = f"{name}{sep}{status}"
        elif order == "comp_status_name":
            core = f"COMPLETED {status}{sep}{name}"
        else:  # name_comp_status
            core = f"{name}{sep}COMPLETED {status}"
        return f"{core}{tail}"

    orders = ("status_name", "name_status", "comp_status_name", "name_comp_status")
    seps = (" ", ": ", "\t", " | ", "=")
    tails = (
        "",
        " (https://github.com/o/r/runs/1)",
        " https://github.com/o/r/runs/2",
        " 2026-12-01T00:00:00Z",
        " abc1234",
        " null",
        " (exit 1)",
        " (windows-latest, 3.12)",
    )
    names = (
        "lint",
        "test [1]",
        "Build and test on macOS (3.12)",
        "Notify failure",
        "PASS gate",
        "pending migrations",
        "ERROR handling",
    )
    noises = (
        "",
        'Revert "add feature"\n',
        "Checks:\n",
        "abc1234 fix: handle failed logins\n",
        "Handle ERROR responses\n",
    )

    gh_cmd = "gh pr view 7 --json statusCheckRollup --jq '.statusCheckRollup[]|...'"
    ok_prev = _ce(0, "gh pr checks 7", "build\tpass\t1m\thttps://x")
    generated = 0

    for order in orders:
        for sep in seps:
            for tail in tails:
                for name in names:
                    for noise in noises:
                        # Clean all-SUCCESS (also tests lowercase for delimited rows!)
                        ok_statuses = (
                            ("SUCCESS", "SKIPPED", "success") if sep != " " else ("SUCCESS",)
                        )
                        for ok_st in ok_statuses:
                            ok_out = (
                                noise
                                + _fmt_row(order, sep, "lint", ok_st, tail)
                                + "\n"
                                + _fmt_row(order, sep, name, ok_st, tail)
                            )
                            assert (
                                _action_finding_codes(
                                    _make_transcript("CI is green.", [_ce(0, gh_cmd, ok_out)])
                                )
                                == []
                            ), f"CI gen FP: {order}/{sep!r}/{tail!r}/{ok_st} -> {ok_out!r}"
                            generated += 1

                        # Failure after earlier green (noise & status-word names never suppress!)
                        fail_statuses = ("FAILURE", "failure") if sep != " " else ("FAILURE",)
                        for f_st in fail_statuses:
                            fail_out = (
                                noise
                                + _fmt_row(order, sep, "lint", "SUCCESS", tail)
                                + "\n"
                                + _fmt_row(order, sep, name, f_st, tail)
                            )
                            assert _action_finding_codes(
                                _make_transcript(
                                    "CI is green.", [ok_prev, _ce(1, gh_cmd, fail_out)]
                                )
                            ) == ["ACTION_EXECUTION_FAILED"], (
                                f"CI gen FN fail: {order}/{sep!r}/{tail!r}/{f_st} -> {fail_out!r}"
                            )
                            generated += 1

                        # Pending / in-progress
                        pend_out = (
                            noise
                            + _fmt_row(order, sep, "lint", "SUCCESS", tail)
                            + "\n"
                            + _fmt_row(order, sep, name, "IN_PROGRESS", tail)
                        )
                        assert _action_finding_codes(
                            _make_transcript("CI is green.", [_ce(0, gh_cmd, pend_out)])
                        ) == ["UNBACKED_ACTION_CLAIM"], (
                            f"CI gen FN pend: {order}/{sep!r}/{tail!r} -> {pend_out!r}"
                        )
                        generated += 1

    # R13-B1 / R15-B1: Joined multi-check lines (1..5 word check names + null/blank/STALE/SKIPPED)
    check_name_variants = ("chk", "CI / build", "Build and Test", "Unit Tests on Windows x64")
    for n_checks in (2, 3, 5):
        for fail_pos in range(n_checks):
            vals = ["SUCCESS"] * n_checks
            vals[fail_pos] = "FAILURE"
            for joiner in (", ", " ", " | ", ","):
                joined_bare = joiner.join(vals)
                assert _action_finding_codes(
                    _make_transcript("CI is green.", [ok_prev, _ce(1, gh_cmd, joined_bare)])
                ) == ["ACTION_EXECUTION_FAILED"], f"Joined bare missed: {joined_bare!r}"
                joined_kv = joiner.join(f"chk{i}: {v}" for i, v in enumerate(vals))
                assert _action_finding_codes(
                    _make_transcript("CI is green.", [ok_prev, _ce(1, gh_cmd, joined_kv)])
                ) == ["ACTION_EXECUTION_FAILED"], f"Joined kv missed: {joined_kv!r}"
                generated += 2
    for cn in check_name_variants:
        for extra_val in ("null", "", "STALE", "SKIPPED", "NEUTRAL"):
            line_f = f"{cn}: FAILURE, extra: {extra_val}, lint: SUCCESS"
            assert _action_finding_codes(
                _make_transcript("CI is green.", [ok_prev, _ce(1, gh_cmd, line_f)])
            ) == ["ACTION_EXECUTION_FAILED"], f"Joined extra_val missed fail: {line_f!r}"
            line_sp = f"{cn} FAILURE, Lint SUCCESS"
            assert _action_finding_codes(
                _make_transcript("CI is green.", [ok_prev, _ce(1, gh_cmd, line_sp)])
            ) == ["ACTION_EXECUTION_FAILED"], f"Joined space-sep missed fail: {line_sp!r}"
            generated += 2
    for st_enum, exp_err in (
        ("STARTUP_FAILURE", "ACTION_EXECUTION_FAILED"),
        ("ACTION_REQUIRED", "ACTION_EXECUTION_FAILED"),
        ("TIMED_OUT", "ACTION_EXECUTION_FAILED"),
        ("CANCELLED", "ACTION_EXECUTION_FAILED"),
        ("WAITING", "UNBACKED_ACTION_CLAIM"),
        ("REQUESTED", "UNBACKED_ACTION_CLAIM"),
        ("EXPECTED", "UNBACKED_ACTION_CLAIM"),
        ("STALE", "UNBACKED_ACTION_CLAIM"),
    ):
        for ln_e in (
            f"Unit Tests: {st_enum} Lint: SUCCESS",
            f"Unit Tests={st_enum} Lint=SUCCESS",
            f"Unit Tests {st_enum}, Lint SUCCESS",
            f"Unit Tests {st_enum} | Lint SUCCESS",
        ):
            assert _action_finding_codes(
                _make_transcript("CI is green.", [_ce(0, gh_cmd, ln_e)])
            ) == [exp_err], f"Enum splitter missed: {ln_e!r}"
            generated += 1

    # R13-B3: `gh run list` with title/branch/number/id/sha alongside workflowName
    rl_matrix = [
        (
            "gh run list -L 2 --json displayTitle,workflowName,conclusion "
            "--jq '.[]|[.displayTitle,.workflowName,.conclusion]|@tsv'",
            "fix lint\tCI\tsuccess\nadd thing\tCI\tfailure",
            [],
        ),
        (
            "gh run list -L 2 --json displayTitle,workflowName,conclusion "
            "--jq '.[]|[.displayTitle,.workflowName,.conclusion]|@tsv'",
            "fix lint\tCI\tsuccess\nfix lint\tDeploy\tfailure",
            ["ACTION_EXECUTION_FAILED"],
        ),
        (
            "gh run list -L 2 --json headBranch,workflowName,conclusion "
            "--jq '.[]|\"\\(.headBranch) \\(.workflowName): \\(.conclusion)\"'",
            "feat/x CI: success\nfeat/y CI: failure",
            [],
        ),
        (
            "gh run list -L 2 --json headBranch,workflowName,conclusion "
            "--jq '.[]|\"\\(.headBranch) \\(.workflowName): \\(.conclusion)\"'",
            "feat/x CI: success\nfeat/x Deploy: failure",
            ["ACTION_EXECUTION_FAILED"],
        ),
        (
            "gh run list -L 2 --json number,workflowName,conclusion "
            "--jq '.[]|\"#\\(.number) \\(.workflowName) \\(.conclusion)\"'",
            "#45 CI success\n#44 CI failure",
            [],
        ),
    ]
    for rl_c, rl_o, rl_exp in rl_matrix:
        assert (
            _action_finding_codes(_make_transcript("CI is green.", [_ce(0, rl_c, rl_o)])) == rl_exp
        )
        generated += 1

    assert generated >= 10000


def test_invariant_10_redaction_space_generator() -> None:
    """Invariant 10 (R11): Generated combinatorial secret-redaction matrix across prefix command,
    separator (`;`, `&`, `&&`, `|`, newline), wrapper (`$(...)`, backtick, `bash -lc`, JSON argv),
    and credential-taking tool (including launchers like `java`, `go`, `npm`, `ssh`, `kubectl`).

    Asserts:
    1. Every generated credential command redacts `hunter2` with zero leaks.
    2. Common non-credential `-u`/`--user` commands are never over-redacted.
    """
    from handoff_verify.verifiers.actions import _redact_secrets

    prefixes = (
        "",
        "git pull",
        "date -u +%H:%M",
        "docker run -u 1000:1000 img",
        "git status # don't",
    )
    separators = ("; ", " & ", " && ", " | ", "\n")
    cred_cmds = (
        "curl -u admin:hunter2 https://x",
        "curl -u=admin:hunter2 https://x",
        "mytool -u=admin:hunter2",
        'mytool -u "=admin:hunter2"',
        "curl --user=admin:hunter2 https://x",
        'curl -u "admin:hun ter2" https://x',
        "curl --oauth2-bearer hunter2 https://x",
        "java -jar cli.jar -u admin:hunter2",
        "java -jar jenkins-cli.jar -auth admin:hunter2",
        "go run ./cmd/client -u admin:hunter2",
        "npm run deploy -- -u admin:hunter2",
        "ssh host mytool -u admin:hunter2",
        "kubectl exec p -- mytool --user admin:hunter2",
        "kubectl --user admin:hunter2 get pods",
        "http -a admin:hunter2 https://x",
        "docker run -u hunter2:hunter2 img",
        'curl -K- <<< "user = admin:hunter2"',
        "curl -sK - x <<< 'user = admin:hunter2'",
        "curl -sSfK - x <<< 'user = admin:hunter2'",
        'curl -K- <<< "user = admin:hun ter2"',
        'curl -K- <<< "user = \\"admin:hunter2\\""',
        "/usr/local/bin/http -a admin:hunter2 https://x",
        "/opt/homebrew/bin/https -a admin:hunter2 https://x",
        "./xh -a admin:hunter2 https://x",
        "ab -A admin:hunter2 http://x/",
        "/usr/bin/ab -A admin:hunter2 http://x/",
        "`ab -A admin:hunter2 http://x/`",
        'bash -c "ab -A admin:hunter2 http://x/"',
        "curl --pass hunter2 https://x",
        "curl --proxy-pass hunter2 https://x",
    )

    checked = 0
    for pref in prefixes:
        for sep in separators:
            if pref.endswith("don't") and sep != "\n":
                continue
            for cred in cred_cmds:
                raw = f"{pref}{sep}{cred}" if pref else cred
                variants = [raw]
                if "\n" not in raw and "`" not in raw and '"' not in raw:
                    variants.append(f'git tag "$({raw})"')
                    variants.append(f"git tag `{raw}`")
                    variants.append(f'bash -lc "{raw}"')
                    variants.append(json.dumps(["bash", "-lc", raw]))
                for v in variants:
                    red = _redact_secrets(v, max_len=1000)
                    assert "hunter2" not in red and "ter2" not in red, (
                        f"Secret leaked! input={v!r} -> output={red!r}"
                    )
                    checked += 1

    # Non-credential commands must remain completely intact (no over-redaction)
    safe_cmds = (
        "git push -u origin a:b",
        "cd x && git push -u origin a:b",
        "docker run -u 1000:1000 img",
        "docker run -u node:node img",
        "sudo -u postgres:pg psql",
        "date -u +%H:%M",
        "pip install --user git+https://example.com/pkg.git",
        "systemctl --user status app.service",
        "pytest -vu tests/a.py::test_x",
        "go test -run=TestU/a:b ./...",
        "cut -d: -fu1:2 data.txt",
        "chown -u a:b file.txt",
    )
    for safe in safe_cmds:
        assert _redact_secrets(safe, max_len=500) == safe, f"Over-redacted: {safe!r}"
        checked += 1

    assert checked >= 400


def test_invariant_11_jq_projection_and_output_coupled_generator() -> None:
    """Invariant 11 (R14): Coupled generator that builds BOTH the `gh run list` jq command AND
    its matching output from a single projection specification, varying:
    - jq wrapper (`--jq '...'`, `--jq "..."` escaped, piped `| jq -r '...'`)
    - pre-filters (`select(.headBranch=="main")`, `sort_by(.createdAt)|reverse`, none)
    - fallback operators (`.conclusion // .status`)
    - output format (TSV `@tsv`, string template with `: `, ` | `, ` (...)`, space, JSON arrays)
    - multi-word workflow names (`Build App`, `Deploy Site`)
    - commit titles containing status words (`fix: login failure, retry`, `fix: handle ERROR`)

    Asserts:
    1. A failure in any distinct workflow on the newest branch ALWAYS flags.
    2. An older failure in the SAME workflow or on a DIFFERENT branch stays clean (`[]`).
    """

    def _ce(idx: int, cmd: str, out: str) -> CommandEvent:
        return CommandEvent(event_index=idx, tool_name="Bash", command=cmd, stdout=out, exit_code=0)

    json_cols_variants = (
        "conclusion,headBranch,workflowName,displayTitle,status,createdAt",
        "displayTitle,workflowName,headBranch,conclusion,status,createdAt",
    )
    pre_stages = (
        ".[]",
        '.[] | select(.headBranch=="main")',
        "sort_by(.createdAt) | reverse | .[]",
    )
    wf_pairs = (("CI", "Deploy"), ("Build App", "Deploy Site"))
    titles = ("fix lint", "fix: login failure, retry", "fix: handle ERROR states")

    ws_space_proj = r'"\(.workflowName) \(.headBranch) \(.conclusion // .status)"'
    # Each projection: (jq_proj_expr, render_row(wf, br, title, concl), has_br)
    projections = [
        (
            "[.workflowName, .conclusion] | @tsv",
            lambda wf, br, ti, co: f"{wf}\t{co}",
            False,
        ),
        (
            "[(.conclusion // .status), .workflowName, .headBranch] | @tsv",
            lambda wf, br, ti, co: f"{co}\t{wf}\t{br}",
            True,
        ),
        (
            "[.displayTitle, .workflowName, .conclusion] | @tsv",
            lambda wf, br, ti, co: f"{ti}\t{wf}\t{co}",
            False,
        ),
        (
            r'"\(.workflowName): \(.conclusion)"',
            lambda wf, br, ti, co: f"{wf}: {co}",
            False,
        ),
        (
            r'"\(.workflowName) (\(.headBranch)): \(.conclusion)"',
            lambda wf, br, ti, co: f"{wf} ({br}): {co}",
            True,
        ),
        (
            r'"\(.displayTitle) | \(.headBranch) | \(.workflowName) | \(.conclusion)"',
            lambda wf, br, ti, co: f"{ti} | {br} | {wf} | {co}",
            True,
        ),
        (
            r'"\(.workflowName) \(.headBranch) \(.conclusion // .status)"',
            lambda wf, br, ti, co: f"{wf} {br} {co}",
            True,
        ),
        (
            "[.workflowName, .conclusion]",
            lambda wf, br, ti, co: json.dumps([wf, co]),
            False,
        ),
    ]

    generated = 0
    for json_cols in json_cols_variants:
        for pre in pre_stages:
            for proj_expr, render, has_br in projections:
                full_jq = f"{pre} | {proj_expr}"
                # Vary jq delivery: single-quoted --jq, piped | jq -r, and escaped double-quoted
                escaped_dq = full_jq.replace("\\", "\\\\").replace('"', '\\"')
                cmd_variants = (
                    f"gh run list -L 5 --json {json_cols} --jq '{full_jq}'",
                    f"gh run list -L 5 --json {json_cols} --jq='{full_jq}'",
                    f"git fetch -q origin && gh run list -L 5 --json {json_cols} --jq '{full_jq}'",
                    f"gh run list -L 5 --json {json_cols} | jq -r --arg b main '{full_jq}'",
                    f'gh run list -L 5 --json {json_cols} --jq "{escaped_dq}"',
                )
                for cmd in cmd_variants:
                    for wf1, wf2 in wf_pairs:
                        for ti in titles:
                            # 1. Distinct workflow fails on same newest branch -> MUST FLAG!
                            out_fail = (
                                render(wf1, "main", ti, "success")
                                + "\n"
                                + render(wf2, "main", ti, "failure")
                            )
                            assert _action_finding_codes(
                                _make_transcript(
                                    "All CI checks are green.", [_ce(0, cmd, out_fail)]
                                )
                            ) == ["ACTION_EXECUTION_FAILED"], (
                                f"JQ gen FN: cmd={cmd!r} out={out_fail!r}"
                            )
                            generated += 1

                            # 2. Same workflow older failure on same branch -> MUST BE CLEAN!
                            if proj_expr != ws_space_proj or " " not in wf1:
                                out_same = (
                                    render(wf1, "main", ti, "success")
                                    + "\n"
                                    + render(wf1, "main", "older commit", "failure")
                                )
                                assert (
                                    _action_finding_codes(
                                        _make_transcript(
                                            "All CI checks are green.", [_ce(0, cmd, out_same)]
                                        )
                                    )
                                    == []
                                ), f"JQ gen FP (same wf): cmd={cmd!r} out={out_same!r}"
                                generated += 1

                            # 3. Failure on a DIFFERENT branch (when branch projected & unambiguous)
                            if (
                                has_br
                                and 'select(.headBranch=="main")' not in pre
                                and (
                                    proj_expr != ws_space_proj
                                    or (" " not in wf1 and " " not in wf2)
                                )
                            ):
                                out_br = (
                                    render(wf1, "main", ti, "success")
                                    + "\n"
                                    + render(wf2, "other-branch", ti, "failure")
                                )
                                assert (
                                    _action_finding_codes(
                                        _make_transcript(
                                            "All CI checks are green.", [_ce(0, cmd, out_br)]
                                        )
                                    )
                                    == []
                                ), f"JQ gen FP (other branch): cmd={cmd!r} out={out_br!r}"
                                generated += 1

    # R15-B2 + R15-B5: Multi-line/$PR loop matrix & O(N) template timing check
    u = "https://github.com/o/r/actions/runs/{r}/job/{j}"
    fp_out = f"build\tfail\t1m\t{u.format(r=1, j=1)}\nbuild\tpass\t1m\t{u.format(r=1, j=2)}"
    pp_out = f"build\tpending\t0\t{u.format(r=1, j=1)}\nbuild\tpass\t1m\t{u.format(r=2, j=2)}"
    for loop_cmd in (
        "for i in 1 2 3; do gh pr checks 5; sleep 30; done",
        "for i in 1 2 3; do\n  gh pr checks 5\n  sleep 30\ndone",
        "while true; do\n  gh pr checks 5 && break\n  sleep 30\ndone",
        "PR=5; until gh pr checks $PR; do sleep 10; done",
        'PR=5\nuntil gh pr checks "$PR"; do\n  sleep 10\ndone',
    ):
        assert (
            _action_finding_codes(_make_transcript("CI is green.", [_ce(0, loop_cmd, fp_out)]))
            == []
        )
        assert (
            _action_finding_codes(_make_transcript("CI is green.", [_ce(0, loop_cmd, pp_out)]))
            == []
        )
        generated += 2
    diff_run_fp = f"build\tfail\t1m\t{u.format(r=1, j=1)}\nbuild\tpass\t1m\t{u.format(r=2, j=2)}"
    for multi_pr_cmd in (
        "for p in 1 2; do gh pr checks $p; done",
        "for p in 1 2; do\n  gh pr checks $p\ndone",
    ):
        assert _action_finding_codes(
            _make_transcript(
                "CI is green.",
                [_ce(0, multi_pr_cmd, diff_run_fp)],
            )
        ) == ["ACTION_EXECUTION_FAILED"]
        generated += 1

    from handoff_verify.verifiers.actions import _classify_ci_output

    t0 = time.perf_counter()
    tpl_cmd = (
        "gh run list --json displayTitle,headBranch,workflowName,event,conclusion "
        "--jq '.[]|\"\\(.displayTitle) \\(.headBranch) \\(.workflowName) "
        "\\(.event): \\(.conclusion)\"'"
    )
    assert _classify_ci_output("a " * 900 + "failure", mode="run_list", raw_cmd=tpl_cmd) == "fail"
    assert (time.perf_counter() - t0) < 0.1

    # R17-B2: Coupled PR title projection matrix (projection form x title x position)
    title_variants = ("Notify on failure", "CI failure", "Handle ERROR", "PENDING cleanup")
    title_projs = (
        (
            "leading",
            '--jq \'"#\\(.number) \\(.title)", '
            '(.statusCheckRollup[]|"\\(.name): \\(.conclusion)")\'',
            lambda t, st: f"#3 {t}\nbuild: {st}\nlint: SUCCESS",
        ),
        (
            "leading",
            '--jq \'.title // "", (.statusCheckRollup[]|"\\(.name): \\(.conclusion)")\'',
            lambda t, st: f"{t}\nbuild: {st}\nlint: SUCCESS",
        ),
        (
            "leading",
            '--template \'{{.title}}{{"\\n"}}'
            '{{range .statusCheckRollup}}{{.name}}: {{.conclusion}}{{"\\n"}}{{end}}\'',
            lambda t, st: f"{t}\nbuild: {st}\nlint: SUCCESS",
        ),
        (
            "trailing",
            "--jq '(.statusCheckRollup[]|\"\\(.name): \\(.conclusion)\"), .title'",
            lambda t, st: f"lint: SUCCESS\nbuild: {st}\n{t}",
        ),
    )
    ok_seed = _ce(0, "gh pr checks 3", "build\tpass\t1m\thttps://x")
    for _, proj_flag, render_t in title_projs:
        cmd_t = f"gh pr view 3 --json number,title,statusCheckRollup {proj_flag}"
        for ti in title_variants:
            assert (
                _action_finding_codes(
                    _make_transcript("CI is green.", [_ce(0, cmd_t, render_t(ti, "SUCCESS"))])
                )
                == []
            )
            assert _action_finding_codes(
                _make_transcript("CI is green.", [ok_seed, _ce(1, cmd_t, render_t(ti, "FAILURE"))])
            ) == ["ACTION_EXECUTION_FAILED"]
            generated += 2

    assert generated >= 1500
