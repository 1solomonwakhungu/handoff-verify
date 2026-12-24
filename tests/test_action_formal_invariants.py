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
        for f in verify_transcript(tr).findings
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
        rep = verify_transcript(tr)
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
    assert [f.code for f in verify_transcript(parsed).findings] == ["ACTION_EXECUTION_FAILED"]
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
        rep = verify_transcript(tr)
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
    """Invariant 8: Combinatorial property test over runner x (target, filter, flags, redirect).

    Asserts two universal laws across all major test and lint runners:
    1. A later passing run whose scope contains the failure's scope ALWAYS clears it,
       even with arbitrary benign flags (`--release`, `--coverage`, `--showlocals`, `--cache`)
       and shell redirections (`> /tmp/out.log 2>&1`).
    2. A strictly narrower later passing run (filtered vs unfiltered, single file vs broad,
       sub-workspace vs root) NEVER clears the earlier failure.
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
            ("", "--showlocals", "-q --timeout 60"),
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
            ("", "--showlocals"),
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
            ("", "--coverage"),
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
            ("", "--coverage", "--runInBand"),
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
            ("", "--release", "--all-features"),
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
            ("", "-race"),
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
            ("", "--output-format concise"),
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
        # Scope lattice levels: (level_rank, target, is_filtered)
        # Containment: (p_rank >= f_rank) and (not p_filt or (f_filt and same filter))
        # Strict narrowing: (p_rank < f_rank) or (p_filt and not f_filt)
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
                        # Skip ruff `src tests` vs `.` ambiguous dir-only check (tested separately)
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
                        if base == "cargo test" and f_filt and f_t == f_tgt and p_t == f_tgt:
                            continue
                        # Each runner's dir_target (`tests/unit/`, `src/`, `-p core`, `./pkg/...`)
                        # is strictly narrower than broad root (`""` / `./...` / `.`).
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

    assert checked_pairs >= 400
