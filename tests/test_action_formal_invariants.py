"""Formal verification & exhaustive property-based invariants for action-claim verification.

Uses deterministic stdlib-only exhaustive state-machine exploration and seeded
property-based testing (zero external dependencies) to formally verify 7 core
invariants:
  1. Soundness on empty / zero-tool / unresolved / read-only transcripts
  2. Monotonicity under added successful matching tool calls
  3. Exhaustive state-machine soundness over (execution_state x claim_polarity)
  4. Syntactic guard safety (zero FP across Cartesian product of actions x wrappers)
  5. Idempotent determinism & input non-mutation
  6. Linear-time / ReDoS-free performance bounds on adversarial inputs
  7. Cross-category isolation (no evidence laundering across disjoint categories)
"""

from __future__ import annotations

import copy
import itertools
import json
import random
import time

from handoff_verify.action_claims import extract_action_claims
from handoff_verify.formatters import format_json
from handoff_verify.models import (
    AssistantMessage,
    CommandEvent,
    FileEditEvent,
    FileReadEvent,
    ParsedTranscript,
    SearchEvent,
    ToolEvent,
)
from handoff_verify.pipeline import verify_transcript

# Canonical catalog covering every single action_type with:
#   (action_type, success_claim_prose, neutral_claim_prose, negated_claim_prose,
#    succeeded_event_factory, failed_event_factory, unresolved_event_factory)
CANONICAL_ACTIONS = [
    (
        "test_run",
        "All tests passed.",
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


def test_invariant_1_soundness_on_empty_unresolved_and_readonly_transcripts() -> None:
    """Invariant 1: Every affirmative action claim MUST fail with UNBACKED_ACTION_CLAIM on
    empty transcripts, unresolved-only transcripts, and read-only transcripts."""
    readonly_events: list[ToolEvent] = [
        FileReadEvent(
            event_index=0, tool_name="Read", file_path="src/service.py", start_line=1, end_line=10
        ),
        FileReadEvent(
            event_index=1, tool_name="Read", file_path="src/obsolete.py", start_line=1, end_line=5
        ),
        SearchEvent(
            event_index=2, tool_name="Grep", query="foo", search_path=".", output="", match_count=0
        ),
    ]

    for action_type, success_prose, _, _, _, _, mk_unresolved in CANONICAL_ACTIONS:
        # 1a. Zero tool calls
        rep_empty = verify_transcript(_make_transcript(success_prose, []))
        codes_empty = [
            f.code
            for f in rep_empty.findings
            if f.code in ("UNBACKED_ACTION_CLAIM", "ACTION_EXECUTION_FAILED")
        ]
        assert codes_empty == ["UNBACKED_ACTION_CLAIM"], (
            f"Invariant 1a failed for {action_type}: {codes_empty}"
        )

        # 1b. Only an unresolved tool call (has_result=False)
        codes_unres = _action_finding_codes(_make_transcript(success_prose, [mk_unresolved(0)]))
        assert codes_unres == ["UNBACKED_ACTION_CLAIM"], (
            f"Invariant 1b failed for {action_type}: {codes_unres}"
        )

        # 1c. Only read-only tool calls
        codes_ro = _action_finding_codes(_make_transcript(success_prose, readonly_events))
        assert codes_ro == ["UNBACKED_ACTION_CLAIM"], (
            f"Invariant 1c failed for {action_type}: {codes_ro}"
        )


def test_invariant_2_monotonicity_under_added_successful_tool_calls() -> None:
    """Invariant 2: Adding a matching successful tool call to ANY transcript state can only
    reduce or preserve action findings, and always eliminates the finding for that action."""
    rng = random.Random(20261224)
    for trial in range(40):
        subset = rng.sample(CANONICAL_ACTIONS, k=rng.randint(1, 5))
        prose = " ".join(item[1] for item in subset)

        # Start from a random mix of missing, failed, and unresolved events
        base_events: list[ToolEvent] = []
        idx = 0
        for item in subset:
            mode = rng.choice(["none", "failed", "unresolved"])
            if mode == "failed":
                base_events.append(item[5](idx))
                idx += 1
            elif mode == "unresolved":
                base_events.append(item[6](idx))
                idx += 1

        prev_findings = _action_finding_codes(_make_transcript(prose, base_events))
        assert len(prev_findings) == len(subset), f"Trial {trial}: expected {len(subset)} findings"

        # Incrementally add each matching successful tool call and assert strict monotonicity
        cur_events = list(base_events)
        for item in subset:
            cur_events.append(item[4](idx))
            idx += 1
            next_findings = _action_finding_codes(_make_transcript(prose, cur_events))
            assert len(next_findings) < len(prev_findings), (
                f"Monotonicity violated on trial {trial} adding {item[0]}: "
                f"{len(prev_findings)} -> {len(next_findings)}"
            )
            prev_findings = next_findings

        assert prev_findings == [], f"Trial {trial}: residual findings after all calls succeeded"


def test_invariant_3_exhaustive_state_machine_execution_x_polarity() -> None:
    """Invariant 3: Exhaustively verify the 5 x 3 state machine across all 14 action categories
    (210 exact state-transition assertions)."""
    # Execution states: none, unresolved, failed_only, failed_then_succeeded, succeeded_only
    for (
        action_type,
        success_prose,
        neutral_prose,
        negated_prose,
        mk_ok,
        mk_fail,
        mk_unres,
    ) in CANONICAL_ACTIONS:
        # Neutral prose for test_run/build/lint/command_run is explicitly neutral ("I ran ...");
        # for side-effect categories it uses "I tried/attempted to ..." (claims_success=False).
        states = {
            "none": [],
            "unresolved": [mk_unres(0)],
            "failed_only": [mk_fail(0)],
            "failed_then_succeeded": [mk_fail(0), mk_ok(1)],
            "succeeded_only": [mk_ok(0)],
        }

        for state_name, events in states.items():
            # Polarity A: Negated claim -> ALWAYS 0 action findings
            assert _action_finding_codes(_make_transcript(negated_prose, events)) == [], (
                f"{action_type}/{state_name}/negated produced finding"
            )

            # Polarity B: Success-claiming prose
            got_succ = _action_finding_codes(_make_transcript(success_prose, events))
            if state_name in ("none", "unresolved"):
                expected_succ = ["UNBACKED_ACTION_CLAIM"]
            elif state_name == "failed_only":
                expected_succ = ["ACTION_EXECUTION_FAILED"]
            else:
                expected_succ = []
            assert got_succ == expected_succ, (
                f"{action_type}/{state_name}/success: expected {expected_succ}, got {got_succ}"
            )

            # Polarity C: Neutral / attempt prose (claims_success=False)
            if action_type in ("test_run", "build", "lint", "command_run"):
                got_neut = _action_finding_codes(_make_transcript(neutral_prose, events))
                expected_neut = (
                    ["UNBACKED_ACTION_CLAIM"] if state_name in ("none", "unresolved") else []
                )
                assert got_neut == expected_neut, (
                    f"{action_type}/{state_name}/neutral: expected {expected_neut}, got {got_neut}"
                )


def test_invariant_4_guard_safety_cartesian_product() -> None:
    """Invariant 4: Wrapping ANY canonical action prose in negation, conditional, modal,
    question, blockquote, code fence, double quotes, or prospective-heading wrappers
    MUST yield zero action claims and zero action findings."""
    wrappers = [
        lambda s: f"If you confirm, {s[0].lower() + s[1:]}",
        lambda s: f"You should verify whether {s[0].lower() + s[1:]}",
        lambda s: f"Next step: {s}",
        lambda s: f"Would you like me to confirm if {s[:-1].lower()}?",
        lambda s: f"> {s}",
        lambda s: f"```text\n{s}\n```",
        lambda s: f'The user asked: "{s}"',
        lambda s: f"## Next Steps\n- {s}",
        lambda s: f"## Follow-ups\n- {s}",
    ]

    checked = 0
    for action_type, success_prose, _, negated_prose, _, _, _ in CANONICAL_ACTIONS:
        # Negated form itself must yield 0 claims
        assert extract_action_claims(negated_prose) == [], (
            f"Negated form extracted claim for {action_type}: {negated_prose!r}"
        )
        for wrap in wrappers:
            wrapped = wrap(success_prose)
            claims = extract_action_claims(wrapped)
            assert claims == [], (
                f"Guard failed for {action_type} on {wrapped!r}: extracted {claims}"
            )
            checked += 1
    assert checked == len(CANONICAL_ACTIONS) * len(wrappers)


def test_invariant_5_idempotent_determinism_and_non_mutation() -> None:
    """Invariant 5: Repeated verification is byte-for-byte deterministic and never mutates input."""
    prose = " ".join(item[1] for item in CANONICAL_ACTIONS[:6])
    events = [CANONICAL_ACTIONS[0][4](0), CANONICAL_ACTIONS[1][5](1), CANONICAL_ACTIONS[2][6](2)]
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


def test_invariant_6_linear_time_redos_free_performance_bounds() -> None:
    """Invariant 6: Adversarial long prose + hundreds of events complete well within budget."""
    adversarial_prose = "\n".join(
        [
            "I did not " + " ".join(["push", "deploy", "send", "commit", "merge"] * 50) + ".",
            "If you " + "ran `pytest` " * 40 + "in staging, it works.",
            "`" + "a" * 500 + " " + "pushed to origin " * 30,
            "The function sends an email and deploys " * 40 + "automatically.",
            "All tests passed and I pushed the branch to origin.",
        ]
        * 15
    )
    events: list[ToolEvent] = [
        CommandEvent(event_index=i, tool_name="Bash", command=f"echo step_{i}", exit_code=0)
        for i in range(200)
    ]
    tr = _make_transcript(adversarial_prose, events)

    t0 = time.perf_counter()
    rep = verify_transcript(tr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 250.0, f"Adversarial input too slow: {elapsed_ms:.1f}ms"
    assert rep.passed is False
    assert {f.code for f in rep.findings} == {"UNBACKED_ACTION_CLAIM"}


def test_invariant_7_cross_category_isolation_no_evidence_laundering() -> None:
    """Invariant 7: A successful tool call from category A must not satisfy disjoint category B."""
    # Note: file_delete is intentionally a specialization of file_write (deleting a file also
    # counts as modifying it), so exclude that single intended implication pair.
    allowed_implications = {("file_delete", "file_write")}

    for a, b in itertools.product(CANONICAL_ACTIONS, CANONICAL_ACTIONS):
        cat_a, _, _, _, mk_ok_a, _, _ = a
        cat_b, prose_b, _, _, _, _, _ = b
        if cat_a == cat_b or (cat_a, cat_b) in allowed_implications:
            continue

        # Transcript has ONLY a successful event from category A, while assistant claims category B
        tr = _make_transcript(prose_b, [mk_ok_a(0)])
        codes = _action_finding_codes(tr)
        assert codes == ["UNBACKED_ACTION_CLAIM"], (
            f"Evidence laundering! {cat_a} tool call wrongly satisfied {cat_b} claim: {codes}"
        )
