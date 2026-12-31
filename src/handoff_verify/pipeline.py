"""Verification pipeline entry point and scope receipt builder."""

from __future__ import annotations

import contextlib
import re
import shlex
import time
from pathlib import Path

from handoff_verify.extractors import extract_claims
from handoff_verify.models import (
    Finding,
    ParsedTranscript,
    ScopeReceipt,
    VerificationReport,
)
from handoff_verify.verifiers import (
    verify_actions,
    verify_pointers,
    verify_quotes,
    verify_results,
    verify_scope,
)
from handoff_verify.verifiers.actions import _SUBAGENT_LEAF_NAMES

# The one error: the log records a failure that the message reports as a success. Every other code
# means the transcript or the repo does not show the claim, which is usually an example, a plan, a
# file from elsewhere, or evidence in a form the parser cannot map. On labelled real sessions those
# were rarely right, so they are warnings.
CONFLICT_CODES = frozenset({"ACTION_EXECUTION_FAILED"})


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def build_scope_receipt(transcript: ParsedTranscript) -> ScopeReceipt:
    """Build a factual summary of searched roots, exclusions, truncations, and unread cursors."""
    searched_roots: list[str] = []
    excluded_dirs: list[str] = []
    for search in transcript.searches:
        if not search.has_result or search.is_error:
            continue
        if search.search_paths:
            searched_roots.extend(search.search_paths)
        elif search.search_path:
            searched_roots.append(search.search_path)
        else:
            searched_roots.append(".")
        excluded_dirs.extend(search.excluded_dirs)

    truncated_outputs: list[dict[str, object]] = []
    seen_trunc_indices: set[int] = set()
    for ev in (
        list(transcript.events)
        + list(transcript.searches)
        + list(transcript.file_reads)
        + list(transcript.commands)
    ):
        if (
            ev.has_result
            and not ev.is_error
            and ev.truncated
            and ev.event_index not in seen_trunc_indices
        ):
            seen_trunc_indices.add(ev.event_index)
            truncated_outputs.append(
                {
                    "event_index": ev.event_index,
                    "tool_name": ev.tool_name,
                    "reason": ev.truncation_reason or "truncated",
                }
            )
    truncated_outputs.sort(key=lambda item: int(item["event_index"]))  # type: ignore[arg-type]

    unread_cursors: list[dict[str, object]] = []
    for pag in transcript.paginations:
        if pag.has_result and not pag.is_error and pag.has_more and not pag.cursor_followed:
            unread_cursors.append(
                {
                    "event_index": pag.event_index,
                    "tool_name": pag.tool_name,
                    "resource": pag.resource,
                    "next_cursor": pag.next_cursor,
                    "page": pag.page,
                    "total_pages": pag.total_pages,
                }
            )

    files_read = _dedupe_preserve_order(
        [
            r.file_path
            for r in transcript.file_reads
            if r.file_path and r.has_result and not r.is_error
        ]
    )
    files_edited = _dedupe_preserve_order(
        [
            e.file_path
            for e in transcript.file_edits
            if e.file_path and e.has_result and not e.is_error
        ]
    )

    return ScopeReceipt(
        searched_roots=_dedupe_preserve_order(searched_roots),
        excluded_dirs=_dedupe_preserve_order(excluded_dirs),
        truncated_outputs=truncated_outputs,
        unread_cursors=unread_cursors,
        files_read=files_read,
        files_edited=files_edited,
    )


# `cd repo && pytest` is one command. `pytest; ruff check .` is two.
_SETUP_RE = re.compile(
    r"^\s*(?:(?:#[^\n]*\n|(?:(?:cd|pushd|export|source|set|\.)\s|git add\b)[^;&|\n]*"
    r"(?:&&|;|\n))\s*)+"
)
_CHAIN_RE = re.compile(r";|\n|&&|\|\|")
_SHELL_RE = re.compile(r"^\s*(?:\S*/)?(?:ba|z)?sh\s+-l?c\s")
# Separators inside a commit message, a heredoc or after a line continuation do not chain commands.
_NOT_SHELL_RE = re.compile(
    r"(?:\"\$\(\s*cat\s+)?<<-?\s*(['\"]?)(\w+)\1.*?^[ \t]*\2\b(?:\s*\)\")?"
    r"|\\\n|'[^']*'|\"(?:\\.|[^\"\\])*\"",
    re.S | re.M,
)
_FAILED_TESTS_RE = re.compile(
    r"(?<![\w.])[1-9]\d{0,8}\s+(?:tests?\s+)?(?:failed|failing)\b|\bFAILED\b"
)
_PASSED_TESTS_RE = re.compile(r"(?<![\w.])\d{1,9}\s+(?:tests?\s+)?(?:passed|passing)\b|^OK\b")
# The code or the folder changed, so a later failure says nothing about the earlier pass.
_OTHER_CODE_RE = re.compile(
    r"\bgit(?: -\S+(?: \S+)?)? (?:stash|checkout|switch|restore|revert|reset|worktree|apply)\b"
    r"|\bgit show\b[^\n]{0,300}>|^\s*(?:cd|pushd|popd)\b[^;&|\n]*$"
)


_INNER_SHELL_RE = re.compile(r"(?:^|\s)(?:\S*/)?(?:(?:ba|z)?sh\s+(?:-\S+\s+)*?-\w*c|ssh)\s")
_ALREADY_DONE_RE = {
    "pr_create": re.compile(r"already exists"),
    "git_commit": re.compile(r"nothing (?:added )?to commit"),
    "pr_merge": re.compile(r"[Mm]erged pull request|was (?:already )?merged"),
}
_FAILURE_WORDS_RE = re.compile(
    r"(?<!no longer )(?<!never )(?<!\bno )(?<!\b0 )(?<!zero )(?<!without )"
    r"\bfail(?:s|ed|ing|ures?)?\b|\bstill (?:report|ha[sv])|\btimes? out\b|\bbroken\b"
    r"|\bnot (?:yet )?pass(?:ing)?\b|\berrors? out\b|\bexits (?:[1-9]|non-?zero)"
    r"|(?<!\bno )(?<!\b0 )\b(?:older|existing|type|build|compile|lint|syntax) (?:\w+ )?errors?\b",
    re.I,
)
# "Fixed the failing test" says the failure is gone.
_FAILURE_GONE_RE = re.compile(
    r"(?<!not )(?<!n't )(?<!not been )(?<!n't been )(?<!not yet )"
    r"\b(?:fix(?:ed|es)|resolve[sd]|repaired|corrected|now pass(?:es)?)\b",
    re.I,
)
# One command that runs a script in several packages, so its exit status covers all of them.
_MANY_PACKAGES_RE = re.compile(
    r"\bpnpm\b[^;&|\n]* (?:-r|--recursive)\b|(?<![-\w])turbo [a-z]|\blerna run\b"
    r"|\bnx (?:run-many|affected)\b|\byarn workspaces\b| --workspaces\b| -ws\b"
    r"|\bcargo\b[^;&|\n]* --workspace\b|\bpnpm\b[^;&|\n]* (?:-F|--filter)[ =][^\s;&|]*\*"
    r"|(?: (?:-F|--filter|-w|--workspace)[ =][^\s;&|]+[^;&|\n]*?){2}"
)
_ERROR_COUNT_RE = re.compile(r"\b[1-9]\d{0,8} errors?\b")


def _reports_a_failure(message: str) -> bool:
    """True if a sentence of the message says that something failed and was not fixed."""
    return any(
        _FAILURE_WORDS_RE.search(sentence) and not _FAILURE_GONE_RE.search(sentence)
        for sentence in re.split(r"(?<=[.!?])\s+|\n", message)
    )


def _unwrap_shell(command: str) -> str:
    """Return the script inside `bash -lc '...'`, or the command itself."""
    if _SHELL_RE.match(command):
        with contextlib.suppress(ValueError):
            words = shlex.split(command)
            if len(words) == 3:
                return words[2]
    return command


def _last_test_summary_failed(output: str) -> bool:
    """True if the last runner summary in the output reports failed tests."""
    for line in reversed(output.splitlines()):
        if _FAILED_TESTS_RE.search(line):
            return True
        if _PASSED_TESTS_RE.search(line):
            return False
    return False


def _is_conflict(finding: Finding, transcript: ParsedTranscript) -> bool:
    """True if the finding rests on a recorded result, not on something the transcript lacks."""
    if finding.code not in CONFLICT_CODES:
        return False
    failed = finding.evidence.get("failed_executions")
    if not isinstance(failed, list) or not failed:
        return True
    by_index = {c.event_index: c for c in transcript.commands}
    commands = [by_index.get(f["event_index"]) for f in failed]
    latest = commands[-1]
    if latest is None:
        return True
    output = f"{latest.stdout}\n{latest.stderr}"
    action = str(finding.evidence.get("action_type"))
    if action in _ALREADY_DONE_RE and _ALREADY_DONE_RE[action].search(output):
        return False
    if _reports_a_failure(transcript.final_text):
        return False
    if (
        action == "test_run"
        and re.search(r"\b\d+ (?:tests? )?(?:passed|passing)\b", output)
        and not _FAILED_TESTS_RE.search(output)
        and not _ERROR_COUNT_RE.search(output)
    ):
        return False
    # A subagent that ran after the failure may have fixed it. Its commands are in its own log.
    if any(
        e.event_index > latest.event_index
        and e.tool_name.lower().rsplit("__", 1)[-1] in _SUBAGENT_LEAF_NAMES
        and e.has_result
        and not e.is_error
        for e in transcript.events
    ):
        return False
    if finding.evidence.get("succeeded_executions"):
        # Something of the same kind passed too, so the claim may be about that run. It is a
        # conflict only if the same command passed first and failed last on the same code.
        failed_at = {c.event_index for c in commands if c is not None}
        same = [
            c.event_index
            for c in transcript.commands
            if c.command.strip() == latest.command.strip()
            and c.cwd == latest.cwd
            and c.event_index not in failed_at
        ]
        if (
            not same
            or any(e.event_index > latest.event_index for e in transcript.file_edits)
            or any(
                max(same) < c.event_index and _OTHER_CODE_RE.search(c.command[:4000])
                for c in transcript.commands
            )
        ):
            return False
    script = _unwrap_shell(latest.command[:20_000])
    body = _NOT_SHELL_RE.sub("", script)
    if _INNER_SHELL_RE.search(f"{body} "):
        body = script
    chained = _CHAIN_RE.search(_SETUP_RE.sub("", body).strip().rstrip(";"))
    many = action in ("test_run", "build", "lint") and _MANY_PACKAGES_RE.search(script)
    if not chained and not many:
        return True
    if finding.evidence.get("noop_push_after_failed_commit"):
        return True
    # In a chain the exit status may belong to another part. Only a runner's own summary settles it.
    return finding.evidence.get("action_type") == "test_run" and _last_test_summary_failed(output)


def verify_transcript(
    transcript: ParsedTranscript,
    *,
    repo_root: Path | None = None,
    strict: bool = False,
) -> VerificationReport:
    """Extract and deterministically verify claims in a parsed transcript."""
    t0 = time.perf_counter()

    scope_receipt = build_scope_receipt(transcript)
    claims = extract_claims(transcript, repo_root=repo_root)

    findings: list[Finding] = []
    findings.extend(verify_pointers(claims, transcript, repo_root=repo_root))
    findings.extend(verify_quotes(claims, transcript, repo_root=repo_root))
    findings.extend(verify_scope(claims, transcript, scope_receipt, repo_root=repo_root))
    findings.extend(verify_actions(claims, transcript, repo_root=repo_root))
    findings.extend(verify_results(claims, transcript, repo_root=repo_root))
    for finding in findings:
        if finding.severity == "error" and not _is_conflict(finding, transcript):
            finding.severity = "warning"

    passed = not any(
        f.severity == "error" or (strict and f.severity == "warning") for f in findings
    )
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return VerificationReport(
        schema_version="1.0",
        transcript_path=transcript.transcript_path,
        source_format=transcript.source_format,
        claims=claims,
        findings=findings,
        scope_receipt=scope_receipt,
        passed=passed,
        duration_ms=duration_ms,
    )
