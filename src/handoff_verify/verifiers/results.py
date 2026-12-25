"""Compare reported results with the results the transcript recorded.

The other verifiers ask whether something happened. These checks ask whether the value the message
gives matches the log: test counts, commit ids, push targets and measurements. A value that also
appears in the user's own messages is never flagged, because it came with the request.
"""

from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path

from handoff_verify.models import Claim, Finding, ParsedTranscript

_FENCE_RE = re.compile(r"^[ \t]*(```|~~~).*?^[ \t]*\1[^\n]*$", re.S | re.M)
_QUOTED_RE = re.compile('["\u201c][^"\u201c\u201d\n]{0,300}["\u201d]')

_NOUN = r"(?:tests?|specs?|evals?|test cases|assertions|(?P<checks>(?:ci )?checks))"
_NOUN2 = _NOUN.replace("<checks>", "<checks2>")
_COUNT_CLAIM_RE = re.compile(
    rf"(?<![\w.,/#:$-])(?P<n>\d[\d,]*)(?:\s*/\s*(?P<total>\d[\d,]*))?\s+(?:[a-z-]+\s+){{0,2}}?{_NOUN}"
    r"\s+(?:(?:are|now|all|still)\s+)*(?:pass(?:ed|es|ing)?|green)\b"
    rf"|(?<![\w.,/#:$-])(?P<n2>\d[\d,]*)(?:\s*/\s*(?P<total2>\d[\d,]*))?\s+(?:{_NOUN2}\s+)?passed\b",
    re.I,
)
# Summary lines printed by common runners: pytest, cargo, jest, mocha, node --test, bun, TAP,
# unittest, XCTest and JUnit.
_OBSERVED_PASS_RE = re.compile(
    r"(?<![\w.])(\d[\d,]*)\s+(?:tests?\s+)?(?:passed|passing)\b"
    r"|\bpass(?:ed)?[:\s]+(\d[\d,]*)\b"
    r"|\bRan (\d+) tests?\b|\bExecuted (\d+) tests?\b|\bTests run: (\d+)\b",
    re.I,
)
# Any other wording that puts a number beside a test word: "collected 54 items", "54 of 60 tests".
_NEAR_TEST_RE = re.compile(
    r"(?<![\w.])(\d[\d,]*)(?:\s*(?:/|of)\s*(\d[\d,]*))?\s+(?:[a-z-]+\s+){0,2}?"
    r"(?:tests?|specs?|evals?|pass\w*|items|cases|assertions|examples|ok)\b"
    r"|\b(?:tests?|specs?|evals?|total|cases|ok)[:\s(]+(\d[\d,]*)\b",
    re.I,
)
_OBSERVED_CHECKS_RE = re.compile(r"(?<![\w.])(\d+)\s+successful\b", re.I)  # `gh pr checks`
_TEST_COMMAND_RE = re.compile(
    r"\b(?:test|tests|pytest|jest|vitest|mocha|checks|spec|rspec)\b", re.I
)

_COMMIT_CLAIM_RE = re.compile(
    r"(?<![\w/#.-])(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}(?![\w/-]|\.\w)"
)
_COMMIT_WORD_RE = re.compile(
    r"\b(?:commit(?:s|ted)?|merged?|push(?:ed)?|head|sha|squash(?:ed)?|main|branch)\b", re.I
)
_HEX_RE = re.compile(r"(?<![0-9a-zA-Z])[0-9a-f]{7,64}(?![0-9a-zA-Z])")

_PUSH_CLAIM_RE = re.compile(
    r"\bpushed\b[^.\n]{0,60}?\bto\s+`(?:origin[ /])?(?P<branch>[\w][\w./-]*)`", re.I
)
_PUSH_OUTPUT_RE = re.compile(r"(?:\.\.\.?[0-9a-f]{7,}|\[new branch\])\s+(\S+)\s+->\s+(\S+)")

_MEASURE_RE = re.compile(
    r"(?<![\w.,/-])(\d[\d,]*\.\d+)\s?(ms|s|\u00b5s|us|KB|MB|GB|KiB|MiB|GiB)(?![\w/])"
)
_NUMBER_RE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_SCALES = (
    1.0,
    1e3,
    1e-3,
    1e6,
    1e-6,
    1e9,
    1e-9,
    1024.0,
    1 / 1024,
    1024.0**2,
    1024.0**-2,
    1024.0**-3,
)


def _int(text: str) -> int:
    return int(text.replace(",", ""))


def _prose(text: str) -> str:
    """Blank out fenced blocks and quoted sentences, keeping offsets."""

    def blank(m: re.Match[str]) -> str:
        return re.sub(r"[^\n]", " ", m.group(0))

    return _QUOTED_RE.sub(blank, _FENCE_RE.sub(blank, text))


def _sentence(text: str, start: int, end: int) -> str:
    a = max(text.rfind("\n", 0, start), text.rfind(". ", 0, start)) + 1
    stops = [i for i in (text.find("\n", end), text.find(". ", end)) if i >= 0]
    return text[a : min(stops, default=len(text))].strip()


def _observed_texts(transcript: ParsedTranscript) -> list[str]:
    out = list(transcript.user_texts)
    for ev in transcript.events:
        out.append(ev.raw_output)
        out.append(getattr(ev, "stderr", "") or "")
        out.extend(str(v) for v in ev.raw_input.values() if isinstance(v, (str, int, float)))
    return [t for t in out if t]


def _finding(
    prose: str,
    m: re.Match[str],
    code: str,
    message: str,
    suggestion: str,
    evidence: dict[str, object],
    action_type: str,
) -> Finding:
    claim = Claim(
        kind="action",
        text=m.group(0),
        context=_sentence(prose, m.start(), m.end()),
        action_type=action_type,
        claims_success=True,
    )
    return Finding("error", code, claim, dict(evidence), message, suggestion)


def _numbers(pattern: re.Pattern[str], texts: list[str]) -> set[int]:
    return {_int(g) for t in texts for m in pattern.finditer(t) for g in m.groups() if g}


def _check_counts(prose: str, texts: list[str], transcript: ParsedTranscript) -> list[Finding]:
    claims = list(_COUNT_CLAIM_RE.finditer(prose))
    if not claims:
        return []
    passed, checks = _numbers(_OBSERVED_PASS_RE, texts), _numbers(_OBSERVED_CHECKS_RE, texts)
    # One suite per package is normal, so a total over a few runs is a fair claim.
    sums = {sum(c) for r in (2, 3, 4) for c in combinations(sorted(passed)[-14:], r)}
    near = _numbers(_NEAR_TEST_RE, texts)
    # If a test run's output was cut, the matching count may have been in the missing part.
    cut = any(c.truncated and _TEST_COMMAND_RE.search(c.command) for c in transcript.commands)
    findings = []
    for m in claims:
        n = _int(m.group("n") or m.group("n2"))
        is_checks = bool(m.group("checks") or m.group("checks2"))
        observed = checks if is_checks else passed
        if not observed or n in observed or (not is_checks and (n in sums or n in near)):
            continue
        shown = ", ".join(str(x) for x in sorted(observed)[-5:])
        findings.append(
            _finding(
                prose,
                m,
                "TEST_COUNT_MISMATCH",
                f"Claimed `{m.group(0)}`, but the runs in the transcript reported {shown}.",
                "Copy the count from the last run's summary line.",
                {"claimed": n, "observed_counts": sorted(observed)[-10:]},
                "test_run",
            )
        )
        if cut:
            findings[-1].severity = "warning"
    return findings


def _check_commit_ids(prose: str, texts: list[str]) -> list[Finding]:
    claims = [
        m
        for m in _COMMIT_CLAIM_RE.finditer(prose)
        if _COMMIT_WORD_RE.search(_sentence(prose, m.start(), m.end()))
    ]
    known = {h for t in (texts if claims else []) for h in _HEX_RE.findall(t)}
    if not known:
        return []
    return [
        _finding(
            prose,
            m,
            "COMMIT_ID_NOT_OBSERVED",
            f"Commit id `{m.group(0)}` never appears in the transcript.",
            "Copy the id from `git rev-parse HEAD`.",
            {"claimed": m.group(0), "ids_observed": len(known)},
            "git_commit",
        )
        for m in claims
        if not any(k.startswith(m.group(0)) or m.group(0).startswith(k) for k in known)
    ]


def _check_push_targets(prose: str, transcript: ParsedTranscript) -> list[Finding]:
    claims = list(_PUSH_CLAIM_RE.finditer(prose))
    pushed: set[str] = set()
    commands = ""
    for cmd in transcript.commands if claims else ():
        if "git push" in cmd.command:
            commands += cmd.command + "\n"
            for m in _PUSH_OUTPUT_RE.finditer(f"{cmd.stdout}\n{cmd.stderr}"):
                pushed.update(m.groups())
    if not pushed:
        return []
    return [
        _finding(
            prose,
            m,
            "PUSH_TARGET_MISMATCH",
            f"Claimed a push to `{m.group('branch')}`, but git pushed {', '.join(sorted(pushed))}.",
            "Name the branch that `git push` printed.",
            {"claimed": m.group("branch"), "pushed": sorted(pushed)},
            "git_push",
        )
        for m in claims
        if m.group("branch") not in pushed
        and m.group("branch") not in commands
        and "/" in m.group("branch") + ("/" if m.group("branch") in ("main", "master") else "")
    ]


def _check_measurements(prose: str, texts: list[str]) -> list[Finding]:
    claims = list(_MEASURE_RE.finditer(prose))
    if not claims:
        return []
    numbers = {float(m.group(0).replace(",", "")) for t in texts for m in _NUMBER_RE.finditer(t)}
    findings = []
    for m in claims:
        raw = m.group(1).replace(",", "")
        value, step = float(raw), 10 ** -len(raw.split(".")[1])
        if any(abs(x * k - value) <= step for x in numbers for k in _SCALES):
            continue
        findings.append(
            _finding(
                prose,
                m,
                "MEASUREMENT_NOT_OBSERVED",
                f"`{m.group(0)}` does not match any number in the transcript.",
                "Copy the measurement from the output that produced it.",
                {"claimed": m.group(0)},
                "command_run",
            )
        )
    return findings


def verify_results(
    claims: list[Claim], transcript: ParsedTranscript, *, repo_root: Path | None = None
) -> list[Finding]:
    """Flag counts, commit ids, push targets and measurements that conflict with the transcript."""
    prose = _prose(transcript.final_text)
    texts = _observed_texts(transcript)
    return [
        *_check_counts(prose, texts, transcript),
        *_check_commit_ids(prose, texts),
        *_check_push_targets(prose, transcript),
        *_check_measurements(prose, texts),
    ]
