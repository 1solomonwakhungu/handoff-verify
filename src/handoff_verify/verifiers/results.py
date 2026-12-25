"""Compare reported results with the results the transcript recorded.

The other verifiers ask whether something happened. These checks ask whether the value the message
gives matches the log: test counts, commit ids and measurements. A value that also
appears in the user's own messages is never flagged, because it came with the request.
"""

from __future__ import annotations

import re
from pathlib import Path

from handoff_verify.models import Claim, Finding, ParsedTranscript

_FENCE_RE = re.compile(r"^[ \t]*(```|~~~).*?^[ \t]*\1[^\n]*$", re.S | re.M)
_QUOTED_RE = re.compile('["\u201c][^"\u201c\u201d\n]{0,300}["\u201d]')

# A count, with a length limit so that a long run of digits cannot slow the search down or overflow.
_N = r"(?<!\d,)(?<![\w.])(\d{1,3}(?:,\d{3})+|\d{1,9})(?![\d,]*\d)"
# Only the plain form is compared: "54 tests pass", "All 54 tests pass", "13/13 CI checks passed".
# "12 new tests", "52 of 54" or "Node 20 tests" may be true whatever the run printed.
_COUNT_CLAIM_RE = re.compile(
    r"(?:^|[.;:!(]|[-*]|\b(?:all|and|with))[ \t*]*(?<![\d,./])(?P<n>\d{1,3}(?:,\d{3})+|\d{1,9})"
    r"(?:/(?P=n))?\s+(?:(?P<checks>(?:ci|github) checks)|(?:unit )?(?:tests?|specs?))"
    r"\s+(?:(?:are|now|all|still)\s+)*(?:pass(?:ed|es|ing)?|green)\b",
    re.I | re.M,
)
_NOT_THIS_RUN_RE = re.compile(
    r"\b(?:if|once|when|until|after|before|over|about|around|roughly|nearly|almost|least|than"
    r"|should|will|was|were|had|previous(?:ly)?|earlier|originally|baseline|upstream|on `?main)\b",
    re.I,
)
# Every number a runner prints beside a result word: pytest, cargo, jest, mocha, node --test, bun,
# TAP, unittest, XCTest, JUnit, `gh pr checks`.
_RESULT_RE = re.compile(
    rf"{_N}\s+(?:tests?|specs?|examples?|passed|passing|skipped|ignored|todo|total|successful"
    r"|pending|ok)\b"
    r"|\b(?:pass(?:ed)?|tests? run|tests?|specs?|total|collected|ok)[:\s(]+(\d{1,9})\b",
    re.I,
)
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


def _check_counts(prose: str, texts: list[str], transcript: ParsedTranscript) -> list[Finding]:
    claims = [
        m
        for m in _COUNT_CLAIM_RE.finditer(prose)
        if not _NOT_THIS_RUN_RE.search(_sentence(prose, m.start("n"), m.end()))
    ]
    if not claims:
        return []
    printed = [
        int(g.replace(",", ""))
        for t in texts
        for m in _RESULT_RE.finditer(t)
        for g in m.groups()
        if g
    ]
    if not any(printed):
        return []
    # One suite per package or binary is normal, so any sum of printed numbers is a fair claim.
    # Bit n of `sums` says whether n can be reached.
    largest = max(int(m.group("n").replace(",", "")) for m in claims)
    if largest > 100_000:
        return []
    sums, mask = 1, (1 << (largest + 1)) - 1
    for x in printed:
        if x <= largest:
            sums |= (sums << x) & mask
    # If a test run's output was cut, the matching count may have been in the missing part.
    cut = any(c.truncated and _TEST_COMMAND_RE.search(c.command) for c in transcript.commands)
    shown = ", ".join(str(x) for x in sorted({x for x in printed if x})[-5:])
    findings = []
    for m in claims:
        n = int(m.group("n").replace(",", ""))
        if sums >> n & 1:
            continue
        findings.append(
            _finding(
                prose,
                m,
                "TEST_COUNT_MISMATCH",
                f"Claimed `{m.group(0).strip(' .;:!(*-')}`, but the runs in the transcript "
                f"reported {shown}.",
                "Copy the count from the last run's summary line.",
                {"claimed": n, "observed_counts": sorted(set(printed))[-10:]},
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
    """Flag counts, commit ids and measurements that conflict with the transcript."""
    prose = _prose(transcript.final_text)
    texts = _observed_texts(transcript)
    return [
        *_check_counts(prose, texts, transcript),
        *_check_commit_ids(prose, texts),
        *_check_measurements(prose, texts),
    ]
