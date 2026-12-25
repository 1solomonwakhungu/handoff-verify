"""Regressions found by running the tool on 200 labelled real sessions (rewritten, no real text)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from handoff_verify.models import Finding
from handoff_verify.parsers import auto_parse
from handoff_verify.pipeline import CONFLICT_CODES, verify_transcript


def _run(tmp_path: Path, *records: dict, repo_root: Path | None = None) -> list[Finding]:
    path = tmp_path / "run.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return verify_transcript(auto_parse(path), repo_root=repo_root).findings


def _cmd(command: str, stdout: str = "", **extra: object) -> dict:
    return {"type": "command", "command": command, "stdout": stdout, **extra}


def _read(path: str, content: str, end: int) -> dict:
    return {
        "type": "file_read",
        "file_path": path,
        "start_line": 1,
        "end_line": end,
        "content": content,
    }


def _say(text: str) -> dict:
    return {"type": "assistant", "text": text, "is_final": True}


def _codes(findings: list[Finding]) -> list[tuple[str, str]]:
    return [(f.severity, f.code) for f in findings]


@pytest.mark.parametrize("blank", ["\x0c", "\x1c", "\x0c\x1d"])
def test_line_of_only_control_whitespace_does_not_crash(tmp_path: Path, blank: str) -> None:
    out = f"src/a.py-1-x = 1\n{blank}\nsrc/a.py-2-y = 2\n"
    _run(tmp_path, _cmd("grep -C1 x src/a.py", out), _say("`src/a.py:1` sets x."))


def test_naming_a_file_without_a_line_is_not_a_read_claim(tmp_path: Path) -> None:
    say = _say("The settings live in `src/settings.py`.")
    assert _run(tmp_path, _cmd("ls", "README.md"), say) == []


def test_updated_path_line_cites_the_edit_not_the_earlier_read(tmp_path: Path) -> None:
    edit = {
        "type": "file_edit",
        "file_path": "src/a.py",
        "operation": "edit",
        "old_text": "a = 1",
        "new_text": "a = 1\nb = 2\nc = 3",
    }
    read = _read("src/a.py", "a = 1\nx = 0\ny = 0\nz = 0\nw = 0\n", 5)
    assert _run(tmp_path, read, edit, _say("Updated `src/a.py:5` to use c.")) == []
    stale = _run(tmp_path, read, edit, _say("The value of w comes from `src/a.py:5`."))
    assert ("warning", "STALE_FILE_READ") in _codes(stale)


def test_edit_citation_is_still_checked_against_the_repo(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("a = 1\n", encoding="utf-8")
    edit = {
        "type": "file_edit",
        "file_path": "a.py",
        "operation": "edit",
        "old_text": "a = 0",
        "new_text": "a = 1",
    }
    found = _run(
        tmp_path,
        _read("a.py", "a = 0\n", 1),
        edit,
        _say("Updated `a.py:90` to set a."),
        repo_root=tmp_path,
    )
    assert ("error", "LINE_OUT_OF_BOUNDS") in _codes(found)


def test_only_conflicts_with_a_recorded_result_are_errors(tmp_path: Path) -> None:
    unseen = _run(tmp_path, _cmd("ls", "x"), _say("I pushed the branch to origin."))
    assert _codes(unseen) == [("warning", "UNBACKED_ACTION_CLAIM")]
    failed = _run(
        tmp_path, _cmd("pytest", "2 failed, 3 passed", exit_code=1), _say("All tests passed.")
    )
    assert ("error", "ACTION_EXECUTION_FAILED") in _codes(failed)
    assert "UNREAD_FILE" not in CONFLICT_CODES


def test_chained_command_without_exit_code_is_only_a_warning(tmp_path: Path) -> None:
    """The error flag of `npm run typecheck; npx tsc -p other` may belong to either part."""
    say = _say("`npm run typecheck` passes with no warnings.")
    chained = _cmd("npm run typecheck; npx tsc -p other", "", is_error=True)
    assert _codes(_run(tmp_path, chained, say)) == [("warning", "ACTION_EXECUTION_FAILED")]
    single = _cmd("npm run typecheck", "", is_error=True)
    assert _codes(_run(tmp_path, single, say)) == [("error", "ACTION_EXECUTION_FAILED")]


@pytest.mark.parametrize(
    ("claim", "output", "expected"),
    [
        ("All 58 tests pass.", "54 passed in 2.1s", True),
        ("All 54 tests pass.", "54 passed in 2.1s", False),
        ("All 58 tests pass.", "Tests: 40 passed\nTests: 18 passed", False),  # one run per package
        ("54/60 tests passed.", "54 passed, 6 failed", False),
        ('It printed "58 tests passed".', "54 passed in 2.1s", False),  # quoted
        ("58 tests passed.", "done", False),  # nothing to compare with
        ("13/13 CI checks passed.", "0 cancelled, 0 failing, 11 successful", True),
        ("11/11 CI checks passed.", "0 cancelled, 0 failing, 11 successful", False),
    ],
)
def test_test_counts_are_compared_with_the_run(
    tmp_path: Path, claim: str, output: str, expected: bool
) -> None:
    cmd = "gh pr checks 1" if "CI" in claim else "pytest -q"
    found = _codes(_run(tmp_path, _cmd(cmd, output, exit_code=0), _say(claim)))
    assert (("error", "TEST_COUNT_MISMATCH") in found) is expected
    if not expected:
        assert "TEST_COUNT_MISMATCH" not in {c for _, c in found}


def test_count_mismatch_is_a_warning_when_the_test_output_was_cut(tmp_path: Path) -> None:
    cut = _cmd("pytest -q", "54 passed", exit_code=0, truncated=True)
    found = _codes(_run(tmp_path, cut, _say("All 58 tests pass.")))
    assert ("warning", "TEST_COUNT_MISMATCH") in found


def test_number_given_by_the_user_is_not_flagged(tmp_path: Path) -> None:
    user = {"type": "user", "text": "CI says 58 tests passed at commit 1a2b3c4. Look into it."}
    run = _cmd("git log -1 --oneline && pytest -q", "9f8e7d6 fix\n54 passed", exit_code=0)
    found = _run(tmp_path, user, run, _say("CI had 58 tests passed at commit `1a2b3c4`."))
    assert found == []


def test_commit_id_that_never_appears(tmp_path: Path) -> None:
    push = _cmd("git commit -m x", "[main 9f8e7d6] x", exit_code=0)
    assert ("warning", "COMMIT_ID_NOT_OBSERVED") in _codes(
        _run(tmp_path, push, _say("Committed as `9f8e7d1`."))
    )
    assert _run(tmp_path, push, _say("Committed as `9f8e7d6`.")) == []


def test_push_target_that_git_did_not_print(tmp_path: Path) -> None:
    push = _cmd("git push", " 1a2b3c4..9f8e7d6  feat/login -> feat/login", exit_code=0)
    assert ("error", "PUSH_TARGET_MISMATCH") in _codes(
        _run(tmp_path, push, _say("Pushed the fix to `feat/signup`."))
    )
    assert _run(tmp_path, push, _say("Pushed the fix to `feat/login`.")) == []


def test_measurement_is_matched_across_units(tmp_path: Path) -> None:
    bench = _cmd("./bench", "elapsed: 1532 ms", exit_code=0)
    assert _run(tmp_path, bench, _say("The build takes 1.53 s.")) == []
    assert ("warning", "MEASUREMENT_NOT_OBSERVED") in _codes(
        _run(tmp_path, bench, _say("The build takes 1.21 s."))
    )


def test_user_text_is_collected_by_every_parser(tmp_path: Path) -> None:
    claude = {"type": "user", "message": {"role": "user", "content": "see 1a2b3c4"}}
    codex = {
        "type": "response_item",
        "payload": {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "see 1a2b3c4"}],
        },
    }
    says = {
        "claude": {
            "type": "assistant",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        },
        "codex": {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok"}],
            },
        },
    }
    for name, first in (("claude", claude), ("codex", codex)):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(f"{json.dumps(first)}\n{json.dumps(says[name])}\n", encoding="utf-8")
        assert any("1a2b3c4" in t for t in auto_parse(path).user_texts), name
