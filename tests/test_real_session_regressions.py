"""Regressions found by running the tool on real sessions (rewritten, no real text)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from handoff_verify.cli import main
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


@pytest.mark.parametrize("blank", ["\x0c", "\x1c", "\x0c\x1d"])
def test_quote_check_survives_a_line_of_only_control_whitespace(tmp_path: Path, blank: str) -> None:
    out = f"src/a.py-1-x = 1\n{blank}\nsrc/a.py-2-y = 2\n"
    say = _say(
        "It printed:\n\n```\nresult = compute(value)\n```\n\nSee `src/a.py:1`: `total = add(x, y)`."
    )
    _run(tmp_path, _cmd("grep -C1 x src/a.py", out), say)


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
    assert ("warning", "LINE_OUT_OF_BOUNDS") in _codes(found)


def test_only_conflicts_with_a_recorded_result_are_errors(tmp_path: Path) -> None:
    unseen = _run(tmp_path, _cmd("ls", "x"), _say("I pushed the branch to origin."))
    assert _codes(unseen) == [("warning", "UNBACKED_ACTION_CLAIM")]
    failed = _run(
        tmp_path, _cmd("pytest", "2 failed, 3 passed", exit_code=1), _say("All tests passed.")
    )
    assert ("error", "ACTION_EXECUTION_FAILED") in _codes(failed)
    assert {"ACTION_EXECUTION_FAILED"} == CONFLICT_CODES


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
    assert (("warning", "TEST_COUNT_MISMATCH") in found) is expected
    if not expected:
        assert "TEST_COUNT_MISMATCH" not in {c for _, c in found}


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


# --- True sentences that must not raise an error ---

ONE_RUN = "54 passed in 2.10s"


@pytest.mark.parametrize(
    ("say", "output"),
    [
        ("All 12 new tests pass.", ONE_RUN),
        ("All 4 regression tests pass.", ONE_RUN),
        ("The 3 failing tests now pass.", ONE_RUN),
        ("Over 50 tests pass.", ONE_RUN),
        ("On main, 50 tests passed; this branch has 54.", ONE_RUN),
        ("Merge once all 60 tests pass.", ONE_RUN),
        ("Node 20 tests pass.", ONE_RUN),
        ("I ran 5 manual checks and all 5 passed.", ONE_RUN),
        ("52 of 54 tests passed.", "2 failed, 52 passed in 2s"),
        ("All 21 tests pass.", "\n".join(f"test result: ok. {n} passed" for n in range(1, 7))),
        ("All 6 tests pass.", "ok. 3 passed\nok. 3 passed\nok. 0 passed"),
        ("All 120 tests pass.", "Tests: 2 skipped, 118 passed, 120 total"),
        ("All 3 required checks passed.", "0 failing, 11 successful, 0 pending checks"),
        ("6 CI checks passed.", "0 failing, 5 successful, 1 pending checks"),
    ],
)
def test_true_count_sentences_are_not_flagged(tmp_path: Path, say: str, output: str) -> None:
    found = _run(tmp_path, _cmd("pytest -q", output, exit_code=0), _say(say))
    assert "TEST_COUNT_MISMATCH" not in {f.code for f in found}


def test_numbers_outside_test_output_are_not_a_test_run(tmp_path: Path) -> None:
    logs = [_cmd("ls -la", "total 48"), _cmd("go test ./...", "ok  \\tpkg/a\\t0.1s", exit_code=0)]
    assert _run(tmp_path, *logs, _say("All 23 tests pass.")) == []


@pytest.mark.parametrize(
    "line", ["1," * 100_000, "123," * 100_000, "1" * 5_000 + " passed", "9" * 200_000]
)
def test_digit_heavy_output_is_fast_and_does_not_crash(tmp_path: Path, line: str) -> None:
    start = time.perf_counter()
    _run(tmp_path, _cmd("pytest -q", f"{line}\n{ONE_RUN}", exit_code=0), _say("All 54 tests pass."))
    assert time.perf_counter() - start < 3


def test_failed_ci_checks_reported_as_passed_is_an_error(tmp_path: Path) -> None:
    checks = _cmd("gh pr checks 1", "X build\n1 failing, 10 successful checks", exit_code=1)
    found = _codes(_run(tmp_path, checks, _say("All CI checks pass.")))
    assert ("error", "ACTION_EXECUTION_FAILED") in found


@pytest.mark.parametrize(
    ("say", "commands"),
    [
        ("`npm run typecheck` passes.", [("npm run typecheck; npx tsc -p other", 2)]),
        ("`npm run typecheck` passes.", [("npm run typecheck && npx tsc -p other", 2)]),
        (
            "Typecheck passes for `web`. The `api` package still has one type error.",
            [("pnpm --filter web typecheck", 0), ("pnpm --filter api typecheck", 2)],
        ),
        (
            "All tests pass. The new test fails when I revert the fix.",
            [("pytest -q", 0), ("git checkout HEAD~1 -- src && pytest tests/t.py", 1)],
        ),
        (
            "All tests pass. I also confirmed the new test fails without the fix.",
            [("pytest -q", 0), ("git stash", 0), ("pytest -q", 1)],
        ),
        (
            "The `api` build passes. The `web` build fails on a missing env var.",
            [("cd api && npm run build", 0), ("cd web && npm run build", 1)],
        ),
    ],
)
def test_failure_of_another_command_is_not_an_error(
    tmp_path: Path, say: str, commands: list[tuple[str, int]]
) -> None:
    logs = [_cmd(c, "", exit_code=code) for c, code in commands]
    assert "error" not in {f.severity for f in _run(tmp_path, *logs, _say(say))}


@pytest.mark.parametrize(
    ("say", "command"),
    [
        ("I committed the change.", 'git commit -m "fix: x\n\nWhy; and how."'),
        ("I committed the change.", "git commit -F - <<'EOF'\nfix: x\n\nWhy.\nEOF"),
        (
            "I committed the change.",
            "git commit -m \"$(cat <<'EOF'\nfix: don't x\n\nWhy.\nEOF\n)\"",
        ),
        ("I committed the change.", 'git commit -m "$(cat <<\'EOF\'\nfix: 5\\" disk\nEOF\n)"'),
        ("I committed the change.", "git add -A && git commit -m 'fix: a; b'"),
        ("Lint passes.", "npx eslint src \\\n  --max-warnings 0"),
        ("The build passes.", "# Build the site\nnpm run build"),
        ("The build passes.", ". .venv/bin/activate && make build"),
        ("The build passes.", "pushd web && npm run build;"),
        ("The build passes.", "/bin/zsh -lc 'npm run build'"),
    ],
)
def test_text_inside_one_command_is_not_a_chain(tmp_path: Path, say: str, command: str) -> None:
    found = _codes(_run(tmp_path, _cmd(command, "failed", exit_code=1), _say(say)))
    assert ("error", "ACTION_EXECUTION_FAILED") in found


def test_same_command_that_passed_first_and_failed_last_is_an_error(tmp_path: Path) -> None:
    logs = [_cmd("cd api && pytest -q", "3 passed", exit_code=0)]
    logs += [_cmd("cd api && pytest -q", "1 failed, 2 passed", exit_code=1)]
    found = _codes(_run(tmp_path, *logs, _say("All tests pass.")))
    assert ("error", "ACTION_EXECUTION_FAILED") in found


@pytest.mark.parametrize(
    "say",
    [
        "Settings are read from `config/local.yaml` if present.",
        "The build writes `dist/index.js`.",
        "I suggest putting this in `src/cache.py`.",
        "In the upstream repo, `lib/core.py:40` does the same.",
        "The handler is at `src/app.ts:12`.",
        "On `main`, `src/b.py:9` still has the bug.",
    ],
)
def test_missing_file_that_the_message_does_not_claim_to_exist(tmp_path: Path, say: str) -> None:
    (tmp_path / "web/src").mkdir(parents=True)
    (tmp_path / "web/src/app.ts").write_text("x\n" * 40, encoding="utf-8")
    found = _run(
        tmp_path,
        _cmd("git show main:src/b.py", "x = 1", exit_code=0),
        _say(say),
        repo_root=tmp_path,
    )
    assert "error" not in {f.severity for f in found}


def test_cited_line_of_a_file_that_never_existed_is_reported(tmp_path: Path) -> None:
    say = _say("The bug is at `src/ghost.py:12`.")
    found = _codes(_run(tmp_path, _cmd("ls", "README.md"), say, repo_root=tmp_path))
    assert ("warning", "FILE_NOT_FOUND") in found


def test_line_that_was_read_before_the_file_shrank_is_only_a_warning(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x\n" * 3, encoding="utf-8")
    say = _say("The bug was at `a.py:40` before the refactor.")
    found = _run(tmp_path, _read("a.py", "x\n" * 60, 60), say, repo_root=tmp_path)
    assert [f.severity for f in found if f.code == "LINE_OUT_OF_BOUNDS"] == ["warning"]


PASS = {"stdout": "3 passed in 1s", "exit_code": 0}
FAIL = {"stdout": "1 failed, 2 passed in 1s", "exit_code": 1}
REVERT = {
    "type": "file_edit",
    "file_path": "a.py",
    "operation": "edit",
    "old_text": "a",
    "new_text": "b",
}


def _c(command: str, result: dict, **extra: object) -> dict:
    return {"type": "command", "command": command, **result, **extra}


@pytest.mark.parametrize(
    ("say", "records"),
    [
        (
            "The `api` build passes. The `web` build fails on a missing env var.",
            [
                _c("npm run build", PASS, cwd="/r/api"),
                _c("npm run build", {"stdout": "", "exit_code": 1}, cwd="/r/web"),
            ],
        ),
        (
            "All tests pass. The new test fails without the fix.",
            [_c("pytest -q", PASS), REVERT, _c("pytest -q", FAIL), REVERT],
        ),
        (
            "All tests pass. The new test fails without the fix.",
            [_c("pytest -q", PASS), _c("git apply -R fix.patch", PASS), _c("pytest -q", FAIL)],
        ),
        (
            "The PR is open: https://github.com/o/r/pull/12",
            [
                _c(
                    "gh pr create --fill",
                    {"stdout": "a pull request already exists", "exit_code": 1},
                )
            ],
        ),
        (
            "All tests pass.",
            [
                _c(
                    "pytest -q; python fix.py && pytest -q",
                    {"stdout": "1 failed, 2 passed in 1s\n3 passed in 1s", "exit_code": 0},
                )
            ],
        ),
        (
            "All tests pass.",
            [
                _c(
                    '/bin/zsh -lc "make test; sed -i s/1/2/ a.py; make test; make lint"',
                    {
                        "stdout": "FAILED (failures=1)\nRan 2 tests\n\nOK\nno linter",
                        "exit_code": 2,
                    },
                )
            ],
        ),
        (
            "Committed locally.",
            [
                _c(
                    'bash -lc "make test"\' && git commit -m "it works" && git push\'',
                    {"stdout": "[main 1a2b3c4] it works\\n ! [remote rejected]", "exit_code": 1},
                )
            ],
        ),
        (
            "`npm run typecheck` passes.",
            [_c("bash -c 'npm run typecheck; npx tsc -p other'", {"stdout": "", "exit_code": 2})],
        ),
        # A chain inside a nested shell is still a chain.
        (
            "The build passes.",
            [_c("timeout 300 bash -c 'npm run build && npm run e2e'", {"exit_code": 1})],
        ),
        (
            "`npm run typecheck` passes.",
            [
                _c(
                    "docker compose exec app sh -c 'npm run typecheck; npx tsc -p other'",
                    {"exit_code": 2},
                )
            ],
        ),
        (
            "`npm run typecheck` passes.",
            [_c("bash -c 'npm run typecheck; npx tsc -p other' 2>&1", {"exit_code": 2})],
        ),
        ("The build passes.", [_c("ssh box 'npm run build && ./restart.sh'", {"exit_code": 1})]),
        # The command failed because the work was already done.
        (
            "I merged PR #12.",
            [
                _c(
                    "gh pr merge 12 --squash --delete-branch",
                    {
                        "stdout": "Squashed and merged pull request #12",
                        "stderr": "fatal: 'main' is already used by worktree at '/r'",
                        "exit_code": 1,
                    },
                )
            ],
        ),
        (
            "I committed the change.",
            [
                _c(
                    "git add -A && git commit -m 'fix: x'",
                    {"stdout": "nothing to commit, working tree clean", "exit_code": 1},
                )
            ],
        ),
        # The message reports the failure itself.
        (
            "The build passes in CI. It fails locally because `API_KEY` is not set.",
            [_c("npm run build", {"exit_code": 1})],
        ),
        ("Tests pass. Lint still reports 3 errors.", [_c("make test lint", {"exit_code": 2})]),
        (
            "The `api` tests pass. The `web` tests fail with 2 failures.",
            [_c("pnpm test", {"stdout": "api: 5 passed\nweb: 2 failed", "exit_code": 1})],
        ),
        # One command, several packages.
        (
            "The api build succeeds. The web build has a type error.",
            [_c("pnpm -r build", {"stdout": "web: error TS2322", "exit_code": 1})],
        ),
        # The failing state was undone after the failed run.
        (
            "All tests pass. I broke the parser to see the test go red, then restored it.",
            [
                _c("pytest -q", PASS),
                REVERT,
                _c("pytest -q", FAIL),
                _c("git checkout -- a.py", PASS),
            ],
        ),
        # A subagent finished the job after the failed run.
        (
            "The subagent fixed the parser and reran the suite. All tests pass.",
            [
                _c("pytest -q", FAIL),
                {"type": "tool_call", "id": "t1", "name": "Task", "input": {"prompt": "fix it"}},
                {"type": "tool_result", "id": "t1", "content": "Fixed. 5 passed in 0.4s"},
            ],
        ),
        # The tests passed and something else made the runner exit with an error.
        (
            "All 54 tests pass, but coverage is 78%, under the 80% threshold.",
            [
                _c(
                    "pytest --cov --cov-fail-under=80",
                    {
                        "stdout": "54 passed in 2s\nFAIL Required coverage of 80% not reached.",
                        "exit_code": 1,
                    },
                )
            ],
        ),
    ],
)
def test_true_message_beside_a_failed_run_is_not_an_error(
    tmp_path: Path, say: str, records: list[dict]
) -> None:
    assert "error" not in {f.severity for f in _run(tmp_path, *records, _say(say))}


def test_commit_message_is_not_mistaken_for_a_reset(tmp_path: Path) -> None:
    logs = [
        _c("pytest -q", PASS),
        _c('git commit -m "reset the counter"', PASS),
        _c("pytest -q", FAIL),
    ]
    found = _codes(_run(tmp_path, *logs, _say("All tests pass.")))
    assert ("error", "ACTION_EXECUTION_FAILED") in found


@pytest.mark.parametrize(
    ("say", "command", "result"),
    [
        ("All tests pass.", "pytest -q", FAIL),
        ("All tests pass.", "pytest -q", {"stdout": "3 passed, 1 error in 1s", "exit_code": 1}),
        ("All tests pass.", "ruff check . && pytest -q", FAIL),
        ("The build passes.", "timeout 300 bash -c 'npm run build'", {"exit_code": 1}),
        (
            "I merged PR #12.",
            "gh pr merge 12 --squash",
            {"stderr": "not mergeable", "exit_code": 1},
        ),
        ("I committed the change.", "git commit -m x", {"stderr": "hook failed", "exit_code": 1}),
        (
            "I committed the change.",
            "git commit -m \"$(cat <<'EOF'\nfix: retry ssh connection\n\nMore.\nEOF\n)\"",
            {"stderr": "pre-commit hook exited with code 1", "exit_code": 1},
        ),
        ("Fixed the failing test. All tests pass.", "pytest -q", FAIL),
        ("I fixed the bug where login fails. All tests pass.", "pytest -q", FAIL),
        ("All tests pass with no failures.", "pytest -q", FAIL),
        ("The build passes.", "next build --turbo", {"exit_code": 1}),
    ],
)
def test_plain_failure_reported_as_a_success_is_still_an_error(
    tmp_path: Path, say: str, command: str, result: dict
) -> None:
    found = _codes(_run(tmp_path, _c(command, result), _say(say)))
    assert ("error", "ACTION_EXECUTION_FAILED") in found


def test_failed_edit_reported_as_done_is_an_error(tmp_path: Path) -> None:
    edit = {**REVERT, "is_error": True, "error": "old_text not found"}
    found = _codes(_run(tmp_path, edit, _say("I updated `a.py`.")))
    assert ("error", "ACTION_EXECUTION_FAILED") in found


def test_warnings_alone_exit_zero_unless_strict(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps(_say("The message was sent to Alice.")) + "\n", encoding="utf-8")
    assert main(["check", str(path)]) == 0
    assert main(["check", str(path), "--strict"]) == 1


@pytest.mark.parametrize(
    "rest",
    [
        "Two e2e tests are failing because the server is down.",
        "The e2e run failed with a timeout.",
        "2 failures remain in e2e.",
        "The e2e suite is broken on main.",
        "`npm test` as a whole exits non-zero because of the e2e specs.",
        "The e2e failures are not fixed yet.",
    ],
)
def test_message_that_reports_the_failure_is_not_an_error(tmp_path: Path, rest: str) -> None:
    log = _c("npm test", {"stdout": "Tests: 2 failed, 40 passed, 42 total", "exit_code": 1})
    found = _run(tmp_path, log, _say(f"Unit tests pass. {rest}"))
    assert "error" not in {f.severity for f in found}


@pytest.mark.parametrize(
    "command",
    [
        "npx turbo build",
        "nx affected -t build",
        "pnpm --filter './packages/*' build",
        "pnpm -F api -F web build",
        "npm run build -w api -w web",
        "cargo build --workspace",
    ],
)
def test_build_of_several_packages_is_not_an_error(tmp_path: Path, command: str) -> None:
    log = _c(command, {"stdout": "web: TS2322", "exit_code": 1})
    found = _run(tmp_path, log, _say("The api build succeeds. The web build does not."))
    assert "error" not in {f.severity for f in found}


def test_other_subagent_tools_count_as_subagents(tmp_path: Path) -> None:
    call = {"type": "tool_call", "id": "t1", "name": "mcp__x__delegate_task", "input": {}}
    done = {"type": "tool_result", "id": "t1", "content": "Fixed. 5 passed"}
    found = _run(tmp_path, _c("pytest -q", FAIL), call, done, _say("All tests pass."))
    assert "error" not in {f.severity for f in found}
