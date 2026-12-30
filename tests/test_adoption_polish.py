"""Tests for PR #6 adoption polish: 5 real-session false-alarm fixes, hook UX, doctor, plugin."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from handoff_verify import __version__
from handoff_verify.cli import main
from handoff_verify.doctor import format_doctor_text, run_doctor
from handoff_verify.hooks import run_claude_code_hook
from handoff_verify.parsers import auto_parse
from handoff_verify.pipeline import verify_transcript

REPO_ROOT = Path(__file__).resolve().parents[1]


def _bash(tool_id: str, command: str, output: str) -> list[dict]:
    return [
        {
            "type": "assistant",
            "cwd": "/repo",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": tool_id,
                        "name": "Bash",
                        "input": {"command": command},
                    }
                ],
            },
        },
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": output}],
            },
        },
    ]


def _read(tool_id: str, file_path: str, content: str) -> list[dict]:
    return [
        {
            "type": "assistant",
            "cwd": "/repo",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": tool_id,
                        "name": "Read",
                        "input": {"file_path": file_path},
                    }
                ],
            },
        },
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": content}],
            },
        },
    ]


def _tool(tool_id: str, name: str, raw_input: dict, output: str) -> list[dict]:
    return [
        {
            "type": "assistant",
            "cwd": "/repo",
            "message": {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": tool_id, "name": name, "input": raw_input}],
            },
        },
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": output}],
            },
        },
    ]


def _final(text: str) -> dict:
    return {
        "type": "assistant",
        "cwd": "/repo",
        "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
    }


def _codes(tmp_path: Path, records: list[dict]) -> list[tuple[str, str]]:
    path = tmp_path / "session.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    report = verify_transcript(auto_parse(path), strict=True)
    return [(f.severity, f.code) for f in report.findings]


# --- 1A: Redirected output read back ---


def test_redirected_sed_and_tee_readback_ground_pointers_and_quotes(tmp_path: Path) -> None:
    # 1. `sed -n '10,20p' src/tax.py > /tmp/slice.log` then `Read /tmp/slice.log`
    records = [
        *_bash("b1", "sed -n '10,20p' src/tax.py > /tmp/slice.log", ""),
        *_read(
            "r1",
            "/tmp/slice.log",
            "     1→def compute(x):\n     2→    return round(x * 1.07, 2)\n",
        ),
        _final("`src/tax.py:10-11` returns `return round(x * 1.07, 2)`."),
    ]
    assert _codes(tmp_path, records) == []

    # 2. `sed -n '10,20p' src/tax.py | tee /tmp/slice.log` preserves exact window directly
    tee_records = [
        *_bash(
            "b1",
            "sed -n '10,20p' src/tax.py | tee /tmp/slice.log",
            "def compute(x):\n    return round(x * 1.07, 2)\n",
        ),
        _final("`src/tax.py:10-11` returns `return round(x * 1.07, 2)`."),
    ]
    assert _codes(tmp_path, tee_records) == []

    # 3. `grep -rn ... > /tmp/hits.log` then `Read /tmp/hits.log` credits grep hits & quotes
    grep_redir = [
        *_bash("b1", "grep -rn 'retry_limit' src/ > /tmp/hits.log", ""),
        *_read(
            "r1",
            "/tmp/hits.log",
            "     1→src/net.py:42:    if attempts >= retry_limit:\n",
        ),
        _final("`src/net.py:42` checks `if attempts >= retry_limit:`."),
    ]
    assert _codes(tmp_path, grep_redir) == []

    # 4. Redirected file NEVER read back -> still UNREAD_FILE + QUOTE_NOT_FOUND
    unread_redir = [
        *_bash("b1", "sed -n '10,20p' src/tax.py > /tmp/slice.log", ""),
        _final("`src/tax.py:11` returns `return round(x * 1.07, 2)`."),
    ]
    codes = {c for _, c in _codes(tmp_path, unread_redir)}
    assert "UNREAD_FILE" in codes
    assert "QUOTE_NOT_FOUND" in codes

    # 5. Redirected file read back, but citing line OUTSIDE the redirected window -> fails
    oob_redir = [
        *_bash("b1", "sed -n '10,12p' src/tax.py > /tmp/slice.log", ""),
        *_read("r1", "/tmp/slice.log", "     1→line10\n     2→line11\n     3→line12\n"),
        _final("`src/tax.py:90` handles errors."),
    ]
    assert ("warning", "LINE_OUT_OF_READ_WINDOW") in _codes(tmp_path, oob_redir)

    # 6. Redirected file overwritten by explicit Write before Read -> does NOT credit old source
    overwritten_redir = [
        *_bash("b1", "sed -n '10,12p' src/tax.py > /tmp/slice.log", ""),
        *_tool("w1", "Write", {"file_path": "/tmp/slice.log", "content": "unrelated\n"}, "ok"),
        *_read("r1", "/tmp/slice.log", "     1→unrelated\n"),
        _final("`src/tax.py:11` handles errors."),
    ]
    assert ("warning", "UNREAD_FILE") in _codes(tmp_path, overwritten_redir)

    # 7. Shell overwrite (`echo ... > /tmp/slice.log`) invalidates earlier redirect provenance
    shell_overwrite = [
        *_bash("b1", "sed -n '10,12p' src/tax.py > /tmp/slice.log", ""),
        *_bash("b2", "echo unrelated > /tmp/slice.log", ""),
        *_read("r1", "/tmp/slice.log", "     1→unrelated\n"),
        _final("`src/tax.py:11` handles errors."),
    ]
    assert ("warning", "UNREAD_FILE") in _codes(tmp_path, shell_overwrite)

    # 8. Same-command tie (`cmd1 > f; cmd2 > f`): later overwrite wins
    same_cmd_tie = [
        *_bash(
            "b1",
            "sed -n '10,12p' src/tax.py > /tmp/s.log ; sed -n '1,3p' src/other.py > /tmp/s.log",
            "",
        ),
        *_read("r1", "/tmp/s.log", "     1→o1\n     2→o2\n     3→o3\n"),
        _final("`src/tax.py:11` handles errors."),
    ]
    assert ("warning", "UNREAD_FILE") in _codes(tmp_path, same_cmd_tie)

    # 9. Append (`>>`) credits both sources without over-extending single-file line mapping
    appended = [
        *_bash(
            "b1",
            "sed -n '1,3p' src/a.py > /tmp/both.log ; sed -n '1,3p' src/b.py >> /tmp/both.log",
            "",
        ),
        *_read("r1", "/tmp/both.log", "     1→a1\n     2→b1\n"),
        _final("Checked `src/a.py:1` and `src/b.py:2`."),
    ]
    assert _codes(tmp_path, appended) == []

    # 10. Partial `tail -5` read-back of a large redirected slice MUST NOT credit line 1
    tail_readback = [
        *_bash("b1", "sed -n '1,400p' src/big.py > /tmp/big.log", ""),
        *_bash("b2", "tail -5 /tmp/big.log", "line396\nline397\nline398\nline399\nline400\n"),
        _final("`src/big.py:10` initializes the cache."),
    ]
    assert ("warning", "UNREAD_FILE") in _codes(tmp_path, tail_readback)

    # 11. Compound `sed -n '10,12p' ... > /tmp/s.log && cat /tmp/s.log` stays bounded to 10-12
    compound_cat_oob = [
        *_bash(
            "b1",
            "sed -n '10,12p' src/tax.py > /tmp/s.log && cat /tmp/s.log",
            "line10\nline11\nline12\n",
        ),
        _final("`src/tax.py:300` computes discounts."),
    ]
    assert ("warning", "LINE_OUT_OF_READ_WINDOW") in _codes(tmp_path, compound_cat_oob)


# --- 1B: grep -n / rg -n context & adjacent lines ---


def test_grep_context_flags_and_adjacent_lines(tmp_path: Path) -> None:
    # 1. `rg -n -C 2` emits `file-line-content` context lines; both pointers & quotes pass
    rg_ctx = [
        *_bash(
            "b1",
            "rg -n -C 2 'validate_sig' src/",
            (
                "src/sec/hmac.py-19-def verify_request(req):\n"
                "src/sec/hmac.py:20:    if not validate_sig(req.body, req.sig):\n"
                "src/sec/hmac.py-21-        raise ForbiddenError('bad sig')\n"
            ),
        ),
        _final(
            "`src/sec/hmac.py:19-21` checks signatures and raises "
            "`raise ForbiddenError('bad sig')`."
        ),
    ]
    assert _codes(tmp_path, rg_ctx) == []

    # Context lines themselves must NOT get extra ±2 expansion (24 ± 2 = 22..26, NOT 20)
    rg_ctx_tight = [
        *_bash(
            "b1",
            "rg -n -C 2 'rate_limit' src/",
            (
                "src/api/limiter.py-22-def f():\n"
                "src/api/limiter.py-23-    x = 1\n"
                "src/api/limiter.py:24:    if req > rate_limit:\n"
                "src/api/limiter.py-25-        raise Err()\n"
                "src/api/limiter.py-26-    return x\n"
            ),
        ),
        _final("`src/api/limiter.py:20` sets defaults."),
    ]
    assert ("warning", "UNREAD_FILE") in _codes(tmp_path, rg_ctx_tight)

    # Glued `-rnC3`, `--context=3`, hyphen-digit filename `docs/adr-0001-x.md-12-...`, and `| head`
    hyphen_ctx = [
        *_bash(
            "b1",
            "rg -rnC3 'decision' docs/",
            (
                "docs/adr-0001-x.md-11-## Context\n"
                "docs/adr-0001-x.md:12:The decision uses token_bucket(rate, cap).\n"
                "docs/adr-0001-x.md-13-Fallback is reject_request(req).\n"
            ),
        ),
        _final("`docs/adr-0001-x.md:11-13` specifies `reject_request(req)`."),
    ]
    assert _codes(tmp_path, hyphen_ctx) == []

    trunc_ctx = [
        *_bash(
            "b1",
            "rg -n --context=20 'rate_limit' src/ | head -n 1",
            "src/api/limiter.py:24:    if req > rate_limit:\n",
        ),
        _final("`src/api/limiter.py:40` sets retry delay."),
    ]
    assert ("warning", "UNREAD_FILE") in _codes(tmp_path, trunc_ctx)

    # 2. Adjacent line (±2) next to `grep -n` hit passes, while far line still fails
    grep_adj = [
        *_bash("b1", "grep -rn 'MAX_ITEMS' src/", "src/cfg.py:30:MAX_ITEMS = 100\n"),
        _final("`src/cfg.py:31` configures the batch bound."),
    ]
    assert _codes(tmp_path, grep_adj) == []

    grep_far = [
        *_bash("b1", "grep -rn 'MAX_ITEMS' src/", "src/cfg.py:30:MAX_ITEMS = 100\n"),
        _final("`src/cfg.py:150` configures the batch bound."),
    ]
    assert ("warning", "UNREAD_FILE") in _codes(tmp_path, grep_far)

    # 3. Single-file `grep -n` joined with `;` credits bare `42:content` lines
    #    (while ISO dates from `&& date` do not credit bogus year line numbers)
    compound_grep = [
        *_bash(
            "b1",
            "grep -n 'TIMEOUT' src/client.py ; echo 2026-11-23-ok",
            "42:TIMEOUT = 15\n2026-11-23-ok\n",
        ),
        _final("`src/client.py:42-43` sets the timeout."),
    ]
    assert _codes(tmp_path, compound_grep) == []

    compound_date_leak = [
        *_bash(
            "b1",
            "grep -n 'TIMEOUT' src/client.py ; echo 2026-11-23-ok",
            "42:TIMEOUT = 15\n2026-11-23-ok\n",
        ),
        _final("`src/client.py:2026` is bogus."),
    ]
    assert ("warning", "UNREAD_FILE") in _codes(tmp_path, compound_date_leak)


# --- 1C: Parent relaying subagent citations under different path spellings ---


def test_parent_relay_subagent_and_unique_basename_matching(tmp_path: Path) -> None:
    # 1. Subagent reports full path range & bare filename; parent relays under alternate spellings
    records = [
        *_tool(
            "ag1",
            "Agent",
            {"description": "Audit auth"},
            (
                "Checked `/repo/src/auth/jwt.py:15-24` (`verify_jwt(token, key)`) "
                "and `session.py:8` (`is_revoked(sid)`)."
            ),
        ),
        *_read("r1", "/repo/src/pkg/app.py", "     1→def start():\n     2→    return True\n"),
        _final(
            "Relaying findings:\n"
            "- `jwt.py:18-22` calls `verify_jwt(token, key)`.\n"
            "- `src/auth/session.py:8` checks `is_revoked(sid)`.\n"
            "- `app.py:1-2` starts the service."
        ),
    ]
    assert _codes(tmp_path, records) == []

    # 2. Reading a doc (Read tool, NOT Agent/Task) that mentions `src/x.py:10-200` MUST NOT
    #    launder `src/x.py:150` as observed!
    doc_launder = [
        *_read(
            "r1",
            "/repo/README.md",
            "     1→See `src/x.py:10-200` for details.\n",
        ),
        _final("Checked `src/x.py:150` and confirmed it returns 0."),
    ]
    assert ("warning", "UNREAD_FILE") in _codes(tmp_path, doc_launder)

    # 3. Monorepo ambiguous basename (`src/a/app.py` + `src/b/app.py`) does not false-alarm on
    #    covered lines, while ambiguous suffix (`pkg/app.py`) never falls through to root `app.py`.
    monorepo_ok = [
        *_read("r1", "/repo/src/a/app.py", "     1→a1\n     2→a2\n"),
        *_read("r2", "/repo/src/b/app.py", "     1→b1\n     2→b2\n"),
        _final("`app.py:1` initializes the app."),
    ]
    assert _codes(tmp_path, monorepo_ok) == []

    suffix_no_wrong_fallback = [
        *_read("r1", "/repo/a/pkg/app.py", "     1→a1\n"),
        *_read("r2", "/repo/b/pkg/app.py", "     1→b1\n"),
        *_read("r3", "/repo/app.py", "     1→root1\n     2→root2\n     3→root3\n"),
        _final("`pkg/app.py:3` is a different file."),
    ]
    assert ("warning", "UNREAD_FILE") in _codes(tmp_path, suffix_no_wrong_fallback)


# --- 1D: Negated existence mentions ---


def test_negated_mentions_ignored_while_passive_unread_still_caught(tmp_path: Path) -> None:
    clean_negated = [
        *_read("r1", "/repo/src/app.py", "     1→def main():\n     2→    return 0\n"),
        _final(
            "Checked `src/app.py:1-2`. "
            "`src/app.py:99` does not exist, the file at `src/other.py:5` does not exist, "
            "there is no `foo.py:42`, `bar.py` wasn't found, and `baz.py:10` doesn't exist."
        ),
    ]
    assert _codes(tmp_path, clean_negated) == []

    # Code-review findings with "is missing <X>", ": missing <X>", "are missing <X>",
    # prepositional locatives ("The null check at `file:42` is missing."), "missing: path:line",
    # "without path:line", or later-clause "not found" MUST STILL FAIL!
    for fabricated in (
        "In `src/api/handler.py:42`, missing keys return 404 not found.",
        "`src/api/handler.py:42` is missing a null check.",
        "`src/api/handler.py:42`: missing error handling.",
        "`a.py:10` and `b.py:20` are missing validation.",
        "The guard was missing: `src/x.py:42`.",
        "Without `src/config.py:12` the fallback breaks.",
        "The null check at `src/api/handler.py:42` is missing.",
        "Validation in `src/x.py:42` was not found.",
        "The import at `src/app.py:3` no longer exists.",
    ):
        still_caught = [
            *_read("r1", "/repo/src/app.py", "     1→def main():\n     2→    return 0\n"),
            _final(fabricated),
        ]
        found = _codes(tmp_path, still_caught)
        assert any(
            sev == "warning" and code in ("UNREAD_FILE", "LINE_OUT_OF_READ_WINDOW")
            for sev, code in found
        ), f"{fabricated!r} -> {found}"


# --- 1E: Non-code absence phrases ---


def test_noncode_absence_phrases_ignored_while_code_usage_caught(tmp_path: Path) -> None:
    clean_prose = [
        *_read("r1", "/repo/src/app.py", "     1→def main():\n     2→    return 0\n"),
        _final(
            "Verified `src/app.py:1-2`. "
            "There is no usage limit, no usage docs needed, no usage in production yet, "
            "no open issue for this, no open PRs blocking merge, no errors, no warnings, "
            "and no changes elsewhere."
        ),
    ]
    assert _codes(tmp_path, clean_prose) == []

    # Genuine code-search absence claims (including singular usage & listing-framed open PRs)
    # MUST STILL trigger findings!
    for claim_text in (
        "There is no usage of `legacy_auth` anywhere in the codebase.",
        "There is no other usage of `legacy_auth`.",
        "There are no usages of `legacy_auth`.",
        "I checked and found no usage.",
        "There is no usage in `src/cli`.",
    ):
        caught = [
            *_read("r1", "/repo/src/app.py", "     1→def main():\n     2→    return 0\n"),
            _final(claim_text),
        ]
        assert ("warning", "NO_SEARCH_EVIDENCE") in _codes(tmp_path, caught), claim_text

    # Listing-framed "`gh pr list` returned no open PRs" with unread pagination cursor -> caught
    pr_pag_unread = [
        *_tool(
            "p1",
            "mcp__github__list_prs",
            {"repo": "acme/payments"},
            json.dumps({"items": [], "has_more": True, "nextCursor": "cur_2"}),
        ),
        _final("`gh pr list` returned no open PRs."),
    ]
    assert ("warning", "UNREAD_PAGINATION_CURSOR") in _codes(tmp_path, pr_pag_unread)


# --- 2: Hook UX (warning-only silence + --include-warnings + fail-open exit 1 + hook race) ---


def test_hook_warning_only_silent_by_default_and_cli_include_warnings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real warning-only transcript: excluded non-trivial directory `legacy`
    transcript = tmp_path / "warn_session.jsonl"
    records = [
        *_tool(
            "g1",
            "Grep",
            {"pattern": "old_fn", "glob": "!legacy/**", "output_mode": "content"},
            "No matches found",
        ),
        _final("There are no other callers of `old_fn` anywhere in the codebase."),
    ]
    transcript.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    # Confirm check sees the warning (and passes non-strict)
    report = verify_transcript(auto_parse(transcript))
    assert report.passed is True
    assert [(f.severity, f.code) for f in report.findings] == [("warning", "EXCLUDED_SEARCH_DIRS")]

    payload = json.dumps(
        {
            "hook_event_name": "Stop",
            "transcript_path": str(transcript),
            "stop_hook_active": False,
        }
    )

    # Default hook: silent exit 0
    res_default = run_claude_code_hook(payload, mode="advise")
    assert res_default.exit_code == 0
    assert res_default.stdout == ""
    assert res_default.stderr == ""

    # With --include-warnings via CLI: emits systemMessage only, exit 0
    import io
    import sys

    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    rc = main(["hook", "claude-code", "--mode", "advise", "--include-warnings"])
    assert rc == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert "EXCLUDED_SEARCH_DIRS" in data["systemMessage"]
    assert "hookSpecificOutput" not in data

    # --include-warnings under stop_hook_active=True: still exits 0 without additionalContext
    payload_active = json.dumps(
        {
            "hook_event_name": "Stop",
            "transcript_path": str(transcript),
            "stop_hook_active": True,
        }
    )
    res_active = run_claude_code_hook(payload_active, mode="block", include_warnings=True)
    assert res_active.exit_code == 0
    data_active = json.loads(res_active.stdout)
    assert "stop_hook_active" in data_active["systemMessage"]
    assert "hookSpecificOutput" not in data_active


# --- 3: Doctor command ---


def test_doctor_checks_all_states_and_json_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Isolate HOME and CLAUDE_CONFIG_DIR so host machine config never leaks into tests
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    # 1. Fresh directory with missing binary on PATH and no hooks -> status=warn, exit 0
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    rc_fresh = main(["doctor", "--json"])
    assert rc_fresh == 0
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "warn"
    assert data["ok"] is True
    assert data["healthy"] is False
    checks_by_name = {c["name"]: c for c in data["checks"]}
    assert checks_by_name["python_version"]["status"] == "ok"
    assert checks_by_name["binary_on_path"]["status"] == "warn"
    assert checks_by_name["claude_hooks"]["status"] == "warn"
    assert data["next_steps"]

    # 2. Create fake executable on PATH and install hooks -> READY (status=ok, exit 0)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_bin = bin_dir / "handoff-verify"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))

    assert main(["init", "--write"]) == 0
    capsys.readouterr()

    rc_ready = main(["doctor"])
    assert rc_ready == 0
    out_ready = capsys.readouterr().out
    assert "READY" in out_ready
    assert "[OK] python_version" in out_ready
    assert "[OK] binary_on_path" in out_ready
    assert "[OK] claude_hooks" in out_ready

    # 3. Malformed .claude/settings.json -> ERROR (exit 1)
    settings = tmp_path / ".claude" / "settings.json"
    settings.write_text("{broken json", encoding="utf-8")
    rc_bad = main(["doctor"])
    assert rc_bad == 1
    out_bad = capsys.readouterr().out
    assert "ISSUES FOUND" in out_bad
    assert "[ERROR] claude_hooks" in out_bad

    # 4. Valid settings.json referencing a missing binary -> ERROR (exit 1)
    settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "Stop": [
                        {
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "/no/such/handoff-verify hook claude-code",
                                }
                            ]
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    rc_missing_exe = main(["doctor"])
    assert rc_missing_exe == 1
    assert "not on PATH" in capsys.readouterr().out

    # 5. Simulated old Python version -> ERROR
    rep_old_py = run_doctor(cwd=tmp_path, python_version=(3, 10, 12))
    assert rep_old_py.has_errors is True
    assert "[ERROR] python_version" in format_doctor_text(rep_old_py)

    # 6. Env-prefixed and compound shell hook commands resolve executable properly
    #    (even when `cd` targets a directory named `handoff-verify`).
    settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "Stop": [
                        {
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": (
                                        "cd ~/Projects/handoff-verify && "
                                        "FOO=1 handoff-verify hook claude-code"
                                    ),
                                }
                            ]
                        }
                    ],
                    "SubagentStop": [
                        {
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "FOO=1 handoff-verify hook claude-code",
                                }
                            ]
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    rc_env_cmd = main(["doctor", "--settings", str(settings)])
    assert rc_env_cmd == 0
    assert "READY" in capsys.readouterr().out

    # 7. Partial-event hook config (only Stop, missing SubagentStop) -> WARN
    settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "Stop": [
                        {
                            "hooks": [
                                {"type": "command", "command": "handoff-verify hook claude-code"}
                            ]
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    rc_partial = main(["doctor", "--settings", str(settings)])
    assert rc_partial == 0
    out_partial = capsys.readouterr().out
    assert "missing SubagentStop" in out_partial

    # 8. Plugin detection + duplicate hook warning when both settings.json & plugin are active
    plugins_dir = fake_home / ".claude" / "plugins"
    plugins_dir.mkdir(parents=True)
    (plugins_dir / "installed_plugins.json").write_text(
        json.dumps({"plugins": {"handoff-verify@handoff-verify": {"enabled": True}}}),
        encoding="utf-8",
    )
    rc_dup = main(["doctor"])
    assert rc_dup == 0
    out_dup = capsys.readouterr().out
    assert "Duplicate hook configuration" in out_dup

    # Plugin alone (no settings.json) -> READY
    settings.unlink()
    rc_plugin_only = main(["doctor"])
    assert rc_plugin_only == 0
    out_plugin = capsys.readouterr().out
    assert "READY" in out_plugin
    assert "Claude Code plugin installed" in out_plugin


def test_doctor_and_init_handle_ephemeral_uvx_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    # Simulate running via uvx: handoff-verify lives only in uv's ephemeral archive-v0 dir,
    # while uvx itself lives on persistent PATH.
    uvx_cache_bin = tmp_path / "uv-cache" / "archive-v0" / "abc123" / "bin"
    uvx_cache_bin.mkdir(parents=True)
    ephemeral_hv = uvx_cache_bin / "handoff-verify"
    ephemeral_hv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    ephemeral_hv.chmod(0o755)

    persistent_bin = tmp_path / "usr-bin"
    persistent_bin.mkdir()
    uvx_bin = persistent_bin / "uvx"
    uvx_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    uvx_bin.chmod(0o755)

    monkeypatch.setenv("PATH", f"{uvx_cache_bin}{os.pathsep}{persistent_bin}")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))

    # 1. doctor must NOT claim binary_on_path is OK from the ephemeral uvx dir
    assert main(["doctor", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    checks = {c["name"]: c for c in data["checks"]}
    assert checks["binary_on_path"]["status"] == "warn"
    assert checks["binary_on_path"]["details"]["found"] is False
    assert checks["binary_on_path"]["details"]["ephemeral_path"] == str(ephemeral_hv)
    joined_steps = "\n".join(data["next_steps"])
    assert "uvx handoff-verify" in joined_steps
    assert "uv tool install handoff-verify" in joined_steps

    # 2. init --write under ephemeral uvx without --command writes a working uvx hook
    assert main(["init", "--write"]) == 0
    captured = capsys.readouterr()
    assert "uvx handoff-verify hook claude-code" in captured.out
    settings = tmp_path / ".claude" / "settings.json"
    saved = json.loads(settings.read_text(encoding="utf-8"))
    hook_cmd = saved["hooks"]["Stop"][0]["hooks"][0]["command"]
    assert hook_cmd.startswith("uvx handoff-verify hook claude-code")

    # 3. doctor now reports READY with no repeat advice because hooks run through uvx on PATH
    assert main(["doctor", "--json"]) == 0
    after = json.loads(capsys.readouterr().out)
    after_checks = {c["name"]: c for c in after["checks"]}
    assert after["status"] == "ok"
    assert after["healthy"] is True
    assert after["next_steps"] == []
    assert after_checks["binary_on_path"]["status"] == "ok"
    assert after_checks["claude_hooks"]["status"] == "ok"

    assert main(["doctor"]) == 0
    ready_text = capsys.readouterr().out
    assert "READY" in ready_text
    assert "NEEDS SETUP" not in ready_text
    assert "Next steps:" not in ready_text

    # 3b. pipx-configured hooks with pipx on PATH also report READY with no repeat advice
    pipx_bin = persistent_bin / "pipx"
    pipx_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    pipx_bin.chmod(0o755)
    pipx_cmd = "pipx run handoff-verify hook claude-code --mode advise"
    settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "SubagentStop": [{"hooks": [{"type": "command", "command": pipx_cmd}]}],
                    "Stop": [{"hooks": [{"type": "command", "command": pipx_cmd}]}],
                }
            }
        ),
        encoding="utf-8",
    )
    assert main(["doctor", "--json"]) == 0
    pipx_after = json.loads(capsys.readouterr().out)
    assert pipx_after["status"] == "ok"
    assert pipx_after["healthy"] is True
    assert pipx_after["next_steps"] == []

    # 3c. If pipx is removed from PATH, pipx hooks are flagged as an error and binary_on_path warns
    pipx_bin.unlink()
    assert main(["doctor", "--json"]) == 1
    missing_pipx = json.loads(capsys.readouterr().out)
    missing_pipx_checks = {c["name"]: c for c in missing_pipx["checks"]}
    assert missing_pipx_checks["binary_on_path"]["status"] == "warn"
    assert missing_pipx_checks["claude_hooks"]["status"] == "error"

    # 4. A bare `handoff-verify` hook in settings.json still warns on binary_on_path and errors
    settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "Stop": [
                        {
                            "hooks": [
                                {"type": "command", "command": "handoff-verify hook claude-code"}
                            ]
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    assert main(["doctor", "--json"]) == 1
    bare_data = json.loads(capsys.readouterr().out)
    bare_checks = {c["name"]: c for c in bare_data["checks"]}
    assert bare_checks["binary_on_path"]["status"] == "warn"
    assert bare_checks["claude_hooks"]["status"] == "error"

    assert main(["doctor"]) == 1
    assert "not on PATH" in capsys.readouterr().out


# --- 4: Claude Code plugin packaging & scripts launcher ---


def test_claude_plugin_manifests_and_scripts_launcher(tmp_path: Path) -> None:
    plugin_json = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text("utf-8"))
    marketplace_json = json.loads(
        (REPO_ROOT / ".claude-plugin" / "marketplace.json").read_text("utf-8")
    )
    hooks_json = json.loads((REPO_ROOT / "hooks" / "hooks.json").read_text("utf-8"))

    assert not (REPO_ROOT / "bin").exists(), "top-level bin/ is refused by claude.ai directory"
    assert plugin_json["name"] == "handoff-verify"
    assert plugin_json["displayName"] == "handoff-verify"
    assert plugin_json["version"] == __version__
    assert plugin_json["author"]["name"] == "harlo.dev"
    assert marketplace_json["name"] == "handoff-verify"
    assert marketplace_json["plugins"][0]["name"] == "handoff-verify"
    assert set(hooks_json["hooks"].keys()) == {"SubagentStop", "Stop"}
    for event_name in ("SubagentStop", "Stop"):
        cmd = hooks_json["hooks"][event_name][0]["hooks"][0]["command"]
        assert "${CLAUDE_PLUGIN_ROOT}/scripts/handoff-verify" in cmd
        assert "hook claude-code" in cmd

    launcher = REPO_ROOT / "scripts" / "handoff-verify"
    assert launcher.is_file()
    assert os.access(launcher, os.X_OK)
    assert "/.." not in launcher.read_text("utf-8")

    env = dict(os.environ)
    env["CLAUDE_PLUGIN_ROOT"] = str(REPO_ROOT)
    proc_ver = subprocess.run(
        [str(launcher), "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_ver.returncode == 0
    assert f"handoff-verify {__version__}" in proc_ver.stdout

    # Launcher fail-open on bad hook payload exits 1 (non-blocking, stderr visible)
    proc_hook = subprocess.run(
        [str(launcher), "hook", "claude-code"],
        input="{bad json",
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_hook.returncode == 1
    assert "handoff-verify hook:" in proc_hook.stderr

    # Launcher missing-Python fallback: exit 1 for hook, exit 2 for hook --fail-closed, 127 for CLI
    no_py_env = {"PATH": "/nonexistent-empty-bin", "CLAUDE_PLUGIN_ROOT": str(REPO_ROOT)}
    assert (
        subprocess.run(
            ["/bin/sh", str(launcher), "hook", "claude-code"],
            capture_output=True,
            text=True,
            env=no_py_env,
            check=False,
        ).returncode
        == 1
    )
    assert (
        subprocess.run(
            ["/bin/sh", str(launcher), "hook", "claude-code", "--fail-closed"],
            capture_output=True,
            text=True,
            env=no_py_env,
            check=False,
        ).returncode
        == 2
    )
    assert (
        subprocess.run(
            ["/bin/sh", str(launcher), "--version"],
            capture_output=True,
            text=True,
            env=no_py_env,
            check=False,
        ).returncode
        == 127
    )

    # SKILL.md uses bundled scripts/handoff-verify via ${CLAUDE_PLUGIN_ROOT} with no unpinned uvx
    skill_text = (REPO_ROOT / "skills" / "handoff-verify" / "SKILL.md").read_text("utf-8")
    assert "${CLAUDE_PLUGIN_ROOT}/scripts/handoff-verify" in skill_text
    assert "uvx " not in skill_text
    assert "pipx run" not in skill_text

    # Run the skill's subagent bash snippet with ${CLAUDE_PLUGIN_ROOT} substituted on a PATH with
    # no handoff-verify and no uvx, matching a plugin-only Claude Code install.
    blocks = re.findall(r"```bash\n(.*?)\n```", skill_text, re.DOTALL)
    snippet_template = next((b for b in blocks if "subagents/agent-*.jsonl" in b), None)
    assert snippet_template is not None
    snippet = snippet_template.replace("${CLAUDE_PLUGIN_ROOT}", str(REPO_ROOT))

    repo_dir = tmp_path / "demo-repo"
    repo_dir.mkdir()
    cfg_dir = tmp_path / "claude-cfg"
    slug = re.sub(r"[^A-Za-z0-9]", "-", str(repo_dir.resolve()))
    subagent_dir = cfg_dir / "projects" / slug / "sess-1" / "subagents"
    subagent_dir.mkdir(parents=True)
    sample_src = REPO_ROOT / "evals" / "cases" / "fail_18_claude_failed_pytest_claimed_passed.jsonl"
    (subagent_dir / "agent-a1.jsonl").write_text(sample_src.read_text("utf-8"), encoding="utf-8")

    # Build a restricted PATH with Python >= 3.11 and basic POSIX tools only (no uvx/handoff-verify)
    restricted_bin = tmp_path / "restricted-bin"
    restricted_bin.mkdir()
    (restricted_bin / "python3").symlink_to(sys.executable)
    for util in ("sh", "ls", "head", "sed", "pwd", "dirname", "uname", "readlink"):
        found = shutil.which(util)
        if found:
            (restricted_bin / util).symlink_to(found)
    assert not (restricted_bin / "handoff-verify").exists()
    assert not (restricted_bin / "uvx").exists()

    skill_env = {
        "PATH": str(restricted_bin),
        "HOME": str(tmp_path),
        "CLAUDE_CONFIG_DIR": str(cfg_dir),
    }
    proc_skill = subprocess.run(
        ["/bin/sh", "-c", snippet],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        env=skill_env,
        check=False,
    )
    assert proc_skill.returncode == 1
    assert "ACTION_EXECUTION_FAILED" in proc_skill.stdout

    # Skill-only install (no CLAUDE_PLUGIN_ROOT, no handoff-verify on PATH): exits 2 cleanly with
    # install link instead of failing with exit 127 (command not found).
    proc_skill_only = subprocess.run(
        ["/bin/sh", "-c", snippet_template],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        env=skill_env,
        check=False,
    )
    assert proc_skill_only.returncode == 2
    assert "#installation" in proc_skill_only.stderr

    # Every README anchor linked from SKILL.md must exist as a heading in README.md
    readme_text = (REPO_ROOT / "README.md").read_text("utf-8")
    readme_anchors = {
        re.sub(r"[^a-z0-9 -]", "", m.group(1).strip().lower()).replace(" ", "-")
        for m in re.finditer(r"^#{1,6}\s+(.+)$", readme_text, re.MULTILINE)
    }
    linked_anchors = re.findall(
        r"https://github\.com/1solomonwakhungu/handoff-verify#([A-Za-z0-9_-]+)",
        skill_text,
    )
    assert linked_anchors, "Expected README install anchor links in SKILL.md"
    for anchor in linked_anchors:
        assert anchor in readme_anchors, f"Anchor #{anchor} missing from README.md"


def test_doctor_plugin_only_without_path_is_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_dir = tmp_path / "claude-cfg"
    plugins_dir = cfg_dir / "plugins"
    plugins_dir.mkdir(parents=True)
    (plugins_dir / "installed_plugins.json").write_text(
        json.dumps(
            {
                "version": 2,
                "plugins": {
                    "handoff-verify@handoff-verify": [
                        {
                            "scope": "user",
                            "installPath": str(tmp_path / "cache" / "0.4.1"),
                            "version": __version__,
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    settings_path = cfg_dir / "settings.json"
    settings_path.write_text(
        json.dumps({"enabledPlugins": {"handoff-verify@handoff-verify": True}}),
        encoding="utf-8",
    )

    work_dir = tmp_path / "empty-project"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))

    assert main(["doctor", "--json"]) == 0
    ready = json.loads(capsys.readouterr().out)
    assert ready["status"] == "ok"
    assert ready["healthy"] is True
    assert ready["next_steps"] == []
    checks = {c["name"]: c for c in ready["checks"]}
    assert checks["binary_on_path"]["status"] == "ok"
    assert checks["claude_hooks"]["status"] == "ok"

    assert main(["doctor"]) == 0
    text_out = capsys.readouterr().out
    assert "READY" in text_out
    assert "Next steps:" not in text_out

    # Disabling the plugin in user settings.json restores NEEDS SETUP warnings
    settings_path.write_text(
        json.dumps({"enabledPlugins": {"handoff-verify@handoff-verify": False}}),
        encoding="utf-8",
    )
    assert main(["doctor", "--json"]) == 0
    disabled = json.loads(capsys.readouterr().out)
    assert disabled["status"] == "warn"
    disabled_checks = {c["name"]: c for c in disabled["checks"]}
    assert disabled_checks["binary_on_path"]["status"] == "warn"
    assert disabled_checks["claude_hooks"]["status"] == "warn"

    # Project settings enabling the plugin overrides user-level disable -> READY
    proj_claude = work_dir / ".claude"
    proj_claude.mkdir()
    proj_settings = proj_claude / "settings.json"
    proj_settings.write_text(
        json.dumps({"enabledPlugins": {"handoff-verify@handoff-verify": True}}),
        encoding="utf-8",
    )
    assert main(["doctor", "--json"]) == 0
    proj_enabled = json.loads(capsys.readouterr().out)
    assert proj_enabled["status"] == "ok"
    assert proj_enabled["next_steps"] == []
    pe_checks = {c["name"]: c for c in proj_enabled["checks"]}
    assert pe_checks["binary_on_path"]["status"] == "ok"
    assert pe_checks["claude_hooks"]["status"] == "ok"

    # User enabled, project disabled -> project wins, must NOT report READY
    settings_path.write_text(
        json.dumps({"enabledPlugins": {"handoff-verify@handoff-verify": True}}),
        encoding="utf-8",
    )
    proj_settings.write_text(
        json.dumps({"enabledPlugins": {"handoff-verify@handoff-verify": False}}),
        encoding="utf-8",
    )
    assert main(["doctor", "--json"]) == 0
    proj_disabled = json.loads(capsys.readouterr().out)
    assert proj_disabled["status"] == "warn"
    pd_checks = {c["name"]: c for c in proj_disabled["checks"]}
    assert pd_checks["binary_on_path"]["status"] == "warn"
    assert pd_checks["claude_hooks"]["status"] == "warn"
