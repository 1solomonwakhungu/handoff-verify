"""CLI behaviors an agent or first-time user hits before reading the README."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from handoff_verify.cli import find_latest_claude_code_transcript, main

CASES = Path(__file__).resolve().parents[1] / "evals" / "cases"
CLEAN = str(CASES / "clean_01_claude_single_read.jsonl")
FAILING = str(CASES / "fail_01_claude_unread_pointer.jsonl")


def test_json_flag_is_shorthand_for_format_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", FAILING, "--json", "--strict"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] is False
    assert report["findings"][0]["code"] == "UNREAD_FILE"

    assert main(["inspect", CLEAN, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["source_format"] == "claude_code"


def test_md_is_accepted_for_markdown(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", FAILING, "--format", "md", "--strict"]) == 1
    assert capsys.readouterr().out.startswith("### handoff-verify: FAIL")

    assert main(["check", FAILING, "--format", "yaml"]) == 2
    assert "choose from text, markdown, json" in capsys.readouterr().err


def test_missing_transcript_explains_where_transcripts_live(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["check"]) == 2
    err = capsys.readouterr().err
    assert "--latest" in err
    assert "~/.claude/projects/" in err
    assert "~/.codex/sessions/" in err


def test_directory_argument_is_reported_as_a_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["check", str(tmp_path)]) == 2
    assert "is a directory" in capsys.readouterr().err


def test_non_jsonl_file_that_happens_to_parse_gets_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    readme = tmp_path / "README.md"
    prose = "\n".join(f"Paragraph {i} of ordinary documentation." for i in range(40))
    example = json.dumps({"type": "assistant", "text": "All good."})
    readme.write_text(f"{prose}\n{example}\n", encoding="utf-8")

    assert main(["check", str(readme)]) == 0
    assert "may not be an agent transcript" in capsys.readouterr().err


def _session_dir(config_dir: Path, cwd: Path) -> Path:
    directory = config_dir / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(cwd))
    directory.mkdir(parents=True)
    return directory


def test_latest_picks_newest_session_for_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "my.project"
    project.mkdir()
    config_dir = tmp_path / "claude-config"
    sessions = _session_dir(config_dir, project)
    older = sessions / "older.jsonl"
    newer = sessions / "newer.jsonl"
    older.write_text(Path(CLEAN).read_text(encoding="utf-8"), encoding="utf-8")
    newer.write_text(Path(FAILING).read_text(encoding="utf-8"), encoding="utf-8")
    os.utime(older, (1_000, 1_000))
    os.utime(newer, (2_000, 2_000))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
    monkeypatch.chdir(project)

    found, _ = find_latest_claude_code_transcript(Path.cwd())
    assert found is not None and found.name == "newer.jsonl"

    assert main(["check", "--latest", "--json", "--strict"]) == 1
    assert json.loads(capsys.readouterr().out)["transcript_path"].endswith("newer.jsonl")


def test_latest_without_sessions_lists_where_it_looked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-config"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    monkeypatch.chdir(tmp_path)

    # Without a global install on PATH (e.g. uvx), suggest `uvx handoff-verify check --sample`
    assert main(["check", "--latest"]) == 2
    err = capsys.readouterr().err
    assert "no Claude Code session transcript found" in err
    assert str(tmp_path / "claude-config" / "projects") in err
    assert "uvx handoff-verify check --sample" in err
    assert "~/.codex/sessions/" in err

    # With a persistent global binary on PATH, the error suggests `handoff-verify check --sample`
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    hv_bin = bin_dir / "handoff-verify"
    hv_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    hv_bin.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    assert main(["check", "--latest"]) == 2
    err_global = capsys.readouterr().err
    assert "Try a bundled sample:  handoff-verify check --sample" in err_global

    assert main(["check", CLEAN, "--latest"]) == 2
    assert "not both" in capsys.readouterr().err


def test_latest_from_subfolder_finds_project_session_and_prints_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "repo"
    sub = project / "src" / "pkg"
    sub.mkdir(parents=True)
    (project / ".git").mkdir()
    config_dir = tmp_path / "claude-config"
    sessions = _session_dir(config_dir, project)
    sess = sessions / "proj-session.jsonl"
    sess.write_text(Path(CLEAN).read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(sub)

    found, _ = find_latest_claude_code_transcript(Path.cwd())
    assert found is not None and found.name == "proj-session.jsonl"

    assert main(["check", "--latest"]) == 0
    captured = capsys.readouterr()
    assert "PASS:" in captured.out
    assert "proj-session.jsonl" in (captured.out + captured.err)

    # JSON output stays valid JSON while still reporting which transcript was used
    assert main(["check", "--latest", "--json"]) == 0
    captured_json = capsys.readouterr()
    parsed = json.loads(captured_json.out)
    assert parsed["transcript_path"].endswith("proj-session.jsonl")
    assert "proj-session.jsonl" in captured_json.err

    # If the subfolder itself has its own session, prefer the closer directory
    sub_sessions = _session_dir(config_dir, sub)
    sub_sess = sub_sessions / "sub-session.jsonl"
    sub_sess.write_text(Path(CLEAN).read_text(encoding="utf-8"), encoding="utf-8")
    found_sub, _ = find_latest_claude_code_transcript(Path.cwd())
    assert found_sub is not None and found_sub.name == "sub-session.jsonl"


def test_latest_without_git_root_does_not_check_unrelated_parent_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config_dir = tmp_path / "claude-config"
    fake_home = tmp_path / "home"
    code_dir = fake_home / "code"
    newthing = code_dir / "newthing"
    newthing.mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("HOME", str(fake_home))

    # Session in ~/code must NOT be checked from ~/code/newthing when there is no .git above it
    code_sessions = _session_dir(config_dir, code_dir)
    parent_sess = code_sessions / "code-sess.jsonl"
    parent_sess.write_text(Path(CLEAN).read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.chdir(newthing)

    found, _ = find_latest_claude_code_transcript(Path.cwd())
    assert found is None

    assert main(["check", "--latest"]) == 2
    err = capsys.readouterr().err
    assert "no Claude Code session transcript found" in err
    assert "code-sess.jsonl" in err

    # Session in workspace parent also must not leak across a nested .git repo boundary
    nested_repo = code_dir / "nested"
    nested_sub = nested_repo / "sub"
    nested_sub.mkdir(parents=True)
    (nested_repo / ".git").mkdir()
    found_nested, _ = find_latest_claude_code_transcript(nested_sub)
    assert found_nested is None


def test_check_sample_works_in_empty_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    # Default --sample shows a failed pytest run reported as passed (exit 1) and labels itself
    assert main(["check", "--sample"]) == 1
    captured = capsys.readouterr()
    assert "sample" in (captured.out + captured.err).lower()
    assert "ACTION_EXECUTION_FAILED" in captured.out
    assert "all tests passed" in captured.out

    # Named samples cover clean, truncated-grep, and JSON (valid stdout JSON)
    assert main(["check", "--sample", "clean"]) == 0
    captured_clean = capsys.readouterr()
    assert "PASS: 0 findings" in captured_clean.out
    assert "sample" in (captured_clean.out + captured_clean.err).lower()

    assert main(["check", "--sample", "truncated-grep", "--strict"]) == 1
    assert "TRUNCATED_SEARCH_OUTPUT" in capsys.readouterr().out

    assert main(["check", "--sample", "unread-pointer", "--strict", "--json"]) == 1
    captured_json = capsys.readouterr()
    payload = json.loads(captured_json.out)
    assert payload["findings"][0]["code"] == "UNREAD_FILE"
    assert "sample" in captured_json.err.lower()

    # Unknown sample or conflicting flags return exit 2
    assert main(["check", "--sample", "does-not-exist"]) == 2
    assert "unknown sample" in capsys.readouterr().err.lower()

    assert main(["check", CLEAN, "--sample"]) == 2
    assert capsys.readouterr().err

    assert main(["check", "--latest", "--sample"]) == 2
    assert capsys.readouterr().err


def test_init_write_warns_when_hook_command_is_not_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))

    assert main(["init", "--write"]) == 0
    captured = capsys.readouterr()
    assert "Created Claude Code hooks" in captured.out
    assert "`handoff-verify` is not on PATH" in captured.err

    launcher = tmp_path / "launcher"
    launcher.write_text("#!/bin/sh\n", encoding="utf-8")
    launcher.chmod(0o755)
    assert main(["init", "--write", "--command", str(launcher)]) == 0
    assert capsys.readouterr().err == ""


def test_help_shows_examples_and_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in (["--help"], ["check", "--help"]):
        assert main(argv) == 0
        out = capsys.readouterr().out
        assert "examples:" in out
        assert "exit codes:" in out
        assert "--latest" in out
