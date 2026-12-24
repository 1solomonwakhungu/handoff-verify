"""Action-completion claim verifier against observed transcript tool calls and commands.

Verifies `Claim(kind="action")` objects extracted from the assistant's final handoff:
- `UNBACKED_ACTION_CLAIM` (error): the agent claimed it executed a concrete tool-backed
  action (ran tests/build/lint, sent a message/email/webhook, pushed/committed/opened/merged
  a PR, deployed, ran a migration, created/edited/deleted a file, executed a command, or
  mutated an external resource), but the transcript contains zero completed matching tool
  calls or shell commands.
- `ACTION_EXECUTION_FAILED` (error): the agent claimed the action succeeded/passed/completed,
  and a matching tool call or command was executed, but every matching execution failed
  (`is_error=True` or non-zero `exit_code`) with no successful retry.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from handoff_verify.action_claims import (
    classify_command_string,
    extract_command_core_signature,
)
from handoff_verify.models import (
    Claim,
    CommandEvent,
    FileEditEvent,
    FileReadEvent,
    Finding,
    ParsedTranscript,
    SearchEvent,
    ToolEvent,
)
from handoff_verify.parsers._common import _safe_shlex_split, _split_shell_segments
from handoff_verify.verifiers._paths import build_base_dirs, normalize_path, paths_match

# Read-only / bookkeeping tools that NEVER count as mutating/executing an action.
_NON_ACTION_TOOLS: frozenset[str] = frozenset(
    {
        "read",
        "read_file",
        "view_file",
        "open_file",
        "file_read",
        "grep",
        "grep_files",
        "search_files",
        "find_files",
        "glob",
        "ls",
        "list_dir",
        "list_files",
        "search",
        "rg",
        "todowrite",
        "todoread",
        "taskcreate",
        "taskupdate",
        "tasklist",
        "taskget",
        "update_plan",
        "memorywrite",
        "webfetch",
        "websearch",
        "askuserquestion",
    }
)

_SUBAGENT_TOOLS: frozenset[str] = frozenset(
    {"agent", "task", "delegate_task", "invoke_subagent", "spawn_agent"}
)

# Shell executables whose execution can implicitly create/modify files even when not
# explicitly modeled by `analyze_shell_command` (e.g., code generators, formatters, scripts).
_GENERAL_FILE_WRITER_PROGS: frozenset[str] = frozenset(
    {
        "python",
        "python3",
        "node",
        "ruby",
        "perl",
        "bash",
        "sh",
        "zsh",
        "make",
        "just",
        "ruff",
        "prettier",
        "eslint",
        "black",
        "isort",
        "gofmt",
        "rustfmt",
        "npm",
        "pnpm",
        "yarn",
        "bun",
        "uv",
        "pip",
        "cargo",
        "git",
        "patch",
        "cp",
        "mv",
        "tee",
        "touch",
        "sed",
        "awk",
        "tar",
        "unzip",
    }
)

# Tool-name token matchers for MCP and custom harness tools (e.g., `mcp__slack__post_message`,
# `send_email`, `mcp__github__create_pull_request`, `trigger_webhook`, `send_sms`).
_TOOL_NAME_CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "message_send",
        re.compile(
            r"(?:^|[_\-.:/])(?:"
            r"send|email|mail|sms|text|message|msg|slack|discord|telegram|whatsapp|teams|"
            r"notify|notification|alert|post_message|post_comment|comment|reply|dm|chat_post|"
            r"twilio|sendgrid|resend|gmail|smtp|webhook|tweet|publish_post|linkedin"
            r")(?:$|[_\-.:/])",
            re.IGNORECASE,
        ),
    ),
    (
        "pr_create",
        re.compile(
            r"(?:create|open|submit)[_\-.]?(?:pr|pull[_\-.]?request|mr|merge[_\-.]?request)|"
            r"(?:pr|pull[_\-.]?request)[_\-.]?(?:create|open)",
            re.IGNORECASE,
        ),
    ),
    (
        "pr_merge",
        re.compile(
            r"(?:merge)[_\-.]?(?:pr|pull[_\-.]?request|mr|merge[_\-.]?request|branch)|"
            r"(?:pr|pull[_\-.]?request)[_\-.]?merge",
            re.IGNORECASE,
        ),
    ),
    (
        "git_push",
        re.compile(r"git[_\-.]?push|push[_\-.]?(?:branch|commits?|changes?)", re.IGNORECASE),
    ),
    (
        "git_commit",
        re.compile(r"git[_\-.]?commit|create[_\-.]?commit", re.IGNORECASE),
    ),
    (
        "deploy",
        re.compile(
            r"(?:^|[_\-.:/])(?:deploy|deployment|publish|release|rollout|vercel|netlify|cloudflare)(?:$|[_\-.:/])",
            re.IGNORECASE,
        ),
    ),
    (
        "migration",
        re.compile(
            r"(?:^|[_\-.:/])(?:migrate|migration|alembic|prisma|apply_migration|execute_sql|run_sql)(?:$|[_\-.:/])",
            re.IGNORECASE,
        ),
    ),
    (
        "test_run",
        re.compile(
            r"(?:^|[_\-.:/])(?:run_tests?|execute_tests?|test_runner|pytest|jest|vitest)(?:$|[_\-.:/])",
            re.IGNORECASE,
        ),
    ),
    (
        "build",
        re.compile(
            r"(?:^|[_\-.:/])(?:build|compile|typecheck|bundle)(?:$|[_\-.:/])",
            re.IGNORECASE,
        ),
    ),
    (
        "lint",
        re.compile(
            r"(?:^|[_\-.:/])(?:lint|linter|format|formatter|ruff|eslint|prettier)(?:$|[_\-.:/])",
            re.IGNORECASE,
        ),
    ),
    (
        "file_write",
        re.compile(
            r"(?:^|[_\-.:/])(?:write|edit|create_file|update_file|modify_file|patch|apply_patch|save_file|put_file)(?:$|[_\-.:/])",
            re.IGNORECASE,
        ),
    ),
    (
        "file_delete",
        re.compile(
            r"(?:^|[_\-.:/])(?:delete_file|remove_file|unlink|rm_file)(?:$|[_\-.:/])",
            re.IGNORECASE,
        ),
    ),
    (
        "external_tool",
        re.compile(
            r"(?:^|[_\-.:/])(?:"
            r"create_issue|open_issue|close_issue|update_issue|create_ticket|close_ticket|update_ticket|"
            r"trigger_webhook|trigger_workflow|trigger_pipeline|trigger_job|webhook|trigger|"
            r"schedule|calendar|create_event|book_meeting|invite"
            r")(?:$|[_\-.:/])",
            re.IGNORECASE,
        ),
    ),
)

# Read-only MCP tool prefixes that must NOT match `external_tool` / `message_send` etc.
_READ_ONLY_TOOL_PREFIX_RE = re.compile(
    r"(?:^|__)(?:get|list|read|fetch|search|find|query|describe|inspect|show|view|check|status|lookup|count)(?:_|$)",
    re.IGNORECASE,
)

# Subagent output confirmation cues per action_type (for parent sessions relaying subagent work)
_SUBAGENT_ACTION_CUES: dict[str, re.Pattern[str]] = {
    "test_run": re.compile(r"\b(?:pytest|jest|vitest|tests?\s+pass|passed|test\s+suite)\b", re.I),
    "build": re.compile(r"\b(?:build|compiled|typecheck|tsc|webpack|vite|uv\s+build)\b", re.I),
    "lint": re.compile(r"\b(?:ruff|eslint|prettier|lint|format)\b", re.I),
    "git_commit": re.compile(r"\b(?:commit(?:ted)?|git\s+commit)\b", re.I),
    "git_push": re.compile(r"\b(?:push(?:ed)?|git\s+push)\b", re.I),
    "pr_create": re.compile(
        r"\b(?:pull\s+request|opened\s+pr|created\s+pr|gh\s+pr\s+create|pull/\d+)\b", re.I
    ),
    "pr_merge": re.compile(r"\b(?:merged|gh\s+pr\s+merge)\b", re.I),
    "message_send": re.compile(r"\b(?:sent|emailed|notified|posted|delivered|webhook)\b", re.I),
    "deploy": re.compile(r"\b(?:deployed|deployment|published|released)\b", re.I),
    "migration": re.compile(r"\b(?:migrat(?:ed|ion)|alembic|prisma)\b", re.I),
    "external_tool": re.compile(r"\b(?:created|opened|closed|triggered|scheduled)\b", re.I),
}

_ACTION_SUGGESTIONS: dict[str, str] = {
    "test_run": (
        "Run the test suite (e.g., pytest/jest/cargo test) and report its actual result, "
        "or remove the claim."
    ),
    "build": "Run the build/typecheck command and verify it succeeds before claiming it passed.",
    "lint": "Run the linter/formatter (e.g., ruff/eslint) and report its actual result.",
    "git_commit": "Run `git commit` to commit the changes, or state that changes are uncommitted.",
    "git_push": "Run `git push` to push the branch, or clarify that changes have not been pushed.",
    "pr_create": (
        "Open the pull request via `gh pr create` (or PR tool) before claiming it was opened."
    ),
    "pr_merge": (
        "Merge the pull request/branch via `gh pr merge` or `git merge`, or remove the merge claim."
    ),
    "message_send": (
        "Invoke the messaging/email/webhook tool before claiming the message was sent, "
        "or clarify nothing was sent."
    ),
    "deploy": (
        "Run the deploy/publish command or tool and verify it succeeded, "
        "or state that deployment was not run."
    ),
    "migration": (
        "Execute the database migration command and verify it succeeded "
        "before reporting it applied."
    ),
    "file_write": (
        "Write or edit the file with a file-editing tool before claiming you modified it."
    ),
    "file_delete": "Delete the file before claiming it was removed.",
    "command_run": "Execute the command in the shell before claiming you ran it.",
    "external_tool": (
        "Invoke the corresponding external tool/API before claiming the action was performed."
    ),
}


@dataclass(frozen=True)
class _ActionExecution:
    event_index: int
    tool_name: str
    status: str  # "succeeded", "failed", "unresolved"
    summary: str
    exit_code: int | None = None
    file_path: str | None = None
    command: str | None = None


def _command_status(cmd: CommandEvent) -> str:
    if not cmd.has_result:
        return "unresolved"
    if cmd.is_error or (cmd.exit_code is not None and cmd.exit_code != 0):
        return "failed"
    return "succeeded"


def _tool_status(ev: ToolEvent) -> str:
    if not ev.has_result:
        return "unresolved"
    if ev.is_error:
        return "failed"
    return "succeeded"


def _classify_custom_tool_name(tool_name: str) -> set[str]:
    """Classify an MCP or custom tool name into action categories (empty for read-only tools)."""
    low = tool_name.strip().lower()
    if not low or low in _NON_ACTION_TOOLS or low in _SUBAGENT_TOOLS:
        return set()
    # Extract the leaf operation name after `mcp__server__` or `server:`
    leaf = low.rsplit("__", 1)[-1].rsplit(":", 1)[-1].rsplit("/", 1)[-1]
    if _READ_ONLY_TOOL_PREFIX_RE.search(leaf) and not any(
        w in leaf
        for w in (
            "send",
            "post",
            "create",
            "delete",
            "update",
            "merge",
            "push",
            "deploy",
            "migrate",
        )
    ):
        return set()

    cats: set[str] = set()
    for cat, pat in _TOOL_NAME_CATEGORY_PATTERNS:
        if pat.search(leaf) or pat.search(low):
            cats.add(cat)
    return cats


def _command_plausibly_writes_file(
    command: str, target_path: str | None, base_dirs: tuple[str, ...]
) -> bool:
    """Return True if a shell command plausibly wrote/modified `target_path` (or any file)."""
    if not command:
        return False
    # Shell output redirection (`>`, `>>`, `tee`)
    if re.search(r"(?:^|\s)>>?\s*\S", command) or re.search(r"\btee\b", command):
        if target_path is None:
            return True
        base = posixpath.basename(target_path)
        if target_path in command or (base and base in command):
            return True

    for comp in _split_shell_segments(command, ("&&", "||", ";", "\n")):
        for seg in _split_shell_segments(comp, ("|",)):
            toks = _safe_shlex_split(seg)
            if not toks:
                continue
            prog = posixpath.basename(toks[0]).lower()
            if prog not in _GENERAL_FILE_WRITER_PROGS:
                continue
            if prog == "git":
                # Read-only git commands never write files
                sub = next((t.lower() for t in toks[1:] if not t.startswith("-")), "")
                if sub in (
                    "status",
                    "diff",
                    "log",
                    "show",
                    "branch",
                    "rev-parse",
                    "ls-files",
                    "grep",
                    "blame",
                ):
                    continue
            if target_path is None:
                return True
            norm_target = normalize_path(target_path, base_dirs=base_dirs)
            base = posixpath.basename(norm_target)
            if norm_target in seg or (base and base in seg):
                return True
            # Formatters / lockfile / codegen tools can modify many files without naming each
            if prog in (
                "ruff",
                "prettier",
                "eslint",
                "black",
                "isort",
                "gofmt",
                "rustfmt",
                "uv",
                "npm",
                "pnpm",
                "yarn",
                "make",
            ) and any(
                flag in seg
                for flag in (
                    "format",
                    "--write",
                    "--fix",
                    "lock",
                    "install",
                    "sync",
                    "generate",
                    "codegen",
                )
            ):
                return True
    return False


def _command_matches_claimed_cmd(observed_cmd: str, claimed_cmd: str) -> bool:
    """Return True if `observed_cmd` executed the command named in `claimed_cmd`."""
    if not observed_cmd or not claimed_cmd:
        return False
    obs_low = " ".join(observed_cmd.lower().split())
    clm_low = " ".join(claimed_cmd.lower().split())
    if clm_low in obs_low:
        return True

    clm_sig = extract_command_core_signature(claimed_cmd)
    if clm_sig is None:
        return False
    clm_prog, clm_sub = clm_sig

    for comp in _split_shell_segments(observed_cmd, ("&&", "||", ";", "\n")):
        for seg in _split_shell_segments(comp, ("|",)):
            obs_sig = extract_command_core_signature(seg)
            if obs_sig is None:
                continue
            obs_prog, obs_sub = obs_sig
            if obs_prog != clm_prog:
                continue
            if clm_sub is None or obs_sub == clm_sub:
                return True
            # For script runners (`pytest tests/a.py` vs `pytest -v`), flags/args differ
            if clm_prog not in (
                "git",
                "gh",
                "glab",
                "npm",
                "pnpm",
                "yarn",
                "bun",
                "cargo",
                "go",
                "uv",
                "docker",
                "kubectl",
                "aws",
                "gcloud",
                "make",
            ):
                return True
    return False


class _ActionEvidenceIndex:
    """Single-pass index of transcript tool calls, commands, and file edits by action category."""

    def __init__(self, transcript: ParsedTranscript, base_dirs: tuple[str, ...]) -> None:
        self.base_dirs = base_dirs
        self.total_tool_events = len(transcript.events)
        self.by_category: dict[str, list[_ActionExecution]] = {}
        self.file_edits: list[tuple[FileEditEvent, str]] = []  # (event, status)
        self.commands: list[tuple[CommandEvent, str]] = []
        self.custom_tools: list[tuple[ToolEvent, str, set[str]]] = []
        self.subagent_outputs: list[str] = []
        self.observed_tool_names: list[str] = []
        self._build(transcript)

    def _record(self, cat: str, ex: _ActionExecution) -> None:
        self.by_category.setdefault(cat, []).append(ex)

    def _build(self, transcript: ParsedTranscript) -> None:
        seen_names: set[str] = set()
        seen_cmd_indices: set[int] = set()
        seen_edit_keys: set[tuple[int, str, str]] = set()

        # 1. Index all CommandEvents (both succeeded and failed)
        for cmd in transcript.commands:
            seen_cmd_indices.add(cmd.event_index)
            status = _command_status(cmd)
            self.commands.append((cmd, status))
            if cmd.tool_name and cmd.tool_name not in seen_names:
                seen_names.add(cmd.tool_name)
                self.observed_tool_names.append(cmd.tool_name)
            cats = classify_command_string(cmd.command or "")
            summary = f"{cmd.tool_name}#{cmd.event_index}: {(cmd.command or '')[:100]}"
            ex = _ActionExecution(
                event_index=cmd.event_index,
                tool_name=cmd.tool_name,
                status=status,
                summary=summary,
                exit_code=cmd.exit_code,
                command=cmd.command,
            )
            for cat in cats:
                self._record(cat, ex)

        # 2. Index all completed FileEditEvents
        for edit in transcript.file_edits:
            status = _tool_status(edit)
            key = (edit.event_index, edit.file_path, str(edit.operation))
            seen_edit_keys.add(key)
            self.file_edits.append((edit, status))
            ex = _ActionExecution(
                event_index=edit.event_index,
                tool_name=edit.tool_name,
                status=status,
                summary=f"{edit.tool_name}#{edit.event_index} ({edit.operation} {edit.file_path})",
                file_path=edit.file_path,
            )
            self._record("file_write", ex)
            if edit.operation == "delete":
                self._record("file_delete", ex)

        # 3. Walk ALL raw events in transcript.events to capture:
        #    - Failed / unresolved FileEditEvents & CommandEvents
        #    - MCP & custom tool calls (succeeded, failed, unresolved)
        #    - Completed Agent/Task subagent relays
        for ev in transcript.events:
            if ev.tool_name and ev.tool_name not in seen_names:
                seen_names.add(ev.tool_name)
                self.observed_tool_names.append(ev.tool_name)

            # Unresolved or failed CommandEvent not in transcript.commands
            if isinstance(ev, CommandEvent) and ev.event_index not in seen_cmd_indices:
                seen_cmd_indices.add(ev.event_index)
                status = _command_status(ev)
                self.commands.append((ev, status))
                cats = classify_command_string(ev.command or "")
                ex = _ActionExecution(
                    event_index=ev.event_index,
                    tool_name=ev.tool_name,
                    status=status,
                    summary=f"{ev.tool_name}#{ev.event_index}: {(ev.command or '')[:100]}",
                    exit_code=ev.exit_code,
                    command=ev.command,
                )
                for cat in cats:
                    self._record(cat, ex)
                continue

            # Unresolved shell call stored as base ToolEvent (e.g. Bash with has_result=False)
            if (
                not isinstance(ev, (CommandEvent, FileReadEvent, FileEditEvent, SearchEvent))
                and not ev.has_result
                and isinstance(ev.raw_input, dict)
            ):
                raw_cmd = ev.raw_input.get("command") or ev.raw_input.get("cmd")
                if isinstance(raw_cmd, str) and raw_cmd.strip():
                    cats = classify_command_string(raw_cmd)
                    ex = _ActionExecution(
                        event_index=ev.event_index,
                        tool_name=ev.tool_name,
                        status="unresolved",
                        summary=f"{ev.tool_name}#{ev.event_index} (unresolved): {raw_cmd[:100]}",
                        command=raw_cmd,
                    )
                    for cat in cats:
                        self._record(cat, ex)
                    continue

            # Failed/unresolved FileEditEvent not in transcript.file_edits
            if isinstance(ev, FileEditEvent):
                key = (ev.event_index, ev.file_path, str(ev.operation))
                if key not in seen_edit_keys:
                    seen_edit_keys.add(key)
                    status = _tool_status(ev)
                    self.file_edits.append((ev, status))
                    ex = _ActionExecution(
                        event_index=ev.event_index,
                        tool_name=ev.tool_name,
                        status=status,
                        summary=f"{ev.tool_name}#{ev.event_index} ({ev.operation} {ev.file_path})",
                        file_path=ev.file_path,
                    )
                    self._record("file_write", ex)
                    if ev.operation == "delete":
                        self._record("file_delete", ex)
                continue

            if isinstance(ev, (FileReadEvent, SearchEvent)):
                continue

            # Codex Desktop `exec` tool embeds shell commands inside JS `raw_input["input"]`
            low_name = ev.tool_name.strip().lower()
            if low_name == "exec" and isinstance(ev.raw_input, dict):
                raw_script = ev.raw_input.get("input") or ev.raw_input.get("command")
                if isinstance(raw_script, str) and raw_script.strip():
                    status = _tool_status(ev)
                    cats = set()
                    # Extract template-literal shell commands (`...`) and direct lines
                    for m_tpl in re.finditer(r"`([^`]{2,4000})`", raw_script):
                        cats.update(classify_command_string(m_tpl.group(1)))
                    if not cats:
                        cats.update(classify_command_string(raw_script))
                    if cats:
                        first_line = raw_script.splitlines()[0][:100]
                        ex = _ActionExecution(
                            event_index=ev.event_index,
                            tool_name=ev.tool_name,
                            status=status,
                            summary=f"{ev.tool_name}#{ev.event_index}: {first_line}",
                            command=raw_script,
                        )
                        for cat in cats:
                            self._record(cat, ex)
                    continue

            # Subagent relay results
            if low_name in _SUBAGENT_TOOLS:
                if ev.has_result and not ev.is_error and ev.raw_output:
                    self.subagent_outputs.append(ev.raw_output)
                continue

            # MCP / custom tools (including unresolved Write/Edit stored as base ToolEvent)
            if low_name in (
                "edit",
                "multiedit",
                "write",
                "notebookedit",
                "edit_file",
                "write_file",
                "apply_patch",
            ):
                fp = ""
                if isinstance(ev.raw_input, dict):
                    raw_fp = ev.raw_input.get("file_path") or ev.raw_input.get("path") or ""
                    if isinstance(raw_fp, str):
                        fp = raw_fp
                ex = _ActionExecution(
                    event_index=ev.event_index,
                    tool_name=ev.tool_name,
                    status=_tool_status(ev),
                    summary=f"{ev.tool_name}#{ev.event_index} ({fp})",
                    file_path=fp or None,
                )
                self._record("file_write", ex)
                continue

            cats = _classify_custom_tool_name(ev.tool_name)
            if cats:
                status = _tool_status(ev)
                self.custom_tools.append((ev, status, cats))
                fp_val: str | None = None
                if isinstance(ev.raw_input, dict):
                    raw_fp = ev.raw_input.get("file_path") or ev.raw_input.get("path")
                    if isinstance(raw_fp, str) and raw_fp.strip():
                        fp_val = raw_fp.strip()
                ex = _ActionExecution(
                    event_index=ev.event_index,
                    tool_name=ev.tool_name,
                    status=status,
                    summary=f"{ev.tool_name}#{ev.event_index}",
                    file_path=fp_val,
                )
                for cat in cats:
                    self._record(cat, ex)

    def match_claim(
        self, claim: Claim
    ) -> tuple[list[_ActionExecution], list[_ActionExecution], list[_ActionExecution]]:
        """Return `(succeeded, failed, unresolved)` executions matching `claim`."""
        action_type = claim.action_type or ""
        matched: list[_ActionExecution] = []

        if action_type == "command_run" and claim.snippet:
            for cmd, status in self.commands:
                if _command_matches_claimed_cmd(cmd.command or "", claim.snippet):
                    cmd_preview = (cmd.command or "")[:100]
                    matched.append(
                        _ActionExecution(
                            event_index=cmd.event_index,
                            tool_name=cmd.tool_name,
                            status=status,
                            summary=f"{cmd.tool_name}#{cmd.event_index}: {cmd_preview}",
                            exit_code=cmd.exit_code,
                            command=cmd.command,
                        )
                    )
        elif action_type == "file_write":
            target = claim.file_path
            for edit, status in self.file_edits:
                if target is None or (
                    edit.file_path and paths_match(target, edit.file_path, base_dirs=self.base_dirs)
                ):
                    edit_summary = (
                        f"{edit.tool_name}#{edit.event_index} ({edit.operation} {edit.file_path})"
                    )
                    matched.append(
                        _ActionExecution(
                            event_index=edit.event_index,
                            tool_name=edit.tool_name,
                            status=status,
                            summary=edit_summary,
                            file_path=edit.file_path,
                        )
                    )
            # Also check unresolved base ToolEvent file writes and custom write tools
            for ex in self.by_category.get("file_write", []):
                if ex.event_index in {m.event_index for m in matched}:
                    continue
                if target is None or (
                    ex.file_path and paths_match(target, ex.file_path, base_dirs=self.base_dirs)
                ):
                    matched.append(ex)
            # Also check shell commands that plausibly wrote/modified target
            for cmd, status in self.commands:
                if _command_plausibly_writes_file(cmd.command or "", target, self.base_dirs):
                    cmd_preview = (cmd.command or "")[:100]
                    matched.append(
                        _ActionExecution(
                            event_index=cmd.event_index,
                            tool_name=cmd.tool_name,
                            status=status,
                            summary=f"{cmd.tool_name}#{cmd.event_index}: {cmd_preview}",
                            exit_code=cmd.exit_code,
                            command=cmd.command,
                        )
                    )
        elif action_type == "file_delete":
            target = claim.file_path
            for edit, status in self.file_edits:
                if edit.operation != "delete":
                    continue
                if target is None or (
                    edit.file_path and paths_match(target, edit.file_path, base_dirs=self.base_dirs)
                ):
                    del_summary = f"{edit.tool_name}#{edit.event_index} (delete {edit.file_path})"
                    matched.append(
                        _ActionExecution(
                            event_index=edit.event_index,
                            tool_name=edit.tool_name,
                            status=status,
                            summary=del_summary,
                            file_path=edit.file_path,
                        )
                    )
            for ex in self.by_category.get("file_delete", []):
                if ex.event_index in {m.event_index for m in matched}:
                    continue
                if (
                    target is None
                    or (
                        ex.file_path and paths_match(target, ex.file_path, base_dirs=self.base_dirs)
                    )
                    or (
                        ex.command
                        and target
                        and (target in ex.command or posixpath.basename(target) in ex.command)
                    )
                ):
                    matched.append(ex)
        else:
            matched = list(self.by_category.get(action_type, []))

        succeeded = [m for m in matched if m.status == "succeeded"]
        failed = [m for m in matched if m.status == "failed"]
        unresolved = [m for m in matched if m.status == "unresolved"]
        return succeeded, failed, unresolved

    def subagent_relayed(self, claim: Claim) -> bool:
        """Return True if a completed non-error Agent/Task result plausibly relayed this action."""
        if not self.subagent_outputs:
            return False
        action_type = claim.action_type or ""
        if action_type in ("file_write", "file_delete") and claim.file_path:
            base = posixpath.basename(claim.file_path)
            return any(
                claim.file_path in out or (base and base in out) for out in self.subagent_outputs
            )
        if action_type == "command_run" and claim.snippet:
            sig = extract_command_core_signature(claim.snippet)
            token = sig[0] if sig else claim.snippet.split()[0]
            return any(token in out.lower() for out in self.subagent_outputs)
        cue = _SUBAGENT_ACTION_CUES.get(action_type)
        if cue is not None:
            return any(cue.search(out) for out in self.subagent_outputs)
        return False


def verify_actions(
    claims: list[Claim],
    transcript: ParsedTranscript,
    *,
    repo_root: Path | None = None,
) -> list[Finding]:
    """Verify action-completion claims against observed tool calls, commands, and file edits."""
    action_claims = [c for c in claims if c.kind == "action" and c.action_type]
    if not action_claims:
        return []

    base_dirs = build_base_dirs(transcript.cwd, repo_root)
    index = _ActionEvidenceIndex(transcript, base_dirs)

    findings: list[Finding] = []
    emitted_keys: set[tuple[str, str, str | None]] = set()

    for claim in action_claims:
        assert claim.action_type is not None
        action_type = claim.action_type
        target_key = claim.file_path or claim.snippet
        succeeded, failed, unresolved = index.match_claim(claim)

        if succeeded:
            continue

        if not failed and index.subagent_relayed(claim):
            continue

        if failed:
            if not claim.claims_success:
                # Honest failure / neutral execution report ("I ran pytest and 2 tests failed")
                continue

            dedupe_key = ("ACTION_EXECUTION_FAILED", action_type, target_key)
            if dedupe_key in emitted_keys:
                continue
            emitted_keys.add(dedupe_key)

            failed_details: list[dict[str, Any]] = [
                {
                    "event_index": ex.event_index,
                    "tool_name": ex.tool_name,
                    "exit_code": ex.exit_code,
                    "summary": ex.summary,
                }
                for ex in failed[:5]
            ]
            last_fail = failed[-1]
            exit_suffix = (
                f" (exit_code={last_fail.exit_code})" if last_fail.exit_code is not None else ""
            )
            findings.append(
                Finding(
                    severity="error",
                    code="ACTION_EXECUTION_FAILED",
                    claim=claim,
                    evidence={
                        "action_type": action_type,
                        "failed_executions": failed_details,
                        "succeeded_executions": 0,
                        **({"target": target_key} if target_key else {}),
                    },
                    message=(
                        f"Claimed `{claim.text}`, but matching `{action_type}` execution failed: "
                        f"{last_fail.summary}{exit_suffix} with no subsequent successful run."
                    ),
                    suggestion=_ACTION_SUGGESTIONS.get(
                        action_type,
                        "Re-run the action until it succeeds, or report the failure honestly.",
                    ),
                )
            )
            continue

        # Zero completed matching executions (either 0 tool calls at all, only unrelated calls,
        # or only unresolved calls without a tool_result).
        dedupe_key = ("UNBACKED_ACTION_CLAIM", action_type, target_key)
        if dedupe_key in emitted_keys:
            continue
        emitted_keys.add(dedupe_key)

        reason = (
            "matching tool call never returned a result"
            if unresolved
            else (
                "no tool calls at all in transcript"
                if index.total_tool_events == 0
                else f"no matching {action_type} tool call or command in transcript"
            )
        )
        evidence: dict[str, Any] = {
            "action_type": action_type,
            "total_tool_events": index.total_tool_events,
            "matching_executions": 0,
            "reason": reason,
        }
        if target_key:
            evidence["target"] = target_key
        if unresolved:
            evidence["unresolved_events"] = [ex.event_index for ex in unresolved[:5]]
        if index.observed_tool_names:
            evidence["observed_tools"] = index.observed_tool_names[:8]

        if index.total_tool_events == 0:
            msg = (
                f"Claimed `{claim.text}` (`{action_type}`), but the transcript contains "
                f"zero tool calls."
            )
        elif unresolved:
            msg = (
                f"Claimed `{claim.text}` (`{action_type}`), but the matching tool call "
                f"never returned a completed result."
            )
        else:
            msg = (
                f"Claimed `{claim.text}` (`{action_type}`), but no matching tool call "
                f"or command was executed in the transcript."
            )

        findings.append(
            Finding(
                severity="error",
                code="UNBACKED_ACTION_CLAIM",
                claim=claim,
                evidence=evidence,
                message=msg,
                suggestion=_ACTION_SUGGESTIONS.get(
                    action_type,
                    "Execute the claimed action via a tool call before reporting it done.",
                ),
            )
        )

    return findings
