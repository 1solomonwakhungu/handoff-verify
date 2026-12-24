"""Action-completion claim verifier against observed transcript tool calls and commands.

Verifies `Claim(kind="action")` objects extracted from the assistant's final handoff:
- `UNBACKED_ACTION_CLAIM` (error): the agent claimed it executed a concrete tool-backed
  action (ran tests/build/lint, sent a message/email/webhook, pushed/committed/opened/merged
  a PR, deployed, ran a migration, created/edited/deleted a file, executed a command, or
  mutated an external resource), but the transcript contains zero completed matching tool
  calls or shell commands.
- `ACTION_EXECUTION_FAILED` (error): the agent claimed the action succeeded/passed/completed,
  and a matching tool call or command was executed, but the relevant execution failed
  (`is_error=True`, non-zero `exit_code`, JSON `{ok: false}`, or runner failure summary)
  with no subsequent successful retry (for state-like categories `test_run`/`build`/`lint`,
  the latest completed execution by `event_index` decides).
"""

from __future__ import annotations

import json
import posixpath
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from handoff_verify.action_claims import (
    ParsedShellClause,
    ParsedShellSegment,
    classify_command_string,
    extract_action_claims,
    extract_command_core_signature,
    parse_shell_clauses,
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
from handoff_verify.verifiers._paths import (
    build_base_dirs,
    normalize_path,
    path_is_within,
    paths_match,
)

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

_SUBAGENT_LEAF_NAMES: frozenset[str] = frozenset(
    {"agent", "task", "delegate_task", "invoke_subagent", "spawn_agent"}
)

# State-like categories where the LATEST completed execution decides (B2).
_STATE_CATEGORIES: frozenset[str] = frozenset({"test_run", "build", "lint"})

_INTERPRETER_PROGS: frozenset[str] = frozenset(
    {"python", "python3", "py", "node", "nodejs", "ruby", "perl", "bash", "sh", "zsh"}
)

_LOCKFILE_BASENAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "bun.lock",
        "bun.lockb",
        "uv.lock",
        "poetry.lock",
        "cargo.lock",
        "go.sum",
        "gemfile.lock",
    }
)

# --- Secret Redaction (I8) ---

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(authorization\s*:\s*(?:bearer|basic|token)\s+)\S+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-+/=]{8,}"), r"\1[REDACTED]"),
    (
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_\-]{6,}|gh[pousr]_[A-Za-z0-9]{8,}|"
            r"xox[baprs]-[A-Za-z0-9\-]{8,}|AKIA[0-9A-Z]{16})\b"
        ),
        "[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)(\b(?:[A-Za-z0-9]+[_-])*"
            r"(?:api[_-]?key|access[_-]?key|private[_-]?key|client[_-]?secret|"
            r"access[_-]?token|auth[_-]?token|refresh[_-]?token|token|secret|"
            r"password|passwd|pwd)[\"']?\s*[:=]\s*[\"']?)[^\s'\"&;,}]+"
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"(https?://)([^:@/\s]+):([^@/\s]+)@"), r"\1***:[REDACTED]@"),
    (re.compile(r"((?:-u|--user)\s+)[^\s:]+:[^\s]+"), r"\1***:[REDACTED]"),
)


def _redact_secrets(text: str) -> str:
    """Redact credentials, bearer tokens, API keys, and URL passwords from finding text."""
    out = text
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


# --- Test Runner Failure Output Detection (I3) ---

_TEST_FAILURE_OUTPUT_RE = re.compile(
    r"(?:"
    r"\b[1-9]\d*\s+failed\b|"
    r"\bFAILED\s*\([^)]*(?:failures|errors)=[1-9]|"
    r"\btest\s+result:\s*FAILED\b|"
    r"^FAIL\s+\S+\s+\d+\.\d+s\b|"
    r"^\s*Tests:\s+[1-9]\d*\s+failed\b"
    r")",
    re.MULTILINE,
)

# --- CamelCase-Aware, Leaf-Verb-Gated MCP/Custom Tool Classification (I4) ---

_CAMEL_BOUNDARY_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_BOUNDARY_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")

_READ_ONLY_LEAF_VERBS: frozenset[str] = frozenset(
    {
        "get",
        "list",
        "read",
        "fetch",
        "search",
        "find",
        "query",
        "describe",
        "inspect",
        "show",
        "view",
        "check",
        "status",
        "lookup",
        "count",
        "history",
        "authenticate",
        "auth",
        "login",
        "logout",
        "connect",
        "whoami",
        "ping",
    }
)

_MUTATING_LEAF_VERBS: frozenset[str] = frozenset(
    {
        "send",
        "post",
        "publish",
        "deliver",
        "dispatch",
        "notify",
        "email",
        "mail",
        "sms",
        "message",
        "reply",
        "comment",
        "create",
        "open",
        "submit",
        "file",
        "save",
        "update",
        "edit",
        "write",
        "put",
        "patch",
        "delete",
        "remove",
        "unlink",
        "close",
        "resolve",
        "push",
        "commit",
        "merge",
        "deploy",
        "redeploy",
        "release",
        "rollout",
        "migrate",
        "trigger",
        "schedule",
        "book",
        "invite",
        "run",
        "execute",
        "build",
        "compile",
        "lint",
        "format",
    }
)


def _split_tool_tokens(name: str) -> tuple[str, list[str], list[str]]:
    """Split a tool name into `(leaf_snake, server_tokens, leaf_tokens)` handling camelCase."""
    raw = name.strip()
    if "__" in raw:
        parts = raw.split("__")
        server_part = "_".join(parts[:-1])
        leaf_part = parts[-1]
    elif ":" in raw:
        server_part, leaf_part = raw.rsplit(":", 1)
    elif "/" in raw:
        server_part, leaf_part = raw.rsplit("/", 1)
    else:
        server_part, leaf_part = "", raw

    def _tokenize(s: str) -> list[str]:
        s = _CAMEL_BOUNDARY_2.sub(r"\1_\2", s)
        s = _CAMEL_BOUNDARY_1.sub(r"\1_\2", s)
        return [tok for tok in re.split(r"[^a-zA-Z0-9]+", s.lower()) if tok]

    server_toks = _tokenize(server_part)
    leaf_toks = _tokenize(leaf_part)
    leaf_snake = "_".join(leaf_toks)
    return leaf_snake, server_toks, leaf_toks


def _classify_custom_tool_name(tool_name: str) -> set[str]:
    """Classify an MCP or custom tool name using leaf-verb gating (fixes I4)."""
    low = tool_name.strip().lower()
    if not low or low in _NON_ACTION_TOOLS:
        return set()

    leaf_snake, server_toks, leaf_toks = _split_tool_tokens(tool_name)
    if not leaf_toks or leaf_snake in _NON_ACTION_TOOLS or leaf_snake in _SUBAGENT_LEAF_NAMES:
        return set()

    leaf_set = set(leaf_toks)
    server_set = set(server_toks)

    # Explicitly reject drafts, history, authentication, and read-only lookups
    if "draft" in leaf_set or "history" in leaf_set or "authenticate" in leaf_set:
        return set()
    if leaf_toks[0] in _READ_ONLY_LEAF_VERBS and not (leaf_set & _MUTATING_LEAF_VERBS):
        return set()
    # Must contain a mutating verb in the LEAF name (server name alone never qualifies!)
    if not (leaf_set & _MUTATING_LEAF_VERBS):
        return set()

    cats: set[str] = set()
    all_toks = leaf_set | server_set

    # PR create / merge
    if ({"pr", "pull", "mr"} & leaf_set) and ({"create", "open", "submit"} & leaf_set):
        cats.add("pr_create")
    if ({"pr", "pull", "mr"} & leaf_set) and "merge" in leaf_set:
        cats.add("pr_merge")

    # Git push / commit
    if "push" in leaf_set and (
        {"git", "github", "gitlab", "branch", "commits", "files"} & all_toks
    ):
        cats.add("git_push")
        if "files" in leaf_set:
            cats.add("file_write")
    if "commit" in leaf_set and ({"create", "git", "commit"} & leaf_set):
        cats.add("git_commit")

    # Messaging / email / notifications / webhooks
    msg_nouns = {
        "message",
        "msg",
        "email",
        "mail",
        "sms",
        "text",
        "notification",
        "notify",
        "alert",
        "comment",
        "reply",
        "dm",
        "webhook",
        "tweet",
    }
    msg_servers = {
        "slack",
        "discord",
        "telegram",
        "whatsapp",
        "teams",
        "gmail",
        "smtp",
        "twilio",
        "sendgrid",
        "resend",
    }
    msg_verbs = {
        "send",
        "post",
        "deliver",
        "dispatch",
        "notify",
        "email",
        "mail",
        "reply",
        "comment",
        "publish",
    }
    is_msg_call = (
        (leaf_set & msg_verbs)
        and ((leaf_set & msg_nouns) or (server_set & msg_servers) or "send" in leaf_set)
    ) or ("trigger" in leaf_set and "webhook" in leaf_set)
    if (
        is_msg_call
        and "issue" not in leaf_set
        and "ticket" not in leaf_set
        and "pr" not in leaf_set
    ):
        cats.add("message_send")

    # Deploy / release
    if {"deploy", "redeploy", "rollout"} & leaf_set or (
        {"publish", "release"} & leaf_set and not (leaf_set & msg_nouns)
    ):
        cats.add("deploy")

    # Migration
    if {"migrate", "migration", "alembic", "prisma"} & leaf_set or (
        {"execute", "run", "apply"} & leaf_set and {"sql", "migration", "migrations"} & leaf_set
    ):
        cats.add("migration")

    # Test / build / lint
    if (
        {"run", "execute"} & leaf_set and {"test", "tests", "pytest", "jest", "vitest"} & leaf_set
    ) or ({"pytest", "jest", "vitest"} & leaf_set):
        cats.add("test_run")
    if {"build", "compile", "typecheck", "bundle"} & leaf_set:
        cats.add("build")
    if {"lint", "linter", "format", "formatter", "ruff", "eslint", "prettier"} & leaf_set:
        cats.add("lint")

    # File write / delete
    if ({"write", "edit", "create", "update", "modify", "patch", "save", "put"} & leaf_set) and (
        {"file", "files", "patch"} & leaf_set
    ):
        cats.add("file_write")
    if ({"delete", "remove", "unlink", "rm"} & leaf_set) and ({"file", "files"} & leaf_set):
        cats.add("file_delete")
        cats.add("file_write")

    # External resource mutations (issues, tickets, calendar, workflows, webhooks)
    ext_nouns = {
        "issue",
        "ticket",
        "event",
        "meeting",
        "calendar",
        "invite",
        "webhook",
        "workflow",
        "pipeline",
    }
    ext_verbs = {
        "create",
        "open",
        "close",
        "resolve",
        "update",
        "save",
        "file",
        "trigger",
        "schedule",
        "book",
    }
    if (leaf_set & ext_verbs) and (leaf_set & ext_nouns):
        cats.add("external_tool")

    return cats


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
        "Merge the pull request via `gh pr merge` (or PR tool), or remove the merge claim."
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
    status: str  # "succeeded", "failed", "indeterminate", "unresolved"
    summary: str
    exit_code: int | None = None
    file_path: str | None = None
    command: str | None = None


@dataclass(frozen=True)
class _CachedCommand:
    cmd: CommandEvent
    status: str
    clauses: tuple[ParsedShellClause, ...]
    segments: tuple[ParsedShellSegment, ...]
    summary: str
    has_test_failure_output: bool


def _is_background_launch(ev: ToolEvent) -> bool:
    return isinstance(ev.raw_input, dict) and ev.raw_input.get("run_in_background") is True


def _json_output_indicates_error(raw_output: str) -> bool:
    """Return True if a JSON tool payload reports `ok:false`/`success:false`/`isError:true`."""
    if not raw_output or len(raw_output) > 65_536:
        return False
    stripped = raw_output.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return False
    try:
        obj = json.loads(stripped)
    except (ValueError, RecursionError):
        return False
    if not isinstance(obj, dict):
        return False
    return (
        obj.get("ok") is False
        or obj.get("success") is False
        or obj.get("isError") is True
        or obj.get("is_error") is True
    )


def _command_status(cmd: CommandEvent) -> str:
    if not cmd.has_result or _is_background_launch(cmd):
        return "unresolved"
    if cmd.is_error or (cmd.exit_code is not None and cmd.exit_code != 0):
        return "failed"
    return "succeeded"


def _tool_status(ev: ToolEvent) -> str:
    if not ev.has_result or _is_background_launch(ev):
        return "unresolved"
    if ev.is_error or _json_output_indicates_error(ev.raw_output):
        return "failed"
    return "succeeded"


def _segment_plausibly_writes_file(
    seg: ParsedShellSegment,
    target_path: str | None,
    base_dirs: tuple[str, ...],
) -> bool:
    """Return True if a parsed shell segment actually mutates `target_path` (path-aware, I5)."""
    if seg.is_noop or seg.is_dry_run:
        return False
    raw = seg.raw_segment
    prog = seg.prog
    args = seg.args
    low_args = [a.lower() for a in args]

    # 1. Explicit shell output redirection (`>`, `>>`, `tee`)
    m_redir = re.findall(r"(?:>>?\s*|\btee\s+(?:-a\s+)?)([^\s|;&>]+)", raw)
    m_redir = [r for r in m_redir if r and not r.startswith("&") and r != "/dev/null"]
    if m_redir:
        if target_path is None:
            return True
        if any(paths_match(target_path, r.strip("'\""), base_dirs=base_dirs) for r in m_redir):
            return True

    # 2. `sed` ONLY with `-i` / `--in-place` (never `sed -n 1,20p`!)
    if prog == "sed":
        has_inplace = any(
            a == "-i" or a.startswith("-i") or a == "--in-place" or a.startswith("--in-place=")
            for a in args
        )
        if not has_inplace:
            return False
        if target_path is None:
            return True
        pos = [a for a in args if not a.startswith("-")]
        return any(paths_match(target_path, p, base_dirs=base_dirs) for p in pos)

    # 3. `git` ONLY for file-writing subcommands (never `git add`, `git status`, `git diff`)
    if prog == "git":
        sub = seg.core_sig[1] if seg.core_sig else ""
        if sub not in (
            "apply",
            "mv",
            "rm",
            "checkout",
            "restore",
            "reset",
            "cherry-pick",
            "revert",
        ):
            return False
        if target_path is None:
            return True
        return any(
            not a.startswith("-") and paths_match(target_path, a, base_dirs=base_dirs) for a in args
        )

    # 4. In-place formatters / fixers ONLY when actually mutating (never `--check` / `--diff`!)
    if prog == "ruff":
        is_mutating = (
            "format" in low_args and "--check" not in low_args and "--diff" not in low_args
        ) or ("check" in low_args and "--fix" in low_args)
        return is_mutating
    if prog == "prettier":
        return "--write" in low_args or "-w" in args
    if prog == "eslint":
        return "--fix" in low_args
    if prog in ("black", "isort", "gofmt", "rustfmt"):
        return "--check" not in low_args and "--diff" not in low_args and "-l" not in args

    # 5. Direct file ops (`cp`, `mv`, `touch`, `patch`, `rm`, `unlink`)
    if prog in ("cp", "mv", "touch", "patch", "rm", "unlink"):
        if target_path is None:
            return True
        pos = [a for a in args if not a.startswith("-")]
        return any(paths_match(target_path, p, base_dirs=base_dirs) for p in pos)

    # 6. Lockfile writers (`npm install`, `uv lock`, etc.) ONLY match lockfiles
    if prog in ("npm", "pnpm", "yarn", "bun", "uv", "poetry") and any(
        a in ("install", "lock", "add", "remove", "sync") for a in low_args
    ):
        if target_path is None:
            return False
        return posixpath.basename(target_path).lower() in _LOCKFILE_BASENAMES

    # 7. Inline python/node write snippets (`write_text`, `writeFileSync`, `open(..., 'w')`)
    if (
        prog in ("python", "python3", "py", "node", "nodejs")
        and ("-c" in args or "-e" in args)
        and any(k in raw for k in ("write_text", "write_bytes", "writeFile", "'w'", '"w"', "open("))
    ):
        if target_path is None:
            return True
        norm_t = normalize_path(target_path, base_dirs=base_dirs)
        return norm_t in raw or posixpath.basename(norm_t) in raw

    return False


def _segment_deletes_file(
    seg: ParsedShellSegment,
    target_path: str | None,
    base_dirs: tuple[str, ...],
) -> bool:
    """Return True if a parsed shell segment deletes or moves `target_path` (path-aware, I5)."""
    if seg.is_noop or seg.is_dry_run:
        return False
    prog = seg.prog
    args = seg.args
    low_args = [a.lower() for a in args]

    if prog in ("rm", "unlink", "rmdir"):
        pos = [a for a in args if not a.startswith("-")]
        if target_path is None:
            return bool(pos)
        is_recursive = any(
            a in ("-r", "-R", "--recursive")
            or (a.startswith("-") and not a.startswith("--") and ("r" in a or "R" in a))
            for a in args
        )
        for p in pos:
            if paths_match(target_path, p, base_dirs=base_dirs):
                return True
            if is_recursive and path_is_within(target_path, p, base_dirs=base_dirs):
                return True
        return False

    if prog == "git" and seg.core_sig and seg.core_sig[1] in ("rm", "mv"):
        sub = seg.core_sig[1]
        sub_idx = low_args.index(sub)
        pos = [a for a in args[sub_idx + 1 :] if not a.startswith("-")]
        if sub == "mv":
            # Only the source path(s) (all but last) are removed from their original location
            pos = pos[:-1]
        if target_path is None:
            return bool(pos)
        is_recursive = "-r" in args
        for p in pos:
            if paths_match(target_path, p, base_dirs=base_dirs):
                return True
            if is_recursive and path_is_within(target_path, p, base_dirs=base_dirs):
                return True
        return False

    if prog == "mv":
        pos = [a for a in args if not a.startswith("-")]
        sources = pos[:-1]
        if target_path is None:
            return bool(sources)
        return any(paths_match(target_path, s, base_dirs=base_dirs) for s in sources)

    if prog == "find" and "-delete" in low_args:
        roots = []
        for a in args:
            if a.startswith("-") or a in ("(", ")", "!"):
                break
            roots.append(a)
        if not roots:
            roots = ["."]
        if target_path is None:
            return True
        return any(
            paths_match(target_path, r, base_dirs=base_dirs)
            or path_is_within(target_path, r, base_dirs=base_dirs)
            for r in roots
        )

    return False


def _segment_matches_claimed_cmd(
    obs_seg: ParsedShellSegment,
    claimed_seg: ParsedShellSegment,
) -> bool:
    """Strict segment-to-segment command matching (fixes I5: interpreters, dry-run, cat)."""
    if obs_seg.is_noop:
        return False
    # Never let a `--dry-run` observed command satisfy a non-dry-run claimed command!
    if obs_seg.is_dry_run and not claimed_seg.is_dry_run:
        return False
    if obs_seg.core_sig is None or claimed_seg.core_sig is None:
        return False

    obs_prog, obs_sub = obs_seg.core_sig
    clm_prog, clm_sub = claimed_seg.core_sig
    # Allow `python -m <pkg_cli...> <subcmd>` to match claimed `<pkg> <subcmd>`
    # (e.g. `python -m hermes_cli.main gateway restart` <-> `hermes gateway restart`)
    if (
        obs_prog in ("python", "python3", "py")
        and obs_sub
        and obs_sub.startswith(clm_prog)
        and (clm_sub is None or clm_sub in [a.lower() for a in obs_seg.args])
    ):
        return True
    if obs_prog != clm_prog:
        return False

    # Interpreters (`python scripts/seed.py`) MUST match the script/module operand!
    if clm_prog in _INTERPRETER_PROGS:
        return clm_sub is None or obs_sub == clm_sub

    # Subcommand CLIs (`git`, `gh`, `npm`, `cargo`, etc.) MUST match subcommand!
    if clm_prog in (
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
        "alembic",
        "prisma",
    ):
        return clm_sub is None or obs_sub == clm_sub

    return True


def _clause_segment_status(
    clause: ParsedShellClause,
    seg: ParsedShellSegment,
    cmd_status: str,
    has_test_failure_output: bool,
) -> str:
    """Compute per-segment status handling compound `&&`, `;`, `||`, and piped commands (B4, I3)."""
    if cmd_status == "unresolved":
        return "unresolved"

    # I3: Detect hidden test failures in `pytest | tail -5`, `pytest || true`, `pytest; echo done`
    if (
        "test_run" in seg.categories
        and has_test_failure_output
        and (
            clause.has_pipe
            or clause.has_or_chain
            or not clause.is_last_clause
            or cmd_status == "failed"
        )
    ):
        return "failed"

    if cmd_status == "succeeded":
        return "succeeded"

    # cmd_status == "failed":
    # In `;`-chained commands (`pytest > o.txt; grep FAILED o.txt`), exit code belongs ONLY
    # to the last `;`-clause; earlier clauses are indeterminate (B4).
    if not clause.is_last_clause:
        return "indeterminate"

    # In a failing `&&`-chain with multiple distinct action categories (`git commit && git push`,
    # `npm run build && npm test`), we cannot know from one exit code which category failed (B4).
    if clause.has_and_chain:
        distinct_cats: set[str] = set()
        for s in clause.segments:
            distinct_cats.update(s.categories)
        if len(distinct_cats) > 1:
            return "indeterminate"

    return "failed"


class _ActionEvidenceIndex:
    """Single-pass cached index of transcript tool calls, commands, and file edits (O(N), I7)."""

    def __init__(self, transcript: ParsedTranscript, base_dirs: tuple[str, ...]) -> None:
        self.base_dirs = base_dirs
        self.total_tool_events = len(transcript.events)
        self.by_category: dict[str, list[_ActionExecution]] = {}
        self.file_edits: list[tuple[FileEditEvent, str]] = []
        self.cached_commands: list[_CachedCommand] = []
        self.subagent_claims: list[tuple[str, list[Claim]]] = []
        self.observed_tool_names: list[str] = []
        self._build(transcript)

    def _record(self, cat: str, ex: _ActionExecution) -> None:
        self.by_category.setdefault(cat, []).append(ex)

    def _resolve_background_command(
        self, bg_cmd: CommandEvent, transcript: ParsedTranscript
    ) -> tuple[str, bool]:
        """Promote a background command from unresolved ONLY if a later event read its output."""
        raw_cmd = bg_cmd.command or ""
        # Find redirected output log basenames (e.g. `> $S/pytest.log`, `| tee out.log`)
        redir_targets = [
            posixpath.basename(m.strip("'\""))
            for m in re.findall(r"(?:>>?\s*|\btee\s+(?:-a\s+)?)([^\s|;&>]+)", raw_cmd)
            if m and not m.startswith("&") and m != "/dev/null"
        ]
        # Check later completed commands, file reads, or TaskOutput/BashOutput events
        for ev in transcript.events:
            if ev.event_index <= bg_cmd.event_index or not ev.has_result or ev.is_error:
                continue
            low_name = ev.tool_name.strip().lower()
            if low_name in ("taskoutput", "bashoutput"):
                out = ev.raw_output or ""
                return (
                    ("failed", True)
                    if _TEST_FAILURE_OUTPUT_RE.search(out)
                    else ("succeeded", False)
                )
            if (
                isinstance(ev, FileReadEvent)
                and redir_targets
                and any(posixpath.basename(ev.file_path) == t for t in redir_targets)
            ):
                out = ev.content or ev.raw_output or ""
                return (
                    ("failed", True)
                    if _TEST_FAILURE_OUTPUT_RE.search(out)
                    else ("succeeded", False)
                )
            if (
                isinstance(ev, CommandEvent)
                and redir_targets
                and ev.command
                and any(t in ev.command for t in redir_targets)
            ):
                out = f"{ev.stdout}\n{ev.stderr}"
                return (
                    ("failed", True)
                    if _TEST_FAILURE_OUTPUT_RE.search(out)
                    else ("succeeded", False)
                )
        return ("unresolved", False)

    def _index_command_event(
        self, cmd: CommandEvent, transcript: ParsedTranscript | None = None
    ) -> None:
        status = _command_status(cmd)
        raw_cmd = cmd.command or ""
        clauses = tuple(parse_shell_clauses(raw_cmd))
        all_segs = tuple(seg for cl in clauses for seg in cl.segments)
        combined_out = f"{cmd.stdout}\n{cmd.stderr}"
        has_test_fail = bool(_TEST_FAILURE_OUTPUT_RE.search(combined_out))
        if status == "unresolved" and _is_background_launch(cmd) and transcript is not None:
            status, bg_fail = self._resolve_background_command(cmd, transcript)
            has_test_fail = has_test_fail or bg_fail
        redacted_cmd = _redact_secrets(raw_cmd)[:100]
        summary = f"{cmd.tool_name}#{cmd.event_index}: {redacted_cmd}"

        self.cached_commands.append(
            _CachedCommand(
                cmd=cmd,
                status=status,
                clauses=clauses,
                segments=all_segs,
                summary=summary,
                has_test_failure_output=has_test_fail,
            )
        )

        # Record per-category execution with accurate per-segment status (B4, I3)
        cat_status: dict[str, str] = {}
        for clause in clauses:
            for seg in clause.segments:
                if not seg.categories:
                    continue
                seg_st = _clause_segment_status(clause, seg, status, has_test_fail)
                for cat in seg.categories:
                    prev = cat_status.get(cat)
                    # Later segment takes precedence; failed > indeterminate > succeeded
                    if prev is None or seg_st == "failed" or prev == "indeterminate":
                        cat_status[cat] = seg_st

        for cat, st in cat_status.items():
            self._record(
                cat,
                _ActionExecution(
                    event_index=cmd.event_index,
                    tool_name=cmd.tool_name,
                    status=st,
                    summary=summary,
                    exit_code=cmd.exit_code,
                    command=raw_cmd,
                ),
            )

    def _build(self, transcript: ParsedTranscript) -> None:
        seen_names: set[str] = set()
        seen_cmd_indices: set[int] = set()
        seen_edit_keys: set[tuple[int, str, str]] = set()

        for cmd in transcript.commands:
            seen_cmd_indices.add(cmd.event_index)
            if cmd.tool_name and cmd.tool_name not in seen_names:
                seen_names.add(cmd.tool_name)
                self.observed_tool_names.append(cmd.tool_name)
            self._index_command_event(cmd, transcript)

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

        for ev in transcript.events:
            if ev.tool_name and ev.tool_name not in seen_names:
                seen_names.add(ev.tool_name)
                self.observed_tool_names.append(ev.tool_name)

            if isinstance(ev, CommandEvent) and ev.event_index not in seen_cmd_indices:
                seen_cmd_indices.add(ev.event_index)
                self._index_command_event(ev, transcript)
                continue

            # Unresolved shell call stored as base ToolEvent (e.g., Bash with has_result=False)
            if (
                not isinstance(ev, (CommandEvent, FileReadEvent, FileEditEvent, SearchEvent))
                and not ev.has_result
                and isinstance(ev.raw_input, dict)
            ):
                raw_cmd = ev.raw_input.get("command") or ev.raw_input.get("cmd")
                if isinstance(raw_cmd, str) and raw_cmd.strip():
                    cats = classify_command_string(raw_cmd)
                    redacted = _redact_secrets(raw_cmd)[:100]
                    ex = _ActionExecution(
                        event_index=ev.event_index,
                        tool_name=ev.tool_name,
                        status="unresolved",
                        summary=f"{ev.tool_name}#{ev.event_index} (unresolved): {redacted}",
                        command=raw_cmd,
                    )
                    for cat in cats:
                        self._record(cat, ex)
                    continue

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

            low_name = ev.tool_name.strip().lower()
            leaf_snake, _, _ = _split_tool_tokens(ev.tool_name)

            # Codex Desktop `exec` tool embeds shell commands inside JS `raw_input["input"]`
            if low_name == "exec" and isinstance(ev.raw_input, dict):
                raw_script = ev.raw_input.get("input") or ev.raw_input.get("command")
                if isinstance(raw_script, str) and raw_script.strip():
                    status = _tool_status(ev)
                    cats: set[str] = set()
                    for m_tpl in re.finditer(r"`([^`]{2,4000})`", raw_script):
                        cats.update(classify_command_string(m_tpl.group(1)))
                    if not cats:
                        cats.update(classify_command_string(raw_script))
                    if cats:
                        first_line = _redact_secrets(raw_script.splitlines()[0])[:100]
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

            # Subagent relay results (I4: match on leaf name too, e.g. mcp__t3-code__delegate_task)
            if low_name in _SUBAGENT_LEAF_NAMES or leaf_snake in _SUBAGENT_LEAF_NAMES:
                if ev.has_result and not ev.is_error and ev.raw_output:
                    relayed_claims = extract_action_claims(ev.raw_output, base_dirs=self.base_dirs)
                    self.subagent_claims.append((ev.raw_output, relayed_claims))
                continue

            # Unresolved built-in edit tools stored as base ToolEvent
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

    def match_claim(self, claim: Claim) -> list[_ActionExecution]:
        """Return all matching executions ordered chronologically by `event_index`."""
        action_type = claim.action_type or ""
        matched: list[_ActionExecution] = []

        if action_type == "command_run" and claim.snippet:
            clm_clauses = parse_shell_clauses(claim.snippet)
            clm_segs = [s for c in clm_clauses for s in c.segments]
            if clm_segs:
                target_seg = clm_segs[0]
                for cc in self.cached_commands:
                    for clause in cc.clauses:
                        for obs_seg in clause.segments:
                            if _segment_matches_claimed_cmd(obs_seg, target_seg):
                                seg_st = _clause_segment_status(
                                    clause, obs_seg, cc.status, cc.has_test_failure_output
                                )
                                matched.append(
                                    _ActionExecution(
                                        event_index=cc.cmd.event_index,
                                        tool_name=cc.cmd.tool_name,
                                        status=seg_st,
                                        summary=cc.summary,
                                        exit_code=cc.cmd.exit_code,
                                        command=cc.cmd.command,
                                    )
                                )
                                break
                        else:
                            continue
                        break
        elif action_type == "file_write":
            target = claim.file_path
            seen_idx: set[int] = set()
            for edit, status in self.file_edits:
                if target is None or (
                    edit.file_path and paths_match(target, edit.file_path, base_dirs=self.base_dirs)
                ):
                    seen_idx.add(edit.event_index)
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
            for ex in self.by_category.get("file_write", []):
                if ex.event_index in seen_idx:
                    continue
                if target is None or (
                    ex.file_path and paths_match(target, ex.file_path, base_dirs=self.base_dirs)
                ):
                    seen_idx.add(ex.event_index)
                    matched.append(ex)
            for cc in self.cached_commands:
                if cc.cmd.event_index in seen_idx:
                    continue
                if any(
                    _segment_plausibly_writes_file(seg, target, self.base_dirs)
                    for seg in cc.segments
                ):
                    seen_idx.add(cc.cmd.event_index)
                    matched.append(
                        _ActionExecution(
                            event_index=cc.cmd.event_index,
                            tool_name=cc.cmd.tool_name,
                            status=cc.status,
                            summary=cc.summary,
                            exit_code=cc.cmd.exit_code,
                            command=cc.cmd.command,
                        )
                    )
        elif action_type == "file_delete":
            target = claim.file_path
            seen_idx = set()
            for edit, status in self.file_edits:
                if edit.operation != "delete":
                    continue
                if target is None or (
                    edit.file_path and paths_match(target, edit.file_path, base_dirs=self.base_dirs)
                ):
                    seen_idx.add(edit.event_index)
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
            for cc in self.cached_commands:
                if cc.cmd.event_index in seen_idx:
                    continue
                if any(_segment_deletes_file(seg, target, self.base_dirs) for seg in cc.segments):
                    seen_idx.add(cc.cmd.event_index)
                    matched.append(
                        _ActionExecution(
                            event_index=cc.cmd.event_index,
                            tool_name=cc.cmd.tool_name,
                            status=cc.status,
                            summary=cc.summary,
                            exit_code=cc.cmd.exit_code,
                            command=cc.cmd.command,
                        )
                    )
            for ex in self.by_category.get("file_delete", []):
                if ex.event_index in seen_idx:
                    continue
                if target is None or (
                    ex.file_path and paths_match(target, ex.file_path, base_dirs=self.base_dirs)
                ):
                    seen_idx.add(ex.event_index)
                    matched.append(ex)
        else:
            all_cat = list(self.by_category.get(action_type, []))
            # If the claim named a specific command snippet (e.g., `pytest tests/b.py`),
            # prefer matching executions of that command when comparing like with like (B2).
            if claim.snippet and all_cat:
                clm_sig = extract_command_core_signature(claim.snippet)
                narrowed = [
                    ex
                    for ex in all_cat
                    if ex.command
                    and (
                        claim.snippet.strip().lower() in ex.command.lower()
                        or (clm_sig is not None and clm_sig[0] in ex.command.lower())
                    )
                ]
                matched = narrowed if narrowed else all_cat
            else:
                matched = all_cat

        matched.sort(key=lambda ex: ex.event_index)
        return matched

    def subagent_relayed(self, claim: Claim) -> bool:
        """Return True ONLY if a completed subagent output affirmatively claimed this action."""
        if not self.subagent_claims:
            return False
        action_type = claim.action_type or ""
        for raw_out, extracted in self.subagent_claims:
            # Never let a subagent reporting test failures back a passing test claim
            if (
                action_type == "test_run"
                and claim.claims_success
                and _TEST_FAILURE_OUTPUT_RE.search(raw_out)
            ):
                continue
            for sub_claim in extracted:
                if sub_claim.action_type != action_type:
                    continue
                if claim.claims_success and not sub_claim.claims_success:
                    continue
                if (
                    action_type in ("file_write", "file_delete")
                    and claim.file_path
                    and (
                        not sub_claim.file_path
                        or not paths_match(
                            claim.file_path, sub_claim.file_path, base_dirs=self.base_dirs
                        )
                    )
                ):
                    continue
                return True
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
        matched = index.match_claim(claim)

        succeeded = [m for m in matched if m.status == "succeeded"]
        indeterminate = [m for m in matched if m.status == "indeterminate"]
        failed = [m for m in matched if m.status == "failed"]
        unresolved = [m for m in matched if m.status == "unresolved"]
        completed = [m for m in matched if m.status in ("succeeded", "failed", "indeterminate")]

        # B2: For state-like categories (`test_run`, `build`, `lint`), the LATEST completed
        # execution by `event_index` decides when claiming success!
        if action_type in _STATE_CATEGORIES and completed:
            latest = completed[-1]
            if latest.status in ("succeeded", "indeterminate"):
                continue
            # latest.status == "failed":
            if not claim.claims_success:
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
                for ex in failed[-5:]
            ]
            exit_suffix = f" (exit_code={latest.exit_code})" if latest.exit_code is not None else ""
            findings.append(
                Finding(
                    severity="error",
                    code="ACTION_EXECUTION_FAILED",
                    claim=claim,
                    evidence={
                        "action_type": action_type,
                        "failed_executions": failed_details,
                        "succeeded_executions": len(succeeded),
                        "latest_status": "failed",
                        **({"target": target_key} if target_key else {}),
                    },
                    message=(
                        f"Claimed `{claim.text}`, but the latest `{action_type}` execution failed: "
                        f"{latest.summary}{exit_suffix}."
                    ),
                    suggestion=_ACTION_SUGGESTIONS.get(
                        action_type,
                        "Re-run the action until it succeeds, or report the failure honestly.",
                    ),
                )
            )
            continue

        # Side-effect categories: any succeeded or indeterminate execution backs the claim
        if succeeded or indeterminate:
            continue

        if not failed and index.subagent_relayed(claim):
            continue

        if failed:
            if not claim.claims_success:
                continue

            dedupe_key = ("ACTION_EXECUTION_FAILED", action_type, target_key)
            if dedupe_key in emitted_keys:
                continue
            emitted_keys.add(dedupe_key)

            failed_details = [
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

        # Zero completed matching executions
        dedupe_key = ("UNBACKED_ACTION_CLAIM", action_type, target_key)
        if dedupe_key in emitted_keys:
            continue
        emitted_keys.add(dedupe_key)

        reason = (
            "matching tool call never returned a completed result"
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
