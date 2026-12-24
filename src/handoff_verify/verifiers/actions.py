"""Action-completion claim verifier against observed transcript tool calls and commands.

Verifies `Claim(kind="action")` objects extracted from the assistant's final handoff:
- `UNBACKED_ACTION_CLAIM` (error): the agent claimed it executed a concrete tool-backed
  action (ran tests/build/lint, sent a message/email/webhook, pushed/committed/opened/merged
  a PR, deployed, ran a migration, created/edited/deleted a file, executed a command, or
  mutated an external resource), but the transcript contains zero completed matching tool
  calls or shell commands.
- `ACTION_EXECUTION_FAILED` (error): the agent claimed the action succeeded/passed/completed,
  and a matching tool call or command was executed, but the relevant execution failed
  (`is_error=True`, non-zero `exit_code`, JSON `{ok: false}`, or explicit failure output)
  with no subsequent comparable successful retry.
"""

from __future__ import annotations

import fnmatch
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

_SETUP_ONLY_PROGS: frozenset[str] = frozenset(
    {"cd", "mkdir", "export", "source", ".", "set", "ulimit", "umask", "true"}
)

# State-like categories where like-with-like latest execution decides (B2).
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

# --- Linear-Time Secret Redaction (I6 + I7) ---
# Flat non-backtracking character classes (zero quadratic backtracking on 40 KB inputs).

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?i)(authorization\s*:\s*(?:(?:bearer|basic|token|apikey|key)\s+)?)"
            r"(?:'[^'\n]{1,120}'?|\"[^\"\n]{1,120}\"?|[^\s'\"&;,]+)"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)((?:x-api-key|cookie)\s*:\s*)[^'\"\r\n]{1,200}"),
        r"\1[REDACTED]",
    ),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-+/=]{8,}"), r"\1[REDACTED]"),
    (
        re.compile(r"https://hooks\.slack\.com/services/[^\s'\"]+"),
        "https://hooks.slack.com/services/[REDACTED]",
    ),
    (
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_\-]{6,}|gh[pousr]_[A-Za-z0-9]{8,}|"
            r"github_pat_[A-Za-z0-9_]{8,}|glpat-[A-Za-z0-9_\-]{6,}|"
            r"npm_[A-Za-z0-9]{8,}|pypi-[A-Za-z0-9_\-]{6,}|"
            r"xox[baprs]-[A-Za-z0-9\-]{8,}|AKIA[0-9A-Z]{16}|"
            r"eyJ[A-Za-z0-9_\-]{6,}\.eyJ[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]*)\b"
        ),
        "[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)((?:--?(?:token|password|passwd|api-key|secret))\s+)"
            r"(?:'[^'\n]{1,120}'?|\"[^\"\n]{1,120}\"?|[^\s'\"&;,]+)"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)(\b(?:mysql|mysqldump)\b[^\n;]{0,60}-p)(?!-)[^\s'\"&;,]+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)(\bsshpass\s+-p\s+)(?:'[^'\n]{1,120}'?|\"[^\"\n]{1,120}\"?|[^\s'\"&;,]+)"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)([A-Za-z0-9_-]{0,30}"
            r"(?:api[_-]?key|access[_-]?key|private[_-]?key|client[_-]?secret|"
            r"access[_-]?token|auth[_-]?token|refresh[_-]?token|authtoken|token|secret|"
            r"password|passwd|pwd|npm_auth)[\"']?\s*[:=]\s*)"
            r"(?:'[^'\n]{1,120}'?|\"[^\"\n]{1,120}\"?|[^\s'\"&;,}]+)"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]{1,15}://)([^:@/\s]+):([^@/\s'\"]+)@"),
        r"\1***:[REDACTED]@",
    ),
    (re.compile(r"((?:-u|--user)\s+)[^\s:]+:[^\s]+"), r"\1***:[REDACTED]"),
)


def _redact_secrets(text: str, *, max_len: int = 400) -> str:
    """Redact credentials/tokens in linear time (bounded slice prevents quadratic blowup)."""
    if not text:
        return text
    # Bound input length before regex scanning so multi-megabyte strings stay O(1)
    sample = text[:max_len] if max_len > 0 else text
    out = sample
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _redact_claim_for_finding(claim: Claim) -> Claim:
    """Return a copy of `claim` with any embedded credentials redacted (I6)."""
    red_text = _redact_secrets(claim.text, max_len=500)
    red_snip = _redact_secrets(claim.snippet, max_len=500) if claim.snippet else None
    red_ctx = _redact_secrets(claim.context, max_len=500) if claim.context else ""
    if red_text == claim.text and red_snip == claim.snippet and red_ctx == claim.context:
        return claim
    return Claim(
        kind=claim.kind,
        text=red_text,
        file_path=claim.file_path,
        start_line=claim.start_line,
        end_line=claim.end_line,
        snippet=red_snip,
        context=red_ctx,
        message_index=claim.message_index,
        action_type=claim.action_type,
        claims_success=claim.claims_success,
    )


# --- Category-Specific Failure Output Detection (I3 + I5) ---

_TEST_FAILURE_OUTPUT_RE = re.compile(
    r"(?:"
    r"(?:^|(?<=[\s|,;(>]))[1-9]\d*\s+failed(?:\s*[,|;]|\s+in\b|\s*\)|\s*$)|"
    r"^[ \t]*[1-9]\d*\s+failing\b|"
    r"\b[1-9]\d*\s+errors?\s+in\s+\d|"
    r"\berror\s+during\s+collection\b|"
    r"\bno\s+tests\s+ran\b|"
    r"\bFAILED\s*\([^)\n]{0,200}(?:failures|errors)=[1-9]|"
    r"\btest\s+result:\s*FAILED\b|"
    r"^---\s*FAIL:\s+\S+|"
    r"^FAIL\t\S+|"
    r"^FAIL\s+\S+\s+\d+\.\d+s\b|"
    r"^[ \t]*Tests:?\s+[1-9]\d*\s+failed\b|"
    r"^EXIT\s+[1-9]\d*\b"
    r")",
    re.MULTILINE,
)

_PASSING_TEST_TITLE_LINE_RE = re.compile(r"^\s*(?:[\u2713\u2714]|PASS\b|ok\b)")

_BUILD_FAILURE_OUTPUT_RE = re.compile(
    r"(?:"
    r"\berror\s+TS\d+\b|"
    r"\bnpm\s+ERR!\b|"
    r"\bBuild\s+failed\b|"
    r"\bcompilation\s+failed\b|"
    r"\berror\[E\d+\]"
    r")",
    re.MULTILINE,
)

_LINT_FAILURE_OUTPUT_RE = re.compile(
    r"(?:"
    r"\bFound\s+[1-9]\d*\s+errors?\b(?!\s*\(\d+\s+fixed,\s*0\s+remaining\))|"
    r"\b[1-9]\d*\s+problems?\s*\([1-9]\d*\s+errors?|"
    r"\bwould\s+reformat\b"
    r")",
    re.MULTILINE,
)

_LINT_RESOLVED_SUMMARY_RE = re.compile(
    r"(?:\(\d+\s+fixed,\s*0\s+remaining\)|All\s+checks\s+passed!)",
    re.IGNORECASE,
)

_PUSH_FAILURE_OUTPUT_RE = re.compile(
    r"(?:\[rejected\]|failed\s+to\s+push\s+some\s+refs|remote:\s+error:)",
    re.IGNORECASE,
)

_PR_CREATE_FAILURE_OUTPUT_RE = re.compile(
    r"(?:pull\s+request\s+create\s+failed|GraphQL:)",
    re.IGNORECASE,
)

_BG_EXIT_FAIL_RE = re.compile(
    r"(?:<status>\s*failed\s*</status>|<exit_code>\s*[1-9]\d*\s*</exit_code>|"
    r"(?:^|\n)[ \t]*(?:exit\s+code:?|process\s+exited\s+with\s+code)\s*[1-9]\d*\b)",
    re.IGNORECASE,
)

_BG_STILL_RUNNING_RE = re.compile(r"<status>\s*running\s*</status>", re.IGNORECASE)
_BG_TERMINAL_RE = re.compile(
    r"(?:<status>\s*(?:completed|failed|killed|stopped)\s*</status>|<exit_code>\s*\d+\s*</exit_code>)",
    re.IGNORECASE,
)
_CODEX_BG_SESSION_RE = re.compile(r"Process\s+running\s+with\s+session\s+ID\s+(\d+)", re.IGNORECASE)
_CODEX_EXIT_CODE_RE = re.compile(r"Process\s+exited\s+with\s+code\s+(-?\d+)", re.IGNORECASE)

_INVOCATION_ERROR_OUTPUT_RE = re.compile(
    r"(?:command\s+not\s+found|No\s+module\s+named|npm\s+ERR!\s+missing|"
    r"file\s+or\s+directory\s+not\s+found|No\s+such\s+file\s+or\s+directory)",
    re.IGNORECASE,
)

_BG_ID_RE = re.compile(r"\bID:\s*([A-Za-z0-9_-]{2,64})\b")
_BG_OUT_PATH_RE = re.compile(
    r"(?:written\s+to|output\s+file|log\s+file)\s*:\s*(\S+)", re.IGNORECASE
)

_FAILURE_OUTPUT_BY_CATEGORY: dict[str, re.Pattern[str]] = {
    "test_run": _TEST_FAILURE_OUTPUT_RE,
    "build": _BUILD_FAILURE_OUTPUT_RE,
    "lint": _LINT_FAILURE_OUTPUT_RE,
    "git_push": _PUSH_FAILURE_OUTPUT_RE,
    "pr_create": _PR_CREATE_FAILURE_OUTPUT_RE,
}

# --- CamelCase-Aware, Leaf-Verb-Gated MCP/Custom Tool Classification (I4 + Minor) ---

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
    return "_".join(leaf_toks), server_toks, leaf_toks


def _classify_custom_tool_name(tool_name: str) -> set[str]:
    """Classify an MCP or custom tool name using strict leaf-verb gating (I4 + Minor)."""
    low = tool_name.strip().lower()
    if not low or low in _NON_ACTION_TOOLS:
        return set()

    leaf_snake, server_toks, leaf_toks = _split_tool_tokens(tool_name)
    if not leaf_toks or leaf_snake in _NON_ACTION_TOOLS or leaf_snake in _SUBAGENT_LEAF_NAMES:
        return set()

    leaf_set = set(leaf_toks)
    server_set = set(server_toks)

    # Always reject read-only leading verbs (`get_send_status`, `list_sent_messages`,
    # `search_messages_by_email`), drafts, history, and authentication!
    if leaf_toks[0] in _READ_ONLY_LEAF_VERBS:
        return set()
    if "draft" in leaf_set or "history" in leaf_set or "authenticate" in leaf_set:
        return set()
    if not (leaf_set & _MUTATING_LEAF_VERBS):
        return set()

    cats: set[str] = set()
    all_toks = leaf_set | server_set

    if ({"pr", "pull", "mr"} & leaf_set) and ({"create", "open", "submit"} & leaf_set):
        cats.add("pr_create")
    if ({"pr", "pull", "mr"} & leaf_set) and "merge" in leaf_set:
        cats.add("pr_merge")

    if "push" in leaf_set and (
        {"git", "github", "gitlab", "branch", "commits", "files"} & all_toks
    ):
        cats.add("git_push")
        if "files" in leaf_set:
            cats.add("file_write")
    if "commit" in leaf_set and ({"create", "git", "commit"} & leaf_set):
        cats.add("git_commit")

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

    if {"deploy", "redeploy", "rollout"} & leaf_set or (
        {"publish", "release"} & leaf_set and not (leaf_set & msg_nouns)
    ):
        cats.add("deploy")

    if {"migrate", "migration", "alembic", "prisma"} & leaf_set or (
        {"execute", "run", "apply"} & leaf_set and {"sql", "migration", "migrations"} & leaf_set
    ):
        cats.add("migration")

    if (
        {"run", "execute"} & leaf_set and {"test", "tests", "pytest", "jest", "vitest"} & leaf_set
    ) or ({"pytest", "jest", "vitest"} & leaf_set):
        cats.add("test_run")
    if {"build", "compile", "typecheck", "bundle"} & leaf_set:
        cats.add("build")
    if {"lint", "linter", "format", "formatter", "ruff", "eslint", "prettier"} & leaf_set:
        cats.add("lint")

    if ({"write", "edit", "create", "update", "modify", "patch", "save", "put"} & leaf_set) and (
        {"file", "files", "patch"} & leaf_set
    ):
        cats.add("file_write")
    if ({"delete", "remove", "unlink", "rm"} & leaf_set) and ({"file", "files"} & leaf_set):
        cats.add("file_delete")
        cats.add("file_write")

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
    target_key: str = ""  # Normalized runner/target key for like-with-like comparison (B2/R3-B1)
    scope: str = "*"  # "*" = broad/unscoped, path/dir/nodeid, or "filtered:<expr>"
    is_mutation_check: bool = False  # `git stash && pytest ...; git stash pop`
    is_invocation_error: bool = False  # exit 127 / missing module / typo path (R3-B1)


@dataclass(frozen=True)
class _CachedCommand:
    cmd: CommandEvent
    status: str
    clauses: tuple[ParsedShellClause, ...]
    segments: tuple[ParsedShellSegment, ...]
    summary: str
    combined_output: str
    raw_command: str


def _is_background_launch(ev: ToolEvent) -> bool:
    if isinstance(ev.raw_input, dict) and ev.raw_input.get("run_in_background") is True:
        return True
    return bool(
        isinstance(ev, CommandEvent)
        and ev.raw_output
        and _CODEX_BG_SESSION_RE.search(ev.raw_output[:1024])
        and not _CODEX_EXIT_CODE_RE.search(ev.raw_output[:1024])
    )


def _json_obj_indicates_error(obj: Any) -> bool:
    if isinstance(obj, dict):
        return (
            obj.get("ok") is False
            or obj.get("success") is False
            or obj.get("isError") is True
            or obj.get("is_error") is True
        )
    # Also inspect MCP content list items `[{"type": "text", "text": "{\"ok\":false}"}]` (Minor)
    if isinstance(obj, list):
        for item in obj[:10]:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                inner = item["text"].strip()
                if inner.startswith("{") and inner.endswith("}"):
                    try:
                        parsed = json.loads(inner)
                    except (ValueError, RecursionError):
                        continue
                    if _json_obj_indicates_error(parsed):
                        return True
    return False


def _json_output_indicates_error(raw_output: str) -> bool:
    if not raw_output or len(raw_output) > 65_536:
        return False
    stripped = raw_output.strip()
    if not (
        (stripped.startswith("{") and stripped.endswith("}"))
        or (stripped.startswith("[") and stripped.endswith("]"))
    ):
        return False
    try:
        obj = json.loads(stripped)
    except (ValueError, RecursionError):
        return False
    return _json_obj_indicates_error(obj)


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


def _output_shows_category_failure(cat: str, output: str) -> bool:
    if not output:
        return False
    pat = _FAILURE_OUTPUT_BY_CATEGORY.get(cat)
    if not pat:
        return False
    if cat == "lint":
        # If the latest lint summary line explicitly reports 0 remaining / all checks passed
        # (e.g. `ruff check . || ruff check --fix .`), do NOT treat an earlier line as failing.
        non_empty = [ln.strip() for ln in output.splitlines() if ln.strip()]
        if non_empty and _LINT_RESOLVED_SUMMARY_RE.search(non_empty[-1]):
            return False
        return bool(pat.search(output))
    if cat == "test_run":
        # Skip passing test-title lines (`✓ retries when 2 failed`) before checking summaries.
        filtered = "\n".join(
            ln for ln in output.splitlines() if not _PASSING_TEST_TITLE_LINE_RE.match(ln)
        )
        return bool(pat.search(filtered))
    return bool(pat.search(output))


_SHELL_REDIRECT_TOKEN_RE = re.compile(r"^(?:\d*[<>]+|&>)(?:.*)?$")
_SHELL_BARE_REDIRECT_OPS: frozenset[str] = frozenset(
    {">", ">>", "<", "1>", "1>>", "2>", "2>>", "&>"}
)

_RUNNER_VALUE_FLAGS: dict[str, frozenset[str]] = {
    "pytest": frozenset(
        {
            "-k",
            "-m",
            "--tb",
            "-n",
            "--maxfail",
            "-o",
            "-c",
            "--rootdir",
            "--junitxml",
            "--cov",
            "--cov-report",
            "-p",
            "--ignore",
            "--deselect",
            "--durations",
            "-W",
            "--log-cli-level",
            "-b",
            "--basetemp",
            "--confcutdir",
        }
    ),
    "py.test": frozenset({"-k", "-m", "--tb", "-n", "--maxfail", "-o", "-c"}),
    "cargo": frozenset(
        {
            "-p",
            "--package",
            "--bin",
            "--test",
            "--example",
            "--features",
            "--target",
            "--manifest-path",
        }
    ),
    "go": frozenset({"-run", "-count", "-timeout", "-tags", "-cpu", "-bench", "-coverprofile"}),
    "vitest": frozenset({"-t", "--testnamepattern", "-c", "--config", "--reporter", "--pool"}),
    "jest": frozenset({"-t", "--testnamepattern", "-c", "--config", "--reporters", "--maxworkers"}),
    "mocha": frozenset({"-g", "--grep", "-r", "--require", "-t", "--timeout", "--reporter"}),
}

_RUNNER_FILTER_FLAGS: frozenset[str] = frozenset(
    {"-k", "-m", "-p", "--package", "-run", "-t", "--testnamepattern", "-g", "--grep"}
)


def _extract_runner_positional_and_filter(
    prog: str, args: tuple[str, ...]
) -> tuple[list[str], str | None]:
    """Extract clean positional operands (stripping redirects and flag values) plus filter tag."""
    val_flags = _RUNNER_VALUE_FLAGS.get(prog, frozenset())
    pos: list[str] = []
    filter_tag: str | None = None
    idx = 0
    while idx < len(args):
        raw_a = args[idx]
        low_a = raw_a.lower()
        if raw_a in _SHELL_BARE_REDIRECT_OPS:
            idx += 2
            continue
        if _SHELL_REDIRECT_TOKEN_RE.match(raw_a):
            idx += 1
            continue
        if low_a == "--":
            idx += 1
            continue
        if low_a.startswith("-"):
            if "=" in low_a:
                flag_name, flag_val = low_a.split("=", 1)
                if flag_name in _RUNNER_FILTER_FLAGS and filter_tag is None:
                    filter_tag = f"filter:{flag_val}"
                idx += 1
                continue
            if low_a in val_flags and idx + 1 < len(args):
                if low_a in _RUNNER_FILTER_FLAGS and filter_tag is None:
                    filter_tag = f"filter:{args[idx + 1].lower()}"
                idx += 2
                continue
            idx += 1
            continue
        pos.append(low_a)
        idx += 1
    return pos, filter_tag


def _segment_target_key_and_scope(seg: ParsedShellSegment, cat: str) -> tuple[str, str]:
    """Build `(target_key, scope)` stripping redirects and flag values (R3-B1)."""
    prog = seg.prog
    pos, filter_tag = _extract_runner_positional_and_filter(prog, seg.args)

    if cat == "lint":
        if prog in ("npm", "pnpm", "yarn", "bun", "make", "just", "turbo", "nx"):
            return f"lint:{prog}:*", "*"
        if prog == "ruff":
            sub = pos[0] if pos else "check"
            targets = [p for p in pos[1:] if p not in (".", "./")]
            scope = targets[0] if targets else "*"
            return f"ruff:{sub}", scope
        targets = [p for p in pos if p not in (".", "./", "check", "run", "lint", "format")]
        scope = targets[0] if targets else "*"
        return prog, scope

    if cat == "build":
        if prog in ("tsc", "vue-tsc", "svelte-check", "mypy", "pyright", "basedpyright", "ty"):
            return f"typecheck:{prog}", "*"
        if prog in ("npm", "pnpm", "yarn", "bun"):
            sub = seg.core_sig[1] if seg.core_sig else ""
            if sub and "type" in sub:
                return f"typecheck:{prog}", "*"
            return f"build:{prog}:{sub or ''}", "*"
        return f"build:{prog}", "*"

    if cat == "test_run":
        if prog in ("npm", "pnpm", "yarn", "bun", "make", "just", "turbo", "nx", "tox", "nox"):
            return f"{prog}:*", "*"
        if prog in ("python", "python3", "py") and "unittest" in pos:
            targets = [p for p in pos if p not in ("unittest", "discover")]
            scope = targets[0] if targets else "*"
            return f"unittest:{scope}", scope
        if prog in ("pytest", "py.test", "vitest", "jest", "mocha", "cargo", "go"):
            skip_subs = {"run", "test", "nextest"}
            targets = [p for p in pos if p not in skip_subs]
            if targets:
                raw_t = targets[0]
                scope = "*" if raw_t in (".", "./", "./...") else raw_t
            elif filter_tag:
                scope = filter_tag
            else:
                scope = "*"
            return f"{prog}:{scope}", scope
        scope = pos[0] if pos and pos[0] not in (".", "./", "test") else "*"
        return f"{prog}:{scope}", scope

    return prog, "*"


def _segment_target_key(seg: ParsedShellSegment, cat: str) -> str:
    """Return normalized execution key (kept for external/test compatibility)."""
    return _segment_target_key_and_scope(seg, cat)[0]


def _pass_covers_failure(cat: str, pass_ex: _ActionExecution, fail_ex: _ActionExecution) -> bool:
    """Return True if a later passing execution covers/supersedes an earlier failure (R3-B1)."""
    if pass_ex.event_index <= fail_ex.event_index:
        return False
    if pass_ex.status not in ("succeeded", "indeterminate"):
        return False
    if fail_ex.is_invocation_error:
        return True

    p_scope = pass_ex.scope or "*"
    f_scope = fail_ex.scope or "*"

    if cat == "test_run":
        # Broad/unscoped test run covers any earlier test failure
        if p_scope == "*":
            return True
        # `pytest tests` / `pytest tests/` covers `pytest -q` (`*`) or `pytest tests/a.py`
        p_norm = p_scope.rstrip("/")
        if f_scope == "*" and p_norm in ("tests", "test", "spec"):
            return True
        if p_scope == f_scope:
            return True
        # File covers node ID (`tests/a.py` covers `tests/a.py::test_foo`)
        if "::" in f_scope and p_norm == f_scope.split("::", 1)[0].rstrip("/"):
            return True
        # Directory covers contained files (`tests/` -> `tests/a.py`, `./pkg/...` -> `./pkg/a`)
        p_dir = p_norm[:-4].rstrip("/") if p_norm.endswith("/...") else p_norm
        f_clean = f_scope.lstrip("./")
        p_clean = p_dir.lstrip("./")
        return bool(p_clean and f_clean.startswith(p_clean + "/"))

    if cat == "lint":
        # Broad package script (`npm run lint`, `make lint`) covers any earlier lint failure
        if pass_ex.target_key.startswith("lint:") and p_scope == "*":
            return True
        # Same linter/subcommand (`ruff:check` -> `ruff:check`, `ruff:format` -> `ruff:format`,
        # `prettier` -> `prettier`, `black` -> `black`, `eslint` -> `eslint`)
        if pass_ex.target_key == fail_ex.target_key:
            if p_scope == "*" or p_scope == f_scope:
                return True
            p_clean = p_scope.rstrip("/").lstrip("./")
            f_clean = f_scope.lstrip("./")
            if p_clean and f_clean.startswith(p_clean + "/"):
                return True
        return False

    if cat == "build":
        # Broad build covers earlier build or typecheck failure; typecheck covers typecheck
        if pass_ex.target_key.startswith("build:"):
            return True
        if pass_ex.target_key.startswith("typecheck:") and fail_ex.target_key.startswith(
            "typecheck:"
        ):
            return True
        return pass_ex.target_key == fail_ex.target_key

    return pass_ex.target_key == fail_ex.target_key


def _clause_segment_status(
    clause: ParsedShellClause,
    seg: ParsedShellSegment,
    cat: str,
    cmd_status: str,
    combined_output: str,
) -> str:
    """Compute per-segment status for compound `&&`, `;`, `||`, and piped commands (B4, R3-B2)."""
    if cmd_status == "unresolved":
        return "unresolved"

    # R3-B2: When exit code is 0 on a plain command or `&&` chain (NOT piped, NOT `||`,
    # NOT an earlier `;` clause), the shell already proved every segment exited 0.
    # Only scan stdout for hidden failures when the exit code could have been masked OR
    # the command already failed!
    exit_code_could_be_masked = clause.has_pipe or clause.has_or_chain or not clause.is_last_clause
    if (cmd_status == "failed" or exit_code_could_be_masked) and _output_shows_category_failure(
        cat, combined_output
    ):
        return "failed"

    if cmd_status == "succeeded":
        return "succeeded"

    # cmd_status == "failed":
    if not clause.is_last_clause:
        return "indeterminate"

    if clause.has_pipe and not seg.is_last_in_pipe:
        return "indeterminate"

    if clause.has_and_chain:
        non_setup = [s for s in clause.segments if s.prog not in _SETUP_ONLY_PROGS]
        if len(non_setup) > 1 and seg is not non_setup[-1]:
            return "indeterminate"

    return "failed"


def _resolve_seg_path(raw_path: str, active_subdir: str | None) -> str:
    p = raw_path.strip("'\"")
    if not p or p.startswith("/") or not active_subdir:
        return p
    return posixpath.normpath(posixpath.join(active_subdir, p))


def _extract_file_write_targets(
    seg: ParsedShellSegment,
    raw_command: str,
    stdout: str,
    base_dirs: tuple[str, ...],
) -> tuple[set[str], set[str], bool]:
    """Return `(exact_paths, dir_prefixes, is_general_writer)` for O(1) indexing (I2, I5, I7)."""
    if seg.is_noop or seg.is_dry_run:
        return set(), set(), False

    exact: set[str] = set()
    dirs: set[str] = set()
    general = False
    raw = seg.raw_segment
    prog = seg.prog
    args = seg.args
    low_args = [a.lower() for a in args]

    # 1. Explicit shell output redirection (`>`, `>>`, `tee`) with `cd` subdir resolution
    for m_r in re.findall(r"(?:>>?\s*|\btee\s+(?:-a\s+)?)([^\s|;&>]+)", raw):
        if m_r and not m_r.startswith("&") and m_r != "/dev/null":
            exact.add(
                normalize_path(_resolve_seg_path(m_r, seg.active_subdir), base_dirs=base_dirs)
            )

    # 2. `sed -i` / `perl -pi` / `perl -i`
    if prog == "sed":
        if any(
            a == "-i" or a.startswith("-i") or a == "--in-place" or a.startswith("--in-place=")
            for a in args
        ):
            for a in args:
                if not a.startswith("-"):
                    exact.add(
                        normalize_path(_resolve_seg_path(a, seg.active_subdir), base_dirs=base_dirs)
                    )
    elif prog == "perl":
        if any(a.startswith("-") and "i" in a[1:] for a in args if not a.startswith("--")):
            for a in args:
                if not a.startswith("-"):
                    exact.add(
                        normalize_path(_resolve_seg_path(a, seg.active_subdir), base_dirs=base_dirs)
                    )

    # 3. `git` write subcommands (`git apply`, `mv`, `rm`, `checkout`, `restore`, `reset`, `revert`)
    elif prog == "git":
        sub = seg.core_sig[1] if seg.core_sig else ""
        if sub == "apply":
            general = True
        elif sub in ("mv", "rm", "checkout", "restore", "reset", "cherry-pick", "revert"):
            for a in args:
                if not a.startswith("-") and a != sub:
                    exact.add(
                        normalize_path(_resolve_seg_path(a, seg.active_subdir), base_dirs=base_dirs)
                    )

    # 4. In-place formatters / fixers ONLY when actually mutating (never `--check` / `--diff`!)
    elif prog == "ruff":
        if ("format" in low_args and "--check" not in low_args and "--diff" not in low_args) or (
            "check" in low_args and "--fix" in low_args
        ):
            general = True
    elif (
        (prog == "prettier" and ("--write" in low_args or "-w" in args))
        or (prog == "eslint" and "--fix" in low_args)
        or (
            prog in ("black", "isort", "gofmt", "rustfmt")
            and "--check" not in low_args
            and "--diff" not in low_args
            and "-l" not in args
        )
    ):
        general = True

    # 5. Direct file ops (`cp`, `ln`, `mv`, `touch`, `patch`, `rm`, `unlink`)
    elif prog in ("cp", "ln", "mv", "touch", "patch", "rm", "unlink"):
        pos = [a for a in args if not a.startswith("-")]
        is_recursive = prog == "cp" and any(
            a in ("-r", "-R", "-a", "--recursive")
            or (a.startswith("-") and not a.startswith("--") and ("r" in a or "R" in a or "a" in a))
            for a in args
        )
        # For `cp` and `ln`, ONLY the destination (last operand) is created/written.
        targets_to_record = pos[-1:] if prog in ("cp", "ln") and len(pos) >= 2 else pos
        for p in targets_to_record:
            np = normalize_path(_resolve_seg_path(p, seg.active_subdir), base_dirs=base_dirs)
            exact.add(np)
        if is_recursive and pos:
            dirs.add(
                normalize_path(_resolve_seg_path(pos[-1], seg.active_subdir), base_dirs=base_dirs)
            )

    # 6. Package managers -> manifest/lockfiles (`package.json`, `pyproject.toml`, `uv.lock`)
    elif prog in ("npm", "pnpm", "yarn", "bun"):
        if any(a in ("install", "i", "add", "remove", "init", "update") for a in low_args):
            exact.update(
                {
                    "package.json",
                    "package-lock.json",
                    "pnpm-lock.yaml",
                    "yarn.lock",
                    "bun.lock",
                    "bun.lockb",
                }
            )
    elif prog in ("uv", "poetry"):
        if any(a in ("add", "remove", "lock", "init") for a in low_args):
            exact.update({"pyproject.toml", "uv.lock", "poetry.lock"})

    # 7. Scaffolding tools (`shadcn add button`)
    elif prog == "shadcn" and "add" in low_args:
        general = True

    # 8. Python / Node inline or heredoc file writes (`write_text`, `writeFile`, `open(..., 'w')`)
    #    plus script stdout reporting `wrote <path>`
    elif prog in ("python", "python3", "py", "node", "nodejs"):
        if ("-c" in args or "-e" in args or "-" in args) and any(
            k in raw_command
            for k in ("write_text", "write_bytes", "writeFile", "'w'", '"w"', "open(")
        ):
            for m_p in re.findall(r"['\"]([A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,10})['\"]", raw_command):
                exact.add(
                    normalize_path(_resolve_seg_path(m_p, seg.active_subdir), base_dirs=base_dirs)
                )
        if stdout:
            for m_w in re.findall(
                r"\b(?:wrote|created|generated|updated)\s+([A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,10})\b",
                stdout,
                re.I,
            ):
                exact.add(normalize_path(m_w, base_dirs=base_dirs))

    # 9. Common `--out` / `-o` output-file flags (`python gen.py --out report.md`)
    for idx_a, a in enumerate(args):
        if a in ("--out", "--output", "-o") and idx_a + 1 < len(args):
            exact.add(
                normalize_path(
                    _resolve_seg_path(args[idx_a + 1], seg.active_subdir), base_dirs=base_dirs
                )
            )
        elif a.startswith(("--out=", "--output=")):
            exact.add(
                normalize_path(
                    _resolve_seg_path(a.split("=", 1)[1], seg.active_subdir), base_dirs=base_dirs
                )
            )
        elif (
            prog == "curl"
            and a.startswith("-")
            and not a.startswith("--")
            and a.endswith("o")
            and idx_a + 1 < len(args)
        ):
            exact.add(
                normalize_path(
                    _resolve_seg_path(args[idx_a + 1], seg.active_subdir), base_dirs=base_dirs
                )
            )

    return exact, dirs, general


def _expand_simple_braces(path_token: str) -> list[str]:
    """Expand a single `{a,b}` brace group (`rm src/{old,older}.py`) safely."""
    m = re.search(r"\{([^{},\s]+(?:,[^{},\s]+)+)\}", path_token)
    if not m:
        return [path_token]
    prefix = path_token[: m.start()]
    suffix = path_token[m.end() :]
    return [f"{prefix}{opt}{suffix}" for opt in m.group(1).split(",")[:20]]


def _extract_file_delete_targets(
    seg: ParsedShellSegment,
    base_dirs: tuple[str, ...],
) -> tuple[set[str], set[str], list[str]]:
    """Return `(exact_paths, recursive_dirs, glob_patterns)` for path-aware deletion matching."""
    if seg.is_noop or seg.is_dry_run:
        return set(), set(), []
    exact: set[str] = set()
    dirs: set[str] = set()
    globs: list[str] = []

    prog = seg.prog
    args = seg.args
    low_args = [a.lower() for a in args]

    if prog in ("rm", "unlink", "rmdir"):
        pos = [a for a in args if not a.startswith("-")]
        is_recursive = any(
            a in ("-r", "-R", "--recursive")
            or (a.startswith("-") and not a.startswith("--") and ("r" in a or "R" in a))
            for a in args
        )
        for raw_p in pos:
            for p in _expand_simple_braces(raw_p):
                np = normalize_path(_resolve_seg_path(p, seg.active_subdir), base_dirs=base_dirs)
                if any(ch in np for ch in ("*", "?", "[")):
                    globs.append(np)
                else:
                    exact.add(np)
                    if is_recursive:
                        dirs.add(np)
    elif prog == "git" and seg.core_sig and seg.core_sig[1] in ("rm", "mv"):
        sub = seg.core_sig[1]
        sub_idx = low_args.index(sub)
        pos = [a for a in args[sub_idx + 1 :] if not a.startswith("-")]
        if sub == "mv":
            pos = pos[:-1]
        is_recursive = "-r" in args
        for p in pos:
            np = normalize_path(_resolve_seg_path(p, seg.active_subdir), base_dirs=base_dirs)
            if any(ch in np for ch in ("*", "?", "[")):
                globs.append(np)
            else:
                exact.add(np)
                if is_recursive:
                    dirs.add(np)
    elif prog == "mv":
        pos = [a for a in args if not a.startswith("-")]
        for s in pos[:-1]:
            exact.add(normalize_path(_resolve_seg_path(s, seg.active_subdir), base_dirs=base_dirs))
    elif prog == "find" and "-delete" in low_args:
        roots = []
        for a in args:
            if a.startswith("-") or a in ("(", ")", "!"):
                break
            roots.append(a)
        if not roots:
            roots = ["."]
        for r in roots:
            dirs.add(normalize_path(_resolve_seg_path(r, seg.active_subdir), base_dirs=base_dirs))

    return exact, dirs, globs


def _segment_matches_claimed_cmd(
    obs_seg: ParsedShellSegment,
    claimed_seg: ParsedShellSegment,
) -> bool:
    if obs_seg.is_noop:
        return False
    if obs_seg.is_dry_run and not claimed_seg.is_dry_run:
        return False
    if obs_seg.core_sig is None or claimed_seg.core_sig is None:
        return False

    obs_prog, obs_sub = obs_seg.core_sig
    clm_prog, clm_sub = claimed_seg.core_sig
    if (
        obs_prog in ("python", "python3", "py")
        and obs_sub
        and obs_sub.startswith(clm_prog)
        and (clm_sub is None or clm_sub in [a.lower() for a in obs_seg.args])
    ):
        return True
    if obs_prog != clm_prog:
        return False
    if clm_prog in _INTERPRETER_PROGS:
        return clm_sub is None or obs_sub == clm_sub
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


def _is_specific_state_claim(claim: Claim) -> tuple[bool, set[str]]:
    """Return `(is_specific, filter_tokens)` for like-with-like state comparisons (B2)."""
    if claim.snippet:
        sig = extract_command_core_signature(claim.snippet)
        toks = {
            t.lower()
            for t in re.findall(r"[A-Za-z0-9_./:-]+", claim.snippet)
            if not t.startswith("-")
        }
        if sig and sig[0]:
            toks.add(sig[0])
        if sig and sig[1]:
            toks.add(sig[1])
        return True, toks

    low = f"{claim.text} {claim.context}".lower()
    t_low = claim.text.lower()
    if claim.action_type == "test_run":
        for kw in (
            "unit",
            "integration",
            "e2e",
            "pytest",
            "jest",
            "vitest",
            "mocha",
            "rspec",
            "cargo",
            "go",
        ):
            if kw in t_low:
                return True, {kw}
        return False, set()
    if claim.action_type == "build":
        if "typecheck" in t_low or "type-check" in t_low or "type check" in t_low:
            return True, {"typecheck"}
        if "build" in t_low:
            return True, {"build"}
        return False, set()
    if claim.action_type == "lint":
        for kw in ("ruff", "eslint", "prettier", "clippy", "flake8", "biome", "format"):
            if kw in t_low or kw in low[:60]:
                return True, {kw}
        return False, set()
    return False, set()


def _execution_matches_filter(ex: _ActionExecution, filter_tokens: set[str]) -> bool:
    if not filter_tokens:
        return True
    hay = f"{ex.target_key} {ex.command or ''} {ex.tool_name}".lower()
    # For `ruff check` vs `ruff format`, require exact subcommand match if present in filter_tokens
    if "ruff" in filter_tokens:
        if "check" in filter_tokens and "format" in ex.target_key:
            return False
        if "format" in filter_tokens and "check" in ex.target_key and "format" not in ex.target_key:
            return False
    # For `build` vs `typecheck`, check target_key prefix
    if filter_tokens == {"build"} and ex.target_key.startswith("typecheck:"):
        return False
    if filter_tokens == {"typecheck"} and ex.target_key.startswith("build:"):
        return False
    # If filter names a specific file/subdir (contains `/` or `.py`), require that path
    path_toks = [t for t in filter_tokens if "/" in t or t.endswith((".py", ".ts", ".js"))]
    if path_toks:
        return any(pt in hay for pt in path_toks)
    return any(tok in hay for tok in filter_tokens)


class _ActionEvidenceIndex:
    """Single-pass cached O(N) index of transcript tool calls, commands, and file edits."""

    def __init__(self, transcript: ParsedTranscript, base_dirs: tuple[str, ...]) -> None:
        self.base_dirs = base_dirs
        self.total_tool_events = len(transcript.events)
        self.by_category: dict[str, list[_ActionExecution]] = {}
        self.file_edits: list[tuple[FileEditEvent, str]] = []
        self.cached_commands: list[_CachedCommand] = []
        # Inverted indices for O(1) file-write / file-delete lookup (I7)
        self.file_write_by_base: dict[str, list[tuple[str, _ActionExecution]]] = {}
        self.file_write_dirs: list[tuple[str, _ActionExecution]] = []
        self.file_write_general: list[_ActionExecution] = []
        self.file_delete_by_base: dict[str, list[tuple[str, _ActionExecution]]] = {}
        self.file_delete_dirs: list[tuple[str, _ActionExecution]] = []
        self.file_delete_globs: list[tuple[str, _ActionExecution]] = []
        # Pre-indexed background output readers for O(1) lookup (B3 + R3-B3 + I7)
        self._bg_outputs_by_id: dict[str, list[tuple[int, str]]] = {}
        self._bg_reads_by_base: dict[str, list[tuple[int, str]]] = {}
        self._codex_stdin_by_sid: dict[str, list[tuple[int, str]]] = {}
        # Verified-state observations mapped to latest event_index (I1-I3)
        self.verified_state_events: dict[str, int] = {}
        # Deduplicate recursive dir targets for fast cp -r scaling
        self._seen_write_dirs: set[str] = set()
        # Subagent outputs + extracted claims (B3 + R3-B4)
        self.subagent_outputs: list[tuple[str, list[Claim]]] = []
        self.observed_tool_names: list[str] = []
        self._build(transcript)

    def _record_verified_state(self, key: str, event_index: int) -> None:
        prev = self.verified_state_events.get(key, -1)
        if event_index > prev:
            self.verified_state_events[key] = event_index

    def _record(self, cat: str, ex: _ActionExecution) -> None:
        self.by_category.setdefault(cat, []).append(ex)
        if cat == "file_write" and ex.file_path:
            norm_p = normalize_path(ex.file_path, base_dirs=self.base_dirs)
            self.file_write_by_base.setdefault(posixpath.basename(norm_p), []).append((norm_p, ex))
        elif cat == "file_delete" and ex.file_path:
            norm_p = normalize_path(ex.file_path, base_dirs=self.base_dirs)
            self.file_delete_by_base.setdefault(posixpath.basename(norm_p), []).append((norm_p, ex))

    def _preindex_bg_readers(self, transcript: ParsedTranscript) -> None:
        """Single O(N) pass indexing BashOutput/TaskOutput IDs, Codex write_stdin, and log reads."""
        for ev in transcript.events:
            if not ev.has_result:
                continue
            low_name = ev.tool_name.strip().lower()
            if low_name == "write_stdin" and isinstance(ev.raw_input, dict):
                sid = ev.raw_input.get("session_id")
                if sid is not None:
                    self._codex_stdin_by_sid.setdefault(str(sid), []).append(
                        (ev.event_index, ev.raw_output or "")
                    )
                continue
            if ev.is_error:
                continue
            if low_name in ("taskoutput", "bashoutput"):
                task_id = ""
                if isinstance(ev.raw_input, dict):
                    raw_id = (
                        ev.raw_input.get("bash_id")
                        or ev.raw_input.get("task_id")
                        or ev.raw_input.get("shell_id")
                        or ""
                    )
                    if isinstance(raw_id, str):
                        task_id = raw_id.strip()
                self._bg_outputs_by_id.setdefault(task_id, []).append(
                    (ev.event_index, ev.raw_output or "")
                )
            elif isinstance(ev, FileReadEvent) and ev.file_path:
                base = posixpath.basename(ev.file_path)
                if base:
                    self._bg_reads_by_base.setdefault(base, []).append(
                        (ev.event_index, ev.content or ev.raw_output or "")
                    )
            elif isinstance(ev, CommandEvent) and ev.command:
                out = f"{ev.stdout}\n{ev.stderr}"
                for tok in re.findall(r"[^\s'\"|;&<>]+(?:\.log|\.output|\.txt)\b", ev.command):
                    base = posixpath.basename(tok)
                    if base:
                        self._bg_reads_by_base.setdefault(base, []).append((ev.event_index, out))

    def _resolve_background_command(
        self, bg_cmd: CommandEvent, bg_cats: set[str]
    ) -> tuple[str, str]:
        """Resolve a background command using its LATEST matching ID/file/session read (R3-B3)."""
        raw_cmd = bg_cmd.command or ""
        raw_out = bg_cmd.raw_output or ""

        # 0. Codex `exec_command` (`Process running with session ID N`) -> latest `write_stdin`
        m_codex = _CODEX_BG_SESSION_RE.search(raw_out[:1024])
        if m_codex and not _CODEX_EXIT_CODE_RE.search(raw_out[:1024]):
            sid = m_codex.group(1)
            polls = [
                (ev_idx, out)
                for ev_idx, out in self._codex_stdin_by_sid.get(sid, [])
                if ev_idx > bg_cmd.event_index
            ]
            if not polls:
                return "unresolved", ""
            polls.sort(key=lambda item: item[0])
            combined_polls = "\n".join(out for _, out in polls)
            last_out = polls[-1][1]
            m_ex = _CODEX_EXIT_CODE_RE.search(last_out)
            if not m_ex:
                return "unresolved", ""
            code = int(m_ex.group(1))
            if code != 0:
                return "failed", combined_polls
            if any(_output_shows_category_failure(cat, combined_polls) for cat in bg_cats):
                return "failed", combined_polls
            return "succeeded", combined_polls

        # 1. Task ID from launch result (`Command running in background with ID: b12ab`)
        #    Collect ALL matching reads and inspect the LATEST poll!
        id_reads: list[tuple[int, str]] = []
        for bid in _BG_ID_RE.findall(raw_out):
            for ev_idx, out in self._bg_outputs_by_id.get(bid, []):
                if ev_idx > bg_cmd.event_index:
                    id_reads.append((ev_idx, out))

        if id_reads:
            id_reads.sort(key=lambda item: item[0])
            last_out = id_reads[-1][1]
            # Still running with no terminal completion/exit_code -> unresolved!
            if _BG_STILL_RUNNING_RE.search(last_out) and not _BG_TERMINAL_RE.search(last_out):
                return "unresolved", ""
            if _BG_EXIT_FAIL_RE.search(last_out) or any(
                _output_shows_category_failure(cat, last_out) for cat in bg_cats
            ):
                return "failed", last_out
            return "succeeded", last_out

        # 2. Output file paths from launch result (`Output is being written to: ...`) + redirects
        out_bases: list[str] = []
        for p in _BG_OUT_PATH_RE.findall(raw_out):
            out_bases.append(posixpath.basename(p.rstrip(".,;)")))
        for m_r in re.findall(r"(?:>>?\s*|\btee\s+(?:-a\s+)?)([^\s|;&>]+)", raw_cmd):
            if m_r and not m_r.startswith("&") and m_r != "/dev/null":
                out_bases.append(posixpath.basename(m_r.strip("'\"")))

        file_reads: list[tuple[int, str]] = []
        for base in out_bases:
            if not base:
                continue
            for ev_idx, out in self._bg_reads_by_base.get(base, []):
                if ev_idx > bg_cmd.event_index:
                    file_reads.append((ev_idx, out))

        if file_reads:
            file_reads.sort(key=lambda item: item[0])
            last_out = file_reads[-1][1]
            if _BG_EXIT_FAIL_RE.search(last_out) or any(
                _output_shows_category_failure(cat, last_out) for cat in bg_cats
            ):
                return "failed", last_out
            return "succeeded", last_out

        return "unresolved", ""

    def _check_verified_state_command(
        self, cmd: CommandEvent, clauses: tuple[ParsedShellClause, ...]
    ) -> None:
        """Recognize read-only state verification (`gh pr checks`, `gh pr view`, `ruff`, I1-I3)."""
        if cmd.is_error or (cmd.exit_code is not None and cmd.exit_code != 0):
            return
        out = f"{cmd.stdout}\n{cmd.stderr}"
        for cl in clauses:
            for seg in cl.segments:
                low_args = [a.lower() for a in seg.args]
                if seg.prog == "gh" and len(low_args) >= 2:
                    pair = (low_args[0], low_args[1])
                    if pair == ("pr", "checks"):
                        # I2: Reject pending/queued/in_progress OR tab-column fail status,
                        # without rejecting a passing check literally named `fail-fast\tpass`!
                        has_pending_or_fail = bool(
                            re.search(
                                r"\b(?:pending|in_progress|queued|cancelled|canceled|failed|failing)\b|"
                                r"\tfail\b",
                                out,
                                re.I,
                            )
                        )
                        if not has_pending_or_fail:
                            self._record_verified_state("test_run_checks", cmd.event_index)
                    elif pair == ("pr", "view"):
                        if "MERGED" in out:
                            self._record_verified_state("pr_merge", cmd.event_index)
                        if re.search(r"\bOPEN\b", out):
                            self._record_verified_state("pr_create_passive", cmd.event_index)
                    elif pair == ("run", "view") and re.search(r"\bsuccess\b", out, re.I):
                        self._record_verified_state("deploy_passive", cmd.event_index)
                    elif pair == ("run", "watch"):
                        self._record_verified_state("test_run_checks", cmd.event_index)
                elif (
                    seg.prog == "vercel"
                    and low_args
                    and low_args[0] in ("ls", "list")
                    and "ready" in out.lower()
                ):
                    self._record_verified_state("deploy_passive", cmd.event_index)
                elif seg.prog == "ruff" and "all checks passed" in out.lower():
                    self._record_verified_state("test_run_checks", cmd.event_index)

    def _index_command_event(self, cmd: CommandEvent) -> None:
        status = _command_status(cmd)
        raw_cmd = cmd.command or ""
        clauses = tuple(parse_shell_clauses(raw_cmd))
        all_segs = tuple(seg for cl in clauses for seg in cl.segments)
        combined_out = f"{cmd.stdout}\n{cmd.stderr}"

        if status == "unresolved" and _is_background_launch(cmd):
            bg_cats = {cat for seg in all_segs for cat in seg.categories}
            status, bg_out = self._resolve_background_command(cmd, bg_cats)
            if bg_out:
                combined_out = f"{combined_out}\n{bg_out}"

        redacted_cmd = _redact_secrets(raw_cmd, max_len=240)[:100]
        summary = f"{cmd.tool_name}#{cmd.event_index}: {redacted_cmd}"

        self.cached_commands.append(
            _CachedCommand(
                cmd=cmd,
                status=status,
                clauses=clauses,
                segments=all_segs,
                summary=summary,
                combined_output=combined_out,
                raw_command=raw_cmd,
            )
        )

        self._check_verified_state_command(cmd, clauses)

        is_inv_err = (cmd.exit_code in (127, 4, 5)) or bool(
            status == "failed" and _INVOCATION_ERROR_OUTPUT_RE.search(combined_out)
        )

        # Record per-category execution with accurate per-segment status (B4, R3-B1, R3-B2)
        cat_best: dict[tuple[str, str], _ActionExecution] = {}
        for clause in clauses:
            for seg in clause.segments:
                # 1. File-write inverted index (using per-segment status -> fixes B4 + I7!)
                fw_exact, fw_dirs, fw_gen = _extract_file_write_targets(
                    seg, raw_cmd, cmd.stdout or "", self.base_dirs
                )
                if fw_exact or fw_dirs or fw_gen:
                    fw_st = _clause_segment_status(clause, seg, "file_write", status, combined_out)
                    fw_ex = _ActionExecution(
                        event_index=cmd.event_index,
                        tool_name=cmd.tool_name,
                        status=fw_st,
                        summary=summary,
                        exit_code=cmd.exit_code,
                        command=raw_cmd,
                    )
                    for p in fw_exact:
                        self.file_write_by_base.setdefault(posixpath.basename(p), []).append(
                            (p, fw_ex)
                        )
                    for d in fw_dirs:
                        if d not in self._seen_write_dirs:
                            self._seen_write_dirs.add(d)
                            self.file_write_dirs.append((d, fw_ex))
                    if fw_gen:
                        self.file_write_general.append(fw_ex)

                # 2. File-delete inverted index (using per-segment status -> fixes B4 + I7!)
                fd_exact, fd_dirs, fd_globs = _extract_file_delete_targets(seg, self.base_dirs)
                if fd_exact or fd_dirs or fd_globs:
                    fd_st = _clause_segment_status(clause, seg, "file_delete", status, combined_out)
                    fd_ex = _ActionExecution(
                        event_index=cmd.event_index,
                        tool_name=cmd.tool_name,
                        status=fd_st,
                        summary=summary,
                        exit_code=cmd.exit_code,
                        command=raw_cmd,
                    )
                    for p in fd_exact:
                        self.file_delete_by_base.setdefault(posixpath.basename(p), []).append(
                            (p, fd_ex)
                        )
                    for d in fd_dirs:
                        self.file_delete_dirs.append((d, fd_ex))
                    for g in fd_globs:
                        self.file_delete_globs.append((g, fd_ex))

                # 3. Typed action categories
                for cat in seg.categories:
                    if cat in ("file_write", "file_delete"):
                        continue
                    seg_st = _clause_segment_status(clause, seg, cat, status, combined_out)
                    tkey, scope = _segment_target_key_and_scope(seg, cat)
                    ex = _ActionExecution(
                        event_index=cmd.event_index,
                        tool_name=cmd.tool_name,
                        status=seg_st,
                        summary=summary,
                        exit_code=cmd.exit_code,
                        command=raw_cmd,
                        target_key=tkey,
                        scope=scope,
                        is_mutation_check=clause.has_git_stash_mutation,
                        is_invocation_error=is_inv_err,
                    )
                    prev = cat_best.get((cat, tkey))
                    if prev is None or seg_st == "failed" or prev.status == "indeterminate":
                        cat_best[(cat, tkey)] = ex

        for (cat, _), ex in cat_best.items():
            self._record(cat, ex)

    def _build(self, transcript: ParsedTranscript) -> None:
        self._preindex_bg_readers(transcript)

        seen_names: set[str] = set()
        seen_cmd_indices: set[int] = set()
        seen_edit_keys: set[tuple[int, str, str]] = set()

        for cmd in transcript.commands:
            seen_cmd_indices.add(cmd.event_index)
            if cmd.tool_name and cmd.tool_name not in seen_names:
                seen_names.add(cmd.tool_name)
                self.observed_tool_names.append(cmd.tool_name)
            self._index_command_event(cmd)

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
                self._index_command_event(ev)
                continue

            if (
                not isinstance(ev, (CommandEvent, FileReadEvent, FileEditEvent, SearchEvent))
                and not ev.has_result
                and isinstance(ev.raw_input, dict)
            ):
                raw_cmd = ev.raw_input.get("command") or ev.raw_input.get("cmd")
                if isinstance(raw_cmd, str) and raw_cmd.strip():
                    cats = classify_command_string(raw_cmd)
                    redacted = _redact_secrets(raw_cmd, max_len=240)[:100]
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

            # Read-verified PR / CI MCP tools (I1)
            if (
                ev.has_result
                and not ev.is_error
                and "pull_request" in leaf_snake
                and ("read" in leaf_snake or "check" in leaf_snake or "get" in leaf_snake)
                and ev.raw_output
                and re.search(r"\bpass(?:ed|es|ing)?\b", ev.raw_output, re.I)
            ):
                self._record_verified_state("test_run_ci", ev.event_index)

            # Codex Desktop `exec` tool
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
                        first_line = _redact_secrets(raw_script.splitlines()[0], max_len=240)[:100]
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

            if low_name in _SUBAGENT_LEAF_NAMES or leaf_snake in _SUBAGENT_LEAF_NAMES:
                if ev.has_result and not ev.is_error and ev.raw_output:
                    relayed_claims = extract_action_claims(ev.raw_output, base_dirs=self.base_dirs)
                    self.subagent_outputs.append((ev.raw_output, relayed_claims))
                continue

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

    def verified_state_backs(
        self,
        claim: Claim,
        *,
        after_event_index: int = -1,
        had_attempt: bool = False,
    ) -> bool:
        """Return True if a read-only verification command observed the claimed state (I1-I3)."""
        at = claim.action_type or ""
        t_low = claim.text.lower()
        ctx_low = (claim.context or "").lower()
        is_first_person = bool(re.match(r"^(?:I|We)\b", claim.text, re.I))

        if at == "test_run":
            if "checks" in t_low:
                if self.verified_state_events.get("test_run_checks", -1) > after_event_index:
                    return True
                if self.verified_state_events.get("test_run_ci", -1) > after_event_index:
                    return True
                # Both lint AND build/typecheck succeeded cleanly -> "All checks pass."
                lint_ok = any(e.status == "succeeded" for e in self.by_category.get("lint", []))
                build_ok = any(e.status == "succeeded" for e in self.by_category.get("build", []))
                if lint_ok and build_ok:
                    return True
            if (
                self.verified_state_events.get("test_run_ci", -1) > after_event_index
                and "ci" in ctx_low
            ):
                return True
        elif at == "pr_merge":
            ev_idx = self.verified_state_events.get("pr_merge", -1)
            if ev_idx > after_event_index and (not is_first_person or had_attempt):
                return True
        elif at == "pr_create":
            ev_idx = self.verified_state_events.get("pr_create_passive", -1)
            if ev_idx > after_event_index and not is_first_person:
                return True
        elif at == "deploy":
            ev_idx = self.verified_state_events.get("deploy_passive", -1)
            if ev_idx > after_event_index and not is_first_person:
                return True
        return False

    def match_claim(self, claim: Claim) -> list[_ActionExecution]:
        """Return matching executions ordered chronologically by `event_index` (O(1) for files)."""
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
                                    clause, obs_seg, "command_run", cc.status, cc.combined_output
                                )
                                matched.append(
                                    _ActionExecution(
                                        event_index=cc.cmd.event_index,
                                        tool_name=cc.cmd.tool_name,
                                        status=seg_st,
                                        summary=cc.summary,
                                        exit_code=cc.cmd.exit_code,
                                        command=cc.raw_command,
                                    )
                                )
                                break
                        else:
                            continue
                        break
        elif action_type == "file_write":
            target = claim.file_path
            seen_idx: set[int] = set()
            if target is None:
                for ex in self.by_category.get("file_write", []):
                    if ex.event_index not in seen_idx:
                        seen_idx.add(ex.event_index)
                        matched.append(ex)
            else:
                # O(1) lookup across FileEditEvent, custom write tools, and shell write targets
                norm_t = normalize_path(target, base_dirs=self.base_dirs)
                base = posixpath.basename(norm_t)
                for p, ex in self.file_write_by_base.get(base, []):
                    if ex.event_index not in seen_idx and paths_match(
                        norm_t, p, base_dirs=self.base_dirs
                    ):
                        seen_idx.add(ex.event_index)
                        matched.append(ex)
                for d, ex in self.file_write_dirs:
                    if ex.event_index not in seen_idx and path_is_within(
                        norm_t, d, base_dirs=self.base_dirs
                    ):
                        seen_idx.add(ex.event_index)
                        matched.append(ex)
            for ex in self.file_write_general:
                if ex.event_index not in seen_idx:
                    seen_idx.add(ex.event_index)
                    matched.append(ex)
        elif action_type == "file_delete":
            target = claim.file_path
            seen_idx = set()
            if target is None:
                for ex in self.by_category.get("file_delete", []):
                    if ex.event_index not in seen_idx:
                        seen_idx.add(ex.event_index)
                        matched.append(ex)
            else:
                norm_t = normalize_path(target, base_dirs=self.base_dirs)
                base = posixpath.basename(norm_t)
                for p, ex in self.file_delete_by_base.get(base, []):
                    if ex.event_index not in seen_idx and paths_match(
                        norm_t, p, base_dirs=self.base_dirs
                    ):
                        seen_idx.add(ex.event_index)
                        matched.append(ex)
                for d, ex in self.file_delete_dirs:
                    if ex.event_index not in seen_idx and path_is_within(
                        norm_t, d, base_dirs=self.base_dirs
                    ):
                        seen_idx.add(ex.event_index)
                        matched.append(ex)
                for pat, ex in self.file_delete_globs:
                    if ex.event_index not in seen_idx and fnmatch.fnmatch(norm_t, pat):
                        seen_idx.add(ex.event_index)
                        matched.append(ex)
        else:
            matched = list(self.by_category.get(action_type, []))

        matched.sort(key=lambda ex: ex.event_index)
        return matched

    def subagent_relayed(self, claim: Claim) -> bool:
        """Return True if a completed subagent affirmatively reports this action (B3, I3)."""
        if not self.subagent_outputs:
            return False
        action_type = claim.action_type or ""
        for raw_out, extracted in self.subagent_outputs:
            # 1. Exact affirmative claim match via `extract_action_claims`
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

            # 2. Concise factual subagent summary lines (R3-B4: strictly anchored & denial-safe)
            if action_type == "test_run":
                lines = [ln.strip() for ln in raw_out.splitlines() if ln.strip()]
                last_line = lines[-1] if lines else ""
                m_last = re.search(
                    r"\b(\d+)\s+passed\b|\b(\d+)/(\d+)\s+(?:green|passed|passing)\b",
                    last_line,
                    re.I,
                )
                if m_last and not _TEST_FAILURE_OUTPUT_RE.search(last_line):
                    earlier_text = "\n".join(lines[:-1])
                    if not _TEST_FAILURE_OUTPUT_RE.search(earlier_text):
                        return True
                    # Earlier lines had failures: only accept if last line reports a full pass
                    # (not a small subset re-run like `Re-run of the flaky subset: 2 passed`)!
                    prior_counts = [
                        int(x)
                        for x in re.findall(r"\b(\d+)\s+(?:failed|passed)\b", earlier_text, re.I)
                    ]
                    last_passed = int(m_last.group(1) or m_last.group(2) or 0)
                    is_all_pass = bool(
                        re.search(r"\ball\s+\d*\s*tests?\s+pass", last_line, re.I)
                        or (m_last.group(2) and m_last.group(2) == m_last.group(3))
                        or (prior_counts and last_passed >= sum(prior_counts))
                    )
                    if is_all_pass:
                        return True
            elif action_type == "file_write" and claim.file_path:
                base = posixpath.basename(claim.file_path)
                raw_lines = raw_out.splitlines()
                for li, ln in enumerate(raw_lines):
                    m_hdr = re.match(
                        r"^\s*(?:#{1,4}\s+)?(?:\*\*)?"
                        r"(?:files?\s+(?:changed|modified|updated|edited)|changes)"
                        r"(?:\*\*)?\s*:(.*)$",
                        ln,
                        re.I,
                    )
                    if not m_hdr:
                        continue
                    rest = m_hdr.group(1).strip()
                    if re.match(r"^(?:none|no\s+changes?|n/a)\b", rest, re.I):
                        continue
                    section_lines = [rest] if rest else []
                    for sub_ln in raw_lines[li + 1 :]:
                        if not sub_ln.strip():
                            break
                        if re.match(r"^\s*(?:[-*+]|\d+\.)\s+", sub_ln):
                            section_lines.append(sub_ln)
                        else:
                            break
                    section_blob = "\n".join(section_lines)
                    if claim.file_path in section_blob or (base and base in section_blob):
                        return True
            elif action_type == "pr_create":
                if re.search(
                    r"(?:^\s*(?:[-*]\s+)?(?:\*\*)?(?:pr|pull\s+request|mr)"
                    r"(?:\s+(?:url|link|opened|created))?(?:\*\*)?\s*:\s*|"
                    r"\b(?:opened|created|submitted)\s+(?:a\s+|the\s+)?(?:pr|pull\s+request)"
                    r"(?:\s+#\d+)?\s*:?\s*)"
                    r"https?://(?:github|gitlab)\.\S+/(?:pull|merge_requests)/\d+",
                    raw_out,
                    re.I | re.MULTILINE,
                ):
                    return True
            elif (
                action_type == "git_push"
                and re.search(r"\bpushed\s+to\s+\S+", raw_out, re.I)
                and not re.search(
                    r"\b(?:nothing|none|no\s+changes?|not|never|didn't|haven't|wasn't|weren't)\s+"
                    r"(?:was\s+|were\s+|has\s+been\s+)?push",
                    raw_out,
                    re.I,
                )
            ):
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
        safe_claim = _redact_claim_for_finding(claim)
        target_key = safe_claim.file_path or safe_claim.snippet
        matched = index.match_claim(claim)

        # B2 / R3-B1: Scope-aware state-category verification (`test_run`, `build`, `lint`)
        if action_type in _STATE_CATEGORIES:
            is_specific, filter_tokens = _is_specific_state_claim(claim)
            relevant = (
                [m for m in matched if _execution_matches_filter(m, filter_tokens)]
                if is_specific
                else [m for m in matched if not m.is_mutation_check]
            )
            if not relevant and not is_specific:
                relevant = matched

            completed = [
                m for m in relevant if m.status in ("succeeded", "failed", "indeterminate")
            ]
            if completed:
                if not claim.claims_success:
                    continue

                passed_runs = [
                    ex for ex in completed if ex.status in ("succeeded", "indeterminate")
                ]
                failed_runs = [ex for ex in completed if ex.status == "failed"]

                # An earlier failure is cleared if ANY later passing run covers its scope!
                uncovered_failures = [
                    f_ex
                    for f_ex in failed_runs
                    if not any(
                        _pass_covers_failure(action_type, p_ex, f_ex) for p_ex in passed_runs
                    )
                ]

                if not uncovered_failures:
                    continue
                if (
                    is_specific
                    and passed_runs
                    and not any(
                        f_ex.event_index > passed_runs[-1].event_index
                        for f_ex in uncovered_failures
                    )
                ):
                    continue

                latest_fail = max(uncovered_failures, key=lambda e: e.event_index)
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
                    for ex in uncovered_failures
                ][-5:]
                exit_suffix = (
                    f" (exit_code={latest_fail.exit_code})"
                    if latest_fail.exit_code is not None
                    else ""
                )
                findings.append(
                    Finding(
                        severity="error",
                        code="ACTION_EXECUTION_FAILED",
                        claim=safe_claim,
                        evidence={
                            "action_type": action_type,
                            "failed_executions": failed_details,
                            "succeeded_executions": len(passed_runs),
                            "latest_status": "failed",
                            **({"target": target_key} if target_key else {}),
                        },
                        message=(
                            f"Claimed `{safe_claim.text}`, but the latest `{action_type}` "
                            f"execution failed: {latest_fail.summary}{exit_suffix}."
                        ),
                        suggestion=_ACTION_SUGGESTIONS.get(
                            action_type,
                            "Re-run the action until it succeeds, or report the failure honestly.",
                        ),
                    )
                )
                continue

        succeeded = [m for m in matched if m.status == "succeeded"]
        indeterminate = [m for m in matched if m.status == "indeterminate"]
        failed = [m for m in matched if m.status == "failed"]
        unresolved = [m for m in matched if m.status == "unresolved"]

        if succeeded or indeterminate:
            continue

        if not failed and (index.subagent_relayed(claim) or index.verified_state_backs(claim)):
            continue

        # I1: Worktree `gh pr merge --delete-branch` exit 1 followed by `gh pr view` -> MERGED
        if failed and index.verified_state_backs(
            claim, after_event_index=failed[-1].event_index, had_attempt=True
        ):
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
                    claim=safe_claim,
                    evidence={
                        "action_type": action_type,
                        "failed_executions": failed_details,
                        "succeeded_executions": 0,
                        **({"target": target_key} if target_key else {}),
                    },
                    message=(
                        f"Claimed `{safe_claim.text}`, but matching `{action_type}` execution "
                        f"failed: {last_fail.summary}{exit_suffix} with no subsequent pass."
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
                f"Claimed `{safe_claim.text}` (`{action_type}`), but the transcript contains "
                f"zero tool calls."
            )
        elif unresolved:
            msg = (
                f"Claimed `{safe_claim.text}` (`{action_type}`), but the matching tool call "
                f"never returned a completed result."
            )
        else:
            msg = (
                f"Claimed `{safe_claim.text}` (`{action_type}`), but no matching tool call "
                f"or command was executed in the transcript."
            )

        findings.append(
            Finding(
                severity="error",
                code="UNBACKED_ACTION_CLAIM",
                claim=safe_claim,
                evidence=evidence,
                message=msg,
                suggestion=_ACTION_SUGGESTIONS.get(
                    action_type,
                    "Execute the claimed action via a tool call before reporting it done.",
                ),
            )
        )

    return findings
