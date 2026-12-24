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
        "tasknotification",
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
            r'(?i)(["\']?authorization["\']?\s*:\s*(?:(?:bearer|basic|token|digest|apikey|key)\s+)?)'
            r'(?:"[^"\r\n]{1,200}"?|\'[^\'\r\n]{1,200}\'?|[^\'\"\r\n]{1,200})'
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r'(?i)(\bresponse\s*=\s*)(?:"[^"\r\n]{1,200}"?|\'[^\'\r\n]{1,200}\'?|[^\s,;]+)'),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)((?:x-api-key|cookie)\s*:\s*)[^'\"\r\n]{1,200}"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)(\bcurl\b[^\n;]{0,80}(?:-b\s+|--cookie(?:=|\s+)))"
            r"(?:'[^'\n]{1,200}'?|\"[^\"\n]{1,200}\"?|[^\s'\"&;,]+)"
        ),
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
        re.compile(
            r"(?i)(\b(?:sshpass|docker\s+login)\b[^\n;]{0,60}-p\s*)(?!-)"
            r"(?:'[^'\n]{1,120}'?|\"[^\"\n]{1,120}\"?|[^\s'\"&;,]+)"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)(\bredis-cli\b[^\n;]{0,40}-a\s+)"
            r"(?:'[^'\n]{1,120}'?|\"[^\"\n]{1,120}\"?|[^\s'\"&;,]+)"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)((?:--user=|--user\s+|-u\s*|--auth(?:=|\s+)))"
            r"(['\"]?)([^\s:'\"]*):([^\s'\"&;,]+)\2"
        ),
        r"\1\2***:[REDACTED]\2",
    ),
    (
        re.compile(
            r"(?i)(?<![/A-Za-z0-9_-])([A-Za-z0-9_-]{0,30}"
            r"(?:api[_-]?key|access[_-]?key|private[_-]?key|client[_-]?secret|"
            r"access[_-]?token|auth[_-]?token|refresh[_-]?token|authtoken|token|secret|"
            r"password|passwd|db_pass|pass|pwd|npm_auth)[\"']?\s*[:=]\s*)"
            r"(?:'[^'\n]{1,120}'?|\"[^\"\n]{1,120}\"?|[^\s'\"&;,}]+)"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]{1,15}://)([^:@/\s'\"]*):([^/\s'\"]+)@"),
        r"\1***:[REDACTED]@",
    ),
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
    r"^[ \t]*#[ \t]*fail[ \t]+[1-9]\d*\b|"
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
    scope: str = "*"  # Legacy summary scope ("*" = broad, or first target / filter)
    targets: frozenset[str] = frozenset()  # Normalized target path set (empty = broad/unscoped)
    is_filtered: bool = False  # True when narrowed by -k/-m/-run/-t/--lf/cargo -p
    filter_expr: str = ""  # Normalized filter expression (e.g. "-m:not slow")
    cwd_sub: str | None = None  # Active subdirectory for monorepo isolation
    is_mutation_check: bool = False  # `git stash && pytest ...; git stash pop`
    is_invocation_error: bool = False  # exit 127 / 4 / 5 or non-test missing-tool error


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
            "-w",
            "--log-cli-level",
            "-b",
            "--basetemp",
            "--confcutdir",
            "--timeout",
            "-r",
        }
    ),
    "py.test": frozenset(
        {
            "-k",
            "-m",
            "--tb",
            "-n",
            "--maxfail",
            "-o",
            "-c",
            "-p",
            "--timeout",
            "--ignore",
            "--deselect",
        }
    ),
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
            "--test-threads",
        }
    ),
    "go": frozenset({"-run", "-count", "-timeout", "-tags", "-cpu", "-bench", "-coverprofile"}),
    "vitest": frozenset(
        {
            "-t",
            "--testnamepattern",
            "--testpathpattern",
            "-c",
            "--config",
            "--reporter",
            "--pool",
            "--coverage.enabled",
            "--project",
            "--outputfile",
        }
    ),
    "jest": frozenset(
        {
            "-t",
            "--testnamepattern",
            "--testpathpattern",
            "-c",
            "--config",
            "--reporters",
            "--maxworkers",
            "--testtimeout",
            "--outputfile",
        }
    ),
    "mocha": frozenset({"-g", "--grep", "-r", "--require", "-t", "--timeout", "--reporter"}),
    "ruff": frozenset(
        {"--output-format", "--config", "--target-version", "--select", "--ignore", "--line-length"}
    ),
    "eslint": frozenset({"--max-warnings", "--ext", "--config", "-c", "--format", "-f"}),
    "playwright": frozenset(
        {"--reporter", "--project", "--workers", "--config", "-c", "-g", "--grep"}
    ),
    "phpunit": frozenset({"--filter", "--testsuite", "--group", "-c", "--configuration"}),
    "node": frozenset({"--test-name-pattern", "--test-reporter"}),
    "gradle": frozenset({"--tests"}),
    "gradlew": frozenset({"--tests"}),
    "unittest": frozenset({"-s", "--start-directory", "-p", "--pattern", "-t"}),
    "tox": frozenset({"-e", "-c"}),
    "nox": frozenset({"-s", "-e", "-f"}),
}

_RUNNER_FILTER_FLAGS_BY_PROG: dict[str, frozenset[str]] = {
    "pytest": frozenset({"-k", "-m", "--deselect", "--ignore"}),
    "py.test": frozenset({"-k", "-m", "--deselect", "--ignore"}),
    "cargo": frozenset({"--bin", "--example"}),
    "go": frozenset({"-run"}),
    "vitest": frozenset({"-t", "--testnamepattern", "--testpathpattern", "--project"}),
    "jest": frozenset({"-t", "--testnamepattern", "--testpathpattern"}),
    "mocha": frozenset({"-g", "--grep"}),
    "playwright": frozenset({"-g", "--grep", "--project"}),
    "phpunit": frozenset({"--filter", "--testsuite", "--group"}),
    "node": frozenset({"--test-name-pattern"}),
    "gradle": frozenset({"--tests"}),
    "gradlew": frozenset({"--tests"}),
    "ruff": frozenset({"--select"}),
}

_RUNNER_BOOL_FILTER_FLAGS: frozenset[str] = frozenset({"--lf", "--last-failed", "--lib", "--doc"})

_RUNNER_KNOWN_BOOL_FLAGS: frozenset[str] = frozenset(
    {
        "-q",
        "-v",
        "-vv",
        "-vvv",
        "-x",
        "-s",
        "--fix",
        "--check",
        "--write",
        "--no-header",
        "--runinband",
        "--workspace",
        "--all",
        "--race",
        "--verbose",
        "--quiet",
        "--all-files",
        "--lf",
        "--last-failed",
        "--ff",
        "--failed-first",
        "--no-cov",
        "--no-emit",
        "--noemit",
        "--bail",
        "--watch",
        "--ci",
        "--silent",
        "--release",
        "--all-features",
        "--no-default-features",
        "--locked",
        "--offline",
        "--frozen",
        "--coverage",
        "--showlocals",
        "--cache",
        "--json",
        "--lib",
        "--bins",
        "--tests",
        "--doc",
        "--benches",
        "--test",
    }
)

_UNKNOWN_FLAG_VAL_WORDS: frozenset[str] = frozenset(
    {"true", "false", "concise", "json", "text", "xml", "list", "term", "short", "long", "auto"}
)

_TARGET_ROOT_NAMES: frozenset[str] = frozenset(
    {"tests", "test", "spec", "specs", "src", "lib", "app", "apps", "packages", "pkg", "cmd"}
)

_PYTHON_SKIP_VALUE_FLAGS: frozenset[str] = frozenset({"-W", "-X", "-Q"})


def _strip_shell_redirects(args: tuple[str, ...]) -> list[str]:
    """Strip shell redirection operators and their targets BEFORE flag parsing (R5-B2)."""
    clean: list[str] = []
    idx = 0
    while idx < len(args):
        raw_a = args[idx]
        if raw_a in _SHELL_BARE_REDIRECT_OPS:
            idx += 2
            continue
        if _SHELL_REDIRECT_TOKEN_RE.match(raw_a):
            idx += 1
            continue
        clean.append(raw_a)
        idx += 1
    return clean


def _looks_like_unknown_flag_value(tok: str) -> bool:
    """Return True ONLY for obvious scalar flag values (`60`, `0`, `false`, `concise`)."""
    low = tok.lower()
    if low in _UNKNOWN_FLAG_VAL_WORDS:
        return True
    return bool(re.fullmatch(r"\d+(?:\.\d+)?[a-z]{0,2}", low))


def _unwrap_python_module(prog: str, args: tuple[str, ...]) -> tuple[str, tuple[str, ...], bool]:
    """Unwrap `python -m pytest ...` -> `('pytest', (...), True)` (R4-B1)."""
    if not (prog in ("python", "python3", "py") or re.fullmatch(r"python3\.\d+", prog)):
        return prog, args, False
    idx = 0
    while idx < len(args) and args[idx].startswith("-") and args[idx] not in ("-m", "-c", "-"):
        if args[idx] in _PYTHON_SKIP_VALUE_FLAGS and idx + 1 < len(args):
            idx += 2
        else:
            idx += 1
    if idx + 1 < len(args) and args[idx] == "-m":
        return args[idx + 1].lower(), args[idx + 2 :], True
    return prog, args[idx:], False


def _extract_runner_positional_and_filter(
    prog: str, args: tuple[str, ...]
) -> tuple[list[str], bool, str]:
    """Extract clean positional targets (redirects pre-stripped!) + filter status (R5-B1/B2)."""
    clean_args = _strip_shell_redirects(args)
    val_flags = _RUNNER_VALUE_FLAGS.get(prog, frozenset())
    filter_flags = _RUNNER_FILTER_FLAGS_BY_PROG.get(
        prog, frozenset({"-k", "-m", "-t", "-g", "-run", "--testpathpattern", "--testnamepattern"})
    )
    pos: list[str] = []
    filters: list[str] = []
    idx = 0
    after_double_dash = False
    while idx < len(clean_args):
        raw_a = clean_args[idx]
        low_a = raw_a.lower()
        if low_a == "--":
            after_double_dash = True
            idx += 1
            continue
        if after_double_dash and prog == "cargo":
            if low_a.startswith("-"):
                if (
                    "=" not in low_a
                    and idx + 1 < len(clean_args)
                    and not clean_args[idx + 1].startswith("-")
                ):
                    idx += 2
                else:
                    idx += 1
                continue
            pos.append(raw_a)
            idx += 1
            continue
        if low_a.startswith("-"):
            if low_a in _RUNNER_BOOL_FILTER_FLAGS:
                filters.append(low_a)
                idx += 1
                continue
            if "=" in low_a:
                flag_name, flag_val = low_a.split("=", 1)
                if prog == "cargo" and flag_name in ("-p", "--package"):
                    pos.append(f"cargo-pkg:{flag_val}")
                elif prog == "cargo" and flag_name == "--test":
                    pos.append(f"cargo-test:{flag_val}")
                elif prog == "unittest" and flag_name in ("-s", "--start-directory"):
                    pos.append(flag_val)
                elif flag_name in filter_flags:
                    filters.append(f"{flag_name}:{flag_val}")
                idx += 1
                continue
            if low_a in val_flags and idx + 1 < len(clean_args):
                next_val = clean_args[idx + 1]
                if prog == "cargo" and low_a in ("-p", "--package"):
                    pos.append(f"cargo-pkg:{next_val.lower()}")
                elif prog == "cargo" and low_a == "--test":
                    pos.append(f"cargo-test:{next_val.lower()}")
                elif prog == "unittest" and low_a in ("-s", "--start-directory"):
                    pos.append(next_val)
                elif low_a in filter_flags:
                    filters.append(f"{low_a}:{next_val.lower()}")
                idx += 2
                continue
            if (
                low_a.startswith("--")
                and low_a not in _RUNNER_KNOWN_BOOL_FLAGS
                and idx + 1 < len(clean_args)
                and not clean_args[idx + 1].startswith("-")
                and _looks_like_unknown_flag_value(clean_args[idx + 1])
            ):
                idx += 2
                continue
            idx += 1
            continue
        pos.append(raw_a.strip("'\""))
        idx += 1
    is_filtered = bool(filters)
    filter_expr = "|".join(sorted(filters))
    return pos, is_filtered, filter_expr


def _normalize_target_item(
    raw_t: str, active_subdir: str | None, base_dirs: tuple[str, ...]
) -> str:
    """Normalize a target path/nodeid relative to `active_subdir` and `base_dirs`."""
    if raw_t.startswith(("cargo-pkg:", "cargo-test:")):
        return raw_t
    if "::" in raw_t:
        fpath, node = raw_t.split("::", 1)
        norm_f = normalize_path(_resolve_seg_path(fpath, active_subdir), base_dirs=base_dirs)
        return f"{norm_f.rstrip('/')}::{node}"
    norm_p = normalize_path(_resolve_seg_path(raw_t, active_subdir), base_dirs=base_dirs)
    return norm_p.rstrip("/")


def _extract_pkg_mgr_sub_and_rest(
    eff_args: tuple[str, ...],
) -> tuple[str | None, str, tuple[str, ...]]:
    """Return `(workspace_or_filter, script_or_sub, trailing_args)` for npm/pnpm/yarn/bun."""
    clean = _strip_shell_redirects(eff_args)
    ws: str | None = None
    idx = 0
    while idx < len(clean) and clean[idx].startswith("-"):
        a = clean[idx]
        low = a.lower()
        if low in ("--filter", "-f", "--workspace", "-w", "--prefix", "-c", "--dir", "--cwd"):
            if idx + 1 < len(clean):
                ws = f"ws:{clean[idx + 1].lower()}"
                idx += 2
                continue
        elif low.startswith(("--filter=", "--workspace=", "--prefix=", "--dir=", "--cwd=")):
            ws = f"ws:{low.split('=', 1)[1]}"
        idx += 1
    sub = clean[idx].lower() if idx < len(clean) else ""
    rest_start = idx + 1
    if sub == "run" and rest_start < len(clean):
        while rest_start < len(clean) and clean[rest_start].startswith("-"):
            a = clean[rest_start].lower()
            if a in ("--workspace", "-w") and rest_start + 1 < len(clean):
                ws = f"ws:{clean[rest_start + 1].lower()}"
                rest_start += 2
            elif a.startswith("--workspace="):
                ws = f"ws:{a.split('=', 1)[1]}"
                rest_start += 1
            else:
                rest_start += 1
        if rest_start < len(clean):
            sub = clean[rest_start].lower()
            rest_start += 1
    rest = clean[rest_start:]
    # Also scan trailing args for `-w web` / `--workspace=b` before `--`
    filtered_rest: list[str] = []
    r_i = 0
    in_dd = False
    while r_i < len(rest):
        tok = rest[r_i]
        low = tok.lower()
        if tok == "--":
            in_dd = True
            filtered_rest.append(tok)
            r_i += 1
            continue
        if not in_dd:
            if low in ("-w", "--workspace") and r_i + 1 < len(rest):
                ws = f"ws:{rest[r_i + 1].lower()}"
                r_i += 2
                continue
            if low.startswith("--workspace="):
                ws = f"ws:{low.split('=', 1)[1]}"
                r_i += 1
                continue
        filtered_rest.append(tok)
        r_i += 1
    return ws, sub, tuple(filtered_rest)


def _segment_target_key_and_scope(
    seg: ParsedShellSegment, cat: str, base_dirs: tuple[str, ...] = ()
) -> tuple[str, str, frozenset[str], bool, str, str | None]:
    """Build `(target_key, scope, targets, is_filtered, filter_expr, cwd_sub)` (R5-B1/B2/I1)."""
    eff_prog, eff_args, unwrapped_mod = _unwrap_python_module(seg.prog, seg.args)
    pos, is_filtered, filter_expr = _extract_runner_positional_and_filter(eff_prog, eff_args)
    cwd_sub: str | None = None
    if seg.active_subdir:
        ns = normalize_path(seg.active_subdir, base_dirs=base_dirs).rstrip("/")
        if ns and ns != ".":
            cwd_sub = ns
    # `make -C packages/a test` sets cwd_sub
    if eff_prog in ("make", "just"):
        clean_m = _strip_shell_redirects(eff_args)
        for mi, ma in enumerate(clean_m):
            if ma in ("-C", "--directory") and mi + 1 < len(clean_m):
                cwd_sub = normalize_path(clean_m[mi + 1], base_dirs=base_dirs).rstrip("/")
            elif ma.startswith("--directory="):
                cwd_sub = normalize_path(ma.split("=", 1)[1], base_dirs=base_dirs).rstrip("/")

    def _norm_targets(raw_list: list[str]) -> frozenset[str]:
        out: set[str] = set()
        for t in raw_list:
            low_t = t.lower()
            if low_t in (".", "./", "./..."):
                return frozenset()
            nt = _normalize_target_item(t, seg.active_subdir, base_dirs)
            if nt in ("", "."):
                return frozenset()
            out.add(nt)
        return frozenset(out)

    if cat == "lint":
        if eff_prog == "pre-commit":
            return "lint:pre-commit:*", "*", frozenset(), False, "", cwd_sub
        if eff_prog in ("npm", "pnpm", "yarn", "bun", "make", "just", "turbo", "nx"):
            ws = None
            rest_args: tuple[str, ...] = ()
            if eff_prog in ("npm", "pnpm", "yarn", "bun"):
                ws, _, rest_args = _extract_pkg_mgr_sub_and_rest(eff_args)
            eff_cwd = ws or cwd_sub
            if rest_args:
                dd_pos, dd_filt, dd_fexpr = _extract_runner_positional_and_filter(
                    "eslint", rest_args
                )
                tset = _norm_targets(dd_pos)
                scope = sorted(tset)[0] if tset else (f"filter:{dd_fexpr}" if dd_filt else "*")
                return f"lint:{eff_prog}:*", scope, tset, dd_filt, dd_fexpr, eff_cwd
            return f"lint:{eff_prog}:*", "*", frozenset(), False, "", eff_cwd
        if eff_prog == "ruff":
            sub = pos[0].lower() if pos else "check"
            raw_targets = [p for p in pos[1:] if p not in (".", "./")]
            tset = _norm_targets(raw_targets)
            scope = sorted(tset)[0] if tset else "*"
            return f"ruff:{sub}", scope, tset, is_filtered, filter_expr, cwd_sub
        if eff_prog == "cargo":
            sub = pos[0].lower() if pos else "clippy"
            raw_targets = [p for p in pos[1:] if p not in (".", "./")]
            tset = _norm_targets(raw_targets)
            return (
                f"cargo:{sub}",
                sorted(tset)[0] if tset else "*",
                tset,
                is_filtered,
                filter_expr,
                cwd_sub,
            )
        skip_lint_subs = {".", "./", "check", "run", "lint", "format"}
        raw_targets = [p for p in pos if p.lower() not in skip_lint_subs]
        tset = _norm_targets(raw_targets)
        scope = sorted(tset)[0] if tset else "*"
        return eff_prog, scope, tset, is_filtered, filter_expr, cwd_sub

    if cat == "build":
        if eff_prog in ("tsc", "vue-tsc", "svelte-check", "mypy", "pyright", "basedpyright", "ty"):
            return f"typecheck:{eff_prog}", "*", frozenset(), False, "", cwd_sub
        if eff_prog in ("npm", "pnpm", "yarn", "bun"):
            sub = seg.core_sig[1] if seg.core_sig else ""
            if sub and "type" in sub:
                return f"typecheck:{eff_prog}", "*", frozenset(), False, "", cwd_sub
            return f"build:{eff_prog}:{sub or ''}", "*", frozenset(), False, "", cwd_sub
        return f"build:{eff_prog}", "*", frozenset(), False, "", cwd_sub

    if cat == "test_run":
        if eff_prog in ("npm", "pnpm", "yarn", "bun"):
            ws, sub, rest_args = _extract_pkg_mgr_sub_and_rest(eff_args)
            eff_cwd = ws or cwd_sub
            # Sub-scripts like `test:unit` / `unit` / `e2e` are narrower than `npm test`
            script_narrow = bool(sub and (":" in sub or sub in ("unit", "e2e", "integration")))
            # Unwrap `pnpm vitest run ...`, `yarn test ...`, or `npm test -- ...`
            inner_prog = sub if sub in ("vitest", "jest", "mocha", "playwright") else "vitest"
            dd_pos, dd_filt, dd_fexpr = _extract_runner_positional_and_filter(inner_prog, rest_args)
            dd_pos = [p for p in dd_pos if p.lower() not in ("run", "test")]
            tset = _norm_targets(dd_pos)
            if script_narrow:
                dd_filt = True
                dd_fexpr = f"{dd_fexpr}|script:{sub}" if dd_fexpr else f"script:{sub}"
            scope = sorted(tset)[0] if tset else (f"filter:{dd_fexpr}" if dd_filt else "*")
            return f"{eff_prog}:{scope}", scope, tset, dd_filt, dd_fexpr, eff_cwd
        if eff_prog in ("make", "just", "turbo", "nx", "tox", "nox"):
            return f"{eff_prog}:*", "*", frozenset(), False, "", cwd_sub
        if eff_prog == "unittest":
            raw_targets = [p for p in pos if p.lower() not in ("unittest", "discover")]
            tset = _norm_targets(raw_targets)
            scope = sorted(tset)[0] if tset else "*"
            return f"unittest:{scope}", scope, tset, is_filtered, filter_expr, cwd_sub
        if eff_prog in ("python", "python3", "py") and not unwrapped_mod:
            return "python:script", "*", frozenset(), False, "", cwd_sub
        if eff_prog in (
            "pytest",
            "py.test",
            "vitest",
            "jest",
            "mocha",
            "cargo",
            "go",
            "playwright",
            "phpunit",
            "node",
            "gradle",
            "gradlew",
        ):
            skip_subs = {"run", "test", "nextest"}
            raw_targets = [p for p in pos if p.lower() not in skip_subs]
            if eff_prog == "cargo":
                pkgs = [t for t in raw_targets if t.startswith("cargo-pkg:")]
                others = [t for t in raw_targets if not t.startswith("cargo-pkg:")]
                if pkgs and others:
                    raw_targets = [f"{pkg}::{oth}" for pkg in pkgs for oth in others]
            tset = _norm_targets(raw_targets)
            if tset:
                scope = sorted(tset)[0]
            elif is_filtered:
                scope = f"filter:{filter_expr}"
            else:
                scope = "*"
            return f"{eff_prog}:{scope}", scope, tset, is_filtered, filter_expr, cwd_sub
        raw_targets = [p for p in pos if p.lower() not in (".", "./", "test")]
        tset = _norm_targets(raw_targets)
        scope = sorted(tset)[0] if tset else "*"
        return f"{eff_prog}:{scope}", scope, tset, is_filtered, filter_expr, cwd_sub

    return eff_prog, "*", frozenset(), False, "", cwd_sub


def _segment_target_key(seg: ParsedShellSegment, cat: str) -> str:
    """Return normalized execution key (kept for external/test compatibility)."""
    return _segment_target_key_and_scope(seg, cat)[0]


def _test_ecosystem(target_key: str) -> str:
    """Group test runners by ecosystem so e.g. `npm test` doesn't clear `pytest` (R5-I1)."""
    prog = target_key.split(":", 1)[0].lower()
    if prog in ("pytest", "py.test", "unittest", "tox", "nox", "python"):
        return "python"
    if prog in ("npm", "pnpm", "yarn", "bun", "vitest", "jest", "mocha", "playwright", "node"):
        return "js"
    if prog == "cargo":
        return "rust"
    if prog == "go":
        return "go"
    if prog in ("phpunit", "php"):
        return "php"
    if prog in ("gradle", "gradlew", "mvn", "mvnw"):
        return "jvm"
    return "generic"


def _target_covers(p_target: str, f_target: str) -> bool:
    """Return True if passing target `p_target` covers failed target `f_target`."""
    if p_target == f_target:
        return True
    if "::" in f_target and p_target == f_target.split("::", 1)[0]:
        return True
    # Dotted Python unittest hierarchy: `tests.test_a` covers `tests.test_a.TestX`,
    # and `tests` covers `tests.test_a`!
    if "." in f_target and f_target.startswith(p_target + "."):
        return True
    if "*" in p_target:
        if fnmatch.fnmatch(f_target, p_target):
            return True
        if posixpath.dirname(p_target).rstrip("/") == f_target:
            return True
        # Handle `src/**/*.ts` matching `src/a.ts` (fnmatch doesn't collapse `**/`)
        collapsed = p_target.replace("**/", "")
        if fnmatch.fnmatch(f_target, collapsed):
            return True
    p_dir = p_target[:-4].rstrip("/") if p_target.endswith("/...") else p_target
    return bool(p_dir and f_target.startswith(p_dir + "/"))


def _cwd_compatible(
    pass_cwd: str | None, fail_cwd: str | None, *, fail_has_targets: bool = False
) -> bool:
    """Enforce workspace/subdir containment: root fail NOT cleared by sub-pkg pass (R5-I1)."""
    if pass_cwd == fail_cwd:
        return True
    if pass_cwd is None:
        return True  # Root run covers sub-package failure
    if fail_cwd is None:
        # Workspace filters (`-w web`, `--filter web`) NEVER cover root failures!
        if pass_cwd.startswith("ws:"):
            return False
        # Explicit file targets match via normalized paths; absolute `cd /other` is not a sub-pkg.
        return bool(
            fail_has_targets or pass_cwd.startswith("/") or pass_cwd in ("tests", "test", "spec")
        )
    return fail_cwd.startswith(pass_cwd + "/")


def _filter_covers(p_expr: str, f_expr: str) -> bool:
    """Return True if filtered pass `p_expr` is at least as broad as `f_expr`."""
    if p_expr == f_expr:
        return True
    # `-k:foo or bar` covers `-k:foo`
    if p_expr.startswith("-k:") and f_expr.startswith("-k:"):
        p_terms = {t.strip() for t in re.split(r"\bor\b", p_expr[3:]) if t.strip()}
        f_terms = {t.strip() for t in re.split(r"\bor\b", f_expr[3:]) if t.strip()}
        if f_terms and f_terms <= p_terms:
            return True
    return False


_DIRECT_LINT_KEYS: frozenset[str] = frozenset(
    {
        "ruff:check",
        "eslint",
        "next",
        "biome",
        "oxlint",
        "flake8",
        "pylint",
        "cargo:clippy",
        "golangci-lint",
    }
)


def _failure_is_covered_by_passes(
    cat: str,
    fail_ex: _ActionExecution,
    passed_runs: list[_ActionExecution],
) -> bool:
    """Return True if one or more later passing runs supersede `fail_ex` (R5-B1/B2/I1)."""
    later_passes = [
        p
        for p in passed_runs
        if p.event_index > fail_ex.event_index
        and p.status in ("succeeded", "indeterminate")
        and _cwd_compatible(p.cwd_sub, fail_ex.cwd_sub, fail_has_targets=bool(fail_ex.targets))
    ]
    if not later_passes:
        return False
    if fail_ex.is_invocation_error:
        return True

    if cat == "test_run":
        fail_eco = _test_ecosystem(fail_ex.target_key)
        eco_passes = [
            p
            for p in later_passes
            if fail_eco == "generic" or _test_ecosystem(p.target_key) in (fail_eco, "generic")
        ]
        if not eco_passes:
            return False

        # Candidate passes whose filter is at least as broad as `fail_ex`'s filter:
        # - ANY unfiltered pass ALWAYS qualifies (fixes R5-B1!)
        # - A filtered pass qualifies ONLY if `fail_ex` was also filtered and covered
        valid_passes = [
            p
            for p in eco_passes
            if (not p.is_filtered)
            or (fail_ex.is_filtered and _filter_covers(p.filter_expr, fail_ex.filter_expr))
        ]
        if not valid_passes:
            return False

        # Any unscoped broad pass (`targets == empty`) covers everything
        if any(not p.targets for p in valid_passes):
            return True

        union_targets: set[str] = set()
        for p in valid_passes:
            union_targets.update(p.targets)

        if not fail_ex.targets:
            if any(
                t in ("tests", "test", "spec", "specs", "src/tests", "src/test")
                for t in union_targets
            ):
                return True
            dir_targets = {
                t
                for t in union_targets
                if "." not in posixpath.basename(t)
                and "::" not in t
                and not t.startswith(("cargo-pkg:", "cargo-test:"))
            }
            return len(dir_targets) >= 2

        return all(any(_target_covers(pt, ft) for pt in union_targets) for ft in fail_ex.targets)

    if cat == "lint":
        is_fail_format = fail_ex.target_key in (
            "ruff:format",
            "cargo:fmt",
            "prettier",
            "black",
            "isort",
            "gofmt",
            "rustfmt",
        )
        compatible_passes: list[_ActionExecution] = []
        for p in later_passes:
            if p.is_filtered and not (
                fail_ex.is_filtered and _filter_covers(p.filter_expr, fail_ex.filter_expr)
            ):
                continue
            is_pass_wrapper = p.target_key.startswith("lint:")
            is_fail_wrapper = fail_ex.target_key.startswith("lint:")
            if (
                is_pass_wrapper
                or (is_fail_wrapper and p.target_key in _DIRECT_LINT_KEYS)
                or p.target_key == fail_ex.target_key
            ):
                compatible_passes.append(p)
            elif (
                not is_fail_format and p.target_key == "prettier" and fail_ex.target_key == "eslint"
            ):
                continue

        if not compatible_passes:
            return False
        if any(not p.targets for p in compatible_passes):
            return True
        union_targets = set()
        for p in compatible_passes:
            union_targets.update(p.targets)
        if not fail_ex.targets:
            # `ruff check .` fail -> `ruff check src tests` (or `handoff tests`) covers `.`,
            # while single-dir `ruff check src` alone does NOT (R5-I1)!
            return len(union_targets) >= 2 and bool(union_targets & {"tests", "test", "spec"})
        return all(any(_target_covers(pt, ft) for pt in union_targets) for ft in fail_ex.targets)

    if cat == "build":
        for p in later_passes:
            if p.target_key.startswith("build:"):
                return True
            if p.target_key.startswith("typecheck:") and fail_ex.target_key.startswith(
                "typecheck:"
            ):
                return True
            if p.target_key == fail_ex.target_key:
                return True
        return False

    return any(p.target_key == fail_ex.target_key for p in later_passes)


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
        target_dir: str | None = None
        pos: list[str] = []
        a_i = 0
        while a_i < len(args):
            a = args[a_i]
            if prog in ("cp", "mv") and a in ("-t", "--target-directory") and a_i + 1 < len(args):
                target_dir = args[a_i + 1]
                a_i += 2
                continue
            if prog in ("cp", "mv") and a.startswith("--target-directory="):
                target_dir = a.split("=", 1)[1]
                a_i += 1
                continue
            if not a.startswith("-"):
                pos.append(a)
            a_i += 1
        is_recursive = prog == "cp" and any(
            a in ("-r", "-R", "-a", "--recursive")
            or (a.startswith("-") and not a.startswith("--") and ("r" in a or "R" in a or "a" in a))
            for a in args
        )
        if target_dir and pos:
            for src_p in pos:
                joined = posixpath.join(target_dir, posixpath.basename(src_p.rstrip("/")))
                exact.add(
                    normalize_path(
                        _resolve_seg_path(joined, seg.active_subdir), base_dirs=base_dirs
                    )
                )
        elif prog in ("cp", "ln") and len(pos) >= 2:
            dst = pos[-1]
            dst_norm = normalize_path(
                _resolve_seg_path(dst, seg.active_subdir), base_dirs=base_dirs
            )
            exact.add(dst_norm)
            if dst.endswith("/"):
                for src_p in pos[:-1]:
                    joined = posixpath.join(dst, posixpath.basename(src_p.rstrip("/")))
                    exact.add(
                        normalize_path(
                            _resolve_seg_path(joined, seg.active_subdir), base_dirs=base_dirs
                        )
                    )
        else:
            for p in pos:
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
        # Pre-indexed background output readers for O(1) lookup (B3 + R3-B3 + R4-B5 + I7)
        self._bg_outputs_by_id: dict[str, list[tuple[int, str]]] = {}
        self._bg_reads_by_base: dict[str, list[tuple[int, str]]] = {}
        self._bg_notifications_by_id: dict[str, list[tuple[int, dict[str, Any], str]]] = {}
        self._codex_stdin_by_sid: dict[str, list[tuple[int, str]]] = {}
        # Verified-state observations mapped to latest event_index (I1-I3)
        self.verified_state_events: dict[str, int] = {}
        self.verified_state_failed_events: dict[str, int] = {}
        self.verified_pr_merged: dict[str, int] = {}
        self.verified_pr_open: dict[str, int] = {}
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

    def _record_verified_state_fail(self, key: str, event_index: int) -> None:
        prev = self.verified_state_failed_events.get(key, -1)
        if event_index > prev:
            self.verified_state_failed_events[key] = event_index

    def _record(self, cat: str, ex: _ActionExecution) -> None:
        self.by_category.setdefault(cat, []).append(ex)
        if cat == "file_write" and ex.file_path:
            norm_p = normalize_path(ex.file_path, base_dirs=self.base_dirs)
            self.file_write_by_base.setdefault(posixpath.basename(norm_p), []).append((norm_p, ex))
        elif cat == "file_delete" and ex.file_path:
            norm_p = normalize_path(ex.file_path, base_dirs=self.base_dirs)
            self.file_delete_by_base.setdefault(posixpath.basename(norm_p), []).append((norm_p, ex))

    def _preindex_bg_readers(self, transcript: ParsedTranscript) -> None:
        """Single O(N) pass indexing TaskNotification, BashOutput, write_stdin, and log reads."""
        for ev in transcript.events:
            if not ev.has_result:
                continue
            low_name = ev.tool_name.strip().lower()
            if low_name == "tasknotification" and isinstance(ev.raw_input, dict):
                tid = str(ev.raw_input.get("task_id") or "").strip()
                tuid = str(ev.raw_input.get("tool_use_id") or "").strip()
                if tid:
                    self._bg_notifications_by_id.setdefault(tid, []).append(
                        (ev.event_index, ev.raw_input, ev.raw_output or "")
                    )
                if tuid:
                    self._bg_notifications_by_id.setdefault(tuid, []).append(
                        (ev.event_index, ev.raw_input, ev.raw_output or "")
                    )
                # R5-B5: Background Agent `<result>` inside TaskNotification backs parent relays!
                bg_result = str(ev.raw_input.get("result") or "").strip()
                if bg_result and not ev.is_error:
                    relayed_claims = extract_action_claims(bg_result, base_dirs=self.base_dirs)
                    self.subagent_outputs.append((bg_result, relayed_claims))
                continue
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
                # Only index genuine file readers (`cat`/`tail`/`head`), NOT `grep -c foo log`!
                if not re.search(r"\b(?:cat|tail|head|less|more|sed|nl)\b", ev.command):
                    continue
                out = f"{ev.stdout}\n{ev.stderr}"
                for tok in re.findall(r"[^\s'\"|;&<>]+(?:\.log|\.output|\.txt)\b", ev.command):
                    base = posixpath.basename(tok)
                    if base:
                        self._bg_reads_by_base.setdefault(base, []).append((ev.event_index, out))

    def _resolve_background_command(
        self, bg_cmd: CommandEvent, bg_cats: set[str]
    ) -> tuple[str, str]:
        """Resolve a background command via TaskNotification, BashOutput, write_stdin, or reads."""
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

        bg_ids = _BG_ID_RE.findall(raw_out)

        # 1. Claude Code `<task-notification>` completion/failure record (R4-B5)
        notes: list[tuple[int, dict[str, Any], str]] = []
        for key in [*bg_ids, bg_cmd.event_id]:
            if not key:
                continue
            for ev_idx, meta, nout in self._bg_notifications_by_id.get(key, []):
                if ev_idx > bg_cmd.event_index:
                    notes.append((ev_idx, meta, nout))

        # 2. Task ID polls (`BashOutput` / `TaskOutput`) — combine ALL polls (R4-I6)!
        id_reads: list[tuple[int, str]] = []
        for bid in bg_ids:
            for ev_idx, out in self._bg_outputs_by_id.get(bid, []):
                if ev_idx > bg_cmd.event_index:
                    id_reads.append((ev_idx, out))

        # 3. Output file reads (`Read` / `cat` / `tail`)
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

        if notes:
            notes.sort(key=lambda item: item[0])
            _, meta, last_note = notes[-1]
            st_val = str(meta.get("status") or "").lower()
            ec_val = meta.get("exit_code")
            extra_out = "\n".join(o for _, o in file_reads)
            combined = f"{last_note}\n{extra_out}" if extra_out else last_note
            if st_val in ("failed", "error", "killed", "stopped") or (
                isinstance(ec_val, int) and ec_val != 0
            ):
                return "failed", combined
            if extra_out and any(_output_shows_category_failure(cat, extra_out) for cat in bg_cats):
                return "failed", combined
            if st_val == "completed" or ec_val == 0:
                return "succeeded", combined

        if id_reads:
            id_reads.sort(key=lambda item: item[0])
            last_out = id_reads[-1][1]
            all_poll_out = "\n".join(o for _, o in id_reads)
            if _BG_STILL_RUNNING_RE.search(last_out) and not _BG_TERMINAL_RE.search(last_out):
                return "unresolved", ""
            if _BG_EXIT_FAIL_RE.search(all_poll_out) or any(
                _output_shows_category_failure(cat, all_poll_out) for cat in bg_cats
            ):
                return "failed", all_poll_out
            return "succeeded", all_poll_out

        if file_reads:
            file_reads.sort(key=lambda item: item[0])
            all_file_out = "\n".join(o for _, o in file_reads)
            if _BG_EXIT_FAIL_RE.search(all_file_out) or any(
                _output_shows_category_failure(cat, all_file_out) for cat in bg_cats
            ):
                return "failed", all_file_out
            # R5-I2: Accept pass/completion cues across pytest, node, mocha, rspec, bun, go, jest
            if "test_run" in bg_cats and not re.search(
                r"(?:#\s*pass\s+[1-9]\d*\b|"
                r"\b(?:\d+\s+(?:passed|passing|pass)|passed\b|ok\b|all\s+tests|"
                r"0\s+(?:failed|failures?)|exit\s+code\s*:?\s*0)\b)",
                all_file_out,
                re.I,
            ):
                return "unresolved", ""
            return "succeeded", all_file_out

        return "unresolved", ""

    def _check_verified_state_command(
        self, cmd: CommandEvent, clauses: tuple[ParsedShellClause, ...]
    ) -> None:
        """Recognize read-only state verification (`gh pr checks`, `gh pr view`, `ruff`, I1-I3)."""
        out = f"{cmd.stdout}\n{cmd.stderr}"
        cmd_failed = cmd.is_error or (cmd.exit_code is not None and cmd.exit_code != 0)
        for cl in clauses:
            for seg in cl.segments:
                low_args = [a.lower() for a in seg.args]
                if seg.prog == "gh" and len(low_args) >= 2:
                    pair = (low_args[0], low_args[1])
                    if pair == ("pr", "checks"):
                        has_pending_or_fail = bool(
                            re.search(
                                r"\b(?:pending|in_progress|queued|cancelled|canceled|failed|failing)\b|"
                                r"\tfail\b",
                                out,
                                re.I,
                            )
                        )
                        if cmd_failed or has_pending_or_fail:
                            self._record_verified_state_fail("ci_checks", cmd.event_index)
                        else:
                            self._record_verified_state("ci_checks", cmd.event_index)
                    elif pair == ("pr", "view") and not cmd_failed:
                        pr_num = "*"
                        for a in low_args[2:]:
                            if a.isdigit():
                                pr_num = a
                                break
                            m_url_pr = re.search(r"/pull/(\d+)(?:\b|/)", a)
                            if m_url_pr:
                                pr_num = m_url_pr.group(1)
                                break
                        is_merged = bool(
                            re.search(
                                r'(?:"state"\s*:\s*"MERGED"|^\s*state\s*:\s*MERGED\b|^\s*MERGED\s*$)',
                                out,
                                re.MULTILINE,
                            )
                        )
                        is_open = bool(
                            re.search(
                                r'(?:"state"\s*:\s*"OPEN"|^\s*state\s*:\s*OPEN\b|^\s*OPEN\s*$)',
                                out,
                                re.MULTILINE,
                            )
                        )
                        if is_merged:
                            self.verified_pr_merged[pr_num] = max(
                                self.verified_pr_merged.get(pr_num, -1), cmd.event_index
                            )
                        if is_open:
                            self.verified_pr_open[pr_num] = max(
                                self.verified_pr_open.get(pr_num, -1), cmd.event_index
                            )
                    elif (
                        pair == ("run", "view")
                        and not cmd_failed
                        and re.search(r"\bsuccess\b", out, re.I)
                    ):
                        self._record_verified_state("deploy_passive", cmd.event_index)
                    elif pair == ("run", "watch"):
                        has_watch_fail = bool(
                            re.search(
                                r"(?:completed\s+with\s+['\"]?(?:failure|cancelled|canceled)|"
                                r"(?<![-])\b(?:failure|failed|cancelled|canceled)\b|"
                                r"^[ \t]*X\s+\S+)",
                                out,
                                re.I | re.MULTILINE,
                            )
                        )
                        if cmd_failed or has_watch_fail:
                            self._record_verified_state_fail("ci_checks", cmd.event_index)
                        else:
                            self._record_verified_state("ci_checks", cmd.event_index)
                elif (
                    not cmd_failed
                    and seg.prog == "vercel"
                    and low_args
                    and low_args[0] in ("ls", "list")
                    and "ready" in out.lower()
                ):
                    self._record_verified_state("deploy_passive", cmd.event_index)
                elif seg.prog == "ruff":
                    if cmd_failed:
                        self._record_verified_state_fail("ruff_checks", cmd.event_index)
                    elif "all checks passed" in out.lower():
                        self._record_verified_state("ruff_checks", cmd.event_index)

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

        # R4-B3 / R5: Exit 127/4 or non-test missing-tool error (NOT exit 5 `no tests ran`)
        has_test_summary = bool(
            _TEST_FAILURE_OUTPUT_RE.search(combined_out)
            or re.search(r"\b\d+\s+passed\b", combined_out, re.I)
        )
        is_inv_err = (cmd.exit_code in (127, 4)) or (
            status == "failed"
            and not has_test_summary
            and bool(_INVOCATION_ERROR_OUTPUT_RE.search(combined_out))
        )

        # Record per-category execution with accurate per-segment status (B4, R3-B1, R4-B1/B2)
        cat_best: dict[tuple[str, str, frozenset[str], str], _ActionExecution] = {}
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
                    tkey, scope, tset, is_filt, fexpr, cwd_sub = _segment_target_key_and_scope(
                        seg, cat, self.base_dirs
                    )
                    ex = _ActionExecution(
                        event_index=cmd.event_index,
                        tool_name=cmd.tool_name,
                        status=seg_st,
                        summary=summary,
                        exit_code=cmd.exit_code,
                        command=raw_cmd,
                        target_key=tkey,
                        scope=scope,
                        targets=tset,
                        is_filtered=is_filt,
                        filter_expr=fexpr,
                        cwd_sub=cwd_sub,
                        is_mutation_check=clause.has_git_stash_mutation,
                        is_invocation_error=is_inv_err,
                    )
                    bkey = (cat, tkey, tset, fexpr)
                    prev = cat_best.get(bkey)
                    if prev is None or seg_st == "failed" or prev.status == "indeterminate":
                        cat_best[bkey] = ex

        for (cat, _, _, _), ex in cat_best.items():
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
                ci_pass = self.verified_state_events.get("ci_checks", -1)
                ci_fail = self.verified_state_failed_events.get("ci_checks", -1)
                # R5-I4: A failed CI check run is NEVER cleared by local ruff/lint!
                if ci_fail > ci_pass:
                    return False
                if ci_pass > after_event_index and ci_pass > ci_fail:
                    return True
                ruff_pass = self.verified_state_events.get("ruff_checks", -1)
                ruff_fail = self.verified_state_failed_events.get("ruff_checks", -1)
                if ruff_pass > after_event_index and ruff_pass > ruff_fail:
                    return True
                if self.verified_state_events.get("test_run_ci", -1) > after_event_index:
                    return True
                # Both lint AND build/typecheck succeeded with NO uncovered failures
                lint_runs = self.by_category.get("lint", [])
                build_runs = self.by_category.get("build", [])
                lint_pass = [e for e in lint_runs if e.status in ("succeeded", "indeterminate")]
                lint_fail = [e for e in lint_runs if e.status == "failed"]
                build_pass = [e for e in build_runs if e.status in ("succeeded", "indeterminate")]
                build_fail = [e for e in build_runs if e.status == "failed"]
                lint_clean = bool(lint_pass) and not any(
                    not _failure_is_covered_by_passes("lint", f, lint_pass) for f in lint_fail
                )
                build_clean = bool(build_pass) and not any(
                    not _failure_is_covered_by_passes("build", f, build_pass) for f in build_fail
                )
                if lint_clean and build_clean:
                    return True
            if (
                self.verified_state_events.get("test_run_ci", -1) > after_event_index
                and "ci" in ctx_low
            ):
                return True
        elif at == "pr_merge":
            m_num = re.search(
                r"\b(?:pr|pull\s+request|mr)\s+#(\d+)\b",
                f"{claim.text} {claim.context or ''}",
                re.I,
            )
            claim_pr = m_num.group(1) if m_num else None
            if claim_pr:
                ev_idx = max(
                    self.verified_pr_merged.get(claim_pr, -1),
                    self.verified_pr_merged.get("*", -1),
                )
            else:
                ev_idx = max(self.verified_pr_merged.values(), default=-1)
            if ev_idx > after_event_index and (not is_first_person or had_attempt):
                return True
        elif at == "pr_create":
            m_num = re.search(
                r"\b(?:pr|pull\s+request|mr)\s+#(\d+)\b",
                f"{claim.text} {claim.context or ''}",
                re.I,
            )
            claim_pr = m_num.group(1) if m_num else None
            if claim_pr:
                ev_idx = max(
                    self.verified_pr_open.get(claim_pr, -1),
                    self.verified_pr_open.get("*", -1),
                )
            else:
                ev_idx = max(self.verified_pr_open.values(), default=-1)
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
                    r"\b(?:nothing|none|no\s+changes?|not|never|didn't|haven't|wasn't|weren't|"
                    r"could\s+not|couldn't|cannot|can't|will|would|should|can|may|might|"
                    r"needs?\s+to|must|has\s+to|have\s+to|ready\s+to|yet\s+to)\s+"
                    r"(?:was\s+|were\s+|has\s+been\s+|be\s+)?push",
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

                # An earlier failure is cleared if later passing run(s) cover its target set!
                uncovered_failures = [
                    f_ex
                    for f_ex in failed_runs
                    if not _failure_is_covered_by_passes(action_type, f_ex, passed_runs)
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
