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
    (re.compile(r"(?i)(authorization\s*:\s*(?:bearer|basic|token)\s+)\S+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(x-api-key\s*:\s*)\S+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-+/=]{8,}"), r"\1[REDACTED]"),
    (
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_\-]{6,}|gh[pousr]_[A-Za-z0-9]{8,}|"
            r"github_pat_[A-Za-z0-9_]{8,}|npm_[A-Za-z0-9]{8,}|pypi-[A-Za-z0-9_\-]{6,}|"
            r"xox[baprs]-[A-Za-z0-9\-]{8,}|AKIA[0-9A-Z]{16})\b"
        ),
        "[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)((?:--?(?:token|password|passwd|api-key|secret)|-t)\s+)"
            r"(?:'[^'\n]{1,120}'|\"[^\"\n]{1,120}\"|[^\s'\"&;,]+)"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)([A-Za-z0-9_-]{0,30}"
            r"(?:api[_-]?key|access[_-]?key|private[_-]?key|client[_-]?secret|"
            r"access[_-]?token|auth[_-]?token|refresh[_-]?token|authtoken|token|secret|"
            r"password|passwd|pwd)[\"']?\s*[:=]\s*)"
            r"(?:'[^'\n]{1,120}'|\"[^\"\n]{1,120}\"|[^\s'\"&;,}]+)"
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"(https?://)([^:@/\s]+):([^@/\s]+)@"), r"\1***:[REDACTED]@"),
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
    r"\b[1-9]\d*\s+failed\b|"
    r"\b[1-9]\d*\s+failing\b|"
    r"\b[1-9]\d*\s+errors?\s+in\s+\d|"
    r"\berror\s+during\s+collection\b|"
    r"\bno\s+tests\s+ran\b|"
    r"\bFAILED\s*\([^)]*(?:failures|errors)=[1-9]|"
    r"\btest\s+result:\s*FAILED\b|"
    r"^---\s*FAIL:\s+\S+|"
    r"^FAIL\t\S+|"
    r"^FAIL\s+\S+\s+\d+\.\d+s\b|"
    r"^\s*Tests:\s+[1-9]\d*\s+failed\b|"
    r"^EXIT\s+[1-9]\d*\b"
    r")",
    re.MULTILINE,
)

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
    r"\bFound\s+[1-9]\d*\s+errors?\b|"
    r"\b[1-9]\d*\s+problems?\s*\([1-9]\d*\s+errors?|"
    r"\bwould\s+reformat\b"
    r")",
    re.MULTILINE,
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
    r"(?:^|\n)\s*exit\s+code:?\s*[1-9]\d*\b)",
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
    target_key: str = ""  # Normalized runner/target key for like-with-like comparison (B2)
    is_mutation_check: bool = False  # `git stash && pytest ...; git stash pop`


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
    return isinstance(ev.raw_input, dict) and ev.raw_input.get("run_in_background") is True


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
    return bool(pat and pat.search(output))


def _segment_target_key(seg: ParsedShellSegment, cat: str) -> str:
    """Build a normalized execution key for like-with-like B2 comparisons."""
    prog = seg.prog
    low_args = [a.lower() for a in seg.args]
    pos = [a for a in low_args if not a.startswith("-")]
    if cat == "lint":
        if prog == "ruff" and pos:
            return f"ruff:{pos[0]}"  # ruff:check vs ruff:format
        return f"{prog}:{pos[0]}" if pos and pos[0] in ("lint", "format", "check") else prog
    if cat == "build":
        if prog in ("tsc", "vue-tsc", "svelte-check", "mypy", "pyright", "basedpyright", "ty"):
            return f"typecheck:{prog}"
        if prog in ("npm", "pnpm", "yarn", "bun"):
            sub = seg.core_sig[1] if seg.core_sig else ""
            if sub and "type" in sub:
                return f"typecheck:{prog}"
            return f"build:{prog}:{sub or ''}"
        return f"build:{prog}"
    if cat == "test_run":
        # Keep explicit path/target operand (`pytest:tests/unit` vs `pytest:tests/integration`)
        if prog in ("pytest", "py.test", "vitest", "jest", "mocha", "cargo", "go"):
            target_arg = next((a for a in pos if a not in ("run", "test", "nextest")), "")
            return f"{prog}:{target_arg}" if target_arg else f"{prog}:*"
        return f"{prog}:{pos[0]}" if pos else f"{prog}:*"
    return prog


def _clause_segment_status(
    clause: ParsedShellClause,
    seg: ParsedShellSegment,
    cat: str,
    cmd_status: str,
    combined_output: str,
) -> str:
    """Compute per-segment status for compound `&&`, `;`, `||`, and piped commands (B4, I3, I5)."""
    if cmd_status == "unresolved":
        return "unresolved"

    # Explicit failure output for THIS category always marks it failed (I3 + I5)!
    if _output_shows_category_failure(cat, combined_output) and (
        clause.has_pipe
        or clause.has_or_chain
        or not clause.is_last_clause
        or clause.has_and_chain
        or cmd_status == "failed"
    ):
        return "failed"

    if cmd_status == "succeeded":
        return "succeeded"

    # cmd_status == "failed":
    # 1. Earlier `;`-clauses do not own the shell's final exit code (B4).
    if not clause.is_last_clause:
        return "indeterminate"

    # 2. Non-final pipe stages (`pytest -q | grep FAILED`, `npm run lint | grep -i error`):
    #    exit 1 belongs to `grep` finding zero matches, NOT the upstream producer (B4)!
    if clause.has_pipe and not seg.is_last_in_pipe:
        return "indeterminate"

    # 3. Failing `&&`-chains with >1 non-setup segment (even if another segment is an
    #    unclassified command like `./scripts/smoke_check` or `grep` or `git diff --exit-code`!):
    #    - Earlier segments S_1..S_{k-1} might have succeeded before a later segment failed,
    #      so without explicit category failure output they are `indeterminate`.
    #    - The FINAL segment S_k CANNOT have succeeded when the `&&` chain exited non-zero
    #      (either an earlier segment failed so S_k never ran, or S_k itself failed).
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

    # 5. Direct file ops (`cp`, `mv`, `touch`, `patch`, `rm`, `unlink`)
    elif prog in ("cp", "mv", "touch", "patch", "rm", "unlink"):
        pos = [a for a in args if not a.startswith("-")]
        is_recursive = prog == "cp" and any(
            a in ("-r", "-R", "-a", "--recursive")
            or (a.startswith("-") and not a.startswith("--") and ("r" in a or "R" in a or "a" in a))
            for a in args
        )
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

    return exact, dirs, general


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
        for p in pos:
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
        # Pre-indexed background output readers for O(1) lookup (B3 + I7)
        self._bg_outputs_by_id: dict[str, list[tuple[int, str]]] = {}
        self._bg_reads_by_base: dict[str, list[tuple[int, str]]] = {}
        # Verified-state observations (I1)
        self.verified_state_cats: set[str] = set()
        # Subagent outputs + extracted claims (B3 + I3)
        self.subagent_outputs: list[tuple[str, list[Claim]]] = []
        self.observed_tool_names: list[str] = []
        self._build(transcript)

    def _record(self, cat: str, ex: _ActionExecution) -> None:
        self.by_category.setdefault(cat, []).append(ex)
        if cat == "file_write" and ex.file_path:
            norm_p = normalize_path(ex.file_path, base_dirs=self.base_dirs)
            self.file_write_by_base.setdefault(posixpath.basename(norm_p), []).append((norm_p, ex))
        elif cat == "file_delete" and ex.file_path:
            norm_p = normalize_path(ex.file_path, base_dirs=self.base_dirs)
            self.file_delete_by_base.setdefault(posixpath.basename(norm_p), []).append((norm_p, ex))

    def _preindex_bg_readers(self, transcript: ParsedTranscript) -> None:
        """Single O(N) pass indexing BashOutput/TaskOutput IDs and log file reads."""
        for ev in transcript.events:
            if not ev.has_result or ev.is_error:
                continue
            low_name = ev.tool_name.strip().lower()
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

    def _resolve_background_command(self, bg_cmd: CommandEvent) -> tuple[str, str]:
        """Resolve a background command ONLY if its exact ID or output file was later read."""
        raw_cmd = bg_cmd.command or ""
        raw_out = bg_cmd.raw_output or ""

        # 1. Task ID from launch result (`Command running in background with ID: b12ab`)
        bg_ids = _BG_ID_RE.findall(raw_out)
        for bid in bg_ids:
            for ev_idx, out in self._bg_outputs_by_id.get(bid, []):
                if ev_idx > bg_cmd.event_index:
                    failed = bool(_BG_EXIT_FAIL_RE.search(out))
                    return ("failed" if failed else "succeeded"), out

        # 2. Output file paths from launch result (`Output is being written to: ...`) + redirects
        out_bases: list[str] = []
        for p in _BG_OUT_PATH_RE.findall(raw_out):
            out_bases.append(posixpath.basename(p.rstrip(".,;)")))
        for m_r in re.findall(r"(?:>>?\s*|\btee\s+(?:-a\s+)?)([^\s|;&>]+)", raw_cmd):
            if m_r and not m_r.startswith("&") and m_r != "/dev/null":
                out_bases.append(posixpath.basename(m_r.strip("'\"")))

        for base in out_bases:
            if not base:
                continue
            for ev_idx, out in self._bg_reads_by_base.get(base, []):
                if ev_idx > bg_cmd.event_index:
                    failed = bool(_BG_EXIT_FAIL_RE.search(out))
                    return ("failed" if failed else "succeeded"), out

        return "unresolved", ""

    def _check_verified_state_command(
        self, cmd: CommandEvent, clauses: tuple[ParsedShellClause, ...]
    ) -> None:
        """Recognize read-only state verification (`gh pr checks`, `gh pr view`, `ruff`, I1)."""
        if cmd.is_error or (cmd.exit_code is not None and cmd.exit_code != 0):
            return
        out = f"{cmd.stdout}\n{cmd.stderr}"
        for cl in clauses:
            for seg in cl.segments:
                low_args = [a.lower() for a in seg.args]
                if seg.prog == "gh" and len(low_args) >= 2:
                    pair = (low_args[0], low_args[1])
                    if pair == ("pr", "checks") and not re.search(r"\bfail\b", out, re.I):
                        self.verified_state_cats.add("test_run")
                    elif pair == ("pr", "view") and "MERGED" in out:
                        self.verified_state_cats.add("pr_merge_passive")
                    elif pair == ("run", "view") and re.search(r"\bsuccess\b", out, re.I):
                        self.verified_state_cats.add("deploy_passive")
                elif (
                    seg.prog == "vercel"
                    and low_args
                    and low_args[0] in ("ls", "list")
                    and "ready" in out.lower()
                ):
                    self.verified_state_cats.add("deploy_passive")
                elif seg.prog == "ruff" and "all checks passed" in out.lower():
                    self.verified_state_cats.add("test_run_checks")

    def _index_command_event(self, cmd: CommandEvent) -> None:
        status = _command_status(cmd)
        raw_cmd = cmd.command or ""
        clauses = tuple(parse_shell_clauses(raw_cmd))
        all_segs = tuple(seg for cl in clauses for seg in cl.segments)
        combined_out = f"{cmd.stdout}\n{cmd.stderr}"

        if status == "unresolved" and _is_background_launch(cmd):
            status, bg_out = self._resolve_background_command(cmd)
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

        # Record per-category execution with accurate per-segment status (B4, I3, I5)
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
                    tkey = _segment_target_key(seg, cat)
                    ex = _ActionExecution(
                        event_index=cmd.event_index,
                        tool_name=cmd.tool_name,
                        status=seg_st,
                        summary=summary,
                        exit_code=cmd.exit_code,
                        command=raw_cmd,
                        target_key=tkey,
                        is_mutation_check=clause.has_git_stash_mutation,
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
                self.verified_state_cats.add("test_run_ci")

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

    def verified_state_backs(self, claim: Claim) -> bool:
        """Return True if a read-only verification command observed the claimed state (I1)."""
        if not self.verified_state_cats:
            return False
        at = claim.action_type or ""
        t_low = claim.text.lower()
        ctx_low = (claim.context or "").lower()
        if at == "test_run":
            if "test_run" in self.verified_state_cats and "checks" in t_low:
                return True
            if "test_run_checks" in self.verified_state_cats and "checks" in t_low:
                return True
            if "test_run_ci" in self.verified_state_cats and "ci" in ctx_low:
                return True
        elif (
            (at == "pr_merge" and "pr_merge_passive" in self.verified_state_cats)
            or (at == "deploy" and "deploy_passive" in self.verified_state_cats)
        ) and not re.match(r"^(?:I|We)\b", claim.text, re.I):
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

            # 2. Concise factual subagent summary lines (I3):
            #    - "42 passed in 3.1s", "Tests: 42/42 green" (when final line isn't failing!)
            #    - "Files changed: src/a.py", "Changes:\n- `src/a.py`:"
            #    - "PR: https://github.com/o/r/pull/12"
            if action_type == "test_run":
                lines = [ln.strip() for ln in raw_out.splitlines() if ln.strip()]
                last_line = lines[-1] if lines else ""
                if re.search(
                    r"\b\d+\s+passed\b|\b\d+/\d+\s+(?:green|passed|passing)\b", last_line, re.I
                ) and not _TEST_FAILURE_OUTPUT_RE.search(last_line):
                    return True
            elif action_type == "file_write" and claim.file_path:
                base = posixpath.basename(claim.file_path)
                if re.search(
                    r"\b(?:files?\s+(?:changed|modified|updated|edited)|changes)\s*:",
                    raw_out,
                    re.I,
                ) and (claim.file_path in raw_out or (base and base in raw_out)):
                    return True
            elif action_type == "pr_create":
                if re.search(
                    r"https?://(?:github|gitlab)\.\S+/(?:pull|merge_requests)/\d+", raw_out
                ):
                    return True
            elif (
                action_type == "git_push"
                and re.search(r"\bpushed\s+to\s+\S+", raw_out, re.I)
                and not re.search(r"\b(?:not|never|didn't|haven't)\s+push", raw_out, re.I)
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

        # B2: Like-with-like state-category verification (`test_run`, `build`, `lint`)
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
                # Group by normalized target_key so unrelated runs (e.g. ruff check vs ruff format,
                # pytest tests/a vs pytest tests/b) don't cross-contaminate!
                latest_by_key: dict[str, _ActionExecution] = {}
                for ex in completed:
                    latest_by_key[ex.target_key] = ex

                succeeded_keys = [
                    k
                    for k, ex in latest_by_key.items()
                    if ex.status in ("succeeded", "indeterminate")
                ]
                failed_keys = [k for k, ex in latest_by_key.items() if ex.status == "failed"]

                if not failed_keys:
                    continue
                # For specific claims (e.g. "Unit tests passed", "`ruff check` passed"):
                # if the matched target key succeeded, we're clean!
                if is_specific and succeeded_keys:
                    continue

                # Otherwise: either zero keys succeeded, or universal "All tests passed" has an
                # unrecovered failed runner/key!
                latest_fail = max(
                    (latest_by_key[k] for k in failed_keys), key=lambda e: e.event_index
                )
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
                    for ex in relevant
                    if ex.status == "failed"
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
                            "succeeded_executions": len(succeeded_keys),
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
