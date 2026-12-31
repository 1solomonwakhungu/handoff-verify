"""Action-completion claim verifier against observed transcript tool calls and commands.

Verifies `Claim(kind="action")` objects extracted from the assistant's final handoff:
- `UNBACKED_ACTION_CLAIM` (a warning in reports): the agent claimed it executed a concrete
  tool-backed action (ran tests/build/lint, sent a message/email/webhook, pushed/committed/
  opened/merged a PR, deployed, ran a migration, created/edited/deleted a file, executed a command,
  or mutated an external resource), but the transcript contains zero completed matching tool
  calls or shell commands.
- `ACTION_EXECUTION_FAILED` (an error, or a warning when the pipeline finds the case
  unclear): the agent claimed the action succeeded/passed/completed,
  and a matching tool call or command was executed, but the relevant execution failed
  (`is_error=True`, non-zero `exit_code`, JSON `{ok: false}`, or explicit failure output)
  with no subsequent comparable successful retry.
"""

from __future__ import annotations

import ast
import fnmatch
import json
import posixpath
import re
import warnings
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from handoff_verify.action_claims import (
    _START_PWD_SENTINEL,
    ParsedShellClause,
    ParsedShellSegment,
    _strip_shell_comments,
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
from handoff_verify.parsers._common import _strip_heredocs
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
            r"(?i)((?:--?(?:token|password|passwd|pass|proxy-pass|api-key|secret|oauth2-bearer|"
            r"http-password|ftp-password|proxy-password))(?:\s*=\s*|\s+))"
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
            r"((?:^|(?<=[\s;&|\n(\`\"'/]))ab\b[^\n;&|]{0,60}-[AP]\s*)"
            r"(?:'[^'\n:]{0,60}:[^'\n]{1,120}'|\"[^\"\n:]{0,60}:[^\"\n]{1,120}\"|[^\s'\"&;,:]+:[^\s'\"&;,]+)"
        ),
        r"\1***:[REDACTED]",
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

_CURL_CONFIG_CMD_RE = re.compile(r"\b(?:curl|CURL)\b[^\n]{0,120}(?:-[A-Za-z]*K\b|(?i:--config)\b)")
_CURL_CONFIG_USER_RE = re.compile(
    r'(?i)(?:("\s*\b(?:proxy-)?user(?:\s*[:=]\s*|\s+))((?:\\.|[^"\\\r\n]){1,200})"|'
    r"('\s*\b(?:proxy-)?user(?:\s*[:=]\s*|\s+))([^'\r\n]{1,200})'|"
    r'((?:\\n|(?<![A-Za-z0-9_-]))(?:proxy-)?user\s*[:=]\s*)(?:\\"[^"\r\n]{1,200}\\"|'
    r'"[^"\r\n]{1,200}"|\'[^\'\r\n]{1,200}\'|(?:(?!\\n)[^\s\'"&;)]){1,200})|'
    r"(^[ \t]*(?:proxy-)?user(?:\s*[:=]\s*|\s+))[^\r\n]{1,200})",
    re.MULTILINE,
)

_USER_FLAG_TRIGGER_RE = re.compile(
    r"(?:"
    r'(?i:(?:\\)?["\']?--(?:proxy-)?user(?![A-Za-z0-9_-])(?:\\)?["\']?'
    r"(?:\s*=\s*|\s*(?:,\s*)?(?:\\\r?\n\s*)?))|"
    r'(?i:(?:\\)?["\']?--?auth(?![A-Za-z0-9_-])(?:\\)?["\']?'
    r"(?:\s*=\s*|\s*(?:,\s*)?(?:\\\r?\n\s*)?))|"
    r'(?:^|(?<=[\s;&|(\[`"\',]))(?:\\)?["\']?-[A-Za-z]*?[uU]'
    r'(?:\\)?["\']?(?:\s*=\s*|\s*(?:,\s*)?(?:\\\r?\n\s*)?)|'
    r'(?i:(?:^|(?<=[\s;&|(\[`"\',{/]))(?:https?|xhs?|httpie)(?!://)\b'
    r'(?:[^\n]|\\\r?\n){0,180}\s(?:\\)?["\']?-a'
    r'(?:\\)?["\']?(?=\s|=|["\']|[^\s=]*:)\s*(?:,\s*)?)'
    r")"
)
_NON_CRED_UID_GID_RE = re.compile(r"^\d+:\d+$")
_NET_CLIENT_RE = re.compile(
    r"(?:^|[\s/\"'\[,(])(?:curl|curlimages/curl|https?|xhs?|httpie|wget)\b", re.I
)
_WRAPPER_SKIP_TOKENS = frozenset({"sudo", "env", "nohup", "time", "uv", "run", "command", "npx"})
_KNOWN_SERVICE_USERS = frozenset(
    {
        "root",
        "node",
        "postgres",
        "pg",
        "www-data",
        "nginx",
        "staff",
        "daemon",
        "nobody",
        "app",
        "ubuntu",
        "alpine",
        "mysql",
        "redis",
    }
)
_GIT_SAFE_SUBCMDS = frozenset({"push", "log", "diff", "show", "fetch", "status"})
_DATE_FMT_RE = re.compile(r"^\+.*%[A-Za-z]")


def _consume_shell_word(
    text: str,
    start: int,
    *,
    open_quote: str = "",
    in_list: bool = False,
    stop_paren: bool = False,
    stop_backtick: bool = False,
) -> int:
    """Advance past one shell word (handles quotes, escapes, `$(...)`, backticks, `\\n`)."""
    n = len(text)
    i = start
    if open_quote:
        while i < n:
            if open_quote == '"' and text[i] == "\\" and i + 1 < n:
                i += 2
                continue
            if text[i] == open_quote:
                return i
            i += 1
        return i
    # Escaped quoted word inside JSON / `bash -c "curl -u \"admin:pw\" x"`
    if text[i : i + 2] == '\\"':
        i += 2
        while i < n:
            if text[i : i + 2] == '\\"':
                return i + 2
            if text[i] == "\\" and i + 1 < n:
                i += 2
                continue
            i += 1
        return i
    stop_chars = (
        " \t\r\n;|&"
        + ("]" if in_list else "")
        + (")" if stop_paren else "")
        + ("`" if stop_backtick else "")
    )
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            if text[i + 1] == "\n":
                i += 2
                while i < n and text[i] in " \t":
                    i += 1
                continue
            if text[i + 1] == "\r" and i + 2 < n and text[i + 2] == "\n":
                i += 3
                while i < n and text[i] in " \t":
                    i += 1
                continue
            i += 2
            continue
        if ch in stop_chars:
            break
        if ch == "$" and i + 1 < n and text[i + 1] == "{":
            i += 2
            depth = 1
            while i < n and depth > 0:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                i += 1
            continue
        if ch == "$" and i + 1 < n and text[i + 1] == "(":
            i += 2
            depth = 1
            while i < n and depth > 0:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == '"':
                    i += 1
                    while i < n and text[i] != '"':
                        if text[i] == "\\" and i + 1 < n:
                            i += 2
                            continue
                        i += 1
                    if i < n:
                        i += 1
                    continue
                if text[i] == "'":
                    i += 1
                    while i < n and text[i] != "'":
                        i += 1
                    if i < n:
                        i += 1
                    continue
                if text[i] == "(":
                    depth += 1
                elif text[i] == ")":
                    depth -= 1
                i += 1
            continue
        if ch == "$" and i + 1 < n and text[i + 1] == "'":
            i += 2
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == "'":
                    i += 1
                    break
                i += 1
            continue
        if ch == "`":
            i += 1
            while i < n and text[i] != "`":
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
            if i < n:
                i += 1
            continue
        if ch == "'":
            i += 1
            while i < n and text[i] != "'":
                i += 1
            if i < n:
                i += 1
            continue
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == "$" and i + 1 < n and text[i + 1] == "(":
                    i += 2
                    depth = 1
                    while i < n and depth > 0:
                        if text[i] == "\\" and i + 1 < n:
                            i += 2
                            continue
                        if text[i] == '"':
                            i += 1
                            while i < n and text[i] != '"':
                                if text[i] == "\\" and i + 1 < n:
                                    i += 2
                                    continue
                                i += 1
                            if i < n:
                                i += 1
                            continue
                        if text[i] == "(":
                            depth += 1
                        elif text[i] == ")":
                            depth -= 1
                        i += 1
                    continue
                if text[i] == "`":
                    i += 1
                    while i < n and text[i] != "`":
                        if text[i] == "\\" and i + 1 < n:
                            i += 2
                            continue
                        i += 1
                    if i < n:
                        i += 1
                    continue
                if text[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        i += 1
    return i


def _extract_prog_and_sub(seg_text: str) -> tuple[str, str, bool]:
    """Return `(prog, subcmd, has_net_client)` from a single command segment."""
    seg_unquoted = re.sub(r'"(?:\\.|[^"\\])*"|\'[^\']*\'', " ", seg_text)
    if _NET_CLIENT_RE.search(seg_unquoted) or _NET_CLIENT_RE.search(seg_text[:40]):
        return "curl", "", True
    toks = re.findall(r"[A-Za-z0-9_./:=+-]+", seg_unquoted)
    non_flag_bases: list[str] = []
    for tok in toks:
        if "=" in tok and not tok.startswith("-"):
            continue
        if tok.startswith("-"):
            continue
        non_flag_bases.append(posixpath.basename(tok).lower())
    prog = ""
    sub = ""
    for idx_b, base in enumerate(non_flag_bases):
        if not prog:
            if base in _WRAPPER_SKIP_TOKENS and idx_b + 1 < len(non_flag_bases):
                continue
            prog = base
        else:
            sub = base
            break
    return prog, sub, False


def _preceding_segment_info(text: str, pos: int) -> tuple[str, str, bool, bool, bool, bool]:
    """Dual quote-aware + quote-blind scanner (R10-I1/R11-B4).

    Returns `(prog, subcmd, progs_agree, has_net_client, open_paren, open_backtick)`.
    Program exemptions are ONLY allowed when `progs_agree` is True AND `not has_net_client`!
    """
    raw_prefix = text[max(0, pos - 420) : pos]
    prefix = re.sub(r"\\\r?\n", " ", raw_prefix)
    # Strip `# ...` comments (outside quotes) to newline so apostrophes in comments don't flip state
    in_sq = False
    in_dq = False
    last_sep = 0
    sep_ch = ""
    i = 0
    n = len(prefix)
    while i < n:
        ch = prefix[i]
        if ch == "\\" and not in_sq and i + 1 < n:
            i += 2
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq and (i == 0 or prefix[i - 1] in " \t"):
            nl = prefix.find("\n", i)
            if nl == -1:
                break
            last_sep = nl + 1
            sep_ch = "\n"
            i = nl + 1
            continue
        elif in_dq and ch == "$" and i + 1 < n and prefix[i + 1] == "(":
            # Command substitution `$(...)` inside double quotes starts a NEW command!
            last_sep = i + 2
            sep_ch = "("
            in_dq = False
            i += 2
            continue
        elif in_dq and ch == "`":
            last_sep = i + 1
            sep_ch = "`"
            in_dq = False
            i += 1
            continue
        elif not in_sq and not in_dq:
            if ch in ";|\n(`{":
                last_sep = i + 1
                sep_ch = ch
            elif ch == "&":
                # Single `&` is a command boundary EXCEPT in redirections `>&` / `&>`!
                is_redir = (i > 0 and prefix[i - 1] == ">") or (i + 1 < n and prefix[i + 1] == ">")
                if not is_redir:
                    last_sep = i + 1
                    sep_ch = "&"
        i += 1

    seg_qa = prefix[last_sep:]
    open_paren = sep_ch == "("
    open_bt = sep_ch == "`"
    prog_qa, sub_qa, net_qa = _extract_prog_and_sub(seg_qa)

    # Quote-blind scan: split unconditionally on `[;&|\n(`{]` (handles `bash -c "git; mytool -u"`,
    # JSON `["bash","-lc","git pull; mytool -u ..."]`, heredoc apostrophes, etc.!)
    qb_sep = 0
    for j in range(n):
        c = prefix[j]
        if c in ";|\n(`{" or (
            c == "&"
            and not ((j > 0 and prefix[j - 1] == ">") or (j + 1 < n and prefix[j + 1] == ">"))
        ):
            qb_sep = j + 1
    seg_qb = prefix[qb_sep:]
    prog_qb, sub_qb, net_qb = _extract_prog_and_sub(seg_qb)

    # If the command is inside a quoted `-c`/`-lc` script or JSON array (`bash -c "..."`,
    # `["bash","-lc",...]`), both scans disagree unless the inner segment starts with `prog_qb`
    has_net = net_qa or net_qb
    progs_agree = bool(prog_qa) and prog_qa == prog_qb and not has_net
    # For `bash -c "git push -u origin a:b"`, `prog_qa` is `bash` while `prog_qb` is `git`
    if (
        not progs_agree
        and prog_qb == "git"
        and sub_qb in _GIT_SAFE_SUBCMDS
        and not has_net
        and not re.search(r"[;&|\n(`]", seg_qb)
    ):
        prog_qa, sub_qa, progs_agree = prog_qb, sub_qb, True
    return prog_qa, sub_qa, progs_agree, has_net, open_paren, open_bt


def _redact_user_flag_secrets(text: str) -> str:
    """Linear-time shell-word redactor with value-shape & dual-scan exemptions (R11-B4)."""
    # I3: Redact `curl -K` / `curl --config` user lines (`user = admin:pw`, `user = "admin:pw"`)
    if _CURL_CONFIG_CMD_RE.search(text):

        def _repl_curl_cfg(m: re.Match[str]) -> str:
            if m.group(1) is not None:
                return f'{m.group(1)}***:[REDACTED]"' if ":" in m.group(2) else m.group(0)
            if m.group(3) is not None:
                return f"{m.group(3)}***:[REDACTED]'" if ":" in m.group(4) else m.group(0)
            lhs = m.group(5) or m.group(6) or ""
            rhs = m.group(0)[len(lhs) :]
            return f"{lhs}***:[REDACTED]" if ":" in rhs else m.group(0)

        text = _CURL_CONFIG_USER_RE.sub(_repl_curl_cfg, text)

    out: list[str] = []
    cursor = 0
    for m in _USER_FLAG_TRIGGER_RE.finditer(text):
        if m.start() < cursor:
            continue
        trig = m.group(0)
        open_q = ""
        clean_trig = trig.replace('\\"', '"')
        if clean_trig.startswith('"') and clean_trig.count('"') == 1:
            open_q = '"'
        elif clean_trig.startswith("'") and clean_trig.count("'") == 1:
            open_q = "'"
        in_list = "," in trig and ('"' in trig or "'" in trig)
        val_start = m.end()
        prog, sub, progs_agree, has_net, open_paren, open_bt = _preceding_segment_info(
            text, m.start()
        )
        val_end = _consume_shell_word(
            text,
            val_start,
            open_quote=open_q,
            in_list=in_list,
            stop_paren=open_paren,
            stop_backtick=open_bt,
        )
        if val_end <= val_start:
            continue
        word = text[val_start:val_end]
        unquoted = word.replace('\\"', "").replace('"', "").replace("'", "")
        if ":" not in unquoted:
            continue
        # Reject flag-interior false triggers like `-run=TestU/a:b` or `-Duser.dir=/a:b`,
        # while NEVER skipping `-u=admin:hunter2`, `-uadmin=x:hunter2`, or `-u "=admin:hunter2"`!
        if (
            not has_net
            and len(clean_trig.strip()) > 2
            and not trig.endswith((" ", "\t", "\n", "=", '"', "'", ","))
            and re.match(r"^[A-Za-z0-9_.-]+=", unquoted)
        ):
            continue
        is_long_user = "--user" in trig.lower() or "--proxy-user" in trig.lower()
        is_http_auth = "--auth" in trig.lower() or " -a" in trig.lower() or "\t-a" in trig.lower()
        if not has_net and not is_http_auth:
            # 1. Value-shape exemptions (safe regardless of launcher!)
            if _DATE_FMT_RE.match(unquoted):
                continue
            if re.fullmatch(r"(?:git\+)?https?://[^:@/\s]+(?::\d{1,5})?(?:/[^:@\s]*)?", unquoted):
                continue
            if not is_long_user and (
                re.match(r"^(?:src|tests?)/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*::", unquoted)
                or (
                    progs_agree
                    and prog in ("npm", "jest", "vitest")
                    and re.match(r"^(?:src|tests?)/[A-Za-z0-9_.-]+", unquoted)
                )
            ):
                continue
            # 2. Program-specific exemptions ONLY when dual scans agree!
            if progs_agree:
                if prog in ("docker", "podman", "docker-compose"):
                    if _NON_CRED_UID_GID_RE.fullmatch(unquoted):
                        continue
                    parts_dg = unquoted.split(":", 1)
                    if (
                        len(parts_dg) == 2
                        and parts_dg[0].lower() in _KNOWN_SERVICE_USERS
                        and parts_dg[1].lower() in _KNOWN_SERVICE_USERS
                    ):
                        continue
                if prog == "sudo" and not is_long_user:
                    parts_su = unquoted.split(":", 1)
                    if (
                        len(parts_su) == 2
                        and parts_su[0].lower() in _KNOWN_SERVICE_USERS
                        and parts_su[1].lower() in _KNOWN_SERVICE_USERS
                    ):
                        continue
                if prog == "git" and not is_long_user and sub in _GIT_SAFE_SUBCMDS:
                    continue
                if (
                    not is_long_user
                    and prog == "uvicorn"
                    and re.fullmatch(
                        r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+:[A-Za-z_][A-Za-z0-9_]*", unquoted
                    )
                ):
                    continue
                if (
                    not is_long_user
                    and (
                        prog in ("python", "python3", "py", "pytest", "py.test")
                        or prog.startswith("python3.")
                    )
                    and "::" in unquoted
                ):
                    continue
                if not is_long_user and prog in ("rsync", "scp") and ":/" in unquoted:
                    continue
                if is_long_user and prog == "systemctl":
                    continue
                if not is_long_user and prog in ("ls", "tar", "chown", "crontab", "cut", "sort"):
                    continue
        out.append(text[cursor:val_start])
        out.append("***:[REDACTED]")
        cursor = val_end
    if cursor == 0:
        return text
    out.append(text[cursor:])
    return "".join(out)


def _redact_secrets(text: str, *, max_len: int = 400) -> str:
    """Redact credentials/tokens in linear time (bounded slice prevents quadratic blowup)."""
    if not text:
        return text
    # Bound input length before regex scanning so multi-megabyte strings stay O(1)
    sample = text[:max_len] if max_len > 0 else text
    out = _redact_user_flag_secrets(sample)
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
    r"\berror\[E\d+\]|"
    r"\bFound\s+[1-9]\d*\s+errors?\s+in\s+[1-9]\d*\s+files?\b"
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
    r"(?:command\s+not\s+found|No\s+module\s+named|npm\s+(?:ERR!|error)\s+Missing\s+script|"
    r"npm\s+ERR!\s+missing|ERR_PNPM_NO_SCRIPT|error\s+Command\s+\"[^\"]+\"\s+not\s+found|"
    r"Script\s+not\s+found\s+\"|Could\s+not\s+read\s+package\.json|npm\s+error\s+code\s+ENOENT|"
    r"could\s+not\s+find\s+`?Cargo\.toml`?|go\.mod\s+file\s+not\s+found|"
    r"does\s+not\s+contain\s+main\s+module|"
    r"No\s+rule\s+to\s+make\s+target\b(?![^\n]*needed\s+by)|"
    r"file\s+or\s+directory\s+not\s+found)",
    re.IGNORECASE,
)

_EXPLORATORY_MISSING_RE = re.compile(
    r"(?:npm\s+(?:ERR!|error)\s+Missing\s+script|npm\s+ERR!\s+missing|"
    r"ERR_PNPM_NO_SCRIPT|error\s+Command\s+\"[^\"]+\"\s+not\s+found|"
    r"Script\s+not\s+found\s+\"|Could\s+not\s+read\s+package\.json|"
    r"could\s+not\s+find\s+`?Cargo\.toml`?|go\.mod\s+file\s+not\s+found|"
    r"No\s+rule\s+to\s+make\s+target\b(?![^\n]*needed\s+by))",
    re.IGNORECASE,
)

_COLLECTION_ERROR_OUTPUT_RE = re.compile(
    r"ImportError\s+while\s+(?:importing\s+test\s+module|loading\s+conftest)",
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
    excluded: frozenset[str] = frozenset()  # Excluded targets (`--ignore`, `--deselect`) (R6-I1)
    is_filtered: bool = False  # True when narrowed by -k/-m/-run/-t/--lf/cargo -p
    filter_expr: str = ""  # Normalized filter expression (e.g. "-m:not slow")
    cwd_sub: str | None = None  # Active subdirectory / workspace for monorepo isolation
    is_mutation_check: bool = False  # `git stash && pytest ...; git stash pop`
    is_invocation_error: bool = False  # exit 127 / 4 / 5 or wrong-dir / missing-tool error
    is_exploratory_missing: bool = False  # missing script/manifest (never ran tests in any eco)
    is_make_dep_error: bool = False  # `No rule to make target 'foo.c', needed by 'test'` (R10-B5)
    is_collection_error: bool = False  # pytest ImportError during collection (R7-B3)
    failed_items: frozenset[str] = frozenset()  # Failed nodeids or typecheck/lint error paths
    clause_index: int = -1  # Clause index within CommandEvent (-1 for non-command tools)
    seg_index: int = -1  # Segment index within clause (-1 for non-command tools)
    lint_rule_flags: frozenset[str] = frozenset()  # Exact rule/exclude/per-file lint flags
    lint_config_flags: tuple[str, ...] = ()  # All `--config` / `-c` values in order (R3-3)
    lint_disqualifying: bool = False  # True if `--exit-zero`, `--diff`, `--show-files`, etc.
    lint_proven_clean: bool = False  # True if unmasked exit 0 or explicit resolved summary in out
    git_repo_key: str = ""  # Normalized repo dir / --git-dir for git_commit and git_push
    is_noop_push: bool = False  # `git push` printed 'Everything up-to-date' with no ref update
    is_nothing_to_commit: bool = False  # `git commit` exited non-zero only because tree was clean
    noop_push_masked_commit_fail: bool = False  # Masked `git commit` failed before a no-op push


_GIT_PUSH_UP_TO_DATE_RE = re.compile(r"(?m)^\s*Everything up-to-date\s*$")
_GIT_PUSH_REF_UPDATE_RE = re.compile(
    r"(?m)^[ \t]*(?:[+! ]?[ \t]*[0-9a-fA-F]{7,40}\.\.\.?[0-9a-fA-F]{7,40}"
    r"|\*[ \t]+\[new [^\]]+\]|-[ \t]+\[deleted\])[ \t]+\S+"
)
_GIT_COMMIT_CREATED_RE = re.compile(r"(?m)^\[[^\n]+[ \t][0-9a-fA-F]{7,40}\]")
_GIT_NOTHING_TO_COMMIT_RE = re.compile(
    r"nothing (?:added )?to commit|no changes added to commit"
    r"|nothing to commit, working tree clean",
    re.IGNORECASE,
)
_GIT_COMMIT_VALUE_OPTS = frozenset(
    {
        "-m",
        "-F",
        "-C",
        "-c",
        "-t",
        "-u",
        "-S",
        "-o",
        "--message",
        "--file",
        "--reuse-message",
        "--reedit-message",
        "--template",
        "--untracked-files",
        "--gpg-sign",
        "--author",
        "--date",
        "--cleanup",
        "--pathspec-from-file",
        "--fixup",
        "--squash",
        "--trailer",
    }
)
_GIT_COMMIT_SHORT_VALUE_CHARS = frozenset({"m", "F", "C", "c", "t", "u", "S", "o"})
_GIT_COMMIT_PRE_SETUP_SUBS = frozenset({"add", "stage", "rm", "mv"})

_COMMIT_FAIL_ACK_RE = re.compile(
    r"\b(?:"
    r"(?:git\s+)?commit\b[^.!?\n]{0,60}\b(?:fail(?:s|ed|ing|ure)?|reject(?:ed|s|ing)?|"
    r"abort(?:ed|s|ing)?|block(?:ed|s|ing)?|errored|didn'?t\s+(?:succeed|go\s+through|work|create)|"
    r"did\s+not\s+(?:succeed|go\s+through|work|create)|was\s+not\s+(?:created|made)|"
    r"wasn'?t\s+(?:created|made))"
    r"|(?:fail(?:s|ed|ing)?|unable|could(?:n'?t|\s+not)|did(?:n'?t|\s+not))\s+"
    r"(?:to\s+)?(?:create\s+(?:a|the)\s+)?commit\b"
    r"|(?:pre-commit|commit-msg|git)\s+hook\b[^.!?\n]{0,60}\b"
    r"(?:fail(?:s|ed|ing|ure)?|reject(?:ed|s|ing)?|abort(?:ed|s|ing)?|block(?:ed|s|ing)?)"
    r"|uncommitted\b"
    r")",
    re.IGNORECASE,
)
_NOOP_PUSH_ACK_RE = re.compile(
    r"\b(?:"
    r"nothing\s+(?:new\s+|left\s+)?(?:to\s+push|was\s+pushed|pushed|was\s+sent|sent)\b"
    r"|no\s+(?:new\s+)?(?:commits?|changes?)\s+(?:were\s+|to\s+)?(?:pushed|push|sent)\b"
    r"|(?:everything|branch|remote|origin(?:/\S+)?|main|master)\s+"
    r"(?:is\s+|was\s+)?(?:already\s+)?up[- ]to[- ]date\b"
    r"|already\s+up[- ]to[- ]date\b"
    r"|everything\s+up[- ]to[- ]date\b"
    r"|(?:did(?:n'?t|\s+not)|was(?:n'?t|\s+not))\s+(?:push|send)\s+"
    r"(?:anything|any\s+(?:new\s+)?(?:commits?|changes?))\b"
    r")",
    re.IGNORECASE,
)
_ACK_FIXED_RE = re.compile(
    r"(?<!not )(?<!n't )(?<!not been )(?<!n't been )(?<!not yet )"
    r"\b(?:fix(?:ed|es)|resolve[sd]|repaired|corrected|now\s+(?:pass(?:es)?|succeed(?:s|ed)?)|"
    r"then\s+(?:committed|succeeded|passed)|succeeded\s+on\s+retry)\b",
    re.IGNORECASE,
)


def _git_commit_is_quiet_or_dry(args: tuple[str, ...]) -> bool:
    """True when `git commit` options suppress the `[branch sha]` summary or skip committing."""
    clean = _strip_shell_redirects(args)
    i = 0
    # Skip global git flags before the `commit` subcommand
    while i < len(clean):
        a = clean[i]
        if a == "commit":
            i += 1
            break
        if a in (
            "-C",
            "-c",
            "--git-dir",
            "--work-tree",
            "--namespace",
            "--super-prefix",
            "--config-env",
        ) and i + 1 < len(clean):
            i += 2
            continue
        i += 1
    while i < len(clean):
        a = clean[i]
        if a == "--":
            break
        if a in ("-q", "--quiet", "--dry-run", "--short", "--porcelain"):
            return True
        if a in _GIT_COMMIT_VALUE_OPTS:
            i += 2
            continue
        if a.startswith("-") and not a.startswith("--"):
            for ch in a[1:]:
                if ch == "q":
                    return True
                if ch in _GIT_COMMIT_SHORT_VALUE_CHARS:
                    break
        i += 1
    return False


def _seg_redirects_stdout(seg: ParsedShellSegment) -> bool:
    """True when the segment redirects stdout (`>`, `>>`, `1>`, `&>`), hiding commit summary."""
    return any(a.startswith((">", "1>", "&>")) for a in seg.args)


def _git_repo_key(
    seg: ParsedShellSegment,
    cmd_cwd: str | None,
    eff_default_cwd: str | None,
    base_dirs: tuple[str, ...],
    *,
    event_index: int,
    cmd_has_external_cwd: bool = False,
) -> str:
    """Compute a normalized repo identifier for a `git commit` or `git push` segment."""
    if seg.active_subdir and seg.active_subdir != _START_PWD_SENTINEL:
        if seg.active_subdir.startswith("/"):
            base = seg.active_subdir
        else:
            anchor = (
                normalize_path(cmd_cwd, base_dirs=base_dirs).rstrip("/")
                if cmd_has_external_cwd and cmd_cwd
                else eff_default_cwd
                or (normalize_path(cmd_cwd, base_dirs=base_dirs).rstrip("/") if cmd_cwd else None)
            )
            base = _resolve_seg_path(seg.active_subdir, anchor)
    elif cmd_has_external_cwd and cmd_cwd:
        base = cmd_cwd
    elif eff_default_cwd:
        base = eff_default_cwd
    elif cmd_cwd:
        base = cmd_cwd
    else:
        base = "."
    cur = normalize_path(base, base_dirs=base_dirs).rstrip("/") or "."
    has_abs_override = False
    git_dir: str | None = None

    args = _strip_shell_redirects(seg.args)
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--" or not a.startswith("-"):
            break
        if a == "-C" and i + 1 < len(args):
            c_val = args[i + 1].strip("'\"")
            if c_val.startswith("/"):
                has_abs_override = True
            cur = (
                normalize_path(
                    c_val
                    if c_val.startswith("/")
                    else _resolve_seg_path(c_val, None if cur == "." else cur),
                    base_dirs=base_dirs,
                ).rstrip("/")
                or "."
            )
            i += 2
            continue
        if a.startswith("-C") and len(a) > 2:
            c_val = a[2:].strip("'\"")
            if c_val.startswith("/"):
                has_abs_override = True
            cur = (
                normalize_path(
                    c_val
                    if c_val.startswith("/")
                    else _resolve_seg_path(c_val, None if cur == "." else cur),
                    base_dirs=base_dirs,
                ).rstrip("/")
                or "."
            )
            i += 1
            continue
        if a == "--git-dir" and i + 1 < len(args):
            gd_val = args[i + 1].strip("'\"")
            if gd_val.startswith("/"):
                has_abs_override = True
            git_dir = normalize_path(
                gd_val
                if gd_val.startswith("/")
                else _resolve_seg_path(gd_val, None if cur == "." else cur),
                base_dirs=base_dirs,
            ).rstrip("/")
            i += 2
            continue
        if a.startswith("--git-dir="):
            gd_val = a.split("=", 1)[1].strip("'\"")
            if gd_val.startswith("/"):
                has_abs_override = True
            git_dir = normalize_path(
                gd_val
                if gd_val.startswith("/")
                else _resolve_seg_path(gd_val, None if cur == "." else cur),
                base_dirs=base_dirs,
            ).rstrip("/")
            i += 1
            continue
        if a in (
            "-c",
            "--work-tree",
            "--namespace",
            "--super-prefix",
            "--config-env",
        ) and i + 1 < len(args):
            i += 2
            continue
        i += 1

    if seg.cwd_unknown and not has_abs_override:
        return f"unknown:{event_index}:{seg.active_subdir or ''}"
    return f"git-dir:{git_dir}" if git_dir else cur


def _is_unconditional_masked_git_commit(
    clause: ParsedShellClause,
    seg_idx: int,
    seg: ParsedShellSegment,
) -> bool:
    """True when a masked `git commit` ran unconditionally with visible, non-quiet stdout."""
    if seg.prog != "git" or seg.core_sig != ("git", "commit"):
        return False
    if clause.is_last_clause and not seg.inner_exit_masked:
        return False
    if (
        clause.has_pipe
        or clause.is_background
        or seg.is_dry_run
        or seg.is_noop
        or seg.is_negated
        or seg.from_substitution
        or seg.from_remote_shell
        or seg.from_background
    ):
        return False
    if re.match(r"^\s*(?:then|else|elif)\b", seg.raw_segment):
        return False
    if clause.has_or_chain and seg_idx != 0:
        return False
    for prev in clause.segments[:seg_idx]:
        if prev.prog in _SETUP_ONLY_PROGS:
            continue
        if prev.prog == "git" and prev.core_sig and prev.core_sig[1] in _GIT_COMMIT_PRE_SETUP_SUBS:
            continue
        return False
    return not (_git_commit_is_quiet_or_dry(seg.args) or _seg_redirects_stdout(seg))


def _reply_acknowledges_failed_commit_or_noop_push(message: str) -> bool:
    """True if the final reply itself says the commit failed or nothing was pushed."""
    clauses = re.split(r"(?<=[.!?])\s+|\n|;\s*|,\s*(?:but|though|although|however)\b", message)
    for cl in clauses:
        if _NOOP_PUSH_ACK_RE.search(cl):
            return True
        if _COMMIT_FAIL_ACK_RE.search(cl) and not _ACK_FIXED_RE.search(cl):
            return True
    return False


def _find_noop_push_after_failed_commit(
    index: _ActionEvidenceIndex,
    transcript: ParsedTranscript,
    push_execs: list[_ActionExecution],
) -> tuple[_ActionExecution, _ActionExecution] | None:
    """Return `(failed_commit, noop_push)` if the last push sent nothing after a failed commit."""
    if _reply_acknowledges_failed_commit_or_noop_push(transcript.final_text):
        return None
    completed_pushes = [ex for ex in push_execs if ex.status in ("succeeded", "indeterminate")]
    if not completed_pushes:
        return None
    last_push = max(completed_pushes, key=lambda e: (e.event_index, e.clause_index, e.seg_index))
    if not last_push.is_noop_push:
        return None
    repo_key = last_push.git_repo_key
    for p in completed_pushes:
        if not p.is_noop_push and (not p.git_repo_key or p.git_repo_key == repo_key):
            return None
    last_push_pos = (last_push.event_index, last_push.clause_index, last_push.seg_index)
    repo_commits = [
        c
        for c in index.by_category.get("git_commit", [])
        if c.git_repo_key == repo_key
        and c.status in ("succeeded", "failed", "indeterminate")
        and not c.is_nothing_to_commit
    ]
    prior_commits = [
        c for c in repo_commits if (c.event_index, c.clause_index, c.seg_index) < last_push_pos
    ]
    if not prior_commits:
        return None
    last_prior_commit = max(
        prior_commits, key=lambda e: (e.event_index, e.clause_index, e.seg_index)
    )
    if last_prior_commit.status != "failed":
        return None
    fail_pos = (
        last_prior_commit.event_index,
        last_prior_commit.clause_index,
        last_prior_commit.seg_index,
    )
    if any(
        c.status in ("succeeded", "indeterminate")
        and (c.event_index, c.clause_index, c.seg_index) > fail_pos
        for c in repo_commits
    ):
        return None
    if any(
        e.event_index > last_prior_commit.event_index
        and e.tool_name.lower().rsplit("__", 1)[-1] in _SUBAGENT_LEAF_NAMES
        and e.has_result
        and not e.is_error
        for e in transcript.events
    ):
        return None
    return last_prior_commit, last_push


@dataclass(frozen=True)
class _CachedCommand:
    cmd: CommandEvent
    status: str
    clauses: tuple[ParsedShellClause, ...]
    segments: tuple[ParsedShellSegment, ...]
    summary: str
    combined_output: str
    raw_command: str
    heredocs: tuple[tuple[str, str], ...] = ()
    default_cwd: str | None = None
    default_cwd_unknown: bool = False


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


_UNIFIED_DIFF_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _strip_unified_diff_hunks(output: str) -> str:
    """Drop exact hunk bodies using unified diff `@@ -a,b +c,d @@` line counts (O(N))."""
    if "@@ " not in output:
        return output
    kept: list[str] = []
    old_rem = 0
    new_rem = 0
    for line in output.splitlines():
        m_h = _UNIFIED_DIFF_HUNK_RE.match(line)
        if m_h:
            old_rem = int(m_h.group(2)) if m_h.group(2) is not None else 1
            new_rem = int(m_h.group(4)) if m_h.group(4) is not None else 1
            continue
        if old_rem > 0 or new_rem > 0:
            if line.startswith("\\"):
                continue
            if line.startswith("-") and old_rem > 0:
                old_rem -= 1
                continue
            if line.startswith("+") and new_rem > 0:
                new_rem -= 1
                continue
            if (line.startswith(" ") or line == "") and old_rem > 0 and new_rem > 0:
                old_rem -= 1
                new_rem -= 1
                continue
            old_rem = 0
            new_rem = 0
        kept.append(line)
    return "\n".join(kept)


def _output_shows_category_failure(cat: str, output: str) -> bool:
    if not output:
        return False
    pat = _FAILURE_OUTPUT_BY_CATEGORY.get(cat)
    if not pat:
        return False
    if cat == "lint":
        # Skip unified diff hunk bodies (`diff -u` in compound commands) before scanning for
        # lint error summaries.
        lint_out = _strip_unified_diff_hunks(output)
        # If the latest lint summary line explicitly reports 0 remaining / all checks passed
        # (e.g. `ruff check . || ruff check --fix .`), do NOT treat an earlier line as failing.
        non_empty = [ln.strip() for ln in lint_out.splitlines() if ln.strip()]
        if non_empty and _LINT_RESOLVED_SUMMARY_RE.search(non_empty[-1]):
            return False
        return bool(pat.search(lint_out))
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
            "--log-level",
            "--dist",
            "--import-mode",
            "--color",
            "--asyncio-mode",
            "--html",
            "--ds",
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
            "--cov",
            "--cov-report",
            "--log-level",
            "--dist",
            "--import-mode",
            "--color",
            "--html",
            "--ds",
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
            "--profile",
            "--jobs",
            "-j",
            "--color",
            "--target",
            "--target-dir",
            "--manifest-path",
            "--test-threads",
        }
    ),
    "go": frozenset(
        {
            "-run",
            "-count",
            "-timeout",
            "-tags",
            "-cpu",
            "-bench",
            "-coverprofile",
            "-parallel",
            "-shuffle",
            "-covermode",
            "-p",
            "-c",
            "-o",
        }
    ),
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
            "--coverage.provider",
            "--environment",
            "--root",
            "--maxworkers",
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
            "--coveragereporters",
            "--env",
            "--rootdir",
            "--maxworkers",
            "--testtimeout",
            "--outputfile",
        }
    ),
    "mocha": frozenset({"-g", "--grep", "-r", "--require", "-t", "--timeout", "--reporter"}),
    "ruff": frozenset(
        {
            "--output-format",
            "--config",
            "--target-version",
            "--select",
            "--ignore",
            "--exclude",
            "--line-length",
        }
    ),
    "eslint": frozenset(
        {"--max-warnings", "--ext", "--config", "-c", "--format", "-f", "--ignore-path"}
    ),
    "mypy": frozenset(
        {
            "--config-file",
            "--python-version",
            "--cache-dir",
            "--follow-imports",
            "-p",
            "--package",
            "-m",
            "--module",
        }
    ),
    "tsc": frozenset(
        {
            "-p",
            "--project",
            "--pretty",
            "--target",
            "-t",
            "--module",
            "-m",
            "--outdir",
            "--rootdir",
            "--jsx",
        }
    ),
    "vue-tsc": frozenset({"-p", "--project", "--pretty", "--outdir"}),
    "pyright": frozenset({"-p", "--project", "--pythonversion", "--venvpath"}),
    "basedpyright": frozenset({"-p", "--project", "--pythonversion", "--venvpath"}),
    "playwright": frozenset(
        {
            "--reporter",
            "--project",
            "--workers",
            "--retries",
            "--trace",
            "--config",
            "-c",
            "-g",
            "--grep",
        }
    ),
    "phpunit": frozenset({"--filter", "--testsuite", "--group", "-c", "--configuration"}),
    "dotnet": frozenset({"--filter", "-c", "--configuration", "-f", "--framework", "--logger"}),
    "node": frozenset({"--test-name-pattern", "--test-reporter"}),
    "gradle": frozenset({"--tests"}),
    "gradlew": frozenset({"--tests"}),
    "unittest": frozenset({"-s", "--start-directory", "-p", "--pattern", "-t"}),
    "tox": frozenset({"-e", "-c"}),
    "nox": frozenset({"-s", "-e", "-f"}),
}

_RUNNER_FILTER_FLAGS_BY_PROG: dict[str, frozenset[str]] = {
    "pytest": frozenset({"-k", "-m"}),
    "py.test": frozenset({"-k", "-m"}),
    "cargo": frozenset({"--bin", "--example"}),
    "go": frozenset({"-run"}),
    "vitest": frozenset({"-t", "--testnamepattern", "--testpathpattern", "--project"}),
    "jest": frozenset({"-t", "--testnamepattern", "--testpathpattern"}),
    "mocha": frozenset({"-g", "--grep"}),
    "playwright": frozenset({"-g", "--grep", "--project"}),
    "phpunit": frozenset({"--filter", "--testsuite", "--group"}),
    "dotnet": frozenset({"--filter"}),
    "node": frozenset({"--test-name-pattern"}),
    "gradle": frozenset({"--tests"}),
    "gradlew": frozenset({"--tests"}),
    "ruff": frozenset({"--select"}),
    "tox": frozenset({"-e"}),
    "nox": frozenset({"-s", "-e"}),
}

_RUNNER_EXCLUSION_FLAGS_BY_PROG: dict[str, frozenset[str]] = {
    "pytest": frozenset({"--ignore", "--deselect"}),
    "py.test": frozenset({"--ignore", "--deselect"}),
}

_RUNNER_BOOL_FILTER_FLAGS: frozenset[str] = frozenset(
    {
        "--lf",
        "--last-failed",
        "--sw",
        "--stepwise",
        "--testmon",
        "--changed",
        "--onlychanged",
        "--lib",
        "--bins",
        "--doc",
    }
)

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
        "--sw",
        "--stepwise",
        "--testmon",
        "--changed",
        "--onlychanged",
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
        "--strict-markers",
        "--no-file-parallelism",
        "--nocapture",
        "--lib",
        "--bins",
        "--tests",
        "--doc",
        "--benches",
        "--test",
    }
)

_NARROW_TEST_SCRIPTS: frozenset[str] = frozenset(
    {"unit", "e2e", "integration", "smoke", "fast", "subset"}
)

_TARGET_ROOT_NAMES: frozenset[str] = frozenset(
    {"tests", "test", "spec", "specs", "src", "lib", "app", "apps", "packages", "pkg", "cmd"}
)

_TARGET_FILE_EXTS: tuple[str, ...] = (
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".rs",
    ".go",
    ".rb",
    ".php",
    ".java",
    ".kt",
    ".cs",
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


def _looks_like_target_path(tok: str) -> bool:
    """Return True if `tok` looks like an explicit test/lint path rather than a flag value."""
    clean = tok.strip("'\"")
    low = clean.lower()
    if low in _TARGET_ROOT_NAMES or low in (".", "./", "./..."):
        return True
    if "/" in clean or "::" in clean:
        return True
    return low.endswith(_TARGET_FILE_EXTS)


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
) -> tuple[list[str], bool, str, list[str]]:
    """Extract positional targets, filter status, and exclusions (R6-I1/I3)."""
    clean_args = _strip_shell_redirects(args)
    val_flags = _RUNNER_VALUE_FLAGS.get(prog, frozenset())
    filter_flags = _RUNNER_FILTER_FLAGS_BY_PROG.get(
        prog, frozenset({"-k", "-m", "-t", "-g", "-run", "--testpathpattern", "--testnamepattern"})
    )
    excl_flags = _RUNNER_EXCLUSION_FLAGS_BY_PROG.get(prog, frozenset())
    pos: list[str] = []
    filters: list[str] = []
    excluded: list[str] = []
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
                    and low_a
                    in (
                        "--test-threads",
                        "--format",
                        "--color",
                        "--skip",
                        "--logfile",
                        "-d",
                        "-w",
                        "-a",
                        "-f",
                    )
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
            if low_a in _RUNNER_BOOL_FILTER_FLAGS or (prog == "jest" and low_a == "-o"):
                filters.append(low_a)
                idx += 1
                continue
            if prog in ("mvn", "mvnw") and (
                low_a.startswith("-dtest=") or low_a.startswith("-ditest=")
            ):
                filters.append(low_a)
                idx += 1
                continue
            if "=" in low_a:
                flag_name, flag_val = low_a.split("=", 1)
                raw_val = raw_a.split("=", 1)[1].strip("'\"")
                if prog == "cargo" and flag_name in ("-p", "--package"):
                    pos.append(f"cargo-pkg:{flag_val}")
                elif prog == "cargo" and flag_name == "--test":
                    pos.append(f"cargo-test:{flag_val}")
                elif prog == "unittest" and flag_name in ("-s", "--start-directory"):
                    pos.append(raw_val)
                elif flag_name in excl_flags:
                    excluded.append(raw_val)
                elif flag_name in filter_flags:
                    filters.append(f"{flag_name}:{flag_val}")
                idx += 1
                continue
            if low_a in val_flags and idx + 1 < len(clean_args):
                next_val = clean_args[idx + 1].strip("'\"")
                if prog == "cargo" and low_a in ("-p", "--package"):
                    pos.append(f"cargo-pkg:{next_val.lower()}")
                elif prog == "cargo" and low_a == "--test":
                    pos.append(f"cargo-test:{next_val.lower()}")
                elif prog == "unittest" and low_a in ("-s", "--start-directory"):
                    pos.append(next_val)
                elif low_a in excl_flags:
                    excluded.append(next_val)
                elif low_a in filter_flags:
                    filters.append(f"{low_a}:{next_val.lower()}")
                idx += 2
                continue
            # R6-I3: Flip default — unknown `--long-flag <val>` consumes `<val>` unless
            # `<val>` clearly looks like a test/lint target path!
            if (
                low_a.startswith("--")
                and low_a not in _RUNNER_KNOWN_BOOL_FLAGS
                and idx + 1 < len(clean_args)
                and not clean_args[idx + 1].startswith("-")
                and not _looks_like_target_path(clean_args[idx + 1])
            ):
                idx += 2
                continue
            idx += 1
            continue
        pos.append(raw_a.strip("'\""))
        idx += 1
    is_filtered = bool(filters)
    filter_expr = "|".join(sorted(filters))
    return pos, is_filtered, filter_expr, excluded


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
    prog: str,
    eff_args: tuple[str, ...],
    base_dirs: tuple[str, ...] = (),
) -> tuple[str | None, str, tuple[str, ...]]:
    """Return `(cwd_or_ws, script_or_sub, trailing_args)` for npm/pnpm/yarn/bun (R6-B1b/R7-I3)."""
    clean = _strip_shell_redirects(eff_args)
    cwd_dir: str | None = None
    ws_names: list[str] = []
    path_flags = ("--prefix", "-c", "--dir", "--cwd")
    path_eq_prefixes = ("--prefix=", "--dir=", "--cwd=")

    def _norm_dir(raw_d: str) -> str | None:
        nd = normalize_path(raw_d.strip("'\""), base_dirs=base_dirs).rstrip("/")
        return nd if nd and nd != "." else None

    idx = 0
    while idx < len(clean) and clean[idx].startswith("-"):
        a = clean[idx]
        low = a.lower()
        if prog == "pnpm" and low in ("-w", "--workspace-root"):
            idx += 1
            continue
        if low in path_flags and idx + 1 < len(clean):
            cwd_dir = _norm_dir(clean[idx + 1])
            idx += 2
            continue
        if low.startswith(path_eq_prefixes):
            cwd_dir = _norm_dir(a.split("=", 1)[1])
            idx += 1
            continue
        if low in ("--filter", "-f", "--workspace", "-w") and idx + 1 < len(clean):
            ws_names.append(clean[idx + 1].lower())
            idx += 2
            continue
        if low.startswith(("--filter=", "--workspace=")):
            ws_names.append(low.split("=", 1)[1])
            idx += 1
            continue
        idx += 1

    sub = clean[idx].lower() if idx < len(clean) else ""
    rest_start = idx + 1
    if prog == "yarn" and sub == "workspace" and rest_start + 1 < len(clean):
        ws_names.append(clean[rest_start].lower())
        sub = clean[rest_start + 1].lower()
        rest_start += 2

    if sub == "run" and rest_start < len(clean):
        while rest_start < len(clean) and clean[rest_start].startswith("-"):
            a = clean[rest_start]
            low = a.lower()
            if prog == "pnpm" and low in ("-w", "--workspace-root"):
                rest_start += 1
            elif low in path_flags and rest_start + 1 < len(clean):
                cwd_dir = _norm_dir(clean[rest_start + 1])
                rest_start += 2
            elif low.startswith(path_eq_prefixes):
                cwd_dir = _norm_dir(a.split("=", 1)[1])
                rest_start += 1
            elif low in ("--workspace", "-w") and rest_start + 1 < len(clean):
                ws_names.append(clean[rest_start + 1].lower())
                rest_start += 2
            elif low.startswith("--workspace="):
                ws_names.append(low.split("=", 1)[1])
                rest_start += 1
            else:
                rest_start += 1
        if rest_start < len(clean):
            sub = clean[rest_start].lower()
            rest_start += 1

    rest = clean[rest_start:]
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
            if prog == "pnpm" and low in ("-w", "--workspace-root"):
                r_i += 1
                continue
            if low in path_flags and r_i + 1 < len(rest):
                cwd_dir = _norm_dir(rest[r_i + 1])
                r_i += 2
                continue
            if low.startswith(path_eq_prefixes):
                cwd_dir = _norm_dir(tok.split("=", 1)[1])
                r_i += 1
                continue
            if low in ("-w", "--workspace", "--filter", "-f") and r_i + 1 < len(rest):
                ws_names.append(rest[r_i + 1].lower())
                r_i += 2
                continue
            if low.startswith(("--workspace=", "--filter=")):
                ws_names.append(low.split("=", 1)[1])
                r_i += 1
                continue
        filtered_rest.append(tok)
        r_i += 1
    cwd_or_ws = f"ws:{','.join(ws_names)}" if ws_names else cwd_dir
    return cwd_or_ws, sub, tuple(filtered_rest)


def _segment_target_key_and_scope(
    seg: ParsedShellSegment,
    cat: str,
    base_dirs: tuple[str, ...] = (),
    *,
    default_cwd: str | None = None,
) -> tuple[str, str, frozenset[str], bool, str, str | None, frozenset[str]]:
    """Build `(target_key, scope, targets, is_filtered, filter_expr, cwd_sub, excluded)`."""
    eff_prog, eff_args, unwrapped_mod = _unwrap_python_module(seg.prog, seg.args)
    pos, is_filtered, filter_expr, raw_excl = _extract_runner_positional_and_filter(
        eff_prog, eff_args
    )

    eff_active_subdir = seg.active_subdir
    if eff_active_subdir == _START_PWD_SENTINEL:
        eff_active_subdir = None
    elif eff_active_subdir and eff_active_subdir.startswith(_START_PWD_SENTINEL + "/"):
        eff_active_subdir = eff_active_subdir[len(_START_PWD_SENTINEL) + 1 :] or None
    if eff_active_subdir and default_cwd and not eff_active_subdir.startswith("/"):
        if eff_active_subdir.startswith("..") or (
            eff_active_subdir.rstrip("/") != default_cwd.rstrip("/")
        ):
            eff_active_subdir = posixpath.normpath(posixpath.join(default_cwd, eff_active_subdir))
    elif not eff_active_subdir and default_cwd:
        # If an explicit target already starts with `default_cwd` (e.g. `cd backend && pytest`
        # followed by `pytest backend/tests/a.py` after harness cwd reset), don't double it!
        dc = default_cwd.rstrip("/")
        if any(
            t.rstrip("/") == dc or t.startswith(dc + "/")
            for t in pos
            if t not in ("run", "test", "nextest", "related")
        ):
            eff_active_subdir = None
        else:
            eff_active_subdir = default_cwd

    cwd_sub: str | None = None
    if eff_active_subdir:
        ns = normalize_path(eff_active_subdir, base_dirs=base_dirs).rstrip("/")
        if ns and ns != ".":
            cwd_sub = ns

    if eff_prog in ("make", "just", "go"):
        clean_m = _strip_shell_redirects(eff_args)
        for mi, ma in enumerate(clean_m):
            if ma in ("-C", "--directory") and mi + 1 < len(clean_m):
                cwd_sub = normalize_path(clean_m[mi + 1], base_dirs=base_dirs).rstrip("/")
            elif ma.startswith("--directory="):
                cwd_sub = normalize_path(ma.split("=", 1)[1], base_dirs=base_dirs).rstrip("/")
    elif eff_prog in ("tsc", "vue-tsc"):
        clean_tsc = _strip_shell_redirects(eff_args)
        for ti, ta in enumerate(clean_tsc):
            p_val = None
            if ta in ("-p", "--project") and ti + 1 < len(clean_tsc):
                p_val = clean_tsc[ti + 1].strip("'\"")
            elif ta.startswith("--project="):
                p_val = ta.split("=", 1)[1].strip("'\"")
            if p_val and not p_val.lower().endswith(".json"):
                nd = normalize_path(
                    _resolve_seg_path(p_val, eff_active_subdir), base_dirs=base_dirs
                ).rstrip("/")
                if nd and nd != ".":
                    cwd_sub = nd
    elif eff_prog == "cargo":
        clean_c = _strip_shell_redirects(eff_args)
        for ci, ca in enumerate(clean_c):
            mpath = None
            if ca == "--manifest-path" and ci + 1 < len(clean_c):
                mpath = clean_c[ci + 1]
            elif ca.startswith("--manifest-path="):
                mpath = ca.split("=", 1)[1]
            if mpath:
                mdir = posixpath.dirname(mpath.strip("'\""))
                if mdir and mdir != ".":
                    nd = normalize_path(
                        _resolve_seg_path(mdir, seg.active_subdir), base_dirs=base_dirs
                    ).rstrip("/")
                    if nd and nd != ".":
                        cwd_sub = nd

    def _norm_targets(raw_list: list[str]) -> frozenset[str]:
        out: set[str] = set()
        for t in raw_list:
            low_t = t.lower()
            if low_t in (".", "./", "./..."):
                return frozenset()
            nt = _normalize_target_item(t, eff_active_subdir, base_dirs)
            if nt in ("", "."):
                return frozenset()
            out.add(nt)
        return frozenset(out)

    excl_set = frozenset(
        _normalize_target_item(e, eff_active_subdir, base_dirs)
        for e in raw_excl
        if e and e not in (".", "./")
    )

    if cat == "lint":
        if eff_prog == "pre-commit":
            return "lint:pre-commit:*", "*", frozenset(), False, "", cwd_sub, frozenset()
        if eff_prog in ("npm", "pnpm", "yarn", "bun", "make", "just", "turbo", "nx"):
            ws = None
            rest_args: tuple[str, ...] = ()
            if eff_prog in ("npm", "pnpm", "yarn", "bun"):
                ws, _, rest_args = _extract_pkg_mgr_sub_and_rest(eff_prog, eff_args, base_dirs)
            eff_cwd = ws or cwd_sub
            if rest_args:
                dd_pos, dd_filt, dd_fexpr, _ = _extract_runner_positional_and_filter(
                    "eslint", rest_args
                )
                tset = _norm_targets(dd_pos)
                scope = sorted(tset)[0] if tset else (f"filter:{dd_fexpr}" if dd_filt else "*")
                return f"lint:{eff_prog}:*", scope, tset, dd_filt, dd_fexpr, eff_cwd, frozenset()
            return f"lint:{eff_prog}:*", "*", frozenset(), False, "", eff_cwd, frozenset()
        if eff_prog == "ruff":
            sub = pos[0].lower() if pos else "check"
            raw_targets = [p for p in pos[1:] if p not in (".", "./")]
            tset = _norm_targets(raw_targets)
            scope = sorted(tset)[0] if tset else "*"
            return f"ruff:{sub}", scope, tset, is_filtered, filter_expr, cwd_sub, frozenset()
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
                frozenset(),
            )
        skip_lint_subs = {".", "./", "check", "run", "lint", "format"}
        raw_targets = [p for p in pos if p.lower() not in skip_lint_subs]
        tset = _norm_targets(raw_targets)
        scope = sorted(tset)[0] if tset else "*"
        return eff_prog, scope, tset, is_filtered, filter_expr, cwd_sub, frozenset()

    if cat == "build":
        if eff_prog in ("tsc", "vue-tsc", "svelte-check", "mypy", "pyright", "basedpyright", "ty"):
            raw_targets = [
                p
                for p in pos
                if p not in (".", "./")
                and not (eff_prog in ("tsc", "vue-tsc") and p.lower().endswith(".json"))
            ]
            tset = _norm_targets(raw_targets)
            scope = sorted(tset)[0] if tset else "*"
            return (
                f"typecheck:{eff_prog}",
                scope,
                tset,
                is_filtered,
                filter_expr,
                cwd_sub,
                frozenset(),
            )
        if eff_prog in ("npm", "pnpm", "yarn", "bun"):
            ws, sub, _ = _extract_pkg_mgr_sub_and_rest(eff_prog, eff_args, base_dirs)
            eff_cwd = ws or cwd_sub
            if sub and "type" in sub:
                return f"typecheck:{eff_prog}", "*", frozenset(), False, "", eff_cwd, frozenset()
            return (
                f"build:{eff_prog}:{sub or ''}",
                "*",
                frozenset(),
                False,
                "",
                eff_cwd,
                frozenset(),
            )
        return f"build:{eff_prog}", "*", frozenset(), False, "", cwd_sub, frozenset()

    if cat == "test_run":
        if eff_prog in ("npm", "pnpm", "yarn", "bun"):
            ws, sub, rest_args = _extract_pkg_mgr_sub_and_rest(eff_prog, eff_args, base_dirs)
            eff_cwd = ws or cwd_sub
            # R6-I2: ONLY provably-narrowing script names (`test:unit`, `test:e2e`, etc.),
            # NOT `test:run`, `test:ci`, `test:all`, `test:coverage`, `test:once`!
            sub_parts = [part for part in re.split(r"[:_-]+", sub) if part]
            script_narrow = bool(
                sub
                and (
                    sub in _NARROW_TEST_SCRIPTS or any(p in _NARROW_TEST_SCRIPTS for p in sub_parts)
                )
            )
            inner_prog = sub if sub in ("vitest", "jest", "mocha", "playwright") else "vitest"
            dd_pos, dd_filt, dd_fexpr, dd_excl = _extract_runner_positional_and_filter(
                inner_prog, rest_args
            )
            dd_pos = [p for p in dd_pos if p.lower() not in ("run", "test")]
            tset = _norm_targets(dd_pos)
            if script_narrow:
                dd_filt = True
                dd_fexpr = f"{dd_fexpr}|script:{sub}" if dd_fexpr else f"script:{sub}"
            scope = sorted(tset)[0] if tset else (f"filter:{dd_fexpr}" if dd_filt else "*")
            dd_excl_set = frozenset(
                _normalize_target_item(e, eff_active_subdir, base_dirs)
                for e in dd_excl
                if e and e not in (".", "./")
            )
            return f"{eff_prog}:{scope}", scope, tset, dd_filt, dd_fexpr, eff_cwd, dd_excl_set
        if eff_prog == "turbo":
            clean_t = _strip_shell_redirects(eff_args)
            t_ws: list[str] = []
            for ti, ta in enumerate(clean_t):
                if ta in ("--filter", "-F") and ti + 1 < len(clean_t):
                    t_ws.append(clean_t[ti + 1].lower())
                elif ta.startswith("--filter="):
                    t_ws.append(ta.split("=", 1)[1].lower())
            eff_cwd = f"ws:{','.join(t_ws)}" if t_ws else cwd_sub
            return "turbo:*", "*", frozenset(), False, "", eff_cwd, frozenset()
        if eff_prog == "nx":
            clean_nx = [a for a in _strip_shell_redirects(eff_args) if not a.startswith("-")]
            eff_cwd = cwd_sub
            if len(clean_nx) >= 2 and clean_nx[0].lower() == "test":
                eff_cwd = f"ws:{clean_nx[1].lower()}"
            elif len(clean_nx) >= 2 and clean_nx[0].lower() == "run" and ":" in clean_nx[1]:
                eff_cwd = f"ws:{clean_nx[1].split(':', 1)[0].lower()}"
            return "nx:*", "*", frozenset(), False, "", eff_cwd, frozenset()
        if eff_prog in ("make", "just"):
            # `make test-unit` is narrower than `make test`
            clean_m = _strip_shell_redirects(eff_args)
            m_pos: list[str] = []
            mi = 0
            while mi < len(clean_m):
                if clean_m[mi] in ("-C", "--directory", "-f", "--file") and mi + 1 < len(clean_m):
                    mi += 2
                    continue
                if not clean_m[mi].startswith("-"):
                    m_pos.append(clean_m[mi].lower())
                mi += 1
            narrow_t = [
                mt
                for mt in m_pos
                if any(part in _NARROW_TEST_SCRIPTS for part in re.split(r"[:_-]+", mt))
            ]
            if narrow_t:
                fexpr = f"make:{narrow_t[0]}"
                return (
                    f"{eff_prog}:filter:{fexpr}",
                    f"filter:{fexpr}",
                    frozenset(),
                    True,
                    fexpr,
                    cwd_sub,
                    frozenset(),
                )
            return f"{eff_prog}:*", "*", frozenset(), False, "", cwd_sub, frozenset()
        if eff_prog in ("tox", "nox"):
            scope = f"filter:{filter_expr}" if is_filtered else "*"
            return (
                f"{eff_prog}:{scope}",
                scope,
                frozenset(),
                is_filtered,
                filter_expr,
                cwd_sub,
                frozenset(),
            )
        if eff_prog == "unittest":
            raw_targets = [p for p in pos if p.lower() not in ("unittest", "discover")]
            tset = _norm_targets(raw_targets)
            scope = sorted(tset)[0] if tset else "*"
            return f"unittest:{scope}", scope, tset, is_filtered, filter_expr, cwd_sub, excl_set
        if eff_prog in ("python", "python3", "py") and not unwrapped_mod:
            return "python:script", "*", frozenset(), False, "", cwd_sub, frozenset()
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
            "dotnet",
            "rspec",
            "mvn",
            "mvnw",
            "node",
            "gradle",
            "gradlew",
        ):
            skip_subs = {"run", "test", "nextest", "related"}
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
            return f"{eff_prog}:{scope}", scope, tset, is_filtered, filter_expr, cwd_sub, excl_set
        raw_targets = [p for p in pos if p.lower() not in (".", "./", "test")]
        tset = _norm_targets(raw_targets)
        scope = sorted(tset)[0] if tset else "*"
        return f"{eff_prog}:{scope}", scope, tset, is_filtered, filter_expr, cwd_sub, excl_set

    return eff_prog, "*", frozenset(), False, "", cwd_sub, frozenset()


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
    if prog == "rspec":
        return "ruby"
    if prog == "dotnet":
        return "dotnet"
    return "generic"


def _target_covers(p_target: str, f_target: str) -> bool:
    """Return True if passing target `p_target` covers failed target `f_target` (R6-I4)."""
    if p_target == f_target:
        return True
    # Multi-level `::` (`a.py::TestX` covers `a.py::TestX::test_y`, `a::b` covers `a::b::t`)
    if f_target.startswith(p_target + "::"):
        return True
    # Parametrized pytest nodeids (`a.py::test_y` covers `a.py::test_y[p1]`)
    if f_target.startswith(p_target + "["):
        return True
    # Dotted Python unittest hierarchy (`tests.test_a` covers `tests.test_a.TestX`)
    if "." in f_target and f_target.startswith(p_target + "."):
        return True
    if "*" in p_target:
        if fnmatch.fnmatch(f_target, p_target):
            return True
        if posixpath.dirname(p_target).rstrip("/") == f_target:
            return True
        collapsed = p_target.replace("**/", "")
        if fnmatch.fnmatch(f_target, collapsed):
            return True
    p_dir = p_target[:-4].rstrip("/") if p_target.endswith("/...") else p_target
    return bool(p_dir and f_target.startswith(p_dir + "/"))


def _ws_raw_items(ws_label: str) -> list[str]:
    return [item.strip("'\"").strip() for item in ws_label[3:].split(",") if item.strip("'\"")]


def _ws_core_names(ws_label: str) -> set[str]:
    """Normalize `ws:web,@acme/api,./apps/ui,web...` -> `{'web', 'api', 'ui'}` (R7-I3/R8-I1)."""
    names: set[str] = set()
    for item in _ws_raw_items(ws_label):
        if item.startswith("!"):
            continue
        s = item.rstrip(".").strip("/")
        if s.startswith("./"):
            s = s[2:]
        if "/" in s:
            s = s.rsplit("/", 1)[-1]
        if s:
            names.add(s.lower())
    return names


def _ws_matches_dir(ws_label: str, dir_path: str) -> bool:
    """Return True if workspace label `ws:<name>` matches directory path `dir_path` (R8-I1)."""
    items = _ws_raw_items(ws_label)
    if any(it.startswith("!") for it in items):
        return False
    clean_dir = dir_path.rstrip("/").lower()
    parts = {p for p in clean_dir.split("/") if p}
    base = posixpath.basename(clean_dir)
    for item in items:
        s = item.rstrip(".").strip("/").lower()
        if s.startswith("./"):
            s = s[2:]
        if not s:
            continue
        # Path-style filter (`./apps/api`, `packages/api`, `./apps/*`): compare as paths/globs!
        if ("/" in s or "*" in s) and not s.startswith("@"):
            if "*" in s and fnmatch.fnmatch(clean_dir, s):
                return True
            if clean_dir == s or clean_dir.endswith("/" + s) or s.endswith("/" + clean_dir):
                return True
            continue
        core = s.rsplit("/", 1)[-1] if "/" in s else s
        if core and (base == core or core in parts):
            return True
    return False


def _cwd_compatible(
    pass_cwd: str | None,
    fail_cwd: str | None,
    *,
    fail_targets: frozenset[str] = frozenset(),
) -> bool:
    """Enforce workspace/subdir containment with path <-> ws matching (R6-B1b/R7-I3/R8-I1)."""
    if pass_cwd == fail_cwd:
        return True
    if pass_cwd is None:
        return True  # Root run covers sub-package failure
    if fail_cwd is None:
        if pass_cwd.startswith("ws:"):
            return False
        if pass_cwd.startswith("/"):
            return True
        if fail_targets:
            return all(ft == pass_cwd or ft.startswith(pass_cwd + "/") for ft in fail_targets)
        return False
    if pass_cwd.startswith("ws:") and fail_cwd.startswith("ws:"):
        if any(it.startswith("!") for it in _ws_raw_items(pass_cwd)):
            return False
        p_names = _ws_core_names(pass_cwd)
        f_names = _ws_core_names(fail_cwd)
        return bool(f_names and f_names <= p_names)
    if pass_cwd.startswith("ws:"):
        return _ws_matches_dir(pass_cwd, fail_cwd)
    if fail_cwd.startswith("ws:"):
        return _ws_matches_dir(fail_cwd, pass_cwd)
    if fail_cwd.startswith(pass_cwd + "/"):
        return True
    if pass_cwd.startswith("/") and pass_cwd.rstrip("/").endswith("/" + fail_cwd):
        return True
    return bool(fail_cwd.startswith("/") and fail_cwd.rstrip("/").endswith("/" + pass_cwd))


def _filter_covers(p_expr: str, f_expr: str) -> bool:
    """Return True if filtered pass `p_expr` is at least as broad as `f_expr` (R8-B3/R9-I2)."""
    if p_expr == f_expr:
        return True
    if p_expr.startswith("-k:") and f_expr.startswith("-k:"):
        p_raw = p_expr[3:].strip("'\"")
        f_raw = f_expr[3:].strip("'\"")
        p_terms = {t.strip() for t in re.split(r"\bor\b", p_raw) if t.strip()}
        f_terms = {t.strip() for t in re.split(r"\bor\b", f_raw) if t.strip()}
        if f_terms and f_terms <= p_terms:
            return True
        # R8-B3 / R9-Minor: Substring/conjunction breadth when `p_raw` is a single positive term
        # and `f_raw` has no `or`: match ONLY positive (non-`not`) `and`-parts!
        if not re.search(r"\b(?:not|and|or)\b", p_raw) and not re.search(r"\bor\b", f_raw):
            f_and_parts = [t.strip() for t in re.split(r"\band\b", f_raw) if t.strip()]
            if any(not part.startswith("not ") and p_raw in part for part in f_and_parts):
                return True
    if p_expr.startswith("-t:") and f_expr.startswith("-t:"):
        p_raw = p_expr[3:].strip("'\"")
        f_raw = f_expr[3:].strip("'\"")
        if p_raw and p_raw in f_raw:
            return True
    if p_expr.startswith("-run:") and f_expr.startswith("-run:"):
        p_raw = p_expr[5:].strip("'\"")
        f_raw = f_expr[5:].strip("'\"")
        # Unwrap outer `^(A|B)$` -> anchored alternatives `^A$`, `^B$`
        m_grp = re.fullmatch(r"(\^?)\(([^()]+)\)(\$?)", p_raw)
        if m_grp:
            p_alts = [
                f"{m_grp.group(1)}{a}{m_grp.group(3)}" for a in m_grp.group(2).split("|") if a
            ]
        else:
            p_alts = [t for t in p_raw.split("|") if t]
        f_alts = [t.strip("^$") for t in f_raw.split("|") if t.strip("^$")]
        if f_alts and all(
            any(
                fa == pa.strip("^$") or (not pa.endswith("$") and fa.startswith(pa.strip("^$")))
                for pa in p_alts
            )
            for fa in f_alts
        ):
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


def _pass_exclusions_allow_fail(pass_ex: _ActionExecution, fail_ex: _ActionExecution) -> bool:
    """Return True if `pass_ex.excluded` does NOT exclude `fail_ex` (R6-I1)."""
    if not pass_ex.excluded:
        return True
    if not fail_ex.targets:
        return pass_ex.excluded <= fail_ex.excluded
    return not any(
        _target_covers(ex_t, ft) or _target_covers(ft, ex_t)
        for ex_t in pass_ex.excluded
        for ft in fail_ex.targets
    )


_RUFF_CONCISE_ERR_RE = re.compile(
    r"^[ \t]*([^\s:][^:\n]{0,300}\.pyi?):\d+:\d+:\s+[A-Z]{1,4}\d+\b", re.MULTILINE
)
_RUFF_FULL_ERR_RE = re.compile(r"^[ \t]*-->\s+([^\s:][^:\n]{0,300}\.pyi?):\d+:\d+\b", re.MULTILINE)
_RUFF_REMAINING_COUNT_RE = re.compile(
    r"\bFound\s+\d+\s+errors?\s*\(\d+\s+fixed,\s*(\d+)\s+remaining\)"
)
_RUFF_FOUND_COUNT_RE = re.compile(r"\bFound\s+(\d+)\s+errors?\b")
_RUFF_FIXABLE_LINE_RE = re.compile(
    r"^(?:[ \t]*(?:\[\*\]\s+[1-9]\d*\s+fixable\b|No\s+fixes\s+available\b)|"
    r"[^\n]*\bhidden\s+fix(?:es)?\s+can\s+be\s+enabled\b)",
    re.M,
)
_RUFF_BARE_RULE_HEADER_RE = re.compile(
    r"^[ \t]*(?:(?:F|E|W|I|N|D|B|A|S|Q|G|UP|C4|C9|T10|T20|SIM|RET|ARG|PTH|PIE|PT|DTZ|ERA|"
    r"TRY|PERF|FURB|RUF|PL[CEFRW]|PGH|NPY|PD|SLF|TID|TC|TCH|ANN|ASYNC|BLE|FBT|COM|EM|EXE|"
    r"FA|ISC|ICN|LOG|INP|PYI|RSE|SLOT|INT|TD|FIX|FLY|DOC)\d{3,4}\s+(?:\[\*\]\s+)?\S|"
    r"invalid-syntax:\s+\S)",
    re.M,
)
_LINT_NO_FILES_RE = re.compile(r"\bno\s+(?:python\s+)?files\s+found\b", re.I)
_FILE_CREATED_OUT_RE = re.compile(
    r"\b(?:has\s+been\s+created|file\s+created\s+successfully|created\s+file\s+at)\b", re.I
)
_MAX_RUFF_DIAG_MATCHES = 5000


def _is_file_edit_create(ev: ToolEvent) -> bool:
    """Return True if a file-edit tool event may have created a brand-new file (R5-B4/R6-NB1)."""
    if isinstance(ev, FileEditEvent) and ev.operation != "edit":
        return True
    low_name = (ev.tool_name or "").strip().lower()
    if low_name in ("write", "write_file", "notebookedit"):
        return True
    if isinstance(ev.raw_input, dict):
        old_s = ev.raw_input.get("old_string")
        if old_s == "":
            return True
        old_str = ev.raw_input.get("old_str")
        if old_str == "":
            return True
        edits = ev.raw_input.get("edits")
        if (
            isinstance(edits, list)
            and edits
            and isinstance(edits[0], dict)
            and (edits[0].get("old_string") == "" or edits[0].get("old_str") == "")
        ):
            return True
    if ev.raw_output:
        first_line = ev.raw_output.lstrip().splitlines()[0] if ev.raw_output.strip() else ""
        if first_line and _FILE_CREATED_OUT_RE.search(first_line):
            return True
    return False


_LINTER_CONFIG_BASENAMES: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "ruff.toml",
        ".ruff.toml",
        "setup.cfg",
        "tox.ini",
        ".flake8",
        "flake8.cfg",
        ".pylintrc",
        "pylintrc",
        "package.json",
        "biome.json",
        "biome.jsonc",
        "cargo.toml",
        "clippy.toml",
        ".clippy.toml",
        ".golangci.yml",
        ".golangci.yaml",
        ".editorconfig",
        ".pre-commit-config.yaml",
        ".gitignore",
        ".ignore",
    }
)
_LINTER_CONFIG_PREFIXES: tuple[str, ...] = (
    ".eslintrc",
    "eslint.config.",
    ".prettierrc",
    "prettier.config.",
    "tsconfig",
)
_STANDARD_RUFF_CONFIG_BASENAMES: frozenset[str] = frozenset(
    {"pyproject.toml", "ruff.toml", ".ruff.toml"}
)

_PY_SAFE_IMPORTS: frozenset[str] = frozenset(
    {
        "re",
        "json",
        "math",
        "string",
        "typing",
        "collections",
        "itertools",
        "functools",
        "dataclasses",
        "textwrap",
        "difflib",
        "posixpath",
        "pathlib",
    }
)
_PY_OPAQUE_CALL_NAMES: frozenset[str] = frozenset(
    {
        "exec",
        "eval",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "system",
        "popen",
        "remove",
        "unlink",
        "rename",
        "rmdir",
        "mkdir",
        "makedirs",
        "symlink",
        "symlink_to",
        "hardlink_to",
        "link",
        "chmod",
        "lchmod",
        "chown",
        "truncate",
        "copy",
        "copy2",
        "copyfile",
        "copytree",
        "move",
        "rmtree",
        "walk",
        "scandir",
        "listdir",
        "glob",
        "rglob",
        "iterdir",
        "touch",
    }
)
_PY_READONLY_MODES: frozenset[str] = frozenset({"r", "rb", "rt", "br", "tr"})
# Strictly side-effect-free commands (no output-file flags in POSIX/GNU/BSD).
_DELTA_PURE_READONLY_PROGS: frozenset[str] = frozenset(
    {
        "cd",
        "pwd",
        "echo",
        "true",
        "false",
        "test",
        "[",
        "[[",
        "export",
        "unset",
        "local",
        "wait",
        "sleep",
        "which",
        "type",
        "ls",
        "cat",
        "head",
        "tail",
        "wc",
        "grep",
        "egrep",
        "fgrep",
        "cmp",
        "stat",
        "file",
        "readlink",
        "realpath",
        "dirname",
        "basename",
        "cut",
        "tr",
        "jq",
    }
)
_DELTA_GIT_READONLY_SUBS: frozenset[str] = frozenset(
    {
        "status",
        "diff",
        "log",
        "show",
        "rev-parse",
        "ls-files",
        "describe",
        "blame",
        "shortlog",
        "cat-file",
        "merge-base",
        "check-ignore",
    }
)
_DELTA_SAFE_NON_CMD_TOOLS: frozenset[str] = _NON_ACTION_TOOLS | frozenset(
    {"bashoutput", "taskoutput", "toolsearch", "enterplanmode", "exitplanmode"}
)
_LINT_STRICT_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--ignore",
        "--extend-ignore",
        "--exclude",
        "--extend-exclude",
        "--select",
        "--extend-select",
        "--per-file-ignores",
        "--extend-per-file-ignores",
        "--line-length",
        "--target-version",
        "--max-warnings",
        "--rule",
        "--max-complexity",
        "--fail-under",
        "--max-line-length",
        "--disable",
        "--enable",
        "--ext",
        "--plugin",
        "--env",
        "--parser",
        "--rcfile",
        "--ignore-path",
        "--ignore-pattern",
    }
)
_LINT_STRICT_BOOL_FLAGS: frozenset[str] = frozenset(
    {"--isolated", "--no-respect-gitignore", "--preview", "--no-preview", "--force-exclude"}
)
_LINT_DISQUALIFYING_FLAGS: frozenset[str] = frozenset(
    {
        "--exit-zero",
        "-e",
        "--diff",
        "--show-files",
        "--statistics",
        "--add-noqa",
        "--fix-only",
        "--watch",
        "-w",
        "--help",
        "-h",
        "--version",
        "-V",
        "--show-settings",
        "--explain",
    }
)
_LINT_HARMLESS_BOOL_FLAGS: frozenset[str] = frozenset(
    {
        "-v",
        "--verbose",
        "-s",
        "--silent",
        "--no-cache",
        "--show-fixes",
        "--no-show-fixes",
        "--fix",
        "--no-fix",
        "--exit-non-zero-on-fix",
        "--respect-gitignore",
        "--no-force-exclude",
        "--check",
    }
)
_RUFF_ONLY_HARMLESS_BOOL_FLAGS: frozenset[str] = frozenset({"-q", "--quiet"})
_LINT_HARMLESS_VALUE_FLAGS: frozenset[str] = frozenset(
    {"--output-format", "--cache-dir", "--color"}
)
_LINT_ENV_CONFIG_RE = re.compile(
    r"(?:^|[\s;&|])(?:RUFF_CONFIG|ESLINT_USE_FLAT_CONFIG|FLAKE8_CONFIG)\s*="
)
_PY_OPAQUE_MOD_ATTRS: frozenset[str] = frozenset(
    {
        "os",
        "_os",
        "sys",
        "_sys",
        "io",
        "codecs",
        "builtins",
        "subprocess",
        "shutil",
        "posix",
        "nt",
        "importlib",
        "ctypes",
        "tempfile",
    }
)


def _canonical_scope_path(path: str, base_dirs: tuple[str, ...]) -> str:
    """Canonicalize macOS `/private/tmp` aliases and `..` paths against `base_dirs`."""
    p = path.rstrip("/")
    if p == "/private/tmp" or p.startswith("/private/tmp/"):
        p = "/tmp" + p[len("/private/tmp") :]
    elif p == "/private/var" or p.startswith("/private/var/"):
        p = "/var" + p[len("/private/var") :]
    if p.startswith("..") and base_dirs:
        p = posixpath.normpath(posixpath.join(base_dirs[0], p))
        if p == "/private/tmp" or p.startswith("/private/tmp/"):
            p = "/tmp" + p[len("/private/tmp") :]
    return p


def _extract_lint_option_signature(
    seg: ParsedShellSegment,
    *,
    raw_cmd: str = "",
) -> tuple[frozenset[str], tuple[str, ...], bool]:
    """Extract `(strict_flags, config_flags, is_disqualifying)` for lint equivalence (N2/R3-3)."""
    clean = _strip_shell_redirects(seg.args)
    strict_flags: set[str] = set()
    config_flags: list[str] = []
    disqualifying = bool(
        _LINT_ENV_CONFIG_RE.search(seg.raw_segment)
        or (raw_cmd and _LINT_ENV_CONFIG_RE.search(raw_cmd))
    )
    idx = 0
    n = len(clean)
    while idx < n:
        a = clean[idx]
        low = a.lower()
        if low == "--":
            break
        if low in ("--config", "-c") and idx + 1 < n:
            config_flags.append(clean[idx + 1].strip("'\""))
            idx += 2
            continue
        if low.startswith("--config="):
            config_flags.append(a.split("=", 1)[1].strip("'\""))
            idx += 1
            continue
        if low in _LINT_DISQUALIFYING_FLAGS or any(
            low.startswith(df + "=") for df in _LINT_DISQUALIFYING_FLAGS if df.startswith("--")
        ):
            disqualifying = True
            strict_flags.add(low)
            idx += 1
            continue
        if low in _LINT_STRICT_VALUE_FLAGS and idx + 1 < n:
            strict_flags.add(f"{low}={clean[idx + 1].strip(chr(39) + chr(34))}")
            idx += 2
            continue
        matched_eq = False
        for vf in _LINT_STRICT_VALUE_FLAGS:
            if low.startswith(vf + "="):
                strict_flags.add(f"{vf}={a.split('=', 1)[1].strip(chr(39) + chr(34))}")
                matched_eq = True
                break
        if matched_eq:
            idx += 1
            continue
        if low in _LINT_STRICT_BOOL_FLAGS:
            strict_flags.add(low)
            idx += 1
            continue
        if low in _LINT_HARMLESS_BOOL_FLAGS or (
            seg.prog == "ruff" and low in _RUFF_ONLY_HARMLESS_BOOL_FLAGS
        ):
            idx += 1
            continue
        if low in _LINT_HARMLESS_VALUE_FLAGS and idx + 1 < n:
            idx += 2
            continue
        if any(low.startswith(hf + "=") for hf in _LINT_HARMLESS_VALUE_FLAGS):
            idx += 1
            continue
        if low.startswith("-"):
            # Record ALL unknown flags on BOTH sides so stricter flags on `fail_ex`
            # (e.g. eslint `--max-warnings 0`, flake8 `--max-complexity 5`, pylint `--enable=all`)
            # are never silently dropped on a narrower pass (R3-3).
            if "=" in a:
                k, v = a.split("=", 1)
                strict_flags.add(f"{k.lower()}={v.strip(chr(39) + chr(34))}")
            else:
                strict_flags.add(low)
                if idx + 1 < n and not clean[idx + 1].startswith("-") and idx + 2 < n:
                    strict_flags.add(f"{low}:{clean[idx + 1].strip(chr(39) + chr(34))}")
        idx += 1
    return frozenset(strict_flags), tuple(config_flags), disqualifying


def _lint_options_compatible(
    cand_ex: _ActionExecution,
    fail_ex: _ActionExecution,
    *,
    is_baseline: bool,
) -> bool:
    """Require strict rule/config equivalence for baselines and narrow passes (N2/R3-3)."""
    if cand_ex.lint_disqualifying:
        return False
    # Exact match required on ALL rule-selecting, ignoring, excluding, per-file, and unknown flags!
    if cand_ex.lint_rule_flags != fail_ex.lint_rule_flags:
        return False
    if cand_ex.lint_config_flags == fail_ex.lint_config_flags:
        return True
    if is_baseline:
        return False
    # Never allow dropping or altering explicit `--config` flags present on `fail_ex`!
    if fail_ex.lint_config_flags:
        return False
    # When `fail_ex` had no `--config` and targeted an external path (`/tmp/...`), accept ONLY a
    # single bare standard config filename (`pyproject.toml`, `ruff.toml`, `.ruff.toml`) — never
    # nested paths, inline overrides, or adding a different config on repo-local paths!
    if not any(ft.startswith("/") for ft in fail_ex.targets):
        return False
    if len(cand_ex.lint_config_flags) != 1:
        return False
    cfg = cand_ex.lint_config_flags[0]
    if "/" in cfg or "\\" in cfg or "=" in cfg:
        return False
    return cfg.lower() in _STANDARD_RUFF_CONFIG_BASENAMES


def _is_linter_config_path(path: str) -> bool:
    base = posixpath.basename(path.rstrip("/")).lower()
    return base in _LINTER_CONFIG_BASENAMES or base.startswith(_LINTER_CONFIG_PREFIXES)


def _extract_ruff_failed_files(
    combined_out: str,
    cwd_sub: str | None,
    base_dirs: tuple[str, ...],
    seg_args: tuple[str, ...] = (),
) -> frozenset[str]:
    """Extract failing file set from non-truncated single-command ruff output (B2/B3)."""
    low_args = [a.lower() for a in seg_args]
    if "--statistics" in low_args:
        return frozenset()
    for ai, a in enumerate(low_args):
        if a == "--output-format" and ai + 1 < len(low_args):
            if low_args[ai + 1] not in ("concise", "full"):
                return frozenset()
        elif a.startswith("--output-format=") and a.split("=", 1)[1] not in ("concise", "full"):
            return frozenset()

    clean_out = _strip_unified_diff_hunks(combined_out)
    # B3: Require exactly ONE `Found N error(s)` summary in the entire output!
    all_found = _RUFF_FOUND_COUNT_RE.findall(clean_out)
    if len(all_found) != 1:
        return frozenset()
    m_rem = _RUFF_REMAINING_COUNT_RE.search(clean_out)
    expected = int(m_rem.group(1)) if m_rem else int(all_found[0])
    if expected <= 0:
        return frozenset()

    concise = _RUFF_CONCISE_ERR_RE.findall(clean_out)
    full = _RUFF_FULL_ERR_RE.findall(clean_out)
    matches = concise if len(concise) >= len(full) else full
    # B2: Never silently drop files after a slice cap; fail closed if over cap!
    if len(matches) < expected or len(matches) > _MAX_RUFF_DIAG_MATCHES:
        return frozenset()
    return frozenset(
        normalize_path(_resolve_seg_path(fp, cwd_sub), base_dirs=base_dirs) for fp in set(matches)
    )


def _analyze_python_static_writes(
    code: str,
    active_subdir: str | None,
    base_dirs: tuple[str, ...],
) -> tuple[set[str], set[str], bool]:
    """Statically determine `(written, potentially_created, is_complete)` via AST (B1/B4).

    A written path is considered an edit of an existing file if the snippet also reads that
    same path (`open(p)`, `Path(p).read_text()`, etc.); otherwise it is marked potentially
    created so baseline-delta fails closed against cross-file `I001` import-sorting shifts.
    Fails closed (`is_complete=False`) on loops, dynamic paths, aliasing, dunder access,
    non-allowlisted imports, or any unresolvable write operation.
    """
    if not code or len(code) > 65_536:
        return set(), set(), False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
    except (SyntaxError, RecursionError, ValueError, MemoryError):
        return set(), set(), False

    # 1. Track every name binding/shadowing across the entire AST so only unambiguous
    #    single-assignment top-level constants are ever resolved.
    assign_counts: dict[str, int] = {}
    shadowed_names: set[str] = set()
    has_pathlib = False

    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            return set(), set(), False
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod not in _PY_SAFE_IMPORTS:
                    return set(), set(), False
                if root_mod == "pathlib":
                    has_pathlib = True
                bound = alias.asname or root_mod
                assign_counts[bound] = assign_counts.get(bound, 0) + 1
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if node.level or mod not in _PY_SAFE_IMPORTS:
                return set(), set(), False
            if mod == "pathlib":
                has_pathlib = True
            for alias in node.names:
                if (
                    alias.name == "*"
                    or alias.name in _PY_OPAQUE_MOD_ATTRS
                    or alias.name.startswith("__")
                ):
                    return set(), set(), False
                if mod == "pathlib" and alias.asname and alias.name == "Path":
                    return set(), set(), False
                bound = alias.asname or alias.name
                assign_counts[bound] = assign_counts.get(bound, 0) + 1
        elif isinstance(node, ast.Attribute) and (
            node.attr.startswith("__") or node.attr in _PY_OPAQUE_MOD_ATTRS
        ):
            return set(), set(), False
        elif isinstance(node, ast.arg):
            shadowed_names.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assign_counts[node.name] = assign_counts.get(node.name, 0) + 1
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            assign_counts[node.id] = assign_counts.get(node.id, 0) + 1
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            shadowed_names.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            shadowed_names.add(node.rest)

    const_str: dict[str, str] = {}
    const_path: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if (
                isinstance(tgt, ast.Name)
                and assign_counts.get(tgt.id, 0) == 1
                and tgt.id not in shadowed_names
            ):
                val = stmt.value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    const_str[tgt.id] = val.value
                elif (
                    isinstance(val, ast.Call)
                    and (
                        (isinstance(val.func, ast.Name) and val.func.id == "Path")
                        or (
                            isinstance(val.func, ast.Attribute)
                            and isinstance(val.func.value, ast.Name)
                            and val.func.value.id == "pathlib"
                            and val.func.attr == "Path"
                        )
                    )
                    and len(val.args) == 1
                    and not val.keywords
                    and isinstance(val.args[0], ast.Constant)
                    and isinstance(val.args[0].value, str)
                ):
                    const_path[tgt.id] = val.args[0].value

    def _resolve_str_node(expr: ast.expr) -> str | None:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return expr.value
        if isinstance(expr, ast.Name) and expr.id in const_str:
            return const_str[expr.id]
        return None

    def _resolve_path_node(expr: ast.expr) -> str | None:
        if isinstance(expr, ast.Name) and expr.id in const_path:
            return const_path[expr.id]
        if (
            isinstance(expr, ast.Call)
            and (
                (isinstance(expr.func, ast.Name) and expr.func.id == "Path")
                or (
                    isinstance(expr.func, ast.Attribute)
                    and isinstance(expr.func.value, ast.Name)
                    and expr.func.value.id == "pathlib"
                    and expr.func.attr == "Path"
                )
            )
            and len(expr.args) == 1
            and not expr.keywords
        ):
            return _resolve_str_node(expr.args[0])
        return None

    direct_open_funcs: set[int] = set()
    direct_write_attr_funcs: set[int] = set()
    written: set[str] = set()
    read_paths: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if any(isinstance(a, ast.Starred) for a in node.args) or any(
                kw.arg is None for kw in node.keywords
            ):
                if isinstance(node.func, ast.Name) and node.func.id == "open":
                    return set(), set(), False
                if isinstance(node.func, ast.Attribute) and node.func.attr in (
                    "open",
                    "write_text",
                    "write_bytes",
                ):
                    return set(), set(), False

            if isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname in _PY_OPAQUE_CALL_NAMES:
                    return set(), set(), False
                if fname == "open":
                    direct_open_funcs.add(id(node.func))
                    if any(kw.arg == "opener" for kw in node.keywords):
                        return set(), set(), False
                    file_expr = node.args[0] if node.args else None
                    mode_expr: ast.expr | None = node.args[1] if len(node.args) >= 2 else None
                    for kw in node.keywords:
                        if kw.arg == "file":
                            file_expr = kw.value
                        elif kw.arg == "mode":
                            mode_expr = kw.value
                    mode_val = "r"
                    if mode_expr is not None:
                        if isinstance(mode_expr, ast.Constant) and isinstance(mode_expr.value, str):
                            mode_val = mode_expr.value
                        else:
                            return set(), set(), False
                    if mode_val not in _PY_READONLY_MODES:
                        if file_expr is None:
                            return set(), set(), False
                        p_str = _resolve_str_node(file_expr) or _resolve_path_node(file_expr)
                        if not p_str or any(ch in p_str for ch in ("$", "`")):
                            return set(), set(), False
                        written.add(
                            normalize_path(
                                _resolve_seg_path(p_str, active_subdir), base_dirs=base_dirs
                            )
                        )
                    elif file_expr is not None:
                        p_str = _resolve_str_node(file_expr) or _resolve_path_node(file_expr)
                        if p_str and not any(ch in p_str for ch in ("$", "`")):
                            read_paths.add(
                                normalize_path(
                                    _resolve_seg_path(p_str, active_subdir), base_dirs=base_dirs
                                )
                            )
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in _PY_OPAQUE_CALL_NAMES:
                    return set(), set(), False
                if attr == "replace" and (
                    has_pathlib and (len(node.args) == 1 or _resolve_path_node(node.func.value))
                ):
                    return set(), set(), False
                if attr in ("read_text", "read_bytes"):
                    p_str = _resolve_path_node(node.func.value)
                    if p_str and not any(ch in p_str for ch in ("$", "`")):
                        read_paths.add(
                            normalize_path(
                                _resolve_seg_path(p_str, active_subdir), base_dirs=base_dirs
                            )
                        )
                elif attr in ("write_text", "write_bytes"):
                    direct_write_attr_funcs.add(id(node.func))
                    p_str = _resolve_path_node(node.func.value)
                    if not p_str or any(ch in p_str for ch in ("$", "`")):
                        return set(), set(), False
                    written.add(
                        normalize_path(_resolve_seg_path(p_str, active_subdir), base_dirs=base_dirs)
                    )
                elif attr == "open":
                    direct_write_attr_funcs.add(id(node.func))
                    # Reject non-Path `.open(...)` such as `json.codecs.open(...)`!
                    p_str = _resolve_path_node(node.func.value)
                    if not p_str or any(ch in p_str for ch in ("$", "`")):
                        return set(), set(), False
                    mode_expr = node.args[0] if node.args else None
                    for kw in node.keywords:
                        if kw.arg == "mode":
                            mode_expr = kw.value
                    mode_val = "r"
                    if mode_expr is not None:
                        if isinstance(mode_expr, ast.Constant) and isinstance(mode_expr.value, str):
                            mode_val = mode_expr.value
                        else:
                            return set(), set(), False
                    norm_p = normalize_path(
                        _resolve_seg_path(p_str, active_subdir), base_dirs=base_dirs
                    )
                    if mode_val not in _PY_READONLY_MODES:
                        written.add(norm_p)
                    else:
                        read_paths.add(norm_p)

    # Reject aliasing `open`, `.open`, `.write_text`, or `.write_bytes`.
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "open" and id(node) not in direct_open_funcs:
            return set(), set(), False
        if (
            isinstance(node, ast.Attribute)
            and node.attr in ("open", "write_text", "write_bytes")
            and id(node) not in direct_write_attr_funcs
        ):
            return set(), set(), False

    return written, written - read_paths, True


def _has_unquoted_shell_subst(raw_seg: str) -> bool:
    """Return True if `raw_seg` contains unquoted backticks, `$(...)`, `<(...)`, or `>(...)`."""
    in_sq = False
    in_dq = False
    escaped = False
    i = 0
    n = len(raw_seg)
    while i < n:
        ch = raw_seg[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            i += 1
            continue
        if not in_sq:
            if ch == "`":
                return True
            if ch == "$" and i + 1 < n and raw_seg[i + 1] == "(":
                return True
            if not in_dq and ch in ("<", ">") and i + 1 < n and raw_seg[i + 1] == "(":
                return True
        i += 1
    return False


def _extract_redirects_from_raw(
    raw_seg: str,
    active_subdir: str | None,
    base_dirs: tuple[str, ...],
    *,
    cwd_unknown: bool = False,
) -> tuple[set[str], bool]:
    """Quote-aware raw redirect lexer handling `>file`, `&>>`, `>&file`, `>|`, `<>` (B4)."""
    out: set[str] = set()
    in_sq = False
    in_dq = False
    escaped = False
    i = 0
    n = len(raw_seg)

    while i < n:
        ch = raw_seg[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            i += 1
            continue
        if in_sq or in_dq:
            i += 1
            continue

        # Match output/read-write redirect operators outside quotes (including no-space `>file`).
        op_end: int | None = None
        is_amp_gt = False
        is_gt_amp = False
        if ch == "<" and i + 1 < n and raw_seg[i + 1] == ">":
            op_end = i + 2
        elif ch == "&" and i + 1 < n and raw_seg[i + 1] == ">":
            is_amp_gt = True
            op_end = i + 3 if (i + 2 < n and raw_seg[i + 2] == ">") else i + 2
        elif ch == ">":
            if i + 1 < n and raw_seg[i + 1] in (">", "|"):
                op_end = i + 2
            elif i + 1 < n and raw_seg[i + 1] == "&":
                is_gt_amp = True
                op_end = i + 2
            else:
                op_end = i + 1

        if op_end is None:
            i += 1
            continue

        # Skip whitespace between operator and target word
        j = op_end
        while j < n and raw_seg[j] in " \t":
            j += 1
        if j >= n:
            return set(), False

        # Read target shell word (quote-aware)
        wbuf: list[str] = []
        w_sq = False
        w_dq = False
        w_esc = False
        has_unquoted_var_or_glob = False
        while j < n:
            wc = raw_seg[j]
            if w_esc:
                wbuf.append(wc)
                w_esc = False
                j += 1
                continue
            if wc == "\\" and not w_sq:
                w_esc = True
                j += 1
                continue
            if wc == "'" and not w_dq:
                w_sq = not w_sq
                j += 1
                continue
            if wc == '"' and not w_sq:
                w_dq = not w_dq
                j += 1
                continue
            if not w_sq and not w_dq and wc in " \t\r\n;|&<>":
                break
            if not w_sq and wc in ("$", "`"):
                has_unquoted_var_or_glob = True
            if not w_sq and not w_dq and wc in ("*", "?", "["):
                has_unquoted_var_or_glob = True
            wbuf.append(wc)
            j += 1

        target = "".join(wbuf)
        i = j
        if not target:
            return set(), False
        # Exact fd dup (`2>&1`, `>&2`, `>&-`) is NOT a file write; `>&file` IS a file write!
        if is_gt_amp and not is_amp_gt and (target.isdigit() or target == "-"):
            continue
        if target == "/dev/null":
            continue
        if has_unquoted_var_or_glob:
            return set(), False
        if cwd_unknown and not target.startswith("/"):
            return set(), False
        out.add(normalize_path(_resolve_seg_path(target, active_subdir), base_dirs=base_dirs))

    return out, True


def _extract_raw_redirect_words(raw_seg: str) -> list[str]:
    """Return raw target words of all non-fd-dup, non-/dev/null output redirects in `raw_seg`."""
    words: list[str] = []
    in_sq = False
    in_dq = False
    escaped = False
    i = 0
    n = len(raw_seg)
    while i < n:
        ch = raw_seg[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            i += 1
            continue
        if in_sq or in_dq:
            i += 1
            continue
        op_end: int | None = None
        is_amp_gt = False
        is_gt_amp = False
        if ch == "<" and i + 1 < n and raw_seg[i + 1] == ">":
            op_end = i + 2
        elif ch == "&" and i + 1 < n and raw_seg[i + 1] == ">":
            is_amp_gt = True
            op_end = i + 3 if (i + 2 < n and raw_seg[i + 2] == ">") else i + 2
        elif ch == ">":
            if i + 1 < n and raw_seg[i + 1] in (">", "|"):
                op_end = i + 2
            elif i + 1 < n and raw_seg[i + 1] == "&":
                is_gt_amp = True
                op_end = i + 2
            else:
                op_end = i + 1
        if op_end is None:
            i += 1
            continue
        j = op_end
        while j < n and raw_seg[j] in " \t":
            j += 1
        start_w = j
        w_sq = False
        w_dq = False
        w_esc = False
        while j < n:
            wc = raw_seg[j]
            if w_esc:
                w_esc = False
                j += 1
                continue
            if wc == "\\" and not w_sq:
                w_esc = True
                j += 1
                continue
            if wc == "'" and not w_dq:
                w_sq = not w_sq
                j += 1
                continue
            if wc == '"' and not w_sq:
                w_dq = not w_dq
                j += 1
                continue
            if not w_sq and not w_dq and wc in " \t\r\n;|&<>":
                break
            j += 1
        target = raw_seg[start_w:j].strip("'\"")
        i = j
        if not target:
            words.append("")
            continue
        if is_gt_amp and not is_amp_gt and (target.isdigit() or target == "-"):
            continue
        if target == "/dev/null":
            continue
        words.append(target)
    return words


def _effective_delta_subdir(
    seg: ParsedShellSegment,
    default_cwd: str | None,
    default_cwd_unknown: bool,
) -> tuple[str | None, bool]:
    """Resolve effective `(active_subdir, cwd_unknown)` combining persisted cwd + segment cd."""
    sub = seg.active_subdir
    if sub == _START_PWD_SENTINEL:
        sub = None
    elif sub and sub.startswith(_START_PWD_SENTINEL + "/"):
        sub = sub[len(_START_PWD_SENTINEL) + 1 :] or None
    if seg.cwd_unknown:
        return sub, True
    if sub:
        if sub.startswith("/"):
            return sub, False
        if default_cwd_unknown:
            return sub, True
        if default_cwd:
            return posixpath.normpath(posixpath.join(default_cwd, sub)), False
        return sub, False
    return default_cwd, default_cwd_unknown


def _has_stdout_redirect(raw_seg: str) -> bool:
    """Return True if `raw_seg` redirects stdout (`>`, `>>`, `1>`, `&>`, `>&file`, not `2>`)."""
    in_sq = False
    in_dq = False
    escaped = False
    i = 0
    n = len(raw_seg)
    while i < n:
        ch = raw_seg[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            i += 1
            continue
        if in_sq or in_dq:
            i += 1
            continue
        if ch == "&" and i + 1 < n and raw_seg[i + 1] == ">":
            return True
        if ch == ">":
            prev_fd = raw_seg[i - 1] if (i > 0 and raw_seg[i - 1].isdigit()) else ""
            prev_is_boundary = i <= 1 or raw_seg[i - 2] in " \t\r\n;|&(<>"
            if prev_fd and prev_is_boundary and prev_fd != "1":
                i += 1
                continue
            if i + 1 < n and raw_seg[i + 1] == "&":
                j = i + 2
                while j < n and raw_seg[j] in " \t":
                    j += 1
                if j < n and raw_seg[j] in ("1", "2", "-"):
                    i = j + 1
                    continue
            return True
        i += 1
    return False


def _segment_delta_writes(
    seg: ParsedShellSegment,
    heredocs: tuple[tuple[str, str], ...],
    base_dirs: tuple[str, ...],
    *,
    default_cwd: str | None = None,
    default_cwd_unknown: bool = False,
) -> tuple[set[str], set[str], set[str], bool]:
    """Return `(exact_files, created_files, dir_prefixes, is_complete)` for delta verification.

    Strictly fail-closed (`is_complete=False`) for any command, flag, redirect, unquoted
    heredoc command substitution, or shell substitution whose writes cannot be bounded (B4/N4/R4).
    """
    if seg.has_outer_redirect:
        return set(), set(), set(), False
    if _has_unquoted_shell_subst(seg.raw_segment):
        return set(), set(), set(), False

    # Reject unquoted heredoc bodies containing `$(...)` or backticks on ANY command (R4-NB2)!
    if "<<" in seg.raw_segment and heredocs:
        m_any_hd = re.search(r"<<-?\s*(['\"\\]?)([A-Za-z_][A-Za-z0-9_]*)\1", seg.raw_segment)
        if m_any_hd and not m_any_hd.group(1):
            for hdr, body in heredocs:
                if seg.raw_segment in hdr and ("$(" in body or "`" in body):
                    return set(), set(), set(), False

    eff_sub, eff_unknown = _effective_delta_subdir(seg, default_cwd, default_cwd_unknown)
    redir_files, redir_ok = _extract_redirects_from_raw(
        seg.raw_segment, eff_sub, base_dirs, cwd_unknown=eff_unknown
    )
    if not redir_ok:
        return set(), set(), set(), False

    prog = seg.prog
    clean_args = _strip_shell_redirects(seg.args)
    low_args = [a.lower() for a in clean_args]

    if prog in _DELTA_PURE_READONLY_PROGS:
        raw_cmd_word = seg.tokens[0] if seg.tokens else ""
        if "/" in raw_cmd_word:
            if prog in (
                "cd",
                "pwd",
                "echo",
                "true",
                "false",
                "test",
                "[",
                "[[",
                "export",
                "unset",
                "local",
                "wait",
                "type",
            ):
                return set(), set(), set(), False
            if not raw_cmd_word.startswith(
                ("/bin/", "/usr/bin/", "/usr/local/bin/", "/opt/homebrew/bin/")
            ):
                return set(), set(), set(), False
        return redir_files, set(redir_files), set(), True

    if prog == "rg":
        if any(
            a in ("--pre", "--pre-glob") or a.startswith(("--pre=", "--pre-glob="))
            for a in low_args
        ):
            return set(), set(), set(), False
        return redir_files, set(redir_files), set(), True

    if prog == "printf":
        if any(a == "-v" or a.startswith("-v") for a in clean_args):
            return set(), set(), set(), False
        return redir_files, set(redir_files), set(), True

    if prog == "diff":
        if any(a in ("-o", "--output") or a.startswith("--output=") for a in low_args):
            return set(), set(), set(), False
        return redir_files, set(redir_files), set(), True

    if prog == "tee":
        exact = set(redir_files)
        for a in clean_args:
            if a.startswith("-"):
                if a not in ("-a", "-i", "-p", "--append", "--ignore-interrupts"):
                    return set(), set(), set(), False
                continue
            if any(ch in a for ch in ("$", "*", "?", "[")):
                return set(), set(), set(), False
            if a != "/dev/null":
                if eff_unknown and not a.startswith("/"):
                    return set(), set(), set(), False
                exact.add(normalize_path(_resolve_seg_path(a, eff_sub), base_dirs=base_dirs))
        return exact, set(exact), set(), True

    if prog == "sed":
        # Allow ONLY pure line-printing `sed -n '<N>p'` / `sed -n '<N>,<M>p'` (N4).
        if (
            len(clean_args) >= 2
            and clean_args[0] == "-n"
            and re.fullmatch(r"\d+(?:,\d+)?p", clean_args[1])
            and all(not a.startswith("-") for a in clean_args[2:])
        ):
            return redir_files, set(redir_files), set(), True
        return set(), set(), set(), False

    if prog == "git":
        sub = seg.core_sig[1] if seg.core_sig else ""
        if sub not in _DELTA_GIT_READONLY_SUBS:
            return set(), set(), set(), False
        if any(
            a in ("-o", "--output", "-c", "--work-tree", "--git-dir", "--ext-diff", "--textconv")
            or a.startswith(("--output=", "--work-tree=", "--git-dir="))
            for a in low_args
        ):
            return set(), set(), set(), False
        return redir_files, set(redir_files), set(), True

    if prog == "ruff":
        if any(a in ("-o", "--output-file") or a.startswith("--output-file=") for a in low_args):
            return set(), set(), set(), False
        if "check" in low_args and not any(
            a in ("--fix", "--fix-only", "--unsafe-fixes", "--add-noqa") for a in low_args
        ):
            # Reject `--config 'fix=true'` or custom configs that may enable auto-fixing!
            for ri, ra in enumerate(clean_args):
                rlow = ra.lower()
                cfg_val: str | None = None
                if rlow in ("--config", "-c") and ri + 1 < len(clean_args):
                    cfg_val = clean_args[ri + 1].strip("'\"")
                elif rlow.startswith("--config="):
                    cfg_val = ra.split("=", 1)[1].strip("'\"")
                if cfg_val is not None and (
                    "=" in cfg_val
                    or "/" in cfg_val
                    or "\\" in cfg_val
                    or cfg_val.lower() not in _STANDARD_RUFF_CONFIG_BASENAMES
                ):
                    return set(), set(), set(), False
            return redir_files, set(redir_files), set(), True
        if "format" in low_args:
            if "--check" in low_args or "--diff" in low_args:
                return redir_files, set(redir_files), set(), True
            # Explicit single-file `ruff format [--config ...] <file>` (e.g. Bash#13 cl#0)
            pos, _, _, _ = _extract_runner_positional_and_filter("ruff", tuple(clean_args))
            fmt_targets = [p for p in pos[1:] if p]
            if not fmt_targets:
                return set(), set(), set(), False
            exact = set(redir_files)
            for ft in fmt_targets:
                if any(ch in ft for ch in ("$", "*", "?", "[")) or ft in (".", "./"):
                    return set(), set(), set(), False
                if not ft.lower().endswith(_TARGET_FILE_EXTS):
                    return set(), set(), set(), False
                if eff_unknown and not ft.startswith("/"):
                    return set(), set(), set(), False
                exact.add(normalize_path(_resolve_seg_path(ft, eff_sub), base_dirs=base_dirs))
            return exact, set(redir_files), set(), True
        return set(), set(), set(), False

    if prog == "cp":
        allowed_cp_flags = frozenset(
            {
                "-r",
                "-R",
                "-a",
                "-f",
                "-n",
                "-p",
                "-v",
                "-u",
                "-L",
                "-P",
                "-H",
                "--recursive",
                "--archive",
                "--force",
                "--no-clobber",
                "--preserve",
                "--verbose",
            }
        )
        target_dir: str | None = None
        pos = []
        a_i = 0
        while a_i < len(clean_args):
            a = clean_args[a_i]
            if a in ("-t", "--target-directory") and a_i + 1 < len(clean_args):
                target_dir = clean_args[a_i + 1]
                a_i += 2
                continue
            if a.startswith("--target-directory="):
                target_dir = a.split("=", 1)[1]
                a_i += 1
                continue
            if a.startswith("-"):
                if a not in allowed_cp_flags and not (
                    not a.startswith("--") and all(ch in "rRafnpvuLPH" for ch in a[1:])
                ):
                    return set(), set(), set(), False
            else:
                pos.append(a)
            a_i += 1
        if not pos:
            return set(), set(), set(), False
        is_recursive = any(
            a in ("-r", "-R", "-a", "--recursive", "--archive")
            or (a.startswith("-") and not a.startswith("--") and ("r" in a or "R" in a or "a" in a))
            for a in clean_args
        )
        exact = set(redir_files)
        dirs: set[str] = set()
        if len(pos) >= 2 and not target_dir:
            dst = pos[-1]
            srcs = pos[:-1]
            if any(ch in dst for ch in ("$", "*", "?", "[")):
                return set(), set(), set(), False
            if eff_unknown and not dst.startswith("/"):
                return set(), set(), set(), False
            if is_recursive:
                if (
                    dst.endswith("/")
                    and all(not s.endswith("/") for s in srcs)
                    and all(not any(ch in s for ch in ("*", "?", "[")) for s in srcs)
                    and all(
                        posixpath.basename(s) not in ("", ".", "..")
                        and "$" not in posixpath.basename(s)
                        for s in srcs
                    )
                ):
                    for s in srcs:
                        joined = posixpath.join(dst, posixpath.basename(s))
                        dirs.add(
                            normalize_path(_resolve_seg_path(joined, eff_sub), base_dirs=base_dirs)
                        )
                else:
                    dirs.add(normalize_path(_resolve_seg_path(dst, eff_sub), base_dirs=base_dirs))
            else:
                if dst.endswith("/"):
                    for s in srcs:
                        base_s = posixpath.basename(s.rstrip("/"))
                        if not base_s or "$" in base_s or any(ch in s for ch in ("*", "?", "[")):
                            return set(), set(), set(), False
                        exact.add(
                            normalize_path(
                                _resolve_seg_path(posixpath.join(dst, base_s), eff_sub),
                                base_dirs=base_dirs,
                            )
                        )
                else:
                    norm_dst = normalize_path(_resolve_seg_path(dst, eff_sub), base_dirs=base_dirs)
                    # `cp /tmp/b.py src` copies into existing dir `src` -> treat as dir write!
                    if not dst.lower().endswith(_TARGET_FILE_EXTS):
                        dirs.add(norm_dst)
                    else:
                        exact.add(norm_dst)
            return exact, set(exact), dirs, True
        return set(), set(), set(), False

    _BAD_PYTEST_FLAG_PARTS = (
        "snapshot",
        "update",
        "fix",
        "write",
        "record",
        "golden",
        "regen",
        "junit",
        "html",
        "output",
        "cov-report",
        "basetemp",
        "log-file",
        "resultlog",
    )
    if prog in ("pytest", "py.test"):
        if not any(any(bad in a for bad in _BAD_PYTEST_FLAG_PARTS) for a in low_args):
            return redir_files, set(redir_files), set(), True
        return set(), set(), set(), False

    if prog in ("python", "python3", "py"):
        if "-m" in clean_args:
            m_i = clean_args.index("-m")
            if m_i + 1 < len(clean_args):
                mod = clean_args[m_i + 1].lower()
                mod_rest = [a.lower() for a in clean_args[m_i + 2 :]]
                if mod == "pytest" and not any(
                    any(bad in a for bad in _BAD_PYTEST_FLAG_PARTS) for a in mod_rest
                ):
                    return redir_files, set(redir_files), set(), True
                if (
                    mod == "handoff_verify"
                    and mod_rest
                    and mod_rest[0] in ("check", "eval")
                    and "--write" not in mod_rest
                ):
                    return redir_files, set(redir_files), set(), True
            return set(), set(), set(), False
        if "-c" in clean_args:
            c_i = clean_args.index("-c")
            if any(not a.startswith("-") for a in clean_args[:c_i]):
                return set(), set(), set(), False
            if c_i + 1 < len(clean_args):
                py_writes, py_created, ok = _analyze_python_static_writes(
                    clean_args[c_i + 1], eff_sub, base_dirs
                )
                if ok:
                    if eff_unknown and any(not pw.startswith("/") for pw in py_writes):
                        return set(), set(), set(), False
                    return redir_files | py_writes, redir_files | py_created, set(), True
            return set(), set(), set(), False
        # Heredoc invocation ONLY when positional args are empty or `['-']` (never `gen.py <<EOF`!)
        py_pos: list[str] = []
        pi = 0
        while pi < len(clean_args):
            pa = clean_args[pi]
            if pa in _PYTHON_SKIP_VALUE_FLAGS and pi + 1 < len(clean_args):
                pi += 2
                continue
            if pa == "-" or not pa.startswith("-"):
                py_pos.append(pa)
            pi += 1
        if py_pos and py_pos != ["-"]:
            return set(), set(), set(), False
        m_hd = re.search(r"<<-?\s*(['\"\\]?)([A-Za-z_][A-Za-z0-9_]*)\1", seg.raw_segment)
        if m_hd and heredocs:
            is_quoted_delim = bool(m_hd.group(1))
            matched_bodies = [body for hdr, body in heredocs if seg.raw_segment in hdr]
            if len(matched_bodies) == 1:
                body = matched_bodies[0]
                if not is_quoted_delim and ("$" in body or "`" in body):
                    return set(), set(), set(), False
                py_writes, py_created, ok = _analyze_python_static_writes(body, eff_sub, base_dirs)
                if ok:
                    if eff_unknown and any(not pw.startswith("/") for pw in py_writes):
                        return set(), set(), set(), False
                    return redir_files | py_writes, redir_files | py_created, set(), True
        return set(), set(), set(), False

    return set(), set(), set(), False


def _cached_segment_delta_writes(
    index: _ActionEvidenceIndex,
    cc: _CachedCommand,
    ci: int,
    si: int,
    seg: ParsedShellSegment,
) -> tuple[set[str], set[str], set[str], bool]:
    key = (cc.cmd.event_index, ci, si)
    cached = index._delta_writes_cache.get(key)
    if cached is None:
        cached = _segment_delta_writes(
            seg,
            cc.heredocs,
            index.base_dirs,
            default_cwd=cc.default_cwd,
            default_cwd_unknown=cc.default_cwd_unknown,
        )
        index._delta_writes_cache[key] = cached
    return cached


def _make_scope_matchers(
    fail_ex: _ActionExecution,
    base_dirs: tuple[str, ...],
) -> tuple[Any, Any, frozenset[str]]:
    """Build shared `(_in_fail_scope, _dir_overlaps_fail_scope, canon_targets)` matchers."""
    canon_targets = frozenset(_canonical_scope_path(ft, base_dirs) for ft in fail_ex.targets)
    canon_targets_low = frozenset(ft.lower() for ft in canon_targets)
    canon_cwd = _canonical_scope_path(fail_ex.cwd_sub, base_dirs) if fail_ex.cwd_sub else None
    canon_cwd_low = canon_cwd.lower() if canon_cwd else None

    def _in_fail_scope(path: str) -> bool:
        cp = _canonical_scope_path(path, base_dirs).lower()
        if canon_targets_low:
            return any(_target_covers(ft, cp) for ft in canon_targets_low)
        if cp.startswith("/"):
            return False
        if canon_cwd_low:
            return _target_covers(canon_cwd_low, cp)
        return True

    def _dir_overlaps_fail_scope(dir_path: str) -> bool:
        cp = _canonical_scope_path(dir_path, base_dirs).lower()
        if not cp or cp == ".":
            return (not canon_targets_low) or any(
                not ft.startswith("/") for ft in canon_targets_low
            )
        if cp == "/":
            return any(ft.startswith("/") for ft in canon_targets_low)
        if _in_fail_scope(cp):
            return True
        if canon_targets_low:
            return any(_target_covers(cp, ft) for ft in canon_targets_low)
        return not cp.startswith("/")

    return _in_fail_scope, _dir_overlaps_fail_scope, canon_targets


def _post_fail_trailing_probe_exempt(
    seg: ParsedShellSegment,
    cc: _CachedCommand,
    fail_ex: _ActionExecution,
    index: _ActionEvidenceIndex,
    in_fail_scope: Any,
    dir_overlaps: Any,
    canon_targets: frozenset[str],
) -> bool:
    """Narrow, documented exemption ONLY for trailing read-only verification probes inside
    `fail_ex`'s own Bash call (e.g. `Bash#12` running `PYTHONPATH=... python3 p1.py > f.p1`,
    `python3 -m handoff_verify hook > hk.$r`, `for r in ...`, `echo "$(head ...)"`).

    Note: Because this applies strictly to commands executed *after* the observed failure
    within the same Bash call, an external `PYTHONPATH=... python3 script.py > /out_of_scope`
    probe is tolerated even though static AST analysis does not inspect external `.py` files.
    Always fails closed on outer redirects, known writers (`git pull`, `ruff --fix`, `perl -pi`,
    inline `python3 -c`/heredoc writes), or unresolved redirects whose fixed prefix could fall
    in `fail_ex`'s scope (`>> $f`, `> src/$f`) (N7).
    """
    if seg.has_outer_redirect:
        return False

    eff_sub, eff_unknown = _effective_delta_subdir(seg, cc.default_cwd, cc.default_cwd_unknown)

    # Check ALL redirects on this segment: resolved ones must not be config/in-scope;
    # unresolved `$`/glob redirects are allowed ONLY when `canon_targets` is non-empty AND
    # the static prefix before the first `$`/glob is non-empty and provably disjoint!
    raw_redirs = _extract_raw_redirect_words(seg.raw_segment)
    has_out_of_scope_redir = False
    for rw in raw_redirs:
        if not rw:
            return False
        if any(ch in rw for ch in ("$", "*", "?", "[", "`")):
            if not canon_targets or eff_unknown:
                return False
            first_dyn = min(
                (rw.find(ch) for ch in ("$", "*", "?", "[", "`") if ch in rw),
                default=len(rw),
            )
            prefix = rw[:first_dyn]
            if not prefix or prefix.endswith("/") and prefix == "/":
                return False
            resolved_pref = _canonical_scope_path(
                normalize_path(_resolve_seg_path(prefix, eff_sub), base_dirs=index.base_dirs),
                index.base_dirs,
            )
            if not resolved_pref or resolved_pref in (".", "/"):
                return False
            # Static prefix must be strictly disjoint from every target in `canon_targets`!
            for ft in canon_targets:
                if (
                    resolved_pref == ft
                    or resolved_pref.startswith(ft + "/")
                    or ft.startswith(resolved_pref)
                ):
                    return False
            has_out_of_scope_redir = True
        else:
            if eff_unknown and not rw.startswith("/"):
                return False
            norm_rw = normalize_path(_resolve_seg_path(rw, eff_sub), base_dirs=index.base_dirs)
            if _is_linter_config_path(norm_rw) or in_fail_scope(norm_rw) or dir_overlaps(norm_rw):
                return False
            has_out_of_scope_redir = True

    # 1. Pure `for <var> in ...` loop header segment (no writes)
    if seg.prog == "for" and not raw_redirs:
        return True

    # 2. `echo` whose only command substitution is read-only `head`/`tail`/`wc`/`grep`
    if seg.prog == "echo" and not raw_redirs:
        return not (
            re.search(r"\$\((?!\s*(?:head|tail|wc|grep)\b)", seg.raw_segment)
            or "`" in seg.raw_segment
        )

    # 3. `python3 -m handoff_verify hook ...` (read-only hook test)
    clean_args = _strip_shell_redirects(seg.args)
    if seg.prog in ("python", "python3", "py"):
        if "-m" in clean_args:
            m_i = clean_args.index("-m")
            return (
                m_i + 2 < len(clean_args)
                and clean_args[m_i + 1].lower() == "handoff_verify"
                and clean_args[m_i + 2].lower() == "hook"
            )
        # 4. External `.py` verification probe with `PYTHONPATH=` AND out-of-scope log redirect
        if (
            "-c" not in clean_args
            and "<<" not in seg.raw_segment
            and "PYTHONPATH=" in seg.raw_segment
            and has_out_of_scope_redir
            and any(a.endswith(".py") for a in clean_args)
        ):
            return True

    return False


def _passes_cover_edits_chronologically(
    required_files: set[str],
    last_edit_pos: dict[str, tuple[int, int, int]],
    strict_passes: list[_ActionExecution],
    base_dirs: tuple[str, ...],
) -> bool:
    """Verify every required file has a strict proven-clean pass strictly AFTER its latest edit."""
    if not required_files:
        return False
    max_pass_exact: dict[str, tuple[int, int, int]] = {}
    dir_passes: list[tuple[tuple[int, int, int], str]] = []
    has_any = False
    for p in strict_passes:
        if not (p.lint_proven_clean and p.targets):
            continue
        has_any = True
        p_pos = (p.event_index, p.clause_index, p.seg_index)
        for pt in p.targets:
            cpt = _canonical_scope_path(pt, base_dirs)
            prev = max_pass_exact.get(cpt)
            if prev is None or p_pos > prev:
                max_pass_exact[cpt] = p_pos
            if not cpt.lower().endswith(_TARGET_FILE_EXTS):
                dir_passes.append((p_pos, cpt))
    if not has_any:
        return False
    for m in required_files:
        cm = _canonical_scope_path(m, base_dirs)
        edit_pos = last_edit_pos.get(cm, (-1, -1, -1))
        if max_pass_exact.get(cm, (-1, -1, -1)) > edit_pos:
            continue
        if not any(p_pos > edit_pos and _target_covers(pt, cm) for p_pos, pt in dir_passes):
            return False
    return True


def _check_post_failure_interval(
    fail_ex: _ActionExecution,
    strict_passes: list[_ActionExecution],
    index: _ActionEvidenceIndex,
) -> tuple[dict[str, tuple[int, int, int]], bool]:
    """Scan `(fail_ex, latest_pass)` at exact `(ev, clause, seg)` granularity in O(log N + K)."""
    proven_passes = [p for p in strict_passes if p.lint_proven_clean]
    if not proven_passes:
        return {}, False
    latest_pass = max(proven_passes, key=lambda e: (e.event_index, e.clause_index, e.seg_index))
    fail_pos = (fail_ex.event_index, fail_ex.clause_index, fail_ex.seg_index)
    pass_pos = (latest_pass.event_index, latest_pass.clause_index, latest_pass.seg_index)

    in_fail_scope, dir_overlaps, canon_targets = _make_scope_matchers(fail_ex, index.base_dirs)
    edit_positions: dict[str, tuple[int, int, int]] = {}

    def _record_edit(path: str, pos: tuple[int, int, int]) -> bool:
        if _is_linter_config_path(path):
            return False
        if in_fail_scope(path):
            cp = _canonical_scope_path(path, index.base_dirs)
            prev = edit_positions.get(cp)
            if prev is None or pos > prev:
                edit_positions[cp] = pos
        return True

    # O(log N) binary-search range checks on sorted event arrays (R4-NB1)
    opq_lo = bisect_right(index._opaque_write_evs, fail_ex.event_index)
    if (
        opq_lo < len(index._opaque_write_evs)
        and index._opaque_write_evs[opq_lo] < latest_pass.event_index
    ):
        return {}, False

    ed_lo = bisect_right(index._tracked_edit_evs, fail_ex.event_index)
    ed_hi = bisect_left(index._tracked_edit_evs, latest_pass.event_index)
    for ev_idx, raw_fp, _is_create in index.tracked_file_edits[ed_lo:ed_hi]:
        if not raw_fp:
            return {}, False
        norm_p = normalize_path(raw_fp, base_dirs=index.base_dirs)
        if not _record_edit(norm_p, (ev_idx, -1, -1)):
            return {}, False

    cmd_lo = bisect_left(index._cached_cmd_evs, fail_ex.event_index)
    cmd_hi = bisect_right(index._cached_cmd_evs, latest_pass.event_index)
    for cc in index.cached_commands[cmd_lo:cmd_hi]:
        ev_idx = cc.cmd.event_index
        for ci, cl in enumerate(cc.clauses):
            if ev_idx == fail_ex.event_index and ci < fail_ex.clause_index:
                continue
            if ev_idx == latest_pass.event_index and ci > latest_pass.clause_index:
                continue
            # Check clause-level outer redirect (`done > b.py`, `fi > b.py`, `(echo) > b.py`)!
            if cl.has_outer_redirect and (
                (ev_idx, ci, len(cl.segments)) > fail_pos and (ev_idx, ci, -1) < pass_pos
            ):
                return {}, False
            for si, seg in enumerate(cl.segments):
                cur_pos = (ev_idx, ci, si)
                if cur_pos <= fail_pos or cur_pos >= pass_pos:
                    continue
                exact_w, _created_w, dirs_w, is_complete = _cached_segment_delta_writes(
                    index, cc, ci, si, seg
                )
                if is_complete:
                    for p in exact_w:
                        if not _record_edit(p, cur_pos):
                            return {}, False
                    for d in dirs_w:
                        if dir_overlaps(d):
                            return {}, False
                elif ev_idx == fail_ex.event_index:
                    # Strictly gated trailing probe exemption inside fail_ex's own Bash call (N7)
                    if not _post_fail_trailing_probe_exempt(
                        seg, cc, fail_ex, index, in_fail_scope, dir_overlaps, canon_targets
                    ):
                        return {}, False
                else:
                    return {}, False

    return edit_positions, True


def _lint_failure_covered_by_baseline_delta(
    fail_ex: _ActionExecution,
    passed_runs: list[_ActionExecution],
    strict_passes: list[_ActionExecution],
    index: _ActionEvidenceIndex,
) -> bool:
    """Prove narrow ruff re-run covers broader failure via clean baseline + exact edit delta.

    Soundness requirements (ALL must hold):
    1. Only file-independent `ruff:check` is eligible (excludes cross-file linters like
       `eslint`, `pylint`, `clippy`, `golangci-lint`) (R4-B1).
    2. A compatible, option-equivalent, proven-clean earlier passing lint run `base_ex` covered
       `fail_ex`'s scope (external `/...` targets require an explicit matching baseline).
    3. Every event/clause/segment in `(base_ex, fail_ex)` is provably bounded (no opaque writes,
       no linter config edits, no newly-created in-scope files that could trigger cross-file
       `I001` import-sorting shifts, no outer redirects, no overlapping recursive dir writes).
    4. Any in-scope file explicitly named in `fail_ex`'s output is ALSO required to have a
       later clean pass (R4-B1).
    5. Every intervening event/segment in `(fail_ex, latest_pass)` is also bounded (N1/B6/N7).
    6. At least one file inside `fail_ex`'s scope was modified in `(base_ex, fail_ex)`, and
       EVERY required in-scope file has a strict proven-clean pass chronologically AFTER its
       latest edit/failure (N2/N3/R4-B1).
    """
    # R4-B1: Restrict baseline-delta strictly to file-independent `ruff:check`!
    if fail_ex.target_key != "ruff:check":
        return False
    proven_passes = [p for p in strict_passes if p.lint_proven_clean and p.targets]
    if not proven_passes or fail_ex.clause_index < 0:
        return False

    has_external_fail_target = any(ft.startswith("/") for ft in fail_ex.targets)
    fail_pos = (fail_ex.event_index, fail_ex.clause_index, fail_ex.seg_index)

    # Fast O(log N) reuse when a later failure with identical scope/options was ALREADY proven
    # clean across `[base_pos, latest_pass]` covering `fail_pos`, AND >=1 file in the span was
    # strictly dirty at `fail_pos` (R4-NB1 + R6-B1)!
    delta_sig = (
        fail_ex.target_key,
        fail_ex.targets,
        fail_ex.cwd_sub,
        fail_ex.excluded,
        fail_ex.is_filtered,
        fail_ex.filter_expr,
        fail_ex.lint_rule_flags,
        fail_ex.lint_config_flags,
    )
    for (
        sp_base,
        sp_fail,
        sp_dirty_starts,
        sp_dirty_ends,
        sp_passes,
    ) in index._proven_delta_spans.get(delta_sig, ()):
        if sp_base < fail_pos < sp_fail:
            # Check in O(log E) whether `fail_pos` lies strictly inside any `(e_pos, next_pass_pos)`
            di_idx = bisect_left(sp_dirty_starts, fail_pos) - 1
            if di_idx < 0 or not (sp_dirty_starts[di_idx] < fail_pos < sp_dirty_ends[di_idx]):
                continue
            in_fail_scope, _, _ = _make_scope_matchers(fail_ex, index.base_dirs)
            named_fails: set[str] = set()
            for ff in fail_ex.failed_items:
                if in_fail_scope(ff):
                    named_fails.add(_canonical_scope_path(ff, index.base_dirs))
            fail_cc = index._cached_cmd_by_ev.get(fail_ex.event_index)
            if fail_cc is not None and fail_cc.combined_output:
                clean_fail_out = _strip_unified_diff_hunks(fail_cc.combined_output)
                for raw_fp in set(_RUFF_CONCISE_ERR_RE.findall(clean_fail_out)) | set(
                    _RUFF_FULL_ERR_RE.findall(clean_fail_out)
                ):
                    norm_fp = normalize_path(
                        _resolve_seg_path(raw_fp, fail_ex.cwd_sub), base_dirs=index.base_dirs
                    )
                    if in_fail_scope(norm_fp):
                        named_fails.add(_canonical_scope_path(norm_fp, index.base_dirs))
            if not named_fails or _passes_cover_edits_chronologically(
                named_fails, {nf: fail_pos for nf in named_fails}, sp_passes, index.base_dirs
            ):
                return True

    # 1. Find latest prior proven-clean, option-equivalent baseline covering `fail_ex`.
    # Pre-index `passed_runs` by top-level target root (cached by `id(passed_runs)`) so many
    # distinct lint scopes (`pkg0`, `pkg1`, ...) stay O(N log N) instead of O(N^2) (R7-NB2)!
    pr_id = id(passed_runs)
    pr_bucket_cache = index._lint_pass_buckets_cache.get(pr_id)
    if pr_bucket_cache is None:
        buckets: dict[str, list[_ActionExecution]] = {}
        for p in passed_runs:
            if not p.lint_proven_clean or p.status != "succeeded":
                continue
            if not p.targets:
                buckets.setdefault("", []).append(p)
            else:
                seen_r: set[str] = set()
                for pt in p.targets:
                    cpt = _canonical_scope_path(pt, index.base_dirs)
                    root_k = "/" if cpt.startswith("/") else cpt.split("/", 1)[0]
                    if root_k not in seen_r:
                        seen_r.add(root_k)
                        buckets.setdefault(root_k, []).append(p)
        pr_bucket_cache = (
            passed_runs,
            buckets,
            {k: [e.event_index for e in v] for k, v in buckets.items()},
        )
        index._lint_pass_buckets_cache[pr_id] = pr_bucket_cache

    _, buckets_map, _ = pr_bucket_cache
    if fail_ex.targets:
        cand_roots = {
            "/"
            if _canonical_scope_path(ft, index.base_dirs).startswith("/")
            else ft.split("/", 1)[0]
            for ft in fail_ex.targets
        }
        cand_roots.add("")
        cand_pool: list[_ActionExecution] = []
        seen_pid: set[int] = set()
        for rk in cand_roots:
            for p in buckets_map.get(rk, ()):
                pid = id(p)
                if pid not in seen_pid:
                    seen_pid.add(pid)
                    cand_pool.append(p)
        if len(cand_roots) > 1:
            cand_pool.sort(key=lambda e: (e.event_index, e.clause_index, e.seg_index))
    else:
        cand_pool = passed_runs
    cand_evs = [p.event_index for p in cand_pool]

    base_search_hi = bisect_right(cand_evs, fail_ex.event_index)
    base_ex: _ActionExecution | None = None
    for p_idx in range(base_search_hi - 1, -1, -1):
        p = cand_pool[p_idx]
        p_pos = (p.event_index, p.clause_index, p.seg_index)
        if p_pos >= fail_pos or p.clause_index < 0:
            continue
        if p.status != "succeeded" or not p.lint_proven_clean:
            continue
        if p.is_filtered and not (
            fail_ex.is_filtered and _filter_covers(p.filter_expr, fail_ex.filter_expr)
        ):
            continue
        if not _lint_options_compatible(p, fail_ex, is_baseline=True):
            continue
        if not _pass_exclusions_allow_fail(p, fail_ex):
            continue
        if not _cwd_compatible(p.cwd_sub, fail_ex.cwd_sub, fail_targets=fail_ex.targets):
            continue
        is_p_wrap = p.target_key.startswith("lint:")
        if not (is_p_wrap or p.target_key == fail_ex.target_key):
            continue
        if not p.targets:
            if has_external_fail_target:
                continue
        elif not fail_ex.targets or not all(
            any(_target_covers(bt, ft) for bt in p.targets) for ft in fail_ex.targets
        ):
            continue
        base_ex = p
        break

    if base_ex is None:
        return False

    base_pos = (base_ex.event_index, base_ex.clause_index, base_ex.seg_index)

    in_fail_scope, dir_overlaps, _ = _make_scope_matchers(fail_ex, index.base_dirs)

    # 2. Check opaque non-command tools strictly between base_ex and fail_ex (O(log N))
    opq_lo = bisect_right(index._opaque_write_evs, base_ex.event_index)
    if (
        opq_lo < len(index._opaque_write_evs)
        and index._opaque_write_evs[opq_lo] < fail_ex.event_index
    ):
        return False

    edit_positions: dict[str, tuple[int, int, int]] = {}
    edit_events: list[tuple[tuple[int, int, int], str]] = []

    def _record_edit(path: str, pos: tuple[int, int, int], *, is_create: bool = False) -> bool:
        if _is_linter_config_path(path):
            return False
        if in_fail_scope(path):
            cp = _canonical_scope_path(path, index.base_dirs)
            # R4-B1: Creating a brand-new in-scope file can shift ruff I001 first-party imports
            # in untouched sibling files! Fail closed unless the file was already read earlier.
            if is_create:
                first_read = index._file_read_first_ev.get(cp.lower())
                if first_read is None or first_read >= pos[0]:
                    return False
            edit_events.append((pos, cp))
            prev = edit_positions.get(cp)
            if prev is None or pos > prev:
                edit_positions[cp] = pos
        return True

    # 3. Check non-command file edits strictly between base_ex and fail_ex (O(log N))
    ed_lo = bisect_right(index._tracked_edit_evs, base_ex.event_index)
    ed_hi = bisect_left(index._tracked_edit_evs, fail_ex.event_index)
    for ev_idx, raw_fp, is_create in index.tracked_file_edits[ed_lo:ed_hi]:
        if not raw_fp:
            return False
        norm_p = normalize_path(raw_fp, base_dirs=index.base_dirs)
        if not _record_edit(norm_p, (ev_idx, -1, -1), is_create=is_create):
            return False

    # 4. Check command segments in exact half-open interval (base_pos, fail_pos) (O(log N))
    cmd_lo = bisect_left(index._cached_cmd_evs, base_ex.event_index)
    cmd_hi = bisect_right(index._cached_cmd_evs, fail_ex.event_index)
    for cc in index.cached_commands[cmd_lo:cmd_hi]:
        ev_idx = cc.cmd.event_index
        for ci, cl in enumerate(cc.clauses):
            if ev_idx == base_ex.event_index and ci < base_ex.clause_index:
                continue
            if ev_idx == fail_ex.event_index and ci > fail_ex.clause_index:
                continue
            if cl.has_outer_redirect and (
                (ev_idx, ci, len(cl.segments)) > base_pos and (ev_idx, ci, -1) < fail_pos
            ):
                return False
            for si, seg in enumerate(cl.segments):
                cur_pos = (ev_idx, ci, si)
                if cur_pos <= base_pos or cur_pos >= fail_pos:
                    continue
                exact_w, created_w, dirs_w, is_complete = _cached_segment_delta_writes(
                    index, cc, ci, si, seg
                )
                if not is_complete:
                    return False
                for p in exact_w:
                    if not _record_edit(p, cur_pos, is_create=(p in created_w)):
                        return False
                for d in dirs_w:
                    if dir_overlaps(d):
                        return False

    # 5. Must have observed >=1 in-scope edit in `(base_ex, fail_ex)`
    if not edit_positions:
        return False

    # 6. R4-B1: Any in-scope file explicitly named in `fail_ex`'s diagnostic output MUST also
    #    be covered by a later clean pass (never ignore named failing files!).
    for ff in fail_ex.failed_items:
        if in_fail_scope(ff):
            cp = _canonical_scope_path(ff, index.base_dirs)
            prev = edit_positions.get(cp)
            if prev is None or fail_pos > prev:
                edit_positions[cp] = fail_pos
    fail_cc = index._cached_cmd_by_ev.get(fail_ex.event_index)
    if fail_cc is not None and fail_cc.combined_output:
        clean_fail_out = _strip_unified_diff_hunks(fail_cc.combined_output)
        for raw_fp in set(_RUFF_CONCISE_ERR_RE.findall(clean_fail_out)) | set(
            _RUFF_FULL_ERR_RE.findall(clean_fail_out)
        ):
            norm_fp = normalize_path(
                _resolve_seg_path(raw_fp, fail_ex.cwd_sub), base_dirs=index.base_dirs
            )
            if in_fail_scope(norm_fp):
                cp = _canonical_scope_path(norm_fp, index.base_dirs)
                prev = edit_positions.get(cp)
                if prev is None or fail_pos > prev:
                    edit_positions[cp] = fail_pos

    # 7. Check >=1 in-scope file was still dirty at `fail_pos` (not already clean before
    # `fail_pos`!), then extend soundness across `(fail_ex, latest_pass)` and merge post-fail edits!
    # Slice the root-bucketed `cand_pool` via bisect so distinct lint scopes stay fast (R7-NB2)!
    delta_pass_lo = bisect_right(cand_evs, base_ex.event_index)
    all_delta_passes = [
        p
        for p in cand_pool[delta_pass_lo:]
        if p.lint_proven_clean
        and p.targets
        and _lint_options_compatible(p, fail_ex, is_baseline=False)
        and (p.target_key.startswith("lint:") or p.target_key == fail_ex.target_key)
    ]
    pre_fail_passes = [
        p for p in all_delta_passes if (p.event_index, p.clause_index, p.seg_index) < fail_pos
    ]
    pre_max_exact: dict[str, tuple[int, int, int]] = {}
    pre_dir_passes: list[tuple[tuple[int, int, int], str]] = []
    for p in pre_fail_passes:
        p_pos = (p.event_index, p.clause_index, p.seg_index)
        for pt in p.targets:
            cpt = _canonical_scope_path(pt, index.base_dirs)
            prev_p = pre_max_exact.get(cpt)
            if prev_p is None or p_pos > prev_p:
                pre_max_exact[cpt] = p_pos
            if not cpt.lower().endswith(_TARGET_FILE_EXTS):
                pre_dir_passes.append((p_pos, cpt))
    dirty_at_fail = False
    req_pos = dict(edit_positions)
    for cp, pos in list(req_pos.items()):
        if pos < fail_pos:
            already_clean = pre_max_exact.get(cp, (-1, -1, -1)) > pos or any(
                p_pos > pos and _target_covers(pt, cp) for p_pos, pt in pre_dir_passes
            )
            if not already_clean:
                dirty_at_fail = True
                req_pos[cp] = fail_pos
        elif pos == fail_pos:
            dirty_at_fail = True
    if not dirty_at_fail:
        return False

    post_edits, post_ok = _check_post_failure_interval(fail_ex, proven_passes, index)
    if not post_ok:
        return False
    for cp, pos in post_edits.items():
        prev = req_pos.get(cp)
        if prev is None or pos > prev:
            req_pos[cp] = pos

    # 8. Every required in-scope file must have a proven-clean strict pass AFTER its latest edit!
    ok = _passes_cover_edits_chronologically(
        set(req_pos.keys()), req_pos, all_delta_passes, index.base_dirs
    )
    if ok and edit_events:
        # Build merged disjoint `(edit_pos, next_pass_pos)` dirty intervals for exact O(log E)
        # reuse on earlier failures in the same span (R6-B1)!
        passes_by_file: dict[str, list[tuple[int, int, int]]] = {}
        all_dir_passes: list[tuple[tuple[int, int, int], str]] = []
        for p in all_delta_passes:
            p_pos = (p.event_index, p.clause_index, p.seg_index)
            for pt in p.targets:
                cpt = _canonical_scope_path(pt, index.base_dirs)
                passes_by_file.setdefault(cpt, []).append(p_pos)
                if not cpt.lower().endswith(_TARGET_FILE_EXTS):
                    all_dir_passes.append((p_pos, cpt))
        for plist in passes_by_file.values():
            plist.sort()
        all_dir_passes.sort()
        raw_intervals: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
        for e_pos, cp in edit_events:
            next_p = fail_pos
            plist = passes_by_file.get(cp)
            if plist:
                ni = bisect_right(plist, e_pos)
                if ni < len(plist) and plist[ni] < next_p:
                    next_p = plist[ni]
            for dp_pos, dp_t in all_dir_passes:
                if dp_pos >= next_p:
                    break
                if dp_pos > e_pos and _target_covers(dp_t, cp):
                    next_p = dp_pos
                    break
            if e_pos < next_p:
                raw_intervals.append((e_pos, next_p))
        raw_intervals.sort()
        merged_starts: list[tuple[int, int, int]] = []
        merged_ends: list[tuple[int, int, int]] = []
        for s_pos, e_end in raw_intervals:
            if merged_starts and s_pos < merged_ends[-1]:
                if e_end > merged_ends[-1]:
                    merged_ends[-1] = e_end
            else:
                merged_starts.append(s_pos)
                merged_ends.append(e_end)
        index._proven_delta_spans.setdefault(delta_sig, []).append(
            (base_pos, fail_pos, merged_starts, merged_ends, all_delta_passes)
        )
    return ok


def _failure_is_covered_by_passes(
    cat: str,
    fail_ex: _ActionExecution,
    passed_runs: list[_ActionExecution],
    *,
    index: _ActionEvidenceIndex | None = None,
) -> bool:
    """Return True if later passing runs supersede `fail_ex` (R6-B1/I1..I4, R7-B3/B4/I2/I3)."""
    all_later_passes = [
        p
        for p in passed_runs
        if p.event_index > fail_ex.event_index and p.status in ("succeeded", "indeterminate")
    ]
    if not all_later_passes:
        return False

    if cat == "test_run":
        # Exploratory missing-script / manifest error (`npm test` -> Missing script)
        # never matched any tests, so any subsequent real passing test run clears it.
        if fail_ex.is_exploratory_missing:
            return True
        fail_eco = _test_ecosystem(fail_ex.target_key)
        all_eco_passes = [
            p
            for p in all_later_passes
            if (
                p.target_key.split(":", 1)[0] == fail_ex.target_key.split(":", 1)[0]
                if fail_ex.is_make_dep_error
                else (
                    fail_eco == "generic" or _test_ecosystem(p.target_key) in (fail_eco, "generic")
                )
            )
        ]
        if not all_eco_passes:
            return False
        # R7-B3: Invocation errors (exit 127/4/5) are cleared by any later real pass
        # in the SAME ecosystem, even in a different subdir.
        if fail_ex.is_invocation_error:
            return True
        # R7-B3: Pytest collection ImportError at root is cleared by a full run in a
        # DIFFERENT subdirectory (wrong-dir invocation), NOT by a narrow file in the same dir!
        if fail_ex.is_collection_error and any(
            p.cwd_sub != fail_ex.cwd_sub and not p.targets and not p.is_filtered
            for p in all_eco_passes
        ):
            return True

        eco_passes = [
            p
            for p in all_eco_passes
            if _cwd_compatible(p.cwd_sub, fail_ex.cwd_sub, fail_targets=fail_ex.targets)
        ]
        if not eco_passes:
            return False

        valid_passes: list[_ActionExecution] = []
        for p in eco_passes:
            if not _pass_exclusions_allow_fail(p, fail_ex):
                continue
            nodeid_k_match = (
                bool(fail_ex.targets)
                and not fail_ex.is_filtered
                and p.filter_expr.startswith("-k:")
                and not re.search(r"\bnot\b", p.filter_expr[3:])
                and all(
                    "::" in ft and p.filter_expr[3:].strip("'\"") in ft.split("::", 1)[1].lower()
                    for ft in fail_ex.targets
                )
            )
            # R8-B3 / R9-I2: `-k 'not X'` requires ALL `and`-clauses to be negated (rejects
            # `-k 'not slow and auth'`) AND refuses coverage if `X` matches a failing target OR
            # a `FAILED path::test_name` line from the failing output!
            neg_filter_ok = False
            if fail_ex.targets and not fail_ex.is_filtered:
                if re.fullmatch(r"-m:not\s+[^|]+", p.filter_expr):
                    m_parts = [
                        pt.strip() for pt in re.split(r"\band\b", p.filter_expr[3:]) if pt.strip()
                    ]
                    neg_filter_ok = bool(m_parts) and all(pt.startswith("not ") for pt in m_parts)
                elif re.fullmatch(r"-k:not\s+[^|]+", p.filter_expr):
                    k_parts = [
                        pt.strip() for pt in re.split(r"\band\b", p.filter_expr[3:]) if pt.strip()
                    ]
                    if k_parts and all(pt.startswith("not ") for pt in k_parts):
                        neg_toks = [
                            tok.lower()
                            for tok in re.findall(r"[A-Za-z0-9_]+", p.filter_expr[3:])
                            if tok.lower() not in ("not", "and", "or")
                        ]
                        hay_targets = set(fail_ex.targets) | set(fail_ex.failed_items)
                        neg_filter_ok = not any(
                            nt in ft.lower() for nt in neg_toks for ft in hay_targets
                        )
            if (
                not p.is_filtered
                or (fail_ex.is_filtered and _filter_covers(p.filter_expr, fail_ex.filter_expr))
                or nodeid_k_match
                or neg_filter_ok
                or (
                    p.target_key.startswith("tox:")
                    and p.filter_expr.startswith("-e:")
                    and not fail_ex.target_key.startswith("tox:")
                )
                or (
                    fail_ex.targets
                    and not fail_ex.is_filtered
                    and p.filter_expr.startswith("script:")
                    and "unit" in p.filter_expr
                    and not any(
                        k in ft.lower() for ft in fail_ex.targets for k in ("e2e", "integration")
                    )
                )
            ):
                valid_passes.append(p)

        if not valid_passes:
            return False

        if any(not p.targets for p in valid_passes):
            return True

        union_targets: set[str] = set()
        for p in valid_passes:
            union_targets.update(p.targets)

        if not fail_ex.targets:
            # R7-I3: `cd backend && pytest` -> `pytest backend`,
            # or `pnpm --filter web test` -> `npx vitest run apps/web`
            if fail_ex.cwd_sub:
                if fail_ex.cwd_sub.startswith("ws:"):
                    if any(_ws_matches_dir(fail_ex.cwd_sub, pt) for pt in union_targets):
                        return True
                elif any(_target_covers(pt, fail_ex.cwd_sub) for pt in union_targets):
                    return True
            if any(
                t in ("tests", "test", "spec", "specs", "src/tests", "src/test")
                for t in union_targets
            ):
                return True
            # Split runs (`pytest tests/unit` then `pytest tests/integration` as separate commands)
            if len(valid_passes) >= 2:
                dir_targets = {
                    t
                    for t in union_targets
                    if "." not in posixpath.basename(t)
                    and "::" not in t
                    and not t.startswith(("cargo-pkg:", "cargo-test:"))
                }
                if len(dir_targets) >= 2:
                    return True
            return False

        return all(any(_target_covers(pt, ft) for pt in union_targets) for ft in fail_ex.targets)

    # Non-test_run categories: check invocation error before cwd scoping
    if fail_ex.is_invocation_error:
        return True

    later_passes = [
        p
        for p in all_later_passes
        if _cwd_compatible(p.cwd_sub, fail_ex.cwd_sub, fail_targets=fail_ex.targets)
    ]
    if not later_passes:
        return False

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
        strict_passes = [
            p
            for p in compatible_passes
            if p.lint_proven_clean and _lint_options_compatible(p, fail_ex, is_baseline=False)
        ]
        if fail_ex.failed_items and strict_passes:
            if index is None:
                strict_targets = {pt for p in strict_passes for pt in p.targets}
                if all(
                    any(_target_covers(pt, ff) for pt in strict_targets)
                    for ff in fail_ex.failed_items
                ):
                    return True
            else:
                post_edits, post_ok = _check_post_failure_interval(fail_ex, strict_passes, index)
                if post_ok:
                    fail_pos = (fail_ex.event_index, fail_ex.clause_index, fail_ex.seg_index)
                    req_edit_pos: dict[str, tuple[int, int, int]] = {
                        _canonical_scope_path(ff, index.base_dirs): fail_pos
                        for ff in fail_ex.failed_items
                    }
                    for cp, pos in post_edits.items():
                        prev = req_edit_pos.get(cp)
                        if prev is None or pos > prev:
                            req_edit_pos[cp] = pos
                    if _passes_cover_edits_chronologically(
                        set(req_edit_pos.keys()), req_edit_pos, strict_passes, index.base_dirs
                    ):
                        return True
        if not fail_ex.targets:
            if len(union_targets) >= 2 and bool(union_targets & {"tests", "test", "spec"}):
                return True
            return index is not None and _lint_failure_covered_by_baseline_delta(
                fail_ex, passed_runs, strict_passes, index
            )
        if all(any(_target_covers(pt, ft) for pt in union_targets) for ft in fail_ex.targets):
            return True
        return index is not None and _lint_failure_covered_by_baseline_delta(
            fail_ex, passed_runs, strict_passes, index
        )

    if cat == "build":
        compatible_passes = [
            p
            for p in later_passes
            if p.target_key.startswith("build:")
            or (
                p.target_key.startswith("typecheck:")
                and fail_ex.target_key.startswith("typecheck:")
            )
            or p.target_key == fail_ex.target_key
        ]
        if not compatible_passes:
            return False
        if any(not p.targets for p in compatible_passes):
            return True
        union_targets = set()
        for p in compatible_passes:
            union_targets.update(p.targets)
        if not fail_ex.targets:
            # R9-I3 / R10: When error output named specific failing files, check coverage!
            if fail_ex.failed_items:
                return all(
                    any(_target_covers(pt, ff) for pt in union_targets)
                    for ff in fail_ex.failed_items
                )
            if fail_ex.cwd_sub and any(_target_covers(pt, fail_ex.cwd_sub) for pt in union_targets):
                return True
            src_roots = ("src", "app", "lib", "packages", "pkg")
            return any(
                (t in src_roots or t.startswith(tuple(f"{r}/" for r in src_roots)))
                and not t.lower().endswith(_TARGET_FILE_EXTS)
                for t in union_targets
            )
        return all(any(_target_covers(pt, ft) for pt in union_targets) for ft in fail_ex.targets)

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
    exit_code_could_be_masked = (
        clause.has_pipe or clause.has_or_chain or not clause.is_last_clause or seg.inner_exit_masked
    )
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
    if p == _START_PWD_SENTINEL:
        return "."
    if p.startswith(_START_PWD_SENTINEL + "/"):
        return p[len(_START_PWD_SENTINEL) + 1 :] or "."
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
        clean_op_args = _strip_shell_redirects(args)
        target_dir: str | None = None
        pos: list[str] = []
        a_i = 0
        while a_i < len(clean_op_args):
            a = clean_op_args[a_i]
            if (
                prog in ("cp", "mv")
                and a in ("-t", "--target-directory")
                and a_i + 1 < len(clean_op_args)
            ):
                target_dir = clean_op_args[a_i + 1]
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
            for a in clean_op_args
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


_CI_BAD_TOKENS: frozenset[str] = frozenset(
    {
        "failure",
        "failed",
        "fail",
        "timed_out",
        "cancelled",
        "canceled",
        "cancel",
        "action_required",
        "startup_failure",
    }
)
_CI_PEND_TOKENS: frozenset[str] = frozenset(
    {"pending", "in_progress", "queued", "waiting", "requested", "expected", "running", "stale"}
)
_CI_OK_TOKENS: frozenset[str] = frozenset(
    {"success", "successful", "pass", "passed", "passing", "skipping", "skipped", "neutral"}
)

# Build regexes directly from the token sets so they can NEVER drift apart (R10-B6)!
_CI_DELIM_L = r'(?:^|[\s:=/,;|"\'\(\)\[\]])'
_CI_DELIM_R = r'(?=$|[\s:=/,;|"\'\(\)\[\]])'
_CI_FAIL_TOKEN_RE = re.compile(
    rf"{_CI_DELIM_L}(?:(?i:{'|'.join(sorted(_CI_BAD_TOKENS))})|ERROR){_CI_DELIM_R}"
)
_CI_PEND_TOKEN_RE = re.compile(
    rf"{_CI_DELIM_L}(?i:{'|'.join(sorted(_CI_PEND_TOKENS))}){_CI_DELIM_R}"
)
_CI_OK_TOKEN_RE = re.compile(rf"{_CI_DELIM_L}(?i:{'|'.join(sorted(_CI_OK_TOKENS))}){_CI_DELIM_R}")
_CI_ZERO_COUNT_RE = re.compile(
    r"\b0\s+(?:cancelled|canceled|failed|failing|pending|in_progress|queued)\b", re.I
)
_GIT_ONELINE_RE = re.compile(r"^[0-9a-f]{7,40}\s+\S")
_PR_CHECKS_COL2_STATES: frozenset[str] = frozenset(
    {"pass", "fail", "pending", "skipping", "cancel", "success", "failure", "cancelled", "canceled"}
)
_PYTEST_FAILED_NODEID_RE = re.compile(r"^\s*FAILED\s+([^\s]+::[^\s]+)", re.MULTILINE)
_TYPECHECK_ERR_FILE_RE = re.compile(
    r"^\s*([A-Za-z0-9_./-]+\.(?:py|ts|tsx|js|jsx|mjs|cjs))(?::\d+|\(\d+,\d+\)):.*?\berror\b",
    re.MULTILINE | re.I,
)
_MYPY_ERR_FILES_COUNT_RE = re.compile(r"Found\s+\d+\s+errors?\s+in\s+(\d+)\s+files?", re.I)


_CI_UPPER_ENUM_FAIL: frozenset[str] = frozenset(
    {
        "FAILURE",
        "ERROR",
        "TIMED_OUT",
        "CANCELLED",
        "CANCELED",
        "ACTION_REQUIRED",
        "STARTUP_FAILURE",
        "FAILED",
        "FAIL",
    }
)
_CI_UPPER_ENUM_PEND: frozenset[str] = frozenset(
    {"IN_PROGRESS", "QUEUED", "PENDING", "WAITING", "REQUESTED", "EXPECTED", "STALE"}
)
_CI_UPPER_ENUM_OK: frozenset[str] = frozenset(
    {"SUCCESS", "SUCCESSFUL", "PASS", "PASSED", "SKIPPED", "SKIPPING", "NEUTRAL"}
)
# Generated directly from all CI status token sets so splitters can NEVER drift (R16-I2)!
_CI_SPLIT_STATUS_ALT: str = "|".join(
    sorted(
        _CI_UPPER_ENUM_FAIL
        | _CI_UPPER_ENUM_PEND
        | _CI_UPPER_ENUM_OK
        | _CI_BAD_TOKENS
        | _CI_PEND_TOKENS
        | _CI_OK_TOKENS
        | {"COMPLETED", "OPEN", "MERGEABLE", "BLOCKED"},
        key=len,
        reverse=True,
    )
)
_CI_CONTAINER_KEYS: frozenset[str] = frozenset(
    {
        "statusCheckRollup",
        "check_runs",
        "checks",
        "statuses",
        "jobs",
        "workflow_runs",
        "conclusion",
        "bucket",
        "pullRequest",
    }
)


def _decode_json_stream(text: str) -> tuple[list[Any], bool]:
    """Decode line-anchored JSON values ONLY (never `"x"` or `[1]` mid-line, R11-B1).

    Returns `(decoded_objects, has_ci_json_container)`.
    """
    dec = json.JSONDecoder()
    objs: list[Any] = []
    n = len(text)
    i = 0
    failed_attempts = 0
    at_line_start = True
    while i < n:
        ch = text[i]
        if ch in " \t\r":
            i += 1
            continue
        if ch == "\n":
            at_line_start = True
            i += 1
            continue
        if at_line_start and ch in '{["':
            if failed_attempts >= 64:
                break
            try:
                val, end = dec.raw_decode(text, i)
                # For a bare JSON string `"..."`, require it to be the ENTIRE line (not CSV
                # `"lint","SUCCESS","https://x"` or a quoted phrase before text)!
                if isinstance(val, str):
                    nl = text.find("\n", end)
                    rest_of_line = text[end : (n if nl == -1 else nl)].strip()
                    if rest_of_line:
                        at_line_start = False
                        i += 1
                        continue
                objs.append(val)
                i = end
                at_line_start = False
                continue
            except (ValueError, RecursionError):
                failed_attempts += 1
        at_line_start = False
        nl = text.find("\n", i)
        if nl == -1:
            break
        i = nl + 1
        at_line_start = True

    def _is_ci_container(node: Any) -> bool:
        if isinstance(node, dict):
            return bool(_CI_CONTAINER_KEYS & node.keys())
        if isinstance(node, list) and node:
            return any(
                isinstance(x, dict) and bool(_CI_CONTAINER_KEYS & x.keys()) for x in node[:5]
            )
        return False

    has_container = any(_is_ci_container(o) for o in objs)
    return objs, has_container


def _classify_ci_scalar(val: str) -> str:
    s = val.strip()
    if not s:
        return "none"
    low = s.lower()
    if low in _CI_BAD_TOKENS or s == "ERROR" or low == "error":
        return "fail"
    if low in _CI_PEND_TOKENS:
        return "pending"
    if low in _CI_OK_TOKENS:
        return "ok"
    return "none"


def _split_top_level_shell_cmds(raw_cmd: str) -> list[str]:
    """Single O(N) pass splitting `raw_cmd` on unquoted `;`, `\\n`, `&&`, `||` (R17 perf)."""
    out: list[str] = []
    start = 0
    in_sq = False
    in_dq = False
    i = 0
    n = len(raw_cmd)
    while i < n:
        ch = raw_cmd[i]
        if ch == "\\" and not in_sq and i + 1 < n:
            i += 2
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif not in_sq and not in_dq:
            if ch in ";\n":
                seg = raw_cmd[start:i].strip()
                if seg:
                    out.append(seg)
                start = i + 1
            elif raw_cmd[i : i + 2] in ("&&", "||"):
                seg = raw_cmd[start:i].strip()
                if seg:
                    out.append(seg)
                start = i + 2
                i += 2
                continue
        i += 1
    tail = raw_cmd[start:].strip()
    if tail:
        out.append(tail)
    return out


def _slice_gh_run_list_pipeline(raw_cmd: str, *, mode: str = "run_list") -> str:
    """Return ONLY the matching `gh` command slice for `mode` in strictly O(N) (R17-B3)."""
    cmds = _split_top_level_shell_cmds(raw_cmd)
    if not cmds:
        return raw_cmd
    # N2: Exclude only stdout-discarding redirects (`>/dev/null`, `1>/dev/null`, `&>/dev/null`),
    # NEVER stderr redirects like `2>/dev/null`.
    _stdout_null_re = re.compile(r"(?<!2)>\s*/dev/null\b")
    if mode == "rollup":
        cands = [
            c
            for c in cmds
            if not _stdout_null_re.search(c)
            and re.search(r"\bgh\b[^\n]{0,80}\bpr\s+view\b", c)
            and "statuscheckrollup" in c.lower()
        ]
        if cands:
            return cands[-1]
        cands2 = [
            c
            for c in cmds
            if not _stdout_null_re.search(c) and re.search(r"\bgh\b[^\n]{0,80}\bpr\s+view\b", c)
        ]
        return cands2[-1] if cands2 else raw_cmd

    if mode == "run_list":
        cands = [
            c
            for c in cmds
            if not _stdout_null_re.search(c)
            and (
                re.search(r"\bgh\b[^\n]{0,80}\brun\s+list\b", c)
                or (re.search(r"\bgh\b[^\n]{0,80}\bapi\b", c) and "/actions/runs" in c)
            )
        ]
        if cands:
            for c in reversed(cands):
                if re.search(r"(?:--jq|-q|--template|-t|\|\s*jq)\b", c):
                    return c
            return cands[-1]
    return raw_cmd


def _collapse_shell_subst(text: str) -> str:
    """Collapse `$(...)` and backtick command substitutions to `__SUBST__` in O(N) (R18-B1)."""
    if "$(" not in text and "`" not in text:
        return text
    buf: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i : i + 2] == "$(":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if text[i : i + 2] == "$(":
                    depth += 1
                    i += 2
                    continue
                if text[i] == "(":
                    depth += 1
                elif text[i] == ")":
                    depth -= 1
                i += 1
            buf.append("__SUBST__")
            continue
        if text[i] == "`":
            end_bt = text.find("`", i + 1)
            if end_bt != -1:
                buf.append("__SUBST__")
                i = end_bt + 1
                continue
        buf.append(text[i])
        i += 1
    return "".join(buf)


def _has_unconditional_break(inner_text: str) -> bool:
    """Return True iff `inner_text` has a `break` outside `if..fi`, `case..esac`, `&&`/`||`,
    or conditional `{ ... }` blocks (R18-B4)."""
    if "break" not in inner_text:
        return False
    tok_re = re.compile(
        r"&&|\|\||[;|\n()]"
        r"|\b(?:if|fi|case|esac|break)\b"
        r"|(?<![A-Za-z0-9_$])\{(?![A-Za-z0-9_])"
        r"|(?<![A-Za-z0-9_])\}"
    )
    if_depth = 0
    case_depth = 0
    cond_brace_stack: list[bool] = []
    prev_cond_op = False
    for m in tok_re.finditer(inner_text):
        tok = m.group(0)
        if tok in ("&&", "||"):
            prev_cond_op = True
            continue
        if tok == "if":
            if_depth += 1
            prev_cond_op = False
        elif tok == "fi":
            if_depth = max(0, if_depth - 1)
            prev_cond_op = False
        elif tok == "case":
            case_depth += 1
            prev_cond_op = False
        elif tok == "esac":
            case_depth = max(0, case_depth - 1)
            prev_cond_op = False
        elif tok == "{":
            cond_brace_stack.append(prev_cond_op)
            prev_cond_op = False
        elif tok == "}":
            if cond_brace_stack:
                cond_brace_stack.pop()
            prev_cond_op = False
        elif tok == "break":
            in_cond_brace = any(cond_brace_stack)
            if not (if_depth > 0 or case_depth > 0 or in_cond_brace or prev_cond_op):
                return True
            prev_cond_op = False
        else:
            prev_cond_op = False
    return False


def _extract_gh_api_endpoint(args: tuple[str, ...]) -> str:
    """Return ONLY the REST endpoint argument of `gh api` (ignoring flags & redirects, R17-B1)."""
    val_flags = frozenset(
        {
            "-x",
            "--method",
            "-h",
            "--header",
            "-f",
            "--raw-field",
            "--field",
            "-q",
            "--jq",
            "-t",
            "--template",
            "--input",
            "--cache",
            "--hostname",
            "-p",
            "--preview",
        }
    )
    skip_next = False
    i = 0
    n = len(args)
    while i < n:
        a = args[i].strip()
        i += 1
        if not a:
            continue
        if skip_next:
            skip_next = False
            continue
        if a.startswith((">", "<", "2>", "1>", "&>")):
            break
        if a == "--":
            continue
        low = a.lower()
        if low in val_flags:
            skip_next = True
            continue
        if a.startswith("-"):
            continue

        # R19-B1 / R20-B3: Rejoin unquoted `$(...)` or backtick tokens incrementally in O(N)
        # (never re-scanning earlier tokens, and capped to prevent quadratic multi-segment stalls).
        def _update_subst_balance(tok: str, d: int, bt: int) -> tuple[int, int]:
            k = 0
            m_len = len(tok)
            while k < m_len:
                if tok[k : k + 2] == "$(":
                    d += 1
                    k += 2
                    continue
                if tok[k] == "(" and d > 0:
                    d += 1
                elif tok[k] == ")" and d > 0:
                    d -= 1
                elif tok[k] == "`":
                    bt += 1
                k += 1
            return d, bt

        parts = [a]
        d_sub, bt_cnt = _update_subst_balance(a, 0, 0)
        rejoined = 0
        while (d_sub > 0 or bt_cnt % 2 == 1) and i < n and rejoined < 32:
            nxt = args[i].strip()
            i += 1
            rejoined += 1
            parts.append(nxt)
            d_sub, bt_cnt = _update_subst_balance(nxt, d_sub, bt_cnt)
        cur = " ".join(parts) if len(parts) > 1 else a
        ep = _collapse_shell_subst(cur.strip("'\""))
        return ep.split("?", 1)[0].rstrip("/")
    return ""


def _strip_quotes_and_comments_linear(text: str) -> str:
    """Strictly O(N) shell quote + `# comment` masker (never backtracks on unclosed `\\\"`)."""
    buf: list[str] = []
    in_sq = False
    in_dq = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_sq:
            if ch == "'":
                in_sq = False
            buf.append(" ")
            i += 1
            continue
        if in_dq:
            if ch == "\\" and i + 1 < n:
                buf.append("  ")
                i += 2
                continue
            if ch == '"':
                in_dq = False
            buf.append(" ")
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            buf.append(text[i : i + 2])
            i += 2
            continue
        if ch == "'":
            in_sq = True
            buf.append(" ")
            i += 1
            continue
        if ch == '"':
            in_dq = True
            buf.append(" ")
            i += 1
            continue
        if ch == "#" and (i == 0 or text[i - 1] in " \t\n;(&|"):
            nl = text.find("\n", i)
            if nl == -1:
                buf.append(" " * (n - i))
                break
            buf.append(" " * (nl - i))
            i = nl
            continue
        buf.append(ch)
        i += 1
    return "".join(buf)


def _is_constant_target_checks_loop(raw_cmd: str) -> bool:
    """Return True iff `gh pr checks` retries a PROVABLY CONSTANT target in O(N) (R17-B5)."""
    if not raw_cmd or "pr checks" not in raw_cmd:
        return False
    # Unwrap `bash -c '...'` / `sh -c '...'` wrappers if present
    src = raw_cmd
    m_shc = re.search(r"\b(?:bash|sh|zsh)\s+-[a-z]*c\s+(?:'([^']+)'|\"((?:\\.|[^\"\\])+)\")", src)
    if m_shc and "pr checks" in (m_shc.group(1) or m_shc.group(2) or ""):
        src = m_shc.group(1) or m_shc.group(2) or src
    # Collapse consecutive blank lines so 50K `\n` stays fast!
    if "\n\n" in src:
        src = re.sub(r"\n{2,}", "\n", src)
    if len(src) > 16000:
        # Focus on the window around `pr checks`
        idx_pc = src.find("pr checks")
        src = src[max(0, idx_pc - 2000) : idx_pc + 2000]

    unq = _strip_quotes_and_comments_linear(src)
    # R21: Skip quoted/commented mentions of `gh pr checks` (those are masked to spaces in `unq`)
    seq_chks = [
        m
        for m in re.finditer(
            r"\bgh\s+(?:-[A-Za-z]\s+\S+\s+)*pr\s+checks\b((?:>&\d|[^\n;|&)}])*)", src
        )
        if unq[m.start() : m.start() + 2] == "gh"
    ]
    if not seq_chks:
        return False

    # Build O(N) matched loop spans (`for`/`while`/`until` ... `done`) over `unq`
    loop_tok_re = re.compile(
        r"(?:^|[;&|\n(]\s*|\b(?:do|then|else)\s+)"
        r"(?:(for)\s*(?:([A-Za-z_][A-Za-z0-9_]*)\b|\(\()|(until|while)\b)"
        r"|\bdone\b"
    )
    open_stack: list[tuple[int, str | None]] = []
    loop_spans: list[tuple[int, int, str | None]] = []
    for m_lt in loop_tok_re.finditer(unq):
        if m_lt.group(0) == "done":
            if open_stack:
                st_pos, lv = open_stack.pop()
                loop_spans.append((st_pos, m_lt.start(), lv))
        else:
            open_stack.append((m_lt.start(), m_lt.group(2)))
    for st_pos, lv in open_stack:
        loop_spans.append((st_pos, len(unq), lv))

    # Every `gh ... pr checks` call in the command must target the SAME constant PR
    # (never dedupe if another `gh pr checks` in the same command iterates over multiple PRs!)
    norm_targets: set[str] = set()
    any_in_retry_loop = False
    for m_chk in seq_chks:
        chk_start = m_chk.start()
        checks_full = m_chk.group(0)
        # R19-N5 / R22: Strip trailing shell comments & redirects when comparing targets
        norm_t = re.sub(r"(?:^|\s)#.*$", "", checks_full)
        norm_t = re.sub(r"\s*(?:[12]?>&\d|[12]?>\s*\S+)", "", norm_t)
        norm_targets.add(re.sub(r"\s+", " ", norm_t.strip()).replace('"', "").replace("'", ""))
        enclosing = [sp for sp in loop_spans if sp[0] < chk_start < sp[1]]
        if not enclosing:
            continue
        # Outermost enclosing loop covers all nested loop headers/bodies (`for p; do until ...`)
        outer_start = min(sp[0] for sp in enclosing)
        outer_end = max(sp[1] for sp in enclosing)
        inner_start, inner_end, _ = max(enclosing, key=lambda sp: sp[0])
        outer_text = unq[outer_start:outer_end]
        outer_raw = src[outer_start:outer_end]
        inner_text = unq[inner_start:inner_end]
        # R18-B4: An inner `until gh pr checks ...` / `while ! gh pr checks ...` with NOTHING
        # following the call before `; do` (no `| cat`, no `; true`) and no `break`/`|| true`
        # can ONLY terminate (on exit 0) when `gh pr checks` exits 0 for EVERY outer iteration.
        if (
            re.search(r"\b(?:until|while\s+!)\s+[^;\n|&]*$", unq[inner_start:chk_start])
            and re.match(r"^\s*[;\n]\s*do\b", unq[m_chk.end() : inner_end])
            and not re.search(r"\bbreak\b|\|\|\s*(?:true|:)\b", inner_text)
        ):
            any_in_retry_loop = True
            continue

        # R18-B4: Reject ONLY unconditional `break` (outside `if..fi`, `{...}`, `&&`, `||`)
        if _has_unconditional_break(inner_text):
            return False
        # Reject any enclosing loop with `read` (`while IFS= read -r n`, `read n` in body)
        if re.search(
            r"(?:^|[;&|\n(]\s*|\b(?:while|until|do|then|else)\s+)(?:[A-Za-z_]\w*=[^\s;]*\s+)*read\b",
            outer_text,
        ):
            return False
        # Reject any directory/branch/repo-mutating command in ANY enclosing loop
        if re.search(
            r"(?:^|[;&|\n(]\s*|\b(?:do|then|else|env)\s+)"
            r"(?:cd\b|pushd\b|git\s+checkout\b|git\s+switch\b|gh\s+pr\s+checkout\b|"
            r"(?:export\s+|env\s+)?GH_REPO=)",
            outer_text,
        ):
            return False
        # Reject `shift` if positional args (`$1`, `$@`) are used
        if re.search(r"\bshift\b", outer_text) and re.search(
            r"\$(?:[1-9@*]|\{[1-9@*]\})", checks_full
        ):
            return False

        # Collect variables that vary across iterations of ANY enclosing loop
        mutated_vars: set[str] = {lv for _, _, lv in enclosing if lv}
        for m_asgn in re.finditer(
            r"(?:^|[;&|\n]\s*|\b(?:do|then|else|local|export|declare)\s+)"
            r"([A-Za-z_][A-Za-z0-9_]*)=([^\s;&|\n]*)",
            outer_raw,
        ):
            v_name, v_rhs = m_asgn.group(1), m_asgn.group(2)
            if "$" in v_rhs or "`" in v_rhs:
                mutated_vars.add(v_name)
        for m_inc in re.finditer(
            r"(?:\(\([^()\n]{0,80}(?:(\+\+|--)\s*([A-Za-z_][A-Za-z0-9_]*)|"
            r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\+\+|--|[+-]=))|"
            r"\blet\s+([A-Za-z_][A-Za-z0-9_]*)(?:\+\+|--|[+-]=))",
            outer_text,
        ):
            vn = m_inc.group(2) or m_inc.group(3) or m_inc.group(4)
            if vn:
                mutated_vars.add(vn)
        if any(
            re.search(
                rf"(?:\$\{{?{re.escape(v)}\}}?(?![A-Za-z0-9_])|\[\s*\$?{re.escape(v)}\s*\])",
                checks_full,
            )
            for v in mutated_vars
        ):
            return False
        any_in_retry_loop = True

    if len(norm_targets) != 1:
        return False
    if any_in_retry_loop:
        return True
    # Explicit sequential retry of the SAME constant PR (`gh pr checks 5; sleep 60; gh pr checks 5`)
    # R20-B4: Compute effective `(cwd, GH_REPO)` per call (including subshells and inline vs
    # exported env vars) and require every call to run in the exact same context.
    if len(seq_chks) < 2:
        return False
    if not _sequential_checks_same_context(src, unq, seq_chks):
        return False
    return bool(re.search(r"\bsleep\b", unq)) and "$" not in next(iter(norm_targets))


def _read_shell_word_raw(text: str, pos: int) -> tuple[str, bool, int]:
    """Read one full shell word from `src` starting at `pos` (handling `'...'`, `"..."`, and
    mixed segments like `/a/"x"`). Returns `(unquoted_value, has_var_expansion, end_pos)`."""
    n = len(text)
    i = pos
    buf: list[str] = []
    has_var = False
    while i < n and text[i] not in " \t\r\n;|&)}":
        ch = text[i]
        if ch == "'":
            end_sq = text.find("'", i + 1)
            if end_sq == -1:
                buf.append(text[i + 1 :])
                i = n
                break
            buf.append(text[i + 1 : end_sq])
            i = end_sq + 1
        elif ch == '"':
            i += 1
            while i < n and text[i] != '"':
                if text[i] == "\\" and i + 1 < n:
                    nxt = text[i + 1]
                    buf.append(nxt if nxt in ('"', "\\", "$", "`") else "\\" + nxt)
                    i += 2
                    continue
                if text[i] in ("$", "`"):
                    has_var = True
                buf.append(text[i])
                i += 1
            if i < n and text[i] == '"':
                i += 1
        elif ch == "\\" and i + 1 < n:
            buf.append(text[i + 1])
            i += 2
        else:
            if ch in ("$", "`"):
                has_var = True
            buf.append(ch)
            i += 1
    return "".join(buf), has_var, i


def _sequential_checks_same_context(src: str, unq: str, seq_chks: list[re.Match[str]]) -> bool:
    """Return True iff every sequential `gh pr checks` call runs under the same effective
    `(cwd, GH_REPO)` including subshell `(...)` scoping, quoted paths/vars, `export`, and `unset`
    (R20-B4 / R21-B1)."""
    if len(seq_chks) < 2:
        return False
    limit = seq_chks[-1].end()
    chk_starts = {m.start() for m in seq_chks}
    tok_re = re.compile(
        r"\(|\)|&&|\|\||[;|\n]"
        r"|\bexport\b"
        r"|\bunset\b[^\n;|&)]{0,120}\bGH_REPO\b"
        r"|\bGH_REPO="
        r"|\bGH_REPO\b"
        r"|\bcd\b"
        r"|\b(?:pushd|popd|git(?:\s+-C\s+\S+)?\s+(?:checkout|switch)|gh\s+pr\s+checkout)\b"
        r"|\bgh\s+(?:-[A-Za-z]\s+\S+\s+)*pr\s+checks\b"
    )
    stack: list[tuple[str, str, bool]] = [("", "", False)]
    inline_repo = ""
    in_export = False
    step_id = 0
    min_pos = 0
    observed: list[tuple[str, str]] = []
    for m in tok_re.finditer(unq, 0, limit):
        if m.start() < min_pos:
            continue
        tok = m.group(0)
        if tok == "(":
            stack.append(stack[-1])
            inline_repo = ""
            in_export = False
        elif tok == ")":
            if len(stack) > 1:
                stack.pop()
            inline_repo = ""
            in_export = False
        elif tok in ("&&", "||", ";", "|", "\n"):
            inline_repo = ""
            in_export = False
        elif tok == "export":
            in_export = True
        elif tok.startswith("unset"):
            stack[-1] = (stack[-1][0], "", False)
        elif tok == "GH_REPO":
            if in_export:
                stack[-1] = (stack[-1][0], stack[-1][1], True)
        elif tok == "GH_REPO=":
            raw_val, has_var, end_p = _read_shell_word_raw(src, m.end())
            min_pos = end_p
            if has_var:
                step_id += 1
                raw_val = f"__dyn_{step_id}__"
            if in_export or stack[-1][2]:
                stack[-1] = (stack[-1][0], raw_val, True)
            else:
                inline_repo = raw_val
        elif tok == "cd":
            # Read raw target from `src` (never from space-masked `unq`!) so `cd "/a"` works!
            p_arg = m.end()
            while p_arg < len(src) and src[p_arg] in " \t":
                p_arg += 1
            if p_arg >= len(src) or src[p_arg] in ";\n&|)}":
                new_cwd = "~"
            else:
                raw_cd, has_var, end_p = _read_shell_word_raw(src, p_arg)
                min_pos = end_p
                if raw_cd.startswith("/") and not has_var:
                    new_cwd = posixpath.normpath(raw_cd)
                else:
                    step_id += 1
                    new_cwd = f"__rel_{step_id}__"
            stack[-1] = (new_cwd, stack[-1][1], stack[-1][2])
        elif tok.startswith("gh ") and m.start() in chk_starts:
            observed.append((stack[-1][0], inline_repo or stack[-1][1]))
        elif not tok.startswith("gh "):
            step_id += 1
            stack[-1] = (f"__mut_{step_id}__", stack[-1][1], stack[-1][2])
    return len(observed) == len(seq_chks) and len(set(observed)) == 1


def _final_pr_checks_exited_zero(raw_cmd: str, cmd_failed: bool) -> bool:
    """Return True iff exit_code==0 with this command shape indicates a final passing `gh pr checks`
    (bare final command, pure `until`, or single-`break` loop gated on `gh pr checks`)."""
    if cmd_failed or not raw_cmd or "pr checks" not in raw_cmd:
        return False
    src = raw_cmd
    m_shc = re.search(r"\b(?:bash|sh|zsh)\s+-[a-z]*c\s+(?:'([^']+)'|\"((?:\\.|[^\"\\])+)\")", src)
    if m_shc and "pr checks" in (m_shc.group(1) or m_shc.group(2) or ""):
        src = m_shc.group(1) or m_shc.group(2) or src
    if "\n\n" in src:
        src = re.sub(r"\n{2,}", "\n", src)
    if len(src) > 16000:
        idx_pc = src.rfind("pr checks")
        src = src[max(0, idx_pc - 2000) : idx_pc + 2000]
    unq = _strip_quotes_and_comments_linear(src).strip()
    # 1. Final command in the script is bare `gh ... pr checks` (allowing `|| (sleep; gh ...)`,
    #    `|| { sleep; gh ...; }`, inline env vars including quoted values, and `&& echo ...`,
    #    NEVER `| cat` or `|| true`)
    if re.search(
        r"(?:^|[;&|\n({][ \t]*)(?:[A-Za-z_][A-Za-z0-9_]*=[^\s;&|\n]*[ \t]+)*"
        r"gh\s+(?:-[A-Za-z]\s+\S+\s+)*pr\s+checks"
        r"(?:>&\d|[^\n;|&)}])*(?:\s*&&\s*(?:echo|printf)[^\n;|&)}]*)?[\s;})]*$",
        unq,
    ):
        return True
    # 2. Ends with `until gh pr checks ...; do ...; done` (no `break`, no `|| true`)
    if (
        re.search(
            r"\b(?:until|while\s+!)\s+gh\s+(?:-[A-Za-z]\s+\S+\s+)*pr\s+checks"
            r"(?:>&\d|[^\n;|&])*[;\n]\s*do\b",
            unq,
        )
        and not re.search(r"\bbreak\b|\|\|\s*(?:true|:)\b", unq)
        and re.search(r"\bdone\s*$", unq)
    ):
        return True
    # 3. Retry loop whose SOLE `break` is gated directly on `gh pr checks`
    #    (`gh pr checks 5 && break` or `if gh pr checks 5; then break; fi`)
    return bool(
        re.search(r"\bdone\s*$", unq)
        and len(re.findall(r"\bbreak\b", unq)) == 1
        and (
            re.search(
                r"\bgh\s+(?:-[A-Za-z]\s+\S+\s+)*pr\s+checks(?:>&\d|[^\n;|&])*\s*&&\s*"
                r"(?:\{[^}\n]{0,80})?\bbreak\b",
                unq,
            )
            or re.search(
                r"\bif\s+gh\s+(?:-[A-Za-z]\s+\S+\s+)*pr\s+checks(?:>&\d|[^\n;|&])*"
                r"[;\n]\s*then\b.{0,120}?\bbreak\b",
                unq,
                re.S,
            )
        )
    )


def _read_shell_arg_at(text: str, pos: int) -> tuple[str, int]:
    """Read one shell argument starting at `pos`, handling `'...'` and escaped `"..."`."""
    n = len(text)
    i = pos
    while i < n and text[i] in " \t":
        i += 1
    if i >= n:
        return "", i
    q = text[i]
    if q == "'":
        end = text.find("'", i + 1)
        if end == -1:
            return text[i + 1 :], n
        return text[i + 1 : end], end + 1
    if q == '"':
        buf: list[str] = []
        i += 1
        while i < n:
            ch = text[i]
            if ch == "\\" and i + 1 < n:
                nxt = text[i + 1]
                if nxt in ('"', "\\", "$", "`"):
                    buf.append(nxt)
                else:
                    buf.append("\\" + nxt)
                i += 2
                continue
            if ch == '"':
                i += 1
                break
            buf.append(ch)
            i += 1
        return "".join(buf), i
    end_ws = i
    while end_ws < n and text[end_ws] not in " \t\r\n;|&":
        end_ws += 1
    return text[i:end_ws], end_ws


def _extract_jq_expression(raw_cmd: str, *, mode: str = "run_list") -> str:
    """Extract the jq filter ONLY from the `mode`-matched `gh` pipeline (R15-B3 / R17-B3)."""
    scoped = _slice_gh_run_list_pipeline(raw_cmd, mode=mode)
    # 1. `--jq` / `-q` with space OR `=` (`--jq='...'`, `-q '...'`)
    m_gh = re.search(r"(?:^|\s)(?:--jq|-q)(?:=|\s+)", scoped)
    if m_gh:
        expr, _ = _read_shell_arg_at(scoped, m_gh.end())
        if expr:
            return expr
    # 2. Piped `| jq [flags...]` (or standalone `; jq [flags...] ...` reading a saved file)
    m_pipe = re.search(r"\|\s*jq\b", scoped)
    jq_src = scoped
    if not m_pipe and mode == "run_list":
        cmds_s = _split_top_level_shell_cmds(raw_cmd)
        for cs in reversed(cmds_s):
            m_st = re.match(r"^jq\b", cs)
            if m_st:
                m_pipe = m_st
                jq_src = cs
                break
    if not m_pipe:
        return ""
    pos = m_pipe.end()
    n = len(jq_src)
    jq_two_val_flags = {"--arg", "--argjson", "--rawfile", "--slurpfile", "--argfile"}
    jq_one_val_flags = {"-L", "-f", "--from-file"}
    while pos < n:
        while pos < n and jq_src[pos] in " \t":
            pos += 1
        if pos >= n or jq_src[pos] in ";|\n&":
            break
        tok, nxt = _read_shell_arg_at(jq_src, pos)
        if not tok:
            break
        if tok == "--":
            expr, _ = _read_shell_arg_at(jq_src, nxt)
            return expr
        if tok in jq_two_val_flags:
            _, nxt = _read_shell_arg_at(jq_src, nxt)
            _, pos = _read_shell_arg_at(jq_src, nxt)
            continue
        if tok in jq_one_val_flags:
            _, pos = _read_shell_arg_at(jq_src, nxt)
            continue
        if tok.startswith("-") and len(tok) >= 2:
            pos = nxt
            continue
        return tok
    return ""


def _extract_go_template_projection(
    raw_cmd: str, *, mode: str = "run_list"
) -> tuple[list[str], list[str] | None]:
    """Extract roles/literals from `gh run list --template '{{range .}}...{{end}}'`."""
    scoped = _slice_gh_run_list_pipeline(raw_cmd, mode=mode)
    m_t = re.search(r"(?:^|\s)(?:--template|-t)(?:=|\s+)", scoped)
    if not m_t:
        return [], None
    tmpl, _ = _read_shell_arg_at(scoped, m_t.end())
    if not tmpl or "{{" not in tmpl or len(tmpl) > 4000:
        return [], None
    m_rng = (
        re.search(r"\{\{\s*range\s+\.\s*\}\}(.*?)\{\{\s*end\s*\}\}", tmpl, re.DOTALL)
        if "end" in tmpl
        else None
    )
    body = m_rng.group(1) if m_rng else tmpl
    body = re.sub(r'\{\{"\\n"\}\}\s*$', "", body)
    # Handle `{{tablerow .workflowName .conclusion}}`
    m_tr = re.search(r"\{\{\s*tablerow\s+([^}]+)\}\}", body)
    if m_tr:
        tr_fields = re.findall(r"\.[A-Za-z_][A-Za-z0-9_]*", m_tr.group(1))
        if tr_fields:
            return [_classify_jq_expr_role(f) for f in tr_fields], None
    roles: list[str] = []
    lits: list[str] = []
    pos = 0
    for m_f in re.finditer(r"\{\{\s*(\.[A-Za-z_][A-Za-z0-9_]*)\s*\}\}", body):
        lits.append(body[pos : m_f.start()])
        roles.append(_classify_jq_expr_role(m_f.group(1)))
        pos = m_f.end()
    if roles:
        lits.append(body[pos:])
        return roles, lits
    return [], None


def _classify_jq_expr_role(expr: str) -> str:
    """Classify one jq column expression into `wf`, `br`, `sha`, `status`, or `other`."""
    fields = [f.lower() for f in re.findall(r"\.([A-Za-z_][A-Za-z0-9_]*)", expr)]
    if any(f in ("workflowname", "name") for f in fields):
        return "wf"
    if "headbranch" in fields:
        return "br"
    if any(f in ("headsha", "head_sha") for f in fields):
        return "sha"
    if any(f in ("conclusion", "status") for f in fields):
        return "status"
    return "other"


def _extract_jq_projection(raw_cmd: str) -> tuple[list[str], list[str] | None]:
    """Parse ONLY the final jq or Go-template projection (R14-B1 / R15-B3)."""
    jq_expr = _extract_jq_expression(raw_cmd)
    if not jq_expr:
        return _extract_go_template_projection(raw_cmd)
    # Unwrap `map(<inner>)|.[]` so `map([.workflowName,.conclusion]|@tsv)|.[]` parses cleanly!
    m_map = re.match(r"^\s*map\((.+)\)\s*\|\s*\.\[\]\s*$", jq_expr)
    if m_map:
        jq_expr = m_map.group(1).strip()
    # Split top-level `|` stages outside quotes/brackets/parens
    stages: list[str] = []
    cur: list[str] = []
    depth = 0
    in_dq = False
    i = 0
    n = len(jq_expr)
    while i < n:
        ch = jq_expr[i]
        if ch == "\\" and in_dq and i + 1 < n:
            cur.append(jq_expr[i : i + 2])
            i += 2
            continue
        if ch == '"':
            in_dq = not in_dq
            cur.append(ch)
        elif not in_dq:
            if ch in "([":
                depth += 1
                cur.append(ch)
            elif ch in ")]":
                depth = max(0, depth - 1)
                cur.append(ch)
            elif ch == "|" and depth == 0:
                stages.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        else:
            cur.append(ch)
        i += 1
    if cur:
        stages.append("".join(cur).strip())

    # Capture optional `join("<sep>")` literal separator from trailing stage!
    join_sep: str | None = None
    proj = ""
    for st in reversed(stages):
        if st in ("@tsv", "@csv", "@text"):
            continue
        m_j = re.fullmatch(r'join\(\s*"([^"]{1,16})"\s*\)', st)
        if m_j:
            join_sep = m_j.group(1).replace(r"\t", "\t")
            continue
        proj = st
        break
    if not proj:
        return [], None

    # Case A: Array projection `[expr0, expr1, ...]`
    if proj.startswith("[") and proj.endswith("]"):
        inner = proj[1:-1].strip()
        elems: list[str] = []
        ebuf: list[str] = []
        edepth = 0
        ein_dq = False
        j = 0
        while j < len(inner):
            c = inner[j]
            if c == "\\" and ein_dq and j + 1 < len(inner):
                ebuf.append(inner[j : j + 2])
                j += 2
                continue
            if c == '"':
                ein_dq = not ein_dq
                ebuf.append(c)
            elif not ein_dq:
                if c in "([":
                    edepth += 1
                    ebuf.append(c)
                elif c in ")]":
                    edepth = max(0, edepth - 1)
                    ebuf.append(c)
                elif c == "," and edepth == 0:
                    elems.append("".join(ebuf).strip())
                    ebuf = []
                else:
                    ebuf.append(c)
            else:
                ebuf.append(c)
            j += 1
        if ebuf:
            elems.append("".join(ebuf).strip())
        roles = [_classify_jq_expr_role(e) for e in elems if e]
        if join_sep is not None and roles:
            lits = [""] + [join_sep] * (len(roles) - 1) + [""]
            return roles, lits
        return roles, None

    # Case B: Interpolated string template `"lit0\(expr0)lit1\(expr1)lit2"`
    if proj.startswith('"') and proj.endswith('"') and r"\(" in proj:
        body = proj[1:-1]
        roles = []
        lits = []
        pos = 0
        while True:
            idx = body.find(r"\(", pos)
            if idx == -1:
                lits.append(body[pos:].replace(r"\t", "\t"))
                break
            lits.append(body[pos:idx].replace(r"\t", "\t"))
            k = idx + 2
            pdepth = 1
            while k < len(body) and pdepth > 0:
                if body[k] == "(":
                    pdepth += 1
                elif body[k] == ")":
                    pdepth -= 1
                k += 1
            expr_i = body[idx + 2 : k - 1]
            roles.append(_classify_jq_expr_role(expr_i))
            pos = k
        if roles:
            return roles, lits
    return [], None


def _match_jq_template_linear(line: str, roles: list[str], lits: list[str]) -> list[str] | None:
    """Strictly O(N) template cell extractor using `find`/`rfind` (zero backtracking, R15-B5)."""
    k = len(roles)
    if k == 0 or len(lits) != k + 1:
        return None
    prefix, suffix = lits[0], lits[-1]
    if prefix and not line.startswith(prefix):
        return None
    if suffix and not line.endswith(suffix):
        return None
    s = line[len(prefix) : len(line) - len(suffix) if suffix else len(line)]
    seps = lits[1:-1]
    if k == 1:
        return [s]

    # Quick O(N) check: every non-space literal separator MUST exist in order!
    scan = 0
    for sep in seps:
        if sep.strip() != "":
            idx = s.find(sep, scan)
            if idx == -1:
                return None
            scan = idx + len(sep)

    # Case 1: All separators are non-space literals (e.g. `": "`, `" | "`, `"\t"`, `" ["`, `"] "`)
    if all(sep.strip() != "" for sep in seps):
        # If there is a free-text column (`other`, e.g. displayTitle `fix: login` or `fix a - b`)
        # at index `t_idx`, split left-to-right BEFORE `t_idx` and right-to-left AFTER `t_idx`!
        t_idx = roles.index("other") if "other" in roles else -1
        if t_idx >= 0:
            cells_m: list[str] = [""] * k
            rem = s
            for i_l in range(t_idx):
                sep = seps[i_l]
                idx = rem.find(sep)
                if idx == -1:
                    return None
                cells_m[i_l] = rem[:idx]
                rem = rem[idx + len(sep) :]
            for i_r in range(k - 1, t_idx, -1):
                sep = seps[i_r - 1]
                idx = rem.rfind(sep)
                if idx == -1:
                    return None
                cells_m[i_r] = rem[idx + len(sep) :]
                rem = rem[:idx]
            cells_m[t_idx] = rem
            return cells_m if all(c != "" for c in cells_m) else None
        cells_l: list[str] = []
        rem = s
        for sep in seps:
            idx = rem.find(sep)
            if idx == -1:
                return None
            cells_l.append(rem[:idx])
            rem = rem[idx + len(sep) :]
        cells_l.append(rem)
        return cells_l if all(c != "" for c in cells_l) else None

    # Case 2: Mixed non-space + space separators (e.g. `c: wf - title`, `wf [br] c`, `wf (br): c`)
    # First split from left/right on non-space seps, then peel fixed tokens across spaces!
    if any(sep.strip() != "" for sep in seps):
        # Anchor on non-space separators linearly from the right (if col 0 is `other`) or left
        cells: list[str] = [""] * k
        # Walk from left while sep is non-space; walk from right while sep is non-space
        l_idx = 0
        rem = s
        while l_idx < k - 1 and seps[l_idx].strip() != "":
            sep = seps[l_idx]
            pos = rem.find(sep)
            if pos == -1:
                return None
            cells[l_idx] = rem[:pos]
            rem = rem[pos + len(sep) :]
            l_idx += 1
        r_idx = k - 1
        while r_idx > l_idx and seps[r_idx - 1].strip() != "":
            sep = seps[r_idx - 1]
            pos = rem.rfind(sep)
            if pos == -1:
                return None
            cells[r_idx] = rem[pos + len(sep) :]
            rem = rem[:pos]
            r_idx -= 1
        if l_idx == r_idx:
            cells[l_idx] = rem
            return cells if all(c != "" for c in cells) else None
        # Remaining unresolved span `l_idx..r_idx` uses only space separators
        span_roles = roles[l_idx : r_idx + 1]
        span_k = len(span_roles)
        if span_roles[0] == "other":
            parts = rem.rsplit(" ", span_k - 1)
        elif span_roles[-1] == "other":
            parts = rem.split(" ", span_k - 1)
        else:
            parts = rem.split(" ")
        if len(parts) != span_k:
            return None
        for off, p_val in enumerate(parts):
            cells[l_idx + off] = p_val
        return cells if all(c != "" for c in cells) else None

    # Case 3: Pure single-space separators (`"\(.displayTitle) \(.workflowName) \(.conclusion)"`
    # or `"\(.conclusion) \(.workflowName) \(.displayTitle)"`)
    if roles[0] == "other" and all(r != "other" for r in roles[1:]):
        parts = s.rsplit(" ", k - 1)
        return parts if len(parts) == k and all(parts) else None
    if roles[-1] == "other" and all(r != "other" for r in roles[:-1]):
        parts = s.split(" ", k - 1)
        return parts if len(parts) == k and all(parts) else None
    parts = s.split(" ")
    return parts if len(parts) == k and all(parts) else None


def _classify_ci_json_values(
    objs: list[Any],
    *,
    run_list_mode: bool = False,
    mcp_strict: bool = False,
    run_list_newest_only: bool = False,
    jq_roles: list[str] | None = None,
) -> str:
    """Walk decoded JSON objects/lists/strings and return `fail` > `pending` > `ok` > `none`."""
    has_fail = False
    has_pend = False
    has_ok = False

    def _note(res: str) -> None:
        nonlocal has_fail, has_pend, has_ok
        if res == "fail":
            has_fail = True
        elif res == "pending":
            has_pend = True
        elif res == "ok":
            has_ok = True

    def _inspect_check_dict(item: dict[str, Any], *, is_pr_container: bool = False) -> None:
        # Ignore review/comment/file objects (`{"id":1,"state":"PENDING","user":...}`)
        # UNLESS this is a PR container carrying checks/check_runs/statusCheckRollup!
        if (
            mcp_strict
            and not is_pr_container
            and ("user" in item or "patch" in item or "filename" in item)
        ):
            return
        # Actions-only repo `get_status` with 0 statuses -> none!
        if (
            item.get("total_count") == 0
            and isinstance(item.get("statuses"), list)
            and len(item["statuses"]) == 0
        ):
            return
        st_raw = item.get("status")
        st = str(st_raw or "").strip().lower()
        co_raw = item.get("conclusion")
        co = "" if co_raw is None else str(co_raw).strip().lower()
        bk = str(item.get("bucket") or "").strip().lower()
        state_val = str(item.get("state") or "").strip().lower()
        if is_pr_container and state_val in ("open", "closed", "merged"):
            state_val = ""
        if bk:
            _note(_classify_ci_scalar(bk))
            return
        if co:
            _note(_classify_ci_scalar(co))
            return
        if state_val:
            _note(_classify_ci_scalar(state_val))
            return
        # R10-I2: Explicit empty/null `conclusion` with no status (or unfinished status) -> pending!
        if "conclusion" in item and co == "":
            _note("pending")
            return
        if st:
            if st in _CI_PEND_TOKENS:
                _note("pending")
            elif st in _CI_BAD_TOKENS:
                _note("fail")

    def _group_run_list_dicts(rows: list[dict[str, Any]]) -> None:
        first = rows[0]
        t_sha = str(first.get("headSha") or first.get("head_sha") or "")
        t_br = str(first.get("headBranch") or first.get("head_branch") or "")
        has_any_wf = any(row.get("workflowName") or row.get("name") for row in rows)
        latest_wf: dict[str, dict[str, Any]] = {}
        for idx_r, row in enumerate(rows):
            r_sha = str(row.get("headSha") or row.get("head_sha") or "")
            r_br = str(row.get("headBranch") or row.get("head_branch") or "")
            if t_sha and r_sha not in ("", t_sha):
                continue
            if not t_sha and t_br and r_br not in ("", t_br):
                continue
            if not has_any_wf or run_list_newest_only:
                wf = "__single__"
            else:
                wf = str(row.get("workflowName") or row.get("name") or f"__row_{idx_r}")
            if wf not in latest_wf:
                latest_wf[wf] = row
        for row in latest_wf.values():
            _inspect_check_dict(row)

    def _group_run_list_arrays(rows: list[list[Any]]) -> None:
        """Group `[["CI","success"],["CI","failure"]]` keeping newest (first) per workflow."""
        target_rows = rows[:1] if run_list_newest_only else rows
        wf_col: int | None = None
        br_col: int | None = None
        if jq_roles and all(len(r) == len(jq_roles) for r in target_rows if r):
            for i_f, role in enumerate(jq_roles):
                if role == "wf" and wf_col is None:
                    wf_col = i_f
                elif role == "br" and br_col is None:
                    br_col = i_f
        target_br = ""
        latest_wf: dict[str, str] = {}
        for idx_r, row in enumerate(target_rows):
            if not row:
                continue
            if br_col is not None and br_col < len(row):
                br_val = str(row[br_col]).strip().lower()
                if idx_r == 0:
                    target_br = br_val
                elif target_br and br_val and br_val != target_br:
                    continue
            res = "none"
            label_parts: list[str] = []
            for idx_e, elem in enumerate(row):
                if isinstance(elem, str):
                    s_el = elem.strip()
                    r_e = _classify_ci_scalar(s_el)
                    if r_e != "none":
                        if res == "none":
                            res = r_e
                    elif s_el.lower() != "completed":
                        if wf_col is not None:
                            if idx_e == wf_col:
                                label_parts.append(s_el.lower())
                            continue
                        if re.fullmatch(
                            r"(?:\d{4}-\d{2}-\d{2}\S*|[0-9a-f]{7,40}|\d{6,})", s_el, re.I
                        ):
                            continue
                        label_parts.append(s_el.lower())
            if res != "none":
                lbl = " ".join(label_parts)
                if lbl not in latest_wf:
                    latest_wf[lbl] = res
        for v in latest_wf.values():
            _note(v)

    def _walk(node: Any, *, inside_check_collection: bool = False) -> None:
        if isinstance(node, str):
            if not mcp_strict:
                _note(_classify_ci_scalar(node))
            return
        if isinstance(node, list):
            if run_list_mode and node:
                if all(isinstance(x, dict) for x in node):
                    _group_run_list_dicts(node)
                    return
                if all(isinstance(x, list) for x in node):
                    _group_run_list_arrays(node)
                    return
                if all(isinstance(x, str) for x in node):
                    # `["success", "failure"]` or `["CI", "success"]`: find first status token!
                    for elem in node:
                        r_e = _classify_ci_scalar(elem)
                        if r_e != "none":
                            _note(r_e)
                            return
                    return
            for elem in node:
                _walk(elem, inside_check_collection=inside_check_collection)
            return
        if isinstance(node, dict):
            # Numeric or list-length summary counts (`passed`/`failed`, `success`/`failure`)
            count_ok_keys = ("passed", "success", "successful")
            count_fail_keys = ("failed", "failure", "failing")
            count_pend_keys = ("pending", "in_progress")
            all_ck = count_ok_keys + count_fail_keys + count_pend_keys
            present_ck = [k for k in all_ck if k in node]
            if present_ck and all(isinstance(node[k], (int, list)) for k in present_ck):

                def _cnt(keys: tuple[str, ...]) -> int:
                    total = 0
                    for k in keys:
                        v = node.get(k)
                        if isinstance(v, bool):
                            continue
                        if isinstance(v, int):
                            total += v
                        elif isinstance(v, list):
                            total += len(v)
                    return total

                f_n = _cnt(count_fail_keys)
                p_n = _cnt(count_pend_keys)
                ok_n = _cnt(count_ok_keys)
                if f_n > 0:
                    _note("fail")
                elif p_n > 0:
                    _note("pending")
                elif ok_n > 0:
                    _note("ok")
                return
            if isinstance(node.get("pullRequest"), dict):
                _walk(node["pullRequest"], inside_check_collection=False)
                return
            if isinstance(node.get("statusCheckRollup"), list):
                latest_by_key: dict[tuple[str, str], tuple[dict[str, Any], str]] = {}
                for idx_r, item in enumerate(node["statusCheckRollup"]):
                    if not isinstance(item, dict):
                        continue
                    wf = str(item.get("workflowName") or "")
                    nm = str(item.get("name") or item.get("context") or idx_r)
                    ts = str(item.get("startedAt") or item.get("completedAt") or "")
                    key = (wf, nm)
                    prev = latest_by_key.get(key)
                    if prev is None or not ts or not prev[1] or ts >= prev[1]:
                        latest_by_key[key] = (item, ts)
                for item, _ in latest_by_key.values():
                    _inspect_check_dict(item)
                return
            if isinstance(node.get("workflow_runs"), list):
                if (
                    all(isinstance(x, dict) for x in node["workflow_runs"])
                    and node["workflow_runs"]
                ):
                    _group_run_list_dicts(node["workflow_runs"])
                return
            nested_keys = [k for k in ("check_runs", "jobs", "checks", "statuses") if k in node]
            if nested_keys:
                if not (
                    node.get("total_count") == 0
                    and isinstance(node.get("statuses"), list)
                    and len(node["statuses"]) == 0
                ):
                    if not mcp_strict or any(
                        isinstance(node.get(nk), list) and len(node[nk]) > 0 for nk in nested_keys
                    ):
                        _inspect_check_dict(node, is_pr_container=True)
                    for nk in nested_keys:
                        _walk(node[nk], inside_check_collection=True)
                return
            # In MCP strict mode, only inspect leaf dicts if they look like check objects!
            if (
                mcp_strict
                and not inside_check_collection
                and not any(k in node for k in ("conclusion", "bucket", "check_runs"))
            ):
                return
            _inspect_check_dict(node)

    # R10-B4 / R11-Minor: Handle NDJSON dicts, NDJSON arrays (`["CI","success"]\n...`),
    # and NDJSON strings (`"completed"\n"failure"` -> first non-none status!)
    if run_list_mode and len(objs) > 1:
        if all(isinstance(o, dict) for o in objs):
            _group_run_list_dicts(objs)
        elif all(isinstance(o, list) for o in objs):
            _group_run_list_arrays(objs)
        elif all(isinstance(o, str) for o in objs):
            if objs[0].strip() == "" and any(_classify_ci_scalar(o) != "none" for o in objs[1:]):
                _note("pending")
            else:
                for o in objs:
                    r_o = _classify_ci_scalar(o)
                    if r_o != "none":
                        _note(r_o)
                        break
        else:
            for obj in objs:
                _walk(obj)
    else:
        for obj in objs:
            _walk(obj)

    if has_fail:
        return "fail"
    if has_pend:
        return "pending"
    if has_ok:
        return "ok"
    return "none"


def _strip_trailing_paren_linear(text: str) -> tuple[str, str]:
    """O(1) trailing `(...)` splitter using `rfind` (never quadratic on `(` * 100K, R14-B4)."""
    t = text.rstrip()
    if not t.endswith(")"):
        return t, ""
    lp = t.rfind("(")
    if lp == -1:
        return t, ""
    inner = t[lp + 1 : -1]
    if ")" in inner:
        return t, ""
    return t[:lp].rstrip(), inner


def _is_git_oneline(s: str, *, allow_sha_run_row: bool = False) -> bool:
    """Return True for `abc1234 fix: ...` commit lines, never pure-digit IDs or SHA run rows."""
    m = _GIT_ONELINE_RE.match(s)
    if not m:
        return False
    sha = s.split(None, 1)[0]
    rest = s[len(sha) :].strip()
    if not rest or _classify_ci_scalar(rest) != "none":
        return False
    # Only treat `<sha> <wf> <status>` as a run row when `headSha` was actually selected!
    if allow_sha_run_row:
        rest_toks = rest.split()
        if (
            len(rest_toks) <= 3
            and _classify_ci_scalar(rest_toks[-1]) != "none"
            and not re.match(r"^(?:fix|feat|chore|docs|refactor|revert|merge)\b", rest, re.I)
        ):
            return False
    return not (
        sha.isdigit()
        and not re.match(r"^(?:fix|feat|chore|docs|refactor|revert|merge)\b", rest, re.I)
    )


def _field_status(raw_field: str) -> str:
    """Return CI status if `raw_field` is a status field (with optional `COMPLETED`/detail)."""
    f_raw = raw_field.strip(" \t\r\n\"'[]-*`,")
    if not f_raw or len(f_raw) > 500:
        return "none"
    # Strip leading status emoji/icons (`❌ FAILURE`, `✖ FAILURE`, `⏳ PENDING`)
    f_raw = re.sub(r"^[^\w\s/]+\s*", "", f_raw).strip(" \t[]\"'`,")
    if not f_raw:
        return "none"
    f_no_paren, _ = _strip_trailing_paren_linear(f_raw)
    f_no_paren = f_no_paren.strip(" \t/-,")
    f = f_raw.strip("()")
    f = re.sub(r"^(?:completed(?:[\s/,]+|\s*(?:->|=>)\s*))", "", f, flags=re.I).strip(" \t/-,[]")
    if not f:
        return "none"
    if f.lower() == "error" and f != "ERROR":
        return "none"
    res = _classify_ci_scalar(f)
    if res != "none":
        return res
    # Strip trailing detail after a leading status token (`FAILURE - required`, `FAILURE [CI]`,
    # `FAILURE @ 2026-...`, `QUEUED null`, `FAILURE https://...`)
    f_lead_stripped = re.sub(
        r"\s*(?:-\s+\S.*|\[[^\]]*\]\s*$|@\s+\S.*|\bnull\s*$|\bhttps?://\S.*)",
        "",
        f,
        flags=re.I,
    ).strip(" \t/-,[]")
    if f_lead_stripped and f_lead_stripped != f:
        res_ls = _classify_ci_scalar(f_lead_stripped)
        if res_ls != "none" and not (
            f_lead_stripped.lower() == "error" and f_lead_stripped != "ERROR"
        ):
            return res_ls
    f_np = re.sub(
        r"^(?:completed(?:[\s/,]+|\s*(?:->|=>)\s*))", "", f_no_paren.strip("()"), flags=re.I
    ).strip(" \t/-,[]")
    if f_np and f_np != f:
        res_p = _classify_ci_scalar(f_np)
        if res_p != "none" and not (f_np.lower() == "error" and f_np != "ERROR"):
            return res_p
    base_d = f_np or f
    if len(base_d) <= 120:
        f_no_dur = re.sub(
            r"(?:\s+in)?\s+\d+[hms](?:\s*\d+[ms]){0,2}\s*$", "", base_d, flags=re.I
        ).strip()
        if f_no_dur and f_no_dur != base_d:
            res_d = _classify_ci_scalar(f_no_dur)
            if res_d != "none" and not (f_no_dur.lower() == "error" and f_no_dur != "ERROR"):
                return res_d
    m_lead_comp = re.match(r"^([A-Za-z_]+)\s+completed\b", base_d, re.I)
    if m_lead_comp:
        res_lc = _classify_ci_scalar(m_lead_comp.group(1))
        if res_lc != "none":
            return res_lc
    if "/" in f and len(f) <= 40:
        sub_res = [_classify_ci_scalar(p.strip()) for p in f.split("/") if p.strip()]
        sub_res = [r for r in sub_res if r != "none"]
        if len(sub_res) == 1:
            return sub_res[0]
    return "none"


def _split_outside_parens(text: str, sep_char: str) -> list[str]:
    """Split `text` on `sep_char` ignoring separators inside `(...)`."""
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == sep_char and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return [p for p in parts if p]


def _classify_single_ci_entry(
    seg: str, *, allow_blank_colon_pending: bool = False, rest_null_is_pending: bool = False
) -> str:
    """Classify one CI check/status entry in linear time (R12-B2 + R13/R14/R15/R16)."""
    if not seg or len(seg) > 2000:
        return "none"
    # For GraphQL `statusCheckRollup`, `Vercel: null` is StatusContext (non-status), whereas
    # for REST `check-runs`/`jobs`, `build: null` or `build null` means still running (pending)!
    # Only fire when no CI status token is already present (never swallow `SUCCESS lint null`!).
    m_null_row = re.fullmatch(r"([^:=]{1,80})(?::\s*|\s+)null", seg.strip(), re.I)
    if m_null_row and not any(
        _classify_ci_scalar(t) != "none" for t in m_null_row.group(1).split()
    ):
        return "pending" if rest_null_is_pending else "none"
    cleaned = _CI_ZERO_COUNT_RE.sub(" ", seg).strip()
    if not cleaned:
        return "none"
    # Count forms: `FAILURE: 1`, `SUCCESS: 5`, `FAILURE=0`, `SUCCESS 5`, `FAILURE 0`, `5 SUCCESS`
    m_cnt_kv = re.fullmatch(r"([A-Za-z_]+)(?:\s*[:=]\s*|\s+)(\d+)", cleaned)
    if m_cnt_kv:
        cnt = int(m_cnt_kv.group(2))
        st_tok = m_cnt_kv.group(1)
        if cnt == 0:
            return "none"
        return (
            _classify_ci_scalar(st_tok)
            if st_tok.lower() != "error" or st_tok == "ERROR"
            else "none"
        )
    m_cnt_lead = re.fullmatch(r"(\d+)\s+([A-Za-z_]+)", cleaned)
    if m_cnt_lead:
        cnt = int(m_cnt_lead.group(1))
        st_tok = m_cnt_lead.group(2)
        if cnt == 0:
            return "none"
        return (
            _classify_ci_scalar(st_tok)
            if st_tok.lower() != "error" or st_tok == "ERROR"
            else "none"
        )

    if "http" in cleaned:
        cleaned = re.sub(r"(?:[-–—:] )?\(?https?://[^\s)]+\)?", " ", cleaned)
    cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\S*", " ", cleaned)
    cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", cleaned)
    cleaned = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", cleaned)
    cleaned = re.sub(r"\b[0-9a-f]{7,40}\b", " ", cleaned)
    cleaned = re.sub(r"\b(?:null|none)\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(
        r"\b(?:push|pull_request|workflow_dispatch|schedule)\s*$", "", cleaned, flags=re.I
    )
    if len(cleaned) <= 200:
        cleaned = re.sub(r"(?:\s+in)?\s+\d+[hms](?:\s*\d+[ms]){0,2}\s*$", "", cleaned, flags=re.I)
    cleaned = re.sub(r" {2,}", " ", cleaned).strip(" -|/")
    if not cleaned:
        return "none"
    if allow_blank_colon_pending and re.fullmatch(r"[^:=]{1,80}[:=]", cleaned):
        return "pending"

    # 1. Delimiter-first whole-field extraction (`\t`, ` | `, `->`, `=>`, `::`, `: `, `=`, `:`)
    delim_fields: list[str] | None = None
    if "\t" in cleaned:
        delim_fields = [p.strip() for p in cleaned.split("\t") if p.strip()]
    elif " | " in cleaned:
        delim_fields = [p.strip() for p in cleaned.split(" | ") if p.strip()]
    elif " -> " in cleaned or " => " in cleaned:
        delim_fields = [p.strip() for p in re.split(r"\s+(?:->|=>)\s+", cleaned) if p.strip()]
    elif " :: " in cleaned:
        delim_fields = []
        for p in cleaned.split(" :: "):
            p = p.strip()
            if ": " in p:
                delim_fields.extend(sp.strip() for sp in p.split(": ") if sp.strip())
            elif p:
                delim_fields.append(p)
    elif ": " in cleaned:
        head_c, tail_c = cleaned.rsplit(": ", 1)
        if _field_status(tail_c) != "none":
            delim_fields = [head_c.strip(), tail_c.strip()]
        else:
            h2, t2 = cleaned.split(": ", 1)
            delim_fields = [h2.strip(), t2.strip()]
    elif "=" in cleaned:
        delim_fields = [p.strip() for p in cleaned.split("=") if p.strip()]
    elif ":" in cleaned and len(cleaned.split(":")) == 2:
        delim_fields = [p.strip() for p in cleaned.split(":") if p.strip()]

    if delim_fields:
        field_statuses = [_field_status(f) for f in delim_fields]
        non_none_fs = [r for r in field_statuses if r != "none"]
        if non_none_fs:
            if "fail" in non_none_fs:
                return "fail"
            if "pending" in non_none_fs:
                return "pending"
            return "ok"
        if (
            len(delim_fields) == 2
            and re.match(r"^exit\s+[1-9]\d*\b", delim_fields[1], re.I)
            and re.search(r"\b(?:fail(?:ed|ure)?)\s*$", delim_fields[0], re.I)
        ):
            return "fail"
        if any(": " in f for f in delim_fields):
            sub_fs = []
            for f in delim_fields:
                if ": " in f:
                    for sf in f.split(": "):
                        r_sf = _field_status(sf)
                        if r_sf != "none":
                            sub_fs.append(r_sf)
                else:
                    r_f = _field_status(f)
                    if r_f != "none":
                        sub_fs.append(r_f)
            if "fail" in sub_fs:
                return "fail"
            if "pending" in sub_fs:
                return "pending"
            if "ok" in sub_fs:
                return "ok"

    # 2. Undelimited lines: O(1) trailing non-status `(...)` strip (`(exit 1)` / `(windows, 3.12)`)
    cleaned_nd = re.sub(r"\bcompleted\b", " ", cleaned, flags=re.I).strip()
    head_p, inner_p = _strip_trailing_paren_linear(cleaned_nd)
    if inner_p and _classify_ci_scalar(inner_p.strip()) == "none":
        cleaned_nd = head_p
    toks = [t for t in re.split(r'[\s:=/,|"\'\(\)\[\]]+', cleaned_nd) if t]
    if not toks:
        return "none"
    if (
        len(toks) > 6
        and ":" not in seg
        and "=" not in seg
        and "\t" not in seg
        and not seg.startswith("(")
        and _classify_ci_scalar(toks[0]) == "none"
        and _classify_ci_scalar(toks[-1]) == "none"
        and not any(t in (_CI_UPPER_ENUM_FAIL - {"ERROR"}) for t in toks)
        and not any(t in _CI_UPPER_ENUM_PEND for t in toks)
    ):
        return "none"
    first_res = _classify_ci_scalar(toks[0])
    last_res = _classify_ci_scalar(toks[-1])
    if toks[0].lower() == "error" and toks[0] != "ERROR":
        first_res = "none"
    if toks[-1].lower() == "error" and toks[-1] != "ERROR":
        last_res = "none"

    if first_res != "none" and last_res == "none":
        return first_res
    if last_res != "none" and first_res == "none":
        return last_res
    if first_res != "none" and last_res != "none":
        title_preps = {
            "on",
            "for",
            "of",
            "in",
            "to",
            "build",
            "lint",
            "tests",
            "test",
            "fix",
            "handle",
            "revert",
            "check",
            "all",
            "jobs",
        }
        if len(toks) >= 3 and (
            (toks[0].islower() and (toks[1][0].isupper() or toks[-2].lower() in title_preps))
            or (toks[0].isupper() and toks[-1].islower() and toks[1][0].isupper())
            or toks[-2].lower() in ("on", "for", "of")
        ):
            return first_res
        return last_res
    # Neither edge is a status: check unambiguous uppercase GitHub enums in middle,
    # NEVER firing on conventional-commit titles (`fix: handle FAILURE state`) or English
    # prose sentences (`Show QUEUED jobs in the dashboard`)!
    is_commit_or_prose = bool(
        re.match(r"^(?:fix|feat|chore|docs|refactor|revert|merge)\s*:", cleaned, re.I)
        or re.search(r"\b(?:in\s+the|for\s+the|of\s+the|from\s+the|on\s+the)\b", cleaned, re.I)
    )
    if not is_commit_or_prose:
        unambig_fail = _CI_UPPER_ENUM_FAIL - {"ERROR"}
        if any(t in unambig_fail for t in toks):
            return "fail"
        if any(t in _CI_UPPER_ENUM_PEND for t in toks):
            return "pending"
    if len(toks) == 3 and toks[1].lower() != "error":
        return _classify_ci_scalar(toks[1])
    if not is_commit_or_prose and any(t in _CI_UPPER_ENUM_OK for t in toks):
        return "ok"
    return "none"


_CI_META_KEYS = frozenset(
    {
        "name",
        "status",
        "conclusion",
        "state",
        "bucket",
        "total",
        "url",
        "mergeable",
        "mergestatestatus",
        "reviewdecision",
        "isdraft",
    }
)
_CI_ALLOWED_NONSTATUS_VALS = frozenset({"null", "none", "stale"})


def _is_complete_ci_fragment(frag: str) -> bool:
    """Return True iff `frag` is a self-contained status/count/kv CI entry (R14-B2 / R15-B1)."""
    f = frag.strip()
    if not f or len(f) > 300:
        return False
    if _classify_ci_scalar(f.strip("()[]\"' ")) != "none":
        return True
    if f.lower() in _CI_ALLOWED_NONSTATUS_VALS:
        return True
    # Count entry: `SUCCESS 5`, `FAILURE 0`, `SUCCESS: 5`, `5 SUCCESS`, `failed=0`, `total: 5`
    if re.fullmatch(r"(?:[A-Za-z_]+(?:\s*[:=]\s*|\s+)\d+|\d+\s+[A-Za-z_]+)", f):
        return True
    # `name (STATUS)`
    hd, inp = _strip_trailing_paren_linear(f)
    if hd and inp and _classify_ci_scalar(inp.strip()) != "none":
        return True
    # Delimited `key: val` / `key=val` — valid if value is status, `null`/`STALE`, blank, or meta
    for sep in (": ", "=", ":"):
        if sep in f:
            lhs, rhs = f.rsplit(sep, 1)
            lhs_k = lhs.strip().lower()
            rhs_s = rhs.strip()
            if lhs_k in _CI_META_KEYS:
                return True
            if _field_status(rhs_s) != "none" or rhs_s.lower() in _CI_ALLOWED_NONSTATUS_VALS:
                return True
            return bool(
                sep in (": ", ":")
                and re.fullmatch(r"[A-Za-z0-9_ ./()-]{1,60}", lhs_k)
                and rhs_s == ""
            )
    # Undelimited `<1..8 word check name> <STATUS>` (e.g. `CI / Integration Tests FAILURE`)
    tks = f.split()
    return 2 <= len(tks) <= 8 and _classify_ci_scalar(tks[-1].strip("()[]\"'")) != "none"


def _expand_multi_ci_entries(line: str) -> list[str]:
    """Split multi-check lines ONLY when resulting parts are valid CI entries (R14-B2 / R15-B1)."""
    if not line or len(line) > 32000 or "\t" in line:
        return [line]
    s = line
    raw_parts = [p.strip() for p in s.split(";") if p.strip()] if ";" in s else [s]

    expanded: list[str] = []
    for part in raw_parts:
        if "," in part:
            c_parts = _split_outside_parens(part, ",")
            if len(c_parts) >= 2:
                # Strip leading PR/title prefix (`PR 3: `, `OPEN MERGEABLE `, `fix login: `)
                c0_stripped = re.sub(
                    r"^(?:(?:PR\s+)?#?\d+|checks|OPEN|CLOSED|MERGED|MERGEABLE|CLEAN|DIRTY)"
                    r"(?:[\s:]+(?:OPEN|CLOSED|MERGED|MERGEABLE|CLEAN|DIRTY|checks|#?\d+))*"
                    r"[\s:]+",
                    "",
                    c_parts[0],
                    flags=re.I,
                ).strip()
                if (
                    c0_stripped == c_parts[0]
                    and c_parts[0].count(": ") >= 2
                    and _field_status(c_parts[0].rsplit(": ", 1)[1]) != "none"
                ):
                    c0_stripped = c_parts[0].split(": ", 1)[1].strip()
                cand_parts = (
                    [c0_stripped, *c_parts[1:]]
                    if c0_stripped and _is_complete_ci_fragment(c0_stripped)
                    else c_parts
                )
                if all(_is_complete_ci_fragment(cp) for cp in cand_parts):
                    has_delim_part = any((":" in cp or "=" in cp) for cp in cand_parts)
                    if not has_delim_part or all(
                        (
                            ":" in cp
                            or "=" in cp
                            or len(cp.split()) == 1
                            or bool(re.fullmatch(r"(?:[A-Za-z_]+\s+\d+|\d+\s+[A-Za-z_]+)", cp))
                        )
                        for cp in cand_parts
                    ):
                        expanded.extend(cand_parts)
                        continue
        expanded.append(part)

    pipe_expanded: list[str] = []
    for part in expanded:
        if "|" in part:
            p_parts = [p.strip() for p in part.split("|") if p.strip()]
            if len(p_parts) >= 2:
                # Allow leading `#3 fix login` header before `build: FAILURE | lint: SUCCESS`
                eff_parts = (
                    p_parts[1:]
                    if len(p_parts) >= 3
                    and p_parts[0].startswith("#")
                    and ":" not in p_parts[0]
                    and all((":" in p or "=" in p) for p in p_parts[1:])
                    else p_parts
                )
                if (
                    (
                        all((":" in p or "=" in p) for p in eff_parts)
                        and all(_is_complete_ci_fragment(p) for p in eff_parts)
                    )
                    or all(_classify_ci_scalar(p) != "none" for p in eff_parts)
                    or (
                        all(len(p.split()) >= 2 and _field_status(p) == "none" for p in eff_parts)
                        and all(
                            _classify_ci_scalar(p.split()[-1].strip("()[]\"'")) != "none"
                            for p in eff_parts
                        )
                    )
                ):
                    pipe_expanded.extend(eff_parts)
                    continue
        pipe_expanded.append(part)

    final_parts: list[str] = []
    for part in pipe_expanded:
        if "/" in part and " " not in part:
            sl_parts = [p.strip() for p in part.split("/") if p.strip()]
            if len(sl_parts) >= 2 and all(_classify_ci_scalar(p) != "none" for p in sl_parts):
                final_parts.extend(sl_parts)
                continue
        ws_toks = part.split()
        if (
            len(ws_toks) >= 2
            and all(("=" in t or ":" in t) for t in ws_toks)
            and all(_is_complete_ci_fragment(t) for t in ws_toks)
        ):
            final_parts.extend(ws_toks)
            continue
        # Multi-word `Unit Tests=FAILURE Lint=SUCCESS` (generated from full status sets, R16-I2)
        if part.count("=") >= 2 and "http" not in part:
            eq_marked = re.sub(
                rf"\b({_CI_SPLIT_STATUS_ALT})\s+",
                lambda m: m.group(1) + "\x00",
                part,
            )
            eq_splits = [p.strip() for p in eq_marked.split("\x00") if p.strip()]
            if (
                len(eq_splits) >= 2
                and all("=" in k for k in eq_splits)
                and all(_is_complete_ci_fragment(k) for k in eq_splits)
            ):
                final_parts.extend(eq_splits)
                continue
        # Space-separated `word: val` or `Unit Tests: STARTUP_FAILURE Lint: SUCCESS` (R16-I2)
        if part.count(":") >= 2 and "http" not in part:
            kv_marked = re.sub(
                rf"\b({_CI_SPLIT_STATUS_ALT}|\d+)\s+(?=[^:]{{1,60}}:\s*\S)",
                lambda m: m.group(1) + "\x00",
                part,
            )
            kv_splits = [p.strip() for p in kv_marked.split("\x00") if p.strip()]
            if (
                len(kv_splits) < 2
                or any(k.rstrip().endswith(":") for k in kv_splits)
                or not all(":" in k for k in kv_splits)
                or not all(_is_complete_ci_fragment(k) for k in kv_splits)
            ):
                kv_splits = re.split(r"\s+(?=[A-Za-z0-9_.-]+:\s+\S+)", part)
            if (
                len(kv_splits) >= 2
                and not any(k.rstrip().endswith(":") for k in kv_splits)
                and all(":" in k for k in kv_splits)
                and all(_is_complete_ci_fragment(k) for k in kv_splits)
            ):
                final_parts.extend(kv_splits)
                continue
        # Pure status list (`SUCCESS FAILURE SUCCESS`, `OPEN CLEAN SUCCESS FAILURE SUCCESS`)
        pr_meta_toks = {
            "open",
            "closed",
            "merged",
            "mergeable",
            "clean",
            "dirty",
            "behind",
            "blocked",
            "unstable",
            "pr",
        }
        if len(ws_toks) >= 2 and all(
            (
                _classify_ci_scalar(t.strip("()[]\"'")) != "none"
                or t.lower() in pr_meta_toks
                or t.isdigit()
                or t.startswith("#")
            )
            for t in ws_toks
        ):
            status_toks = [
                t.strip("()[]\"'")
                for t in ws_toks
                if _classify_ci_scalar(t.strip("()[]\"'")) != "none"
            ]
            if len(status_toks) >= 2:
                final_parts.extend(status_toks)
                continue
        final_parts.append(part)
    return final_parts


def _classify_structured_line(
    line: str,
    *,
    allow_blank_colon_pending: bool = False,
    allow_sha_run_row: bool = False,
    rest_null_is_pending: bool = False,
) -> str:
    """Classify a single non-JSON CI line in linear time (R13/R14/R15/R16)."""
    if not line:
        return "none"
    s = re.sub(r" {2,}", " ", line.strip())
    if (
        not s
        or len(s) > 32000
        or s.startswith("!")
        or _is_git_oneline(s, allow_sha_run_row=allow_sha_run_row)
    ):
        return "none"
    # Unwrap outer JSON quotes from `jq` without `-r` (`"build: FAILURE, lint: SUCCESS"`)
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"' and s.count('"') == 2:
        s = s[1:-1].strip()
    if s.startswith("\u2713"):
        return "ok"
    m_ps = re.match(
        r"^(?:[-*]\s+)?(?:\*\*)?(?:pipeline\s+state|status)(?:\*\*)?\s*:\s*(?:\*\*)?(\S+)",
        s,
        re.I,
    )
    if m_ps:
        return _classify_ci_scalar(m_ps.group(1).strip(".*`"))
    s_nobul = re.sub(r"^-\s+", "", s)
    if allow_blank_colon_pending and re.fullmatch(r"[^:=]{1,80}[:=]", s_nobul):
        return "pending"
    if re.match(r"^[^:]{1,80}:\s{2,}completed\s*$", line.strip(), re.I):
        return "pending"

    entries = _expand_multi_ci_entries(s_nobul)
    # Inside multi-entry lines, a blank `e2e:` next to `build: SUCCESS` is pending
    allow_entry_blank = allow_blank_colon_pending or (
        len(entries) >= 2 and any((":" in e and not e.endswith(":")) for e in entries)
    )
    has_f = has_p = has_o = False
    for entry in entries:
        res = _classify_single_ci_entry(
            entry,
            allow_blank_colon_pending=allow_entry_blank,
            rest_null_is_pending=rest_null_is_pending,
        )
        if res == "fail":
            has_f = True
        elif res == "pending":
            has_p = True
        elif res == "ok":
            has_o = True
    if has_f:
        return "fail"
    if has_p:
        return "pending"
    if has_o:
        return "ok"
    return "none"


def _is_md_table_sep_line(ln: str) -> bool:
    """Strictly O(N), zero-backtracking markdown table separator check (`|---|`, `|-|-|`, etc.)."""
    if "|" not in ln:
        return False
    s = ln.strip()
    if s.startswith(">"):
        s = s[1:].lstrip()
    elif len(s) >= 2 and s[0] in "-*" and s[1] in " \t":
        s = s[2:].lstrip()
    if "|" not in s:
        return False
    inner = s.strip("|")
    if not inner:
        return False
    cells = inner.split("|")
    if len(cells) < 2:
        return False
    for c in cells:
        cs = c.strip()
        if not cs:
            return False
        if cs.startswith(":"):
            cs = cs[1:]
        if cs.endswith(":"):
            cs = cs[:-1]
        if not cs or any(ch != "-" for ch in cs):
            return False
    return True


def _split_md_table_cells(ln: str) -> list[str]:
    """Split a markdown table row into trimmed cells (stripping optional `>` / bullet prefix)."""
    s = ln.strip()
    if s.startswith(">"):
        s = s[1:].lstrip()
    elif len(s) >= 2 and s[0] in "-*" and s[1] in " \t":
        s = s[2:].lstrip()
    return [c.strip() for c in s.strip("|").split("|")]


def _is_zero_failure_table_row(ln: str) -> bool:
    """Return True for zero-failure metric rows (`| Failed | 0 |`, `| Jobs failed | 0 |`)."""
    cells = _split_md_table_cells(ln)
    if len(cells) < 2 or len(cells) > 3:
        return False
    # R26-B3: Bound cell lengths before regex scanning so 20 KB punctuation runs stay O(1)!
    if len(cells[0]) > 80 or len(cells[1]) > 40 or (len(cells) == 3 and len(cells[2]) > 40):
        return False
    c0 = re.sub(r"^[^\w]+|[^\w]+$", "", cells[0].replace("*", "").replace("`", "")).strip().lower()
    if not re.fullmatch(
        r"(?:(?:failed|failures?|cancell?ed|timed\s+out|errors?)"
        r"(?:\s+(?:jobs?|steps?|checks?|tests?|runs?))?|"
        r"(?:jobs?|steps?|checks?|tests?|runs?)\s+(?:failed|cancell?ed|timed\s+out))",
        c0,
    ):
        return False
    c1 = cells[1].strip().strip("*`").lower()
    zero_vals = frozenset({"0", "0%", "0 (0%)", "0.0%", "none", "n/a", "-", "—"})
    if c1 not in zero_vals:
        return False
    if len(cells) == 3:
        c2 = cells[2].strip().strip("*`").lower()
        if c2 and c2 not in zero_vals:
            return False
    return True


_ATTEMPT_ORDINALS: dict[str, int] = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
}
_ATTEMPT_HDR_RE = re.compile(r"^(?:(?:run\s+)?(?:attempt|try)(?:\s*(?:#|no\.?|number))?|run|#)$")
_ATTEMPT_CELL_NUM_RE = re.compile(r"^(?:attempt\s+)?#?([0-9]{1,9})(?:\s*\([^()]{0,40}\))?$")
_TABLE_META_COLS: frozenset[str] = frozenset(
    {
        "status",
        "conclusion",
        "result",
        "state",
        "outcome",
        "duration",
        "time",
        "elapsed",
        "started",
        "completed",
        "updated",
        "timestamp",
        "notes",
        "details",
        "message",
        "summary",
        "url",
        "link",
        "logs",
        "log",
        "runner",
        "exit",
        "exit code",
    }
)
_ROW_ID_COL_RE = re.compile(
    r"(?:(?:job|check|workflow|suite|step|package|module|project|component|test|task|stage|"
    r"target|matrix)(?:\s*\(?name\)?)?|name|platform|os|env|environment|shard|arch|architecture|"
    r"browser|service|region|python|node)"
)
_ROW_META_COL_RE = re.compile(
    r"\b(?:trigger(?:ed)?|actor|author|by|date|time|started?|ended?|finished|completed|"
    r"duration|failed|passed|total|count)\b"
)


def _is_row_key_col(col: str, att_hdr: str) -> bool:
    """Return True if column `col` identifies a distinct entity in an attempt table (R27-B1)."""
    if len(col) > 80 or col in _TABLE_META_COLS or _ROW_META_COL_RE.search(col):
        return False
    if att_hdr in ("#", "run"):
        return True
    return _ROW_ID_COL_RE.fullmatch(col) is not None


def _parse_attempt_cell(cell: str) -> int | None:
    """Parse an attempt number (`1`, `#2`, `2 (latest)`, `first`) safely with ASCII digits only."""
    if len(cell) > 64:
        return None
    s = cell.strip().strip("*` ").lower()
    m_num = _ATTEMPT_CELL_NUM_RE.match(s)
    if m_num:
        return int(m_num.group(1))
    s_base = re.sub(r"\s*\([^()]{0,40}\)$", "", s).strip()
    return _ATTEMPT_ORDINALS.get(s_base)


def _preprocess_wf_tables(text: str) -> str:
    """Strip markdown table headers, zero-count failure metric rows (`| Failed | 0 |`), and
    superseded lower-attempt rows for the SAME row key in `Attempt` tables in strictly O(N)."""
    if "|" not in text:
        return text
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        # Detect table header directly above a `---|---` separator line (O(N), zero backtracking)
        if i + 1 < n and "|" in ln and _is_md_table_sep_line(lines[i + 1]):
            hdr_cells = [c.strip("*` ").lower() for c in _split_md_table_cells(ln)]
            j = i + 2
            body_lines: list[str] = []
            while j < n and "|" in lines[j] and lines[j].strip():
                body_lines.append(lines[j])
                j += 1
            # R25-B3 / R26-NB1: Keep 2-cell `| Status/Conclusion/Result | Failed |` UNLESS first
            # body row is a metric count (`count`/`total`/`number`/`#`, or value is literally `0`).
            first_cells = _split_md_table_cells(body_lines[0]) if body_lines else []
            first_body_label = first_cells[0].strip("*` ").lower() if first_cells else ""
            first_body_val = first_cells[1].strip("*` ").lower() if len(first_cells) >= 2 else ""
            is_metric_body = first_body_label in ("count", "total", "number", "#") or (
                first_body_val == "0"
                and re.search(r"\b(?:jobs|steps|checks|tests|runs)$", first_body_label[-80:])
                is not None
            )
            is_kv_status = (
                len(hdr_cells) == 2
                and hdr_cells[0] in ("status", "conclusion", "result", "overall")
                and not is_metric_body
            )
            if is_kv_status:
                out.append(ln)
            # R25-B2 / R26-B1 / R26-B4: Match attempt header (never `attempts` plural), and build
            # row key from EVERY non-attempt, non-metadata column so numbered job tables never drop
            # distinct jobs!
            att_col = next(
                (ci for ci, c in enumerate(hdr_cells) if _ATTEMPT_HDR_RE.match(c)),
                None,
            )
            if att_col is not None and body_lines:
                key_cols = [
                    ci
                    for ci, c in enumerate(hdr_cells)
                    if ci != att_col and _is_row_key_col(c, hdr_cells[att_col])
                ]
                parsed_body: list[tuple[str, tuple[str, ...], int | None]] = []
                max_att_by_key: dict[tuple[str, ...], int] = {}
                for bl in body_lines:
                    b_cells = _split_md_table_cells(bl)
                    att_n = (
                        _parse_attempt_cell(b_cells[att_col]) if att_col < len(b_cells) else None
                    )
                    r_key = (
                        tuple(
                            b_cells[ci].strip("*` ").lower() for ci in key_cols if ci < len(b_cells)
                        )
                        if key_cols
                        else ("__all__",)
                    )
                    parsed_body.append((bl, r_key, att_n))
                    if att_n is not None and att_n > max_att_by_key.get(r_key, -1):
                        max_att_by_key[r_key] = att_n
                for bl, r_key, att_n in parsed_body:
                    if att_n is not None and att_n < max_att_by_key.get(r_key, att_n):
                        continue
                    if not _is_zero_failure_table_row(bl):
                        out.append(bl)
                i = j
                continue
            for bl in body_lines:
                if not _is_zero_failure_table_row(bl):
                    out.append(bl)
            i = j
            continue
        if _is_zero_failure_table_row(ln):
            i += 1
            continue
        out.append(ln)
        i += 1
    return "\n".join(out)


def _classify_ci_output(
    out: str,
    *,
    mode: str = "generic",
    is_watch: bool = False,
    is_loop: bool = False,
    final_checks_ok: bool = False,
    raw_cmd: str = "",
    rest_null_is_pending: bool = False,
) -> str:
    """Unified CI output classifier returning `fail`, `pending`, `ok`, or `none`."""
    if not out or not out.strip():
        return "none"

    if mode == "pr_status":
        m_cb = re.search(r"(?:^|\n)Current\s+branch\b(.*?)(?:\n\s*\n|\Z)", out, re.I | re.DOTALL)
        cb_block = m_cb.group(1) if m_cb else out
        status_lines = [ln for ln in cb_block.splitlines() if re.match(r"^\s*-\s+", ln)]
        joined = "\n".join(status_lines)
        if re.search(r"\b(?:failing|failed|failure)\b", joined, re.I):
            return "fail"
        if re.search(r"\bpending\b", joined, re.I):
            return "pending"
        if re.search(r"\bchecks\s+passing\b", joined, re.I):
            return "ok"
        return "none"

    if mode == "mcp_json":
        objs, _ = _decode_json_stream(out)
        if not objs:
            return "none"
        return _classify_ci_json_values(objs, run_list_mode=False, mcp_strict=True)

    cmd_low = raw_cmd.lower()
    jq_roles, jq_lits = _extract_jq_projection(raw_cmd) if mode == "run_list" else ([], None)
    has_sha_col = ("sha" in jq_roles) or (
        ("headsha" in cmd_low or "head_sha" in cmd_low) and mode in ("run_list", "generic")
    )
    wf_selected = (
        ("wf" in jq_roles)
        or any(k in cmd_low for k in ("workflowname", ".name", "name,"))
        or bool(re.search(r"--json\s+[^\s]*\bname\b", cmd_low))
    )
    non_wf_selected = any(
        k in cmd_low for k in ("displaytitle", ".title", "headbranch", ".number", "databaseid")
    )
    run_list_newest_only = mode == "run_list" and non_wf_selected and not wf_selected

    # 1. Line-anchored JSON stream decode (R11-B1: never tripped by mid-line `"x"` or `[1]`!)
    objs, has_ci_container = _decode_json_stream(out)
    if objs:
        j_res = _classify_ci_json_values(
            objs,
            run_list_mode=(mode == "run_list"),
            run_list_newest_only=run_list_newest_only,
            jq_roles=jq_roles,
        )
        # Skip text scanning ONLY if JSON gave a verdict OR is a recognized CI container
        # (like `{"statusCheckRollup":[],"title":"fix: failed login"}`)!
        if j_res != "none" or has_ci_container:
            return j_res

    raw_lines = out.splitlines()
    nonempty_lines = [ln.strip() for ln in raw_lines if ln.strip()]
    if not nonempty_lines:
        return "none"

    # 2. `gh run list` TSV, TTY table, or `--jq` lines (R11-B3 / R12-B3)
    if mode == "run_list":
        # Blank newest conclusion line (`\nsuccess` / `\nfailure` -> newest run still pending!)
        if (
            raw_lines
            and raw_lines[0].strip() == ""
            and any(_classify_ci_scalar(ln) != "none" for ln in nonempty_lines)
        ):
            return "pending"
        # TTY table (`STATUS  TITLE  WORKFLOW  BRANCH  ...`) — group newest per workflow!
        if re.match(r"^STATUS\s+TITLE\s+WORKFLOW\b", nonempty_lines[0]):
            data_rows = nonempty_lines[1:]
            if data_rows:
                latest_tty_wf: dict[str, str] = {}
                target_br = ""
                for idx_d, d_row in enumerate(data_rows):
                    cols_d = re.split(r"\s{2,}", d_row)
                    if len(cols_d) < 4:
                        cols_d = d_row.split()
                    sym = cols_d[0] if cols_d else ""
                    wf_d = cols_d[2] if len(cols_d) >= 4 else f"__r{idx_d}"
                    br_d = cols_d[3] if len(cols_d) >= 4 else ""
                    if idx_d == 0:
                        target_br = br_d
                    elif target_br and br_d and br_d != target_br:
                        continue
                    if wf_d not in latest_tty_wf:
                        if sym.startswith(("X", "\u2717")):
                            latest_tty_wf[wf_d] = "fail"
                        elif sym.startswith("*"):
                            latest_tty_wf[wf_d] = "pending"
                        elif sym.startswith("\u2713"):
                            latest_tty_wf[wf_d] = "ok"
                t_vals = list(latest_tty_wf.values())
                if "fail" in t_vals:
                    return "fail"
                if "pending" in t_vals:
                    return "pending"
                if "ok" in t_vals:
                    return "ok"
            return "none"
        tsv_rows = [ln.split("\t") for ln in nonempty_lines if "\t" in ln]
        full_tsv_rows = [r for r in tsv_rows if len(r) >= 5]
        if full_tsv_rows:
            target_branch = full_tsv_rows[0][4].strip()
            latest_wf: dict[str, tuple[str, str]] = {}
            for row in full_tsv_rows:
                if row[4].strip() != target_branch:
                    continue
                wf_name = row[3].strip()
                if wf_name not in latest_wf:
                    latest_wf[wf_name] = (row[0].strip().lower(), row[1].strip().lower())
            if any(co in _CI_BAD_TOKENS for _, co in latest_wf.values()):
                return "fail"
            if any(st in _CI_PEND_TOKENS for st, _ in latest_wf.values()):
                return "pending"
            if any(co in _CI_OK_TOKENS for _, co in latest_wf.values()):
                return "ok"
            return "none"
        # R14-B1: Exact final-projection column mapping (NEVER uses `--json` order!)
        wf_col: int | None = None
        br_col: int | None = None
        for i_f, role in enumerate(jq_roles):
            if role == "wf" and wf_col is None:
                wf_col = i_f
            elif role == "br" and br_col is None:
                br_col = i_f

        # Compact TSV rows from `--jq '... | @tsv'` — filter to rows matching projection arity
        # so trailing `title:\tx` / `state:\tOPEN` from a second command never breaks TSV grouping!
        matching_tsv = [r for r in tsv_rows if len(r) == len(jq_roles)] if jq_roles else []
        if matching_tsv and wf_col is not None:
            target_br_t = ""
            latest_tsv_wf: dict[str, str] = {}
            for idx_r, row in enumerate(matching_tsv):
                if br_col is not None:
                    br_v = row[br_col].strip().lower()
                    if idx_r == 0:
                        target_br_t = br_v
                    elif target_br_t and br_v and br_v != target_br_t:
                        continue
                res = _classify_structured_line(
                    "\t".join(row),
                    allow_sha_run_row=has_sha_col,
                    rest_null_is_pending=rest_null_is_pending,
                )
                if res == "none":
                    continue
                wf_lbl = row[wf_col].strip().lower()
                if wf_lbl not in latest_tsv_wf:
                    latest_tsv_wf[wf_lbl] = res
            t_vals = list(latest_tsv_wf.values())
            if "fail" in t_vals:
                return "fail"
            if "pending" in t_vals:
                return "pending"
            if "ok" in t_vals:
                return "ok"
            return "none"

        # O(N) linear template matching (zero regex backtracking, R15-B5!)
        looks_like_non_wf = any(
            re.match(r"^(?:#\d+|\d{6,})\s", ln)
            or re.search(r"\b(?:fix|feat|chore|docs|refactor)\s*:", ln, re.I)
            or re.match(r"^(?:main|master|feat/|fix/|chore/|release/)", ln, re.I)
            for ln in nonempty_lines
        )
        if not wf_selected and (non_wf_selected or looks_like_non_wf):
            for raw_ln in nonempty_lines:
                res = _classify_structured_line(raw_ln, allow_sha_run_row=has_sha_col)
                if res != "none":
                    return res
            return "none"

        classified_rows: list[tuple[str, str]] = []
        for raw_ln in nonempty_lines:
            if raw_ln.startswith("!") or _is_git_oneline(raw_ln, allow_sha_run_row=has_sha_col):
                continue
            res = _classify_structured_line(
                raw_ln,
                allow_sha_run_row=has_sha_col,
                rest_null_is_pending=rest_null_is_pending,
            )
            if res != "none":
                classified_rows.append((raw_ln, res))
        if not classified_rows:
            return "none"

        tpl_matches: list[tuple[str, str, list[str]]] = []
        if jq_lits and len(jq_lits) == len(jq_roles) + 1:
            all_matched = True
            for raw_ln, res in classified_rows:
                cells_m = _match_jq_template_linear(raw_ln, jq_roles, jq_lits)
                if cells_m is None:
                    all_matched = False
                    break
                tpl_matches.append((raw_ln, res, cells_m))
            if not all_matched:
                tpl_matches = []

        all_ws_arity_ok = bool(jq_roles) and all(
            len([t.strip(":,;") for t in r_ln.split() if t.strip(":,;")]) == len(jq_roles)
            for r_ln, _ in classified_rows
        )

        target_br_s = ""
        latest_by_label: dict[str, str] = {}
        for idx_l, (raw_ln, res) in enumerate(classified_rows):
            if tpl_matches:
                cells = tpl_matches[idx_l][2]
                if br_col is not None:
                    br_v = cells[br_col].strip().lower()
                    if idx_l == 0 or not target_br_s:
                        target_br_s = br_v
                    elif br_v != target_br_s:
                        continue
                lbl = cells[wf_col].strip().lower() if wf_col is not None else raw_ln.lower()
            elif all_ws_arity_ok:
                toks_ln = [t.strip(":,;") for t in raw_ln.split() if t.strip(":,;")]
                if br_col is not None:
                    br_v = toks_ln[br_col].lower()
                    if idx_l == 0 or not target_br_s:
                        target_br_s = br_v
                    elif br_v != target_br_s:
                        continue
                lbl = toks_ln[wf_col].lower() if wf_col is not None else raw_ln.lower()
            elif " | " in raw_ln:
                p_cols = [c.strip() for c in raw_ln.split(" | ") if c.strip()]
                non_st_cols = [
                    c
                    for c in p_cols
                    if _classify_ci_scalar(c) == "none"
                    and c.lower() != "completed"
                    and not re.match(
                        r"^(?:fix|feat|add|update|chore|docs|refactor|revert|merge)\b", c, re.I
                    )
                ]
                lbl = (non_st_cols[0] if non_st_cols else p_cols[0]).lower()
            else:
                # Uncertain column mapping: filter ONLY on explicit slash-branch (`feat/x`)
                # when `headBranch` was requested without a parseable jq projection; otherwise
                # preserve distinct rows so no workflow failure is ever dropped!
                if not jq_roles and "headbranch" in cmd_low:
                    m_br = re.search(
                        r"\b(?:feat|fix|chore|docs|refactor|release|hotfix)/[^\s:;,]+",
                        raw_ln,
                        re.I,
                    )
                    if m_br:
                        br_tok = m_br.group(0).lower()
                        if idx_l == 0 or not target_br_s:
                            target_br_s = br_tok
                        elif br_tok != target_br_s:
                            continue
                lbl = re.sub(r"\([^)]*\)", " ", raw_ln)
                lbl = _CI_FAIL_TOKEN_RE.sub(" ", lbl)
                lbl = _CI_PEND_TOKEN_RE.sub(" ", lbl)
                lbl = _CI_OK_TOKEN_RE.sub(" ", lbl)
                lbl = re.sub(r"\bcompleted\b", " ", lbl, flags=re.I)
                lbl = re.sub(r"#\d+\b", " ", lbl)
                lbl = re.sub(r"\b[0-9a-f]{7,40}\b", " ", lbl)
                lbl = re.sub(r"\b\d{6,}\b", " ", lbl)
                lbl = re.sub(r"\d{4}-\d{2}-\d{2}\S*", " ", lbl)
                lbl = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", lbl)
                lbl = re.sub(r"[\s:=/,;\t]+", " ", lbl).strip().lower()
            if lbl not in latest_by_label:
                latest_by_label[lbl] = res
        vals = list(latest_by_label.values())
        if "fail" in vals:
            return "fail"
        if "pending" in vals:
            return "pending"
        if "ok" in vals:
            return "ok"
        return "none"

    # 3. TSV tables (`gh pr checks` deduplicated by `(name, url)` or poll-aware in loops, R18-B2)
    tsv_lines = [ln for ln in raw_lines if "\t" in ln and ln.strip()]
    if tsv_lines and mode in ("pr_checks", "rollup", "run_view", "generic"):
        if mode == "pr_checks":
            parsed_rows: list[tuple[int, str, str, str]] = []
            for idx_t, ln in enumerate(tsv_lines):
                cols = ln.split("\t")
                if len(cols) >= 6 and cols[0].strip().lower() in (
                    "completed",
                    "in_progress",
                    "queued",
                ):
                    continue
                if len(cols) >= 2 and cols[1].strip().lower() in _PR_CHECKS_COL2_STATES:
                    check_nm = cols[0].strip()
                    st_val = cols[1].strip()
                    raw_url = next(
                        (c.strip() for c in cols[2:] if c.strip().startswith("http")), ""
                    )
                    parsed_rows.append((idx_t, check_nm, st_val, raw_url))

            # R18-B2 / R20-B1: In a verified constant-target retry loop, detect poll boundaries
            # ONLY on unambiguous cues (never assuming alphabetical sort order, since `gh` sorts
            # inconsistently across case and `skipping` rows):
            # 1. a `(name, url)` pair repeats, OR
            # 2. a `fail` row follows a non-`fail` row.
            active_rows = parsed_rows
            saw_multi_poll = False
            if is_loop and parsed_rows:
                polls: list[list[tuple[int, str, str, str]]] = [[]]
                seen_in_poll: set[tuple[str, str]] = set()
                saw_non_fail_in_poll = False
                for row in parsed_rows:
                    _, c_nm, s_val, r_url = row
                    cur_p = polls[-1]
                    bucket = _classify_ci_scalar(s_val)
                    is_new_poll = bool(
                        (r_url and (c_nm, r_url) in seen_in_poll)
                        or (bucket == "fail" and saw_non_fail_in_poll)
                    )
                    if is_new_poll and cur_p:
                        polls.append([row])
                        seen_in_poll = {(c_nm, r_url)} if r_url else set()
                        saw_non_fail_in_poll = bucket != "fail"
                    else:
                        cur_p.append(row)
                        if r_url:
                            seen_in_poll.add((c_nm, r_url))
                        if bucket != "fail":
                            saw_non_fail_in_poll = True
                if len(polls) >= 2:
                    saw_multi_poll = True
                    active_rows = polls[-1]

            latest_by_key: dict[tuple[str, str], str] = {}
            for idx_t, check_nm, st_val, raw_url in active_rows:
                if is_loop:
                    run_key = re.sub(r"/job/\d+.*$", "", raw_url) if raw_url else "__no_url__"
                    if raw_url and (check_nm, "__no_url__") in latest_by_key:
                        del latest_by_key[(check_nm, "__no_url__")]
                    # Only supersede earlier `pending` across different URLs when no multi-poll
                    # table split occurred (e.g., `vercel pending .../a -> pass .../b`);
                    # supersede an earlier `fail` across different `run_key`s ONLY when the shell
                    # exit code mathematically proves the final `gh pr checks` exited 0 (never
                    # when `sleep`, `| cat`, or `|| true` masked the exit code — R18-B2)!
                    if not saw_multi_poll and _classify_ci_scalar(st_val) == "ok":
                        for k_old in list(latest_by_key):
                            if k_old[0] == check_nm and (
                                _classify_ci_scalar(latest_by_key[k_old]) == "pending"
                                or final_checks_ok
                            ):
                                del latest_by_key[k_old]
                    url_col = run_key
                else:
                    url_col = raw_url or (f"__row_{idx_t}" if not is_watch else "")
                latest_by_key[(check_nm, url_col)] = st_val
            vals = [_classify_ci_scalar(v) for v in latest_by_key.values()]
            if "fail" in vals:
                return "fail"
            if "pending" in vals:
                return "pending"
            if "ok" in vals:
                return "ok"
        else:
            has_f = has_p = has_o = False
            has_status_row = False
            has_blank_second_col = False
            for ln in tsv_lines:
                cols = ln.split("\t")
                if len(cols) == 2 and cols[0].strip() and not cols[1].strip():
                    has_blank_second_col = True
                    continue
                res = _classify_structured_line(ln)
                if res == "none":
                    for col in cols:
                        c_res = _classify_ci_scalar(col)
                        if c_res == "fail":
                            has_f = True
                        elif c_res == "pending":
                            has_p = True
                        elif c_res == "ok":
                            has_o = True
                elif res == "fail":
                    has_f = True
                elif res == "pending":
                    has_p = True
                elif res == "ok":
                    has_o = True
                if res != "none":
                    has_status_row = True
            if has_blank_second_col and has_status_row:
                has_p = True
            if has_f:
                return "fail"
            if has_p:
                return "pending"
            if has_o:
                return "ok"

    # 4. TTY summary counts, TTY status icons, and structured-position line classification
    if re.search(r"(?<![/#.-])\b[1-9]\d*[ \t]+(?:cancelled|canceled|failed|failing)\b", out, re.I):
        return "fail"
    if re.search(r"(?<![/#.-])\b[1-9]\d*[ \t]+(?:pending|in_progress|queued)\b", out, re.I):
        return "pending"
    if re.search(r"^[ \t]*(?:X|\u2717)\s+\S+", out, re.MULTILINE):
        return "fail"
    if re.search(r"^[ \t]*\*\s+\S+", out, re.MULTILINE):
        return "pending"

    # Detect bare blank line between single-word conclusion lines (`SUCCESS\n\nSUCCESS` -> pending)
    # ONLY when the command did not explicitly `echo` a separator between multiple queries!
    has_echo_sep = bool(re.search(r"[;&]\s*echo\b", raw_cmd))
    stripped_raw = [ln.strip() for ln in raw_lines]
    while stripped_raw and not stripped_raw[0]:
        stripped_raw.pop(0)
    while stripped_raw and not stripped_raw[-1]:
        stripped_raw.pop()
    if (
        mode == "rollup"
        and not has_echo_sep
        and "" in stripped_raw
        and all((ln == "" or _classify_ci_scalar(ln) != "none") for ln in stripped_raw)
        and any(ln != "" for ln in stripped_raw)
    ):
        return "pending"

    # Blank `name:` / `name=` lines -> pending when a sibling has `name: STATUS` / `name=STATUS`
    # and the label is not a bare section header word (`Checks:`, `Reviews:`, `Status:`)!
    _header_words = frozenset(
        {
            "checks",
            "status",
            "results",
            "summary",
            "output",
            "jobs",
            "runs",
            "ci",
            "mergeable",
            "annotations",
            "reviews",
        }
    )
    nonempty_raw_lines = [ln for ln in raw_lines if ln.strip()]
    has_colon_status_sibling = any(
        (":" in ln.strip() or "=" in ln.strip())
        and not ln.strip().endswith((":", "="))
        and _classify_structured_line(ln.strip()) != "none"
        for ln in nonempty_raw_lines
    )
    has_tight_colon_sibling = any(
        re.search(r"[^:\s]:[^\s]", ln.strip()) and _classify_structured_line(ln.strip()) != "none"
        for ln in nonempty_raw_lines
    )
    all_trailing_blank_colon = bool(nonempty_raw_lines) and all(
        bool(re.search(r"[:=]\s+$", ln)) and ln.strip()[:-1].strip().lower() not in _header_words
        for ln in nonempty_raw_lines
    )
    if mode == "rollup" and all_trailing_blank_colon:
        return "pending"

    # R17-B2 / R18-B3 / R19-N2: Exact title-line index over `raw_lines` INCLUDING blanks (so empty
    # fields like `.reviewDecision` don't shift onto a failing check!). `tail`/`grep`/`awk`/`sed`/
    # `cut`/`sort`/`uniq` disable both skips; `head` disables only a trailing title skip!
    title_raw_idx: int | None = None
    if mode == "rollup" and len(nonempty_raw_lines) >= 2 and has_colon_status_sibling:
        scoped_ru = _slice_gh_run_list_pipeline(raw_cmd, mode="rollup")
        piped_drop_leading = bool(
            re.search(
                r"\|\s*(?:tail\s+(?:-n\s*)?\+|grep|egrep|fgrep|rg|awk|sed|cut|sort|uniq)\b",
                scoped_ru,
            )
        )
        piped_head = bool(re.search(r"\|\s*head\b", scoped_ru))
        if not piped_drop_leading:
            jq_rollup_expr = _extract_jq_expression(raw_cmd, mode="rollup")
            if jq_rollup_expr and ".title" in jq_rollup_expr:
                jq_top = re.sub(r"^\s*\.\s*\|\s*", "", jq_rollup_expr)
                top_items = _split_outside_parens(jq_top, ",")
                ti_pos: int | None = None
                for idx_ti, ti_expr in enumerate(top_items):
                    if ".title" in ti_expr and "statuscheckrollup" not in ti_expr.lower():
                        ti_pos = idx_ti
                        break
                if ti_pos is not None:
                    earlier_all_scalar = all("[]" not in it for it in top_items[:ti_pos])
                    later_all_scalar = all("[]" not in it for it in top_items[ti_pos + 1 :])
                    if earlier_all_scalar:
                        title_raw_idx = ti_pos
                    elif later_all_scalar and not piped_head:
                        title_raw_idx = len(raw_lines) - 1 - (len(top_items) - 1 - ti_pos)
            elif not jq_rollup_expr:
                m_gt = re.search(r"(?:^|\s)(?:--template|-t)(?:=|\s+)", scoped_ru)
                if m_gt:
                    gt_tmpl, _ = _read_shell_arg_at(scoped_ru, m_gt.end())
                    if gt_tmpl and "{{.title}}" in gt_tmpl:
                        pos_t = gt_tmpl.find("{{.title}}")
                        pos_rng = gt_tmpl.find("{{range")
                        if pos_rng == -1 or pos_t < pos_rng:
                            title_raw_idx = 0
                        elif not piped_head:
                            title_raw_idx = len(raw_lines) - 1
    # R16-I1: Build linear O(N) echo/printf header matchers by collapsing consecutive `$var`s
    # into a single placeholder BEFORE escaping (never generates backtracking `\S+\S+`!)
    echo_header_res: list[re.Pattern[str]] = []
    for m_ec in re.finditer(r"""\b(?:echo|printf)\s+(?:'([^'\n]+)'|"([^"\n]+)")""", raw_cmd):
        lit_ec = (m_ec.group(1) or m_ec.group(2) or "").strip()
        if lit_ec.endswith(":") and len(lit_ec) <= 300:
            collapsed = re.sub(
                r"(?:\$\{?[A-Za-z_][A-Za-z0-9_]*\}?)+",
                "\x01",
                lit_ec,
            )
            lit_parts = collapsed.split("\x01")
            if len(lit_parts) <= 8:
                pat_ec = r"\S+".join(re.escape(p) for p in lit_parts)
                echo_header_res.append(re.compile(f"^{pat_ec}$", re.I))

    _strict_name_status_re = re.compile(
        r"^[A-Za-z0-9_./ ()\[\]-]+:\s+(?:SUCCESS|FAILURE|ERROR|TIMED_OUT|CANCELLED|CANCELED|"
        r"SKIPPED|NEUTRAL|STALE|IN_PROGRESS|QUEUED|PENDING|EXPECTED|ACTION_REQUIRED|"
        r"STARTUP_FAILURE)$"
    )
    _strict_status_name_re = re.compile(
        r"^(?:SUCCESS|FAILURE|ERROR|TIMED_OUT|CANCELLED|IN_PROGRESS|QUEUED):\s+\S+$"
    )
    siblings_are_status_first = any(
        _strict_status_name_re.match(ln.strip()) for ln in nonempty_raw_lines[1:]
    )
    has_f = has_p = has_o = False
    nonempty_seen = 0
    for raw_i, raw_ln in enumerate(raw_lines):
        st_ln = raw_ln.strip()
        if not st_ln:
            continue
        ln_i = nonempty_seen
        nonempty_seen += 1
        is_sibling_check_shape = bool(
            _strict_name_status_re.match(st_ln)
            or (siblings_are_status_first and _strict_status_name_re.match(st_ln))
        )
        if title_raw_idx is not None and raw_i == title_raw_idx and not is_sibling_check_shape:
            continue
        is_echoed_hdr = st_ln.endswith(":") and (
            not re.search(r":\s+$", raw_ln) and any(rx.match(st_ln) for rx in echo_header_res)
        )
        is_header_colon = st_ln.endswith(":") and (
            st_ln[:-1].strip().lower() in _header_words or is_echoed_hdr
        )
        allow_blank = (
            has_colon_status_sibling
            and not is_header_colon
            and (
                st_ln.endswith("=")
                or bool(re.search(r":\s+$", raw_ln))
                or (
                    st_ln.endswith(":")
                    and (ln_i > 0 or has_tight_colon_sibling)
                    and not st_ln[:-1].strip()[:1].isupper()
                )
            )
        )
        res = _classify_structured_line(
            st_ln,
            allow_blank_colon_pending=allow_blank,
            allow_sha_run_row=has_sha_col,
            rest_null_is_pending=rest_null_is_pending,
        )
        if res == "fail":
            has_f = True
        elif res == "pending":
            has_p = True
        elif res == "ok":
            has_o = True

    if has_f:
        return "fail"
    if has_p:
        return "pending"
    if has_o or re.search(r"all\s+checks\s+were\s+successful", out, re.I):
        return "ok"
    return "none"


class _ActionEvidenceIndex:
    """Single-pass cached O(N) index of transcript tool calls, commands, and file edits."""

    def __init__(self, transcript: ParsedTranscript, base_dirs: tuple[str, ...]) -> None:
        self.base_dirs = base_dirs
        self.total_tool_events = len(transcript.events)
        self.by_category: dict[str, list[_ActionExecution]] = {}
        self.file_edits: list[tuple[FileEditEvent, str]] = []
        self.tracked_file_edits: list[tuple[int, str | None, bool]] = []
        self.opaque_write_events: list[int] = []
        self._delta_writes_cache: dict[
            tuple[int, int, int], tuple[set[str], set[str], set[str], bool]
        ] = {}
        self.cached_commands: list[_CachedCommand] = []
        self._cached_cmd_evs: list[int] = []
        self._cached_cmd_by_ev: dict[int, _CachedCommand] = {}
        self._tracked_edit_evs: list[int] = []
        self._opaque_write_evs: list[int] = []
        self._file_read_first_ev: dict[str, int] = {}
        self._proven_delta_spans: dict[
            tuple[Any, ...],
            list[
                tuple[
                    tuple[int, int, int],
                    tuple[int, int, int],
                    list[tuple[int, int, int]],
                    list[tuple[int, int, int]],
                    list[_ActionExecution],
                ]
            ],
        ] = {}
        self._lint_pass_buckets_cache: dict[
            int,
            tuple[
                list[_ActionExecution],
                dict[str, list[_ActionExecution]],
                dict[str, list[int]],
            ],
        ] = {}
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
        self._persist_cd_enabled: bool = (
            transcript.source_format in ("claude_code", "unknown") and not transcript.is_subagent
        )
        self._persisted_cwd: str | None = None
        self._persisted_cwd_unknown: bool = False
        self._known_head_shas: set[str] = set()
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
        """Recognize read-only state verification via unified `_classify_ci_output` (R9-B1..B5)."""
        out = f"{cmd.stdout}\n{cmd.stderr}" if cmd.stderr else cmd.stdout
        cmd_failed = cmd.is_error or (cmd.exit_code is not None and cmd.exit_code != 0)
        raw_cmd_str = cmd.command or ""
        is_loop_cmd = _is_constant_target_checks_loop(raw_cmd_str)
        final_checks_ok = _final_pr_checks_exited_zero(raw_cmd_str, cmd_failed)
        pr_checks_verdict = "none"
        # R18-N3: Cache classification per `(mode, extra_key)` within a single command so
        # pathological `gh run list; gh run list; ...` (500+ repeats) runs in O(N) not O(N^2)!
        ci_mode_cache: dict[tuple[str, bool, bool, bool], str] = {}

        def _classify_cached(
            mode_s: str,
            *,
            is_watch: bool = False,
            is_loop: bool = False,
            final_ok: bool = False,
            rest_null: bool = False,
        ) -> str:
            ck = (mode_s, is_watch or is_loop, final_ok, rest_null)
            if ck not in ci_mode_cache:
                ci_mode_cache[ck] = _classify_ci_output(
                    out,
                    mode=mode_s,
                    is_watch=is_watch,
                    is_loop=is_loop,
                    final_checks_ok=final_ok,
                    raw_cmd=raw_cmd_str,
                    rest_null_is_pending=rest_null,
                )
            return ci_mode_cache[ck]

        for cl in clauses:
            for seg in cl.segments:
                low_args = [a.lower() for a in seg.args]
                if seg.prog == "gh" and len(low_args) >= 2:
                    # Skip leading global `gh` flags (`-R owner/repo`, `--repo owner/repo`)
                    gh_pos: list[str] = []
                    skip_g = False
                    for la in low_args:
                        if skip_g:
                            skip_g = False
                            continue
                        if not gh_pos and la in ("-r", "--repo", "--hostname"):
                            skip_g = True
                            continue
                        if not gh_pos and la.startswith(("-r=", "--repo=", "--hostname=")):
                            continue
                        gh_pos.append(la)
                    if len(gh_pos) < 2:
                        continue
                    pair = (gh_pos[0], gh_pos[1])
                    low_args = gh_pos
                    if pair == ("pr", "checks"):
                        is_watch = ("--watch" in low_args) or (
                            "refreshing checks status" in out.lower()
                        )
                        res = _classify_cached(
                            "pr_checks",
                            is_watch=is_watch,
                            is_loop=is_loop_cmd,
                            final_ok=final_checks_ok,
                        )
                        pr_checks_verdict = res
                        if cmd_failed or res == "fail":
                            self._record_verified_state_fail("ci_checks", cmd.event_index)
                        elif res == "pending":
                            self._record_verified_state_fail("ci_checks_pending", cmd.event_index)
                        elif res == "ok":
                            self._record_verified_state("ci_checks", cmd.event_index)
                    elif pair == ("pr", "status") and not cmd_failed:
                        res = _classify_cached("pr_status")
                        if res == "fail":
                            self._record_verified_state_fail("ci_checks", cmd.event_index)
                        elif res == "pending":
                            self._record_verified_state_fail("ci_checks_pending", cmd.event_index)
                        elif res == "ok":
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
                        queried_rollup = any("statuscheckrollup" in a for a in low_args) or (
                            "statuscheckrollup" in out.lower()
                        )
                        if queried_rollup:
                            res = _classify_cached("rollup")
                            if res == "fail":
                                self._record_verified_state_fail("ci_checks", cmd.event_index)
                            elif res == "pending":
                                self._record_verified_state_fail(
                                    "ci_checks_pending", cmd.event_index
                                )
                            elif res == "ok":
                                self._record_verified_state("ci_checks", cmd.event_index)
                    elif pair == ("run", "view"):
                        if "--log" in low_args or "--log-failed" in low_args:
                            continue
                        res = _classify_cached("run_view")
                        if cmd_failed or res == "fail":
                            self._record_verified_state_fail("ci_checks", cmd.event_index)
                        elif res == "pending":
                            self._record_verified_state_fail("ci_checks_pending", cmd.event_index)
                        elif res == "ok":
                            self._record_verified_state("ci_checks", cmd.event_index)
                            if re.search(r"\bsuccess\b", out, re.I):
                                self._record_verified_state("deploy_passive", cmd.event_index)
                    elif pair == ("run", "list") and not cmd_failed and pr_checks_verdict == "none":
                        # R18-N1: Skip `$(gh run list)` ONLY when `databaseId` is the sole `--json`
                        # field (never skip `OUT=$(gh run list --json databaseId,conclusion,...)`!)
                        if seg.from_child_shell and any(
                            re.search(r"(?:^|=)databaseid$", a) for a in low_args
                        ):
                            continue
                        res = _classify_cached("run_list")
                        if res == "fail":
                            self._record_verified_state_fail("ci_checks_explicit", cmd.event_index)
                        elif res == "pending":
                            self._record_verified_state_fail("ci_checks_pending", cmd.event_index)
                        elif res == "ok":
                            self._record_verified_state("ci_checks", cmd.event_index)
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
                    elif low_args[0] == "api" and not cmd_failed:
                        # R17-B1 / R18-B1: Extract ONLY the endpoint argument, collapse `$(...)`,
                        # support `(/attempts/X)?(/jobs)?` and `/check-runs/<id>`.
                        ep = _extract_gh_api_endpoint(seg.args[1:])
                        if not ep:
                            continue
                        ep_norm = _collapse_shell_subst(ep)
                        last_seg = ep_norm.rsplit("/", 1)[-1].lower()
                        if last_seg in (
                            "logs",
                            "artifacts",
                            "comments",
                            "reviews",
                            "files",
                            "diff",
                        ):
                            continue
                        ep_low = ep_norm.lower()
                        is_runs_list = ep_low.endswith("/actions/runs")
                        is_single_run_or_checks = (
                            bool(
                                re.search(
                                    r"/actions/runs/[^/\s]+(?:/attempts/[^/\s]+)?(?:/jobs)?$",
                                    ep_low,
                                )
                            )
                            or bool(re.search(r"/actions/jobs/[^/\s]+$", ep_low))
                            or bool(re.search(r"/check-runs(?:/[^/\s]+)?$", ep_low))
                            or last_seg in ("status", "statuses")
                        )
                        if is_runs_list:
                            res = _classify_cached("run_list", rest_null=True)
                        elif is_single_run_or_checks:
                            res = _classify_cached("generic", rest_null=True)
                        else:
                            res = "none"
                        if res == "fail":
                            self._record_verified_state_fail("ci_checks_explicit", cmd.event_index)
                        elif res == "pending":
                            self._record_verified_state_fail("ci_checks_pending", cmd.event_index)
                        elif res == "ok":
                            self._record_verified_state("ci_checks", cmd.event_index)
                elif (
                    seg.prog == "glab"
                    and len(low_args) >= 2
                    and (low_args[0], low_args[1]) == ("ci", "status")
                    and not cmd_failed
                ):
                    res = _classify_ci_output(out, mode="generic")
                    if res == "fail":
                        self._record_verified_state_fail("ci_checks_explicit", cmd.event_index)
                    elif res == "pending":
                        self._record_verified_state_fail("ci_checks_pending", cmd.event_index)
                    elif res == "ok":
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

    def _update_persisted_cwd(
        self,
        raw_cmd: str,
        clauses: tuple[ParsedShellClause, ...],
        status: str,
        combined_out: str,
        *,
        is_sidechain: bool = False,
    ) -> None:
        """Update tracked shell cwd ONLY on succeeded main-session non-child `cd` (R8/R10)."""
        if not self._persist_cd_enabled or is_sidechain:
            return
        m_reset = re.search(r"shell\s+cwd\s+was\s+reset\s+to\s+([^\r\n]+)", combined_out, re.I)
        if m_reset:
            raw_reset = m_reset.group(1).strip().strip("'\"")
            nd = normalize_path(raw_reset, base_dirs=self.base_dirs).rstrip("/")
            self._persisted_cwd = nd if (nd and nd != "." and not nd.startswith("/")) else None
            self._persisted_cwd_unknown = False
            return
        if status != "succeeded":
            return
        if raw_cmd.lstrip().startswith("(") or re.match(r"^\s*(?:for|while)\s+", raw_cmd):
            return
        for cl in clauses:
            if cl.has_pipe or cl.is_background:
                continue
            # R10-I4 / R11: Allow `cd X || exit 1` or `cd X || { echo no; exit 1; }` when
            # command succeeded AND there is only a single `cd` in the `||` chain!
            if cl.has_or_chain:
                cd_count = sum(1 for s in cl.segments if s.prog == "cd")
                has_exit_fallback = any(s.prog in ("exit", "return") for s in cl.segments) or bool(
                    re.search(r"\|\|\s*\{[^}]*\b(?:exit|return)\b[^}]*\}", raw_cmd)
                )
                if cd_count != 1 or not has_exit_fallback:
                    continue
            for seg in cl.segments:
                if seg.from_child_shell:
                    continue
                if seg.prog in ("pushd", "popd"):
                    self._persisted_cwd = None
                    self._persisted_cwd_unknown = True
                elif seg.prog == "cd":
                    cd_args = [a for a in seg.args if not a.startswith("-") or a == "-"]
                    if not cd_args or cd_args[0] in ("~", "$HOME"):
                        self._persisted_cwd = None
                        self._persisted_cwd_unknown = False
                    elif (
                        cd_args[0] == "-"
                        or "$(" in cd_args[0]
                        or "`" in cd_args[0]
                        or "$" in cd_args[0]
                    ):
                        self._persisted_cwd = None
                        self._persisted_cwd_unknown = True
                    else:
                        target_d = cd_args[0].strip("'\"")
                        if (
                            self._persisted_cwd
                            and not target_d.startswith("/")
                            and (
                                target_d.startswith("..")
                                or target_d.rstrip("/") != self._persisted_cwd.rstrip("/")
                            )
                        ):
                            target_d = posixpath.normpath(
                                posixpath.join(self._persisted_cwd, target_d)
                            )
                        nd = normalize_path(target_d, base_dirs=self.base_dirs).rstrip("/")
                        self._persisted_cwd = nd if nd and nd != "." else None
                        self._persisted_cwd_unknown = False

    def _index_command_event(self, cmd: CommandEvent) -> None:
        status = _command_status(cmd)
        raw_cmd = cmd.command or ""
        clauses = tuple(parse_shell_clauses(raw_cmd))
        all_segs = tuple(seg for cl in clauses for seg in cl.segments)
        heredocs = tuple(_strip_heredocs(raw_cmd)[1]) if "<<" in raw_cmd else ()
        combined_out = f"{cmd.stdout}\n{cmd.stderr}"

        if status == "unresolved" and _is_background_launch(cmd):
            bg_cats = {cat for seg in all_segs for cat in seg.categories}
            status, bg_out = self._resolve_background_command(cmd, bg_cats)
            if bg_out:
                combined_out = f"{combined_out}\n{bg_out}"

        redacted_cmd = _redact_secrets(raw_cmd, max_len=240)[:100]
        summary = f"{cmd.tool_name}#{cmd.event_index}: {redacted_cmd}"

        # R8-B2 / N3 / R6-B4 / R7-B3: Keep `eff_default_cwd` identical to `origin/main` for
        # Codex workdir parity, tracking `cmd_has_external_cwd` strictly for `lint_proven_clean`.
        cmd_cwd_sub: str | None = None
        cmd_has_external_cwd = False
        if cmd.cwd:
            nc = normalize_path(cmd.cwd, base_dirs=self.base_dirs).rstrip("/")
            if nc and nc != ".":
                if not nc.startswith("/"):
                    cmd_cwd_sub = nc
                elif self.base_dirs:
                    cmd_has_external_cwd = True
        if cmd_cwd_sub is not None:
            eff_default_cwd: str | None = cmd_cwd_sub
            eff_default_cwd_unknown = False
        elif self._persist_cd_enabled:
            eff_default_cwd = None if self._persisted_cwd_unknown else self._persisted_cwd
            eff_default_cwd_unknown = self._persisted_cwd_unknown
        else:
            eff_default_cwd = None
            eff_default_cwd_unknown = False

        self.cached_commands.append(
            _CachedCommand(
                cmd=cmd,
                status=status,
                clauses=clauses,
                segments=all_segs,
                summary=summary,
                combined_output=combined_out,
                raw_command=raw_cmd,
                heredocs=heredocs,
                default_cwd=eff_default_cwd,
                default_cwd_unknown=eff_default_cwd_unknown,
            )
        )

        # Standalone `cd` / `pushd` / `popd` only updates persisted cwd
        if len(clauses) == 1 and len(all_segs) == 1 and all_segs[0].prog in ("cd", "pushd", "popd"):
            self._update_persisted_cwd(
                raw_cmd, clauses, status, combined_out, is_sidechain=cmd.is_sidechain
            )
            return

        self._check_verified_state_command(cmd, clauses)

        # R4-B3 / R7-B3 / R8-Minor: Restore `_TEST_FAILURE_OUTPUT_RE`, track exploratory
        # missing-script/manifest errors separately from `exit 127`.
        has_ran_tests = bool(
            _TEST_FAILURE_OUTPUT_RE.search(combined_out)
            or re.search(r"\b\d+\s+(?:failed|passed)\b", combined_out, re.I)
        )
        is_coll_err = (
            status == "failed"
            and not re.search(r"\b\d+\s+(?:failed|passed)\b", combined_out, re.I)
            and bool(_COLLECTION_ERROR_OUTPUT_RE.search(combined_out))
        )
        is_exploratory_missing = (
            status == "failed"
            and not has_ran_tests
            and bool(_EXPLORATORY_MISSING_RE.search(combined_out))
        )
        is_make_dep_error = status == "failed" and bool(
            re.search(r"No\s+rule\s+to\s+make\s+target\b[^\n]*needed\s+by", combined_out, re.I)
        )
        is_inv_err = (cmd.exit_code in (127, 4, 5)) or (
            status == "failed"
            and not has_ran_tests
            and bool(_INVOCATION_ERROR_OUTPUT_RE.search(combined_out))
        )

        # B1/N5/R3-4/R4-B4/R5-B1/R6-B3/R7-B2/R9-NB2/R10-NB3: Linear O(N) strict-ancestor regex
        archive_relative_prior_re = re.compile(r"^(?:HEAD|@)(?:~[1-9]\d*|\^(?:[1-9]\d*)?)+$")
        _HEAD_SAFE_NON_GIT_PROGS = frozenset(
            {
                "cd",
                "pwd",
                "echo",
                "printf",
                "ls",
                "cat",
                "head",
                "tail",
                "grep",
                "egrep",
                "fgrep",
                "rg",
                "wc",
                "diff",
                "sed",
                "stat",
                "test",
                "[",
                "[[",
                "true",
                "false",
                "export",
                "unset",
                "wait",
                "for",
                "mktemp",
                "mkdir",
                "cp",
                "rm",
                "tar",
                "tee",
                "dirname",
                "basename",
                "realpath",
                "readlink",
                "which",
                "type",
                "ruff",
                "pytest",
                "py.test",
                "handoff-verify",
                "mypy",
                "flake8",
                "eslint",
            }
        )
        _HEAD_SAFE_PY_MODS = frozenset(
            {"pytest", "py.test", "unittest", "ruff", "mypy", "flake8", "handoff_verify"}
        )
        _HEAD_SAFE_UV_RUN_PROGS = frozenset(
            {"pytest", "py.test", "ruff", "mypy", "flake8", "handoff-verify"}
        )

        def _is_head_moving_seg(gseg: ParsedShellSegment) -> bool:
            """Fail closed on any command not known to leave HEAD untouched (R8-R10)."""
            if not gseg.prog or gseg.prog.startswith("-"):
                return False
            if gseg.prog == "git":
                sub_g = gseg.core_sig[1] if gseg.core_sig else ""
                return sub_g not in _DELTA_GIT_READONLY_SUBS and sub_g != "archive"
            if gseg.prog == "uv":
                clean_u = _strip_shell_redirects(gseg.args)
                if clean_u in (["--version"], ["-V"]):
                    return False
                if clean_u and clean_u[0] == "run":
                    for ua in clean_u[1:]:
                        if not ua.startswith("-"):
                            return ua not in _HEAD_SAFE_UV_RUN_PROGS
                return True
            if gseg.prog in ("python", "python3", "py"):
                clean_py = _strip_shell_redirects(gseg.args)
                if clean_py in (["--version"], ["-V"]):
                    return False
                if len(clean_py) >= 2 and clean_py[0] == "-m":
                    return clean_py[1] not in _HEAD_SAFE_PY_MODS
                return True
            return gseg.prog not in _HEAD_SAFE_NON_GIT_PROGS

        def _git_has_other_repo_flag(gseg: ParsedShellSegment) -> bool:
            return any(
                a in ("-C", "--git-dir", "--work-tree")
                or a.startswith(("--git-dir=", "--work-tree="))
                for a in gseg.args
            )

        def _seg_at_repo_root(gseg: ParsedShellSegment) -> bool:
            if cmd_has_external_cwd or eff_default_cwd is not None or eff_default_cwd_unknown:
                return False
            if gseg.cwd_unknown:
                return False
            return gseg.active_subdir in (None, _START_PWD_SENTINEL)

        def _is_known_head_sha(rev: str) -> bool:
            rlow = rev.lower()
            if not re.fullmatch(r"[0-9a-f]{7,40}", rlow):
                return False
            return any(h.startswith(rlow) or rlow.startswith(h) for h in self._known_head_shas)

        def _norm_archive_var(s: str) -> str:
            return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", r"$\1", s).rstrip("/")

        # O(1) lookup by extract dir prevents O(N^2) scaling on thousands of archive clauses!
        # Maps `ex_dir -> (ex_ci, ex_si, needs_test_overlay)`.
        latest_extract_by_dir: dict[str, tuple[int, int, bool]] = {}
        archive_files: dict[str, tuple[str, bool]] = {}  # tar_path -> (rev, needs_test_overlay)
        had_head_move_in_cmd = False
        had_non_commit_head_move = False
        for ai, a_cl in enumerate(clauses):
            clause_archive_rev: tuple[str, bool] | None = None
            clause_archive_out: str | None = None
            for a_si, a_seg in enumerate(a_cl.segments):
                if _is_head_moving_seg(a_seg):
                    # R6-B3 / R7-B2 / R8-B1: Clear HEAD SHA immediately per-clause BEFORE archives!
                    self._known_head_shas.clear()
                    archive_files.clear()
                    had_head_move_in_cmd = True
                    if not (a_seg.prog == "git" and a_seg.core_sig == ("git", "commit")):
                        had_non_commit_head_move = True
                    continue
                if (
                    a_seg.prog == "git"
                    and a_seg.core_sig == ("git", "archive")
                    and not _git_has_other_repo_flag(a_seg)
                    and _seg_at_repo_root(a_seg)
                ):
                    clean_ga = _strip_shell_redirects(a_seg.args)
                    ga_pos: list[str] = []
                    gi = 0
                    while gi < len(clean_ga):
                        ga = clean_ga[gi]
                        if ga in ("-o", "--output") and gi + 1 < len(clean_ga):
                            clause_archive_out = clean_ga[gi + 1]
                            gi += 2
                            continue
                        if ga.startswith("--output="):
                            clause_archive_out = ga.split("=", 1)[1]
                            gi += 1
                            continue
                        if ga in ("--format", "--prefix", "--remote", "--exec") and gi + 1 < len(
                            clean_ga
                        ):
                            gi += 2
                            continue
                        if not ga.startswith("-") and ga != "archive":
                            ga_pos.append(ga)
                        gi += 1
                    if ga_pos:
                        rev = ga_pos[0].strip("'\"")
                        if archive_relative_prior_re.fullmatch(rev):
                            clause_archive_rev = (rev, False)
                            if clause_archive_out:
                                archive_files[clause_archive_out] = (rev, False)
                        elif (
                            re.fullmatch(r"[0-9a-fA-F]{7,40}", rev)
                            and self._known_head_shas
                            and not _is_known_head_sha(rev)
                        ):
                            # Red-green test-overlay pattern (`ae6ec76f`): accepted ONLY when
                            # working-tree tests are explicitly overlaid onto a non-HEAD archive
                            # and HEAD was positively observed via repo-root `git rev-parse HEAD`!
                            clause_archive_rev = (rev, True)
                            if clause_archive_out:
                                archive_files[clause_archive_out] = (rev, True)
                elif a_seg.prog == "tar":
                    clean_t = _strip_shell_redirects(a_seg.args)
                    tar_c_dir: str | None = None
                    tar_f_file: str | None = None
                    is_extract = False
                    ti = 0
                    while ti < len(clean_t):
                        ta = clean_t[ti]
                        if ta in ("-C", "--directory") and ti + 1 < len(clean_t):
                            tar_c_dir = clean_t[ti + 1].strip("'\"")
                            ti += 2
                            continue
                        if ta.startswith("--directory="):
                            tar_c_dir = ta.split("=", 1)[1].strip("'\"")
                            ti += 1
                            continue
                        if ta in ("-f", "--file") and ti + 1 < len(clean_t):
                            tar_f_file = clean_t[ti + 1].strip("'\"")
                            ti += 2
                            continue
                        if ta.startswith("--file="):
                            tar_f_file = ta.split("=", 1)[1].strip("'\"")
                            ti += 1
                            continue
                        if ta == "--extract" or (
                            ta.startswith("-") and not ta.startswith("--") and "x" in ta[1:]
                        ):
                            is_extract = True
                            if (
                                ta.startswith("-")
                                and not ta.startswith("--")
                                and "f" in ta[1:]
                                and ti + 1 < len(clean_t)
                            ):
                                tar_f_file = clean_t[ti + 1].strip("'\"")
                                ti += 2
                                continue
                        ti += 1
                    if (
                        is_extract
                        and tar_c_dir
                        and tar_c_dir.startswith(("/tmp/", "/private/tmp/", "/var/tmp/", "$"))
                        and (
                            (a_cl.has_pipe and clause_archive_rev is not None)
                            or (tar_f_file is not None and tar_f_file in archive_files)
                        )
                    ):
                        needs_ov = (
                            clause_archive_rev[1]
                            if (a_cl.has_pipe and clause_archive_rev is not None)
                            else archive_files[tar_f_file][1]  # type: ignore[index]
                        )
                        latest_extract_by_dir[_norm_archive_var(tar_c_dir)] = (ai, a_si, needs_ov)

        _ARCHIVE_ALLOW_RO_PROGS = frozenset(
            {
                "cd",
                "pwd",
                "echo",
                "true",
                "ls",
                "cat",
                "head",
                "tail",
                "wc",
                "grep",
                "egrep",
                "fgrep",
                "stat",
                "test",
                "[",
                "[[",
                "which",
                "type",
                "dirname",
                "basename",
                "realpath",
                "readlink",
            }
        )

        def _split_archive_shell_words_with_off(
            text: str,
        ) -> tuple[list[tuple[int, str]], bool]:
            """Strictly O(N) quote- and `$(...)`-aware shell word splitter + balanced flag."""
            words: list[tuple[int, str]] = []
            buf: list[str] = []
            w_start = -1
            in_sq = False
            in_dq = False
            esc = False
            sub_depth = 0
            i_w = 0
            n_w = len(text)
            while i_w < n_w:
                ch = text[i_w]
                if esc:
                    buf.append(ch)
                    esc = False
                    i_w += 1
                    continue
                if ch == "\\" and not in_sq:
                    if w_start < 0:
                        w_start = i_w
                    buf.append(ch)
                    esc = True
                    i_w += 1
                    continue
                if ch == "'" and not in_dq:
                    if w_start < 0:
                        w_start = i_w
                    in_sq = not in_sq
                    buf.append(ch)
                    i_w += 1
                    continue
                if ch == '"' and not in_sq:
                    if w_start < 0:
                        w_start = i_w
                    in_dq = not in_dq
                    buf.append(ch)
                    i_w += 1
                    continue
                if not in_sq:
                    if ch == "$" and i_w + 1 < n_w and text[i_w + 1] == "(":
                        if w_start < 0:
                            w_start = i_w
                        sub_depth += 1
                        buf.append("$(")
                        i_w += 2
                        continue
                    if ch == ")" and sub_depth > 0:
                        sub_depth -= 1
                        buf.append(ch)
                        i_w += 1
                        continue
                # Split on unquoted separators including `(` and `)` outside `$(...)` (R11-NB2)
                if not in_sq and not in_dq and sub_depth == 0 and ch in " \t\r\n;|&()":
                    if buf:
                        words.append((w_start, "".join(buf)))
                        buf = []
                        w_start = -1
                    i_w += 1
                    continue
                if w_start < 0:
                    w_start = i_w
                buf.append(ch)
                i_w += 1
            if buf:
                words.append((w_start, "".join(buf)))
            is_balanced = not in_sq and not in_dq and sub_depth == 0
            return words, is_balanced

        def _split_archive_shell_words(text: str) -> tuple[list[str], bool]:
            ws, balanced = _split_archive_shell_words_with_off(text)
            return [w for _, w in ws], balanced

        def _path_inside_extract(val: str, ex_dir: str) -> bool:
            nv = _norm_archive_var(val.strip("'\""))
            if not nv or nv == ".":
                return True
            if nv == ".." or "/../" in nv or nv.endswith("/.."):
                return False
            if nv == ex_dir:
                return True
            if nv.startswith(ex_dir + "/"):
                rest = nv[len(ex_dir) + 1 :]
                return not ("$" in rest or "`" in rest)
            if nv.startswith(("/", "~", "..")):
                return False
            return not ("$" in nv or "`" in nv)

        def _token_escapes_extract(tok: str, ex_dir: str) -> bool:
            st = tok.strip("'\"")
            if not st:
                return False
            if (
                st.startswith(("/", "~", "..", "$", "`"))
                or "/../" in st
                or st.endswith("/..")
                or "$" in st
                or "`" in st
            ):
                return not _path_inside_extract(st, ex_dir)
            return False

        def _arg_escapes_extract(tok: str, ex_dir: str) -> bool:
            """Return True if a shell arg/flag/quoted value can reference paths outside `ex_dir`."""
            s = tok.strip("'\"")
            if not s:
                return False
            # Response file `@/repo/args.txt` (R11-NB2)
            if s.startswith("@") and len(s) > 1 and _token_escapes_extract(s[1:], ex_dir):
                return True
            # Brace expansion `{/repo/tests,x}` (R11-NB2)
            if "{" in s and "}" in s and not re.fullmatch(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}", s):
                for bpart in re.split(r"[{},]", s):
                    if bpart and _token_escapes_extract(bpart, ex_dir):
                        return True
            if "=" in s:
                _, rhs = s.split("=", 1)
                rhs_s = rhs.strip("'\"")
                for piece in rhs_s.split():
                    ps = piece.strip("'\"")
                    if (
                        ps.startswith("-")
                        and not ps.startswith("--")
                        and len(ps) > 2
                        and _token_escapes_extract(ps[2:], ex_dir)
                    ):
                        return True
                    for sub_p in re.split(r"[:,=]", ps):
                        if _token_escapes_extract(sub_p, ex_dir):
                            return True
                return False
            if s.startswith("-") and not s.startswith("--") and len(s) > 2:
                return _token_escapes_extract(s[2:], ex_dir)
            if " " in s or "\t" in s:
                return any(_arg_escapes_extract(piece, ex_dir) for piece in s.split())
            return _token_escapes_extract(s, ex_dir)

        _ENV_ASSIGN_WORD_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(\+?)=(.*)$", re.S)
        _SAFE_TMP_MKTEMP_RE = re.compile(
            r"^\$\(\s*mktemp(?:\s+-[a-zA-Z0-9]+|\s+(?:/tmp|/private/tmp|/var/tmp)/[A-Za-z0-9._-]+)*\s*\)$"
        )
        _ARCHIVE_SAFE_EXEC_BASES = frozenset(
            {
                "pytest",
                "py.test",
                "python",
                "python3",
                "py",
                "uv",
                "uvx",
                "npm",
                "npx",
                "yarn",
                "pnpm",
                "bun",
                "cargo",
                "go",
                "make",
                "jest",
                "vitest",
                "mocha",
                "ctest",
                "gradle",
                "mvn",
                "dotnet",
                "rspec",
                "phpunit",
                "mix",
                "node",
                "deno",
                "poetry",
                "pdm",
                "hatch",
                "tox",
                "nox",
                "env",
                "timeout",
                "time",
                "nice",
                "command",
                "builtin",
            }
        )

        def _skip_var_val_ok(val_s: str) -> bool:
            return bool(
                _SAFE_TMP_MKTEMP_RE.fullmatch(val_s)
                or (
                    val_s.startswith(("/tmp/", "/private/tmp/", "/var/tmp/"))
                    and "/../" not in val_s
                    and not val_s.endswith("/..")
                    and "$" not in val_s
                    and "`" not in val_s
                )
            )

        def _env_assign_ok(
            k_ev: str, raw_val: str, ex_dir: str, skip_var: str | None = None
        ) -> bool:
            if k_ev in ("PATH", "VIRTUAL_ENV", "HOME", "TMPDIR", "W", "P"):
                return True
            val_s = raw_val.strip("'\"")
            if skip_var is not None and k_ev == skip_var:
                return _skip_var_val_ok(val_s)
            if k_ev == "PYTHONPATH":
                return all(_path_inside_extract(part, ex_dir) for part in val_s.split(":") if part)
            return all(not _arg_escapes_extract(piece, ex_dir) for piece in val_s.split())

        def _env_paths_ok(text: str, ex_dir: str, skip_var: str | None = None) -> bool:
            """Verify env assignments (`PYTHONPATH=`, `PYTEST_ADDOPTS=`, etc.) stay in `ex_dir`."""
            words_ev, balanced_ev = _split_archive_shell_words(text)
            if not balanced_ev:
                return False
            for w_ev in words_ev:
                m_ev = _ENV_ASSIGN_WORD_RE.match(w_ev)
                if m_ev and not _env_assign_ok(m_ev.group(1), m_ev.group(3), ex_dir, skip_var):
                    return False
            return True

        # Lazy strictly O(N) caches across all archive test checks in this command (R11-B1/NB1)
        archive_env_indexed = False
        archive_cmd_balanced = True
        # Deduplicated path-bearing `(is_pythonpath, val_s) -> set[var_names]` so checking N
        # distinct extract dirs with N scalar or repeated env assigns stays strictly O(N)!
        path_env_val_to_vars: dict[tuple[bool, str], set[str]] = {}
        skip_var_vals: dict[str, set[str]] = {}
        last_var_assign_off: dict[str, int] = {}
        first_git_archive_off = -1
        env_ok_by_dir: dict[tuple[str, str | None], bool] = {}
        # `(ex_ci, ex_si, ex_dir)` -> `[checked_outer_ci, next_ci, next_si, first_bad, first_ov]`
        extract_scan_cache: dict[tuple[int, int, str], list[Any]] = {}

        def _ensure_archive_env_index() -> None:
            nonlocal archive_env_indexed, archive_cmd_balanced, first_git_archive_off
            if archive_env_indexed:
                return
            archive_env_indexed = True
            # R11-B1: Strip heredoc bodies and unquoted `#` comments before word-splitting!
            clean_arch, _ = _strip_heredocs(raw_cmd)
            clean_arch = _strip_shell_comments(clean_arch)
            first_git_archive_off = clean_arch.find("git archive")
            ws_arch, archive_cmd_balanced = _split_archive_shell_words_with_off(clean_arch)
            if not archive_cmd_balanced:
                return
            for w_off, w_e in ws_arch:
                m_e = _ENV_ASSIGN_WORD_RE.match(w_e)
                if m_e:
                    k_e = m_e.group(1)
                    raw_v = m_e.group(3)
                    last_var_assign_off[k_e] = w_off
                    if k_e in ("PATH", "VIRTUAL_ENV", "HOME", "TMPDIR", "W", "P"):
                        continue
                    val_s = raw_v.strip("'\"")
                    skip_var_vals.setdefault(k_e, set()).add(val_s)
                    is_pp = k_e == "PYTHONPATH"
                    # R12-NB1 / R13-B3: Strip inner quotes before checking if `val_s` could
                    # reference paths outside an extract dir (catches `--rootdir="/repo"`, etc.).
                    val_unq = val_s.replace("'", "").replace('"', "")
                    if (
                        any(tok in val_unq for tok in ("~", "..", "$", "`", "@", "{"))
                        or val_unq.startswith("/")
                        or bool(re.search(r"(?:^|[\s:=,]|-[a-zA-Z])/", val_unq))
                    ):
                        path_env_val_to_vars.setdefault((is_pp, val_s), set()).add(k_e)

        def _archive_extract_intact(
            ex_ci: int,
            ex_si: int,
            ex_dir: str,
            test_ci: int,
            test_si: int,
            test_seg: ParsedShellSegment,
            *,
            require_test_overlay: bool = False,
        ) -> bool:
            """Strict allowlist verifying `ex_dir` wasn't overlaid or redirected (N5/R3-R11)."""
            _ensure_archive_env_index()
            if not archive_cmd_balanced:
                return False
            var_name: str | None = None
            if ex_dir.startswith("$"):
                m_vn = re.match(r"^\$([A-Za-z_][A-Za-z0-9_]*)(?:/|$)", ex_dir)
                if m_vn:
                    var_name = m_vn.group(1)
            if var_name:
                last_off = last_var_assign_off.get(var_name, -1)
                if first_git_archive_off >= 0 and last_off > first_git_archive_off:
                    return False

            # Check `PYTHONPATH`, `PYTEST_ADDOPTS`, etc. (deduplicated O(N) across N dirs!)
            ekey = (ex_dir, var_name)
            env_ok = env_ok_by_dir.get(ekey)
            if env_ok is None:
                env_ok = True
                if var_name is not None and not all(
                    _skip_var_val_ok(vs) for vs in skip_var_vals.get(var_name, ())
                ):
                    env_ok = False
                if env_ok:
                    for (is_pp, val_s), k_set in path_env_val_to_vars.items():
                        if var_name is not None and k_set == {var_name}:
                            continue
                        if is_pp:
                            if not all(
                                _path_inside_extract(part, ex_dir)
                                for part in val_s.split(":")
                                if part
                            ):
                                env_ok = False
                                break
                        elif not all(
                            not _arg_escapes_extract(piece, ex_dir) for piece in val_s.split()
                        ):
                            env_ok = False
                            break
                env_ok_by_dir[ekey] = env_ok
            if not env_ok or not _env_paths_ok(test_seg.raw_segment, ex_dir, var_name):
                return False

            # Check executable + wrapper flags in `test_seg.raw_segment` (`uv run --project /repo`,
            # `/repo/scripts/run_tests.sh`, `env -C /repo pytest`, etc.) (R10-B1/R11-NB2)!
            raw_t_all, raw_t_bal = _split_archive_shell_words(test_seg.raw_segment)
            if not raw_t_bal:
                return False
            raw_t_words = _strip_shell_redirects(raw_t_all)
            wi_t = 0
            while wi_t < len(raw_t_words) and _ENV_ASSIGN_WORD_RE.match(raw_t_words[wi_t]):
                wi_t += 1
            if wi_t < len(raw_t_words):
                exec_w = raw_t_words[wi_t].strip("'\"")
                exec_base = posixpath.basename(exec_w).lower()
                is_known_exec = (
                    exec_w in ("$P", "${P}")
                    or exec_base in _ARCHIVE_SAFE_EXEC_BASES
                    or bool(re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", exec_base))
                    or _path_inside_extract(exec_w, ex_dir)
                )
                if not is_known_exec:
                    return False
                wi_t += 1
            for rw_t in raw_t_words[wi_t:]:
                m_rw = _ENV_ASSIGN_WORD_RE.match(rw_t)
                if m_rw:
                    if not _env_assign_ok(m_rw.group(1), m_rw.group(3), ex_dir, var_name):
                        return False
                elif _arg_escapes_extract(rw_t, ex_dir):
                    return False

            # Reject ANY test arg containing `/`, `~`, `..`, `$`, `` ` ``, `@`, `{` outside `ex_dir`
            t_clean = _strip_shell_redirects(test_seg.args)
            for ta_p in t_clean:
                if _arg_escapes_extract(ta_p, ex_dir):
                    return False
            t_pos, _, _, _ = _extract_runner_positional_and_filter(test_seg.prog, tuple(t_clean))
            for tp in t_pos:
                if tp in ("-m", "pytest", "py.test", "unittest"):
                    continue
                if not _path_inside_extract(tp, ex_dir):
                    return False

            # Incremental O(N) frontier scan of intervening clauses/segments (R10-NB1)
            test_pos = (test_ci, test_si)
            skey = (ex_ci, ex_si, ex_dir)
            st_ex = extract_scan_cache.get(skey)
            if st_ex is None:
                st_ex = [ex_ci - 1, ex_ci, ex_si + 1, None, None]
                extract_scan_cache[skey] = st_ex

            checked_outer_ci: int = st_ex[0]
            while checked_outer_ci < test_ci and st_ex[3] is None:
                checked_outer_ci += 1
                if clauses[checked_outer_ci].has_outer_redirect:
                    st_ex[3] = (checked_outer_ci, -1)
            st_ex[0] = checked_outer_ci

            if st_ex[3] is not None and st_ex[3] <= test_pos:
                return False

            cur_ci: int = st_ex[1]
            cur_si: int = st_ex[2]
            while (cur_ci, cur_si) < test_pos:
                if cur_ci >= len(clauses):
                    break
                mid_cl = clauses[cur_ci]
                if cur_si >= len(mid_cl.segments):
                    cur_ci += 1
                    cur_si = 0
                    continue
                mid_seg = mid_cl.segments[cur_si]
                seg_ok = False
                is_overlay = False
                if not mid_seg.has_outer_redirect and not _extract_raw_redirect_words(
                    mid_seg.raw_segment
                ):
                    if mid_seg.prog in _ARCHIVE_ALLOW_RO_PROGS:
                        seg_ok = True
                    elif mid_seg.prog == "export":
                        seg_ok = _env_paths_ok(mid_seg.raw_segment, ex_dir, var_name)
                    elif mid_seg.prog == "git" and mid_seg.core_sig[1] in _DELTA_GIT_READONLY_SUBS:
                        seg_ok = True
                    elif mid_seg.prog == "cp":
                        clean_cp = _strip_shell_redirects(mid_seg.args)
                        cp_pos: list[str] = []
                        cp_target_dir: str | None = None
                        ci_cp = 0
                        while ci_cp < len(clean_cp):
                            ca = clean_cp[ci_cp]
                            if ca in ("-t", "--target-directory") and ci_cp + 1 < len(clean_cp):
                                cp_target_dir = clean_cp[ci_cp + 1]
                                ci_cp += 2
                                continue
                            if ca.startswith("--target-directory="):
                                cp_target_dir = ca.split("=", 1)[1]
                                ci_cp += 1
                                continue
                            if not ca.startswith("-"):
                                cp_pos.append(ca)
                            ci_cp += 1
                        srcs_m = cp_pos if cp_target_dir is not None else cp_pos[:-1]
                        dst_m = (
                            cp_target_dir
                            if cp_target_dir is not None
                            else (cp_pos[-1] if len(cp_pos) >= 2 else None)
                        )
                        dst_ok = False
                        if dst_m is not None and _path_inside_extract(dst_m, ex_dir):
                            d_norm = _norm_archive_var(dst_m.strip("'\""))
                            d_rel = (
                                d_norm[len(ex_dir) + 1 :]
                                if d_norm.startswith(ex_dir + "/")
                                else ("" if d_norm in (ex_dir, ".") else d_norm)
                            )
                            d_low = d_rel.lower().strip("/")
                            d_base = posixpath.basename(d_low)
                            # Allow copying ONLY into test dirs or test files inside `ex_dir`
                            # (rejects `cp tests/conftest.py /tmp/c/src/m.py`, R11-NB2)!
                            dst_ok = bool(
                                d_low.startswith(("tests/", "test/"))
                                or d_low in ("tests", "test")
                                or d_base.startswith("test_")
                                or d_base.endswith(("_test.py", ".test.ts", ".test.js"))
                            )
                        if srcs_m and dst_ok:
                            all_tests_cp = True
                            for src_m in srcs_m:
                                s_raw = src_m.strip("'\"")
                                if any(ch in s_raw for ch in ("$", "*", "?", "[", "`")):
                                    all_tests_cp = False
                                    break
                                s_low = s_raw.lower()
                                base_m = posixpath.basename(s_low.rstrip("/"))
                                if not (
                                    s_low.startswith(("tests/", "test/"))
                                    or base_m.startswith("test_")
                                    or base_m.endswith(("_test.py", ".test.ts", ".test.js"))
                                ):
                                    all_tests_cp = False
                                    break
                            if all_tests_cp:
                                seg_ok = True
                                is_overlay = True
                if not seg_ok:
                    st_ex[1] = cur_ci
                    st_ex[2] = cur_si
                    st_ex[3] = (cur_ci, cur_si)
                    return False
                if is_overlay and st_ex[4] is None:
                    st_ex[4] = (cur_ci, cur_si)
                cur_si += 1
            st_ex[1] = cur_ci
            st_ex[2] = cur_si
            first_overlay = st_ex[4]
            return (not require_test_overlay) or (
                first_overlay is not None and first_overlay < test_pos
            )

        ruff_check_seg_count = sum(
            1
            for s in all_segs
            if "lint" in s.categories and s.prog == "ruff" and (not s.args or s.args[0] == "check")
        )
        is_sole_ruff_cmd = ruff_check_seg_count == 1 and all(
            s.prog in ("cd", "ruff") for s in all_segs
        )
        clean_lint_out_cached: str | None = None

        _ECHO_SPOOF_SUMMARY_RE = re.compile(
            r"all\s+checks\s+passed|no\s+(?:errors?|issues?)|0\s+errors?|\bclean\b",
            re.I,
        )
        _MASKED_SUMMARY_ALLOW_PROGS = frozenset(
            {
                "cd",
                "pwd",
                "export",
                "unset",
                "true",
                "wait",
                "for",
                "mkdir",
                "rm",
                "cp",
                "mv",
                "ls",
                "stat",
                "wc",
                "diff",
                "tee",
            }
        )
        # Collect files written by non-lint redirected segments inside THIS call so reading
        # those local scratch logs (`d.*`, `fx1`, `fx2`, `hk.$r` in Bash#11) stays allowed!
        same_cmd_written_bases: set[str] = set()
        for w_seg in all_segs:
            if "lint" in w_seg.categories:
                continue
            for rw in _extract_raw_redirect_words(w_seg.raw_segment):
                # Strip `${...}` before basename so `${f//\//_}` doesn't split on internal `/`!
                rw_clean = re.sub(r"\$\{[^}]*\}", "", rw).rstrip("/")
                wb = posixpath.basename(rw_clean)
                if wb:
                    same_cmd_written_bases.add(wb)
                    if "." in wb:
                        same_cmd_written_bases.add(wb.split(".", 1)[0] + ".")

        def _is_same_cmd_log_reader(r_cl: ParsedShellClause, r_seg: ParsedShellSegment) -> bool:
            """Allow `cat`/`head`/`tail` ONLY on files written in this call or `.jsonl | sed`."""
            r_args = [a for a in _strip_shell_redirects(r_seg.args) if not a.startswith("-")]
            if not r_args:
                return False
            # Skip numeric flag values like `head -c 500 file` / `head -n 5 file`
            if r_seg.prog in ("head", "tail") and len(r_args) >= 2 and r_args[0].isdigit():
                r_args = r_args[1:]
            if (
                r_seg.prog == "cat"
                and r_cl.has_pipe
                and all(a.lower().endswith(".jsonl") for a in r_args)
                and any(ds.prog == "sed" and "-n" in ds.args for ds in r_cl.segments)
            ):
                return True
            for ra in r_args:
                rb = posixpath.basename(ra.rstrip("/"))
                if rb in same_cmd_written_bases:
                    continue
                if "." in rb and (rb.split(".", 1)[0] + ".") in same_cmd_written_bases:
                    continue
                return False
            return True

        def _masked_ruff_summary_attributable(
            cl: ParsedShellClause, s_idx: int, s: ParsedShellSegment
        ) -> bool:
            """Strict allowlist: accept `All checks passed!` ONLY when provably from `s` (R5-B3)."""
            if ruff_check_seg_count != 1:
                return False
            if _has_stdout_redirect(s.raw_segment):
                return False
            if any(
                a in ("-q", "--quiet", "-s", "--silent")
                or (
                    a.lower().startswith("--output-format=")
                    and a.split("=", 1)[1].lower() not in ("concise", "full")
                )
                for a in s.args
            ):
                return False
            for ai_f, af in enumerate(s.args):
                if (
                    af.lower() == "--output-format"
                    and ai_f + 1 < len(s.args)
                    and s.args[ai_f + 1].lower() not in ("concise", "full")
                ):
                    return False
            # If piped, allow ONLY non-zero line-based `head`/`tail`/`tee` (no `-c`, `+N`, `0`)
            if cl.has_pipe:
                for down in cl.segments[s_idx + 1 :]:
                    if down.prog not in ("head", "tail", "tee"):
                        return False
                    if down.prog in ("head", "tail"):
                        d_args = _strip_shell_redirects(down.args)
                        for di, da in enumerate(d_args):
                            if (
                                da in ("-0", "-n0", "--lines=0", "-c", "--bytes")
                                or da.startswith(("-c", "--bytes=", "+", "-n+", "--lines=+"))
                                or (
                                    da in ("-n", "--lines")
                                    and di + 1 < len(d_args)
                                    and (d_args[di + 1] == "0" or d_args[di + 1].startswith("+"))
                                )
                            ):
                                return False
            # Strict allowlist over EVERY other unredirected, non-substitution segment!
            for o_cl in clauses:
                for o_idx, other in enumerate(o_cl.segments):
                    if other is s or other.from_substitution:
                        continue
                    if _has_stdout_redirect(other.raw_segment):
                        continue
                    # Downstream pipe consumers of `s`, `ruff format`, `diff`, or safe `cat`
                    if o_cl.has_pipe and o_idx > 0 and other.prog in ("head", "tail", "tee", "sed"):
                        if other.prog == "sed" and "-n" not in other.args:
                            return False
                        continue
                    if other.prog in _MASKED_SUMMARY_ALLOW_PROGS:
                        continue
                    if other.prog in ("echo", "printf"):
                        if _ECHO_SPOOF_SUMMARY_RE.search(other.raw_segment):
                            return False
                        # Strictly O(N) quote- and paren-depth-aware scan rejecting unclosed `$(`,
                        # backticks, arbitrary commands, and `;`/`&`/`|`/`\n` (R8-B2/R9-NB3)!
                        if "`" in other.raw_segment:
                            return False
                        raw_e = other.raw_segment
                        pos_e = 0
                        n_e = len(raw_e)
                        while pos_e < n_e:
                            s_idx_e = raw_e.find("$(", pos_e)
                            if s_idx_e == -1:
                                break
                            j_e = s_idx_e + 2
                            depth_e = 1
                            in_sq_e = False
                            in_dq_e = False
                            esc_e = False
                            while j_e < n_e and depth_e > 0:
                                ce = raw_e[j_e]
                                if esc_e:
                                    esc_e = False
                                elif ce == "\\" and not in_sq_e:
                                    esc_e = True
                                elif ce == "'" and not in_dq_e:
                                    in_sq_e = not in_sq_e
                                elif ce == '"' and not in_sq_e:
                                    in_dq_e = not in_dq_e
                                elif not in_sq_e and not in_dq_e:
                                    if ce == "(":
                                        depth_e += 1
                                    elif ce == ")":
                                        depth_e -= 1
                                j_e += 1
                            if depth_e != 0:
                                return False
                            body_sub = raw_e[s_idx_e + 2 : j_e - 1].strip()
                            if not re.match(
                                r"^(?:grep\s+-c|wc\s+-l|dirname|basename)\b", body_sub
                            ) or any(
                                op in body_sub for op in (";", "&", "|", "\n", "\r", "`", "$(")
                            ):
                                return False
                            pos_e = j_e
                        continue
                    if other.core_sig == ("ruff", "format"):
                        continue
                    if other.prog == "git" and other.core_sig[1] in (
                        "status",
                        "rev-parse",
                        "diff",
                    ):
                        continue
                    if other.prog in ("cat", "head", "tail") and _is_same_cmd_log_reader(
                        o_cl, other
                    ):
                        continue
                    # Fail closed on ALL other unredirected programs (`make`, `ty`, `just`, `nox`,
                    # `tox`, `hatch`, `turbo`, `bash`, external `cat`/`tail`, etc.)!
                    return False
            return True

        # Pre-check whether this command's output is a no-op `git push` ('Everything up-to-date')
        cmd_is_noop_push_out = (
            status == "succeeded"
            and not cmd.truncated
            and bool(_GIT_PUSH_UP_TO_DATE_RE.search(combined_out))
            and not bool(_GIT_PUSH_REF_UPDATE_RE.search(combined_out))
        )
        noop_push_repos_by_pos: dict[str, tuple[int, int]] = {}
        if cmd_is_noop_push_out:
            for p_ci, p_cl in enumerate(clauses):
                if p_cl.has_pipe:
                    continue
                for p_si, p_seg in enumerate(p_cl.segments):
                    if (
                        "git_push" in p_seg.categories
                        and not p_seg.from_substitution
                        and not p_seg.from_remote_shell
                    ):
                        rk = _git_repo_key(
                            p_seg,
                            cmd.cwd,
                            eff_default_cwd,
                            self.base_dirs,
                            event_index=cmd.event_index,
                            cmd_has_external_cwd=cmd_has_external_cwd,
                        )
                        noop_push_repos_by_pos[rk] = (p_ci, p_si)

        # Record per-category execution with accurate per-segment status (B4, R3-B1, R4-B1/B2)
        cat_best: dict[tuple[str, str, frozenset[str], str, bool], _ActionExecution] = {}
        for clause_idx, clause in enumerate(clauses):
            has_truncating_pipe = clause.has_pipe and any(
                s.prog in ("head", "tail", "sed", "awk", "grep", "egrep", "fgrep", "rg", "cut")
                for s in clause.segments
            )
            clause_exit_masked = clause.has_pipe or clause.has_or_chain or not clause.is_last_clause
            for seg_idx, seg in enumerate(clause.segments):
                exit_code_could_be_masked = clause_exit_masked or seg.inner_exit_masked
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
                    tkey, scope, tset, is_filt, fexpr, cwd_sub, excl = (
                        _segment_target_key_and_scope(
                            seg, cat, self.base_dirs, default_cwd=eff_default_cwd
                        )
                    )
                    failed_items: frozenset[str] = frozenset()
                    if seg_st == "failed":
                        if cat == "test_run":
                            failed_items = frozenset(
                                _PYTEST_FAILED_NODEID_RE.findall(combined_out)[:30]
                            )
                        elif cat == "build":
                            raw_err_files = _TYPECHECK_ERR_FILE_RE.findall(combined_out)[:30]
                            norm_err_files = {
                                normalize_path(
                                    _resolve_seg_path(p_err, cwd_sub), base_dirs=self.base_dirs
                                )
                                for p_err in raw_err_files
                            }
                            m_cnt = _MYPY_ERR_FILES_COUNT_RE.search(combined_out)
                            # Truncated output (`Found 12 errors in 5 files` with 1 shown) -> skip!
                            if not m_cnt or len(norm_err_files) >= int(m_cnt.group(1)):
                                failed_items = frozenset(norm_err_files)
                        elif (
                            cat == "lint"
                            and tkey == "ruff:check"
                            and is_sole_ruff_cmd
                            and not cmd.truncated
                            and not has_truncating_pipe
                        ):
                            failed_items = _extract_ruff_failed_files(
                                combined_out, cwd_sub, self.base_dirs, seg_args=seg.args
                            )
                    lint_rule_flags: frozenset[str] = frozenset()
                    lint_config_flags: tuple[str, ...] = ()
                    lint_disqualifying = False
                    lint_proven_clean = False
                    if cat == "lint":
                        lint_rule_flags, lint_config_flags, lint_disqualifying = (
                            _extract_lint_option_signature(seg, raw_cmd=raw_cmd)
                        )
                        eff_cwd_unknown_seg = seg.cwd_unknown or (
                            (eff_default_cwd_unknown or cmd_has_external_cwd)
                            and not (seg.active_subdir and seg.active_subdir.startswith("/"))
                        )
                        has_relative_or_empty_target = (not tset) or any(
                            not t.startswith("/") for t in tset
                        )
                        is_clean_eligible = not (
                            clause.is_background
                            or seg.from_background
                            or seg.is_negated
                            or seg.from_substitution
                            or seg.from_remote_shell
                            or (eff_cwd_unknown_seg and has_relative_or_empty_target)
                        )
                        if seg_st == "succeeded" and is_clean_eligible:
                            if clean_lint_out_cached is None:
                                clean_lint_out_cached = _strip_unified_diff_hunks(combined_out)
                            has_lint_bad_out = bool(
                                _LINT_FAILURE_OUTPUT_RE.search(clean_lint_out_cached)
                                or _RUFF_CONCISE_ERR_RE.search(clean_lint_out_cached)
                                or _RUFF_FULL_ERR_RE.search(clean_lint_out_cached)
                                or _RUFF_FIXABLE_LINE_RE.search(clean_lint_out_cached)
                                or _RUFF_BARE_RULE_HEADER_RE.search(clean_lint_out_cached)
                                or _LINT_NO_FILES_RE.search(clean_lint_out_cached)
                            )
                            if not has_lint_bad_out and (
                                not exit_code_could_be_masked
                                or (
                                    tkey == "ruff:check"
                                    and _masked_ruff_summary_attributable(clause, seg_idx, seg)
                                    and _LINT_RESOLVED_SUMMARY_RE.search(clean_lint_out_cached)
                                )
                            ):
                                lint_proven_clean = True
                    is_archive_mut = False
                    if (
                        cat == "test_run"
                        and seg_st == "failed"
                        and latest_extract_by_dir
                        and not seg.cwd_in_compound
                    ):
                        seg_sub = _norm_archive_var(seg.active_subdir or "")
                        if seg_sub:
                            matched_ex = latest_extract_by_dir.get(seg_sub)
                            matched_dir = seg_sub
                            if matched_ex is None:
                                for ex_d, ex_info in latest_extract_by_dir.items():
                                    if seg_sub.startswith(ex_d + "/"):
                                        matched_ex = ex_info
                                        matched_dir = ex_d
                                        break
                            if (
                                matched_ex is not None
                                and (matched_ex[0], matched_ex[1]) < (clause_idx, seg_idx)
                                and _archive_extract_intact(
                                    matched_ex[0],
                                    matched_ex[1],
                                    matched_dir,
                                    clause_idx,
                                    seg_idx,
                                    seg,
                                    require_test_overlay=matched_ex[2],
                                )
                            ):
                                is_archive_mut = True
                    is_mut_chk = clause.has_git_stash_mutation or is_archive_mut
                    git_repo_key = ""
                    is_noop_push = False
                    is_nothing_to_commit = False
                    noop_push_masked_commit_fail = False
                    if cat in ("git_commit", "git_push"):
                        git_repo_key = _git_repo_key(
                            seg,
                            cmd.cwd,
                            eff_default_cwd,
                            self.base_dirs,
                            event_index=cmd.event_index,
                            cmd_has_external_cwd=cmd_has_external_cwd,
                        )
                    if cat == "git_push":
                        is_noop_push = (
                            seg_st == "succeeded"
                            and cmd_is_noop_push_out
                            and not clause.has_pipe
                            and not seg.from_substitution
                            and not seg.from_remote_shell
                        )
                    elif cat == "git_commit":
                        is_nothing_to_commit = seg_st == "failed" and bool(
                            _GIT_NOTHING_TO_COMMIT_RE.search(combined_out)
                        )
                        if (
                            seg_st == "succeeded"
                            and cmd_is_noop_push_out
                            and noop_push_repos_by_pos.get(git_repo_key, (-1, -1))
                            > (clause_idx, seg_idx)
                            and _is_unconditional_masked_git_commit(clause, seg_idx, seg)
                            and not _GIT_COMMIT_CREATED_RE.search(combined_out)
                            and not _GIT_NOTHING_TO_COMMIT_RE.search(combined_out)
                        ):
                            seg_st = "failed"
                            noop_push_masked_commit_fail = True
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
                        excluded=excl,
                        is_mutation_check=is_mut_chk,
                        is_invocation_error=is_inv_err,
                        is_exploratory_missing=is_exploratory_missing,
                        is_make_dep_error=is_make_dep_error,
                        is_collection_error=is_coll_err,
                        failed_items=failed_items,
                        clause_index=clause_idx,
                        seg_index=seg_idx,
                        lint_rule_flags=lint_rule_flags,
                        lint_config_flags=lint_config_flags,
                        lint_disqualifying=lint_disqualifying,
                        lint_proven_clean=lint_proven_clean,
                        git_repo_key=git_repo_key,
                        is_noop_push=is_noop_push,
                        is_nothing_to_commit=is_nothing_to_commit,
                        noop_push_masked_commit_fail=noop_push_masked_commit_fail,
                    )
                    if cat in ("git_commit", "git_push"):
                        self._record(cat, ex)
                        continue
                    # R7-B1: Include `is_mut_chk` in `bkey` so an archive/stash failure never
                    # overwrites a real working-tree failure in the same Bash call!
                    bkey = (cat, tkey, tset, fexpr, is_mut_chk)
                    prev = cat_best.get(bkey)
                    if prev is None or seg_st == "failed" or prev.status == "indeterminate":
                        cat_best[bkey] = ex

        for (cat, _, _, _, _), ex in cat_best.items():
            self._record(cat, ex)

        # R7-B2 / R8-B1: Track repo-root HEAD SHA ONLY from `git rev-parse HEAD` (or a sole
        # unpiped repo-root `git commit` printing `[branch sha]`); NEVER learn HEAD from
        # `log`/`show`/`push`. Any HEAD-moving command clears `_known_head_shas` regardless of
        # exit status!
        if had_non_commit_head_move:
            self._known_head_shas.clear()
        elif had_head_move_in_cmd:
            self._known_head_shas.clear()
            if (
                status == "succeeded"
                and combined_out
                and len(clauses) == 1
                and len(all_segs) == 1
                and not clauses[0].has_pipe
            ):
                gseg = all_segs[0]
                if (
                    gseg.prog == "git"
                    and gseg.core_sig == ("git", "commit")
                    and not _git_has_other_repo_flag(gseg)
                    and _seg_at_repo_root(gseg)
                    and not any(
                        a in ("-q", "--quiet")
                        or (
                            a.startswith("-")
                            and not a.startswith("--")
                            and "q" in a[1:]
                            and not a.startswith(("-m", "-F", "-C", "-c", "-t", "-u", "-S"))
                        )
                        for a in gseg.args
                    )
                ):
                    # R9-B1 / R10-NB2: Strictly O(N) non-overlapping `[^\[\]\n]*` pattern; require
                    # unique bracketed SHA anywhere AND anchored at line start (no `-q` / hooks)!
                    all_shas = re.findall(r"\[[^\[\]\n]*[ \t]([0-9a-fA-F]{7,40})\]", combined_out)
                    anchored_shas = re.findall(
                        r"(?m)^\[[^\[\]\n]*[ \t]([0-9a-fA-F]{7,40})\]", combined_out
                    )
                    if len(all_shas) == 1 and len(anchored_shas) == 1 and all_shas == anchored_shas:
                        self._known_head_shas = {anchored_shas[0].lower()}
        elif status == "succeeded" and combined_out:
            for gseg in all_segs:
                if (
                    gseg.prog != "git"
                    or _git_has_other_repo_flag(gseg)
                    or not _seg_at_repo_root(gseg)
                ):
                    continue
                sub = gseg.core_sig[1] if gseg.core_sig else ""
                if sub == "rev-parse":
                    clean_ga = _strip_shell_redirects(gseg.args)
                    rp_args = [a for a in clean_ga if not a.startswith("-") and a != "rev-parse"]
                    if rp_args in (["HEAD"], ["@"]):
                        is_sole_unpiped = (
                            len(clauses) == 1 and len(all_segs) == 1 and not clauses[0].has_pipe
                        )
                        if is_sole_unpiped:
                            for line in combined_out.splitlines():
                                ls = line.strip()
                                if re.fullmatch(r"[0-9a-fA-F]{7,40}", ls):
                                    self._known_head_shas.add(ls.lower())
                                    break
                        else:
                            sha_lines = [
                                ls
                                for line in combined_out.splitlines()
                                if re.fullmatch(r"[0-9a-f]{40}", (ls := line.strip()))
                            ]
                            if len(sha_lines) == 1 and not any(
                                o is not gseg
                                and o.prog == "git"
                                and (o.core_sig[1] if o.core_sig else "")
                                in ("rev-parse", "log", "show")
                                for o in all_segs
                            ):
                                self._known_head_shas.add(sha_lines[0])

        # Update persisted cwd AFTER indexing this command (handles compound `cd X && ...`, R7-B2)
        self._update_persisted_cwd(
            raw_cmd, clauses, status, combined_out, is_sidechain=cmd.is_sidechain
        )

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
            if edit.operation != "bash_modify" and edit.event_index not in seen_cmd_indices:
                self.tracked_file_edits.append(
                    (edit.event_index, edit.file_path or None, _is_file_edit_create(edit))
                )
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

            if isinstance(ev, CommandEvent):
                if ev.event_index not in seen_cmd_indices:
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
                    if ev.operation != "bash_modify" and ev.event_index not in seen_cmd_indices:
                        self.tracked_file_edits.append(
                            (ev.event_index, ev.file_path or None, _is_file_edit_create(ev))
                        )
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

            if isinstance(ev, FileReadEvent):
                if ev.file_path and ev.has_result and not ev.is_error:
                    norm_r = _canonical_scope_path(
                        normalize_path(ev.file_path, base_dirs=self.base_dirs), self.base_dirs
                    ).lower()
                    prev_r = self._file_read_first_ev.get(norm_r)
                    if prev_r is None or ev.event_index < prev_r:
                        self._file_read_first_ev[norm_r] = ev.event_index
                continue

            if isinstance(ev, SearchEvent):
                continue

            low_name = ev.tool_name.strip().lower()
            leaf_snake, _, _ = _split_tool_tokens(ev.tool_name)

            # Read-verified PR / CI MCP tools & WebFetch on GitHub Actions runs (R10-B2)
            if ev.has_result and not ev.is_error and ev.raw_output:
                if "pull_request" in leaf_snake and (
                    "read" in leaf_snake or "check" in leaf_snake or "get" in leaf_snake
                ):
                    mcp_method = (
                        str(ev.raw_input.get("method") or "").lower()
                        if isinstance(ev.raw_input, dict)
                        else ""
                    )
                    non_ci_methods = {
                        "get_diff",
                        "get_files",
                        "get_comments",
                        "get_reviews",
                        "get_review_comments",
                        "list",
                    }
                    if (
                        mcp_method not in non_ci_methods
                        and not any(
                            w in leaf_snake for w in ("diff", "comments", "reviews", "list_pull")
                        )
                        and not leaf_snake.endswith("_files")
                    ):
                        mcp_res = _classify_ci_output(ev.raw_output, mode="mcp_json")
                        if mcp_res == "fail":
                            self._record_verified_state_fail("ci_checks", ev.event_index)
                        elif mcp_res == "pending":
                            self._record_verified_state_fail("ci_checks_pending", ev.event_index)
                        elif mcp_res == "ok":
                            self._record_verified_state("test_run_ci", ev.event_index)
                elif (
                    low_name == "webfetch"
                    and isinstance(ev.raw_input, dict)
                    and "/actions/runs/" in str(ev.raw_input.get("url") or "")
                ):
                    # R13-B4 / R14-I1 / R15: Clause-scoped WebFetch prose classifier + header scan
                    # + generic fallback. Masks quoted names/commits so `"Notify on failure"` or
                    # ``Commit: `fix: handle run failed` `` never false-triggers while keeping
                    # ``The `Integration Tests` job failed.`` -> `The QUOTED job failed.` caught!
                    wf_res = "none"
                    hdr_statuses: list[str] = []
                    for m_wf_st in re.finditer(
                        r"(?:^(?:[-*]\s+)?|\.\s+)(?:\*\*)?(?:overall\s+)?"
                        r"(?:status|conclusion|result|overall)"
                        r"(?:\*\*)?\s*:\s*(?:\*\*)?\s*(?:[^\w\s]\s*)?([^\n.]{1,40})",
                        ev.raw_output,
                        re.I | re.M,
                    ):
                        val_s = m_wf_st.group(1).strip(".*` ")
                        if re.match(r"^in\s+progress\b", val_s, re.I):
                            hdr_statuses.append("pending")
                        elif re.match(r"^timed\s+out\b", val_s, re.I):
                            hdr_statuses.append("fail")
                        else:
                            first_w = val_s.split()[0].strip(".*`,;:") if val_s.split() else ""
                            r_h = _classify_ci_scalar(first_w)
                            if r_h != "none":
                                hdr_statuses.append(r_h)
                    if "fail" in hdr_statuses:
                        wf_res = "fail"
                    elif "pending" in hdr_statuses:
                        wf_res = "pending"
                    elif "ok" in hdr_statuses:
                        wf_res = "ok"

                    if wf_res == "none":
                        # R16-B3 / R17-B4: Mask real quoted spans (not contractions like `Here's`),
                        # unwrapping quoted statuses ONLY after status/conclusion/result/marked/as
                        # (so `The commit title is "failure"` stays masked!).
                        wf_sample = ev.raw_output[:20000]
                        wf_clean_tbl = _preprocess_wf_tables(wf_sample)

                        def _mask_wf_quote(m_q: re.Match[str], _sample: str = wf_clean_tbl) -> str:
                            inner = m_q.group(0)[1:-1].strip()
                            if _classify_ci_scalar(inner) != "none" or re.fullmatch(
                                r"timed\s+out|in\s+progress", inner, re.I
                            ):
                                pre_q = _sample[max(0, m_q.start() - 32) : m_q.start()]
                                # R18-B5: Mask quoted status ONLY when `title`/`commit`/`named`/
                                # `called`/`message` directly precedes the quote (never masks
                                # ``The run for commit abc1234 concluded with `failure`.``!).
                                if not re.search(
                                    r"\b(?:title|commit|named|called|message)"
                                    r"(?:\s+(?:is|was|:)|:)?\s*$",
                                    pre_q,
                                    re.I,
                                ):
                                    return inner
                            return "QUOTED"

                        masked_wf = re.sub(
                            r"`[^`\n]{1,120}`|\"[^\"\n]{1,120}\"|(?<!\w)'[^'\n]{1,120}'(?!\w)",
                            _mask_wf_quote,
                            wf_clean_tbl,
                        )
                        # R21 / R22: Resolve `failed/was cancelled and/but (then) re-run
                        # successfully` before splitting clauses on `and`/`but`
                        masked_wf = re.sub(
                            r"\b(?:(?:was|were)\s+cancell?ed|failed)\s+(?:and|but)\s+"
                            r"(?:then\s+)?(?:(?:was|were)\s+)?re-?run\s+successfully\b",
                            "completed successfully",
                            masked_wf,
                            flags=re.I,
                        )
                        wf_clauses = [
                            c.strip()
                            for c in re.split(
                                r"[.;\n]+|\b(?:but|whereas)\b|"
                                r"\band\b(?!\s+(?:fail(?:ed|ing)?|was\s+cancell?ed|cancell?ed|"
                                r"timed\s+out)\b)",
                                masked_wf,
                            )
                            if c.strip() and len(c.strip()) <= 2000
                        ]
                        wf_has_fail = False
                        wf_has_pend = False
                        wf_has_ok = False
                        wf_has_no_fail = False
                        max_ok_attempt = max(
                            (
                                int(m_att.group(1))
                                for m_att in re.finditer(
                                    r"\battempt\s+(\d+)\s+(?:succeeded|passed)\b",
                                    masked_wf,
                                    re.I,
                                )
                            ),
                            default=0,
                        )
                        _wf_job_word = (
                            r"(?!(?:no|none|neither|zero|if|any|other|when|whenever|where|"
                            r"which|that|whether|what|several|many|few|most|"
                            r"the|a|an|of)\b)[\w-]{1,40}"
                        )
                        _wf_fail_verb = (
                            r"(?:failed|(?:were|was|are|is|has|have)\s+"
                            r"(?:marked\s+(?:as\s+)?failed|cancell?ed|timed\s+out)|"
                            r"cancell?ed|timed\s+out)"
                            r"(?:\s+or\s+(?:cancell?ed|timed\s+out|failed))?"
                        )
                        _wf_no_filler = (
                            r"(?:(?!(?:because|since|as|after|when|while|before|until|"
                            r"if|where|that|so|although|though|once)\b)[\w-]+\s+){0,3}"
                        )
                        _wf_no_fail_re = re.compile(
                            rf"\b(?:no\s+{_wf_no_filler}"
                            rf"(?:jobs?|runs?|errors?|failures?|build|checks?|tests?)\s+"
                            rf"{_wf_fail_verb}|"
                            rf"not\s+a\s+single\s+(?:[\w-]+\s+)?(?:job|run|check|test)\s+"
                            rf"{_wf_fail_verb}|"
                            rf"neither\s+[^,.;]{{1,40}}\s+nor\s+[^,.;]{{1,40}}\s+"
                            rf"(?:jobs?|checks?|tests?|runs?)\s+{_wf_fail_verb}|"
                            rf"neither\s+(?:[\w-]+\s+)?(?:job|check|run)\s+{_wf_fail_verb}|"
                            rf"none\s+of\s+the\s+(?:[\w-]+\s+){{0,2}}"
                            rf"(?:jobs?|checks?|tests?|runs?)\s+{_wf_fail_verb}|"
                            r"without\s+any\s+(?:[\w-]+\s+){0,2}jobs?\s+failing|"
                            r"did\s+not\s+fail|"
                            rf"(?:0|zero)\s+(?:(?:[\w-]+\s+){{0,2}}"
                            rf"(?:jobs?|checks?|tests?|runs?)\s+)?{_wf_fail_verb}|"
                            r"job\s+was\s+skipped)\b",
                            re.I,
                        )
                        for wcl in wf_clauses:
                            wcl_eff = re.sub(
                                r"(?:after\s+|its\s+|the\s+)?(?:previous(?:\s+workflow)?\s+run|"
                                r"attempt\s+1|first\s+attempt)(?:['’]s\s+[^,]{1,40})?\s+"
                                r"(?:had\s+)?(?:failed|was\s+cancell?ed)",
                                "HIST_RUN",
                                wcl,
                                flags=re.I,
                            )
                            # R21-B3 / R22-B2 / R23-N2 / R24-B1: Exclude GitHub Actions UI re-run
                            # menu wording (ALWAYS when followed by `button|option|action|menu|
                            # link|dropdown`, otherwise skip when `re-run` is a noun like
                            # `The/Our/A/Its/The first re-run failed 2 jobs.`).
                            wcl_eff = re.sub(
                                r"(\b(?:the|a|an|this|that|our|its|my|their|your|another|"
                                r"first|second|third|latest|final|last|workflow)\s+)?"
                                r"\b(?:re-?run\s+(?:all\s+)?"
                                r"(?:failed(?:\s+or\s+cancell?ed)?|cancell?ed)"
                                r"(?:\s+[\w-]+)?\s+(?:jobs?|steps?|tests?|checks?)|"
                                r"re-?run\s+all\s+(?:jobs?|steps?|tests?|checks?)|"
                                r"(?:[\w-]+\s+)?failed\s+jobs?\s+(?:were|have\s+been)\s+re-?run)\b"
                                r"(\s+(?:buttons?|options?|actions?|menus?|links?|dropdowns?|"
                                r"controls?|items?|ui|features?)\b)?",
                                lambda m_rr: (
                                    "RERUN_MENU"
                                    if (m_rr.group(2) or not m_rr.group(1))
                                    else m_rr.group(0)
                                ),
                                wcl_eff,
                                flags=re.I,
                            )
                            is_hist = bool(
                                re.search(
                                    r"\b(?:earlier|previously|"
                                    r"before\s+(?:the\s+)?(?:fix|retry|re-?run))\b",
                                    wcl_eff,
                                    re.I,
                                )
                            ) or (
                                bool(
                                    re.search(r"\b(?:attempt\s+1|first\s+attempt)\b", wcl_eff, re.I)
                                )
                                and not re.search(r"\battempt\s+[2-9]\d*\b", wcl_eff, re.I)
                            )
                            # R22-B1: Replace negated verb spans with `NOFAIL` instead of skipping
                            # the whole clause (so `2 failed, 0 cancelled, 5 passed` still flags!).
                            # Keep whole-clause skip ONLY for `no evidence/indication/sign that`.
                            is_no_evidence = bool(
                                re.search(
                                    r"\bno\s+(?:evidence|indication|sign)\s+that\b", wcl_eff, re.I
                                )
                            )
                            wcl_eff, n_no_fail = _wf_no_fail_re.subn("NOFAIL", wcl_eff)
                            if n_no_fail > 0 or is_no_evidence:
                                wf_has_no_fail = True
                            if max_ok_attempt > 1 and not is_hist:
                                m_att_f = re.search(
                                    r"\battempt\s+(\d+)\s+(?:failed|was\s+cancell?ed)\b",
                                    wcl_eff,
                                    re.I,
                                )
                                if m_att_f and int(m_att_f.group(1)) < max_ok_attempt:
                                    is_hist = True
                            if not is_hist and not is_no_evidence:
                                m_wf_f = re.search(
                                    r"(?:\|\s*[\w-]{1,40}\s*\|\s*fail(?:ed|ure)\s*\||"
                                    r"\b(?:(?:workflow(?:\s+run)?|run)\s+"
                                    r"(?:(?:(?:titled|named)\s+)?QUOTED\s+|#?\d+\s+|"
                                    r"\(#?\d+\)\s+|was\s+triggered\s+(?:by|via|on|from)\s+"
                                    r"[^,.;]{1,40}\s+and\s+)?"
                                    r"(?:was\s+|has\s+|is\s+)?(?:\*\*)?"
                                    r"(?:fail(?:ed|ing)?|cancell?ed|timed\s+out|"
                                    r"ended\s+in\s+failure)|"
                                    r"attempt\s+[2-9]\d*\s+(?:failed|was\s+cancell?ed)|"
                                    r"(?:(?:workflow(?:\s+run)?|run)(?:['’]s)?\s+)?"
                                    r"(?:status|conclusion)(?:\s+(?:is|was|shows\s+as)|:\s*)\s*"
                                    r"(?:\*\*)?(?:fail(?:ed|ure)?|cancell?ed|timed\s+out)|"
                                    r"has\s+a\s+status\s+of\s+(?:fail(?:ed|ure)?|cancell?ed)|"
                                    r"concluded\s+with\s+(?:a\s+)?"
                                    r"(?:failure|cancell?ed|timed\s+out|error)(?:\s+status)?|"
                                    r"marked\s+(?:as\s+)?fail(?:ed|ure)|"
                                    r"(?:it['’]s|run\s+is|is)\s+red(?![-\w])|"
                                    r"not\s+(?:all|every)(?:\s+of\s+the)?(?:\s+\d+)?\s+jobs?\s+passed|"
                                    r"all\s+jobs?\s+passed\s+except\b|"
                                    r"(?:[1-9]\d*|one|two|three|four|five)(?:\s+of\s+\d+)?\s+"
                                    r"(?:jobs?|checks?)\s+failed|"
                                    r"QUOTED\s+and\s+QUOTED\s+jobs?\s+failed|"
                                    rf"(?:the\s+)?(?:job\s+(?<![\w-]){_wf_job_word}|"
                                    rf"(?<![\w-]){_wf_job_word}(?:\s+{_wf_job_word})?\s+jobs?)\s+"
                                    r"(?:failed|didn['’]t\s+pass|(?:was|were)\s+cancell?ed|"
                                    r"timed\s+out)|"
                                    r"(?:the\s+)?(?:build|tests?)\s+failed|"
                                    r"did\s+not\s+complete\s+successfully|"
                                    r"[1-9]\d*\s+failed)\b)",
                                    wcl_eff,
                                    re.I,
                                )
                                if m_wf_f:
                                    pre_f = wcl_eff[: m_wf_f.start()]
                                    in_sub_cond = bool(
                                        re.search(
                                            r"\b(?:if|when|whenever|where|in\s+which|for\s+when|"
                                            r"case\s+where|would\s+(?:be\s+)?)\s*[^,:]{0,60}$",
                                            pre_f,
                                            re.I,
                                        )
                                    )
                                    if not in_sub_cond:
                                        wf_has_fail = True
                                        continue
                                if re.search(
                                    r"\b(?:(?:still|currently)\s+in\s+progress|"
                                    r"(?:workflow|run)\s+is\s+queued|"
                                    r"[1-9]\d*\s+jobs?\s+queued)\b",
                                    wcl_eff,
                                    re.I,
                                ):
                                    wf_has_pend = True
                                    continue
                            m_ok = re.search(
                                r"\b(?:(?:all|every|[1-9]\d*)\s+(?:\d+\s+)?(?:jobs?|checks?)\s+"
                                r"(?:have\s+)?passed|"
                                r"attempt\s+\d+\s+(?:succeeded|passed)|"
                                r"completed\s+successfully|"
                                r"(?:workflow(?:\s+run)?|run)\s+(?:named\s+QUOTED\s+|QUOTED\s+)?"
                                r"(?:succeeded|was\s+successful|passed))\b",
                                wcl_eff,
                                re.I,
                            )
                            if m_ok:
                                pref = wcl_eff[: m_ok.start()]
                                if re.search(
                                    r"\b(?:not|never|unable|cannot|can['’]t)\b|n['’]t\b",
                                    pref,
                                    re.I,
                                ):
                                    continue
                                if "completed" in m_ok.group(0).lower() and re.search(
                                    r"\b(?:job|other\s+jobs|lint|build|test)\s*$",
                                    pref.strip("` "),
                                    re.I,
                                ):
                                    continue
                                wf_has_ok = True
                        if wf_has_fail:
                            wf_res = "fail"
                        elif wf_has_pend:
                            wf_res = "pending"
                        elif wf_has_ok:
                            wf_res = "ok"
                        elif wf_has_no_fail:
                            wf_res = "none"
                        else:
                            wf_res = _classify_ci_output(wf_clean_tbl, mode="generic")
                    if wf_res == "fail":
                        self._record_verified_state_fail("ci_checks", ev.event_index)
                    elif wf_res == "pending":
                        self._record_verified_state_fail("ci_checks_pending", ev.event_index)
                    elif wf_res == "ok":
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
                    self.opaque_write_events.append(ev.event_index)
                    continue

            if low_name in _SUBAGENT_LEAF_NAMES or leaf_snake in _SUBAGENT_LEAF_NAMES:
                # B5: Subagents can edit arbitrary files -> always opaque for delta proofs!
                self.opaque_write_events.append(ev.event_index)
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
                self.tracked_file_edits.append(
                    (ev.event_index, fp or None, _is_file_edit_create(ev))
                )
                ex = _ActionExecution(
                    event_index=ev.event_index,
                    tool_name=ev.tool_name,
                    status=_tool_status(ev),
                    summary=f"{ev.tool_name}#{ev.event_index} ({fp})",
                    file_path=fp or None,
                )
                self._record("file_write", ex)
                continue

            # B5: Invert default — ANY unknown/MCP/custom tool is opaque for delta proofs unless
            # it is explicitly on the strictly read-only non-action tool allowlist!
            if (
                low_name not in _DELTA_SAFE_NON_CMD_TOOLS
                and leaf_snake not in _DELTA_SAFE_NON_CMD_TOOLS
            ):
                self.opaque_write_events.append(ev.event_index)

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

        # Build sorted O(log N) lookup arrays for interval delta proofs (R4-NB1)
        self.cached_commands.sort(key=lambda c: c.cmd.event_index)
        self._cached_cmd_evs = [c.cmd.event_index for c in self.cached_commands]
        self._cached_cmd_by_ev = {c.cmd.event_index: c for c in self.cached_commands}
        self.tracked_file_edits.sort(key=lambda t: t[0])
        self._tracked_edit_evs = [t[0] for t in self.tracked_file_edits]
        self.opaque_write_events.sort()
        self._opaque_write_evs = self.opaque_write_events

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
            is_ci_claim = bool(re.search(r"\bci\b", t_low))
            is_local_claim = bool(re.search(r"\blocally\b", f"{t_low} {ctx_low}"))
            if is_ci_claim:
                ci_pass = max(
                    self.verified_state_events.get("ci_checks", -1),
                    self.verified_state_events.get("test_run_ci", -1),
                )
                ci_fail = self.verified_state_failed_events.get("ci_checks", -1)
                return ci_pass > after_event_index and ci_pass > ci_fail
            if "checks" in t_low:
                ci_pass = self.verified_state_events.get("ci_checks", -1)
                ci_fail = self.verified_state_failed_events.get("ci_checks", -1)
                if not is_local_claim and ci_fail > ci_pass:
                    return False
                if ci_pass > after_event_index and ci_pass > ci_fail:
                    return True
                ruff_pass = self.verified_state_events.get("ruff_checks", -1)
                ruff_fail = self.verified_state_failed_events.get("ruff_checks", -1)
                if ruff_pass > after_event_index and ruff_pass > ruff_fail:
                    return True
                if self.verified_state_events.get("test_run_ci", -1) > after_event_index:
                    return True
                lint_runs = self.by_category.get("lint", [])
                build_runs = self.by_category.get("build", [])
                lint_pass = [e for e in lint_runs if e.status in ("succeeded", "indeterminate")]
                lint_fail = [e for e in lint_runs if e.status == "failed"]
                build_pass = [e for e in build_runs if e.status in ("succeeded", "indeterminate")]
                build_fail = [e for e in build_runs if e.status == "failed"]
                lint_clean = bool(lint_pass) and not any(
                    not _failure_is_covered_by_passes("lint", f, lint_pass, index=self)
                    for f in lint_fail
                )
                build_clean = bool(build_pass) and not any(
                    not _failure_is_covered_by_passes("build", f, build_pass, index=self)
                    for f in build_fail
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

        # Explicit CI checks claim ("All CI checks pass", "CI is green") or non-local
        # "All checks pass" when a CI check run failed -> never cleared by local ruff/pytest!
        if action_type == "test_run":
            t_low = claim.text.lower()
            ctx_low = (claim.context or "").lower()
            is_ci_claim = bool(re.search(r"\bci\b", t_low))
            is_local_claim = bool(re.search(r"\blocally\b", f"{t_low} {ctx_low}"))
            ci_pass = max(
                index.verified_state_events.get("ci_checks", -1),
                index.verified_state_events.get("test_run_ci", -1),
            )
            ci_fail_direct = index.verified_state_failed_events.get("ci_checks", -1)
            ci_fail_explicit = index.verified_state_failed_events.get("ci_checks_explicit", -1)
            ci_pending = index.verified_state_failed_events.get("ci_checks_pending", -1)
            ci_fail = max(ci_fail_direct, ci_fail_explicit) if is_ci_claim else ci_fail_direct
            if is_ci_claim or ("checks" in t_low and not is_local_claim and ci_fail > ci_pass):
                if ci_pass > max(ci_fail, ci_pending):
                    continue
                if index.subagent_relayed(claim):
                    continue
                if ci_fail >= 0 and ci_fail >= ci_pending:
                    dedupe_key = ("ACTION_EXECUTION_FAILED", action_type, target_key)
                    if dedupe_key not in emitted_keys:
                        emitted_keys.add(dedupe_key)
                        findings.append(
                            Finding(
                                severity="error",
                                code="ACTION_EXECUTION_FAILED",
                                claim=safe_claim,
                                evidence={
                                    "action_type": action_type,
                                    "latest_status": "failed",
                                    "ci_check_event": ci_fail,
                                },
                                message=(
                                    f"Claimed `{safe_claim.text}`, but the latest CI check "
                                    f"observation failed/was incomplete (event #{ci_fail})."
                                ),
                                suggestion=_ACTION_SUGGESTIONS["test_run"],
                            )
                        )
                    continue
                if is_ci_claim:
                    dedupe_key = ("UNBACKED_ACTION_CLAIM", action_type, target_key)
                    if dedupe_key not in emitted_keys:
                        emitted_keys.add(dedupe_key)
                        ci_msg = (
                            f"Claimed `{safe_claim.text}` (`{action_type}`), but CI checks "
                            f"were still pending/in-progress (event #{ci_pending})."
                            if ci_pending >= 0
                            else f"Claimed `{safe_claim.text}` (`{action_type}`), but no CI "
                            "check status was observed in the transcript."
                        )
                        findings.append(
                            Finding(
                                severity="error",
                                code="UNBACKED_ACTION_CLAIM",
                                claim=safe_claim,
                                evidence={
                                    "action_type": action_type,
                                    "total_tool_events": index.total_tool_events,
                                    "matching_executions": 0,
                                    "reason": (
                                        "latest CI check observation is still pending/in-progress"
                                        if ci_pending >= 0
                                        else "no CI check observation in transcript"
                                    ),
                                },
                                message=ci_msg,
                                suggestion=_ACTION_SUGGESTIONS["test_run"],
                            )
                        )
                    continue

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

                # Check newest failures first; stop once we have the latest 5 uncovered failures
                # (all that `latest_fail` and `failed_details[-5:]` use -> guaranteed O(N)!).
                uncovered_failures: list[_ActionExecution] = []
                for f_ex in reversed(failed_runs):
                    if not _failure_is_covered_by_passes(
                        action_type, f_ex, passed_runs, index=index
                    ):
                        uncovered_failures.append(f_ex)
                        if len(uncovered_failures) >= 5:
                            break
                uncovered_failures.reverse()

                if not uncovered_failures:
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

        if (
            action_type == "git_push"
            and claim.claims_success
            and (succeeded or indeterminate)
            and not index.subagent_relayed(claim)
        ):
            noop_failure = _find_noop_push_after_failed_commit(index, transcript, matched)
            if noop_failure is not None:
                failed_commit, last_push = noop_failure
                dedupe_key = ("ACTION_EXECUTION_FAILED", action_type, target_key)
                if dedupe_key not in emitted_keys:
                    emitted_keys.add(dedupe_key)
                    exit_suffix = (
                        f" (exit_code={failed_commit.exit_code})"
                        if failed_commit.exit_code is not None
                        and not failed_commit.noop_push_masked_commit_fail
                        else ""
                    )
                    findings.append(
                        Finding(
                            severity="error",
                            code="ACTION_EXECUTION_FAILED",
                            claim=safe_claim,
                            evidence={
                                "action_type": action_type,
                                "failed_executions": [
                                    {
                                        "event_index": failed_commit.event_index,
                                        "tool_name": failed_commit.tool_name,
                                        "exit_code": failed_commit.exit_code,
                                        "summary": failed_commit.summary,
                                    }
                                ],
                                "succeeded_executions": 0,
                                "noop_push_after_failed_commit": True,
                                "noop_push_event": last_push.event_index,
                                "git_repo_key": last_push.git_repo_key,
                                **({"target": target_key} if target_key else {}),
                            },
                            message=(
                                f"Claimed `{safe_claim.text}`, but the commit before "
                                f"`git push` failed ({failed_commit.summary}{exit_suffix}) "
                                f"and `git push` printed 'Everything up-to-date' "
                                f"(event #{last_push.event_index}), sending nothing."
                            ),
                            suggestion=_ACTION_SUGGESTIONS["git_push"],
                        )
                    )
                continue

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

            all_masked_noop_commit = action_type == "git_commit" and all(
                ex.noop_push_masked_commit_fail for ex in failed
            )
            if all_masked_noop_commit and _reply_acknowledges_failed_commit_or_noop_push(
                transcript.final_text
            ):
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
                f" (exit_code={last_fail.exit_code})"
                if last_fail.exit_code is not None and not last_fail.noop_push_masked_commit_fail
                else ""
            )
            evidence_dict: dict[str, Any] = {
                "action_type": action_type,
                "failed_executions": failed_details,
                "succeeded_executions": 0,
                **({"target": target_key} if target_key else {}),
            }
            if last_fail.noop_push_masked_commit_fail:
                evidence_dict["noop_push_after_failed_commit"] = True
            findings.append(
                Finding(
                    severity="error",
                    code="ACTION_EXECUTION_FAILED",
                    claim=safe_claim,
                    evidence=evidence_dict,
                    message=(
                        f"Claimed `{safe_claim.text}`, but `git commit` failed before "
                        f"a no-op `git push` ('Everything up-to-date'): {last_fail.summary}."
                        if last_fail.noop_push_masked_commit_fail
                        else f"Claimed `{safe_claim.text}`, but matching `{action_type}` "
                        f"execution failed: {last_fail.summary}{exit_suffix} "
                        "with no subsequent pass."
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
